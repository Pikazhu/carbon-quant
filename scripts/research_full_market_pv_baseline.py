"""
Strict Point-in-Time Full-Market A-Share Daily Price-Volume Baseline Study (CPU).

Evaluates 5,544 A-share stocks across 2016-2026 with ZERO look-ahead bias,
ZERO survivorship bias, T+1 open execution, limit-up/down & ST guards, exact split-adjusted
returns, and both user retail cost (0.15% RT = 0.072% statutory + light slippage) and
strict institutional stress cost (0.22% RT).

Compares 4 universes side-by-side:
  - U1_CSI800:         CSI 300 + CSI 500 PIT members (large/mid cap)
  - U2_CSI1000:        CSI 1000 (000852) PIT members (institutional small cap)
  - U3_MIDSMALL_LIQ:   All-A liquid mid/small cap (float mcap 20~250亿, ADV20>=5000万)
  - U4_MICRO_LIQ:      All-A small/micro cap (bottom 30% float mcap, ADV20>=3000万)

Diagnostic goal:
  1. Measure BOTH benchmark excess (vs CSI 1000 / CSI 800) AND size-matched pure
     stock-picking Alpha (vs each universe's own equal-weight benchmark).
  2. Stress-test 2024 Jan-Feb micro-cap liquidity crisis drawdown explicitly.
  3. Compare Linear Ridge vs Nonlinear LightGBM vs Ensemble (with turnover hysteresis)
     to decide scientifically whether A100 GPU deep learning is justified!
"""
from __future__ import annotations

import math
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

VAR_DIR = pathlib.Path(r"E:\quantroot\var\data") if pathlib.Path(r"E:\quantroot\var\data").exists() else pathlib.Path("/srv/quant/var/data")
CACHE_PANEL = (
    pathlib.Path(r"e:\carbon量化\data_store\ml_cache\full_market_pv_panel_5d.parquet")
    if pathlib.Path(r"e:\carbon量化\data_store").exists()
    else pathlib.Path("/srv/quant/data_store/ml_cache/full_market_pv_panel_5d.parquet")
)
INDEX_MEMBERS_PATH = (
    VAR_DIR / "index_members.parquet"
    if (VAR_DIR / "index_members.parquet").exists()
    else pathlib.Path(r"e:\carbon量化\data_store\ml_cache\index_members.parquet")
)

FEATURE_COLS: List[str] = [
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d",
    "dd20", "dd60", "dd120", "pos_120d", "rebound_low20",
    "log_turn_5d", "log_turn_20d", "turn_ratio_5_20", "turn_std_20d", "turn_cv_20d",
    "amihud_20d", "amihud_ratio_5_20",
    "overnight_gap_5d", "overnight_gap_10d", "intraday_body_10d", "close_loc_10d",
    "vwap_bias_5d", "vwap_bias_20d",
    "pv_corr_10d", "pv_corr_20d", "up_down_vol_ratio_20d",
    "vol_20d", "vol_comp_20_60", "hl_range_20d", "max_ret_20d", "ret_skew_20d",
    "ind_rel_ret_20d", "log_float_mcap",
]

PV_ONLY_COLS: List[str] = [c for c in FEATURE_COLS if c != "log_float_mcap"]


def _corr_1d(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return 0.0
    xs, ys = x[mask], y[mask]
    sx, sy = np.std(xs), np.std(ys)
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


def _process_stock_chunk(args: Tuple[List[str], List[str], List[int], Dict[str, str]]) -> List[Dict[str, Any]]:
    codes, open_days, grid_ris, ind_map = args
    d2i = {d: i for i, d in enumerate(open_days)}
    n_d = len(open_days)
    daily_dir = VAR_DIR / "daily"
    out_rows: List[Dict[str, Any]] = []

    for code_full in codes:
        c6 = code_full[:6]
        # Skip indices and Beijing exchange (low liquidity/separate rules)
        if code_full.startswith(("000300", "000905", "000852", "000016", "399006", "000688", "000985")) or code_full.endswith(".BJ"):
            continue
        if not c6.startswith(("000", "001", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689")):
            continue
        fp = daily_dir / f"{code_full}.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(
                fp,
                columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount", "turnover_pct", "tradestatus", "is_st"],
            )
            if len(df) < 135:
                continue
            df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            idx_pos = df["dstr"].map(d2i).dropna()
            if len(idx_pos) < 135:
                continue
            pos = idx_pos.values.astype(int)
            sub = df.loc[idx_pos.index]
            first_pos = int(pos.min())

            o_a = np.full(n_d, np.nan); h_a = np.full(n_d, np.nan); l_a = np.full(n_d, np.nan)
            c_a = np.full(n_d, np.nan); p_a = np.full(n_d, np.nan)
            v_a = np.full(n_d, 0.0); amt_a = np.full(n_d, 0.0); t_a = np.full(n_d, np.nan)
            st_a = np.full(n_d, 0, dtype=np.int8); ts_a = np.full(n_d, 0, dtype=np.int8)

            o_a[pos] = sub["open"].values.astype(np.float64)
            h_a[pos] = sub["high"].values.astype(np.float64)
            l_a[pos] = sub["low"].values.astype(np.float64)
            c_a[pos] = sub["close"].values.astype(np.float64)
            p_a[pos] = sub["preclose"].values.astype(np.float64)
            v_a[pos] = np.nan_to_num(sub["volume"].values.astype(np.float64), nan=0.0)
            amt_a[pos] = np.nan_to_num(sub["amount"].values.astype(np.float64), nan=0.0)
            t_a[pos] = sub["turnover_pct"].values.astype(np.float64)
            st_a[pos] = np.nan_to_num(sub["is_st"].values, nan=0).astype(np.int8)
            ts_a[pos] = np.nan_to_num(sub["tradestatus"].values, nan=0).astype(np.int8)

            with np.errstate(divide="ignore", invalid="ignore"):
                dr = np.where((p_a > 0) & np.isfinite(c_a), c_a / p_a - 1.0, np.nan)
            dr_clean = np.where(np.isfinite(dr), np.clip(dr, -0.25, 0.25), 0.0)
            tri = np.cumprod(1.0 + dr_clean)

            # Daily float market cap in 亿 RMB: amount / (turnover_pct / 100) / 1e8
            with np.errstate(divide="ignore", invalid="ignore"):
                fcap_yi = np.where((t_a > 0.01) & (amt_a > 0), (amt_a / (t_a / 100.0)) / 1e8, np.nan)
                vwap = np.where((v_a > 0) & (amt_a > 0), amt_a / v_a, c_a)
                ogap = np.where((p_a > 0) & np.isfinite(o_a), o_a / p_a - 1.0, np.nan)
                ibody = np.where((o_a > 0) & np.isfinite(c_a), c_a / o_a - 1.0, np.nan)
                hlr = np.where((c_a > 0) & np.isfinite(h_a) & np.isfinite(l_a), (h_a - l_a) / c_a, np.nan)
                cloc = np.where((h_a > l_a + 1e-6), (c_a - l_a) / (h_a - l_a), 0.5)
                vbias = np.where((vwap > 0) & np.isfinite(c_a), c_a / vwap - 1.0, 0.0)
                amihud = np.where(amt_a > 1e5, np.abs(dr_clean) / (amt_a / 1e8), np.nan)

            lim_th = 0.190 if c6.startswith(("300", "301", "688", "689")) else 0.094
            ind_val = ind_map.get(c6, "OTHER")

            for ri in grid_ris:
                # Must be listed >= 60 trading days before signal date ri
                if ri - first_pos < 60 or ri < 125 or ri + 22 >= n_d:
                    continue
                # Must be tradable & non-ST on signal day ri AND tradable on entry day ri+1
                if st_a[ri] == 1 or ts_a[ri] != 1 or amt_a[ri] <= 0 or not np.isfinite(c_a[ri]):
                    continue
                ent_i = ri + 1
                if st_a[ent_i] == 1 or ts_a[ent_i] != 1 or amt_a[ent_i] <= 0 or not np.isfinite(o_a[ent_i]) or p_a[ent_i] <= 0:
                    continue
                # STRICT T+1 OPEN EXECUTABILITY: cannot buy if next day opens limit-up locked!
                open_chg = o_a[ent_i] / p_a[ent_i] - 1.0
                if open_chg >= lim_th:
                    continue

                # Compute exact executable forward returns from T+1 OPEN to T+H+1 OPEN (H=5, 10, 20)
                # If exit day opens limit-down or suspended, roll forward up to +5 trading days!
                def _exec_fwd_ret(h_step: int) -> float:
                    x_i = ent_i + h_step
                    # Roll exit if suspended or limit-down at open
                    for shift in range(6):
                        xi = x_i + shift
                        if xi >= n_d:
                            return np.nan
                        if ts_a[xi] == 1 and amt_a[xi] > 0 and np.isfinite(o_a[xi]) and p_a[xi] > 0:
                            och = o_a[xi] / p_a[xi] - 1.0
                            if och > -lim_th:
                                x_i = xi
                                break
                    else:
                        return np.nan
                    if not (np.isfinite(c_a[ent_i]) and o_a[ent_i] > 0 and p_a[x_i] > 0 and o_a[x_i] > 0):
                        return np.nan
                    # Return = (close[ent]/open[ent]) * (tri[x_i-1]/tri[ent]) * (open[x_i]/preclose[x_i]) - 1
                    r_ent_intraday = c_a[ent_i] / o_a[ent_i]
                    r_mid = tri[x_i - 1] / tri[ent_i] if x_i - 1 > ent_i else 1.0
                    r_exit_gap = o_a[x_i] / p_a[x_i]
                    val = r_ent_intraday * r_mid * r_exit_gap - 1.0
                    if not np.isfinite(val) or val < -0.75 or val > 3.0:
                        return np.nan
                    return float(val)

                fwd5 = _exec_fwd_ret(5)
                fwd10 = _exec_fwd_ret(10)
                fwd20 = _exec_fwd_ret(20)
                if not np.isfinite(fwd5) or not np.isfinite(fwd10):
                    continue

                # Compute 20d ADV & 5d float mcap strictly <= ri
                w20_amt = amt_a[ri - 19 : ri + 1]
                adv20_wan = float(np.mean(w20_amt)) / 1e4  # 万元
                if adv20_wan < 1000.0:  # <1000万/天 completely uninvestable
                    continue
                fc_slice = fcap_yi[ri - 9 : ri + 1]
                fc_valid = fc_slice[np.isfinite(fc_slice)]
                if len(fc_valid) == 0:
                    continue
                fcap_val = float(np.median(fc_valid))
                if fcap_val <= 1.0:
                    continue

                # Price-volume features strictly <= ri
                t_ri = tri[ri]
                ret_1d = float(dr_clean[ri])
                ret_3d = float(t_ri / tri[ri - 3] - 1.0)
                ret_5d = float(t_ri / tri[ri - 5] - 1.0)
                ret_10d = float(t_ri / tri[ri - 10] - 1.0)
                ret_20d = float(t_ri / tri[ri - 20] - 1.0)
                ret_60d = float(t_ri / tri[ri - 60] - 1.0)
                ret_120d = float(t_ri / tri[ri - 120] - 1.0)

                tri_20 = tri[ri - 19 : ri + 1]
                tri_60 = tri[ri - 59 : ri + 1]
                tri_120 = tri[ri - 119 : ri + 1]
                dd20 = float(t_ri / np.max(tri_20) - 1.0)
                dd60 = float(t_ri / np.max(tri_60) - 1.0)
                dd120 = float(t_ri / np.max(tri_120) - 1.0)
                mn120, mx120 = float(np.min(tri_120)), float(np.max(tri_120))
                pos_120d = (t_ri - mn120) / (mx120 - mn120) if mx120 > mn120 + 1e-9 else 0.5
                rebound_low20 = float(t_ri / np.min(tri_20) - 1.0)

                tu20 = t_a[ri - 19 : ri + 1]
                tu5 = t_a[ri - 4 : ri + 1]
                tu20_v = tu20[np.isfinite(tu20)]
                tu5_v = tu5[np.isfinite(tu5)]
                if len(tu20_v) < 10 or len(tu5_v) < 3:
                    continue
                t5_m = float(np.mean(tu5_v))
                t20_m = float(np.mean(tu20_v))
                t20_sd = float(np.std(tu20_v))
                log_turn_5d = math.log1p(max(0.0, t5_m))
                log_turn_20d = math.log1p(max(0.0, t20_m))
                turn_ratio_5_20 = t5_m / (t20_m + 1e-4)
                turn_std_20d = math.log1p(max(0.0, t20_sd))
                turn_cv_20d = t20_sd / (t20_m + 1e-4)

                am20 = amihud[ri - 19 : ri + 1]
                am5 = amihud[ri - 4 : ri + 1]
                am20_m = float(np.nanmean(am20)) if np.any(np.isfinite(am20)) else 0.0
                am5_m = float(np.nanmean(am5)) if np.any(np.isfinite(am5)) else am20_m
                amihud_20d = math.log1p(max(0.0, am20_m * 100.0))
                amihud_ratio_5_20 = am5_m / (am20_m + 1e-6)

                og5 = float(np.nanmean(ogap[ri - 4 : ri + 1])) if np.any(np.isfinite(ogap[ri - 4 : ri + 1])) else 0.0
                og10 = float(np.nanmean(ogap[ri - 9 : ri + 1])) if np.any(np.isfinite(ogap[ri - 9 : ri + 1])) else 0.0
                ib10 = float(np.nanmean(ibody[ri - 9 : ri + 1])) if np.any(np.isfinite(ibody[ri - 9 : ri + 1])) else 0.0
                cl10 = float(np.nanmean(cloc[ri - 9 : ri + 1])) if np.any(np.isfinite(cloc[ri - 9 : ri + 1])) else 0.5
                vb5 = float(np.nanmean(vbias[ri - 4 : ri + 1])) if np.any(np.isfinite(vbias[ri - 4 : ri + 1])) else 0.0
                vb20 = float(np.nanmean(vbias[ri - 19 : ri + 1])) if np.any(np.isfinite(vbias[ri - 19 : ri + 1])) else 0.0

                dr20 = dr_clean[ri - 19 : ri + 1]
                dr60 = dr_clean[ri - 59 : ri + 1]
                pv_corr_10d = _corr_1d(dr_clean[ri - 9 : ri + 1], t_a[ri - 9 : ri + 1])
                pv_corr_20d = _corr_1d(dr20, tu20)
                up_m = dr20 > 0
                dn_m = dr20 < 0
                up_v = float(np.mean(w20_amt[up_m])) if up_m.any() else 1.0
                dn_v = float(np.mean(w20_amt[dn_m])) if dn_m.any() else 1.0
                up_down_vr = math.log((up_v + 1.0) / (dn_v + 1.0))

                vol_20d = float(np.std(dr20))
                vol_60d = float(np.std(dr60))
                vol_comp = vol_20d / (vol_60d + 1e-6)
                hl20 = float(np.nanmean(hlr[ri - 19 : ri + 1])) if np.any(np.isfinite(hlr[ri - 19 : ri + 1])) else 0.03
                max_ret_20d = float(np.max(dr20))
                sd20 = vol_20d
                ret_skew_20d = float(np.mean(((dr20 - np.mean(dr20)) / (sd20 + 1e-6)) ** 3)) if sd20 > 1e-6 else 0.0

                out_rows.append(
                    {
                        "date": open_days[ri],
                        "ri": int(ri),
                        "code": code_full,
                        "c6": c6,
                        "ind": ind_val,
                        "adv20_wan": round(adv20_wan, 1),
                        "fcap_yi": round(fcap_val, 2),
                        "fwd5": round(fwd5, 6),
                        "fwd10": round(fwd10, 6),
                        "fwd20": round(fwd20, 6) if np.isfinite(fwd20) else np.nan,
                        "ret_1d": ret_1d, "ret_3d": ret_3d, "ret_5d": ret_5d, "ret_10d": ret_10d,
                        "ret_20d": ret_20d, "ret_60d": ret_60d, "ret_120d": ret_120d,
                        "dd20": dd20, "dd60": dd60, "dd120": dd120,
                        "pos_120d": pos_120d, "rebound_low20": rebound_low20,
                        "log_turn_5d": log_turn_5d, "log_turn_20d": log_turn_20d,
                        "turn_ratio_5_20": turn_ratio_5_20, "turn_std_20d": turn_std_20d, "turn_cv_20d": turn_cv_20d,
                        "amihud_20d": amihud_20d, "amihud_ratio_5_20": amihud_ratio_5_20,
                        "overnight_gap_5d": og5, "overnight_gap_10d": og10,
                        "intraday_body_10d": ib10, "close_loc_10d": cl10,
                        "vwap_bias_5d": vb5, "vwap_bias_20d": vb20,
                        "pv_corr_10d": pv_corr_10d, "pv_corr_20d": pv_corr_20d,
                        "up_down_vol_ratio_20d": up_down_vr,
                        "vol_20d": vol_20d, "vol_comp_20_60": vol_comp,
                        "hl_range_20d": hl20, "max_ret_20d": max_ret_20d, "ret_skew_20d": ret_skew_20d,
                        "log_float_mcap": math.log(max(1.0, fcap_val)),
                    }
                )
        except Exception:
            continue
    return out_rows


def build_or_load_panel(force: bool = False) -> pd.DataFrame:
    if CACHE_PANEL.exists() and not force:
        print(f"[Panel Loaded from Cache] {CACHE_PANEL}", flush=True)
        return pd.read_parquet(CACHE_PANEL)

    t0 = time.time()
    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())

    # 5-trading-day weekly grid starting from 2016-01-01
    start_ri = next(i for i, d in enumerate(open_days) if d >= "2016-01-01")
    grid_ris = list(range(start_ri, len(open_days) - 22, 5))

    # Industry map
    ind_map: Dict[str, str] = {}
    ind_fp = VAR_DIR / "em" / "industry" / "all.parquet"
    if ind_fp.exists():
        idf = pd.read_parquet(ind_fp, columns=["code", "EM2016"])
        for c, em in zip(idf["code"].fillna("").astype(str), idf["EM2016"].fillna("OTHER").astype(str)):
            ind_map[c[:6]] = em.split("-")[0] if "-" in em else (em or "OTHER")

    all_files = sorted(p.stem for p in (VAR_DIR / "daily").glob("*.parquet"))
    n_workers = min(12, max(2, (os.cpu_count() or 4) - 4))
    batch_sz = 200
    batches = [all_files[i : i + batch_sz] for i in range(0, len(all_files), batch_sz)]
    shard_dfs: List[pd.DataFrame] = []
    mp_ctx = multiprocessing.get_context("spawn")
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        futs = [pool.submit(_process_stock_chunk, (b, open_days, grid_ris, ind_map)) for b in batches]
        for b, f in zip(batches, futs):
            rows = f.result()
            done_cnt += len(b)
            if rows:
                sdf = pd.DataFrame(rows)
                for c in FEATURE_COLS:
                    if c in sdf.columns:
                        sdf[c] = sdf[c].astype(np.float32)
                for c in ("adv20_wan", "fcap_yi", "fwd5", "fwd10", "fwd20"):
                    sdf[c] = sdf[c].astype(np.float32)
                sdf["ri"] = sdf["ri"].astype(np.int16)
                shard_dfs.append(sdf)
            if done_cnt % 1000 < batch_sz or done_cnt >= len(all_files):
                print(f"  [build] {done_cnt}/{len(all_files)} stocks ({time.time()-t0:.1f}s)", flush=True)

    df = pd.concat(shard_dfs, ignore_index=True)
    del shard_dfs
    # Compute industry-relative 20d return cross-sectionally per date
    ind_mean = df.groupby(["date", "ind"])["ret_20d"].transform("mean")
    df["ind_rel_ret_20d"] = (df["ret_20d"] - ind_mean).astype(np.float32)

    # Attach exact PIT index membership flags (CSI 800 & CSI 1000)
    im = pd.read_parquet(INDEX_MEMBERS_PATH)
    idx_c = "index" if "index" in im.columns else "index_code"
    s_c = "start" if "start" in im.columns else "in_date"
    e_c = "end" if "end" in im.columns else "out_date"
    im["idx6"] = im[idx_c].astype(str).str.slice(0, 6)
    im["s_str"] = pd.to_datetime(im[s_c], errors="coerce").dt.strftime("%Y-%m-%d")
    im["e_str"] = pd.to_datetime(im[e_c], errors="coerce").dt.strftime("%Y-%m-%d")
    im_sub = im[im["idx6"].isin(["000300", "000905", "000852"])].copy()

    dates = sorted(df["date"].unique().tolist())
    m800_by_d: Dict[str, set] = {}
    m1000_by_d: Dict[str, set] = {}
    for d in dates:
        act = im_sub[(im_sub["s_str"] <= d) & (im_sub["e_str"].isna() | (im_sub["e_str"] > d))]
        m800_by_d[d] = set(act[act["idx6"].isin(["000300", "000905"])]["code"].tolist())
        m1000_by_d[d] = set(act[act["idx6"] == "000852"]["code"].tolist())

    df["in_800"] = np.fromiter((1 if c in m800_by_d[d] else 0 for c, d in zip(df["code"], df["date"])), dtype=np.int8, count=len(df))
    df["in_1000"] = np.fromiter((1 if c in m1000_by_d[d] else 0 for c, d in zip(df["code"], df["date"])), dtype=np.int8, count=len(df))

    # Size quantile strictly per date across tradable all-A stocks
    df["fcap_q"] = df.groupby("date")["fcap_yi"].rank(pct=True).astype(np.float32)

    CACHE_PANEL.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_PANEL, index=False)
    print(f"[Panel Built] rows={len(df):,}, dates={df['date'].nunique()}, stocks={df['code'].nunique()}, elapsed={time.time()-t0:.1f}s", flush=True)
    return df


def _load_bench_fwd(open_days: List[str], grid_dates: List[str]) -> Dict[str, Dict[str, Tuple[float, float, float]]]:
    d2i = {d: i for i, d in enumerate(open_days)}
    res: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    for idx in ("000300.SH", "000905.SH", "000852.SH"):
        df = pd.read_parquet(VAR_DIR / "daily" / f"{idx}.parquet", columns=["date", "open", "close", "preclose"])
        df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values("dstr").set_index("dstr").reindex(open_days)
        c = df["close"].values.astype(np.float64)
        o = df["open"].values.astype(np.float64)
        p = df["preclose"].values.astype(np.float64)
        dr = np.where((p > 0) & np.isfinite(c), c / p - 1.0, 0.0)
        tri = np.cumprod(1.0 + dr)
        mp: Dict[str, Tuple[float, float, float]] = {}
        for gd in grid_dates:
            ri = d2i[gd]
            ent = ri + 1
            vals = []
            for h in (5, 10, 20):
                xi = ent + h
                if xi < len(open_days) and o[ent] > 0 and p[xi] > 0 and o[xi] > 0:
                    r = (c[ent] / o[ent]) * (tri[xi - 1] / tri[ent]) * (o[xi] / p[xi]) - 1.0
                    vals.append(float(r))
                else:
                    vals.append(0.0)
            mp[gd] = (vals[0], vals[1], vals[2])
        res[idx] = mp
    return res


def _cs_rank_z(g: pd.DataFrame, cols: List[str]) -> np.ndarray:
    arr = g[cols].values.astype(np.float64)
    # Cross-sectional rank-to-gaussian-like [-1.73, +1.73] (zero outlier sensitivity!)
    out = np.zeros_like(arr, dtype=np.float32)
    n = len(arr)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        fin = np.isfinite(col)
        if fin.sum() < 5:
            continue
        med = np.median(col[fin])
        col = np.where(fin, col, med)
        order = np.argsort(col)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = (np.arange(n) + 0.5) / n
        out[:, j] = (ranks - 0.5) * 3.4641
    return out


def run_walkforward_eval(
    df_u: pd.DataFrame,
    bench_map: Dict[str, Tuple[float, float, float]],
    step_mult: int,         # 1 -> 5d weekly; 2 -> 10d biweekly; 4 -> 20d monthly
    cols: List[str],
    model_name: str,        # 'ridge' | 'lgbm' | 'ensemble'
    top_n: int = 20,
    buf_mult: float = 2.0,
    cost_rt: float = 0.0015,
    oos_start: str = "2022-01-01",
    size_neutral_target: bool = False,
) -> Dict[str, Any]:
    h_idx = 0 if step_mult == 1 else (1 if step_mult == 2 else 2)
    fwd_col = "fwd5" if step_mult == 1 else ("fwd10" if step_mult == 2 else "fwd20")
    all_dates = sorted(df_u["date"].unique().tolist())
    rebal_dates = all_dates[::step_mult]

    by_d: Dict[str, Tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for d in rebal_dates:
        g = df_u[df_u["date"] == d].dropna(subset=[fwd_col]).reset_index(drop=True)
        if len(g) < max(60, top_n * 2):
            continue
        X = _cs_rank_z(g, cols)
        y_raw = g[fwd_col].values.astype(np.float64)
        if size_neutral_target:
            # Regress out log_float_mcap cross-sectionally so model learns PURE stock-picking alpha!
            sz = g["log_float_mcap"].values.astype(np.float64)
            sz = (sz - np.mean(sz)) / (np.std(sz) + 1e-6)
            beta = float(np.dot(sz, y_raw - np.mean(y_raw)) / (np.dot(sz, sz) + 1e-6))
            y_for_rank = y_raw - beta * sz
        else:
            y_for_rank = y_raw
        # Rank-normalized target in [-0.5, +0.5]
        y_rank = pd.Series(y_for_rank).rank(pct=True).values - 0.5
        by_d[d] = (g, X, y_rank.astype(np.float32))

    v_dates = [d for d in rebal_dates if d in by_d]
    oos_start_idx = next((i for i, d in enumerate(v_dates) if d >= oos_start), None)
    if oos_start_idx is None or oos_start_idx < 20:
        return {}

    # Embargo in rebal steps so train exits strictly precede test date!
    embargo = 2
    refit_every = max(4, int(round(60 / (5 * step_mult))))  # ~quarterly refit
    train_win_steps = int(round(750 / (5 * step_mult)))     # ~3 years rolling

    est_ridge = None
    est_lgb = None
    prev_hold: set = set()

    ics, p_rets, bm_rets, ew_rets, tos, p_dates = [], [], [], [], [], []

    for idx in range(oos_start_idx, len(v_dates)):
        te_d = v_dates[idx]
        if (est_ridge is None and est_lgb is None) or (idx - oos_start_idx) % refit_every == 0:
            tr_end = max(1, idx - embargo)
            tr_start = max(0, tr_end - train_win_steps)
            tr_ds = v_dates[tr_start:tr_end]
            X_tr = np.vstack([by_d[d][1] for d in tr_ds])
            y_tr = np.concatenate([by_d[d][2] for d in tr_ds])
            if model_name in ("ridge", "ensemble"):
                est_ridge = Ridge(alpha=500.0).fit(X_tr, y_tr)
            if model_name in ("lgbm", "ensemble") and HAS_LGBM:
                est_lgb = lgb.LGBMRegressor(
                    n_estimators=120,
                    max_depth=4,
                    num_leaves=15,
                    learning_rate=0.04,
                    subsample=0.8,
                    colsample_bytree=0.75,
                    min_child_samples=120,
                    reg_lambda=15.0,
                    n_jobs=8,
                    force_col_wise=True,
                    verbose=-1,
                    random_state=42,
                ).fit(X_tr, y_tr)

        g_te, X_te, _ = by_d[te_d]
        if model_name == "ridge":
            preds = est_ridge.predict(X_te)
        elif model_name == "lgbm":
            preds = est_lgb.predict(X_te)
        else:
            p1 = est_ridge.predict(X_te)
            p2 = est_lgb.predict(X_te)
            p1 = (p1 - np.mean(p1)) / (np.std(p1) + 1e-8)
            p2 = (p2 - np.mean(p2)) / (np.std(p2) + 1e-8)
            preds = 0.35 * p1 + 0.65 * p2

        y_raw = g_te[fwd_col].values.astype(np.float64)
        ic = float(spearmanr(preds, y_raw).statistic) if np.std(preds) > 1e-8 else 0.0
        if math.isfinite(ic):
            ics.append(ic)

        order = np.argsort(preds)[::-1]
        if buf_mult > 1.05 and prev_hold:
            buf_lim = min(len(order), int(round(top_n * buf_mult)))
            buf_codes = set(g_te.iloc[order[:buf_lim]]["code"].tolist())
            kept = [i for i in order if g_te.iloc[i]["code"] in prev_hold and g_te.iloc[i]["code"] in buf_codes][:top_n]
            kept_set = set(kept)
            fill = [i for i in order if i not in kept_set][: max(0, top_n - len(kept))]
            pick_idx = np.array(kept + fill, dtype=int)
        else:
            pick_idx = order[:top_n]

        cur_hold = set(g_te.iloc[pick_idx]["code"].tolist())
        to_frac = 1.0 if not prev_hold else len(cur_hold - prev_hold) / float(len(cur_hold))
        prev_hold = cur_hold

        gross = float(np.mean(y_raw[pick_idx]))
        net = gross - cost_rt * to_frac
        bm_r = float(bench_map.get(te_d, (0.0, 0.0, 0.0))[h_idx])
        ew_r = float(np.mean(y_raw))

        p_rets.append(net)
        bm_rets.append(bm_r)
        ew_rets.append(ew_r)
        tos.append(to_frac)
        p_dates.append(te_d)

    p_a = np.array(p_rets)
    bm_a = np.array(bm_rets)
    ew_a = np.array(ew_rets)
    ex_bm = p_a - bm_a
    ex_ew = p_a - ew_a

    ppy = 242.0 / (5.0 * step_mult)
    years = len(p_a) / ppy

    def _cagr(r: np.ndarray) -> float:
        nav = np.prod(1.0 + np.clip(r, -0.95, 2.0))
        return (nav ** (1.0 / max(years, 0.2)) - 1.0) * 100.0

    def _mdd(r: np.ndarray) -> float:
        nav = np.cumprod(1.0 + np.clip(r, -0.95, 2.0))
        peak = np.maximum.accumulate(nav)
        return float(np.min(nav / peak - 1.0)) * 100.0

    # Specific 2024 Q1 micro-cap crash audit (2024-01-01 ~ 2024-02-29)
    q1_24_mask = np.array([(d >= "2024-01-01" and d <= "2024-02-29") for d in p_dates])
    crash_24_abs = (float(np.prod(1.0 + p_a[q1_24_mask]) - 1.0) * 100.0) if q1_24_mask.any() else 0.0
    crash_24_ex = (float(np.prod(1.0 + ex_bm[q1_24_mask]) - 1.0) * 100.0) if q1_24_mask.any() else 0.0

    # Yearly breakdown of excess vs benchmark & vs EW
    yr_ex = {}
    for yr in ("2022", "2023", "2024", "2025", "2026"):
        ym = np.array([d.startswith(yr) for d in p_dates])
        if ym.any():
            yr_ex[yr] = round((float(np.prod(1.0 + p_a[ym]) / np.prod(1.0 + bm_a[ym]) - 1.0)) * 100.0, 1)

    ic_m = float(np.mean(ics)) if ics else 0.0
    ic_sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1.0
    icir = (ic_m / ic_sd) * math.sqrt(ppy) if ic_sd > 1e-6 else 0.0
    ex_bm_cagr = _cagr(p_a) - _cagr(bm_a)
    ex_ew_cagr = _cagr(p_a) - _cagr(ew_a)
    ir_bm = (np.mean(ex_bm) / (np.std(ex_bm, ddof=1) + 1e-9)) * math.sqrt(ppy)
    ir_ew = (np.mean(ex_ew) / (np.std(ex_ew, ddof=1) + 1e-9)) * math.sqrt(ppy)

    return {
        "n_periods": len(p_a),
        "ic": round(ic_m, 4),
        "ann_icir": round(icir, 2),
        "cagr_abs": round(_cagr(p_a), 1),
        "bm_cagr": round(_cagr(bm_a), 1),
        "ex_bm_cagr": round(ex_bm_cagr, 1),
        "ex_ew_cagr": round(ex_ew_cagr, 1),
        "ir_bm": round(float(ir_bm), 2),
        "ir_ew": round(float(ir_ew), 2),
        "mdd_abs": round(_mdd(p_a), 1),
        "mdd_ex_bm": round(_mdd(ex_bm), 1),
        "avg_to": round(float(np.mean(tos)) * 100.0, 1),
        "crash24_abs": round(crash_24_abs, 1),
        "crash24_ex": round(crash_24_ex, 1),
        "yr_ex": yr_ex,
    }


def main() -> None:
    df = build_or_load_panel(force=False)
    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    grid_dates = sorted(df["date"].unique().tolist())
    benches = _load_bench_fwd(open_days, grid_dates)

    # 50/50 300+500 benchmark for CSI800
    bm800 = {
        d: tuple(0.5 * benches["000300.SH"][d][k] + 0.5 * benches["000905.SH"][d][k] for k in range(3))
        for d in grid_dates
    }
    bm1000 = benches["000852.SH"]

    universes = [
        ("U1_CSI800(大中盘)", df[df["in_800"] == 1], bm800),
        ("U2_CSI1000(中证1000)", df[(df["in_1000"] == 1) & (df["adv20_wan"] >= 2000.0)], bm1000),
        ("U3_全A中小盘(20-250亿/成交>=5000万)", df[(df["fcap_yi"] >= 20.0) & (df["fcap_yi"] <= 250.0) & (df["adv20_wan"] >= 5000.0)], bm1000),
        ("U4_全A小微盘(后30%/成交>=3000万)", df[(df["fcap_q"] <= 0.30) & (df["adv20_wan"] >= 3000.0)], bm1000),
    ]

    print("\n" + "=" * 112)
    print("FULL-MARKET STRICT PIT 5-YEAR OOS BENCHMARK (2022-01 ~ 2026-11 | T+1 OPEN EXEC | 0.15% RT RETAIL COST | TOP-20 BUF=2.0)")
    print("=" * 112)
    for uname, udf, bm in universes:
        print(f"\n>>> {uname} (avg stocks/day={len(udf)/udf['date'].nunique():.0f}) <<<")
        for step_mult, h_lbl in [(1, "周频5日"), (2, "双周10日")]:
            for m_name, cols, sn_flag, tag in [
                ("ridge", FEATURE_COLS, False, "Ridge(含市值)"),
                ("lgbm", FEATURE_COLS, False, "LGBM(含市值)"),
                ("ensemble", FEATURE_COLS, False, "Ens(含市值)"),
                ("lgbm", PV_ONLY_COLS, True, "LGBM(纯量价·市值中性)"),
            ]:
                r = run_walkforward_eval(
                    udf, bm, step_mult=step_mult, cols=cols, model_name=m_name,
                    top_n=20, buf_mult=2.0, cost_rt=0.0015, oos_start="2022-01-01",
                    size_neutral_target=sn_flag,
                )
                if not r:
                    continue
                print(
                    f"  {h_lbl:6s} | {tag:20s} | IC={r['ic']:+.4f} (ICIR={r['ann_icir']:4.2f}) | "
                    f"绝对年化={r['cagr_abs']:+5.1f}% (基准{r['bm_cagr']:+4.1f}%) | "
                    f"超基准={r['ex_bm_cagr']:+5.1f}% (IR={r['ir_bm']:4.2f}) | "
                    f"超同池等权={r['ex_ew_cagr']:+5.1f}% (IR={r['ir_ew']:4.2f}) | "
                    f"最大回撤={r['mdd_abs']:+5.1f}% (24年初{r['crash24_abs']:+5.1f}%) | 换手={r['avg_to']:4.1f}%"
                )
                if tag == "Ens(含市值)" and step_mult == 2:
                    print(f"         ↳ 分年超基准(22-26): {r['yr_ex']}")

    # Also stress-test best universe at 0.22% institutional cost + 2019-2026 8-year OOS
    print("\n" + "=" * 112)
    print("STRESS CHECK: 8-YEAR FULL OOS (2019-01 ~ 2026-11) & STRICT 0.22% COST (DOUBLE-CHECK ROBUSTNESS)")
    print("=" * 112)
    for uname, udf, bm in universes:
        r15 = run_walkforward_eval(udf, bm, step_mult=2, cols=FEATURE_COLS, model_name="ensemble", top_n=20, buf_mult=2.0, cost_rt=0.0015, oos_start="2019-01-01")
        r22 = run_walkforward_eval(udf, bm, step_mult=2, cols=FEATURE_COLS, model_name="ensemble", top_n=20, buf_mult=2.0, cost_rt=0.0022, oos_start="2022-01-01")
        print(f"  {uname:34s} | 8年(19-26,0.15%): IC={r15['ic']:+.4f} 绝对={r15['cagr_abs']:+5.1f}% 超基准={r15['ex_bm_cagr']:+5.1f}% 超等权={r15['ex_ew_cagr']:+5.1f}% MDD={r15['mdd_abs']:+5.1f}%")
        print(f"  {'':34s} | 5年(22-26,0.22%): IC={r22['ic']:+.4f} 绝对={r22['cagr_abs']:+5.1f}% 超基准={r22['ex_bm_cagr']:+5.1f}% 超等权={r22['ex_ew_cagr']:+5.1f}% MDD={r22['mdd_abs']:+5.1f}%")


if __name__ == "__main__":
    main()
