"""
Builds a strictly zero-look-ahead, split-exact, T+1-open-executable sequence tensor pack
for Colab A100 Spatio-Temporal Cross-Sectional Deep Learning (`GRU-CSA` + `StockMixer`).

Output: `e:\\carbon量化\\data_store\\ml_cache\\a100_pv_seq_pack.npz` (~250-450 MB float16)
Contains:
  - seq_x:        (N_samples, L=40, C=12) float16 stationary daily sequence channels
                  STRICTLY <= signal date `ri` (zero look-ahead!)
  - tab_x:        (N_samples, 35) float32 cross-sectionally rank-normalized tabular PV features
  - date_idx:     (N_samples,) int16 index into `dates`
  - code_idx:     (N_samples,) int16 index into `codes`
  - fwd5, fwd10:  (N_samples,) float32 exact T+1 open -> T+H+1 open executable returns
  - fcap_yi:      (N_samples,) float32 PIT float market cap (亿元)
  - fcap_q:       (N_samples,) float32 PIT daily size quantile [0, 1]
  - adv20_wan:    (N_samples,) float32 PIT 20d avg daily turnover (万元)
  - in_800:       (N_samples,) int8 PIT CSI 300+500 flag
  - in_1000:      (N_samples,) int8 PIT CSI 1000 flag
  - dates:        (D,) str rebalance dates (5-trading-day grid 2016-01 ~ 2026-11)
  - codes:        (M,) str stock codes
  - bm800_5/10, bm1000_5/10: (D,) float32 exact T+1 open -> T+H+1 open benchmark returns
"""
from __future__ import annotations

import math
import multiprocessing
import os
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

VAR_DIR = pathlib.Path(r"E:\quantroot\var\data")
PANEL_PATH = pathlib.Path(r"e:\carbon量化\data_store\ml_cache\full_market_pv_panel_5d.parquet")
OUT_PACK = pathlib.Path(r"e:\carbon量化\data_store\ml_cache\a100_pv_seq_pack.npz")

SEQ_LEN = 30
N_CH = 12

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


def _extract_seq_chunk(
    args: Tuple[List[Tuple[str, np.ndarray, np.ndarray]], List[str], np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each stock in chunk, extracts (K_i, SEQ_LEN=40, N_CH=12) stationary float16 daily sequences
    strictly <= ri, aligned to global sample row indices `row_ids`.
    """
    stock_jobs, open_days, mkt_ret = args
    d2i = {d: i for i, d in enumerate(open_days)}
    n_d = len(open_days)
    daily_dir = VAR_DIR / "daily"

    out_ids: List[np.ndarray] = []
    out_seqs: List[np.ndarray] = []

    for code_full, ris, row_ids in stock_jobs:
        fp = daily_dir / f"{code_full}.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(
                fp,
                columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount", "turnover_pct"],
            )
            df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            idx_pos = df["dstr"].map(d2i).dropna()
            if len(idx_pos) < 60:
                continue
            pos = idx_pos.values.astype(int)
            sub = df.loc[idx_pos.index]

            o_a = np.full(n_d, np.nan, dtype=np.float64)
            h_a = np.full(n_d, np.nan, dtype=np.float64)
            l_a = np.full(n_d, np.nan, dtype=np.float64)
            c_a = np.full(n_d, np.nan, dtype=np.float64)
            p_a = np.full(n_d, np.nan, dtype=np.float64)
            v_a = np.zeros(n_d, dtype=np.float64)
            amt_a = np.zeros(n_d, dtype=np.float64)
            t_a = np.full(n_d, np.nan, dtype=np.float64)

            o_a[pos] = sub["open"].values.astype(np.float64)
            h_a[pos] = sub["high"].values.astype(np.float64)
            l_a[pos] = sub["low"].values.astype(np.float64)
            c_a[pos] = sub["close"].values.astype(np.float64)
            p_a[pos] = sub["preclose"].values.astype(np.float64)
            v_a[pos] = np.nan_to_num(sub["volume"].values.astype(np.float64), nan=0.0)
            amt_a[pos] = np.nan_to_num(sub["amount"].values.astype(np.float64), nan=0.0)
            t_a[pos] = sub["turnover_pct"].values.astype(np.float64)

            with np.errstate(divide="ignore", invalid="ignore"):
                ret = np.where((p_a > 0) & np.isfinite(c_a), np.log(np.clip(c_a / p_a, 0.75, 1.25)), 0.0)
                ogap = np.where((p_a > 0) & np.isfinite(o_a), np.log(np.clip(o_a / p_a, 0.80, 1.20)), 0.0)
                ibody = np.where((o_a > 0) & np.isfinite(c_a), np.log(np.clip(c_a / o_a, 0.80, 1.20)), 0.0)
                hlr = np.where((c_a > 0) & np.isfinite(h_a) & np.isfinite(l_a), np.clip((h_a - l_a) / c_a, 0.0, 0.30), 0.0)
                cloc = np.where((h_a > l_a + 1e-6), np.clip((c_a - l_a) / (h_a - l_a), 0.0, 1.0) - 0.5, 0.0)
                vwap = np.where((v_a > 0) & (amt_a > 0), amt_a / v_a, c_a)
                vbias = np.where((vwap > 0) & np.isfinite(c_a), np.log(np.clip(c_a / vwap, 0.85, 1.15)), 0.0)
                log_t = np.log1p(np.clip(np.nan_to_num(t_a, nan=0.0), 0.0, 80.0))
                log_amt = np.log1p(np.clip(amt_a / 1e7, 0.0, 5000.0))
                amihud = np.where(amt_a > 1e5, np.log1p(np.clip(np.abs(ret) / (amt_a / 1e8) * 100.0, 0.0, 50.0)), 0.0)
                fcap = np.where((t_a > 0.01) & (amt_a > 0), np.log(np.clip((amt_a / (t_a / 100.0)) / 1e8, 1.0, 50000.0)), np.nan)
                # Forward-fill fcap strictly causally
                s_fcap = pd.Series(fcap).ffill().fillna(4.0).values
                rel_mkt = ret - mkt_ret

            # Build 12 stationary channels of length n_d
            # Ch 7 & 8 are causally self-normalized per-window inside loop below!
            ch_mat = np.stack(
                [
                    ret * 20.0,         # 0: daily log return (scaled ~[-2, 2])
                    ogap * 30.0,        # 1: overnight gap
                    ibody * 25.0,       # 2: intraday body
                    hlr * 15.0,         # 3: high-low range
                    cloc * 2.0,         # 4: close location [-1, 1]
                    vbias * 40.0,       # 5: close vs VWAP
                    log_t,              # 6: log1p turnover (self-centered in window)
                    log_amt,            # 7: log1p amount (self-centered in window)
                    rel_mkt * 20.0,     # 8: daily market-neutral excess return
                    amihud,             # 9: daily illiquidity
                    (ret * log_t) * 10.0,  # 10: signed volume-return interaction
                    s_fcap,             # 11: log float mcap (centered in window)
                ],
                axis=1,
            ).astype(np.float32)

            k = len(ris)
            seq_arr = np.empty((k, SEQ_LEN, N_CH), dtype=np.float16)
            for j, ri in enumerate(ris):
                w = ch_mat[ri - SEQ_LEN + 1 : ri + 1].copy()
                # Strictly causal within-window centering for level channels (6=turn, 7=amt, 9=amihud, 11=fcap)
                for c_idx in (6, 7, 9):
                    mu = float(np.mean(w[:, c_idx]))
                    sd = float(np.std(w[:, c_idx])) + 0.15
                    w[:, c_idx] = np.clip((w[:, c_idx] - mu) / sd, -4.0, 4.0)
                w[:, 11] = np.clip((w[:, 11] - float(w[-1, 11])) * 10.0, -4.0, 4.0)
                seq_arr[j] = np.clip(np.nan_to_num(w, nan=0.0), -6.0, 6.0).astype(np.float16)

            out_ids.append(row_ids)
            out_seqs.append(seq_arr)
        except Exception:
            continue

    if not out_ids:
        return np.empty((0,), dtype=np.int32), np.empty((0, SEQ_LEN, N_CH), dtype=np.float16)
    return np.concatenate(out_ids), np.concatenate(out_seqs, axis=0)


def main() -> None:
    t0 = time.time()
    assert PANEL_PATH.exists(), f"Run research_full_market_pv_baseline.py first to build {PANEL_PATH}!"
    df = pd.read_parquet(PANEL_PATH)
    # Keep all tradable stocks with ADV20 >= 3000万 (100% covers U3 Mid-Small >=5000万, U4 Micro >=3000万, CSI800/1000!)
    # AND restrict dates to >= 2017-01-01 (5 full train years before 2022 OOS, compact ~380 MB pack!)
    df = df[(df["date"] >= "2017-01-01") & (df["adv20_wan"] >= 3000.0)].dropna(subset=["fwd5", "fwd10"]).reset_index(drop=True)
    print(f"[Pack] Filtered rows={len(df):,}, dates={df['date'].nunique()}, stocks={df['code'].nunique()}", flush=True)

    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    d2i = {d: i for i, d in enumerate(open_days)}

    # Market daily return (CSI 1000 proxy for broad small/mid market neutral channel)
    b1000 = pd.read_parquet(VAR_DIR / "daily" / "000852.SH.parquet", columns=["date", "open", "close", "preclose"])
    b1000["dstr"] = pd.to_datetime(b1000["date"]).dt.strftime("%Y-%m-%d")
    b1000 = b1000.sort_values("dstr").set_index("dstr").reindex(open_days)
    mkt_ret = np.where((b1000["preclose"].values > 0) & np.isfinite(b1000["close"].values),
                       np.log(np.clip(b1000["close"].values / b1000["preclose"].values, 0.85, 1.15)), 0.0)

    # Sort panel by (date, code) so every date is a contiguous slice!
    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    dates = sorted(df["date"].unique().tolist())
    codes = sorted(df["code"].unique().tolist())
    date_to_id = {d: i for i, d in enumerate(dates)}
    code_to_id = {c: i for i, c in enumerate(codes)}

    # Cross-sectionally rank-normalize the 35 tabular features per date (zero look-ahead!)
    print("[Pack] Rank-normalizing 35 tabular features per date...", flush=True)
    tab_x = np.zeros((len(df), len(FEATURE_COLS)), dtype=np.float32)
    for d, g_idx in df.groupby("date", sort=False).groups.items():
        idx_arr = np.asarray(g_idx, dtype=np.int64)
        arr = df.loc[idx_arr, FEATURE_COLS].values.astype(np.float64)
        n = len(idx_arr)
        out = np.zeros((n, len(FEATURE_COLS)), dtype=np.float32)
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
        tab_x[idx_arr] = out

    # Group row indices by stock for parallel 40-day sequence extraction
    jobs: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for c_full, g_idx in df.groupby("code", sort=False).groups.items():
        idx_arr = np.asarray(g_idx, dtype=np.int32)
        ris = df.loc[idx_arr, "ri"].values.astype(np.int32)
        jobs.append((str(c_full), ris, idx_arr))

    n_workers = min(6, max(2, (os.cpu_count() or 4) // 3))
    chunk_sz = 300
    chunks = [jobs[i : i + chunk_sz] for i in range(0, len(jobs), chunk_sz)]
    seq_x = np.zeros((len(df), SEQ_LEN, N_CH), dtype=np.float16)
    mp_ctx = multiprocessing.get_context("spawn")
    filled = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        futs = [pool.submit(_extract_seq_chunk, (ch, open_days, mkt_ret)) for ch in chunks]
        for f in futs:
            rids, sarr = f.result()
            if len(rids):
                seq_x[rids] = sarr
                filled += len(rids)
    print(f"[Pack] Extracted {filled:,}/{len(df):,} 40d×12ch sequences in {time.time()-t0:.1f}s", flush=True)

    # Exact T+1 open -> T+H+1 open benchmark arrays aligned to `dates`
    def _bench_arr(idx_code: str) -> Tuple[np.ndarray, np.ndarray]:
        bdf = pd.read_parquet(VAR_DIR / "daily" / f"{idx_code}.parquet", columns=["date", "open", "close", "preclose"])
        bdf["dstr"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
        bdf = bdf.sort_values("dstr").set_index("dstr").reindex(open_days)
        c = bdf["close"].values.astype(np.float64)
        o = bdf["open"].values.astype(np.float64)
        p = bdf["preclose"].values.astype(np.float64)
        dr = np.where((p > 0) & np.isfinite(c), c / p - 1.0, 0.0)
        tri = np.cumprod(1.0 + dr)
        r5 = np.zeros(len(dates), dtype=np.float32)
        r10 = np.zeros(len(dates), dtype=np.float32)
        for di, gd in enumerate(dates):
            ent = d2i[gd] + 1
            for h, arr_o in ((5, r5), (10, r10)):
                xi = ent + h
                if xi < len(open_days) and o[ent] > 0 and p[xi] > 0 and o[xi] > 0:
                    arr_o[di] = float((c[ent] / o[ent]) * (tri[xi - 1] / tri[ent]) * (o[xi] / p[xi]) - 1.0)
        return r5, r10

    b300_5, b300_10 = _bench_arr("000300.SH")
    b500_5, b500_10 = _bench_arr("000905.SH")
    b1000_5, b1000_10 = _bench_arr("000852.SH")

    # Strict PIT CSI-1000 proxy (non-CSI800 top 1000 by daily float mcap -> exact 10-year #801..#1800 coverage!)
    non800_m = df["in_800"] == 0
    df["non800_rk"] = df.loc[non800_m].groupby("date")["fcap_yi"].rank(ascending=False, method="first")
    in_1000_pit = ((df["in_800"] == 0) & (df["non800_rk"] <= 1000.0)).astype(np.int8).values

    np.savez_compressed(
        OUT_PACK,
        seq_x=seq_x,
        tab_x=tab_x.astype(np.float16),
        date_idx=df["date"].map(date_to_id).values.astype(np.int16),
        code_idx=df["code"].map(code_to_id).values.astype(np.int16),
        fwd5=df["fwd5"].values.astype(np.float32),
        fwd10=df["fwd10"].values.astype(np.float32),
        fcap_yi=df["fcap_yi"].values.astype(np.float32),
        fcap_q=df["fcap_q"].values.astype(np.float32),
        adv20_wan=df["adv20_wan"].values.astype(np.float32),
        in_800=df["in_800"].values.astype(np.int8),
        in_1000=in_1000_pit,
        dates=np.array(dates),
        codes=np.array(codes),
        feature_cols=np.array(FEATURE_COLS),
        bm800_5=(0.5 * b300_5 + 0.5 * b500_5).astype(np.float32),
        bm800_10=(0.5 * b300_10 + 0.5 * b500_10).astype(np.float32),
        bm1000_5=b1000_5,
        bm1000_10=b1000_10,
    )
    sz_mb = OUT_PACK.stat().st_size / (1024 * 1024)
    print(f"[Pack Saved] {OUT_PACK} ({sz_mb:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
