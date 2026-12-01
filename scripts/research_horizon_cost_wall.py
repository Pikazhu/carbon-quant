"""
Empirical Higher-Frequency Horizon & Cost-Wall Audit (H = 1d, 2d, 3d, 5d, 10d, 20d)
===================================================================================
Answers with hard A-share data (U3_MIDSMALL_LIQ, 2022-2026 strict OOS, T+1 open -> T+H+1 open,
limit-up blocked, limit-down rolled):
  - Does trading faster (every 1d / 2d / 3d) generate MORE gross alpha?
  - How brutally does the A-share fee + slippage wall (0.15% retail / 0.22% stress, T+1 rule)
    eat that gross alpha as holding horizon shrinks?
  - Where is the exact mathematical peak of NET excess return and NET IR for a 1M RMB account?
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import pathlib
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

VAR_DIR = pathlib.Path(r"E:\quantroot\var\data")
OUT_JSON = pathlib.Path(r"e:\carbon量化\data_store\ml_models\a100_pv_dl\u3_horizon_cost_wall.json")
HORIZONS = [1, 2, 3, 5, 10, 20]

FAST_FEATS = [
    "ret_1d", "ret_2d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "dd20", "rebound_low20", "log_turn_3d", "log_turn_5d", "log_turn_20d", "turn_ratio_5_20",
    "amihud_20d", "ogap_1d", "ogap_5d", "ibody_1d", "ibody_5d", "cloc_5d",
    "vbias_1d", "vbias_5d", "vol_20d", "hlr_5d", "log_fcap",
]


def _roll_mean(a: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(a, nan=0.0))])
    cnt = np.concatenate([[0.0], np.cumsum(np.isfinite(a).astype(np.float64))])
    s = c[w:] - c[:-w]
    k = cnt[w:] - cnt[:-w]
    out = np.full(len(a), np.nan, dtype=np.float64)
    out[w - 1 :] = np.where(k >= max(1, w // 2), s / np.maximum(k, 1.0), np.nan)
    return out


def _roll_std(a: np.ndarray, w: int) -> np.ndarray:
    m1 = _roll_mean(a, w)
    m2 = _roll_mean(a * a, w)
    return np.sqrt(np.maximum(0.0, m2 - m1 * m1))


def _worker_daily(args: Tuple[List[str], List[str], np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    codes, open_days, emit_ris = args
    d2i = {d: i for i, d in enumerate(open_days)}
    n_d = len(open_days)
    daily_dir = VAR_DIR / "daily"

    ri_list, feat_list, fwd_list, code_list = [], [], [], []
    for code_full in codes:
        c6 = code_full[:6]
        if code_full.startswith(("000300", "000905", "000852", "000016", "399006", "000688", "000985")) or code_full.endswith(".BJ"):
            continue
        if not c6.startswith(("000", "001", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689")):
            continue
        fp = daily_dir / f"{code_full}.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp, columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount", "turnover_pct", "tradestatus", "is_st"])
            if len(df) < 100:
                continue
            df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            idx_pos = df["dstr"].map(d2i).dropna()
            if len(idx_pos) < 100:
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
                dr_c = np.where(np.isfinite(dr), np.clip(dr, -0.25, 0.25), 0.0)
                tri = np.cumprod(1.0 + dr_c)
                fcap_yi = np.where((t_a > 0.01) & (amt_a > 0), (amt_a / (t_a / 100.0)) / 1e8, np.nan)
                vwap = np.where((v_a > 0) & (amt_a > 0), amt_a / v_a, c_a)
                ogap = np.where((p_a > 0) & np.isfinite(o_a), o_a / p_a - 1.0, np.nan)
                ibody = np.where((o_a > 0) & np.isfinite(c_a), c_a / o_a - 1.0, np.nan)
                hlr = np.where((c_a > 0) & np.isfinite(h_a) & np.isfinite(l_a), (h_a - l_a) / c_a, np.nan)
                cloc = np.where((h_a > l_a + 1e-6), (c_a - l_a) / (h_a - l_a), 0.5)
                vbias = np.where((vwap > 0) & np.isfinite(c_a), c_a / vwap - 1.0, 0.0)
                amihud = np.where(amt_a > 1e5, np.abs(dr_c) / (amt_a / 1e8), np.nan)

            adv20_wan = _roll_mean(amt_a, 20) / 1e4
            fcap5 = _roll_mean(fcap_yi, 5)
            t3 = _roll_mean(t_a, 3)
            t5 = _roll_mean(t_a, 5)
            t20 = _roll_mean(t_a, 20)
            am20 = _roll_mean(amihud, 20)
            og5 = _roll_mean(ogap, 5)
            ib5 = _roll_mean(ibody, 5)
            cl5 = _roll_mean(cloc, 5)
            vb5 = _roll_mean(vbias, 5)
            vol20 = _roll_std(dr_c, 20)
            hlr5 = _roll_mean(hlr, 5)

            lim_th = 0.190 if c6.startswith(("300", "301", "688", "689")) else 0.094

            # Vectorized U3 eligibility filter on emit_ris
            cand = emit_ris[(emit_ris >= max(65, first_pos + 60)) & (emit_ris + 26 < n_d)]
            if len(cand) == 0:
                continue
            ok = (
                (st_a[cand] == 0) & (ts_a[cand] == 1) & (amt_a[cand] > 0)
                & (st_a[cand + 1] == 0) & (ts_a[cand + 1] == 1) & (amt_a[cand + 1] > 0)
                & np.isfinite(o_a[cand + 1]) & (p_a[cand + 1] > 0)
                & ((o_a[cand + 1] / p_a[cand + 1] - 1.0) < lim_th)
                & (adv20_wan[cand] >= 5000.0) & (fcap5[cand] >= 20.0) & (fcap5[cand] <= 250.0)
            )
            cand = cand[ok]
            if len(cand) == 0:
                continue

            for ri in cand:
                ent = int(ri) + 1
                # Compute executable T+1 open -> T+H+1 open for all 6 horizons
                fwds = np.empty(len(HORIZONS), dtype=np.float32)
                valid_all = True
                for hi, h in enumerate(HORIZONS):
                    xi = ent + h
                    found = False
                    for sh in range(6):
                        xj = xi + sh
                        if xj >= n_d:
                            break
                        if ts_a[xj] == 1 and amt_a[xj] > 0 and np.isfinite(o_a[xj]) and p_a[xj] > 0:
                            if (o_a[xj] / p_a[xj] - 1.0) > -lim_th:
                                xi = xj
                                found = True
                                break
                    if not found or o_a[ent] <= 0 or p_a[xi] <= 0:
                        valid_all = False
                        break
                    r_ent = c_a[ent] / o_a[ent]
                    r_mid = (tri[xi - 1] / tri[ent]) if (xi - 1 > ent) else 1.0
                    r_xg = o_a[xi] / p_a[xi]
                    val = r_ent * r_mid * r_xg - 1.0
                    if not np.isfinite(val) or val < -0.75 or val > 2.5:
                        valid_all = False
                        break
                    fwds[hi] = float(val)
                if not valid_all:
                    continue

                t_ri = tri[ri]
                w20 = tri[ri - 19 : ri + 1]
                fv = np.array([
                    dr_c[ri],
                    t_ri / tri[ri - 2] - 1.0,
                    t_ri / tri[ri - 3] - 1.0,
                    t_ri / tri[ri - 5] - 1.0,
                    t_ri / tri[ri - 10] - 1.0,
                    t_ri / tri[ri - 20] - 1.0,
                    t_ri / tri[ri - 60] - 1.0,
                    t_ri / float(np.max(w20)) - 1.0,
                    t_ri / float(np.min(w20)) - 1.0,
                    math.log1p(max(0.0, float(t3[ri]))) if np.isfinite(t3[ri]) else 0.0,
                    math.log1p(max(0.0, float(t5[ri]))) if np.isfinite(t5[ri]) else 0.0,
                    math.log1p(max(0.0, float(t20[ri]))) if np.isfinite(t20[ri]) else 0.0,
                    (float(t5[ri]) / (float(t20[ri]) + 1e-4)) if (np.isfinite(t5[ri]) and np.isfinite(t20[ri])) else 1.0,
                    math.log1p(max(0.0, float(am20[ri]) * 100.0)) if np.isfinite(am20[ri]) else 0.0,
                    float(ogap[ri]) if np.isfinite(ogap[ri]) else 0.0,
                    float(og5[ri]) if np.isfinite(og5[ri]) else 0.0,
                    float(ibody[ri]) if np.isfinite(ibody[ri]) else 0.0,
                    float(ib5[ri]) if np.isfinite(ib5[ri]) else 0.0,
                    float(cl5[ri]) if np.isfinite(cl5[ri]) else 0.5,
                    float(vbias[ri]) if np.isfinite(vbias[ri]) else 0.0,
                    float(vb5[ri]) if np.isfinite(vb5[ri]) else 0.0,
                    float(vol20[ri]) if np.isfinite(vol20[ri]) else 0.02,
                    float(hlr5[ri]) if np.isfinite(hlr5[ri]) else 0.03,
                    math.log(max(1.0, float(fcap5[ri]))),
                ], dtype=np.float32)
                ri_list.append(int(ri))
                feat_list.append(fv)
                fwd_list.append(fwds)
                code_list.append(code_full)
        except Exception:
            continue
    if not ri_list:
        return np.empty(0, np.int32), np.empty((0, len(FAST_FEATS)), np.float32), np.empty((0, len(HORIZONS)), np.float32), np.empty(0, dtype="U12")
    return np.array(ri_list, np.int32), np.vstack(feat_list), np.vstack(fwd_list), np.array(code_list, dtype="U12")


def _cs_rank_z(arr: np.ndarray) -> np.ndarray:
    n, d = arr.shape
    out = np.zeros((n, d), dtype=np.float32)
    for j in range(d):
        col = np.nan_to_num(arr[:, j].astype(np.float64), nan=0.0)
        order = np.argsort(col)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = (np.arange(n) + 0.5) / n
        out[:, j] = ((ranks - 0.5) * 3.4641016).astype(np.float32)
    return out


def _load_bench_daily(open_days: List[str]) -> Dict[int, Dict[int, float]]:
    df = pd.read_parquet(VAR_DIR / "daily" / "000852.SH.parquet", columns=["date", "open", "close", "preclose"])
    df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("dstr").set_index("dstr").reindex(open_days)
    c, o, p = df["close"].values.astype(float), df["open"].values.astype(float), df["preclose"].values.astype(float)
    dr = np.where((p > 0) & np.isfinite(c), c / p - 1.0, 0.0)
    tri = np.cumprod(1.0 + dr)
    out: Dict[int, Dict[int, float]] = {h: {} for h in HORIZONS}
    for ri in range(len(open_days) - 25):
        ent = ri + 1
        if not (o[ent] > 0 and np.isfinite(c[ent])):
            continue
        for h in HORIZONS:
            xi = ent + h
            if p[xi] > 0 and o[xi] > 0:
                r_mid = (tri[xi - 1] / tri[ent]) if (xi - 1 > ent) else 1.0
                out[h][ri] = float((c[ent] / o[ent]) * r_mid * (o[xi] / p[xi]) - 1.0)
    return out


def main() -> None:
    t0 = time.time()
    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2018-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    tr_start_ri = next(i for i, d in enumerate(open_days) if d >= "2019-01-01")
    oos_start_ri = next(i for i, d in enumerate(open_days) if d >= "2022-01-01")
    end_ri = len(open_days) - 27

    # Weekly dates for 2019-2021 training + EVERY trading day for 2022-2026 OOS!
    train_only = list(range(tr_start_ri, oos_start_ri, 5))
    oos_daily = list(range(oos_start_ri, end_ri))
    emit_ris = np.array(sorted(set(train_only + oos_daily)), dtype=np.int32)
    print(f"[1/3] Building daily U3 panel ({len(emit_ris)} dates: weekly 2019-2021 + daily 2022-2026)...", flush=True)

    all_files = sorted(p.stem for p in (VAR_DIR / "daily").glob("*.parquet"))
    batches = [all_files[i : i + 250] for i in range(0, len(all_files), 250)]
    n_workers = min(12, max(2, (os.cpu_count() or 4) - 4))
    mp_ctx = multiprocessing.get_context("spawn")
    ris_all, X_all, Y_all, C_all = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        for r, x, y, c in pool.map(_worker_daily, [(b, open_days, emit_ris) for b in batches]):
            if len(r):
                ris_all.append(r); X_all.append(x); Y_all.append(y); C_all.append(c)
    ris = np.concatenate(ris_all)
    X_raw = np.vstack(X_all)
    Y_raw = np.vstack(Y_all)
    C_raw = np.concatenate(C_all)
    del ris_all, X_all, Y_all, C_all
    print(f"  Built {len(ris):,} daily U3 rows in {time.time()-t0:.1f}s!", flush=True)

    # Index by ri cleanly
    order_ri = np.argsort(ris, kind="mergesort")
    ris, X_raw, Y_raw, C_raw = ris[order_ri], X_raw[order_ri], Y_raw[order_ri], C_raw[order_ri]
    uniq_ri, split_idx = np.unique(ris, return_index=True)
    slices = np.append(split_idx, len(ris))
    by_ri: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k, ri in enumerate(uniq_ri):
        a, b = int(slices[k]), int(slices[k + 1])
        if b - a < 100:
            continue
        by_ri[int(ri)] = (_cs_rank_z(X_raw[a:b]), Y_raw[a:b], C_raw[a:b])
    del X_raw, Y_raw, C_raw

    bm_daily = _load_bench_daily(open_days)
    valid_ris = sorted(by_ri.keys())
    train_pool = [r for r in valid_ris if r % 5 == (tr_start_ri % 5) or r < oos_start_ri]
    oos_ris = [r for r in valid_ris if r >= oos_start_ri]

    print(f"[2/3] Evaluating H = {HORIZONS} strictly OOS (2022-2026, T+1 open -> T+H+1 open)...", flush=True)
    results: Dict[str, Any] = {}
    print("\n" + "=" * 130)
    print("PILLAR C: HIGHER-FREQUENCY HORIZON & COST-WALL CURVE | U3_MIDSMALL_LIQ | 2022-2026 STRICT OOS | Top-25")
    print("=" * 130)

    for hi, H in enumerate(HORIZONS):
        # Train quarterly rolling LightGBM on weekly past cross-sections with strict 22-trading-day embargo!
        rebal_ris = oos_ris[::H]
        preds: Dict[int, np.ndarray] = {}
        est = None
        last_fit_ri = -9999
        for ri in rebal_ris:
            if est is None or (ri - last_fit_ri) >= 60:
                tr_ris = [r for r in train_pool if (ri - 760) <= r <= (ri - 22)]
                X_tr = np.vstack([by_ri[r][0] for r in tr_ris])
                y_list = []
                for r in tr_ris:
                    yv = by_ri[r][1][:, hi]
                    ord_y = np.argsort(yv)
                    rk = np.empty(len(yv), dtype=np.float32)
                    rk[ord_y] = ((np.arange(len(yv)) + 0.5) / len(yv)) - 0.5
                    y_list.append(rk)
                y_tr = np.concatenate(y_list)
                est = lgb.LGBMRegressor(
                    n_estimators=120, max_depth=4, num_leaves=15, learning_rate=0.04,
                    subsample=0.8, colsample_bytree=0.75, min_child_samples=120, reg_lambda=15.0,
                    n_jobs=-1, force_col_wise=True, verbose=-1, random_state=42 + H,
                ).fit(X_tr, y_tr)
                last_fit_ri = ri
            p = est.predict(by_ri[ri][0])
            preds[ri] = (p - np.mean(p)) / (np.std(p) + 1e-8)

        # Evaluate BOTH Pure Rotation (buf=1.0, ema=1.0) AND Low-Turnover Optimized (buf=2.5, ema=0.60)
        for mode_lbl, buf_m, ema_a in [("PureRot", 1.0, 1.0), ("LowTO_EMA", 2.5, 0.60)]:
            prev_h: set = set()
            prev_s: Dict[str, float] = {}
            ics, g_rets, bm_rets, tos = [], [], [], []
            for ri in rebal_ris:
                rp = preds[ri]
                _, ymat, codes = by_ri[ri]
                yv = ymat[:, hi].astype(np.float64)
                if ema_a < 0.99 and prev_s:
                    p = np.array([ema_a * float(rp[i]) + (1.0 - ema_a) * prev_s.get(str(codes[i]), float(rp[i])) for i in range(len(codes))])
                else:
                    p = rp
                prev_s = {str(codes[i]): float(p[i]) for i in range(len(codes))}
                ic = float(spearmanr(p, yv).statistic)
                if math.isfinite(ic):
                    ics.append(ic)
                ord_i = np.argsort(p)[::-1]
                if buf_m > 1.05 and prev_h:
                    bc = set(codes[ord_i[: min(len(ord_i), int(25 * buf_m))]].tolist())
                    kept = [i for i in ord_i if codes[i] in prev_h and codes[i] in bc][:25]
                    ks = set(kept)
                    fill = [i for i in ord_i if i not in ks][: max(0, 25 - len(kept))]
                    pk = np.array(kept + fill, dtype=int)
                else:
                    pk = ord_i[:25]
                ch = set(codes[pk].tolist())
                to = 1.0 if not prev_h else len(ch - prev_h) / float(len(ch))
                prev_h = ch
                g_rets.append(float(np.mean(yv[pk])))
                bm_rets.append(float(bm_daily[H].get(ri, 0.0)))
                tos.append(to)

            ga, ba, toa = np.array(g_rets), np.array(bm_rets), np.array(tos)
            ppy = 242.0 / float(H)
            yrs = len(ga) / ppy

            def _cagr(a: np.ndarray) -> float:
                return (float(np.prod(1.0 + np.clip(a, -0.95, 2.0))) ** (1.0 / max(yrs, 0.2)) - 1.0) * 100.0

            def _ir(a: np.ndarray, b: np.ndarray) -> float:
                ex = a - b
                return float((np.mean(ex) / (np.std(ex, ddof=1) + 1e-9)) * math.sqrt(ppy))

            gross_ex = _cagr(ga) - _cagr(ba)
            net15 = ga - 0.0015 * toa
            net22 = ga - 0.0022 * toa
            ex15 = _cagr(net15) - _cagr(ba)
            ex22 = _cagr(net22) - _cagr(ba)
            ann_to_x = float(np.mean(toa)) * ppy
            cost_drag15 = ann_to_x * 0.15
            cost_drag22 = ann_to_x * 0.22
            rec = {
                "horizon_days": H, "mode": mode_lbl, "rebal_per_yr": round(ppy, 1),
                "ic": round(float(np.mean(ics)), 4),
                "ann_to_x": round(ann_to_x, 1),
                "gross_ex_bm": round(gross_ex, 1),
                "cost_drag_015": round(cost_drag15, 1),
                "net_ex_015": round(ex15, 1), "ir_015": round(_ir(net15, ba), 2),
                "net_ex_022": round(ex22, 1), "ir_022": round(_ir(net22, ba), 2),
            }
            results[f"H{H}_{mode_lbl}"] = rec
            print(
                f"  H={H:2d}d ({mode_lbl:9s}) | 年调仓={ppy:5.1f}次 | IC={rec['ic']:+.4f} | 年换手={ann_to_x:5.1f}倍 | "
                f"扣费前毛超额={gross_ex:+6.1f}% | 0.15%年费损={cost_drag15:5.1f}% | "
                f"净超额@0.15%={ex15:+6.1f}%(IR={rec['ir_015']:+5.2f}) | 净超额@0.22%={ex22:+6.1f}%(IR={rec['ir_022']:+5.2f})",
                flush=True,
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[3/3 DONE] Saved horizon cost-wall report to {OUT_JSON} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
