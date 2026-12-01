"""
Empirical Audit of Intra-Window Volatility Rules (Stop-Loss / Take-Profit / Macro Brake)
========================================================================================
Directly answers: During a 10-trading-day hold in U3 O6, if a stock surges (+15%/+20%/+25%)
or plunges (-8%/-10%/-12%) between weekly rebalances, should we exit early (at next-day open!)
or wait for the scheduled rebalance window?
Strictly uses next-day open execution (T_trigger + 1 open, respecting limit-down locks) across
real 2022-2026 daily price paths of the O6 Top-25 holdings!
"""
from __future__ import annotations

import pathlib
import time
import warnings
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.research_u3_ablation_suite import (
    FUND_11,
    PANEL_PATH,
    PV_34_PURE,
    VAR_DIR,
    _cs_rank_z,
    _load_bench_fwd,
    attach_strict_pit_fundamentals,
    fit_quarterly_preds,
)


def _load_daily_paths(codes: List[str], open_days: List[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    d2i = {d: i for i, d in enumerate(open_days)}
    n_d = len(open_days)
    out = {}
    for code in codes:
        fp = VAR_DIR / "daily" / f"{code}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp, columns=["date", "open", "close", "preclose", "amount", "tradestatus"])
        df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        idx = df["dstr"].map(d2i).dropna()
        pos = idx.values.astype(int)
        sub = df.loc[idx.index]
        o_a = np.full(n_d, np.nan); c_a = np.full(n_d, np.nan); p_a = np.full(n_d, np.nan)
        ts_a = np.zeros(n_d, dtype=np.int8)
        o_a[pos] = sub["open"].values.astype(np.float64)
        c_a[pos] = sub["close"].values.astype(np.float64)
        p_a[pos] = sub["preclose"].values.astype(np.float64)
        ts_a[pos] = np.nan_to_num(sub["tradestatus"].values, nan=0).astype(np.int8)
        with np.errstate(divide="ignore", invalid="ignore"):
            dr = np.where((p_a > 0) & np.isfinite(c_a), c_a / p_a - 1.0, 0.0)
        tri = np.cumprod(1.0 + np.clip(dr, -0.25, 0.25))
        out[code] = (o_a, c_a, p_a, tri)
    return out


def _eval_rule(
    cohorts: List[Tuple[str, int, List[str], float]],
    paths: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_d: int,
    sl_th: float = -9.9,   # e.g. -0.10 means close cum_ret <= -10% triggers exit at NEXT DAY OPEN
    tp_th: float = +9.9,   # e.g. +0.20 means close cum_ret >= +20% triggers exit at NEXT DAY OPEN
    cost_rt: float = 0.0015,
    csi1000_below_ma20: Optional[np.ndarray] = None,
    brake_scale: float = 1.0,
) -> Dict[str, float]:
    p_rets, bm_rets, trig_sl, trig_tp, tot_pos = [], [], 0, 0, 0
    for d, ri, picked_codes, bm_r in cohorts:
        ent = ri + 1
        sched_exit = ent + 10
        if sched_exit + 5 >= n_d:
            continue
        pos_rets = []
        for code in picked_codes:
            if code not in paths:
                continue
            o_a, c_a, p_a, tri = paths[code]
            if not (np.isfinite(o_a[ent]) and o_a[ent] > 0 and np.isfinite(c_a[ent])):
                continue
            tot_pos += 1
            lim_th = 0.190 if code[:3] in ("300", "301", "688", "689") else 0.094
            exit_i = sched_exit
            early_tag = None
            # Check end-of-day cumulative return on days ent .. sched_exit - 2 -> if breached, exit next day open!
            for day_k in range(ent, sched_exit - 1):
                if not np.isfinite(c_a[day_k]):
                    continue
                cum_r = (c_a[ent] / o_a[ent]) * (tri[day_k] / tri[ent]) - 1.0
                if cum_r <= sl_th:
                    exit_i = day_k + 1
                    early_tag = "SL"
                    break
                if cum_r >= tp_th:
                    exit_i = day_k + 1
                    early_tag = "TP"
                    break
            # Respect limit-down / suspension on exit_i
            for sh in range(6):
                xi = exit_i + sh
                if xi < n_d and np.isfinite(o_a[xi]) and o_a[xi] > 0 and p_a[xi] > 0:
                    if (o_a[xi] / p_a[xi] - 1.0) > -lim_th:
                        exit_i = xi
                        break
            if not (exit_i < n_d and np.isfinite(o_a[exit_i]) and o_a[exit_i] > 0 and p_a[exit_i] > 0):
                continue
            r_mid = (tri[exit_i - 1] / tri[ent]) if (exit_i - 1 > ent) else 1.0
            ret = (c_a[ent] / o_a[ent]) * r_mid * (o_a[exit_i] / p_a[exit_i]) - 1.0
            if not np.isfinite(ret) or ret < -0.75 or ret > 2.5:
                continue
            if early_tag == "SL":
                trig_sl += 1
            elif early_tag == "TP":
                trig_tp += 1
            # Extra cost if exited early (cash sits idle until scheduled rebalance, then re-buys -> extra 0.5x cost)
            extra_c = cost_rt * 0.50 if early_tag else 0.0
            pos_rets.append(ret - cost_rt * 0.48 - extra_c)
        if not pos_rets:
            continue
        w = brake_scale if (csi1000_below_ma20 is not None and csi1000_below_ma20[ri]) else 1.0
        p_rets.append(w * float(np.mean(pos_rets)))
        bm_rets.append(bm_r)

    pa, ba = np.array(p_rets), np.array(bm_rets)
    ex = pa - ba
    yrs = len(pa) / 24.2
    cagr_p = (float(np.prod(1.0 + pa)) ** (1.0 / yrs) - 1.0) * 100.0
    cagr_b = (float(np.prod(1.0 + ba)) ** (1.0 / yrs) - 1.0) * 100.0
    nav = np.cumprod(1.0 + pa)
    mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0)) * 100.0
    ir = float((np.mean(ex) / (np.std(ex, ddof=1) + 1e-9)) * np.sqrt(24.2))
    return {
        "cagr_abs": round(cagr_p, 1),
        "ex_bm": round(cagr_p - cagr_b, 1),
        "ir_bm": round(ir, 2),
        "mdd": round(mdd, 1),
        "sl_rate_pct": round(trig_sl / max(1, tot_pos) * 100.0, 1),
        "tp_rate_pct": round(trig_tp / max(1, tot_pos) * 100.0, 1),
    }


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(PANEL_PATH)
    u3 = df[(df["fcap_yi"] >= 20.0) & (df["fcap_yi"] <= 250.0) & (df["adv20_wan"] >= 5000.0)].copy()
    del df
    u3 = attach_strict_pit_fundamentals(u3)

    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    d2i = {d: i for i, d in enumerate(open_days)}
    all_dates = sorted(u3["date"].unique().tolist())
    bm_map = _load_bench_fwd(open_days, all_dates)

    # CSI 1000 MA20 regime indicator (strictly <= ri)
    bm_df = pd.read_parquet(VAR_DIR / "daily" / "000852.SH.parquet", columns=["date", "close"])
    bm_df["dstr"] = pd.to_datetime(bm_df["date"]).dt.strftime("%Y-%m-%d")
    bm_df = bm_df.sort_values("dstr").set_index("dstr").reindex(open_days)
    bm_c = bm_df["close"].ffill().values.astype(float)
    ma20 = pd.Series(bm_c).rolling(20).mean().values
    ma60 = pd.Series(bm_c).rolling(60).mean().values
    below_ma20 = bm_c < ma20
    below_ma60 = bm_c < ma60

    feat_45 = PV_34_PURE + FUND_11
    groups = {d: g.dropna(subset=["fwd10"]).reset_index(drop=True) for d, g in u3.groupby("date")}
    v_dates = [d for d in all_dates if d in groups and len(groups[d]) >= 100]
    bd = {d: (groups[d], _cs_rank_z(groups[d][feat_45].values), (pd.Series(groups[d]["fwd10"].values).rank(pct=True).values - 0.5).astype(np.float32)) for d in v_dates}

    # Fast 2022-2026 OOS predictions using LGBM on exact 45 features
    preds = fit_quarterly_preds(bd, v_dates, "2022-01-01", "lgb")
    oos_d = [d for d in v_dates if d >= "2022-01-01"]

    # Build Phase 0 + Phase 1 cohorts & collect unique stock codes
    cohorts_p0, cohorts_p1 = [], []
    all_codes = set()
    for ph, target_list in [(0, cohorts_p0), (1, cohorts_p1)]:
        prev_h = set()
        prev_s: Dict[str, float] = {}
        for d in oos_d[ph::2]:
            g = bd[d][0]
            rp = preds[d]
            codes = g["code"].values
            inds = g["ind"].values
            p = np.array([0.60 * float(rp[i]) + 0.40 * prev_s.get(str(codes[i]), float(rp[i])) for i in range(len(codes))]) if prev_s else rp
            prev_s = {str(codes[i]): float(p[i]) for i in range(len(codes))}
            ord_i = np.argsort(p)[::-1]
            bc = set(codes[ord_i[:62]].tolist())
            picked, icnt = [], {}
            for i in ord_i:
                if len(picked) >= 25: break
                if codes[i] in prev_h and codes[i] in bc and icnt.get(str(inds[i]), 0) < 5:
                    picked.append(int(i)); icnt[str(inds[i])] = icnt.get(str(inds[i]), 0) + 1
            ps = set(picked)
            for i in ord_i:
                if len(picked) >= 25: break
                if int(i) not in ps and icnt.get(str(inds[i]), 0) < 5:
                    picked.append(int(i)); ps.add(int(i)); icnt[str(inds[i])] = icnt.get(str(inds[i]), 0) + 1
            pcodes = [str(codes[i]) for i in picked]
            prev_h = set(pcodes)
            all_codes.update(pcodes)
            target_list.append((d, d2i[d], pcodes, bm_map[d][1]))

    paths = _load_daily_paths(sorted(all_codes), open_days)
    print(f"[Loaded {len(paths)} unique holding daily paths in {time.time()-t0:.1f}s]\n", flush=True)

    tests = [
        ("0_Base_NoIntraExit (到期再调·无盘中止损止盈)", -9.9, +9.9, None, 1.0),
        ("1_StopLoss_-8% (个股跌8%次日开盘止损)", -0.08, +9.9, None, 1.0),
        ("2_StopLoss_-10% (个股跌10%次日开盘止损)", -0.10, +9.9, None, 1.0),
        ("3_StopLoss_-15% (个股跌15%极端止损)", -0.15, +9.9, None, 1.0),
        ("4_TakeProfit_+15% (个股暴涨15%次日开盘止盈)", -9.9, +0.15, None, 1.0),
        ("5_TakeProfit_+20% (个股暴涨20%次日开盘止盈)", -9.9, +0.20, None, 1.0),
        ("6_TakeProfit_+25% (个股暴涨25%次日开盘止盈)", -9.9, +0.25, None, 1.0),
        ("7_Combo_SL-12%_TP+20%", -0.12, +0.20, None, 1.0),
        ("8_MacroBrake_CSI1000<MA20减半仓", -9.9, +9.9, below_ma20, 0.5),
        ("9_MacroBrake_CSI1000<MA60减半仓", -9.9, +9.9, below_ma60, 0.5),
    ]
    print("=" * 114)
    print("INTRA-10-DAY VOLATILITY RULE AUDIT | U3 O6 (45 Features) | 2022-2026 DUAL-TRANCHE STRICT NEXT-OPEN EXEC")
    print("=" * 114)
    for lbl, sl, tp, m_arr, sc in tests:
        r0 = _eval_rule(cohorts_p0, paths, len(open_days), sl, tp, 0.0015, m_arr, sc)
        r1 = _eval_rule(cohorts_p1, paths, len(open_days), sl, tp, 0.0015, m_arr, sc)
        cagr = 0.5 * (r0["cagr_abs"] + r1["cagr_abs"])
        ex = 0.5 * (r0["ex_bm"] + r1["ex_bm"])
        ir = 0.5 * (r0["ir_bm"] + r1["ir_bm"])
        mdd = 0.5 * (r0["mdd"] + r1["mdd"])
        slr = 0.5 * (r0["sl_rate_pct"] + r1["sl_rate_pct"])
        tpr = 0.5 * (r0["tp_rate_pct"] + r1["tp_rate_pct"])
        print(f"  {lbl:44s} | 绝对={cagr:+5.1f}% 超基准={ex:+5.1f}%(IR={ir:4.2f}) MDD={mdd:+5.1f}% | 触发率: SL={slr:4.1f}% TP={tpr:4.1f}%")


if __name__ == "__main__":
    main()
