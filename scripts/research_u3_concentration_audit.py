"""
Empirical Concentration Audit (Top-3 / Top-5 / Top-8 / Top-10 / Top-25) for U3 O6 Champion
========================================================================================
Directly measures how concentrating the O6 4-model ensemble down to 3-5 stocks affects:
  - 8-Year (2019-2026) & 5-Year (2022-2026) CAGR, Excess vs CSI 1000, IR, MDD, 2024 Q1 Crash
  - Single-period 10-day return distribution (Mean, Median, P10, P25, P75, P90, Worst Period, Win Rate)
  - Single-stock 10-day return distribution (for honest per-stock expected range display on UI!)
  - Industry cap rules (max 1-2 per industry for Top-5 so concentrated portfolio never bets 1 sector!)
"""
from __future__ import annotations

import json
import math
import pathlib
import time
import warnings
from typing import Any, Dict, List

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scripts.research_u3_ablation_suite import (
    FUND_11,
    PANEL_PATH,
    PV_34_PURE,
    VAR_DIR,
    _cs_rank_z,
    _load_bench_fwd,
    _zscore,
    attach_strict_pit_fundamentals,
    fit_quarterly_preds,
)

OUT_JSON = pathlib.Path(r"e:\carbon量化\data_store\ml_models\a100_pv_dl\u3_concentration_audit.json")


def _sim_conc(
    rebal_dates: List[str],
    preds_map: Dict[str, np.ndarray],
    bd: Dict[str, Any],
    bm_map: Dict[str, Any],
    top_n: int,
    buf_mult: float,
    ema_alpha: float,
    max_per_ind: int,
    cost_rt: float = 0.0015,
) -> Dict[str, Any]:
    prev_hold: set = set()
    prev_scores: Dict[str, float] = {}
    pr, bmr, ewr, tos, pdates = [], [], [], [], []
    stock_rets_all: List[float] = []
    stock_ex_all: List[float] = []

    for d in rebal_dates:
        if d not in preds_map:
            continue
        g = bd[d][0]
        raw_p = preds_map[d]
        codes = g["code"].values
        inds = g["ind"].values
        y_raw = g["fwd10"].values.astype(np.float64)

        if ema_alpha < 0.99 and prev_scores:
            p = np.array([ema_alpha * float(raw_p[i]) + (1.0 - ema_alpha) * prev_scores.get(str(codes[i]), float(raw_p[i])) for i in range(len(codes))])
        else:
            p = raw_p.astype(np.float64)
        prev_scores = {str(codes[i]): float(p[i]) for i in range(len(codes))}

        order = np.argsort(p)[::-1]
        buf_lim = min(len(order), max(top_n * 2, int(round(top_n * buf_mult))))
        buf_codes = set(codes[order[:buf_lim]].tolist())

        picked: List[int] = []
        ind_cnt: Dict[str, int] = {}
        if buf_mult > 1.05 and prev_hold:
            for i in order:
                if len(picked) >= top_n:
                    break
                if codes[i] in prev_hold and codes[i] in buf_codes:
                    ind = str(inds[i])
                    if ind_cnt.get(ind, 0) < max_per_ind:
                        picked.append(int(i))
                        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        ps = set(picked)
        for i in order:
            if len(picked) >= top_n:
                break
            if int(i) in ps:
                continue
            ind = str(inds[i])
            if ind_cnt.get(ind, 0) < max_per_ind:
                picked.append(int(i))
                ps.add(int(i))
                ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

        pk = np.array(picked, dtype=int)
        ch = set(codes[pk].tolist())
        to = 1.0 if not prev_hold else len(ch - prev_hold) / float(len(ch))
        prev_hold = ch

        bm_r = float(bm_map[d][1])
        ew_r = float(np.mean(y_raw))
        gross = float(np.mean(y_raw[pk]))
        pr.append(gross - cost_rt * to)
        bmr.append(bm_r)
        ewr.append(ew_r)
        tos.append(to)
        pdates.append(d)
        for idx_s in pk:
            stock_rets_all.append(float(y_raw[idx_s]) - cost_rt * to)
            stock_ex_all.append(float(y_raw[idx_s]) - cost_rt * to - bm_r)

    pa, ba, ea = np.array(pr), np.array(bmr), np.array(ewr)
    ex_bm, ex_ew = pa - ba, pa - ea
    yrs = len(pa) / 24.2
    cagr = lambda a: (float(np.prod(1.0 + np.clip(a, -0.95, 2.0))) ** (1.0 / max(yrs, 0.2)) - 1.0) * 100.0
    mdd = lambda a: float(np.min(np.cumprod(1.0 + np.clip(a, -0.95, 2.0)) / np.maximum.accumulate(np.cumprod(1.0 + np.clip(a, -0.95, 2.0))) - 1.0)) * 100.0
    q1 = np.array([(x >= "2024-01-01" and x <= "2024-02-29") for x in pdates])
    c24 = (float(np.prod(1.0 + pa[q1]) - 1.0) * 100.0) if q1.any() else 0.0
    yr_ex = {}
    for yr in ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"):
        ym = np.array([x.startswith(yr) for x in pdates])
        if ym.any():
            yr_ex[yr] = round((float(np.prod(1.0 + pa[ym]) / np.prod(1.0 + ba[ym]) - 1.0)) * 100.0, 1)

    sa = np.array(stock_rets_all) * 100.0
    sxa = np.array(stock_ex_all) * 100.0
    return {
        "cagr_abs": round(cagr(pa), 1),
        "ex_bm": round(cagr(pa) - cagr(ba), 1),
        "ex_ew": round(cagr(pa) - cagr(ea), 1),
        "ir_bm": round(float((np.mean(ex_bm) / (np.std(ex_bm, ddof=1) + 1e-9)) * math.sqrt(24.2)), 2),
        "ir_ew": round(float((np.mean(ex_ew) / (np.std(ex_ew, ddof=1) + 1e-9)) * math.sqrt(24.2)), 2),
        "mdd": round(mdd(pa), 1),
        "c24": round(c24, 1),
        "to_pct": round(float(np.mean(tos)) * 100.0, 1),
        "avg_trades_per_rebal": round(float(np.mean(tos)) * top_n, 1),
        "per_win_abs_pct": round(float(np.mean(pa > 0)) * 100.0, 1),
        "per_win_ex_pct": round(float(np.mean(ex_bm > 0)) * 100.0, 1),
        "port_10d_mean_pct": round(float(np.mean(pa)) * 100.0, 2),
        "port_10d_ex_mean_pct": round(float(np.mean(ex_bm)) * 100.0, 2),
        "port_10d_p10_pct": round(float(np.percentile(pa, 10)) * 100.0, 1),
        "port_10d_p90_pct": round(float(np.percentile(pa, 90)) * 100.0, 1),
        "port_10d_ex_p10_pct": round(float(np.percentile(ex_bm, 10)) * 100.0, 1),
        "port_10d_ex_p90_pct": round(float(np.percentile(ex_bm, 90)) * 100.0, 1),
        "worst_10d_port_pct": round(float(np.min(pa)) * 100.0, 1),
        "stock_10d_mean_pct": round(float(np.mean(sa)), 2),
        "stock_10d_ex_mean_pct": round(float(np.mean(sxa)), 2),
        "stock_10d_p10_pct": round(float(np.percentile(sa, 10)), 1),
        "stock_10d_p90_pct": round(float(np.percentile(sa, 90)), 1),
        "yr_ex": yr_ex,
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
    all_dates = sorted(u3["date"].unique().tolist())
    bm_map = _load_bench_fwd(open_days, all_dates)

    feat_45 = PV_34_PURE + FUND_11
    groups = {d: g.dropna(subset=["fwd10"]).reset_index(drop=True) for d, g in u3.groupby("date")}
    v_dates = [d for d in all_dates if d in groups and len(groups[d]) >= 100]
    bd = {d: (groups[d], _cs_rank_z(groups[d][feat_45].values), (pd.Series(groups[d]["fwd10"].values).rank(pct=True).values - 0.5).astype(np.float32)) for d in v_dates}

    # Exact O6 4-Model Ensemble (40% LGBM + 30% CatBoost + 20% XGBoost + 10% Ridge)
    p_lgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "lgb")
    p_cat = fit_quarterly_preds(bd, v_dates, "2019-01-01", "cat")
    p_xgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "xgb")
    p_rdg = fit_quarterly_preds(bd, v_dates, "2019-01-01", "ridge")
    p_o6 = {d: _zscore(0.40 * p_lgb[d] + 0.30 * p_cat[d] + 0.20 * p_xgb[d] + 0.10 * p_rdg[d]) for d in p_lgb}

    oos8 = [d for d in v_dates if d >= "2019-01-01"]
    oos5 = [d for d in v_dates if d >= "2022-01-01"]

    specs = [
        ("Top-1 (极致单吊1股)", 1, 5.0, 0.60, 1),
        ("Top-3 (极集中3股·每行业≤1)", 3, 4.0, 0.60, 1),
        ("Top-5 (集中5股·每行业≤1)", 5, 3.5, 0.60, 1),
        ("Top-5 (集中5股·每行业≤2)", 5, 3.5, 0.60, 2),
        ("Top-8 (次集中8股·每行业≤2)", 8, 3.0, 0.60, 2),
        ("Top-10 (10股·每行业≤2)", 10, 2.8, 0.60, 2),
        ("Top-25 (原宽分散25股·≤5)", 25, 2.5, 0.60, 5),
    ]

    out_all: Dict[str, Any] = {"oos_8yr": {}, "oos_5yr": {}}
    print("\n" + "=" * 134)
    print("CONCENTRATION AUDIT: Top-1 / Top-3 / Top-5 / Top-8 / Top-10 / Top-25 (O6 4-Model Ensemble, Dual-Tranche Avg, 0.15% Cost)")
    print("=" * 134)
    for wlbl, oos_d, rkey in [("8-YEAR (2019-2026)", oos8, "oos_8yr"), ("5-YEAR (2022-2026)", oos5, "oos_5yr")]:
        print(f"\n--- {wlbl} ---")
        for name, k, bm_m, ema, icap in specs:
            r0 = _sim_conc(oos_d[0::2], p_o6, bd, bm_map, k, bm_m, ema, icap, 0.0015)
            r1 = _sim_conc(oos_d[1::2], p_o6, bd, bm_map, k, bm_m, ema, icap, 0.0015)
            avg = {}
            for key in r0:
                if key == "yr_ex":
                    avg[key] = {yr: round(0.5 * (r0["yr_ex"].get(yr, 0.0) + r1["yr_ex"].get(yr, 0.0)), 1) for yr in r0["yr_ex"]}
                else:
                    avg[key] = round(0.5 * (r0[key] + r1[key]), 2 if ("ir" in key or "mean" in key) else 1)
            avg["p0_ex"] = r0["ex_bm"]
            avg["p1_ex"] = r1["ex_bm"]
            avg["pos_yrs"] = f"{sum(1 for v in avg['yr_ex'].values() if v > 0)}/{len(avg['yr_ex'])}"
            out_all[rkey][name] = avg
            print(
                f"  {name:26s} | 绝对={avg['cagr_abs']:+5.1f}% 超基准={avg['ex_bm']:+5.1f}%(IR={avg['ir_bm']:4.2f}) "
                f"超等权={avg['ex_ew']:+5.1f}% MDD={avg['mdd']:+5.1f}%(24Q1:{avg['c24']:+5.1f}%) "
                f"单期10日:{avg['port_10d_mean_pct']:+4.2f}%[{avg['port_10d_p10_pct']:+.1f}%~{avg['port_10d_p90_pct']:+.1f}%] "
                f"最差半月={avg['worst_10d_port_pct']:+5.1f}% 胜率={avg['per_win_ex_pct']:4.1f}% 每次换{avg['avg_trades_per_rebal']:3.1f}股 胜年={avg['pos_yrs']}"
            )
            if k in (3, 5):
                print(f"    ↳ 分年超基准={avg['yr_ex']} | 切片差[P0:{avg['p0_ex']:+.1f}%/P1:{avg['p1_ex']:+.1f}%] | 单股10日区间:[{avg['stock_10d_p10_pct']:+.1f}%~{avg['stock_10d_p90_pct']:+.1f}%]")

    OUT_JSON.write_text(json.dumps(out_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
