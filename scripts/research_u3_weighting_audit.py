"""
Empirical Position Weighting Audit for Concentrated U3 O6 (Top-3 / Top-4 / Top-5 / Top-6)
=========================================================================================
Tests whether dynamic score-based or inverse-volatility weighting beats Equal Weight (1/N):
  W0: Equal Weight (1/N — e.g., 20/20/20/20/20%)
  W1: Mild Rank-Tilt (e.g., 28/24/20/16/12% — linear rank decay)
  W2: Score Softmax (T=1.0 — proportional to exp(Z_score))
  W3: Aggressive Top-Heavy (T=2.0 — heavy weight on #1/#2)
  W4: Inverse-Volatility (1 / vol_20d — classic Risk Parity!)
  W5: Score + Inverse-Vol Hybrid (exp(0.5*Z) / vol_20d)
Strictly includes turnover cost on weight drift as well as stock swaps (0.15% RT)!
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

OUT_JSON = pathlib.Path(r"e:\carbon量化\data_store\ml_models\a100_pv_dl\u3_weighting_audit.json")


def _compute_weights(scheme: str, scores_sel: np.ndarray, vols_sel: np.ndarray) -> np.ndarray:
    k = len(scores_sel)
    if k == 0:
        return np.array([])
    if scheme == "W0_EqualWeight":
        w = np.ones(k, dtype=np.float64) / k
    elif scheme == "W1_MildRankTilt":
        # Top-5 -> [28, 24, 20, 16, 12]%; generalized linear tilt
        ranks = np.linspace(1.4, 0.6, k)
        w = ranks / ranks.sum()
    elif scheme == "W2_ScoreSoftmax":
        z = scores_sel - np.max(scores_sel)
        e = np.exp(np.clip(z * 1.2, -5.0, 5.0))
        w = e / e.sum()
    elif scheme == "W3_HeavyTopTilt":
        z = scores_sel - np.max(scores_sel)
        e = np.exp(np.clip(z * 2.5, -6.0, 6.0))
        w = e / e.sum()
    elif scheme == "W4_InverseVol":
        iv = 1.0 / np.clip(vols_sel, 0.01, 0.12)
        w = iv / iv.sum()
    elif scheme == "W5_Score_x_InvVol":
        z = scores_sel - np.max(scores_sel)
        raw = np.exp(np.clip(z * 0.8, -4.0, 4.0)) / np.clip(vols_sel, 0.01, 0.12)
        w = raw / raw.sum()
    else:
        w = np.ones(k, dtype=np.float64) / k
    return w


def _sim_weighted(
    rebal_dates: List[str],
    preds_map: Dict[str, np.ndarray],
    bd: Dict[str, Any],
    bm_map: Dict[str, Any],
    top_n: int,
    max_per_ind: int,
    scheme: str,
    cost_rt: float = 0.0015,
) -> Dict[str, Any]:
    prev_w: Dict[str, float] = {}
    prev_scores: Dict[str, float] = {}
    pr, bmr, ewr, tos, pdates = [], [], [], [], []
    buf_lim_n = max(top_n * 2, 18)

    for d in rebal_dates:
        if d not in preds_map:
            continue
        g = bd[d][0]
        raw_p = preds_map[d]
        codes = g["code"].values
        inds = g["ind"].values
        vols = g["vol_20d"].values.astype(np.float64)
        y_raw = g["fwd10"].values.astype(np.float64)

        if prev_scores:
            p = np.array([0.60 * float(raw_p[i]) + 0.40 * prev_scores.get(str(codes[i]), float(raw_p[i])) for i in range(len(codes))])
        else:
            p = raw_p.astype(np.float64)
        prev_scores = {str(codes[i]): float(p[i]) for i in range(len(codes))}

        order = np.argsort(p)[::-1]
        buf_codes = set(codes[order[: min(len(order), buf_lim_n)]].tolist())
        prev_hold = set(prev_w.keys())

        picked: List[int] = []
        ind_cnt: Dict[str, int] = {}
        if prev_hold:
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

        # Sort picked by current score descending so rank-tilt maps highest score to highest weight!
        picked.sort(key=lambda idx_i: float(p[idx_i]), reverse=True)
        pk = np.array(picked, dtype=int)
        w = _compute_weights(scheme, p[pk], vols[pk])
        cur_w = {str(codes[pk[j]]): float(w[j]) for j in range(len(pk))}

        # Exact one-way turnover including intra-holding weight rebalancing!
        all_keys = set(prev_w.keys()) | set(cur_w.keys())
        to = 1.0 if not prev_w else 0.5 * sum(abs(cur_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in all_keys)
        prev_w = cur_w

        gross = float(np.dot(w, y_raw[pk]))
        pr.append(gross - cost_rt * to)
        bmr.append(float(bm_map[d][1]))
        ewr.append(float(np.mean(y_raw)))
        tos.append(to)
        pdates.append(d)

    pa, ba, ea = np.array(pr), np.array(bmr), np.array(ewr)
    ex = pa - ba
    yrs = len(pa) / 24.2
    cagr = lambda a: (float(np.prod(1.0 + np.clip(a, -0.95, 2.0))) ** (1.0 / max(yrs, 0.2)) - 1.0) * 100.0
    mdd = lambda a: float(np.min(np.cumprod(1.0 + np.clip(a, -0.95, 2.0)) / np.maximum.accumulate(np.cumprod(1.0 + np.clip(a, -0.95, 2.0))) - 1.0)) * 100.0
    return {
        "cagr_abs": round(cagr(pa), 1),
        "ex_bm": round(cagr(pa) - cagr(ba), 1),
        "ir_bm": round(float((np.mean(ex) / (np.std(ex, ddof=1) + 1e-9)) * math.sqrt(24.2)), 2),
        "mdd": round(mdd(pa), 1),
        "calmar": round(cagr(pa) / max(1.0, abs(mdd(pa))), 2),
        "to_pct": round(float(np.mean(tos)) * 100.0, 1),
        "worst_10d": round(float(np.min(pa)) * 100.0, 1),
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
    bd = {d: (groups[d], _cs_rank_z(groups[d][feat_45].values), (pd.Series(groups[d]["fwd10"].values).rank(pct=True).values - 0.5).astype("float32")) for d in v_dates}

    p_lgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "lgb")
    p_cat = fit_quarterly_preds(bd, v_dates, "2019-01-01", "cat")
    p_xgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "xgb")
    p_rdg = fit_quarterly_preds(bd, v_dates, "2019-01-01", "ridge")
    p_o6 = {d: _zscore(0.40 * p_lgb[d] + 0.30 * p_cat[d] + 0.20 * p_xgb[d] + 0.10 * p_rdg[d]) for d in p_lgb}

    oos8 = [d for d in v_dates if d >= "2019-01-01"]
    oos5 = [d for d in v_dates if d >= "2022-01-01"]

    schemes = [
        ("W0_EqualWeight", "等权均分 (20/20/20/20/20%)"),
        ("W1_MildRankTilt", "温和名次倾斜 (28/24/20/16/12%)"),
        ("W2_ScoreSoftmax", "按量化评分 Softmax 动态配权"),
        ("W3_HeavyTopTilt", "激进头部重仓 (Softmax×2.5)"),
        ("W4_InverseVol", "低波风险平价 (1/波动率加权)"),
        ("W5_Score_x_InvVol", "评分×低波综合动态配权"),
    ]
    out: Dict[str, Any] = {}
    for top_n, icap in [(5, 2), (4, 2), (3, 1)]:
        print(f"\n{'='*118}\nWEIGHTING AUDIT ON Top-{top_n} (每行业≤{icap}) | Dual-Tranche Avg | Exact Weight-Drift Cost 0.15%\n{'='*118}")
        for wlbl, oos_d in [("8-YEAR (2019-2026)", oos8), ("5-YEAR (2022-2026)", oos5)]:
            print(f"--- {wlbl} ---")
            for skey, slbl in schemes:
                r0 = _sim_weighted(oos_d[0::2], p_o6, bd, bm_map, top_n, icap, skey, 0.0015)
                r1 = _sim_weighted(oos_d[1::2], p_o6, bd, bm_map, top_n, icap, skey, 0.0015)
                avg = {k: round(0.5 * (r0[k] + r1[k]), 2 if k in ("ir_bm", "calmar") else 1) for k in r0}
                out[f"top{top_n}_{wlbl[:4]}_{skey}"] = avg
                print(
                    f"  {slbl:30s} | 绝对={avg['cagr_abs']:+5.1f}% 超基准={avg['ex_bm']:+5.1f}%(IR={avg['ir_bm']:4.2f}) "
                    f"MDD={avg['mdd']:+5.1f}% Calmar={avg['calmar']:4.2f} 最差半月={avg['worst_10d']:+5.1f}% 换手={avg['to_pct']:4.1f}%"
                )

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
