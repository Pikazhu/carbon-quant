from __future__ import annotations

import json
import math
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from carbon_quant.strategies.u3_midsmall_multifactor import (
    ALL_45_FEATURES,
    HAS_CATBOOST,
    HAS_LGBM,
    HAS_XGBOOST,
    U3MidSmallMultiFactorStrategy,
    _zscore,
)
from scripts.research_o6_v2_comprehensive import (
    ALL_V2_FEATURES,
    V2_INTERACTION_FEATURES,
    _load_pit_panel_from_cache,
)

if HAS_LGBM:
    import lightgbm as lgb
if HAS_CATBOOST:
    from catboost import CatBoostRegressor
if HAS_XGBOOST:
    import xgboost as xgb


def _fit_v1_param(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    max_depth: int = 5,
    num_leaves: int = 23,
    reg_lambda: float = 5.0,
    l2_leaf_reg: float = 8.0,
    use_ridge: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    models: Dict[str, Any] = {}
    weights: Dict[str, float] = {}
    if use_ridge:
        models["ridge"] = Ridge(alpha=500.0).fit(X_tr, y_tr)
        weights["ridge"] = 0.10
    if HAS_LGBM:
        m_lgb = lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_child_samples=120,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=reg_lambda,
            random_state=42,
            n_jobs=4,
            verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr)
        models["lgbm"] = m_lgb
        weights["lgbm"] = 0.40 if use_ridge else 0.45
    if HAS_CATBOOST:
        m_cb = CatBoostRegressor(
            iterations=260,
            learning_rate=0.045,
            depth=max_depth,
            l2_leaf_reg=l2_leaf_reg,
            random_seed=42,
            thread_count=4,
            verbose=0,
        )
        m_cb.fit(X_tr, y_tr)
        models["catboost"] = m_cb
        weights["catboost"] = 0.30 if use_ridge else 0.35
    if HAS_XGBOOST:
        m_xgb = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.045,
            max_depth=max(3, max_depth - 1),
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=reg_lambda + 2.0,
            random_state=42,
            n_jobs=4,
            verbosity=0,
        )
        m_xgb.fit(X_tr, y_tr)
        models["xgboost"] = m_xgb
        weights["xgboost"] = 0.20

    w_s = sum(weights.values()) or 1.0
    return models, {k: v / w_s for k, v in weights.items()}


def _run_oos_scores(
    panel: pd.DataFrame,
    X_all: np.ndarray,
    y_z: np.ndarray,
    feat_cols: List[str],
    all_feat_idx: Dict[str, int],
    max_depth: int = 5,
    num_leaves: int = 23,
    reg_lambda: float = 5.0,
    l2_leaf_reg: float = 8.0,
    use_ridge: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], float]:
    col_ix = [all_feat_idx[c] for c in feat_cols]
    X_sub = X_all[:, col_ix]
    dstr_series = panel["dstr"]
    dstr_ts = pd.to_datetime(dstr_series)
    oos_years = sorted([y for y in panel["year"].unique() if 2019 <= y <= 2026])

    scores_map: Dict[str, pd.DataFrame] = {}
    ics: List[float] = []

    for y_oos in oos_years:
        test_mask = (panel["year"] == y_oos).values
        if not np.any(test_mask):
            continue
        d_first_test = str(dstr_series[test_mask].min())
        embargo_cut = pd.Timestamp(d_first_test) - pd.Timedelta(days=16)
        eligible_dates = sorted(dstr_series[dstr_ts <= embargo_cut].unique().tolist())
        if len(eligible_dates) > 150:
            eligible_dates = eligible_dates[-150:]
        if len(eligible_dates) < 20:
            continue
        tr_mask = dstr_series.isin(set(eligible_dates)).values

        models, weights = _fit_v1_param(
            X_sub[tr_mask],
            y_z[tr_mask],
            max_depth=max_depth,
            num_leaves=num_leaves,
            reg_lambda=reg_lambda,
            l2_leaf_reg=l2_leaf_reg,
            use_ridge=use_ridge,
        )
        X_t = X_sub[test_mask]
        p_raw = sum(weights[mk] * np.asarray(mdl.predict(X_t), dtype=np.float64) for mk, mdl in models.items())

        test_sub = panel.loc[test_mask, ["dstr", "code", "ind", "hard_minefield", "pit_is_loss", "fwd10"]].copy()
        test_sub["raw_p"] = p_raw
        for d_s, grp in test_sub.groupby("dstr", sort=False):
            sc = _zscore(grp["raw_p"].values.astype(np.float64))
            fwd_v = grp["fwd10"].values.astype(np.float64)
            if len(grp) >= 20 and np.std(fwd_v) > 1e-8:
                ics.append(float(np.corrcoef(sc, fwd_v)[0, 1]))
            g = grp[["code", "ind", "hard_minefield", "pit_is_loss"]].copy()
            g["score"] = sc
            scores_map[str(d_s)] = g

    return scores_map, round(float(np.mean(ics)) if ics else 0.0, 4)


def _simulate_m1_buf(
    scored_by_day: Dict[str, pd.DataFrame],
    raw_fwd5_by_day: Dict[str, Dict[str, float]],
    bm_map: Dict[str, Dict[str, float]],
    bm_dates_sorted: List[str],
    eval_dates: List[str],
    max_buf: int = 35,
    top_n: int = 5,
    max_per_ind: int = 2,
    rt_cost_bps: float = 16.0,
) -> Dict[str, Any]:
    held: Dict[str, Dict[str, Any]] = {}
    step_strat_rets: List[float] = []
    step_bm_rets: List[float] = []
    yearly_ex: Dict[int, List[float]] = {}
    trades = 0
    turnover_sum = 0.0

    for i_step in range(len(eval_dates) - 1):
        d_sig = eval_dates[i_step]
        d_next = eval_dates[i_step + 1]
        df_d = scored_by_day.get(d_sig)
        if df_d is None or df_d.empty:
            continue

        work = df_d[~df_d["hard_minefield"]].copy()
        work = work.sort_values("score", ascending=False).reset_index(drop=True)
        work["rk"] = np.arange(1, len(work) + 1)
        rk_map = work.set_index("code").to_dict("index")

        new_held: Dict[str, Dict[str, Any]] = {}
        ind_cnt: Dict[str, int] = {}

        # 1. Retention rules: smooth trend-aware TP + variable buffer
        for c, h_info in list(held.items()):
            r_cur = rk_map.get(c)
            if r_cur is None:
                continue
            cur_rk = int(r_cur["rk"])
            cum_r = float(h_info.get("cum_ret", 0.0))
            if (cum_r >= 0.20 and cur_rk > 30) or (cum_r >= 0.35 and cur_rk > 18):
                continue
            if cur_rk <= max_buf and ind_cnt.get(h_info["ind"], 0) < max_per_ind:
                new_held[c] = dict(h_info)
                ind_cnt[h_info["ind"]] = ind_cnt.get(h_info["ind"], 0) + 1

        # 2. Fill empty slots up to top_n
        for r in work.to_dict("records"):
            if len(new_held) >= top_n:
                break
            c = str(r["code"])
            if c in new_held:
                continue
            ind = str(r.get("ind") or "其他")
            if ind_cnt.get(ind, 0) >= max_per_ind:
                continue
            new_held[c] = {"ind": ind, "weight": 1.0 / top_n, "cum_ret": 0.0}
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

        if new_held:
            w_eq = 1.0 / len(new_held)
            for c in new_held:
                new_held[c]["weight"] = w_eq

        old_w = {c: h["weight"] for c, h in held.items()}
        new_w = {c: h["weight"] for c, h in new_held.items()}
        one_way = 0.5 * sum(abs(new_w.get(c, 0.0) - old_w.get(c, 0.0)) for c in set(old_w) | set(new_w))
        trades += len(set(new_w) - set(old_w))
        turnover_sum += one_way
        cost = one_way * (rt_cost_bps / 10000.0)
        held = new_held

        day_rets = raw_fwd5_by_day.get(d_sig, {})
        port_r = 0.0
        for c, h_info in held.items():
            r_c = max(-0.45, min(1.2, float(day_rets.get(c, 0.0))))
            h_info["cum_ret"] = (1.0 + float(h_info.get("cum_ret", 0.0))) * (1.0 + r_c) - 1.0
            port_r += h_info["weight"] * r_c
        port_net = port_r - cost

        bm_days = [d for d in bm_dates_sorted if d_sig < d <= d_next]
        bm_r = (
            float(np.prod([bm_map[d]["close"] / bm_map[d]["preclose"] for d in bm_days if bm_map[d]["preclose"] > 0]) - 1.0)
            if bm_days
            else 0.0
        )

        step_strat_rets.append(port_net)
        step_bm_rets.append(bm_r)
        yearly_ex.setdefault(int(d_sig[:4]), []).append(port_net - bm_r)

    s_arr = np.array(step_strat_rets, dtype=float)
    b_arr = np.array(step_bm_rets, dtype=float)
    ex_arr = s_arr - b_arr
    if len(s_arr) < 4:
        return {}
    eq_s = np.cumprod(1.0 + s_arr)
    eq_b = np.cumprod(1.0 + b_arr)
    years = max(0.5, (pd.Timestamp(eval_dates[-1]) - pd.Timestamp(eval_dates[0])).days / 365.25)
    steps_per_yr = len(s_arr) / years
    cagr_s = (eq_s[-1] ** (1.0 / years) - 1.0) * 100.0
    cagr_b = (eq_b[-1] ** (1.0 / years) - 1.0) * 100.0
    ex_ann = cagr_s - cagr_b
    ir = (float(np.mean(ex_arr)) / float(np.std(ex_arr, ddof=1)) * math.sqrt(steps_per_yr)) if np.std(ex_arr, ddof=1) > 1e-8 else 0.0
    lpm = float(np.sqrt(np.mean(np.minimum(0.0, s_arr) ** 2))) or 1e-4
    sortino = float(np.mean(s_arr)) / lpm * math.sqrt(steps_per_yr)
    peaks = np.maximum.accumulate(eq_s)
    mdd = float(np.min((eq_s - peaks) / peaks)) * 100.0
    return {
        "periods": len(s_arr),
        "cagr_abs_pct": round(cagr_s, 2),
        "bm_cagr_pct": round(cagr_b, 2),
        "excess_ann_pct": round(ex_ann, 2),
        "ir": round(ir, 2),
        "sortino": round(sortino, 2),
        "max_dd_pct": round(mdd, 2),
        "win_rate_ex_pct": round(float(np.mean(ex_arr > 0)) * 100.0, 1),
        "annual_turnover_x": round(turnover_sum / years, 2),
        "trades": trades,
        "yearly_excess_pct": {str(k): round((float(np.prod(1.0 + np.array(v))) - 1.0) * 100.0, 1) for k, v in sorted(yearly_ex.items())},
    }


def _deflated_sharpe_n_trials(ir: float, periods: int, n_trials: int) -> float:
    """Bailey-Lopez de Prado Deflated Sharpe Ratio probability across `n_trials` experiments."""
    try:
        from scipy.stats import norm
    except Exception:
        return 0.5
    if ir <= 0 or periods < 20:
        return 0.0
    # Approximate multiple-testing Sharpe haircut benchmark
    euler = 0.5772156649
    sr_step = ir / math.sqrt(48.5)
    z1 = norm.ppf(1.0 - 1.0 / max(2.0, float(n_trials)))
    z2 = norm.ppf(1.0 - 1.0 / (max(2.0, float(n_trials)) * math.e))
    sr0 = math.sqrt(1.0 / max(10, periods)) * ((1.0 - euler) * z1 + euler * z2)
    z_stat = (sr_step - sr0) * math.sqrt(max(10, periods - 1))
    return round(float(norm.cdf(z_stat)), 4)


def main() -> None:
    strat = U3MidSmallMultiFactorStrategy()
    panel, _, X_v2_cs, y_z, _, raw_fwd5_by_day, bm_map = _load_pit_panel_from_cache(strat)
    bm_dates_sorted = sorted(bm_map.keys())
    all_feat_idx = {f: i for i, f in enumerate(ALL_V2_FEATURES)}
    all_dates = sorted(panel["dstr"].unique().tolist())
    eval_8yr = [d for d in all_dates if "2019-01-01" <= d <= "2026-12-31"]
    eval_5yr = [d for d in all_dates if "2022-01-01" <= d <= "2026-12-31"]

    print(f"Loaded panel={len(panel)}, dates={len(all_dates)}", flush=True)

    # ── Stage A: Individual & Combined 4-Feature Ablation on V1 (z-score target) + M1 ──
    stage_a_specs = [
        ("F0_Base45", list(ALL_45_FEATURES)),
        ("F1_TurnAdjRev5d", ALL_45_FEATURES + ["turn_adj_rev_5d"]),
        ("F2_OvernightIntraday", ALL_45_FEATURES + ["overnight_minus_intraday"]),
        ("F3_MomVol20d", ALL_45_FEATURES + ["mom_vol_ratio_20d"]),
        ("F4_GrowthProfit", ALL_45_FEATURES + ["growth_profit_combo"]),
        ("F5_All4_V1_Zscore", list(ALL_V2_FEATURES)),
    ]

    stage_a: Dict[str, Any] = {}
    for lbl, f_cols in stage_a_specs:
        s_map, mean_ic = _run_oos_scores(panel, X_v2_cs, y_z, f_cols, all_feat_idx)
        e8 = _simulate_m1_buf(s_map, raw_fwd5_by_day, bm_map, bm_dates_sorted, eval_8yr, max_buf=35)
        e5 = _simulate_m1_buf(s_map, raw_fwd5_by_day, bm_map, bm_dates_sorted, eval_5yr, max_buf=35)
        stage_a[lbl] = {"features_count": len(f_cols), "mean_oos_ic": mean_ic, "8yr_2019_2026": e8, "5yr_2022_2026": e5}
        print(f"[Stage A] {lbl}: IC={mean_ic}, 8yr Ex={e8['excess_ann_pct']}% (IR {e8['ir']}), 5yr Ex={e5['excess_ann_pct']}% (IR {e5['ir']})", flush=True)

    f0_ir8 = stage_a["F0_Base45"]["8yr_2019_2026"]["ir"]
    f0_ex8 = stage_a["F0_Base45"]["8yr_2019_2026"]["excess_ann_pct"]
    f0_ir5 = stage_a["F0_Base45"]["5yr_2022_2026"]["ir"]
    f0_ex5 = stage_a["F0_Base45"]["5yr_2022_2026"]["excess_ann_pct"]

    single_map = {
        "F1_TurnAdjRev5d": "turn_adj_rev_5d",
        "F2_OvernightIntraday": "overnight_minus_intraday",
        "F3_MomVol20d": "mom_vol_ratio_20d",
        "F4_GrowthProfit": "growth_profit_combo",
    }
    strict_winners: List[str] = []
    for k_lbl, feat_n in single_map.items():
        r = stage_a[k_lbl]
        if (
            r["8yr_2019_2026"]["ir"] > f0_ir8
            and r["8yr_2019_2026"]["excess_ann_pct"] > f0_ex8
            and r["5yr_2022_2026"]["ir"] > f0_ir5
            and r["5yr_2022_2026"]["excess_ann_pct"] > f0_ex5
        ):
            strict_winners.append(feat_n)

    best_features = list(ALL_45_FEATURES) + strict_winners
    best_feat_label = f"F_Winners({','.join(strict_winners)})" if strict_winners else "F0_Base45"
    f5 = stage_a["F5_All4_V1_Zscore"]
    if (
        not strict_winners
        and f5["8yr_2019_2026"]["ir"] > f0_ir8 + 0.02
        and f5["5yr_2022_2026"]["ir"] > f0_ir5 + 0.02
    ):
        best_features = list(ALL_V2_FEATURES)
        best_feat_label = "F5_All4_V1_Zscore"

    print(f"Selected Stage A feature set for Stage B: {best_feat_label} ({len(best_features)} features)", flush=True)

    # ── Stage B: Hyperparameter & Portfolio Buffer Grid on best_features ──
    stage_b_specs = [
        ("H1_Shallow_StrongReg", dict(max_depth=4, num_leaves=15, reg_lambda=12.0, l2_leaf_reg=14.0, use_ridge=True, max_buf=35)),
        ("H2_Default_V1", dict(max_depth=5, num_leaves=23, reg_lambda=5.0, l2_leaf_reg=8.0, use_ridge=True, max_buf=35)),
        ("H3_ModerateReg_Depth5", dict(max_depth=5, num_leaves=20, reg_lambda=10.0, l2_leaf_reg=12.0, use_ridge=True, max_buf=35)),
        ("H4_PureTree_NoRidge", dict(max_depth=5, num_leaves=23, reg_lambda=5.0, l2_leaf_reg=8.0, use_ridge=False, max_buf=35)),
        ("H5_Buffer28", dict(max_depth=5, num_leaves=23, reg_lambda=5.0, l2_leaf_reg=8.0, use_ridge=True, max_buf=28)),
        ("H6_Buffer42_LowTurnover", dict(max_depth=5, num_leaves=23, reg_lambda=5.0, l2_leaf_reg=8.0, use_ridge=True, max_buf=42)),
    ]

    stage_b: Dict[str, Any] = {}
    cached_scores_by_model_cfg: Dict[Tuple[int, int, float, float, bool], Tuple[Dict[str, pd.DataFrame], float]] = {}
    for lbl, cfg in stage_b_specs:
        m_key = (cfg["max_depth"], cfg["num_leaves"], cfg["reg_lambda"], cfg["l2_leaf_reg"], cfg["use_ridge"])
        if m_key not in cached_scores_by_model_cfg:
            cached_scores_by_model_cfg[m_key] = _run_oos_scores(
                panel,
                X_v2_cs,
                y_z,
                best_features,
                all_feat_idx,
                max_depth=cfg["max_depth"],
                num_leaves=cfg["num_leaves"],
                reg_lambda=cfg["reg_lambda"],
                l2_leaf_reg=cfg["l2_leaf_reg"],
                use_ridge=cfg["use_ridge"],
            )
        s_map, mean_ic = cached_scores_by_model_cfg[m_key]
        e8 = _simulate_m1_buf(s_map, raw_fwd5_by_day, bm_map, bm_dates_sorted, eval_8yr, max_buf=cfg["max_buf"])
        e5 = _simulate_m1_buf(s_map, raw_fwd5_by_day, bm_map, bm_dates_sorted, eval_5yr, max_buf=cfg["max_buf"])
        stage_b[lbl] = {
            "config": cfg,
            "mean_oos_ic": mean_ic,
            "dsr_8yr_12trials": _deflated_sharpe_n_trials(float(e8["ir"]), int(e8["periods"]), n_trials=12),
            "8yr_2019_2026": e8,
            "5yr_2022_2026": e5,
        }
        print(
            f"[Stage B] {lbl}: IC={mean_ic}, 8yr Ex={e8['excess_ann_pct']}% (IR {e8['ir']}, MDD {e8['max_dd_pct']}%, TO {e8['annual_turnover_x']}x), "
            f"5yr Ex={e5['excess_ann_pct']}% (IR {e5['ir']}), DSR12={stage_b[lbl]['dsr_8yr_12trials']}",
            flush=True,
        )

    # Pick top candidate in Stage B by composite (8yr IR + 5yr IR) for inspection (save separately!)
    best_b_lbl = max(
        stage_b.keys(),
        key=lambda k: stage_b[k]["8yr_2019_2026"]["ir"] * 0.55 + stage_b[k]["5yr_2022_2026"]["ir"] * 0.45,
    )
    best_cfg = stage_b[best_b_lbl]["config"]

    latest_panel_d = sorted(panel["dstr"].unique().tolist())[-1]
    emb_fin = pd.Timestamp(latest_panel_d) - pd.Timedelta(days=16)
    fin_dates = sorted(panel["dstr"][pd.to_datetime(panel["dstr"]) <= emb_fin].unique().tolist())[-150:]
    fin_mask = panel["dstr"].isin(set(fin_dates)).values
    col_ix_best = [all_feat_idx[c] for c in best_features]
    m_fin, w_fin = _fit_v1_param(
        X_v2_cs[fin_mask][:, col_ix_best],
        y_z[fin_mask],
        max_depth=best_cfg["max_depth"],
        num_leaves=best_cfg["num_leaves"],
        reg_lambda=best_cfg["reg_lambda"],
        l2_leaf_reg=best_cfg["l2_leaf_reg"],
        use_ridge=best_cfg["use_ridge"],
    )

    out_dir = strat.hub.data_dir / "ml_models" / "u3_midsmall_o6"
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_path = out_dir / "candidate_v1_plus_bundle.joblib"
    joblib.dump(
        {
            "features": best_features,
            "models": m_fin,
            "weights": w_fin,
            "config": best_cfg,
            "version": f"u3_v1_ablation_candidate_{best_b_lbl}",
            "trained_range": f"{fin_dates[0]} ~ {fin_dates[-1]}",
        },
        cand_path,
        compress=3,
    )

    report = {
        "generated_at": date.today().isoformat(),
        "active_bundle_preserved": True,
        "selected_stage_a_label": best_feat_label,
        "selected_features": best_features,
        "recommended_stage_b_candidate": best_b_lbl,
        "candidate_bundle_path": str(cand_path),
        "stage_a_feature_ablation": stage_a,
        "stage_b_hyperparam_grid": stage_b,
    }
    rep_path = out_dir / "u3_v1_ablation_grid_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
