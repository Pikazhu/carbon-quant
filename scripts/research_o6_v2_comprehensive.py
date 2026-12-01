from __future__ import annotations

import json
import math
import pathlib
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge

from carbon_quant.strategies.u3_midsmall_multifactor import (
    ALL_45_FEATURES,
    HAS_CATBOOST,
    HAS_LGBM,
    HAS_XGBOOST,
    U3MidSmallMultiFactorStrategy,
    _cs_rank_z,
    _zscore,
    attach_pit_fundamentals_to_frame,
)

if HAS_LGBM:
    import lightgbm as lgb
if HAS_CATBOOST:
    from catboost import CatBoostRegressor
if HAS_XGBOOST:
    import xgboost as xgb


V2_INTERACTION_FEATURES: List[str] = [
    "turn_adj_rev_5d",
    "overnight_minus_intraday",
    "mom_vol_ratio_20d",
    "growth_profit_combo",
]
ALL_V2_FEATURES: List[str] = ALL_45_FEATURES + V2_INTERACTION_FEATURES


def _add_v2_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    r5 = pd.to_numeric(out.get("ret_5d"), errors="coerce").fillna(0.0)
    tr520 = pd.to_numeric(out.get("turn_ratio_5_20"), errors="coerce").fillna(1.0).clip(lower=0.1)
    on10 = pd.to_numeric(out.get("overnight_gap_10d"), errors="coerce").fillna(0.0)
    ib10 = pd.to_numeric(out.get("intraday_body_10d"), errors="coerce").fillna(0.0)
    r20 = pd.to_numeric(out.get("ret_20d"), errors="coerce").fillna(0.0)
    v20 = pd.to_numeric(out.get("vol_20d"), errors="coerce").fillna(0.02).clip(lower=0.005)
    pyoy = pd.to_numeric(out.get("pit_profit_yoy"), errors="coerce").fillna(0.0).clip(-2.0, 5.0)
    roe = pd.to_numeric(out.get("pit_roe_ann"), errors="coerce").fillna(0.0).clip(-0.5, 1.0)
    out["turn_adj_rev_5d"] = -r5 / (0.5 + tr520)
    out["overnight_minus_intraday"] = on10 - ib10
    out["mom_vol_ratio_20d"] = r20 / (0.01 + v20)
    out["growth_profit_combo"] = pyoy * 0.5 + roe * 2.0
    return out


def _load_pit_panel_from_cache(
    strat: U3MidSmallMultiFactorStrategy,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """
    Loads prebuilt 5-trading-day PV panel (`2016..2026`), builds full-universe forward step return
    lookup (`raw_fwd5_by_day` BEFORE size/liquidity filter to preserve drift exits), attaches
    strict PIT fundamentals (`notice_date < date`), and cross-sectionally standardizes every feature
    strictly per single trading date `dstr` (ZERO multi-date leakage).
    """
    cache_fp = strat.hub.data_dir / "ml_cache" / "full_market_pv_panel_5d.parquet"
    if not cache_fp.exists():
        raise FileNotFoundError(f"Missing prebuilt 5d panel: {cache_fp}")

    raw = pd.read_parquet(cache_fp)
    raw["dstr"] = raw["date"].astype(str).str.slice(0, 10)
    raw["code"] = raw["code"].astype(str)
    raw = raw[raw["dstr"] >= "2016-06-01"].copy()

    # Build full-universe step return lookup BEFORE universe filtering (zero survivorship/drift truncation)
    raw_fwd5_by_day: Dict[str, Dict[str, float]] = {}
    valid_ret = raw[np.isfinite(pd.to_numeric(raw["fwd5"], errors="coerce"))][["dstr", "code", "fwd5"]]
    for d_s, grp in valid_ret.groupby("dstr", sort=False):
        raw_fwd5_by_day[str(d_s)] = dict(zip(grp["code"].astype(str), grp["fwd5"].astype(float)))

    # Buyable U3 mid-small universe (20~250B float cap, >=50M ADV20)
    u3 = raw[
        (pd.to_numeric(raw["fcap_yi"], errors="coerce") >= 20.0)
        & (pd.to_numeric(raw["fcap_yi"], errors="coerce") <= 250.0)
        & (pd.to_numeric(raw["adv20_wan"], errors="coerce") >= 5000.0)
        & np.isfinite(pd.to_numeric(raw["fwd5"], errors="coerce"))
        & np.isfinite(pd.to_numeric(raw["fwd10"], errors="coerce"))
    ].copy()
    del raw, valid_ret

    u3 = attach_pit_fundamentals_to_frame(u3, strat.var_dir, recent_files_only=None)
    u3 = _add_v2_interactions(u3)
    u3["dstr"] = u3["date"].astype(str).str.slice(0, 10)
    u3["year"] = u3["dstr"].str.slice(0, 4).astype(int)
    u3["hard_minefield"] = (
        (pd.to_numeric(u3.get("pit_lockup_30d"), errors="coerce").fillna(0.0) >= 0.05)
        | (pd.to_numeric(u3.get("pit_reduce_recent"), errors="coerce").fillna(0.0) == 1)
        | (pd.to_numeric(u3.get("pit_exec_sell_30d_wan"), errors="coerce").fillna(0.0) >= 1000.0)
        | (pd.to_numeric(u3.get("pit_goodwill_ratio"), errors="coerce").fillna(0.0) >= 0.35)
    )
    u3["pit_is_loss"] = pd.to_numeric(u3.get("pit_is_loss"), errors="coerce").fillna(0).astype(int)
    u3 = u3.sort_values(["dstr", "code"]).reset_index(drop=True)

    # Strictly per-date cross-sectional feature standardization & targets
    n_rows = len(u3)
    n_v2 = len(ALL_V2_FEATURES)
    X_v2_cs = np.zeros((n_rows, n_v2), dtype=np.float32)
    y_z = np.zeros(n_rows, dtype=np.float32)
    y_rk = np.zeros(n_rows, dtype=np.float32)

    raw_mat = u3[ALL_V2_FEATURES].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    fwd10_arr = pd.to_numeric(u3["fwd10"], errors="coerce").fillna(0.0).values.astype(np.float64)
    for _, idx in u3.groupby("dstr", sort=False).groups.items():
        ix = np.asarray(list(idx), dtype=int)
        X_v2_cs[ix] = _cs_rank_z(raw_mat[ix])
        y_z[ix] = _zscore(fwd10_arr[ix]).astype(np.float32)
        y_rk[ix] = (pd.Series(fwd10_arr[ix]).rank(pct=True).values - 0.5).astype(np.float32)

    X_v1_cs = X_v2_cs[:, : len(ALL_45_FEATURES)]

    # Benchmark CSI 1000 daily index bars for exact (d_sig, d_next] period returns
    bm_df = pd.read_parquet(strat.var_dir / "daily" / "000852.SH.parquet", columns=["date", "open", "close", "preclose"])
    bm_df["d"] = pd.to_datetime(bm_df["date"]).dt.strftime("%Y-%m-%d")
    bm_df = bm_df[bm_df["d"] >= "2016-01-01"].sort_values("d").drop_duplicates("d")
    bm_map = bm_df.set_index("d")[["open", "close", "preclose"]].to_dict("index")

    return u3, X_v1_cs, X_v2_cs, y_z, y_rk, raw_fwd5_by_day, bm_map


def _fit_v1_models(X_tr: np.ndarray, y_tr: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, float]]:
    models: Dict[str, Any] = {}
    weights: Dict[str, float] = {}
    models["ridge"] = Ridge(alpha=500.0).fit(X_tr, y_tr)
    weights["ridge"] = 0.10
    if HAS_LGBM:
        m_lgb = lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=23,
            max_depth=5,
            min_child_samples=120,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=4,
            verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr)
        models["lgbm"] = m_lgb
        weights["lgbm"] = 0.40
    if HAS_CATBOOST:
        m_cb = CatBoostRegressor(
            iterations=260,
            learning_rate=0.045,
            depth=5,
            l2_leaf_reg=8.0,
            random_seed=42,
            thread_count=4,
            verbose=0,
        )
        m_cb.fit(X_tr, y_tr)
        models["catboost"] = m_cb
        weights["catboost"] = 0.30
    if HAS_XGBOOST:
        m_xgb = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.045,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=8.0,
            random_state=42,
            n_jobs=4,
            verbosity=0,
        )
        m_xgb.fit(X_tr, y_tr)
        models["xgboost"] = m_xgb
        weights["xgboost"] = 0.20

    w_s = sum(weights.values()) or 1.0
    return models, {k: v / w_s for k, v in weights.items()}


def _fit_v2_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    models: Dict[str, Any] = {}
    raw_ics: Dict[str, float] = {}

    models["huber"] = HuberRegressor(alpha=50.0, max_iter=200).fit(X_tr, y_tr)
    if HAS_LGBM:
        m_lgb = lgb.LGBMRegressor(
            n_estimators=280,
            learning_rate=0.035,
            num_leaves=27,
            max_depth=5,
            min_child_samples=150,
            subsample=0.80,
            colsample_bytree=0.70,
            reg_alpha=1.5,
            reg_lambda=8.0,
            random_state=101,
            n_jobs=4,
            verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr)
        models["lgbm"] = m_lgb
    if HAS_CATBOOST:
        m_cb = CatBoostRegressor(
            iterations=320,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=10.0,
            random_seed=101,
            thread_count=4,
            verbose=0,
        )
        m_cb.fit(X_tr, y_tr)
        models["catboost"] = m_cb
    if HAS_XGBOOST:
        m_xgb = xgb.XGBRegressor(
            n_estimators=240,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.80,
            colsample_bytree=0.70,
            reg_lambda=10.0,
            random_state=101,
            n_jobs=4,
            verbosity=0,
        )
        m_xgb.fit(X_tr, y_tr)
        models["xgboost"] = m_xgb

    if X_val is not None and y_val is not None and len(X_val) >= 200:
        for mk, mdl in models.items():
            pv = np.asarray(mdl.predict(X_val), dtype=np.float64)
            c = float(np.corrcoef(pv, y_val)[0, 1]) if np.std(pv) > 1e-8 and np.std(y_val) > 1e-8 else 0.04
            raw_ics[mk] = max(0.02, c)
    else:
        raw_ics = {mk: 1.0 for mk in models}
    tot_ic = sum(raw_ics.values()) or 1.0
    weights = {mk: round(v / tot_ic, 4) for mk, v in raw_ics.items()}
    return models, weights


def _simulate_portfolio(
    scored_by_day: Dict[str, pd.DataFrame],
    raw_fwd5_by_day: Dict[str, Dict[str, float]],
    bm_map: Dict[str, Dict[str, float]],
    bm_dates_sorted: List[str],
    eval_dates: List[str],
    cadence_days: int = 10,
    top_n: int = 5,
    max_per_ind: int = 2,
    hard_tp20: bool = True,
    conviction_weighted: bool = False,
    loss_soft_penalty: float = 0.0,
    rt_cost_bps: float = 16.0,
) -> Dict[str, Any]:
    """
    Strict OOS simulation across 5-trading-day steps (`T+1 open -> T+6 open`) with 16 bps round-trip cost
    and full-universe `raw_fwd5_by_day` mark-to-market so held stocks retain real returns after size drift.
    """
    held: Dict[str, Dict[str, Any]] = {}
    step_strat_rets: List[float] = []
    step_bm_rets: List[float] = []
    yearly_ex: Dict[int, List[float]] = {}
    trades = 0
    turnover_sum = 0.0

    step_mod = 2 if cadence_days >= 10 else 1
    for i_step in range(len(eval_dates) - 1):
        d_sig = eval_dates[i_step]
        d_next = eval_dates[i_step + 1]
        df_d = scored_by_day.get(d_sig)
        if df_d is None or df_d.empty:
            continue

        work = df_d[~df_d["hard_minefield"]].copy()
        work["eff_s"] = work["score"].values - (work["pit_is_loss"].values * loss_soft_penalty if loss_soft_penalty > 0 else 0.0)
        work = work.sort_values("eff_s", ascending=False).reset_index(drop=True)
        work["rk"] = np.arange(1, len(work) + 1)
        rk_map = work.set_index("code").to_dict("index")

        do_rebal = (i_step % step_mod == 0) or (not held)
        if do_rebal:
            new_held: Dict[str, Dict[str, Any]] = {}
            ind_cnt: Dict[str, int] = {}

            # 1. Retention rules
            for c, h_info in list(held.items()):
                r_cur = rk_map.get(c)
                if r_cur is None:
                    continue
                cur_rk = int(r_cur["rk"])
                cum_r = float(h_info.get("cum_ret", 0.0))
                if hard_tp20 and cum_r >= 0.20 and cur_rk > 15:
                    continue
                if (not hard_tp20) and ((cum_r >= 0.20 and cur_rk > 30) or (cum_r >= 0.35 and cur_rk > 18)):
                    continue
                max_buf = 35 if cadence_days < 10 else 18
                if cur_rk <= max_buf and ind_cnt.get(h_info["ind"], 0) < max_per_ind:
                    new_held[c] = dict(h_info)
                    ind_cnt[h_info["ind"]] = ind_cnt.get(h_info["ind"], 0) + 1

            # 2. Fill open slots up to top_n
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

            # 3. Assign equal vs conviction-tilted weights
            if new_held:
                if not conviction_weighted:
                    w_eq = 1.0 / len(new_held)
                    for c in new_held:
                        new_held[c]["weight"] = w_eq
                else:
                    sc_vals = {c: max(0.25, float((rk_map.get(c) or {}).get("eff_s", 0.0)) + 2.0) for c in new_held}
                    tot_s = sum(sc_vals.values()) or 1.0
                    raw_w = {c: min(0.25 if c[:6].startswith(("688", "300", "301")) else 0.32, sc_vals[c] / tot_s) for c in new_held}
                    s_rw = sum(raw_w.values()) or 1.0
                    for c in new_held:
                        new_held[c]["weight"] = raw_w[c] / s_rw

            old_w = {c: h["weight"] for c, h in held.items()}
            new_w = {c: h["weight"] for c, h in new_held.items()}
            one_way = 0.5 * sum(abs(new_w.get(c, 0.0) - old_w.get(c, 0.0)) for c in set(old_w) | set(new_w))
            trades += len(set(new_w) - set(old_w))
            turnover_sum += one_way
            cost = one_way * (rt_cost_bps / 10000.0)
            held = new_held
        else:
            cost = 0.0

        day_rets = raw_fwd5_by_day.get(d_sig, {})
        port_r = 0.0
        for c, h_info in held.items():
            r_c = float(day_rets.get(c, 0.0))
            r_c = max(-0.45, min(1.2, r_c))
            h_info["cum_ret"] = (1.0 + float(h_info.get("cum_ret", 0.0))) * (1.0 + r_c) - 1.0
            port_r += h_info["weight"] * r_c
        port_net = port_r - cost

        # Benchmark CSI 1000 over exact same [d_sig+1 open .. d_next+1 open] approximated via (d_sig, d_next] close product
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


def main() -> None:
    strat = U3MidSmallMultiFactorStrategy()
    panel, X_v1_cs, X_v2_cs, y_z, y_rk, raw_fwd5_by_day, bm_map = _load_pit_panel_from_cache(strat)
    bm_dates_sorted = sorted(bm_map.keys())
    print(f"PIT panel ready: rows={len(panel)}, dates={panel['dstr'].nunique()}", flush=True)

    oos_years = sorted([y for y in panel["year"].unique() if 2019 <= y <= 2026])
    v1_scores_map: Dict[str, pd.DataFrame] = {}
    v2_scores_map: Dict[str, pd.DataFrame] = {}
    last_v2_bundle: Optional[Dict[str, Any]] = None
    v1_ics: List[float] = []
    v2_ics: List[float] = []

    dstr_series = panel["dstr"]
    dstr_ts = pd.to_datetime(dstr_series)

    for y_oos in oos_years:
        test_mask = (panel["year"] == y_oos).values
        if not np.any(test_mask):
            continue
        d_first_test = str(dstr_series[test_mask].min())
        embargo_cut = pd.Timestamp(d_first_test) - pd.Timedelta(days=16)

        # Rolling 3-year lookback (~150 cross-sections) strictly before 16-day purged embargo
        eligible_dates = sorted(dstr_series[dstr_ts <= embargo_cut].unique().tolist())
        if len(eligible_dates) > 150:
            eligible_dates = eligible_dates[-150:]
        if len(eligible_dates) < 20:
            continue
        tr_set = set(eligible_dates)
        tr_mask = dstr_series.isin(tr_set).values

        # V1 fit
        m1, w1 = _fit_v1_models(X_v1_cs[tr_mask], y_z[tr_mask])
        X_t1 = X_v1_cs[test_mask]
        p1_raw = sum(w1[mk] * np.asarray(mdl.predict(X_t1), dtype=np.float64) for mk, mdl in m1.items())

        # V2 fit with chronological inner validation (latest 20% of eligible_dates, 16-day inner purge)
        split_idx = int(len(eligible_dates) * 0.80)
        val_dates = set(eligible_dates[split_idx:])
        val_start_ts = pd.Timestamp(eligible_dates[split_idx]) - pd.Timedelta(days=16)
        in_dates = set([d for d in eligible_dates[:split_idx] if pd.Timestamp(d) <= val_start_ts])
        in_mask = dstr_series.isin(in_dates).values
        val_mask = dstr_series.isin(val_dates).values

        m2, w2 = _fit_v2_models(
            X_v2_cs[in_mask] if np.sum(in_mask) >= 2000 else X_v2_cs[tr_mask],
            y_rk[in_mask] if np.sum(in_mask) >= 2000 else y_rk[tr_mask],
            X_v2_cs[val_mask] if np.sum(val_mask) >= 300 else None,
            y_rk[val_mask] if np.sum(val_mask) >= 300 else None,
        )
        X_t2 = X_v2_cs[test_mask]
        p2_raw = sum(w2[mk] * np.asarray(mdl.predict(X_t2), dtype=np.float64) for mk, mdl in m2.items())

        test_sub = panel.loc[test_mask, ["dstr", "code", "ind", "hard_minefield", "pit_is_loss", "fwd10"]].copy()
        test_sub["raw_v1"] = p1_raw
        test_sub["raw_v2"] = p2_raw
        for d_s, grp in test_sub.groupby("dstr", sort=False):
            s1 = _zscore(grp["raw_v1"].values.astype(np.float64))
            s2 = _zscore(grp["raw_v2"].values.astype(np.float64))
            fwd_v = grp["fwd10"].values.astype(np.float64)
            if len(grp) >= 20 and np.std(fwd_v) > 1e-8:
                v1_ics.append(float(np.corrcoef(s1, fwd_v)[0, 1]))
                v2_ics.append(float(np.corrcoef(s2, fwd_v)[0, 1]))
            g1 = grp[["code", "ind", "hard_minefield", "pit_is_loss"]].copy()
            g1["score"] = s1
            g2 = grp[["code", "ind", "hard_minefield", "pit_is_loss"]].copy()
            g2["score"] = s2
            v1_scores_map[str(d_s)] = g1
            v2_scores_map[str(d_s)] = g2

        print(f"OOS {y_oos} done: V1_w={w1}, V2_w={w2}", flush=True)

    # Final candidate V2 bundle fitted up to 16-day embargo before latest panel date (NEVER overwrites active bundle.joblib!)
    latest_panel_d = sorted(panel["dstr"].unique().tolist())[-1]
    emb_fin = pd.Timestamp(latest_panel_d) - pd.Timedelta(days=16)
    fin_dates = sorted(dstr_series[dstr_ts <= emb_fin].unique().tolist())[-150:]
    sp_fin = int(len(fin_dates) * 0.80)
    val_fin = set(fin_dates[sp_fin:])
    val_fin_cut = pd.Timestamp(fin_dates[sp_fin]) - pd.Timedelta(days=16)
    in_fin = set([d for d in fin_dates[:sp_fin] if pd.Timestamp(d) <= val_fin_cut])
    m2_f, w2_f = _fit_v2_models(
        X_v2_cs[dstr_series.isin(in_fin).values],
        y_rk[dstr_series.isin(in_fin).values],
        X_v2_cs[dstr_series.isin(val_fin).values],
        y_rk[dstr_series.isin(val_fin).values],
    )
    last_v2_bundle = {
        "features": ALL_V2_FEATURES,
        "models": m2_f,
        "weights": w2_f,
        "version": "u3_v2_candidate_purged_embargo",
        "trained_range": f"{fin_dates[0]} ~ {fin_dates[-1]}",
    }

    eval_8yr = [d for d in sorted(v1_scores_map.keys()) if "2019-01-01" <= d <= "2026-12-31"]
    eval_5yr = [d for d in sorted(v1_scores_map.keys()) if "2022-01-01" <= d <= "2026-12-31"]

    experiments = {}
    for label, s_map, cad, tp20, conv, loss_p in [
        ("M0_Baseline_10d_TP20", v1_scores_map, 10, True, False, 0.0),
        ("M1_Active5d_SmoothTrend", v1_scores_map, 5, False, False, 0.0),
        ("M2_M1_SoftLossPenalty", v1_scores_map, 5, False, False, 0.12),
        ("M3_V2Ensemble_PurgedEmbargo", v2_scores_map, 5, False, False, 0.08),
        ("M4_M3_ConvictionTop5", v2_scores_map, 5, False, True, 0.08),
    ]:
        experiments[label] = {
            "8yr_2019_2026": _simulate_portfolio(
                s_map, raw_fwd5_by_day, bm_map, bm_dates_sorted, eval_8yr,
                cadence_days=cad, hard_tp20=tp20, conviction_weighted=conv, loss_soft_penalty=loss_p,
            ),
            "5yr_2022_2026": _simulate_portfolio(
                s_map, raw_fwd5_by_day, bm_map, bm_dates_sorted, eval_5yr,
                cadence_days=cad, hard_tp20=tp20, conviction_weighted=conv, loss_soft_penalty=loss_p,
            ),
        }

    out_dir = strat.hub.data_dir / "ml_models" / "u3_midsmall_o6"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(last_v2_bundle, out_dir / "candidate_v2_bundle.joblib", compress=3)
    report = {
        "generated_at": date.today().isoformat(),
        "panel_date_span": f"{panel['dstr'].min()} ~ {panel['dstr'].max()}",
        "oos_span_8yr": f"{eval_8yr[0]} ~ {eval_8yr[-1]}",
        "oos_span_5yr": f"{eval_5yr[0]} ~ {eval_5yr[-1]}",
        "v1_mean_oos_ic": round(float(np.mean(v1_ics)) if v1_ics else 0.0, 4),
        "v2_mean_oos_ic": round(float(np.mean(v2_ics)) if v2_ics else 0.0, 4),
        "candidate_v2_weights": w2_f,
        "active_bundle_preserved": True,
        "candidate_bundle_path": str(out_dir / "candidate_v2_bundle.joblib"),
        "experiments": experiments,
    }
    (out_dir / "u3_v2_research_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
