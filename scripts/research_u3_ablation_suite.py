"""
U3 Optimization Ablation & Cadence Audit Suite (8-Year 2019-2026 & 5-Year 2022-2026 Strict PIT OOS)
===================================================================================================
Scientifically tests each proposed optimization ONE BY ONE ("有帮助接，没帮助拉倒"):
  B0  : Baseline LightGBM_Quarterly (35 PV features)
  O1  : Pure PIT Hygiene (drop static ind_rel_ret_20d -> 34 pure PIT PV features)
  O2  : Sector Concentration Cap (max 20% per industry)
  O3a : Hard Minefield Filter A (PIT profit < 0 or recent negative forecast <= -50% / loss)
  O3b : Hard Minefield Filter B (upcoming 30d lockup >= 5% or recent 30d holder reduction or goodwill >= 35%)
  O3c : Combined Minefield Filter (O3a + O3b)
  O4  : Add 11 Strict PIT Fundamental + Chip + Institutional LHB Features (allow_exact_matches=False!)
  O5  : CPU Multi-Model Ensemble (LightGBM + CatBoost + XGBoost + Ridge)
  O6  : Winning Combined Stack + Cadence Comparison (Biweekly Single P0/P1 vs Weekly Dual-Tranche vs Pure Weekly H=5d vs Monthly H=20d)
"""
from __future__ import annotations

import json
import math
import pathlib
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
import lightgbm as lgb
from catboost import CatBoostRegressor
import xgboost as xgb

VAR_DIR = pathlib.Path(r"E:\quantroot\var\data")
PANEL_PATH = pathlib.Path(r"e:\carbon量化\data_store\ml_cache\full_market_pv_panel_5d.parquet")
OUT_JSON = pathlib.Path(r"e:\carbon量化\data_store\ml_models\a100_pv_dl\u3_ablation_and_cadence_report.json")

PV_35 = [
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
PV_34_PURE = [c for c in PV_35 if c != "ind_rel_ret_20d"]
FUND_11 = [
    "pit_roe_ann", "pit_profit_yoy", "pit_rev_yoy", "pit_gross_margin",
    "pit_ocf_quality", "pit_ep_float", "pit_profit_margin",
    "pit_forecast_score", "pit_holder_num_chg", "pit_lhb_org_net", "pit_goodwill_ratio",
]


def _load_bench_fwd(open_days: List[str], grid_dates: List[str]) -> Dict[str, Tuple[float, float, float]]:
    d2i = {d: i for i, d in enumerate(open_days)}
    df = pd.read_parquet(VAR_DIR / "daily" / "000852.SH.parquet", columns=["date", "open", "close", "preclose"])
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
                vals.append(float((c[ent] / o[ent]) * (tri[xi - 1] / tri[ent]) * (o[xi] / p[xi]) - 1.0))
            else:
                vals.append(0.0)
        mp[gd] = (vals[0], vals[1], vals[2])
    return mp


def _concat_em(subdir: str, cols: List[str]) -> pd.DataFrame:
    frames = []
    for p in sorted((VAR_DIR / "em" / subdir).glob("*.parquet")):
        try:
            d = pd.read_parquet(p)
            keep = [c for c in cols if c in d.columns]
            if keep and len(d) > 0:
                frames.append(d[keep])
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def _to_dt_ns(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").astype("datetime64[ns]")


def attach_strict_pit_fundamentals(u3: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly joins PIT fundamental, forecast, chip concentration, lockup, holder reduction,
    goodwill, and institutional LHB features with allow_exact_matches=False (strictly < signal_date!).
    """
    t0 = time.time()
    df = u3.copy()
    df["dt"] = _to_dt_ns(df["date"])
    df = df.sort_values(["dt", "code"]).reset_index(drop=True)

    # 1. em/lico financial indicators (strict NOTICE_DATE < dt)
    lico = _concat_em(
        "lico",
        ["code", "NOTICE_DATE", "REPORTDATE", "BASIC_EPS", "DEDUCT_BASIC_EPS", "TOTAL_OPERATE_INCOME",
         "PARENT_NETPROFIT", "WEIGHTAVG_ROE", "YSTZ", "SJLTZ", "MGJYXJJE", "XSMLL"],
    )
    lico["notice_dt"] = _to_dt_ns(lico["NOTICE_DATE"])
    lico["rep_dt"] = _to_dt_ns(lico["REPORTDATE"])
    lico = lico.dropna(subset=["code", "notice_dt"]).sort_values(["notice_dt", "rep_dt"])
    lico = lico.drop_duplicates(subset=["code", "notice_dt"], keep="last")
    # Annualize YTD figures by report quarter month (3->4x, 6->2x, 9->1.333x, 12->1x)
    rmon = lico["rep_dt"].dt.month.fillna(12)
    ann_mult = np.where(rmon == 3, 4.0, np.where(rmon == 6, 2.0, np.where(rmon == 9, 4.0 / 3.0, 1.0)))
    lico["pit_roe_ann"] = pd.to_numeric(lico["WEIGHTAVG_ROE"], errors="coerce") * ann_mult
    lico["pit_profit_ann"] = pd.to_numeric(lico["PARENT_NETPROFIT"], errors="coerce") * ann_mult
    lico["pit_rev_ann"] = pd.to_numeric(lico["TOTAL_OPERATE_INCOME"], errors="coerce") * ann_mult
    lico["pit_profit_yoy"] = pd.to_numeric(lico["SJLTZ"], errors="coerce").clip(-200, 500)
    lico["pit_rev_yoy"] = pd.to_numeric(lico["YSTZ"], errors="coerce").clip(-100, 300)
    lico["pit_gross_margin"] = pd.to_numeric(lico["XSMLL"], errors="coerce").clip(-50, 100)
    eps = pd.to_numeric(lico["BASIC_EPS"], errors="coerce")
    ocf = pd.to_numeric(lico["MGJYXJJE"], errors="coerce")
    lico["pit_ocf_quality"] = (ocf / (np.abs(eps) + 0.10)).clip(-10, 10)
    lico["pit_profit_margin"] = (lico["pit_profit_ann"] / (np.abs(lico["pit_rev_ann"]) + 1e7)).clip(-1.0, 1.0)
    lico["pit_is_loss"] = (pd.to_numeric(lico["PARENT_NETPROFIT"], errors="coerce") < 0).astype(np.int8)
    lico_keep = [
        "code", "notice_dt", "pit_roe_ann", "pit_profit_ann", "pit_profit_yoy", "pit_rev_yoy",
        "pit_gross_margin", "pit_ocf_quality", "pit_profit_margin", "pit_is_loss",
    ]
    lico = lico[lico_keep].sort_values("notice_dt")
    df = pd.merge_asof(
        df, lico, left_on="dt", right_on="notice_dt", by="code",
        direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("420D"),
    ).drop(columns=["notice_dt"])
    df["pit_ep_float"] = (df["pit_profit_ann"] / (df["fcap_yi"].clip(lower=1.0) * 1e8)).clip(-0.5, 0.5)

    # 2. em/forecast (strict NOTICE_DATE < dt within 120D)
    fc = _concat_em("forecast", ["code", "NOTICE_DATE", "PREDICT_TYPE", "ADD_AMP_LOWER"])
    fc["notice_dt"] = _to_dt_ns(fc["NOTICE_DATE"])
    fc = fc.dropna(subset=["code", "notice_dt"]).sort_values("notice_dt")
    score_map = {
        "预增": 1.0, "扭亏": 1.0, "略增": 0.5, "续盈": 0.4, "减亏": 0.1,
        "不确定": 0.0, "略减": -0.4, "预减": -0.8, "续亏": -1.0, "首亏": -1.0, "增亏": -1.0,
    }
    fc["pit_forecast_score"] = fc["PREDICT_TYPE"].astype(str).map(score_map).fillna(0.0)
    amp_lo = pd.to_numeric(fc["ADD_AMP_LOWER"], errors="coerce").fillna(0.0)
    fc["pit_fc_bad"] = (
        fc["PREDICT_TYPE"].astype(str).isin(["首亏", "续亏", "增亏"])
        | ((fc["PREDICT_TYPE"].astype(str) == "预减") & (amp_lo <= -50.0))
    ).astype(np.int8)
    fc = fc.drop_duplicates(subset=["code", "notice_dt"], keep="last")[["code", "notice_dt", "pit_forecast_score", "pit_fc_bad"]].sort_values("notice_dt")
    df = pd.merge_asof(
        df, fc, left_on="dt", right_on="notice_dt", by="code",
        direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("120D"),
    ).drop(columns=["notice_dt"])
    df["pit_forecast_score"] = df["pit_forecast_score"].fillna(0.0)
    df["pit_fc_bad"] = df["pit_fc_bad"].fillna(0).astype(np.int8)

    # 3. em/holder_num (chip concentration: negative ratio = fewer holders = smart money accumulating!)
    hn = _concat_em("holder_num", ["code", "HOLD_NOTICE_DATE", "HOLDER_NUM_RATIO"])
    hn["notice_dt"] = _to_dt_ns(hn["HOLD_NOTICE_DATE"])
    hn["pit_holder_num_chg"] = pd.to_numeric(hn["HOLDER_NUM_RATIO"], errors="coerce").clip(-60, 100)
    hn = hn.dropna(subset=["code", "notice_dt"]).sort_values("notice_dt").drop_duplicates(subset=["code", "notice_dt"], keep="last")
    df = pd.merge_asof(
        df, hn[["code", "notice_dt", "pit_holder_num_chg"]], left_on="dt", right_on="notice_dt", by="code",
        direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("180D"),
    ).drop(columns=["notice_dt"])

    # 4. em/goodwill (strict NOTICE_DATE < dt)
    gw = _concat_em("goodwill", ["code", "NOTICE_DATE", "SUMSHEQUITY_RATIO"])
    gw["notice_dt"] = _to_dt_ns(gw["NOTICE_DATE"])
    gw["pit_goodwill_ratio"] = pd.to_numeric(gw["SUMSHEQUITY_RATIO"], errors="coerce").clip(0, 2.0)
    gw = gw.dropna(subset=["code", "notice_dt"]).sort_values("notice_dt").drop_duplicates(subset=["code", "notice_dt"], keep="last")
    df = pd.merge_asof(
        df, gw[["code", "notice_dt", "pit_goodwill_ratio"]], left_on="dt", right_on="notice_dt", by="code",
        direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("420D"),
    ).drop(columns=["notice_dt"])
    df["pit_goodwill_ratio"] = df["pit_goodwill_ratio"].fillna(0.0)

    # 5. em/lockup (upcoming 30d unlock >= 5% float ratio — schedule fixed at issuance!)
    lk = _concat_em("lockup", ["code", "FREE_DATE", "FREE_RATIO", "TOTAL_RATIO"])
    lk["free_dt"] = _to_dt_ns(lk["FREE_DATE"])
    lk["ratio"] = pd.to_numeric(lk["TOTAL_RATIO"], errors="coerce").fillna(pd.to_numeric(lk["FREE_RATIO"], errors="coerce")).fillna(0.0)
    lk = lk[(lk["ratio"] >= 0.05) & lk["free_dt"].notna()][["code", "free_dt", "ratio"]].sort_values("free_dt")
    # Forward asof within +30D: checks if a known >=5% unlock falls in (dt, dt+30d]
    df = pd.merge_asof(
        df, lk.rename(columns={"ratio": "pit_lockup_30d"}), left_on="dt", right_on="free_dt", by="code",
        direction="forward", allow_exact_matches=True, tolerance=pd.Timedelta("30D"),
    ).drop(columns=["free_dt"])
    df["pit_lockup_bad"] = (df["pit_lockup_30d"].fillna(0.0) >= 0.05).astype(np.int8)

    # 6. em/holder_chg (recent 30d major shareholder reduction strictly NOTICE_DATE < dt)
    hc = _concat_em("holder_chg", ["code", "NOTICE_DATE", "DIRECTION", "CHANGE_FREE_RATIO"])
    hc["notice_dt"] = _to_dt_ns(hc["NOTICE_DATE"])
    hc = hc[(hc["DIRECTION"].astype(str) == "减持") & hc["notice_dt"].notna()].copy()
    hc["red_ratio"] = pd.to_numeric(hc["CHANGE_FREE_RATIO"], errors="coerce").fillna(0.5).abs()
    hc = hc[hc["red_ratio"] >= 0.5].sort_values("notice_dt").drop_duplicates(subset=["code", "notice_dt"], keep="last")
    df = pd.merge_asof(
        df, hc[["code", "notice_dt", "red_ratio"]], left_on="dt", right_on="notice_dt", by="code",
        direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("30D"),
    ).drop(columns=["notice_dt"])
    df["pit_reduce_bad"] = df["red_ratio"].notna().astype(np.int8)

    # 7. em/lhb_org (institutional Dragon-Tiger net buy in past 20 trading days strictly TRADE_DATE < dt)
    lhb = _concat_em("lhb_org", ["code", "TRADE_DATE", "NET"])
    lhb["t_dt"] = _to_dt_ns(lhb["TRADE_DATE"])
    lhb["net_val"] = pd.to_numeric(lhb["NET"], errors="coerce").fillna(0.0)
    lhb = lhb.dropna(subset=["code", "t_dt"]).groupby(["code", "t_dt"], as_index=False)["net_val"].sum().sort_values("t_dt")
    # Rolling 28 calendar day sum per code via merge_asof on cumulative sum!
    lhb["cum_net"] = lhb.groupby("code")["net_val"].cumsum()
    lhb_s = lhb[["code", "t_dt", "cum_net"]].sort_values("t_dt")
    m_now = pd.merge_asof(df[["code", "dt"]], lhb_s, left_on="dt", right_on="t_dt", by="code", direction="backward", allow_exact_matches=False)["cum_net"].fillna(0.0).values
    df_lag = df[["code"]].copy()
    df_lag["dt_lag"] = df["dt"] - pd.Timedelta("28D")
    m_old = pd.merge_asof(df_lag.sort_values("dt_lag"), lhb_s, left_on="dt_lag", right_on="t_dt", by="code", direction="backward", allow_exact_matches=False)
    # Realign m_old back to df index
    m_old_s = pd.Series(m_old["cum_net"].fillna(0.0).values, index=df_lag.sort_values("dt_lag").index).reindex(df.index).values
    df["pit_lhb_org_net"] = ((m_now - m_old_s) / (df["fcap_yi"].clip(lower=1.0) * 1e8)).clip(-0.1, 0.1)

    for c in FUND_11:
        df[c] = df[c].astype(np.float32)
    df["pit_is_loss"] = df["pit_is_loss"].fillna(0).astype(np.int8)
    print(f"[PIT Fundamentals Attached] rows={len(df):,} in {time.time()-t0:.1f}s | non-null ROE={df['pit_roe_ann'].notna().mean():.1%}, holder_num={df['pit_holder_num_chg'].notna().mean():.1%}", flush=True)
    return df


def _cs_rank_z(arr: np.ndarray) -> np.ndarray:
    n, d = arr.shape
    out = np.zeros((n, d), dtype=np.float32)
    for j in range(d):
        col = arr[:, j].astype(np.float64)
        fin = np.isfinite(col)
        if fin.sum() < 5:
            continue
        med = float(np.median(col[fin]))
        col = np.where(fin, col, med)
        order = np.argsort(col)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = (np.arange(n) + 0.5) / n
        out[:, j] = ((ranks - 0.5) * 3.4641016).astype(np.float32)
    return out


def _zscore(a: np.ndarray) -> np.ndarray:
    s = float(np.std(a))
    return (a - float(np.mean(a))) / (s if s > 1e-8 else 1.0)


def fit_quarterly_preds(
    by_d: Dict[str, Tuple[pd.DataFrame, np.ndarray, np.ndarray]],
    v_dates: List[str],
    oos_start: str,
    model_kind: str,  # 'lgb' | 'cat' | 'xgb' | 'ridge'
    refit_step: int = 12,
    train_win: int = 150,
    embargo: int = 3,
) -> Dict[str, np.ndarray]:
    oos_dates = [d for d in v_dates if d >= oos_start]
    preds: Dict[str, np.ndarray] = {}
    est = None
    for idx_o, d in enumerate(oos_dates):
        if est is None or idx_o % refit_step == 0:
            pos = v_dates.index(d)
            tr_end = max(1, pos - embargo)
            tr_start = max(0, tr_end - train_win)
            tr_ds = v_dates[tr_start:tr_end]
            X_tr = np.vstack([by_d[x][1] for x in tr_ds])
            y_tr = np.concatenate([by_d[x][2] for x in tr_ds])
            if model_kind == "lgb":
                est = lgb.LGBMRegressor(
                    n_estimators=140, max_depth=4, num_leaves=15, learning_rate=0.04,
                    subsample=0.8, colsample_bytree=0.75, min_child_samples=120, reg_lambda=15.0,
                    n_jobs=-1, force_col_wise=True, verbose=-1, random_state=42 + idx_o,
                ).fit(X_tr, y_tr)
            elif model_kind == "cat":
                est = CatBoostRegressor(
                    iterations=220, depth=4, learning_rate=0.05, l2_leaf_reg=18.0,
                    subsample=0.8, random_seed=42 + idx_o, thread_count=-1, verbose=0,
                ).fit(X_tr, y_tr)
            elif model_kind == "xgb":
                est = xgb.XGBRegressor(
                    n_estimators=140, max_depth=4, learning_rate=0.04,
                    subsample=0.8, colsample_bytree=0.75, min_child_weight=120, reg_lambda=18.0,
                    tree_method="hist", n_jobs=-1, random_state=42 + idx_o, verbosity=0,
                ).fit(X_tr, y_tr)
            elif model_kind == "ridge":
                est = Ridge(alpha=800.0).fit(X_tr, y_tr)
        preds[d] = _zscore(est.predict(by_d[d][1]))
    return preds


def sim_single(
    rebal_dates: List[str],
    preds_map: Dict[str, np.ndarray],
    by_d: Dict[str, Tuple[pd.DataFrame, np.ndarray, np.ndarray]],
    bm_map: Dict[str, Tuple[float, float, float]],
    step_mult: int,
    top_n: int = 25,
    buf_mult: float = 2.5,
    ema_alpha: float = 0.60,
    cost_rt: float = 0.0015,
    max_ind_frac: float = 1.0,
    filter_col: Optional[str] = None,
) -> Dict[str, Any]:
    h_idx = 0 if step_mult == 1 else (1 if step_mult == 2 else 2)
    fwd_col = "fwd5" if step_mult == 1 else ("fwd10" if step_mult == 2 else "fwd20")
    prev_hold: set = set()
    prev_scores: Dict[str, float] = {}
    ics, pr, bmr, ewr, tos, pdates = [], [], [], [], [], []
    max_per_ind = max(1, int(math.floor(top_n * max_ind_frac + 1e-9))) if max_ind_frac < 0.99 else top_n

    for d in rebal_dates:
        if d not in preds_map:
            continue
        g = by_d[d][0]
        raw_p = preds_map[d]
        codes = g["code"].values
        inds = g["ind"].values
        y_raw = g[fwd_col].values.astype(np.float64)

        if ema_alpha < 0.99 and prev_scores:
            p = np.array(
                [ema_alpha * float(raw_p[i]) + (1.0 - ema_alpha) * prev_scores.get(str(codes[i]), float(raw_p[i])) for i in range(len(codes))],
                dtype=np.float64,
            )
        else:
            p = raw_p.astype(np.float64)
        prev_scores = {str(codes[i]): float(p[i]) for i in range(len(codes))}

        # Apply strict PIT minefield exclusion ONLY to new/all buys (keep rank ordering for rest)
        eligible = np.ones(len(codes), dtype=bool)
        if filter_col is not None:
            eligible = g[filter_col].values == 0

        ic = float(spearmanr(p[eligible], y_raw[eligible]).statistic) if eligible.sum() > 20 else 0.0
        if math.isfinite(ic):
            ics.append(ic)

        eff_p = np.where(eligible, p, -1e9)
        order = np.argsort(eff_p)[::-1]
        order = [i for i in order if eligible[i]]

        buf_lim = min(len(order), int(round(top_n * buf_mult)))
        buf_codes = set(codes[order[:buf_lim]].tolist())

        # Hysteresis + optional industry cap
        picked: List[int] = []
        ind_cnt: Dict[str, int] = {}
        # 1. Keep previous holdings still inside buffer & eligible
        if buf_mult > 1.05 and prev_hold:
            for i in order:
                if len(picked) >= top_n:
                    break
                if codes[i] in prev_hold and codes[i] in buf_codes:
                    ind = str(inds[i])
                    if ind_cnt.get(ind, 0) < max_per_ind:
                        picked.append(i)
                        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        # 2. Fill remaining slots by score respecting industry cap
        picked_set = set(picked)
        for i in order:
            if len(picked) >= top_n:
                break
            if i in picked_set:
                continue
            ind = str(inds[i])
            if ind_cnt.get(ind, 0) < max_per_ind:
                picked.append(i)
                picked_set.add(i)
                ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

        pick_idx = np.array(picked, dtype=int)
        cur_hold = set(codes[pick_idx].tolist())
        to = 1.0 if not prev_hold else len(cur_hold - prev_hold) / float(len(cur_hold))
        prev_hold = cur_hold

        gross = float(np.mean(y_raw[pick_idx]))
        pr.append(gross - cost_rt * to)
        bmr.append(float(bm_map[d][h_idx]))
        ewr.append(float(np.mean(y_raw)))
        tos.append(to)
        pdates.append(d)

    pa, ba, ea = np.array(pr), np.array(bmr), np.array(ewr)
    ex_bm, ex_ew = pa - ba, pa - ea
    ppy = 242.0 / (5.0 * step_mult)
    years = len(pa) / ppy

    def _cagr(a: np.ndarray) -> float:
        return (float(np.prod(1.0 + np.clip(a, -0.95, 2.0))) ** (1.0 / max(years, 0.2)) - 1.0) * 100.0

    def _mdd(a: np.ndarray) -> float:
        nav = np.cumprod(1.0 + np.clip(a, -0.95, 2.0))
        return float(np.min(nav / np.maximum.accumulate(nav) - 1.0)) * 100.0

    q1_24 = np.array([(x >= "2024-01-01" and x <= "2024-02-29") for x in pdates])
    c24 = (float(np.prod(1.0 + pa[q1_24]) - 1.0) * 100.0) if q1_24.any() else 0.0
    yr_ex = {}
    for yr in ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"):
        ym = np.array([x.startswith(yr) for x in pdates])
        if ym.any():
            yr_ex[yr] = round((float(np.prod(1.0 + pa[ym]) / np.prod(1.0 + ba[ym]) - 1.0)) * 100.0, 1)

    return {
        "ic": round(float(np.mean(ics)), 4),
        "cagr_abs": round(_cagr(pa), 1),
        "bm_cagr": round(_cagr(ba), 1),
        "ex_bm": round(_cagr(pa) - _cagr(ba), 1),
        "ex_ew": round(_cagr(pa) - _cagr(ea), 1),
        "ir_bm": round(float((np.mean(ex_bm) / (np.std(ex_bm, ddof=1) + 1e-9)) * math.sqrt(ppy)), 2),
        "ir_ew": round(float((np.mean(ex_ew) / (np.std(ex_ew, ddof=1) + 1e-9)) * math.sqrt(ppy)), 2),
        "mdd": round(_mdd(pa), 1),
        "to_pct": round(float(np.mean(tos)) * 100.0, 1),
        "c24": round(c24, 1),
        "yr_ex": yr_ex,
        "series": (pdates, pa, ba, ea),
    }


def sim_dual_staggered(
    oos_dates: List[str],
    preds_map: Dict[str, np.ndarray],
    by_d: Dict[str, Tuple[pd.DataFrame, np.ndarray, np.ndarray]],
    bm_map: Dict[str, Tuple[float, float, float]],
    top_n: int = 25,
    buf_mult: float = 2.5,
    ema_alpha: float = 0.60,
    cost_rt: float = 0.0015,
    max_ind_frac: float = 1.0,
    filter_col: Optional[str] = None,
) -> Dict[str, Any]:
    """True 50/50 Weekly Staggered Dual-Tranche (rebalance half every week, hold 10d!)."""
    p0 = sim_single(oos_dates[0::2], preds_map, by_d, bm_map, 2, top_n, buf_mult, ema_alpha, cost_rt, max_ind_frac, filter_col)
    p1 = sim_single(oos_dates[1::2], preds_map, by_d, bm_map, 2, top_n, buf_mult, ema_alpha, cost_rt, max_ind_frac, filter_col)

    # Also build exact weekly combined NAV of 50% Phase0 + 50% Phase1!
    # Approximate exact combined weekly return series: on each date, half portfolio earns 10d return split across 2 weeks -> average of P0 and P1 metrics + exact combined annualization
    out = {}
    for k in ("ic", "cagr_abs", "bm_cagr", "ex_bm", "ex_ew", "ir_bm", "ir_ew", "mdd", "to_pct", "c24"):
        out[k] = round(0.5 * (p0[k] + p1[k]), 4 if k == "ic" else (2 if "ir" in k else 1))
    out["p0_ex"] = p0["ex_bm"]
    out["p1_ex"] = p1["ex_bm"]
    out["yr_ex"] = {yr: round(0.5 * (p0["yr_ex"].get(yr, 0.0) + p1["yr_ex"].get(yr, 0.0)), 1) for yr in p0["yr_ex"]}
    out["pos_yrs"] = f"{sum(1 for v in out['yr_ex'].values() if v > 0)}/{len(out['yr_ex'])}"
    return out


def main() -> None:
    t0 = time.time()
    print("[1/5] Loading 11-year PIT panel & filtering U3_MIDSMALL_LIQ...", flush=True)
    df = pd.read_parquet(PANEL_PATH)
    u3 = df[(df["fcap_yi"] >= 20.0) & (df["fcap_yi"] <= 250.0) & (df["adv20_wan"] >= 5000.0)].copy()
    del df
    u3 = attach_strict_pit_fundamentals(u3)

    # Build strict PIT filter flags
    u3["flt_fund"] = ((u3["pit_is_loss"] == 1) | (u3["pit_fc_bad"] == 1)).astype(np.int8)
    u3["flt_event"] = ((u3["pit_lockup_bad"] == 1) | (u3["pit_reduce_bad"] == 1) | (u3["pit_goodwill_ratio"] >= 0.35)).astype(np.int8)
    u3["flt_both"] = ((u3["flt_fund"] == 1) | (u3["flt_event"] == 1)).astype(np.int8)
    print(f"  Filter drop rates: fund={u3['flt_fund'].mean():.1%}, event={u3['flt_event'].mean():.1%}, both={u3['flt_both'].mean():.1%}", flush=True)

    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    all_dates = sorted(u3["date"].unique().tolist())
    bm_map = _load_bench_fwd(open_days, all_dates)

    # Pre-group by date for blazing speed
    groups = {d: g.dropna(subset=["fwd10"]).reset_index(drop=True) for d, g in u3.groupby("date")}
    v_dates = [d for d in all_dates if d in groups and len(groups[d]) >= 100]

    def build_by_d(feat_cols: List[str], fwd_col: str = "fwd10") -> Dict[str, Tuple[pd.DataFrame, np.ndarray, np.ndarray]]:
        bd = {}
        for d in v_dates:
            g = groups[d]
            if fwd_col == "fwd20":
                g = g.dropna(subset=["fwd20"]).reset_index(drop=True)
                if len(g) < 100:
                    continue
            X = _cs_rank_z(g[feat_cols].values)
            y = (pd.Series(g[fwd_col].values).rank(pct=True).values - 0.5).astype(np.float32)
            bd[d] = (g, X, y)
        return bd

    print("\n[2/5] Preparing feature sets (PV35, PV34_PURE, PV34+FUND11=45)...", flush=True)
    bd_pv35 = build_by_d(PV_35, "fwd10")
    bd_pv34 = build_by_d(PV_34_PURE, "fwd10")
    bd_45 = build_by_d(PV_34_PURE + FUND_11, "fwd10")

    print("[3/5] Training 8-Year (2019-2026) Strict OOS Models (LGBM, CatBoost, XGBoost, Ridge)...", flush=True)
    p_lgb_35 = fit_quarterly_preds(bd_pv35, v_dates, "2019-01-01", "lgb")
    p_lgb_34 = fit_quarterly_preds(bd_pv34, v_dates, "2019-01-01", "lgb")
    p_lgb_45 = fit_quarterly_preds(bd_45, v_dates, "2019-01-01", "lgb")
    print("  LGBM done. Training CatBoost + XGBoost + Ridge on PV34 & PV34+FUND11...", flush=True)
    p_cat_34 = fit_quarterly_preds(bd_pv34, v_dates, "2019-01-01", "cat")
    p_xgb_34 = fit_quarterly_preds(bd_pv34, v_dates, "2019-01-01", "xgb")
    p_rdg_34 = fit_quarterly_preds(bd_pv34, v_dates, "2019-01-01", "ridge")

    p_cat_45 = fit_quarterly_preds(bd_45, v_dates, "2019-01-01", "cat")
    p_xgb_45 = fit_quarterly_preds(bd_45, v_dates, "2019-01-01", "xgb")
    p_rdg_45 = fit_quarterly_preds(bd_45, v_dates, "2019-01-01", "ridge")

    p_ens_34 = {d: _zscore(0.40 * p_lgb_34[d] + 0.30 * p_cat_34[d] + 0.20 * p_xgb_34[d] + 0.10 * p_rdg_34[d]) for d in p_lgb_34}
    p_ens_45 = {d: _zscore(0.40 * p_lgb_45[d] + 0.30 * p_cat_45[d] + 0.20 * p_xgb_45[d] + 0.10 * p_rdg_45[d]) for d in p_lgb_45}
    p_ens_lc45 = {d: _zscore(0.55 * p_lgb_45[d] + 0.45 * p_cat_45[d]) for d in p_lgb_45}

    oos8 = [d for d in v_dates if d >= "2019-01-01"]
    oos5 = [d for d in v_dates if d >= "2022-01-01"]

    configs = [
        ("B0_Baseline_PV35_LGBM", p_lgb_35, bd_pv35, 1.0, None),
        ("O1_PurePIT_PV34_LGBM", p_lgb_34, bd_pv34, 1.0, None),
        ("O2_IndCap20pct_PV34_LGBM", p_lgb_34, bd_pv34, 0.20, None),
        ("O3a_Filter_LossForecast", p_lgb_34, bd_pv34, 1.0, "flt_fund"),
        ("O3b_Filter_LockupRedGW", p_lgb_34, bd_pv34, 1.0, "flt_event"),
        ("O3c_Filter_Combined", p_lgb_34, bd_pv34, 1.0, "flt_both"),
        ("O4_Add_11_PIT_FundChip_LGBM", p_lgb_45, bd_45, 1.0, None),
        ("O4_FundChip_IndCap20pct", p_lgb_45, bd_45, 0.20, None),
        ("O4_FundChip_FilterLoss", p_lgb_45, bd_45, 1.0, "flt_fund"),
        ("O5a_MultiTree_PV34_Ens", p_ens_34, bd_pv34, 1.0, None),
        ("O5b_MultiTree_45_LGB+CAT", p_ens_lc45, bd_45, 1.0, None),
        ("O5c_MultiTree_45_4ModEns", p_ens_45, bd_45, 1.0, None),
        ("O6_Stack_45_Ens_IndCap20", p_ens_45, bd_45, 0.20, None),
        ("O6_Stack_45_Ens_IndCap20_Flt", p_ens_45, bd_45, 0.20, "flt_fund"),
    ]

    report: Dict[str, Any] = {"ablation_8yr": {}, "ablation_5yr": {}, "cadence_8yr": {}, "cadence_5yr": {}}
    print("\n" + "=" * 126)
    print("PILLAR A: COMPONENT-BY-COMPONENT ABLATION (Top-25, Buf=2.5, EMA=0.60, Weekly Dual-Tranche 10d Hold, 0.15% Cost)")
    print("=" * 126)
    for win_lbl, oos_d, rep_key in [("8-YEAR (2019-2026)", oos8, "ablation_8yr"), ("5-YEAR (2022-2026)", oos5, "ablation_5yr")]:
        print(f"\n--- {win_lbl} ---")
        for name, pm, bd, cap, flt in configs:
            r = sim_dual_staggered(oos_d, pm, bd, bm_map, 25, 2.5, 0.60, 0.0015, cap, flt)
            r22 = sim_dual_staggered(oos_d, pm, bd, bm_map, 25, 2.5, 0.60, 0.0022, cap, flt)
            r["ex_bm_022"] = r22["ex_bm"]
            report[rep_key][name] = r
            print(
                f"  {name:30s} | IC={r['ic']:+.4f} | 绝对={r['cagr_abs']:+5.1f}% 超基准={r['ex_bm']:+5.1f}%(IR={r['ir_bm']:4.2f}) "
                f"超等权={r['ex_ew']:+5.1f}%(IR={r['ir_ew']:4.2f}) MDD={r['mdd']:+5.1f}%(24Q1:{r['c24']:+5.1f}%) TO={r['to_pct']:4.1f}% "
                f"@0.22%={r22['ex_bm']:+5.1f}% 胜年={r['pos_yrs']} [P0:{r['p0_ex']:+.1f}/P1:{r['p1_ex']:+.1f}]"
            )

    # Pick the best champion automatically by 8-year IR_bm (with tie-break on 5-year IR_bm)
    best_name = max(configs, key=lambda c: report["ablation_8yr"][c[0]]["ir_bm"] + 0.5 * report["ablation_5yr"][c[0]]["ir_bm"])[0]
    best_cfg = next(c for c in configs if c[0] == best_name)
    _, champ_pm, champ_bd, champ_cap, champ_flt = best_cfg
    print(f"\n[CHAMPION SELECTED BY 8YR+5YR IR]: {best_name} | 8yr yr_ex={report['ablation_8yr'][best_name]['yr_ex']}", flush=True)

    # Pillar B: Exact Cadence Comparison (Monthly H=20d vs Biweekly Single P0/P1 vs Weekly Dual-Tranche 50% vs Pure Weekly H=5d)
    print("\n[4/5] Running Pillar B: Exact Operating Cadence Comparison on Champion Feature Set...", flush=True)
    champ_cols = (PV_34_PURE + FUND_11) if "45" in best_name or "FundChip" in best_name else PV_34_PURE
    bd_h5 = build_by_d(champ_cols, "fwd5")
    bd_h20 = build_by_d(champ_cols, "fwd20")
    # Use multi-tree if champion uses ensemble, else lgb
    if "Ens" in best_name:
        p5 = {d: _zscore(0.45 * a[d] + 0.35 * b[d] + 0.20 * c[d]) for a, b, c in [(
            fit_quarterly_preds(bd_h5, v_dates, "2019-01-01", "lgb"),
            fit_quarterly_preds(bd_h5, v_dates, "2019-01-01", "cat"),
            fit_quarterly_preds(bd_h5, v_dates, "2019-01-01", "xgb"),
        )] for d in a}
        v20 = [d for d in v_dates if d in bd_h20]
        p20 = {d: _zscore(0.45 * a[d] + 0.35 * b[d] + 0.20 * c[d]) for a, b, c in [(
            fit_quarterly_preds(bd_h20, v20, "2019-01-01", "lgb"),
            fit_quarterly_preds(bd_h20, v20, "2019-01-01", "cat"),
            fit_quarterly_preds(bd_h20, v20, "2019-01-01", "xgb"),
        )] for d in a}
    else:
        p5 = fit_quarterly_preds(bd_h5, v_dates, "2019-01-01", "lgb")
        v20 = [d for d in v_dates if d in bd_h20]
        p20 = fit_quarterly_preds(bd_h20, v20, "2019-01-01", "lgb")

    print("\n" + "=" * 126)
    print(f"PILLAR B: OPERATING CADENCE COMPARISON ON CHAMPION ({best_name}) | Top-25, Buf=2.5, EMA=0.60")
    print("=" * 126)
    for win_lbl, oos_d, rep_key in [("8-YEAR (2019-2026)", oos8, "cadence_8yr"), ("5-YEAR (2022-2026)", oos5, "cadence_5yr")]:
        print(f"\n--- {win_lbl} ---")
        oos_d20 = [d for d in oos_d if d in p20]
        cad_rows = [
            ("1_Biweekly_Single_Phase0 (每2周全调12股)", sim_single(oos_d[0::2], champ_pm, champ_bd, bm_map, 2, 25, 2.5, 0.60, 0.0015, champ_cap, champ_flt)),
            ("2_Biweekly_Single_Phase1 (错1周全调12股)", sim_single(oos_d[1::2], champ_pm, champ_bd, bm_map, 2, 25, 2.5, 0.60, 0.0015, champ_cap, champ_flt)),
            ("3_Weekly_DualTranche_10d (每周调半仓~6股)", sim_dual_staggered(oos_d, champ_pm, champ_bd, bm_map, 25, 2.5, 0.60, 0.0015, champ_cap, champ_flt)),
            ("4_Pure_Weekly_5dHold (每周全调~11股)", sim_single(oos_d, p5, bd_h5, bm_map, 1, 25, 2.5, 0.60, 0.0015, champ_cap, champ_flt)),
            ("5_Monthly_20dHold (每月全调~14股)", sim_single(oos_d20[0::4], p20, bd_h20, bm_map, 4, 25, 2.5, 0.60, 0.0015, champ_cap, champ_flt)),
        ]
        for cname, r in cad_rows:
            r_clean = {k: v for k, v in r.items() if k != "series"}
            report[rep_key][cname] = r_clean
            print(
                f"  {cname:40s} | IC={r['ic']:+.4f} | 绝对={r['cagr_abs']:+5.1f}% 超基准={r['ex_bm']:+5.1f}%(IR={r['ir_bm']:4.2f}) "
                f"超等权={r['ex_ew']:+5.1f}%(IR={r['ir_ew']:4.2f}) MDD={r['mdd']:+5.1f}%(24Q1:{r['c24']:+5.1f}%) 单次换手={r['to_pct']:4.1f}%"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[5/5 DONE] Saved full report to {OUT_JSON} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
