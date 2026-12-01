"""
Strict PIT 8-Year (2019-2026) & 5-Year (2022-2026) Minefield Gate Audit for U3 O6 Top-5 / Top-3
================================================================================================
Tests financial, cash-crunch, delisting-redline, forecast-bomb, goodwill/lockup/reduction, and
extreme-downtrend hard gates strictly Point-in-Time (NOTICE_DATE < signal_date, allow_exact_matches=False)
on the exact O6 4-model ensemble (40% LGBM + 30% CatBoost + 20% XGB + 10% Ridge), averaged across
both biweekly phases (P0 & P1) to eliminate phase luck.

Also exports Top-12 candidate (date, code) pairs across 2019-2026 so Part 2 can empirically backtest
REAL historical CNINFO text-announcement gates (judicial auction, share freeze, CSRC investigation,
regulatory inquiry letters, frequent pledge extensions) strictly PIT!
"""
from __future__ import annotations

import json
import math
import pathlib
import pickle
import time
import warnings
from typing import Any, Callable, Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scripts.research_u3_ablation_suite import (
    FUND_11,
    PANEL_PATH,
    PV_34_PURE,
    VAR_DIR,
    _concat_em,
    _cs_rank_z,
    _load_bench_fwd,
    _to_dt_ns,
    _zscore,
    attach_strict_pit_fundamentals,
    fit_quarterly_preds,
)

CACHE_DIR = pathlib.Path(r"e:\carbon量化\data_store\ml_cache")
OUT_JSON = pathlib.Path(r"e:\carbon量化\data_store\ml_models\a100_pv_dl\u3_minefield_gate_audit.json")
PREDS_CACHE = CACHE_DIR / "u3_o6_oos_preds_8yr.pkl"
TOP12_EXPORT = CACHE_DIR / "u3_o6_top12_candidates_8yr.parquet"


def attach_extended_pit_minefields(df_in: pd.DataFrame) -> pd.DataFrame:
    """Attaches strict PIT balance-sheet, deducted-profit, operating-cashflow & revenue flags."""
    t0 = time.time()
    df = df_in.copy()
    if "dt" not in df.columns:
        df["dt"] = _to_dt_ns(df["date"])
    df = df.sort_values(["dt", "code"]).reset_index(drop=True)

    # 1. Balance sheet (strict NOTICE_DATE < dt)
    bal = _concat_em(
        "balance",
        ["code", "NOTICE_DATE", "REPORT_DATE", "TOTAL_ASSETS", "TOTAL_LIABILITIES",
         "TOTAL_EQUITY", "MONETARYFUNDS", "CURRENT_RATIO", "DEBT_ASSET_RATIO", "SHORT_LOAN"],
    )
    bal["notice_dt"] = _to_dt_ns(bal["NOTICE_DATE"])
    bal["rep_dt"] = _to_dt_ns(bal["REPORT_DATE"])
    bal = bal.dropna(subset=["code", "notice_dt"]).sort_values(["notice_dt", "rep_dt"])
    bal = bal.drop_duplicates(subset=["code", "notice_dt"], keep="last")
    bal["pit_assets_yi"] = pd.to_numeric(bal["TOTAL_ASSETS"], errors="coerce") / 1e8
    bal["pit_liab_yi"] = pd.to_numeric(bal["TOTAL_LIABILITIES"], errors="coerce") / 1e8
    bal["pit_equity_yi"] = pd.to_numeric(bal["TOTAL_EQUITY"], errors="coerce") / 1e8
    bal["pit_cash_yi"] = pd.to_numeric(bal["MONETARYFUNDS"], errors="coerce") / 1e8
    bal["pit_curr_ratio"] = pd.to_numeric(bal["CURRENT_RATIO"], errors="coerce")
    dr_raw = pd.to_numeric(bal["DEBT_ASSET_RATIO"], errors="coerce")
    dr_calc = (bal["pit_liab_yi"] / bal["pit_assets_yi"].clip(lower=1e-4)) * 100.0
    bal["pit_debt_ratio"] = dr_raw.fillna(dr_calc)
    b_keep = ["code", "notice_dt", "pit_assets_yi", "pit_liab_yi", "pit_equity_yi", "pit_cash_yi", "pit_curr_ratio", "pit_debt_ratio"]
    df = pd.merge_asof(
        df, bal[b_keep].sort_values("notice_dt"),
        left_on="dt", right_on="notice_dt", by="code",
        direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("420D"),
    ).drop(columns=["notice_dt"])

    # 2. Income statement (strict NOTICE_DATE < dt): deducted net profit + annualized revenue + 2-report consecutive loss
    inc = _concat_em(
        "income",
        ["code", "NOTICE_DATE", "REPORT_DATE", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "TOTAL_OPERATE_INCOME"],
    )
    inc["notice_dt"] = _to_dt_ns(inc["NOTICE_DATE"])
    inc["rep_dt"] = _to_dt_ns(inc["REPORT_DATE"])
    inc = inc.dropna(subset=["code", "notice_dt"]).sort_values(["code", "notice_dt", "rep_dt"])
    inc = inc.drop_duplicates(subset=["code", "notice_dt"], keep="last")
    rmon = inc["rep_dt"].dt.month.fillna(12)
    ann_mult = np.where(rmon == 3, 4.0, np.where(rmon == 6, 2.0, np.where(rmon == 9, 4.0 / 3.0, 1.0)))
    inc["pit_inc_rev_ann_yi"] = (pd.to_numeric(inc["TOTAL_OPERATE_INCOME"], errors="coerce") * ann_mult) / 1e8
    inc["pit_inc_np"] = pd.to_numeric(inc["PARENT_NETPROFIT"], errors="coerce")
    inc["pit_inc_deduct_np"] = pd.to_numeric(inc["DEDUCT_PARENT_NETPROFIT"], errors="coerce")
    inc["pit_deduct_loss"] = (inc["pit_inc_deduct_np"] < 0).astype(np.int8)
    inc["pit_prev_np"] = inc.groupby("code")["pit_inc_np"].shift(1)
    inc["pit_consec2_loss"] = ((inc["pit_inc_np"] < 0) & (inc["pit_prev_np"] < 0)).astype(np.int8)
    i_keep = ["code", "notice_dt", "pit_inc_rev_ann_yi", "pit_deduct_loss", "pit_consec2_loss"]
    df = pd.merge_asof(
        df, inc[i_keep].sort_values("notice_dt"),
        left_on="dt", right_on="notice_dt", by="code",
        direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("420D"),
    ).drop(columns=["notice_dt"])

    # 3. Cashflow (strict NOTICE_DATE < dt): operating cashflow negative
    cf = _concat_em("cashflow", ["code", "NOTICE_DATE", "REPORT_DATE", "NETCASH_OPERATE"])
    cf["notice_dt"] = _to_dt_ns(cf["NOTICE_DATE"])
    cf["rep_dt"] = _to_dt_ns(cf["REPORT_DATE"])
    cf = cf.dropna(subset=["code", "notice_dt"]).sort_values(["notice_dt", "rep_dt"])
    cf = cf.drop_duplicates(subset=["code", "notice_dt"], keep="last")
    cf["pit_ocf_yi"] = pd.to_numeric(cf["NETCASH_OPERATE"], errors="coerce") / 1e8
    df = pd.merge_asof(
        df, cf[["code", "notice_dt", "pit_ocf_yi"]].sort_values("notice_dt"),
        left_on="dt", right_on="notice_dt", by="code",
        direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("420D"),
    ).drop(columns=["notice_dt"])

    # Fill safe defaults for flags
    for c in ("pit_deduct_loss", "pit_consec2_loss", "pit_is_loss", "pit_fc_bad", "pit_reduce_recent"):
        if c not in df.columns:
            df[c] = 0
        df[c] = df[c].fillna(0).astype(np.int8)

    # Precompute composite boolean minefield indicators (1 = BLOCKED, 0 = PASS)
    is_loss = df["pit_is_loss"].values == 1
    deduct_loss = df["pit_deduct_loss"].values == 1
    consec2_loss = df["pit_consec2_loss"].values == 1
    fc_bad = df["pit_fc_bad"].values == 1
    roe = df["pit_roe_ann"].fillna(0.0).values
    pm = df["pit_profit_margin"].fillna(0.0).values
    rev_yoy = df["pit_rev_yoy"].fillna(0.0).values
    rev_ann = df["pit_inc_rev_ann_yi"].fillna(99.0).values
    eq = df["pit_equity_yi"].fillna(99.0).values
    cash = df["pit_cash_yi"].fillna(99.0).values
    dr = df["pit_debt_ratio"].fillna(0.0).values
    cr = df["pit_curr_ratio"].fillna(2.0).values
    gw = df["pit_goodwill_ratio"].fillna(0.0).values
    lk = df["pit_lockup_30d"].fillna(0.0).values if "pit_lockup_30d" in df.columns else np.zeros(len(df))
    red = df["pit_reduce_recent"].values == 1
    dd120 = df["dd120"].fillna(0.0).values
    ret120 = df["ret_120d"].fillna(0.0).values

    df["mf_loss_np"] = is_loss.astype(np.int8)
    df["mf_loss_deduct"] = deduct_loss.astype(np.int8)
    df["mf_consec2_loss"] = consec2_loss.astype(np.int8)
    df["mf_deep_loss"] = (((roe <= -5.0) & is_loss) | ((pm <= -0.05) & is_loss) | fc_bad).astype(np.int8)
    # 2024 new A-share delisting redline + zombie check
    df["mf_delist_redline"] = (
        (eq <= 0.5)
        | ((rev_ann < 3.0) & (is_loss | deduct_loss))
        | (consec2_loss & (rev_yoy <= -15.0))
    ).astype(np.int8)
    # Cash crunch / severe leverage (catches stocks like Dishengli: debt 67.9%, cash 0.12亿)
    df["mf_cash_crunch"] = (
        (dr >= 75.0)
        | ((dr >= 62.0) & (cash < 0.50))
        | ((cr < 0.80) & (cash < 1.0))
        | (cash < 0.30)
    ).astype(np.int8)
    df["mf_rev_collapse"] = ((rev_yoy <= -25.0) & is_loss).astype(np.int8)
    df["mf_fc_bad"] = fc_bad.astype(np.int8)
    df["mf_event_overhang"] = ((lk >= 0.05) | red | (gw >= 0.35)).astype(np.int8)
    df["mf_freefall"] = ((dd120 <= -0.50) | (ret120 <= -0.45)).astype(np.int8)

    # Combined candidate gates
    df["mf_surgical_mild"] = (
        (df["mf_deep_loss"] == 1)
        | (df["mf_delist_redline"] == 1)
        | (df["mf_cash_crunch"] == 1)
        | (df["mf_rev_collapse"] == 1)
    ).astype(np.int8)
    df["mf_surgical_strict"] = (
        (df["mf_loss_np"] == 1)
        | (df["mf_delist_redline"] == 1)
        | (df["mf_cash_crunch"] == 1)
        | (df["mf_fc_bad"] == 1)
    ).astype(np.int8)
    df["mf_surgical_strict_plus_deduct"] = (
        (df["mf_loss_np"] == 1)
        | (df["mf_loss_deduct"] == 1)
        | (df["mf_delist_redline"] == 1)
        | (df["mf_cash_crunch"] == 1)
        | (df["mf_fc_bad"] == 1)
    ).astype(np.int8)
    df["mf_all_combined"] = (
        (df["mf_surgical_strict"] == 1)
        | (df["mf_event_overhang"] == 1)
    ).astype(np.int8)

    print(
        f"[Extended PIT Minefields] rows={len(df):,} in {time.time()-t0:.1f}s | "
        f"block rates: loss_np={df['mf_loss_np'].mean():.1%}, deep_loss={df['mf_deep_loss'].mean():.1%}, "
        f"delist={df['mf_delist_redline'].mean():.1%}, cash_crunch={df['mf_cash_crunch'].mean():.1%}, "
        f"mild={df['mf_surgical_mild'].mean():.1%}, strict={df['mf_surgical_strict'].mean():.1%}",
        flush=True,
    )
    return df


def sim_top_n_with_gate(
    rebal_dates: List[str],
    preds_map: Dict[str, np.ndarray],
    bd: Dict[str, Any],
    bm_map: Dict[str, Any],
    top_n: int,
    buf_rank_cut: int,
    max_per_ind: int,
    gate_col: str | None = None,
    ema_alpha: float = 0.60,
    cost_rt: float = 0.0015,
) -> Dict[str, Any]:
    prev_hold: set = set()
    prev_scores: Dict[str, float] = {}
    pr, bmr, ewr, tos, pdates = [], [], [], [], []
    stock_rets_all: List[float] = []
    stock_ex_all: List[float] = []
    blocked_top5_cnt = 0
    total_slots = 0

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

        raw_order = np.argsort(p)[::-1]
        eligible = np.ones(len(codes), dtype=bool)
        if gate_col is not None:
            eligible = (g[gate_col].values == 0)
            blocked_top5_cnt += int((~eligible[raw_order[:top_n]]).sum())
        total_slots += top_n

        order = [int(i) for i in raw_order if eligible[i]]
        buf_lim = min(len(order), max(top_n * 2, buf_rank_cut))
        buf_codes = set(codes[order[:buf_lim]].tolist())

        picked: List[int] = []
        ind_cnt: Dict[str, int] = {}
        if prev_hold:
            for i in order:
                if len(picked) >= top_n:
                    break
                if codes[i] in prev_hold and codes[i] in buf_codes:
                    ind = str(inds[i])
                    if ind_cnt.get(ind, 0) < max_per_ind:
                        picked.append(i)
                        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        ps = set(picked)
        for i in order:
            if len(picked) >= top_n:
                break
            if i in ps:
                continue
            ind = str(inds[i])
            if ind_cnt.get(ind, 0) < max_per_ind:
                picked.append(i)
                ps.add(i)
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
    c24 = (float(np.prod(1.0 + pa[q1])) - 1.0) * 100.0 if q1.any() else 0.0
    ir_bm = (float(np.mean(ex_bm)) / (float(np.std(ex_bm)) + 1e-9)) * math.sqrt(24.2)

    s_arr = np.array(stock_rets_all) * 100.0
    s_ex = np.array(stock_ex_all) * 100.0
    p_arr = pa * 100.0

    yr_ex = {}
    for yr in sorted(set(x[:4] for x in pdates)):
        m = np.array([x[:4] == yr for x in pdates])
        if m.sum() >= 3:
            yr_ex[yr] = round((float(np.prod(1.0 + pa[m])) - float(np.prod(1.0 + ba[m]))) * 100.0, 1)

    cagr_abs = cagr(pa)
    bm_cagr = cagr(ba)
    mdd_v = mdd(pa)
    return {
        "cagr_abs": round(cagr_abs, 2),
        "ex_bm": round(cagr_abs - bm_cagr, 2),
        "ir_bm": round(ir_bm, 2),
        "mdd": round(mdd_v, 2),
        "calmar": round(cagr_abs / max(1.0, abs(mdd_v)), 2),
        "c24": round(c24, 2),
        "to_pct": round(float(np.mean(tos)) * 100.0, 1),
        "worst_port_10d": round(float(np.min(p_arr)), 1),
        "worst_stock_10d": round(float(np.min(s_arr)), 1),
        "bomb_15_rate": round(float(np.mean(s_arr <= -15.0)) * 100.0, 2),
        "bomb_20_rate": round(float(np.mean(s_arr <= -20.0)) * 100.0, 2),
        "bomb_ex15_rate": round(float(np.mean(s_ex <= -15.0)) * 100.0, 2),
        "win_ex_pct": round(float(np.mean(ex_bm > 0)) * 100.0, 1),
        "blocked_top_rate": round(blocked_top5_cnt / max(1, total_slots) * 100.0, 1),
        "pos_yrs": f"{sum(1 for v in yr_ex.values() if v > 0)}/{len(yr_ex)}",
        "yr_ex": yr_ex,
    }


def eval_gate_avg_phases(
    dates_oos: List[str],
    preds_map: Dict[str, np.ndarray],
    bd: Dict[str, Any],
    bm_map: Dict[str, Any],
    top_n: int,
    buf_rank_cut: int,
    max_per_ind: int,
    gate_col: str | None,
) -> Dict[str, Any]:
    r0 = sim_top_n_with_gate(dates_oos[0::2], preds_map, bd, bm_map, top_n, buf_rank_cut, max_per_ind, gate_col)
    r1 = sim_top_n_with_gate(dates_oos[1::2], preds_map, bd, bm_map, top_n, buf_rank_cut, max_per_ind, gate_col)
    out = {}
    for k in ("cagr_abs", "ex_bm", "ir_bm", "mdd", "calmar", "c24", "to_pct", "worst_port_10d", "worst_stock_10d",
              "bomb_15_rate", "bomb_20_rate", "bomb_ex15_rate", "win_ex_pct", "blocked_top_rate"):
        out[k] = round((r0[k] + r1[k]) / 2.0, 2)
    yr_avg = {yr: round((r0["yr_ex"].get(yr, 0.0) + r1["yr_ex"].get(yr, 0.0)) / 2.0, 1) for yr in sorted(r0["yr_ex"].keys())}
    out["yr_ex"] = yr_avg
    out["pos_yrs"] = f"{sum(1 for v in yr_avg.values() if v > 0)}/{len(yr_avg)}"
    return out


def main() -> None:
    t0 = time.time()
    print("=== Loading U3 Panel & Attaching Full Strict PIT Minefield Features ===", flush=True)
    panel = pd.read_parquet(PANEL_PATH)
    u3 = panel[(panel["fcap_yi"] >= 20.0) & (panel["fcap_yi"] <= 250.0) & (panel["adv20_wan"] >= 5000.0)].copy()
    u3 = attach_strict_pit_fundamentals(u3)
    u3 = attach_extended_pit_minefields(u3)

    all_dates = sorted(u3["date"].unique().tolist())
    v_dates = [d for d in all_dates if d >= "2016-01-01" and d <= "2026-10-20"]
    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    bm_map = _load_bench_fwd(open_days, v_dates)

    f45 = PV_34_PURE + FUND_11
    bd: Dict[str, Any] = {}
    for d, g in u3[u3["date"].isin(v_dates)].groupby("date", sort=True):
        g = g.reset_index(drop=True)
        X = _cs_rank_z(g[f45].values.astype(np.float64))
        y = _cs_rank_z(g[["fwd10"]].values.astype(np.float64))[:, 0]
        bd[str(d)] = (g, X, y)

    if PREDS_CACHE.exists():
        print(f"Loading cached O6 OOS predictions from {PREDS_CACHE}...", flush=True)
        with open(PREDS_CACHE, "rb") as f:
            preds_ens = pickle.load(f)
    else:
        print("Training O6 4-Model Ensemble (Walk-Forward Quarterly 2019-2026)...", flush=True)
        p_lgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "lgb")
        p_cat = fit_quarterly_preds(bd, v_dates, "2019-01-01", "cat")
        p_xgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "xgb")
        p_rdg = fit_quarterly_preds(bd, v_dates, "2019-01-01", "ridge")
        preds_ens = {
            d: _zscore(0.40 * p_lgb[d] + 0.30 * p_cat[d] + 0.20 * p_xgb[d] + 0.10 * p_rdg[d])
            for d in p_lgb
        }
        with open(PREDS_CACHE, "wb") as f:
            pickle.dump(preds_ens, f)
        print(f"Cached O6 OOS predictions to {PREDS_CACHE} ({time.time()-t0:.1f}s)", flush=True)

    oos8 = [d for d in v_dates if d >= "2019-01-01"]
    oos5 = [d for d in v_dates if d >= "2022-01-01"]

    # Export Top-12 candidates on P0 biweekly dates (for Part 2 real CNINFO historical announcement audit!)
    top12_rows = []
    prev_scores: Dict[str, float] = {}
    for d in oos8[0::2]:
        if d not in preds_ens:
            continue
        g = bd[d][0]
        raw_p = preds_ens[d]
        codes = g["code"].values
        p = np.array([0.60 * float(raw_p[i]) + 0.40 * prev_scores.get(str(codes[i]), float(raw_p[i])) for i in range(len(codes))]) if prev_scores else raw_p
        prev_scores = {str(codes[i]): float(p[i]) for i in range(len(codes))}
        ord_idx = np.argsort(p)[::-1][:15]
        bm_r = float(bm_map[d][1])
        for rk, i in enumerate(ord_idx, 1):
            r = g.iloc[int(i)]
            top12_rows.append({
                "date": d,
                "rank": rk,
                "code": str(r["code"]),
                "c6": str(r["c6"]),
                "ind": str(r["ind"]),
                "score": float(p[int(i)]),
                "fwd10": float(r["fwd10"]),
                "bm_fwd10": bm_r,
                "ex_fwd10": float(r["fwd10"]) - bm_r,
                "mf_loss_np": int(r["mf_loss_np"]),
                "mf_cash_crunch": int(r["mf_cash_crunch"]),
                "mf_delist_redline": int(r["mf_delist_redline"]),
                "mf_surgical_mild": int(r["mf_surgical_mild"]),
            })
    pd.DataFrame(top12_rows).to_parquet(TOP12_EXPORT, index=False)
    print(f"Exported {len(top12_rows)} Top-15 candidate rows ({pd.DataFrame(top12_rows)['c6'].nunique()} unique stocks) to {TOP12_EXPORT}", flush=True)

    gates: List[Tuple[str, str | None]] = [
        ("G0_Baseline_NoGate", None),
        ("G1a_NoLoss_NP", "mf_loss_np"),
        ("G1b_NoLoss_Deduct", "mf_loss_deduct"),
        ("G1c_NoConsec2Loss", "mf_consec2_loss"),
        ("G1d_NoDeepLoss", "mf_deep_loss"),
        ("G2_NoDelistRedline", "mf_delist_redline"),
        ("G3_NoCashCrunch", "mf_cash_crunch"),
        ("G4_NoRevCollapse", "mf_rev_collapse"),
        ("G5_NoBadForecast", "mf_fc_bad"),
        ("G6_NoEventOverhang", "mf_event_overhang"),
        ("G7_NoFreefall120d", "mf_freefall"),
        ("G8_Surgical_Mild", "mf_surgical_mild"),
        ("G9_Surgical_Strict", "mf_surgical_strict"),
        ("G10_Strict_PlusDeduct", "mf_surgical_strict_plus_deduct"),
        ("G11_All_Combined", "mf_all_combined"),
    ]

    report: Dict[str, Any] = {"top5_8yr": {}, "top5_5yr": {}, "top3_8yr": {}, "top25_8yr": {}}
    print("\n" + "=" * 125)
    print(f"{'TOP-5 (8-YR 2019-2026 P0/P1 AVG)':30s} | {'CAGR':>6s} | {'ExBM':>6s} | {'IR':>5s} | {'MDD':>7s} | {'Calm':>5s} | {'24Q1':>6s} | {'WrstP':>6s} | {'WrstS':>6s} | {'Bmb15%':>6s} | {'Bmb20%':>6s} | {'Blk%':>5s} | {'PosYr':>5s}")
    print("-" * 125)
    for name, col in gates:
        r8 = eval_gate_avg_phases(oos8, preds_ens, bd, bm_map, top_n=5, buf_rank_cut=18, max_per_ind=2, gate_col=col)
        r5 = eval_gate_avg_phases(oos5, preds_ens, bd, bm_map, top_n=5, buf_rank_cut=18, max_per_ind=2, gate_col=col)
        r3 = eval_gate_avg_phases(oos8, preds_ens, bd, bm_map, top_n=3, buf_rank_cut=18, max_per_ind=1, gate_col=col)
        r25 = eval_gate_avg_phases(oos8, preds_ens, bd, bm_map, top_n=25, buf_rank_cut=62, max_per_ind=5, gate_col=col)
        report["top5_8yr"][name] = r8
        report["top5_5yr"][name] = r5
        report["top3_8yr"][name] = r3
        report["top25_8yr"][name] = r25
        print(
            f"{name:30s} | {r8['cagr_abs']:+5.1f}% | {r8['ex_bm']:+5.1f}% | {r8['ir_bm']:5.2f} | "
            f"{r8['mdd']:+6.1f}% | {r8['calmar']:5.2f} | {r8['c24']:+5.1f}% | {r8['worst_port_10d']:+5.1f}% | "
            f"{r8['worst_stock_10d']:+5.1f}% | {r8['bomb_15_rate']:5.2f}% | {r8['bomb_20_rate']:5.2f}% | "
            f"{r8['blocked_top_rate']:4.1f}% | {r8['pos_yrs']:>5s}",
            flush=True,
        )

    print("\n" + "=" * 125)
    print(f"{'TOP-5 (5-YR 2022-2026 P0/P1 AVG)':30s} | {'CAGR':>6s} | {'ExBM':>6s} | {'IR':>5s} | {'MDD':>7s} | {'Calm':>5s} | {'24Q1':>6s} | {'WrstP':>6s} | {'WrstS':>6s} | {'Bmb15%':>6s} | {'Bmb20%':>6s} | {'Blk%':>5s} | {'PosYr':>5s}")
    print("-" * 125)
    for name, _ in gates:
        r5 = report["top5_5yr"][name]
        print(
            f"{name:30s} | {r5['cagr_abs']:+5.1f}% | {r5['ex_bm']:+5.1f}% | {r5['ir_bm']:5.2f} | "
            f"{r5['mdd']:+6.1f}% | {r5['calmar']:5.2f} | {r5['c24']:+5.1f}% | {r5['worst_port_10d']:+5.1f}% | "
            f"{r5['worst_stock_10d']:+5.1f}% | {r5['bomb_15_rate']:5.2f}% | {r5['bomb_20_rate']:5.2f}% | "
            f"{r5['blocked_top_rate']:4.1f}% | {r5['pos_yrs']:>5s}",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full audit to {OUT_JSON} (total elapsed {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
