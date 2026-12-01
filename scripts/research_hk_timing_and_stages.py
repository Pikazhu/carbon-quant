"""
Opportunity-Cost & T+2-Aware HK Stock Connect Timing, Tranche Entry & Two-Wave Swing Research
=============================================================================================
Answers strictly Point-in-Time on all HSTECH quarterly reviews (2021-03 .. 2026-09 completed cycles,
plus live status of 2026-12 cycle):
  1. Why Ann-20 loses to A-share O6 opportunity cost (~+0.12%/trading day) + T+2 settlement lock (+2d).
  2. Optimal pre-announcement window (Ann-X in {20,15,10,7,5,3,2,1} -> Exit Y) accounting for
     ~90-96bp round-trip Connect friction, ex-ante hit probability (p=60%/75% for adds, exact PIT
     price-drift model for 8% weight-cap resets), and (hold_days + 2) capital occupation.
  3. Zero-miss post-announcement entries (Ann+1_open, E-5, E-3 -> Ann+3, E-1_Thu, E-0_Fri_close).
  4. Staged two-tranche buying (50% Ann-5/3 + 50% Ann+1_open confirmation).
  5. Two-wave sell-pop & dip-rebuy inside HK Connect (T+0 HKD reuse vs A-share T+2 double-lock).

Outputs: data_store/hk_timing_and_stages_empirical.json
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from carbon_quant.data.hub import get_data_hub


O6_OPP_COST_PER_DAY = 0.0012   # +0.12% / trading day (~+30~36% annualized O6 alpha)
CSI_OPP_COST_PER_DAY = 0.0025  # +0.25% / trading day (active June/Dec CSI rebalance window)


def _hk_rt_cost(trade_date: str, costs_df: Optional[pd.DataFrame]) -> float:
    stat_two_way = 0.00225
    if costs_df is not None and not costs_df.empty:
        dt = pd.Timestamp(trade_date)
        sub = costs_df[(costs_df["effective_from"] <= dt) & (costs_df["effective_to"].isna() | (costs_df["effective_to"] >= dt))]
        if not sub.empty:
            row = sub.iloc[-1]
            one_side = (
                float(row.get("stamp_rate") or 0.001)
                + float(row.get("sfc_rate") or 2.7e-5)
                + float(row.get("afrc_rate") or 1.5e-6)
                + float(row.get("trading_rate") or 5.65e-5)
                + float(row.get("settlement_rate") or 4.2e-5)
            )
            stat_two_way = 2.0 * one_side
    return round(stat_two_way + 0.0038 + 0.0030, 6)  # ~90.5-96.5 bps RT


def _load_bar_df(hdir: Path, code_hk: str) -> pd.DataFrame:
    for sub in ("adjusted", "daily"):
        fp = hdir / sub / f"{code_hk}.parquet"
        if fp.exists():
            df = pd.read_parquet(fp, columns=["date", "open", "close", "high", "low"])
            df["d"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            return df.sort_values("d").drop_duplicates("d").set_index("d")
    return pd.DataFrame()


def _summarize_trades(
    trades: List[Dict[str, Any]],
    opp_o6_rate: float = O6_OPP_COST_PER_DAY,
    opp_csi_rate: float = CSI_OPP_COST_PER_DAY,
) -> Dict[str, Any]:
    if not trades:
        return {
            "n": 0,
            "gross_mean_pct": 0.0,
            "net_mean_pct": 0.0,
            "net_median_pct": 0.0,
            "win_rate_pct": 0.0,
            "t_stat": 0.0,
            "avg_hk_hold_days": 0.0,
            "avg_ashare_occ_days": 0.0,
            "opp_cost_o6_pct": 0.0,
            "net_value_add_vs_o6_pct": 0.0,
            "net_value_add_vs_csi_pct": 0.0,
            "nva_per_occ_day_bps": 0.0,
        }
    g = np.array([t["gross"] for t in trades], dtype=float)
    n = np.array([t["net"] for t in trades], dtype=float)
    occ = np.array([t["occ_days"] for t in trades], dtype=float)
    hk_d = np.array([t["hk_days"] for t in trades], dtype=float)
    nva_o6 = n - opp_o6_rate * occ
    nva_csi = n - opp_csi_rate * occ
    mu_n = float(np.mean(n))
    sd_n = float(np.std(n, ddof=1)) if len(n) > 1 else 0.0
    t_st = (mu_n / (sd_n / math.sqrt(len(n)))) if (len(n) >= 2 and sd_n > 1e-8) else 0.0
    mu_occ = float(np.mean(occ))
    mu_nva_o6 = float(np.mean(nva_o6))
    return {
        "n": int(len(trades)),
        "gross_mean_pct": round(float(np.mean(g)) * 100.0, 2),
        "net_mean_pct": round(mu_n * 100.0, 2),
        "net_median_pct": round(float(np.median(n)) * 100.0, 2),
        "win_rate_pct": round(float(np.mean(n > 0)) * 100.0, 1),
        "t_stat": round(t_st, 2),
        "avg_hk_hold_days": round(float(np.mean(hk_d)), 1),
        "avg_ashare_occ_days": round(mu_occ, 1),
        "opp_cost_o6_pct": round(float(np.mean(opp_o6_rate * occ)) * 100.0, 2),
        "net_value_add_vs_o6_pct": round(mu_nva_o6 * 100.0, 2),
        "net_value_add_vs_csi_pct": round(float(np.mean(nva_csi)) * 100.0, 2),
        "nva_per_occ_day_bps": round((mu_nva_o6 / max(mu_occ, 1.0)) * 10000.0, 1),
    }


def _ex_ante_mix(
    hit_summary: Dict[str, Any],
    p_hit: float,
    pre_ann_days: int,
    avg_rt_cost: float = 0.0092,
) -> Dict[str, Any]:
    """
    Computes true ex-ante expected metrics when pre-announcement prediction hits with probability `p_hit`.
    Misses (1 - p_hit) are liquidated at Ann+1_open: earning ~0% excess minus full `avg_rt_cost`,
    occupying `pre_ann_days + 1 + 2(T+2)` A-share days!
    """
    if hit_summary["n"] == 0:
        return dict(hit_summary)
    miss_occ = float(pre_ann_days + 1 + 2)
    miss_net = -avg_rt_cost
    hit_net = hit_summary["net_mean_pct"] / 100.0
    hit_occ = float(hit_summary["avg_ashare_occ_days"])

    ex_net = p_hit * hit_net + (1.0 - p_hit) * miss_net
    ex_occ = p_hit * hit_occ + (1.0 - p_hit) * miss_occ
    opp_o6 = O6_OPP_COST_PER_DAY * ex_occ
    opp_csi = CSI_OPP_COST_PER_DAY * ex_occ
    nva_o6 = ex_net - opp_o6
    nva_csi = ex_net - opp_csi
    return {
        "p_hit": p_hit,
        "net_mean_pct": round(ex_net * 100.0, 2),
        "avg_ashare_occ_days": round(ex_occ, 1),
        "opp_cost_o6_pct": round(opp_o6 * 100.0, 2),
        "net_value_add_vs_o6_pct": round(nva_o6 * 100.0, 2),
        "net_value_add_vs_csi_pct": round(nva_csi * 100.0, 2),
        "nva_per_occ_day_bps": round((nva_o6 / max(ex_occ, 1.0)) * 10000.0, 1),
    }


def run_study() -> Dict[str, Any]:
    hub = get_data_hub()
    hdir = hub.data_dir / "hstech"
    ev = pd.read_parquet(hdir / "events.parquet")
    const = pd.read_parquet(hdir / "constituents.parquet")
    costs_df = pd.read_parquet(hdir / "costs.parquet")
    bm_df = pd.read_parquet(hdir / "benchmark.parquet")
    bm_df["d"] = pd.to_datetime(bm_df["date"]).dt.strftime("%Y-%m-%d")
    bm_df = bm_df.sort_values("d").drop_duplicates("d").set_index("d")
    bm_dates = bm_df.index.tolist()

    ev["ann_d"] = pd.to_datetime(ev["announced_at"]).dt.strftime("%Y-%m-%d")
    ev["eff_d"] = pd.to_datetime(ev["effective"]).dt.strftime("%Y-%m-%d")
    const["eff_d"] = pd.to_datetime(const["effective"]).dt.strftime("%Y-%m-%d")

    latest_bm_d = bm_dates[-1] if bm_dates else "2026-12-01"
    completed_ev = ev[ev["eff_d"] <= latest_bm_d].copy()
    live_ev = ev[ev["eff_d"] > latest_bm_d].copy()

    all_codes = sorted(set(ev["code"].astype(str)) | set(const["code"].astype(str)))
    px_map: Dict[str, pd.DataFrame] = {c: _load_bar_df(hdir, c) for c in all_codes}

    def _bar_val(df: pd.DataFrame, d: str, col: str) -> Optional[float]:
        if df.empty or d not in df.index:
            return None
        v = float(df.at[d, col] or df.at[d, "close"] or 0.0)
        return v if v > 0 else None

    def _excess_ret(kdf: pd.DataFrame, d0: str, f0: str, d1: str, f1: str) -> Optional[float]:
        p0 = _bar_val(kdf, d0, f0)
        p1 = _bar_val(kdf, d1, f1)
        b0 = _bar_val(bm_df, d0, f0)
        b1 = _bar_val(bm_df, d1, f1)
        if p0 is None or p1 is None or b0 is None or b1 is None:
            return None
        return (p1 / p0 - 1.0) - (b1 / b0 - 1.0)

    def _resolve_anchors(ann_d: str, eff_d: str, stock_dates: List[str]) -> Optional[Dict[str, Tuple[int, str]]]:
        common = [d for d in bm_dates if d in set(stock_dates)]
        after_ann = [i for i, d in enumerate(common) if d > ann_d]
        eff_bars = [i for i, d in enumerate(common) if d >= eff_d]
        if not after_ann or not eff_bars:
            return None
        i_ann1 = after_ann[0]
        i_eff0 = eff_bars[0]
        if i_ann1 < 22 or i_eff0 <= i_ann1 + 1:
            return None
        # Note: i_eff0 is Monday effective open; passive ETF trades close of i_eff0 - 1 (Friday E-0)
        anchors: Dict[str, Tuple[int, str]] = {
            "Ann-20": (i_ann1 - 21, "close"),
            "Ann-15": (i_ann1 - 16, "close"),
            "Ann-10": (i_ann1 - 11, "close"),
            "Ann-7": (i_ann1 - 8, "close"),
            "Ann-5": (i_ann1 - 6, "close"),
            "Ann-3": (i_ann1 - 4, "close"),
            "Ann-2": (i_ann1 - 3, "close"),
            "Ann-1": (i_ann1 - 1, "close"),
            "Ann+1_open": (i_ann1, "open"),
            "Ann+1_close": (i_ann1, "close"),
            "Ann+2": (min(i_eff0 - 1, i_ann1 + 1), "close"),
            "Ann+3": (min(i_eff0 - 1, i_ann1 + 2), "close"),
            "Ann+5": (min(i_eff0 - 1, i_ann1 + 4), "close"),
            "E-5": (max(i_ann1, i_eff0 - 6), "close"),
            "E-4": (max(i_ann1, i_eff0 - 5), "close"),
            "E-3": (max(i_ann1, i_eff0 - 4), "close"),
            "E-2": (max(i_ann1, i_eff0 - 3), "close"),
            "E-1_Thu": (max(i_ann1, i_eff0 - 2), "close"),
            "E-0_Fri_close": (i_eff0 - 1, "close"),
            "_common_ref": (i_ann1, common),  # type: ignore[dict-item]
        }
        return anchors

    # ── 1. Pool A: HSTECH Constituent Additions (action == 'add') ──────────────
    adds_df = completed_ev[(completed_ev["action"] == "add") | ((~completed_ev["before_member"]) & (completed_ev["after_member"]))].copy()
    adds_df = adds_df.sort_values(["ann_d", "code"])

    pre_xs = [20, 15, 10, 7, 5, 3, 2, 1]
    pre_exits = ["Ann-1", "Ann+1_open", "Ann+1_close", "Ann+2", "Ann+3", "Ann+5", "E-3", "E-1_Thu", "E-0_Fri_close"]
    post_entries = ["Ann+1_open", "Ann+1_close", "Ann+2", "E-5", "E-4", "E-3"]
    post_exits = ["Ann+2", "Ann+3", "Ann+5", "E-2", "E-1_Thu", "E-0_Fri_close"]

    pool_a_pre: Dict[str, List[Dict[str, Any]]] = {f"Ann-{x}->{y}": [] for x in pre_xs for y in pre_exits}
    pool_a_post: Dict[str, List[Dict[str, Any]]] = {f"{e}->{y}": [] for e in post_entries for y in post_exits}
    pool_a_post_no_heat: Dict[str, List[Dict[str, Any]]] = {f"{e}->{y}": [] for e in post_entries for y in post_exits}
    pool_a_staged: Dict[str, List[Dict[str, Any]]] = {}
    pool_a_twowave: Dict[str, List[Dict[str, Any]]] = {}

    staged_cfgs = [
        ("Stage50_Ann-5+50_Ann+1_open->Ann+3", 5, "Ann+3", False),
        ("Stage50_Ann-5+50_Ann+1_open->E-1_Thu", 5, "E-1_Thu", False),
        ("Stage50_Ann-3+50_Ann+1_open->Ann+3", 3, "Ann+3", False),
        ("Stage50_Ann-3+50_Ann+1_open->E-1_Thu", 3, "E-1_Thu", False),
        ("Stage50_Ann-3+NoGap4_Ann+1_open->E-1_Thu", 3, "E-1_Thu", True),
    ]
    for k, *_ in staged_cfgs:
        pool_a_staged[k] = []

    twowave_cfgs = [
        ("2Wave_Ann-3_TP3.0_Rebuy3.0", "Ann-3", 0.030, 0.030),
        ("2Wave_Ann-3_TP4.0_Rebuy2.5", "Ann-3", 0.040, 0.025),
        ("2Wave_Ann+1_open_TP3.0_Rebuy2.5", "Ann+1_open", 0.030, 0.025),
        ("2Wave_Ann+1_open_TP4.0_Rebuy3.0", "Ann+1_open", 0.040, 0.030),
    ]
    for k, *_ in twowave_cfgs:
        pool_a_twowave[f"{k}_HKD_T0"] = []
        pool_a_twowave[f"{k}_Ashare_T2"] = []

    for r in adds_df.to_dict("records"):
        c = str(r["code"])
        ann_d, eff_d = str(r["ann_d"]), str(r["eff_d"])
        kdf = px_map.get(c, pd.DataFrame())
        if kdf.empty:
            continue
        anc = _resolve_anchors(ann_d, eff_d, kdf.index.tolist())
        if not anc:
            continue
        i_ann1, common = anc["_common_ref"]  # type: ignore[misc]
        rt_cost = _hk_rt_cost(common[i_ann1], costs_df)  # type: ignore[index]

        # Pre-10d heat check for post-announce filter
        d_p10, d_am1 = common[anc["Ann-10"][0]], common[anc["Ann-1"][0]]  # type: ignore[index]
        pre10_ex = _excess_ret(kdf, d_p10, "close", d_am1, "close")

        for x in pre_xs:
            i0, f0 = anc[f"Ann-{x}"]
            d0 = common[i0]  # type: ignore[index]
            for y in pre_exits:
                i1, f1 = anc[y]
                if i1 <= i0 and not (f0 == "open" and i1 == i0):
                    continue
                d1 = common[i1]  # type: ignore[index]
                ex = _excess_ret(kdf, d0, f0, d1, f1)
                if ex is None:
                    continue
                hk_days = max(1, i1 - i0)
                pool_a_pre[f"Ann-{x}->{y}"].append({"gross": ex, "net": ex - rt_cost, "hk_days": hk_days, "occ_days": hk_days + 2})

        for ent in post_entries:
            i0, f0 = anc[ent]
            d0 = common[i0]  # type: ignore[index]
            for y in post_exits:
                i1, f1 = anc[y]
                if i1 < i0 or (i1 == i0 and f0 == f1):
                    continue
                d1 = common[i1]  # type: ignore[index]
                ex = _excess_ret(kdf, d0, f0, d1, f1)
                if ex is None:
                    continue
                hk_days = max(1, i1 - i0)
                rec = {"gross": ex, "net": ex - rt_cost, "hk_days": hk_days, "occ_days": hk_days + 2}
                pool_a_post[f"{ent}->{y}"].append(rec)
                if pre10_ex is None or pre10_ex <= 0.12:
                    pool_a_post_no_heat[f"{ent}->{y}"].append(rec)

        # Staged Two-Tranche Entry (Hit leg; miss haircut applied in table via p_hit)
        for cfg_name, x_pre, y_exit, no_gap4 in staged_cfgs:
            i0, f0 = anc[f"Ann-{x_pre}"]
            i_a1, f_a1 = anc["Ann+1_open"]
            i1, f1 = anc[y_exit]
            if i1 <= i_a1:
                continue
            d0, da1, d1 = common[i0], common[i_a1], common[i1]  # type: ignore[index]
            ex_t1 = _excess_ret(kdf, d0, f0, d1, f1)
            ex_t2 = _excess_ret(kdf, da1, f_a1, d1, f1)
            gap_ex = _excess_ret(kdf, common[anc["Ann-1"][0]], "close", da1, "open")  # type: ignore[index]
            if ex_t1 is None or ex_t2 is None:
                continue
            if no_gap4 and gap_ex is not None and gap_ex > 0.04:
                gross = ex_t1 * 0.5
                net = (ex_t1 - rt_cost) * 0.5
                hk_w_days = 0.5 * max(1, i1 - i0)
                occ_w_days = 0.5 * (max(1, i1 - i0) + 2)
            else:
                gross = 0.5 * ex_t1 + 0.5 * ex_t2
                net = 0.5 * (ex_t1 - rt_cost) + 0.5 * (ex_t2 - rt_cost)
                hk_w_days = 0.5 * max(1, i1 - i0) + 0.5 * max(1, i1 - i_a1)
                occ_w_days = hk_w_days + 2.0
            pool_a_staged[cfg_name].append({"gross": gross, "net": net, "hk_days": hk_w_days, "occ_days": occ_w_days})

        # Two-Wave Swing (Sell Pop -> Monitor Dip Re-Buy before E-3 -> Exit E-1_Thu)
        i_e1, _ = anc["E-1_Thu"]
        i_e3, _ = anc["E-3"]
        for cfg_name, ent_k, tp_th, dip_th in twowave_cfgs:
            i0, f0 = anc[ent_k]
            d0 = common[i0]  # type: ignore[index]
            if i_e1 <= i0 + 1:
                continue
            # Scan Wave-1 TP from max(i0+1, i_ann1) up to min(i_e3-1, i_ann1+3)
            scan_start = i_ann1 if f0 == "open" and i0 == i_ann1 else max(i0 + 1, i_ann1)
            scan_end = min(i_e3 - 1, i_ann1 + 3)
            i_tp: Optional[int] = None
            ex_tp = 0.0
            for j in range(scan_start, scan_end + 1):
                ex_j = _excess_ret(kdf, d0, f0, common[j], "close")  # type: ignore[index]
                if ex_j is not None and ex_j >= tp_th:
                    i_tp = j
                    ex_tp = ex_j
                    break
            if i_tp is None:
                ex_full = _excess_ret(kdf, d0, f0, common[i_e1], "close")  # type: ignore[index]
                if ex_full is not None:
                    hk_d = max(1, i_e1 - i0)
                    rec = {"gross": ex_full, "net": ex_full - rt_cost, "hk_days": hk_d, "occ_days": hk_d + 2}
                    pool_a_twowave[f"{cfg_name}_HKD_T0"].append(rec)
                    pool_a_twowave[f"{cfg_name}_Ashare_T2"].append(rec)
                continue

            # Wave 1 sold at i_tp close! Monitor pullback from i_tp+1 .. i_e3
            d_tp = common[i_tp]  # type: ignore[index]
            i_rebuy: Optional[int] = None
            for k in range(i_tp + 1, i_e3 + 1):
                # Pullback since TP close
                pb = _excess_ret(kdf, d_tp, "close", common[k], "close")  # type: ignore[index]
                if pb is not None and pb <= -dip_th and (k + 1) < i_e1:
                    i_rebuy = k + 1  # Enter next day open (zero look-ahead!)
                    break
            if i_rebuy is None:
                hk_d = max(1, i_tp - i0)
                rec = {"gross": ex_tp, "net": ex_tp - rt_cost, "hk_days": hk_d, "occ_days": hk_d + 2}
                pool_a_twowave[f"{cfg_name}_HKD_T0"].append(rec)
                pool_a_twowave[f"{cfg_name}_Ashare_T2"].append(rec)
            else:
                ex_w2 = _excess_ret(kdf, common[i_rebuy], "open", common[i_e1], "close")  # type: ignore[index]
                if ex_w2 is None:
                    hk_d = max(1, i_tp - i0)
                    rec = {"gross": ex_tp, "net": ex_tp - rt_cost, "hk_days": hk_d, "occ_days": hk_d + 2}
                    pool_a_twowave[f"{cfg_name}_HKD_T0"].append(rec)
                    pool_a_twowave[f"{cfg_name}_Ashare_T2"].append(rec)
                else:
                    g_tot = ex_tp + ex_w2
                    n_tot = (ex_tp - rt_cost) + (ex_w2 - rt_cost)
                    # HKD_T0: stays in HKD during wait -> total span i0..i_e1 + final 2d T+2 lock
                    span_hk = max(1, i_e1 - i0)
                    pool_a_twowave[f"{cfg_name}_HKD_T0"].append({"gross": g_tot, "net": n_tot, "hk_days": span_hk, "occ_days": span_hk + 2})
                    # Ashare_T2: incurs +2d T+2 lock after Wave 1 AND +2d after Wave 2 (only active HK hold days + 4)
                    act_days = max(1, i_tp - i0) + max(1, i_e1 - i_rebuy)
                    pool_a_twowave[f"{cfg_name}_Ashare_T2"].append({"gross": g_tot, "net": n_tot, "hk_days": act_days, "occ_days": act_days + 4})

    # ── 2. Pool B: HSTECH 8% Weight-Cap Resets (Post-Ann & Exact PIT Drift) ─────
    wup_all = completed_ev[completed_ev["action"] == "weight_up"].copy()
    pool_b_post: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "dw>=0.6%": {f"{e}->{y}": [] for e in post_entries for y in post_exits},
        "dw>=0.8%": {f"{e}->{y}": [] for e in post_entries for y in post_exits},
        "dw>=1.0%": {f"{e}->{y}": [] for e in post_entries for y in post_exits},
        "dw>=1.5%": {f"{e}->{y}": [] for e in post_entries for y in post_exits},
    }
    pool_b_twowave: Dict[str, List[Dict[str, Any]]] = {
        "wup0.8_Ann+1_open_TP2.5_Rebuy2.0_HKD_T0": [],
        "wup0.8_Ann+1_open_TP3.5_Rebuy2.5_HKD_T0": [],
    }
    for r in wup_all.to_dict("records"):
        dw = float(r["delta_weight"])
        c, ann_d, eff_d = str(r["code"]), str(r["ann_d"]), str(r["eff_d"])
        kdf = px_map.get(c, pd.DataFrame())
        if kdf.empty:
            continue
        anc = _resolve_anchors(ann_d, eff_d, kdf.index.tolist())
        if not anc:
            continue
        i_ann1, common = anc["_common_ref"]  # type: ignore[misc]
        rt_cost = _hk_rt_cost(common[i_ann1], costs_df)  # type: ignore[index]

        for bname, th in (("dw>=0.6%", 0.006), ("dw>=0.8%", 0.008), ("dw>=1.0%", 0.010), ("dw>=1.5%", 0.015)):
            if dw < th:
                continue
            for ent in post_entries:
                i0, f0 = anc[ent]
                d0 = common[i0]  # type: ignore[index]
                for y in post_exits:
                    i1, f1 = anc[y]
                    if i1 < i0 or (i1 == i0 and f0 == f1):
                        continue
                    ex = _excess_ret(kdf, d0, f0, common[i1], f1)  # type: ignore[index]
                    if ex is None:
                        continue
                    hk_days = max(1, i1 - i0)
                    pool_b_post[bname][f"{ent}->{y}"].append({"gross": ex, "net": ex - rt_cost, "hk_days": hk_days, "occ_days": hk_days + 2})

        if dw >= 0.008:
            i0, f0 = anc["Ann+1_open"]
            i_e1, _ = anc["E-1_Thu"]
            i_e3, _ = anc["E-3"]
            d0 = common[i0]  # type: ignore[index]
            for cfg_n, tp_th, dip_th in (
                ("wup0.8_Ann+1_open_TP2.5_Rebuy2.0_HKD_T0", 0.025, 0.020),
                ("wup0.8_Ann+1_open_TP3.5_Rebuy2.5_HKD_T0", 0.035, 0.025),
            ):
                i_tp: Optional[int] = None
                ex_tp = 0.0
                for j in range(i_ann1, min(i_e3, i_ann1 + 4)):
                    ex_j = _excess_ret(kdf, d0, f0, common[j], "close")  # type: ignore[index]
                    if ex_j is not None and ex_j >= tp_th:
                        i_tp = j
                        ex_tp = ex_j
                        break
                if i_tp is None:
                    ex_full = _excess_ret(kdf, d0, f0, common[i_e1], "close")  # type: ignore[index]
                    if ex_full is not None:
                        hk_d = max(1, i_e1 - i0)
                        pool_b_twowave[cfg_n].append({"gross": ex_full, "net": ex_full - rt_cost, "hk_days": hk_d, "occ_days": hk_d + 2})
                else:
                    d_tp = common[i_tp]  # type: ignore[index]
                    i_rebuy = None
                    for k in range(i_tp + 1, i_e3 + 1):
                        pb = _excess_ret(kdf, d_tp, "close", common[k], "close")  # type: ignore[index]
                        if pb is not None and pb <= -dip_th and (k + 1) < i_e1:
                            i_rebuy = k + 1
                            break
                    if i_rebuy is None:
                        hk_d = max(1, i_tp - i0)
                        pool_b_twowave[cfg_n].append({"gross": ex_tp, "net": ex_tp - rt_cost, "hk_days": hk_d, "occ_days": hk_d + 2})
                    else:
                        ex_w2 = _excess_ret(kdf, common[i_rebuy], "open", common[i_e1], "close")  # type: ignore[index]
                        if ex_w2 is not None:
                            span_hk = max(1, i_e1 - i0)
                            pool_b_twowave[cfg_n].append({"gross": ex_tp + ex_w2, "net": (ex_tp - rt_cost) + (ex_w2 - rt_cost), "hk_days": span_hk, "occ_days": span_hk + 2})

    # Zero-Look-Ahead PIT Price-Drift Predictor for 8% Weight-Cap Resets (Pre-Announcement)
    eff_cycles = sorted(completed_ev["eff_d"].unique().tolist())
    pit_drift_trades: Dict[str, List[Dict[str, Any]]] = {
        f"PIT_Drift_Ann-{x}->{y}": [] for x in (15, 10, 7, 5, 3) for y in ("Ann-1", "Ann+1_open", "Ann+3", "E-1_Thu")
    }
    pit_hits = 0
    pit_total = 0
    for idx_cyc in range(1, len(eff_cycles)):
        prev_eff = eff_cycles[idx_cyc - 1]
        cur_eff = eff_cycles[idx_cyc]
        cyc_evs = completed_ev[completed_ev["eff_d"] == cur_eff]
        if cyc_evs.empty:
            continue
        ann_d = str(cyc_evs["ann_d"].iloc[0])
        actual_dw_map = {str(r["code"]): float(r["delta_weight"]) for r in cyc_evs.to_dict("records")}

        prev_snap = const[(const["eff_d"] == prev_eff) & (const["side"] == "after")].copy()
        if prev_snap.empty:
            continue

        # Locate Ann-1 and Ann-X in bm_dates
        after_ann_bm = [i for i, d in enumerate(bm_dates) if d > ann_d]
        eff_bm = [i for i, d in enumerate(bm_dates) if d >= cur_eff]
        if not after_ann_bm or not eff_bm:
            continue
        i_ann1_bm = after_ann_bm[0]
        i_eff0_bm = eff_bm[0]
        if i_ann1_bm < 22 or i_eff0_bm <= i_ann1_bm:
            continue

        for x in (15, 10, 7, 5, 3):
            d_sig = bm_dates[i_ann1_bm - x - 1]
            # Estimate drifted weights strictly as of d_sig close using ONLY prev_eff constituents + prices up to d_sig!
            drift_rows = []
            for row in prev_snap.to_dict("records"):
                c = str(row["code"])
                w0 = float(row["weight"])
                if w0 <= 0:
                    continue
                kdf = px_map.get(c, pd.DataFrame())
                if kdf.empty:
                    continue
                s0 = kdf[kdf.index >= prev_eff].head(1)
                s1 = kdf[kdf.index <= d_sig].tail(1)
                if s0.empty or s1.empty:
                    continue
                p0, p1 = float(s0["close"].iloc[0]), float(s1["close"].iloc[0])
                if p0 > 0 and p1 > 0:
                    drift_rows.append({"code": c, "w0": w0, "ret": p1 / p0 - 1.0})
            if not drift_rows:
                continue
            ddf = pd.DataFrame(drift_rows)
            port_m = float((ddf["w0"] * (1.0 + ddf["ret"])).sum() / max(float(ddf["w0"].sum()), 1e-6))
            ddf["est_w"] = ddf["w0"] * (1.0 + ddf["ret"]) / max(port_m, 1e-6)
            preds = ddf[(ddf["w0"] >= 0.070) & (ddf["est_w"] <= 0.0725)].copy()
            for pr in preds.to_dict("records"):
                c = str(pr["code"])
                kdf = px_map.get(c, pd.DataFrame())
                anc = _resolve_anchors(ann_d, cur_eff, kdf.index.tolist())
                if not anc:
                    continue
                i_a1, common = anc["_common_ref"]  # type: ignore[misc]
                rt_cost = _hk_rt_cost(common[i_a1], costs_df)  # type: ignore[index]
                i0, f0 = anc[f"Ann-{x}"]
                if x == 5:
                    pit_total += 1
                    if actual_dw_map.get(c, 0.0) >= 0.005:
                        pit_hits += 1
                for y in ("Ann-1", "Ann+1_open", "Ann+3", "E-1_Thu"):
                    i1, f1 = anc[y]
                    if i1 <= i0:
                        continue
                    ex = _excess_ret(kdf, common[i0], f0, common[i1], f1)  # type: ignore[index]
                    if ex is not None:
                        hk_days = max(1, i1 - i0)
                        pit_drift_trades[f"PIT_Drift_Ann-{x}->{y}"].append({
                            "gross": ex, "net": ex - rt_cost, "hk_days": hk_days, "occ_days": hk_days + 2
                        })

    # Format Summaries
    avg_cost = 0.0092
    pre_grid_out: Dict[str, Any] = {}
    for w_name, tlist in pool_a_pre.items():
        st = _summarize_trades(tlist)
        x_val = int(w_name.split("->")[0].replace("Ann-", ""))
        st["ex_ante_p60"] = _ex_ante_mix(st, 0.60, x_val, avg_cost)
        st["ex_ante_p75"] = _ex_ante_mix(st, 0.75, x_val, avg_cost)
        pre_grid_out[w_name] = st

    post_a_out = {k: _summarize_trades(v) for k, v in pool_a_post.items()}
    post_a_noheat_out = {k: _summarize_trades(v) for k, v in pool_a_post_no_heat.items()}

    staged_out: Dict[str, Any] = {}
    for cfg_name, x_pre, y_exit, no_gap4 in staged_cfgs:
        st = _summarize_trades(pool_a_staged[cfg_name])
        # Miss on staged trades exits ONLY 50% starter at Ann+1_open
        for p_hit in (0.60, 0.75):
            miss_occ = 0.5 * (x_pre + 1 + 2)
            miss_net = -0.5 * avg_cost
            hit_net = st["net_mean_pct"] / 100.0
            hit_occ = float(st["avg_ashare_occ_days"])
            ex_net = p_hit * hit_net + (1.0 - p_hit) * miss_net
            ex_occ = p_hit * hit_occ + (1.0 - p_hit) * miss_occ
            opp_o6 = O6_OPP_COST_PER_DAY * ex_occ
            opp_csi = CSI_OPP_COST_PER_DAY * ex_occ
            nva_o6 = ex_net - opp_o6
            nva_csi = ex_net - opp_csi
            st[f"ex_ante_p{int(p_hit*100)}"] = {
                "p_hit": p_hit,
                "net_mean_pct": round(ex_net * 100.0, 2),
                "avg_ashare_occ_days": round(ex_occ, 1),
                "opp_cost_o6_pct": round(opp_o6 * 100.0, 2),
                "net_value_add_vs_o6_pct": round(nva_o6 * 100.0, 2),
                "net_value_add_vs_csi_pct": round(nva_csi * 100.0, 2),
                "nva_per_occ_day_bps": round((nva_o6 / max(ex_occ, 1.0)) * 10000.0, 1),
            }
        staged_out[cfg_name] = st

    twowave_a_out: Dict[str, Any] = {}
    for k, v in pool_a_twowave.items():
        st = _summarize_trades(v)
        # If started pre-ann (Ann-3), also compute p60/p75 haircut
        if "Ann-3" in k:
            st["ex_ante_p60"] = _ex_ante_mix(st, 0.60, 3, avg_cost)
            st["ex_ante_p75"] = _ex_ante_mix(st, 0.75, 3, avg_cost)
        twowave_a_out[k] = st

    post_b_out = {
        bucket: {k: _summarize_trades(v) for k, v in kmap.items()}
        for bucket, kmap in pool_b_post.items()
    }
    pit_drift_out = {k: _summarize_trades(v) for k, v in pit_drift_trades.items()}
    twowave_b_out = {k: _summarize_trades(v) for k, v in pool_b_twowave.items()}

    # 3. Live 2026-12 cycle (announced 2026-11-20, Ann+1 = 2026-11-23, today/latest bar 2026-12-01, E-0 = 2026-12-04)
    live_progress: Dict[str, Any] = {"available": False}
    if not live_ev.empty:
        l_adds = live_ev[live_ev["action"] == "add"].sort_values("new_weight", ascending=False)
        add_rets = []
        for r in l_adds.to_dict("records"):
            c = str(r["code"])
            kdf = px_map.get(c, pd.DataFrame())
            if kdf.empty:
                continue
            d_after = [d for d in kdf.index if d > str(r["ann_d"]) and d in bm_df.index]
            if len(d_after) >= 2:
                ex = _excess_ret(kdf, d_after[0], "open", d_after[-1], "close")
                if ex is not None:
                    add_rets.append({"code": c, "name": str(r["name"]), "new_weight_pct": round(float(r["new_weight"]) * 100, 2), "ann1_open_to_latest_ex_pct": round(ex * 100, 2)})
        live_progress = {
            "available": True,
            "announced_at": str(live_ev["ann_d"].max()),
            "effective_date": str(live_ev["eff_d"].max()),
            "latest_bar": latest_bm_d,
            "adds_count": int(len(l_adds)),
            "adds_mean_ex_pct": round(float(np.mean([x["ann1_open_to_latest_ex_pct"] for x in add_rets])), 2) if add_rets else None,
            "top_adds": add_rets[:8],
        }

    # Build curated leaderboard ranking ALL candidate setups by NVA vs O6 (realized for post-ann, p60/PIT for pre-ann)
    ranked_rows: List[Dict[str, Any]] = []
    for k, st in pre_grid_out.items():
        if st["n"] >= 8:
            ea60 = st["ex_ante_p60"]
            ranked_rows.append({
                "family": "预埋伏(Ann-X·按60%预测命中折算)",
                "pool": "HSTECH新纳入",
                "rule": k,
                "n": st["n"],
                "gross_hit_pct": st["gross_mean_pct"],
                "net_pct": ea60["net_mean_pct"],
                "occ_days_incl_t2": ea60["avg_ashare_occ_days"],
                "opp_cost_o6_pct": ea60["opp_cost_o6_pct"],
                "nva_vs_o6_pct": ea60["net_value_add_vs_o6_pct"],
                "nva_vs_csi_pct": ea60["net_value_add_vs_csi_pct"],
                "win_rate_if_hit_pct": st["win_rate_pct"],
                "t_stat_if_hit": st["t_stat"],
            })
    for k, st in post_a_out.items():
        if st["n"] >= 8:
            ranked_rows.append({
                "family": "官宣后零误判追击(100%确定)",
                "pool": "HSTECH新纳入",
                "rule": k,
                "n": st["n"],
                "gross_hit_pct": st["gross_mean_pct"],
                "net_pct": st["net_mean_pct"],
                "occ_days_incl_t2": st["avg_ashare_occ_days"],
                "opp_cost_o6_pct": st["opp_cost_o6_pct"],
                "nva_vs_o6_pct": st["net_value_add_vs_o6_pct"],
                "nva_vs_csi_pct": st["net_value_add_vs_csi_pct"],
                "win_rate_if_hit_pct": st["win_rate_pct"],
                "t_stat_if_hit": st["t_stat"],
            })
    for bkt in ("dw>=0.8%", "dw>=1.0%", "dw>=1.5%"):
        for k, st in post_b_out[bkt].items():
            if st["n"] >= 6:
                ranked_rows.append({
                    "family": "8%上限重置(官宣后100%确定)",
                    "pool": bkt,
                    "rule": k,
                    "n": st["n"],
                    "gross_hit_pct": st["gross_mean_pct"],
                    "net_pct": st["net_mean_pct"],
                    "occ_days_incl_t2": st["avg_ashare_occ_days"],
                    "opp_cost_o6_pct": st["opp_cost_o6_pct"],
                    "nva_vs_o6_pct": st["net_value_add_vs_o6_pct"],
                    "nva_vs_csi_pct": st["net_value_add_vs_csi_pct"],
                    "win_rate_if_hit_pct": st["win_rate_pct"],
                    "t_stat_if_hit": st["t_stat"],
                })
    for k, st in pit_drift_out.items():
        if st["n"] >= 5:
            ranked_rows.append({
                "family": "纯PIT漂移测算预埋伏(0未来函数)",
                "pool": "上期8%老重仓回调",
                "rule": k,
                "n": st["n"],
                "gross_hit_pct": st["gross_mean_pct"],
                "net_pct": st["net_mean_pct"],
                "occ_days_incl_t2": st["avg_ashare_occ_days"],
                "opp_cost_o6_pct": st["opp_cost_o6_pct"],
                "nva_vs_o6_pct": st["net_value_add_vs_o6_pct"],
                "nva_vs_csi_pct": st["net_value_add_vs_csi_pct"],
                "win_rate_if_hit_pct": st["win_rate_pct"],
                "t_stat_if_hit": st["t_stat"],
            })
    for k, st in staged_out.items():
        ea60 = st["ex_ante_p60"]
        ranked_rows.append({
            "family": "分段买入(50%预埋+50%官宣确认·p=60%)",
            "pool": "HSTECH新纳入",
            "rule": k,
            "n": st["n"],
            "gross_hit_pct": st["gross_mean_pct"],
            "net_pct": ea60["net_mean_pct"],
            "occ_days_incl_t2": ea60["avg_ashare_occ_days"],
            "opp_cost_o6_pct": ea60["opp_cost_o6_pct"],
            "nva_vs_o6_pct": ea60["net_value_add_vs_o6_pct"],
            "nva_vs_csi_pct": ea60["net_value_add_vs_csi_pct"],
            "win_rate_if_hit_pct": st["win_rate_pct"],
            "t_stat_if_hit": st["t_stat"],
        })
    for k, st in twowave_a_out.items():
        if st["n"] >= 8 and k.endswith("_HKD_T0"):
            ea = st.get("ex_ante_p60")
            ranked_rows.append({
                "family": "两波段止盈+回踩买回(港币T+0复用)",
                "pool": "HSTECH新纳入",
                "rule": k,
                "n": st["n"],
                "gross_hit_pct": st["gross_mean_pct"],
                "net_pct": ea["net_mean_pct"] if ea else st["net_mean_pct"],
                "occ_days_incl_t2": ea["avg_ashare_occ_days"] if ea else st["avg_ashare_occ_days"],
                "opp_cost_o6_pct": ea["opp_cost_o6_pct"] if ea else st["opp_cost_o6_pct"],
                "nva_vs_o6_pct": ea["net_value_add_vs_o6_pct"] if ea else st["net_value_add_vs_o6_pct"],
                "nva_vs_csi_pct": ea["net_value_add_vs_csi_pct"] if ea else st["net_value_add_vs_csi_pct"],
                "win_rate_if_hit_pct": st["win_rate_pct"],
                "t_stat_if_hit": st["t_stat"],
            })

    ranked_rows.sort(key=lambda r: r["nva_vs_o6_pct"], reverse=True)

    report = {
        "generated_at": date.today().isoformat(),
        "assumptions": {
            "hk_connect_roundtrip_bps": 92.0,
            "t2_ashare_settlement_lock_days": 2,
            "o6_opportunity_cost_per_day_pct": round(O6_OPP_COST_PER_DAY * 100.0, 2),
            "csi_opportunity_cost_per_day_pct": round(CSI_OPP_COST_PER_DAY * 100.0, 2),
            "completed_cycles_count": len(eff_cycles),
            "completed_cycles_range": f"{eff_cycles[0]} ~ {eff_cycles[-1]}" if eff_cycles else "",
            "pit_drift_precision_pct": round((pit_hits / pit_total) * 100.0, 1) if pit_total else None,
            "pit_drift_sample": pit_total,
        },
        "top_ranked_by_nva_vs_o6": ranked_rows[:25],
        "ann20_vs_short_pre_ambush_comparison": {
            k: pre_grid_out[k]
            for k in (
                "Ann-20->Ann-1", "Ann-20->Ann+3", "Ann-20->E-1_Thu",
                "Ann-10->Ann+3", "Ann-10->E-1_Thu",
                "Ann-5->Ann+1_close", "Ann-5->Ann+3", "Ann-5->E-1_Thu",
                "Ann-3->Ann+1_close", "Ann-3->Ann+3", "Ann-3->E-1_Thu",
                "Ann-1->Ann+3", "Ann-1->E-1_Thu",
            )
            if k in pre_grid_out
        },
        "pool_a_add_pre_grid": pre_grid_out,
        "pool_a_add_post_grid": post_a_out,
        "pool_a_add_post_no_heat": post_a_noheat_out,
        "pool_a_staged_entry": staged_out,
        "pool_a_twowave_swing": twowave_a_out,
        "pool_b_weight_up_post": post_b_out,
        "pool_b_twowave_swing": twowave_b_out,
        "pool_b_pit_drift_pre_ambush": pit_drift_out,
        "live_2026_12_cycle": live_progress,
    }
    out_p = hub.data_dir / "hk_timing_and_stages_empirical.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    rep = run_study()
    print("=== ASSUMPTIONS ===")
    print(json.dumps(rep["assumptions"], ensure_ascii=False, indent=2))
    print("\n=== TOP 15 BY NET VALUE-ADD VS O6 (INCL. ~92BP + T+2 LOCK) ===")
    for i, r in enumerate(rep["top_ranked_by_nva_vs_o6"][:15], 1):
        print(
            f"{i:2d}. [{r['pool']}] {r['family']} | {r['rule']} | n={r['n']} "
            f"| net={r['net_pct']:+.2f}% | occ={r['occ_days_incl_t2']:.1f}d "
            f"| oppO6=-{r['opp_cost_o6_pct']:.2f}% | NVA_O6={r['nva_vs_o6_pct']:+.2f}% | NVA_CSI={r['nva_vs_csi_pct']:+.2f}% | WR={r['win_rate_if_hit_pct']:.1f}%"
        )
    print("\n=== LIVE 2026-12 CYCLE (2026-11-20 ANNOUNCED, 30->50 EXPANSION) ===")
    print(json.dumps(rep["live_2026_12_cycle"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
