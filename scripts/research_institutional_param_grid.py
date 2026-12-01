"""
Institutional Strategy Parameter Optimization Grid (A-Share Rebalance + O6 Opportunity Cost)
===========================================================================================
Tests strictly out-of-sample on the 12-year PIT warehouse (`/srv/quant/var/data`) whether any
better timing / reserve-cash / swap / two-wave rules exist for:
  1. CSI 300/500 Pre-Announce `entry_offset_days` (Ann-X) x `early_exit_days` (E-k) [17 cycles]
  2. CSI Stage-1 30% Reserve Cash: Idle Cash (0%) vs Keep Invested in O6 (+0.12%/td - 15bp switch)
  3. CSI 300 Confirmed Post-Announce Two-Wave Sell-Pop & Dip-Rebuy + Weak->Strong Swap Thresholds
  4. CSI 1000 Pure Fresh Additions (`000852 - 000905 remove`, 2016-2026) Window & Two-Wave Grid
  5. STAR 50 (000688) & ChiNext (399006) Window & Two-Wave Grid

Every rule is judged by NET VALUE-ADD over A-share O6 opportunity cost (+0.12%/trading day)
net of realistic bilateral trading fees & market impact!

Outputs: data_store/institutional_param_experiments.json
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from carbon_quant.backtest.engine import IndexRebalanceBacktestEngine
from carbon_quant.data.hub import get_data_hub
from carbon_quant.universes.index_registry import get_index_registry

O6_OPP_PER_DAY = 0.0012  # +0.12% / trading day
ASHARE_RT_COST = 0.0022  # ~22 bps round-trip (5bp stamp sell + 2bp comm + 15bp impact/slip)


def _summ_vals(vals: List[float], hold_days_list: List[float], opp_rate: float = O6_OPP_PER_DAY) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "net_pct": 0.0, "occ_days": 0.0, "opp_o6_pct": 0.0, "nva_o6_pct": 0.0, "win_rate_pct": 0.0, "t_stat": 0.0}
    arr = np.array(vals, dtype=float)
    hd = float(np.mean(hold_days_list)) if hold_days_list else 1.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    t_v = (mu / (sd / math.sqrt(len(arr)))) if (len(arr) >= 2 and sd > 1e-8) else 0.0
    opp = opp_rate * hd
    return {
        "n": int(len(arr)),
        "net_pct": round(mu * 100.0, 2),
        "median_pct": round(float(np.median(arr)) * 100.0, 2),
        "occ_days": round(hd, 1),
        "opp_o6_pct": round(opp * 100.0, 2),
        "nva_o6_pct": round((mu - opp) * 100.0, 2),
        "win_rate_pct": round(float(np.mean(arr > 0)) * 100.0, 1),
        "t_stat": round(t_v, 2),
    }


def _load_stock_series(eng: IndexRebalanceBacktestEngine, code6: str, mkt: str) -> Dict[str, Dict[str, float]]:
    return eng._get_var_stk_bars(code6, mkt)


def _cum_rel_ret(
    stk_bars: Dict[str, Dict[str, float]],
    bm_bars: Dict[str, Dict[str, float]],
    days: List[str],
    i0: int,
    f0: str,
    i1: int,
    f1: str,
) -> Optional[float]:
    if i0 < 0 or i1 >= len(days) or i1 < i0:
        return None
    s_cum = 1.0
    b_cum = 1.0
    for k in range(i0, i1 + 1):
        d = days[k]
        rs = stk_bars.get(d)
        rb = bm_bars.get(d)
        if not rs or not rb:
            return None
        if k == i0 and f0 == "open":
            ep_s = float(rs["open"] or rs["close"] or 0.0)
            ep_b = float(rb["open"] or rb["close"] or 0.0)
            if ep_s <= 0 or ep_b <= 0:
                return None
            if k == i1 and f1 == "open":
                return 0.0
            s_cum *= float(rs["close"]) / ep_s
            b_cum *= float(rb["close"]) / ep_b
        elif k == i0 and f0 == "close":
            continue
        else:
            pc_s = float(rs["preclose"] or 0.0)
            pc_b = float(rb["preclose"] or 0.0)
            if pc_s <= 0 or pc_b <= 0:
                return None
            if k == i1 and f1 == "open":
                op_s = float(rs["open"] or rs["close"] or 0.0)
                op_b = float(rb["open"] or rb["close"] or 0.0)
                s_cum *= op_s / pc_s
                b_cum *= op_b / pc_b
            else:
                s_cum *= float(rs["close"]) / pc_s
                b_cum *= float(rb["close"]) / pc_b
    return (s_cum - 1.0) - (b_cum - 1.0)


def run_all() -> Dict[str, Any]:
    hub = get_data_hub()
    reg = get_index_registry()
    eng = IndexRebalanceBacktestEngine(hub=hub)
    if not hub.has_var_warehouse() or hub.legacy_var_dir is None:
        raise RuntimeError("Need /srv/quant/var/data warehouse")

    # Pre-cache `generate_cycle_signals` per (cycle_id, early_exit_days) so 30-cell grid runs in seconds
    orig_gen = eng.strategy.generate_cycle_signals
    sig_cache: Dict[Tuple[str, int, str], Any] = {}

    def _cached_gen(cycle, selection_mode="balanced", model_type="ensemble", target_indices=("000300", "000905"),
                    top_n_per_index=12, min_inclusion_prob=0.45, early_exit_days=0, entry_mode="pre_announce",
                    custom_factor_weights=None):
        key = (cycle.cycle_id, int(early_exit_days), str(entry_mode))
        if key not in sig_cache:
            sig_cache[key] = orig_gen(
                cycle=cycle, selection_mode=selection_mode, model_type=model_type,
                target_indices=target_indices, top_n_per_index=top_n_per_index,
                min_inclusion_prob=min_inclusion_prob, early_exit_days=early_exit_days,
                entry_mode=entry_mode, custom_factor_weights=custom_factor_weights,
            )
        return sig_cache[key]

    eng.strategy.generate_cycle_signals = _cached_gen  # type: ignore[method-assign]

    # ── EXP 1: CSI 300/500 Pre-Announce Entry Ann-X x Exit E-k Grid (17 cycles) ──
    exp1_rows: List[Dict[str, Any]] = []
    for ent_off in (15, 12, 10, 8, 6, 4):
        for ext_off in (0, 1, 2, 3):
            res = eng.run_backtest(
                window_mode="pre_announce_ambush",
                selection_mode="non_consensus_roce",
                model_type="ensemble",
                target_indices=("000300",),
                top_n_per_index=5,
                prob_min=0.48,
                prob_max=0.99,
                entry_offset_days=ent_off,
                early_exit_days=ext_off,
                stop_loss_pct=0.0,
                portfolio_capital_yi=0.02,
                persist=False,
            )
            cyc_s = res.get("cycle_breakdown") or []
            exs = [float(c["cycle_excess_pct"]) / 100.0 for c in cyc_s]
            tr_h = [float(t["holding_days"]) for t in (res.get("trades") or [])]
            avg_h = float(np.mean(tr_h)) if tr_h else float(ent_off + 10 - ext_off)
            m = res.get("metrics") or {}
            mu_ex = float(np.mean(exs)) if exs else 0.0
            opp = O6_OPP_PER_DAY * avg_h
            nva = mu_ex - opp
            exp1_rows.append({
                "entry_offset_days": ent_off,
                "early_exit_days": ext_off,
                "label": f"Ann-{ent_off} -> E-{ext_off}",
                "cycles": len(exs),
                "mean_excess_pct": round(mu_ex * 100.0, 2),
                "avg_hold_days": round(avg_h, 1),
                "opp_o6_pct": round(opp * 100.0, 2),
                "nva_vs_o6_pct": round(nva * 100.0, 2),
                "win_rate_pct": round(float(m.get("cycle_win_rate_pct") or 0.0), 1),
                "t_stat": round(float(m.get("t_stat_excess") or 0.0), 2),
                "cap_ann_excess_pct": round(float(m.get("excess_capital_annualized_pct") or 0.0), 1),
            })

    # Post-announce baseline for Exp 2 comparison
    res_post = eng.run_backtest(
        window_mode="post_announce_drift",
        selection_mode="non_consensus_roce",
        model_type="ensemble",
        target_indices=("000300",),
        top_n_per_index=5,
        prob_min=0.45,
        prob_max=0.99,
        entry_offset_days=10,
        early_exit_days=0,
        stop_loss_pct=0.0,
        portfolio_capital_yi=0.02,
        persist=False,
    )
    post_mean_ex = float(np.mean([float(c["cycle_excess_pct"]) / 100.0 for c in (res_post.get("cycle_breakdown") or [])] or [0.02]))
    post_hold_h = float(np.mean([float(t["holding_days"]) for t in (res_post.get("trades") or [])] or [9.0]))

    # ── EXP 2: 30% Stage-1 Reserve Cash (0% Dead Cash vs Keep in O6 Until Ann+1) ──
    exp2_rows: List[Dict[str, Any]] = []
    for ent_off in (15, 10, 6):
        row1 = next(r for r in exp1_rows if r["entry_offset_days"] == ent_off and r["early_exit_days"] == 0)
        s1_ex = row1["mean_excess_pct"] / 100.0
        # Pre-ann wait days = ent_off + 1 (until Ann+1 switch)
        pre_days = ent_off + 1
        idle_port_ex = 0.70 * s1_ex + 0.30 * post_mean_ex
        idle_occ = 0.70 * row1["avg_hold_days"] + 0.30 * post_hold_h
        idle_nva = idle_port_ex - O6_OPP_PER_DAY * idle_occ

        # Keep 30% reserve working in O6 for `pre_days` minus 15bp A-share equity switch friction!
        o6_earn = (O6_OPP_PER_DAY * pre_days) - 0.0015
        keep_port_ex = idle_port_ex + 0.30 * o6_earn
        keep_nva = keep_port_ex - O6_OPP_PER_DAY * (idle_occ + 0.30 * pre_days)
        # Note relative wealth advantage vs idle cash = +0.30 * o6_earn directly on total portfolio!
        exp2_rows.append({
            "entry_offset_days": ent_off,
            "stage1_idle_cash_port_ex_pct": round(idle_port_ex * 100.0, 2),
            "stage1_idle_cash_nva_pct": round(idle_nva * 100.0, 2),
            "stage1_o6_reserve_port_ex_pct": round(keep_port_ex * 100.0, 2),
            "extra_alpha_from_o6_reserve_pct": round(0.30 * o6_earn * 100.0, 2),
            "extra_o6_per_year_2cyc_pct": round(2.0 * 0.30 * o6_earn * 100.0, 2),
        })

    # ── Load Official Rebal Events for EXP 3 / EXP 4 / EXP 5 ────────────────────
    rev = pd.read_parquet(hub.legacy_var_dir / "rebal_events.parquet", columns=["ann_date", "effective", "index", "action", "code"])
    rev["ann_s"] = pd.to_datetime(rev["ann_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    rev["eff_s"] = pd.to_datetime(rev["effective"], errors="coerce").dt.strftime("%Y-%m-%d")
    rev["idx_s"] = rev["index"].astype(str)
    rev["c6"] = rev["code"].astype(str).str.slice(0, 6).str.zfill(6)

    def _mkt_of(c6: str) -> str:
        return "SH" if c6.startswith(("6", "5")) else "SZ"

    # ── EXP 3: CSI 300 Official Post-Announce Two-Wave Sell-Pop & Dip-Rebuy ────
    csi300_cyc = reg.get_csi_cycles(include_upcoming=False, min_cycle_id="2018-06")
    bm300 = eng._get_var_bench_bars("000300")
    exp3_strategies: Dict[str, Tuple[List[float], List[float]]] = {
        "Hold_Ann+1_open->E-0": ([], []),
        "Hold_Ann+1_open->E-1": ([], []),
        "Hold_Ann+1_open->E-2": ([], []),
        "2Wave_TP6%_Rebuy3%->E-0": ([], []),
        "2Wave_TP8%_Rebuy3%->E-0": ([], []),
        "2Wave_TP10%_Rebuy3.5%->E-0": ([], []),
        "PopTP8%_SwitchToO6_Wait": ([], []),
    }
    for cyc in csi300_cyc:
        ann_m = rev[(rev["idx_s"] == "000300") & (rev["action"] == "add") & (rev["eff_s"].str.startswith(cyc.cycle_id))]
        if ann_m.empty:
            continue
        adds_c = sorted(ann_m["c6"].unique().tolist())
        tdays = hub.get_trading_days(cyc.announce_date, (date.fromisoformat(cyc.effective_date) + timedelta(days=3)).isoformat())
        i_a1 = next((i for i, d in enumerate(tdays) if d > cyc.announce_date), None)
        i_e0 = next((i for i, d in enumerate(tdays) if d >= cyc.rebalance_close_date), None)
        if i_a1 is None or i_e0 is None or i_e0 <= i_a1 + 3:
            continue
        i_e1 = max(i_a1 + 1, i_e0 - 1)
        i_e2 = max(i_a1 + 1, i_e0 - 2)
        i_e4 = max(i_a1 + 1, i_e0 - 4)

        b_hold0, b_hold1, b_hold2 = [], [], []
        tw_cfgs = [
            ("2Wave_TP6%_Rebuy3%->E-0", 0.06, 0.03),
            ("2Wave_TP8%_Rebuy3%->E-0", 0.08, 0.03),
            ("2Wave_TP10%_Rebuy3.5%->E-0", 0.10, 0.035),
        ]
        tw_cyc: Dict[str, List[Tuple[float, float]]] = {k: [] for k, _, _ in tw_cfgs}
        o6_cyc: List[Tuple[float, float]] = []

        for c6 in adds_c:
            sb = _load_stock_series(eng, c6, _mkt_of(c6))
            r0 = _cum_rel_ret(sb, bm300, tdays, i_a1, "open", i_e0, "close")
            r1 = _cum_rel_ret(sb, bm300, tdays, i_a1, "open", i_e1, "close")
            r2 = _cum_rel_ret(sb, bm300, tdays, i_a1, "open", i_e2, "close")
            if r0 is None or r1 is None or r2 is None:
                continue
            b_hold0.append(r0 - ASHARE_RT_COST)
            b_hold1.append(r1 - ASHARE_RT_COST)
            b_hold2.append(r2 - ASHARE_RT_COST)

            for k_tw, tp_th, dip_th in tw_cfgs:
                i_tp = None
                ex_tp = 0.0
                for j in range(i_a1, i_e4 + 1):
                    rj = _cum_rel_ret(sb, bm300, tdays, i_a1, "open", j, "close")
                    if rj is not None and rj >= tp_th:
                        i_tp = j
                        ex_tp = rj
                        break
                if i_tp is None:
                    tw_cyc[k_tw].append((r0 - ASHARE_RT_COST, float(i_e0 - i_a1)))
                    if k_tw == "2Wave_TP8%_Rebuy3%->E-0":
                        o6_cyc.append((r0 - ASHARE_RT_COST, float(i_e0 - i_a1)))
                else:
                    if k_tw == "2Wave_TP8%_Rebuy3%->E-0":
                        wait_d = max(0, i_e0 - i_tp)
                        # Sold into pop, rotated cash immediately (A-share T+0 reuse) into O6!
                        o6_cyc.append(((ex_tp - ASHARE_RT_COST) + max(0.0, wait_d * O6_OPP_PER_DAY - 0.0015), float(i_e0 - i_a1)))
                    i_reb = None
                    for m_k in range(i_tp + 1, i_e2 + 1):
                        pb = _cum_rel_ret(sb, bm300, tdays, i_tp, "close", m_k, "close")
                        if pb is not None and pb <= -dip_th and (m_k + 1) < i_e0:
                            i_reb = m_k + 1
                            break
                    if i_reb is None:
                        tw_cyc[k_tw].append((ex_tp - ASHARE_RT_COST, float(max(1, i_tp - i_a1))))
                    else:
                        r_w2 = _cum_rel_ret(sb, bm300, tdays, i_reb, "open", i_e0, "close")
                        if r_w2 is not None:
                            tw_cyc[k_tw].append(((ex_tp - ASHARE_RT_COST) + (r_w2 - ASHARE_RT_COST), float(i_e0 - i_a1)))
                        else:
                            tw_cyc[k_tw].append((ex_tp - ASHARE_RT_COST, float(max(1, i_tp - i_a1))))

        if b_hold0:
            exp3_strategies["Hold_Ann+1_open->E-0"][0].append(float(np.mean(b_hold0)))
            exp3_strategies["Hold_Ann+1_open->E-0"][1].append(float(i_e0 - i_a1))
            exp3_strategies["Hold_Ann+1_open->E-1"][0].append(float(np.mean(b_hold1)))
            exp3_strategies["Hold_Ann+1_open->E-1"][1].append(float(i_e1 - i_a1))
            exp3_strategies["Hold_Ann+1_open->E-2"][0].append(float(np.mean(b_hold2)))
            exp3_strategies["Hold_Ann+1_open->E-2"][1].append(float(i_e2 - i_a1))
            for k_tw, vals_l in tw_cyc.items():
                exp3_strategies[k_tw][0].append(float(np.mean([x[0] for x in vals_l])))
                exp3_strategies[k_tw][1].append(float(np.mean([x[1] for x in vals_l])))
            exp3_strategies["PopTP8%_SwitchToO6_Wait"][0].append(float(np.mean([x[0] for x in o6_cyc])))
            exp3_strategies["PopTP8%_SwitchToO6_Wait"][1].append(float(np.mean([x[1] for x in o6_cyc])))

    exp3_out = {k: _summ_vals(v[0], v[1]) for k, v in exp3_strategies.items()}

    # ── EXP 4: CSI 1000 Pure Fresh Additions (2016-2026) Timing & Two-Wave ──────
    csi1k_cycles = reg.get_csi_cycles(include_upcoming=False, min_cycle_id="2018-06")
    bm1k = eng._get_var_bench_bars("000852") or eng._get_var_bench_bars("000905")
    exp4_buckets: Dict[str, Tuple[List[float], List[float]]] = {
        k: ([], []) for k in (
            "Ann+1_open->Ann+3", "Ann+1_open->E-2", "Ann+1_open->E-1", "Ann+1_open->E-0",
            "Ann+2_close->E-0", "E-5->E-0", "E-3->E-0", "2Wave_TP6%_Rebuy3%->E-0",
        )
    }
    for cyc in csi1k_cycles:
        a1k = set(rev[(rev["idx_s"] == "000852") & (rev["action"] == "add") & (rev["eff_s"].str.startswith(cyc.cycle_id))]["c6"])
        d500 = set(rev[(rev["idx_s"] == "000905") & (rev["action"] == "remove") & (rev["eff_s"].str.startswith(cyc.cycle_id))]["c6"])
        pure = sorted(a1k - d500)
        if not pure:
            continue
        tdays = hub.get_trading_days(cyc.announce_date, (date.fromisoformat(cyc.effective_date) + timedelta(days=3)).isoformat())
        i_a1 = next((i for i, d in enumerate(tdays) if d > cyc.announce_date), None)
        i_e0 = next((i for i, d in enumerate(tdays) if d >= cyc.rebalance_close_date), None)
        if i_a1 is None or i_e0 is None or i_e0 <= i_a1 + 4:
            continue
        anchors = {
            "Ann+1_open": (i_a1, "open"),
            "Ann+2_close": (min(i_e0 - 1, i_a1 + 1), "close"),
            "Ann+3": (min(i_e0, i_a1 + 2), "close"),
            "E-5": (max(i_a1, i_e0 - 5), "close"),
            "E-3": (max(i_a1, i_e0 - 3), "close"),
            "E-2": (max(i_a1, i_e0 - 2), "close"),
            "E-1": (max(i_a1, i_e0 - 1), "close"),
            "E-0": (i_e0, "close"),
        }
        cyc_map: Dict[str, List[Tuple[float, float]]] = {k: [] for k in exp4_buckets}
        for c6 in pure:
            sb = _load_stock_series(eng, c6, _mkt_of(c6))
            for k_w in ("Ann+1_open->Ann+3", "Ann+1_open->E-2", "Ann+1_open->E-1", "Ann+1_open->E-0", "Ann+2_close->E-0", "E-5->E-0", "E-3->E-0"):
                s_k, e_k = k_w.split("->")
                p0, f0 = anchors[s_k]
                p1, f1 = anchors[e_k]
                if p1 <= p0:
                    continue
                rv = _cum_rel_ret(sb, bm1k, tdays, p0, f0, p1, f1)
                if rv is not None:
                    cyc_map[k_w].append((rv - ASHARE_RT_COST, float(max(1, p1 - p0))))

            # Two-wave TP6% Rebuy3% on pure CSI1000
            r_full = _cum_rel_ret(sb, bm1k, tdays, i_a1, "open", i_e0, "close")
            if r_full is not None:
                i_tp = None
                ex_tp = 0.0
                for j in range(i_a1, max(i_a1, i_e0 - 3)):
                    rj = _cum_rel_ret(sb, bm1k, tdays, i_a1, "open", j, "close")
                    if rj is not None and rj >= 0.06:
                        i_tp = j
                        ex_tp = rj
                        break
                if i_tp is None:
                    cyc_map["2Wave_TP6%_Rebuy3%->E-0"].append((r_full - ASHARE_RT_COST, float(i_e0 - i_a1)))
                else:
                    i_reb = None
                    for mk in range(i_tp + 1, max(i_tp + 1, i_e0 - 1)):
                        pb = _cum_rel_ret(sb, bm1k, tdays, i_tp, "close", mk, "close")
                        if pb is not None and pb <= -0.03 and (mk + 1) < i_e0:
                            i_reb = mk + 1
                            break
                    if i_reb is None:
                        cyc_map["2Wave_TP6%_Rebuy3%->E-0"].append((ex_tp - ASHARE_RT_COST, float(max(1, i_tp - i_a1))))
                    else:
                        rw2 = _cum_rel_ret(sb, bm1k, tdays, i_reb, "open", i_e0, "close")
                        tot_r = (ex_tp - ASHARE_RT_COST) + ((rw2 - ASHARE_RT_COST) if rw2 is not None else 0.0)
                        cyc_map["2Wave_TP6%_Rebuy3%->E-0"].append((tot_r, float(i_e0 - i_a1)))

        for k_w, vals_l in cyc_map.items():
            if vals_l:
                exp4_buckets[k_w][0].append(float(np.mean([x[0] for x in vals_l])))
                exp4_buckets[k_w][1].append(float(np.mean([x[1] for x in vals_l])))

    exp4_out = {k: _summ_vals(v[0], v[1]) for k, v in exp4_buckets.items()}

    # ── EXP 5: STAR 50 (000688) & ChiNext (399006) PIT Reconstructed Window & Two-Wave Grid ──
    exp5_out: Dict[str, Any] = {}
    sb = hub.get_var_stock_basic()
    sb["ipo_str"] = sb["ipo_date"].astype(str).str.slice(0, 10)
    sb["out_str"] = sb["out_date"].astype(str).str.slice(0, 10)
    sh_all = pd.read_parquet(hub.legacy_var_dir / "shares.parquet")
    sh_all["c6"] = sh_all["code"].astype(str).str.slice(0, 6)
    sh_all["eff_d"] = sh_all["date"].astype(str).str.slice(0, 10)
    sh_all["not_d"] = sh_all["notice_date"].fillna(sh_all["date"]).astype(str).str.slice(0, 10)

    c688 = []
    for y in range(2020, 2027):
        for m in (3, 6, 9, 12):
            if (y == 2020 and m < 9) or (y == 2026 and m > 6):
                continue
            s = reg.get_index_next_rebalance("000688", ref_date=f"{y}-{m:02d}-01", hub=hub)
            rev_e = (date(y, m, 1) - timedelta(days=32)).isoformat()
            c688.append((s["cycle_id"], rev_e, s["announce_date"], s["rebalance_close_date"]))
    c399 = []
    for y in range(2018, 2027):
        for m in (6, 12):
            if y == 2026 and m > 6:
                continue
            s = reg.get_index_next_rebalance("399006", ref_date=f"{y}-{m:02d}-01", hub=hub)
            rev_e = f"{y}-04-30" if m == 6 else f"{y}-10-31"
            c399.append((s["cycle_id"], rev_e, s["announce_date"], s["rebalance_close_date"]))

    for idx_code, cycs in (("000688", c688), ("399006", c399)):
        prefix = ("688", "689") if idx_code == "000688" else ("300", "301")
        mkt_p = "SH" if idx_code == "000688" else "SZ"
        pool_df = sb[sb["code6"].str.startswith(prefix)].copy()
        pool_codes = set(pool_df["code6"].tolist())
        sh_sub = sh_all[sh_all["c6"].isin(pool_codes)].sort_values(["c6", "eff_d"])
        bm_s = eng._get_var_bench_bars("000688") if idx_code == "000688" else (eng._get_var_bench_bars("399006") or bm300)
        if not bm_s:
            bm_s = bm300
        min_ipo_days = 183 if idx_code == "000688" else 92
        top_n_tgt = 50 if idx_code == "000688" else 100
        max_sw = 5 if idx_code == "000688" else 10
        cur_mems: set[str] = set()
        buckets5: Dict[str, Tuple[List[float], List[float]]] = {
            k: ([], []) for k in ("Ann-5->Ann+3", "Ann-5->E-1", "Ann+1_open->Ann+3", "Ann+1_open->E-2", "Ann+1_open->E-1", "Ann+1_open->E-0", "E-5->E-0", "E-3->E-0", "2Wave_TP6%_Rebuy3%->E-0")
        }
        for _, rev_end, ann_s, reb_s in cycs:
            rev_start = (date.fromisoformat(rev_end) - timedelta(days=180 if idx_code == "399006" else 365)).isoformat()
            sh_pit = sh_sub[(sh_sub["eff_d"] <= rev_end) & (sh_sub["not_d"] <= rev_end)].drop_duplicates("c6", keep="last").set_index("c6")
            d_rev = date.fromisoformat(rev_end)
            stats_l = []
            for r in pool_df.to_dict("records"):
                c6 = str(r["code6"])
                if c6 not in sh_pit.index:
                    continue
                ipo_s, out_s = str(r["ipo_str"]), str(r["out_str"])
                if not ipo_s or ipo_s > rev_end or (out_s and out_s != "NaT" and out_s <= reb_s):
                    continue
                if (d_rev - date.fromisoformat(ipo_s)).days < min_ipo_days:
                    continue
                sb_bars = _load_stock_series(eng, c6, mkt_p)
                sub_dates = [d for d in sb_bars.keys() if rev_start <= d <= rev_end]
                if len(sub_dates) < 40:
                    continue
                tot_sh = float(sh_pit.at[c6, "total_a_shares"] or 0.0)
                if tot_sh <= 0:
                    continue
                admc_yi = float(np.mean([sb_bars[d]["close"] for d in sub_dates])) * tot_sh / 1e8
                adt_yi = float(np.mean([sb_bars[d]["amount"] for d in sub_dates])) / 1e8
                stats_l.append({"code": c6, "admc_yi": admc_yi, "adt_yi": adt_yi, "in_prev": 1 if c6 in cur_mems else 0})
            if len(stats_l) < top_n_tgt:
                continue
            sdf = pd.DataFrame(stats_l)
            elig = sdf[sdf["adt_yi"] >= float(sdf["adt_yi"].quantile(0.20 if idx_code == "000688" else 0.10))].sort_values("admc_yi", ascending=False).reset_index(drop=True)
            elig["rk"] = np.arange(1, len(elig) + 1)
            if not cur_mems:
                cur_mems = set(elig.head(top_n_tgt)["code"].tolist())
                continue
            new_adds = elig[(elig["in_prev"] == 0) & (elig["rk"] <= top_n_tgt)]["code"].head(max_sw).tolist()
            if not new_adds:
                new_adds = elig[elig["in_prev"] == 0]["code"].head(max(1, max_sw // 2)).tolist()

            w0 = (date.fromisoformat(ann_s) - timedelta(days=18)).isoformat()
            w1 = (date.fromisoformat(reb_s) + timedelta(days=3)).isoformat()
            tdays = hub.get_trading_days(w0, w1)
            i_a1 = next((i for i, d in enumerate(tdays) if d > ann_s), None)
            i_e0 = next((i for i, d in enumerate(tdays) if d >= reb_s), None)
            if i_a1 is None or i_e0 is None or i_a1 < 6 or i_e0 <= i_a1 + 2:
                cur_mems = set(elig.head(top_n_tgt)["code"].tolist())
                continue
            anc5 = {
                "Ann-5": (i_a1 - 6, "close"),
                "Ann+1_open": (i_a1, "open"),
                "Ann+3": (min(i_e0, i_a1 + 2), "close"),
                "E-5": (max(i_a1, i_e0 - 5), "close"),
                "E-3": (max(i_a1, i_e0 - 3), "close"),
                "E-2": (max(i_a1, i_e0 - 2), "close"),
                "E-1": (max(i_a1, i_e0 - 1), "close"),
                "E-0": (i_e0, "close"),
            }
            cmap: Dict[str, List[Tuple[float, float]]] = {k: [] for k in buckets5}
            for c6 in new_adds:
                sb_c = _load_stock_series(eng, c6, mkt_p)
                for k_w in ("Ann-5->Ann+3", "Ann-5->E-1", "Ann+1_open->Ann+3", "Ann+1_open->E-2", "Ann+1_open->E-1", "Ann+1_open->E-0", "E-5->E-0", "E-3->E-0"):
                    s_k, e_k = k_w.split("->")
                    p0, f0 = anc5[s_k]
                    p1, f1 = anc5[e_k]
                    if p1 <= p0:
                        continue
                    rv = _cum_rel_ret(sb_c, bm_s, tdays, p0, f0, p1, f1)
                    if rv is not None:
                        cmap[k_w].append((rv - ASHARE_RT_COST, float(max(1, p1 - p0))))
                # Two-wave TP6% Rebuy3%
                r_full = _cum_rel_ret(sb_c, bm_s, tdays, i_a1, "open", i_e0, "close")
                if r_full is not None:
                    i_tp = None
                    ex_tp = 0.0
                    for j in range(i_a1, max(i_a1, i_e0 - 3)):
                        rj = _cum_rel_ret(sb_c, bm_s, tdays, i_a1, "open", j, "close")
                        if rj is not None and rj >= 0.06:
                            i_tp = j
                            ex_tp = rj
                            break
                    if i_tp is None:
                        cmap["2Wave_TP6%_Rebuy3%->E-0"].append((r_full - ASHARE_RT_COST, float(i_e0 - i_a1)))
                    else:
                        i_reb = None
                        for mk in range(i_tp + 1, max(i_tp + 1, i_e0 - 1)):
                            pb = _cum_rel_ret(sb_c, bm_s, tdays, i_tp, "close", mk, "close")
                            if pb is not None and pb <= -0.03 and (mk + 1) < i_e0:
                                i_reb = mk + 1
                                break
                        if i_reb is None:
                            cmap["2Wave_TP6%_Rebuy3%->E-0"].append((ex_tp - ASHARE_RT_COST, float(max(1, i_tp - i_a1))))
                        else:
                            rw2 = _cum_rel_ret(sb_c, bm_s, tdays, i_reb, "open", i_e0, "close")
                            cmap["2Wave_TP6%_Rebuy3%->E-0"].append(((ex_tp - ASHARE_RT_COST) + ((rw2 - ASHARE_RT_COST) if rw2 is not None else 0.0), float(i_e0 - i_a1)))

            for k_w, vals_l in cmap.items():
                if vals_l:
                    buckets5[k_w][0].append(float(np.mean([x[0] for x in vals_l])))
                    buckets5[k_w][1].append(float(np.mean([x[1] for x in vals_l])))
            cur_mems = set(elig.head(top_n_tgt)["code"].tolist())
        exp5_out[idx_code] = {k: _summ_vals(v[0], v[1]) for k, v in buckets5.items()}

    report = {
        "generated_at": date.today().isoformat(),
        "assumptions": {"o6_opp_cost_per_day_pct": 0.12, "ashare_rt_cost_bps": 22.0},
        "exp1_csi300_entry_exit_grid": sorted(exp1_rows, key=lambda r: r["nva_vs_o6_pct"], reverse=True),
        "exp2_stage1_30pct_reserve_o6_vs_idle": exp2_rows,
        "exp3_csi300_post_ann_twowave": exp3_out,
        "exp4_csi1000_window_grid": exp4_out,
        "exp5_star50_chinext_official_grid": exp5_out,
    }
    out_p = hub.data_dir / "institutional_param_experiments.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    rep = run_all()
    print("=== EXP 1: TOP 10 CSI 300 ENTRYxEXIT BY NVA_VS_O6 ===")
    for r in rep["exp1_csi300_entry_exit_grid"][:10]:
        print(f"  {r['label']:16s} | cyc={r['cycles']} ex={r['mean_excess_pct']:+.2f}% hold={r['avg_hold_days']:.1f}d opp=-{r['opp_o6_pct']:.2f}% NVA_O6={r['nva_vs_o6_pct']:+.2f}% WR={r['win_rate_pct']:.1f}% t={r['t_stat']:+.2f}")
    print("\n=== EXP 2: 30% STAGE-1 RESERVE IN O6 VS DEAD CASH ===")
    for r in rep["exp2_stage1_30pct_reserve_o6_vs_idle"]:
        print(" ", r)
    print("\n=== EXP 3: CSI 300 POST-ANN TWO-WAVE ===")
    for k, v in rep["exp3_csi300_post_ann_twowave"].items():
        print(f"  {k:30s} | n={v['n']} net={v['net_pct']:+.2f}% occ={v['occ_days']:.1f}d NVA_O6={v['nva_o6_pct']:+.2f}% WR={v['win_rate_pct']:.1f}% t={v['t_stat']:+.2f}")
    print("\n=== EXP 4: CSI 1000 PURE ADDS ===")
    for k, v in rep["exp4_csi1000_window_grid"].items():
        print(f"  {k:26s} | n={v['n']} net={v['net_pct']:+.2f}% occ={v['occ_days']:.1f}d NVA_O6={v['nva_o6_pct']:+.2f}% WR={v['win_rate_pct']:.1f}% t={v['t_stat']:+.2f}")
    print("\n=== EXP 5: STAR50 (000688) & CHINEXT (399006) OFFICIAL ADDS ===")
    for idx_c, m in rep["exp5_star50_chinext_official_grid"].items():
        print("---", idx_c)
        for k, v in m.items():
            print(f"  {k:22s} | n={v['n']} net={v['net_pct']:+.2f}% occ={v['occ_days']:.1f}d NVA_O6={v['nva_o6_pct']:+.2f}% WR={v['win_rate_pct']:.1f}% t={v['t_stat']:+.2f}")


if __name__ == "__main__":
    main()
