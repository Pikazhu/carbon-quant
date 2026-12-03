from __future__ import annotations

import json
import math
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from carbon_quant.data.hub import SHANGHAI_TZ, DataHub, get_data_hub
from carbon_quant.universes.index_registry import IndexRegistry, get_index_registry


def _norm_order_code(code: str, market: str = "A_SHARE") -> Tuple[str, str]:
    raw = str(code).strip().upper()
    if raw.endswith(".HK") or market in ("HK_CONNECT", "HK"):
        digits = "".join(ch for ch in raw if ch.isdigit())
        return (f"{digits.zfill(5)}.HK" if digits else raw), "HK_CONNECT"
    digits = "".join(ch for ch in raw if ch.isdigit())
    return digits.zfill(6), "A_SHARE"


STRATEGY_LABELS_CN: Dict[str, str] = {
    "csi_index_rebalance": "沪深300/500指数调仓",
    "csi1000_rebalance_flow": "中证1000纯新进调仓",
    "index_weight_adjust": "指数分散靠档上调",
    "calendar_style_rotation": "日历宽基ETF轮动",
    "hstech_weight_cap": "港股通恒生科技季检策略",
    "u3_midsmall_multifactor": "全天候中小盘多因子(O6)",
    "star50_chinext_rebal": "科创50·创业板指调仓",
    "dividend_fcf_quality": "红利现金流低波多因子",
    "pead_earnings_drift": "财报超预期漂移(PEAD)",
    "ipo_subnew_contrarian": "新股次新·散户退潮反转(可选)",
    "autopilot": "全自动策略组合",
}

REFERENCE_CAPITAL_RMB: float = 2_000_000.0
REFERENCE_CAPITAL_WAN: float = 200.0

STRATEGY_EMPIRICAL_DEFAULTS: Dict[str, Tuple[float, float, float, str, float]] = {
    # strategy_id -> (expected_excess_pct, hold_days, scientific_score, range_label, win_rate_pct)
    "csi_index_rebalance": (4.0, 15.0, 86.0, "-9.4% ~ +24.0% (90%区间)", 60.5),
    "csi1000_rebalance_flow": (2.2, 10.0, 80.0, "-8.0% ~ +18.0% (90%区间)", 60.0),
    "star50_chinext_rebal": (2.25, 9.0, 66.3, "-5.8% ~ +14.0% (90%区间)", 62.0),
    "index_weight_adjust": (1.8, 5.0, 80.0, "-4.5% ~ +9.5% (90%区间)", 63.0),
    "calendar_style_rotation": (1.35, 20.0, 83.0, "-3.5% ~ +6.5% (80%区间)", 76.7),
    "hstech_weight_cap": (2.16, 8.0, 68.5, "-5.5% ~ +12.5% (80%区间)", 66.7),
    "u3_midsmall_multifactor": (1.02, 10.0, 91.2, "-7.0% ~ +9.5% (80%区间)", 57.5),
    "ipo_subnew_contrarian": (2.15, 15.0, 73.2, "-8.9% ~ +16.5% (80%区间)", 66.7),
}

STRATEGY_ANNUAL_EXPECTATIONS: Dict[str, Dict[str, str]] = {
    "combined": {
        "title": "整体量化推荐策略（指数调仓 + 全天候O6接力）",
        "annual_excess_label": "+30% ~ +35% / 年",
        "annual_abs_label": "+28% ~ +34% / 年",
        "benchmark": "沪深300",
        "basis": "6/12月黄金窗打满高胜率指数调仓 + 其余约85%交易日无缝接力全天候O6（8年/5年严格样本外实证合成，已扣双边费，非收益保证）",
    },
    "index_rebalance": {
        "title": "指数调整策略（纯事件窗口）",
        "annual_excess_label": "+8% ~ +12% / 年（按全年自然日）",
        "occupancy_annual_label": "+55% ~ +75% / 年（按资金占用期折算）",
        "single_period_label": "单期(15交易日)期望超额 +4.0% · 官宣后(约10日) +2.15% · 胜率 60%~88%",
        "benchmark": "沪深300",
        "basis": "一年2次(6/12月)半年度主调仓 + 靠档，非事件窗口空仓持币",
    },
    "u3_all_weather": {
        "title": "全天候中小盘多因子 (O6 · Top-5)",
        "annual_excess_label": "+24.6% ~ +32.5% / 年（超中证1000）",
        "annual_abs_label": "+28.6% ~ +29.4% / 年（绝对年化）",
        "single_period_label": "单期(10交易日)期望超额 +1.0% ~ +1.2% · 全年约24期滚动复利",
        "benchmark": "中证1000",
        "basis": "8年双周OOS(+24.6%超额 / IR 1.04)；5年逐日宽缓冲轮动(+32.5%超额 / IR 1.65，15bp扣费)",
    },
}

TRACK_METADATA: Dict[str, Dict[str, str]] = {
    "combined": {
        "track_id": "combined",
        "title": "整体量化推荐策略（综合接力主账户）",
        "short_title": "整体量化策略",
        "subtitle": "6/12月黄金窗优先吃满指数调仓，其余非调仓空窗期无缝全仓接力全天候中小盘多因子(O6)",
        "primary_benchmark": "000300",
        "primary_benchmark_label": "沪深300",
    },
    "index_rebalance": {
        "track_id": "index_rebalance",
        "title": "指数调整策略（独立账户·纯事件窗口）",
        "short_title": "指数调整策略",
        "subtitle": "仅参与沪深300/500/1000调仓、分散靠档与恒生科技调权；非事件窗口保持空仓持币休整",
        "primary_benchmark": "000300",
        "primary_benchmark_label": "沪深300",
    },
    "u3_all_weather": {
        "track_id": "u3_all_weather",
        "title": "全天候中小盘多因子 O6（无指数策略·一直跟买）",
        "short_title": "全天候策略(O6)",
        "subtitle": "假设没有指数调仓策略、从起始日一直100%跟买O6精选Top-5 + 每日评分宽缓冲换弱留强的独立收益率",
        "primary_benchmark": "000852",
        "primary_benchmark_label": "中证1000",
    },
}

INDEX_EVENT_STRATEGY_IDS = (
    "csi_index_rebalance",
    "csi1000_rebalance_flow",
    "index_weight_adjust",
    "hstech_weight_cap",
)

CSI_MAX_STOCKS = 4
CSI_SINGLE_STOCK_CAP_PCT = 30.0
CSI_POST_ANNOUNCE_SWAP_EV_GAP = 1.8
CSI_POST_ANNOUNCE_SWAP_MIN_TARGET_EV = 2.2
CSI_POST_ANNOUNCE_SWAP_MIN_HOLD_DAYS = 1
CSI_POST_ANNOUNCE_SWAP_MAX_PER_DAY = 3
CSI_POST_ANNOUNCE_SWAP_MAX_PER_CYCLE = 8
CSI_POST_ANNOUNCE_SWAP_STOP_BEFORE_E = 4


def _rec_score_key(r: Dict[str, Any]) -> Tuple[float, float]:
    return (
        float(r.get("final_score") if r.get("final_score") is not None else (r.get("quant_score") or 0.0)),
        float(r.get("expected_return_pct") or 0.0),
    )


def _conviction_weight_targets(
    cands: List[Dict[str, Any]],
    avail_pct: float,
    max_cap_steady: float = 35.0,
    max_cap_high_vol: float = 25.0,
) -> Dict[str, float]:
    """
    Conviction × Risk-Aware Portfolio Sizing (#40, <= 5 holdings):
    Allocates more weight to higher risk-adjusted expected-return candidates (up to 35% / 70万),
    while capping high-volatility (`HIGH_BETA_AGGRESSIVE` or STAR/ChiNext/small-cap) picks <= 25% (50万).
    """
    if not cands or avail_pct <= 0.1:
        return {}
    raw_units: Dict[str, float] = {}
    caps: Dict[str, float] = {}
    for c in cands[:5]:
        code = str(c.get("code") or "")
        sc = float(c.get("final_score") or c.get("score_100") or c.get("quant_score") or 65.0)
        ev = float(c.get("expected_return_pct") or c.get("expected_10d_excess_pct") or c.get("expected_excess_10d_pct") or 1.0)
        risk_code = str(c.get("risk_tier_code") or "")
        is_hi_vol = (
            risk_code == "HIGH_BETA_AGGRESSIVE"
            or code[:6].startswith(("688", "689", "300", "301"))
            or str(c.get("strategy_id") or "") == "u3_midsmall_multifactor"
        )
        risk_mult = 0.80 if is_hi_vol else (1.12 if risk_code == "LOW_VOL_STEADY" else 1.0)
        conv = max(0.35, (max(0.2, ev) * 0.45 + max(0.0, sc - 54.0) * 0.08)) * risk_mult
        raw_units[code] = conv
        caps[code] = max_cap_high_vol if is_hi_vol else max_cap_steady

    allocs: Dict[str, float] = {k: 0.0 for k in raw_units}
    rem = float(avail_pct)
    active = list(raw_units.keys())
    while rem > 1e-4 and active:
        tot_u = sum(raw_units[k] for k in active) or float(len(active))
        progressed = False
        nxt: List[str] = []
        for k in active:
            give = min(rem * (raw_units[k] / tot_u), caps[k] - allocs[k])
            if give > 1e-5:
                allocs[k] += give
                rem -= give
                progressed = True
            if caps[k] - allocs[k] > 1e-4:
                nxt.append(k)
        active = nxt
        if not progressed:
            break
    rounded = {k: round(v, 1) for k, v in allocs.items() if v >= 3.0}
    target_tot = round(sum(allocs.values()), 1)
    diff = round(target_tot - sum(rounded.values()), 1)
    if abs(diff) >= 0.05 and rounded:
        for k in sorted(rounded.keys(), key=lambda x: rounded[x], reverse=(diff < 0)):
            nxt = round(rounded[k] + diff, 1)
            if 3.0 <= nxt <= caps[k] + 0.05:
                rounded[k] = nxt
                break
    return rounded


def _extract_modal_fields(rec: Optional[Dict[str, Any]], is_official_default: bool = False) -> Dict[str, Any]:
    if not rec:
        return {
            "net_passive_flow_yi": 0.0,
            "flow_impact_days": 0.0,
            "cross_index_flow_summary": "",
            "recent_10d_abs_pct": 0.0,
            "recent_10d_excess_pct": 0.0,
            "recent_2d_abs_pct": 0.0,
            "recent_2d_excess_pct": 0.0,
            "spike_2d_ev_penalty_pct": 0.0,
            "ann_pulse_abs_pct": 0.0,
            "ann_pulse_excess_pct": 0.0,
            "ann_pulse_ev_penalty_pct": 0.0,
            "remaining_trading_days_to_exit": None,
            "empirical_cond_ev_pct": None,
            "empirical_cond_win_rate_pct": None,
            "realized_move_ev_delta_pct": 0.0,
            "ev_breakdown": [],
            "risk_penalties": [],
            "pv_ml_signal": None,
            "is_official_confirmed": is_official_default,
            "plain_tag": "",
            "suggested_buy_limit_price": None,
            "gap_up_score_rule": "",
            "risk_tier_code": "BALANCED_CORE",
            "risk_tier_badge": "⚖️ 均衡性价比",
            "dividend_tax_warning": "",
            "deletion_shield_warning": "",
            "harvest_mode": "",
        }
    ex = rec.get("extra") or {}
    sf = rec.get("scenario_forecast") or {}
    bd = sf.get("breakdown") or rec.get("expected_return_breakdown") or []
    is_off = bool(
        rec.get("is_official_confirmed")
        or ex.get("official_confirmed_mode")
        or ex.get("is_official_announced")
        or is_official_default
    )
    abs10 = float(rec.get("recent_10d_abs_pct") if rec.get("recent_10d_abs_pct") is not None else (ex.get("recent_10d_abs_pct") or 0.0))
    ex10 = float(rec.get("recent_10d_excess_pct") if rec.get("recent_10d_excess_pct") is not None else (ex.get("recent_10d_excess_pct") or 0.0))
    abs2 = float(rec.get("recent_2d_abs_pct") if rec.get("recent_2d_abs_pct") is not None else (ex.get("recent_2d_abs_pct") or 0.0))
    ex2 = float(rec.get("recent_2d_excess_pct") if rec.get("recent_2d_excess_pct") is not None else (ex.get("recent_2d_excess_pct") or 0.0))
    spike2_pen = float(rec.get("spike_2d_ev_penalty_pct") if rec.get("spike_2d_ev_penalty_pct") is not None else (ex.get("spike_2d_ev_penalty_pct") or 0.0))
    ann_pulse_abs = float(rec.get("ann_pulse_abs_pct") if rec.get("ann_pulse_abs_pct") is not None else (ex.get("ann_pulse_abs_pct") or 0.0))
    ann_pulse_ex = float(rec.get("ann_pulse_excess_pct") if rec.get("ann_pulse_excess_pct") is not None else (ex.get("ann_pulse_excess_pct") or 0.0))
    ann_pulse_pen = float(rec.get("ann_pulse_ev_penalty_pct") if rec.get("ann_pulse_ev_penalty_pct") is not None else (ex.get("ann_pulse_ev_penalty_pct") or 0.0))
    rem_td_exit = rec.get("remaining_trading_days_to_exit") if rec.get("remaining_trading_days_to_exit") is not None else ex.get("remaining_trading_days_to_exit")
    cond_ev = rec.get("empirical_cond_ev_pct") if rec.get("empirical_cond_ev_pct") is not None else ex.get("empirical_cond_ev_pct")
    cond_wr = rec.get("empirical_cond_win_rate_pct") if rec.get("empirical_cond_win_rate_pct") is not None else ex.get("empirical_cond_win_rate_pct")
    move_d = float(rec.get("realized_move_ev_delta_pct") if rec.get("realized_move_ev_delta_pct") is not None else (ex.get("realized_move_ev_delta_pct") or 0.0))
    flow_yi = float(rec.get("net_passive_flow_yi") or 0.0)
    fid = float(rec.get("flow_impact_days") or 0.0)
    tags: List[str] = []
    if flow_yi > 0:
        tags.append(f"被动买盘 +{flow_yi:.1f}亿 ({fid:.2f}天均量)")
    if is_off:
        if ann_pulse_pen <= -0.20:
            tags.append(f"官宣后已超额 {ann_pulse_ex:+.1f}% · 防透支下调")
        elif spike2_pen <= -0.25:
            tags.append(f"近2日急涨 {abs2:+.1f}% · 防追高扣分")
        elif move_d >= 0.25:
            tags.append(f"近10日回踩 {ex10:+.1f}% · 赔率抬升")
        elif move_d <= -0.25:
            tags.append(f"近10日已涨 {ex10:+.1f}% · 期望适当下调")
    pv_sig = rec.get("pv_ml_signal")
    if pv_sig and float(rec.get("pv_ml_adj") or 0.0) >= 1.0:
        tags.append("量价走强")
    return {
        "net_passive_flow_yi": round(flow_yi, 2),
        "flow_impact_days": round(fid, 2),
        "cross_index_flow_summary": str(ex.get("cross_index_flow_summary") or ""),
        "recent_10d_abs_pct": round(abs10, 2),
        "recent_10d_excess_pct": round(ex10, 2),
        "recent_2d_abs_pct": round(abs2, 2),
        "recent_2d_excess_pct": round(ex2, 2),
        "spike_2d_ev_penalty_pct": round(spike2_pen, 2),
        "ann_pulse_abs_pct": round(ann_pulse_abs, 2),
        "ann_pulse_excess_pct": round(ann_pulse_ex, 2),
        "ann_pulse_ev_penalty_pct": round(ann_pulse_pen, 2),
        "remaining_trading_days_to_exit": int(rem_td_exit) if rem_td_exit is not None else None,
        "empirical_cond_ev_pct": round(float(cond_ev), 2) if cond_ev is not None else None,
        "empirical_cond_win_rate_pct": round(float(cond_wr), 1) if cond_wr is not None else None,
        "realized_move_ev_delta_pct": round(move_d, 2),
        "ev_breakdown": list(bd),
        "risk_penalties": list(rec.get("risk_penalties") or []),
        "pv_ml_signal": pv_sig,
        "is_official_confirmed": is_off,
        "plain_tag": " · ".join(tags),
        "suggested_buy_limit_price": rec.get("suggested_buy_limit_price"),
        "gap_up_score_rule": str(rec.get("gap_up_score_rule") or ""),
        "risk_tier_code": str(rec.get("risk_tier_code") or "BALANCED_CORE"),
        "risk_tier_badge": str(rec.get("risk_tier_badge") or "⚖️ 均衡性价比"),
        "dividend_tax_warning": str(rec.get("dividend_tax_warning") or ""),
        "deletion_shield_warning": str(rec.get("deletion_shield_warning") or ""),
        "harvest_mode": str(ex.get("harvest_mode") or ""),
    }


def _select_csi_stage1_plan(
    recommendations: List[Dict[str, Any]],
    held_by_code: Dict[str, Dict[str, Any]],
    avail_pct: float,
) -> List[Tuple[Dict[str, Any], float, str]]:
    """Selects up to CSI_MAX_STOCKS (4) highest-scoring Stage-1 CSI300 candidates, equal-weighted."""
    eligible = [
        r
        for r in recommendations
        if r.get("strategy_id") == "csi_index_rebalance"
        and r.get("index_code") == "000300"
        and r.get("consensus_tier") != "CROWDED_WATCH"
        and "BUY" in str(r.get("direction", ""))
        and float(r.get("risk_penalty", 0.0)) < 4.0
        and (r.get("consensus_tier") != "VACUUM_240_SLOT" or float(r.get("inclusion_prob", 0.0)) >= 0.68)
    ]
    eligible.sort(key=_rec_score_key, reverse=True)
    top_cands = eligible[:CSI_MAX_STOCKS]
    if not top_cands or avail_pct < 8.0:
        return []
    each_w = round(70.0 / len(top_cands), 1)
    needed: List[Tuple[Dict[str, Any], float, str]] = []
    for r in top_cands:
        c = str(r["code"])
        if c in held_by_code:
            continue
        p_pct = float(r.get("inclusion_prob") or 0.0) * 100.0
        lbl = "前排240真空席位" if r.get("consensus_tier") == "VACUUM_240_SLOT" else "沪深300主力新进"
        needed.append((r, each_w, f"{lbl} (纳入概率 {p_pct:.0f}%)"))
    need_sum = sum(w for _, w, _ in needed)
    if not needed or need_sum <= 0:
        return []
    scale = min(1.0, avail_pct / need_sum)
    out: List[Tuple[Dict[str, Any], float, str]] = []
    for r, w, rsn in needed:
        alloc_w = round(w * scale, 1)
        if alloc_w >= 3.0:
            out.append((r, alloc_w, rsn))
    return out


def _select_csi_stage2_allocations(
    recommendations: List[Dict[str, Any]],
    held_positions: List[Dict[str, Any]],
    sold_codes: set[str],
    off_confirmed_all: set[str],
    avail_now: float,
    off_300_adds: Optional[set[str]] = None,
) -> List[Tuple[Dict[str, Any], float, bool, float]]:
    """
    Selects the best official Stage-2 CSI candidates WITHOUT excluding held stocks,
    prioritizing Pure CSI 300 confirmed additions, respecting `CSI_MAX_STOCKS` (<= 4 stocks)
    and `CSI_SINGLE_STOCK_CAP_PCT` (<= 30% per stock), and avoiding idle-cash stranding
    when top add-on positions have limited room before hitting the 30% cap.
    Returns list of `(rec, alloc_weight_pct, is_add_on, existing_weight_pct)`.
    """
    if avail_now < 8.0:
        return []
    confirmed_300 = set(off_300_adds) if off_300_adds else set()

    def _is_buyable(r: Dict[str, Any]) -> bool:
        return (
            "BUY" in str(r.get("direction", ""))
            and float(r.get("risk_penalty", 0.0)) < 4.0
        )

    ranked_300 = [
        r
        for r in recommendations
        if r.get("strategy_id") == "csi_index_rebalance"
        and str(r.get("index_code") or "000300") == "000300"
        and _is_buyable(r)
        and (
            (confirmed_300 and str(r["code"]) in confirmed_300)
            or (
                not confirmed_300
                and (
                    not off_confirmed_all
                    or str(r["code"]) in off_confirmed_all
                    or bool((r.get("extra") or {}).get("is_official_announced"))
                )
            )
        )
    ]
    ranked_wider = [
        r
        for r in recommendations
        if r.get("strategy_id") in ("csi_index_rebalance", "csi1000_rebalance_flow")
        and _is_buyable(r)
        and (
            not off_confirmed_all
            or str(r["code"]) in off_confirmed_all
            or bool((r.get("extra") or {}).get("is_official_announced"))
        )
    ]
    ranked_official = ranked_300 if ranked_300 else ranked_wider
    ranked_official.sort(key=_rec_score_key, reverse=True)
    if not ranked_official:
        return []

    kept_held = {str(p["code"]): float(p["weight_pct"]) for p in held_positions if str(p["code"]) not in sold_codes}
    max_targets = 2 if avail_now <= 25.0 else (3 if avail_now <= 45.0 else CSI_MAX_STOCKS)

    chosen: List[Tuple[Dict[str, Any], bool, float]] = []
    chosen_new_codes: set[str] = set()
    total_room = 0.0
    for r in ranked_official:
        if len(chosen) >= max_targets and total_room >= avail_now - 0.5:
            break
        code = str(r["code"])
        if code in kept_held:
            cur_w = kept_held[code]
            room = max(0.0, CSI_SINGLE_STOCK_CAP_PCT - cur_w)
            if cur_w <= CSI_SINGLE_STOCK_CAP_PCT - 3.0:
                chosen.append((r, True, cur_w))
                total_room += room
        else:
            if len(kept_held) + len(chosen_new_codes) < CSI_MAX_STOCKS:
                chosen.append((r, False, 0.0))
                chosen_new_codes.add(code)
                total_room += CSI_SINGLE_STOCK_CAP_PCT

    if not chosen:
        return []

    # Cap-aware iterative equal distribution of `avail_now`
    allocs: Dict[str, float] = {str(r["code"]): 0.0 for r, _, _ in chosen}
    caps: Dict[str, float] = {
        str(r["code"]): max(0.0, CSI_SINGLE_STOCK_CAP_PCT - cur_w)
        for r, _, cur_w in chosen
    }
    rem_cash = float(avail_now)
    active = [str(r["code"]) for r, _, _ in chosen if caps[str(r["code"])] >= 3.0]
    while rem_cash > 0.2 and active:
        share = rem_cash / len(active)
        progressed = False
        next_active: List[str] = []
        for c in active:
            room = caps[c] - allocs[c]
            give = min(share, room)
            if give > 0.05:
                allocs[c] += give
                rem_cash -= give
                progressed = True
            if caps[c] - allocs[c] > 0.2:
                next_active.append(c)
        active = next_active
        if not progressed:
            break

    out: List[Tuple[Dict[str, Any], float, bool, float]] = []
    for r, is_add_on, cur_w in chosen:
        aw = round(allocs[str(r["code"])], 1)
        if aw >= 3.0:
            out.append((r, aw, is_add_on, round(cur_w, 1)))
    return out


def _select_csi_post_announce_swaps(
    recommendations: List[Dict[str, Any]],
    held_positions: List[Dict[str, Any]],
    sold_codes: set[str],
    off_confirmed_all: set[str],
    action_iso: str,
    ann_str: str,
    swap_cutoff_str: str,
    hub: DataHub,
    off_300_adds: Optional[set[str]] = None,
    prior_cycle_swaps: int = 0,
) -> List[Tuple[Dict[str, Any], Dict[str, Any], float, float]]:
    """
    17-cycle T+1-open & 100-seed MC empirically verified CSI post-announcement EV-gap rotation (`Ann+1 .. E-4`):
      - Pure CSI 300 target pool (`index_code == "000300"`, target EV >= 2.2%).
      - EV gap >= 1.8%, min holding >= 1 trading day (A-share T+1 floor), <= 3 swaps/day, <= 8 swaps/cycle.
    """
    if not (ann_str < action_iso <= swap_cutoff_str):
        return []
    rem_cycle_budget = max(0, CSI_POST_ANNOUNCE_SWAP_MAX_PER_CYCLE - max(0, int(prior_cycle_swaps)))
    day_limit = min(CSI_POST_ANNOUNCE_SWAP_MAX_PER_DAY, rem_cycle_budget)
    if day_limit <= 0:
        return []

    recs_by_code = {str(r["code"]): r for r in recommendations}
    confirmed_300 = set(off_300_adds) if off_300_adds else set()

    def _is_confirmed_target(rec: Dict[str, Any]) -> bool:
        code = str(rec["code"])
        if confirmed_300:
            return code in confirmed_300
        if off_confirmed_all:
            return (
                code in off_confirmed_all
                or bool((rec.get("extra") or {}).get("is_official_announced"))
                or bool(rec.get("is_official_confirmed"))
            )
        return True

    targets = [
        r
        for r in recommendations
        if r.get("strategy_id") == "csi_index_rebalance"
        and str(r.get("index_code") or "000300") == "000300"
        and "BUY" in str(r.get("direction", ""))
        and float(r.get("risk_penalty", 0.0)) < 4.0
        and float(r.get("expected_return_pct") or 0.0) >= CSI_POST_ANNOUNCE_SWAP_MIN_TARGET_EV
        and _is_confirmed_target(r)
    ]
    targets.sort(key=_rec_score_key, reverse=True)
    if not targets:
        return []

    kept_weights: Dict[str, float] = {
        str(p["code"]): float(p.get("weight_pct") or 0.0)
        for p in held_positions
        if str(p["code"]) not in sold_codes
    }
    candidates: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for p in held_positions:
        c = str(p["code"])
        if c in sold_codes or p.get("strategy_id") not in ("csi_index_rebalance", "csi1000_rebalance_flow"):
            continue
        if str(p.get("market") or "A_SHARE") != "A_SHARE":
            continue
        rec_ref = recs_by_code.get(c)
        if not rec_ref:
            continue
        ed = str(p.get("entry_date") or action_iso)[:10]
        if hub.count_trading_days_between(ed, action_iso) < CSI_POST_ANNOUNCE_SWAP_MIN_HOLD_DAYS:
            continue
        held_ev = float(rec_ref.get("expected_return_pct") or 0.0)
        candidates.append((held_ev, p, rec_ref))

    candidates.sort(key=lambda x: x[0])  # weakest held EV first
    swaps: List[Tuple[Dict[str, Any], Dict[str, Any], float, float]] = []
    rem_held = dict(kept_weights)
    for held_ev, pos, _ in candidates:
        if len(swaps) >= day_limit:
            break
        hc = str(pos["code"])
        # Check deployable target after removing `hc`
        after_drop = {k: v for k, v in rem_held.items() if k != hc}
        chosen_target: Optional[Dict[str, Any]] = None
        for t in targets:
            tc = str(t["code"])
            if tc == hc:
                continue
            if tc in after_drop:
                if after_drop[tc] <= CSI_SINGLE_STOCK_CAP_PCT - 3.0:
                    chosen_target = t
                    break
            elif len(after_drop) < CSI_MAX_STOCKS:
                chosen_target = t
                break
        if chosen_target is None and len(after_drop) >= CSI_MAX_STOCKS:
            # Look ahead: if we also swap a second weak stock, `len(after_drop)` will drop < CSI_MAX_STOCKS
            t0 = next((t for t in targets if str(t["code"]) != hc), None)
            if t0 is not None and len(swaps) + 1 < day_limit:
                chosen_target = t0
        if chosen_target is None:
            continue
        t_ev = float(chosen_target.get("expected_return_pct") or 0.0)
        ev_gap = round(t_ev - held_ev, 2)
        if ev_gap >= CSI_POST_ANNOUNCE_SWAP_EV_GAP:
            swaps.append((pos, chosen_target, round(held_ev, 2), ev_gap))
            rem_held.pop(hc, None)
    return swaps


def _unified_score_from_ev(
    expected_excess_pct: float,
    expected_holding_trading_days: float = 15.0,
    strategy_scientific_score: float = 82.0,
) -> float:
    """Global unified score formula strictly matching `carbon_quant/scoring/composer.py`."""
    hold_d = max(10.0, float(expected_holding_trading_days))
    ev_15d_equiv = float(expected_excess_pct) * (15.0 / hold_d)
    cred_factor = 0.45 + 0.55 * max(0.0, min(1.0, float(strategy_scientific_score) / 100.0))
    return round(max(12.0, min(98.0, 54.0 + ev_15d_equiv * 8.2 * cred_factor)), 1)


def _compute_capital_ann_pct(single_period_pct: float, occupied_trading_days: int) -> float:
    """Computes realistic Active Capital Annualized Return (%) over occupied trading days."""
    d = max(3, int(occupied_trading_days))
    r = max(-0.50, min(0.50, float(single_period_pct) / 100.0))
    ann = ((1.0 + r) ** (252.0 / float(d)) - 1.0) * 100.0
    return round(max(-95.0, min(350.0, ann)), 1)


class PortfolioOrderEngine:
    """
    Zero-Maintenance Autopilot Single-Account Order & Live Performance Engine (A-Share + Hong Kong Stock Connect).
    - Assumes the user follows the system's daily instructions automatically (ZERO manual holding updates required!).
    - Outputs a dead-simple next-trading-day order sheet with:
        * Exact SELL orders / BUY orders (or explicit `NO_ACTION` with full current target holding advice table)
        * Dedicated `预计资金占用` (occupied trading & calendar days, including HK Stock Connect +2d T+2 lockup)
        * Dedicated `预计年化收益率` (Active Capital IRR based on occupied days)
    - Automatically settles each trading day after 15:00 Beijing close at real market prices minus realistic fees
      (A-share buy 5bp / sell 10bp, ETF 3bp, HK Stock Connect 14bp/side + automatic T+2 A-share cash lock),
      persisting an auditable live track record (`autopilot_trades` & `autopilot_nav_daily`) vs CSI 300 & SSE Composite.
    """

    def __init__(self, hub: Optional[DataHub] = None, registry: Optional[IndexRegistry] = None) -> None:
        self.hub = hub or get_data_hub()
        self.registry = registry or get_index_registry()
        self._reconciled_nav_sig: Optional[Tuple[Any, ...]] = None

    # ── Portfolio State Persistence (SQLite) ─────────────────────────────────
    def get_portfolio_state(self, as_of_action_date: Optional[str] = None) -> Dict[str, Any]:
        action_iso = (as_of_action_date or self.hub.resolve_action_trading_context()["target_action_date"])[:10]
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                pos_rows = conn.execute(
                    "SELECT * FROM portfolio_positions WHERE weight_pct > 0.05 ORDER BY weight_pct DESC, code ASC"
                ).fetchall()
                lock_rows = conn.execute(
                    "SELECT * FROM portfolio_cash_locks WHERE amount_pct > 0.05 ORDER BY ashare_unlock_date ASC"
                ).fetchall()
            finally:
                conn.close()

        positions = [dict(r) for r in pos_rows]
        active_locks: List[Dict[str, Any]] = []
        expired_lock_ids: List[str] = []
        for lr in lock_rows:
            d = dict(lr)
            if str(d["ashare_unlock_date"])[:10] <= action_iso:
                expired_lock_ids.append(str(d["lock_id"]))
            else:
                active_locks.append(d)

        if expired_lock_ids:
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    conn.executemany("DELETE FROM portfolio_cash_locks WHERE lock_id=?", [(x,) for x in expired_lock_ids])
                    conn.commit()
                finally:
                    conn.close()

        invested_pct = round(sum(float(p["weight_pct"]) for p in positions), 2)
        hk_locked_pct = round(sum(float(l["amount_pct"]) for l in active_locks), 2)
        total_cash_pct = round(max(0.0, 100.0 - invested_pct), 2)
        ashare_avail_pct = round(max(0.0, total_cash_pct - hk_locked_pct), 2)

        return {
            "as_of_action_date": action_iso,
            "positions": positions,
            "active_cash_locks": active_locks,
            "invested_pct": invested_pct,
            "total_cash_pct": total_cash_pct,
            "ashare_available_cash_pct": ashare_avail_pct,
            "hk_t2_locked_cash_pct": hk_locked_pct,
        }

    def upsert_position(
        self,
        code: str,
        name: str,
        weight_pct: float,
        market: str = "A_SHARE",
        entry_date: Optional[str] = None,
        entry_price: float = 0.0,
        strategy_id: str = "autopilot",
        event_type: str = "",
        planned_exit_date: str = "",
        stage_tag: str = "",
        notes: str = "",
    ) -> Dict[str, Any]:
        c_norm, m_norm = _norm_order_code(code, market)
        now_iso = datetime.now(timezone.utc).isoformat()
        ed = (entry_date or datetime.now(SHANGHAI_TZ).date().isoformat())[:10]
        w = round(max(0.0, min(100.0, float(weight_pct))), 2)
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                if w <= 0.05:
                    conn.execute("DELETE FROM portfolio_positions WHERE code=?", (c_norm,))
                else:
                    conn.execute(
                        """
                        INSERT INTO portfolio_positions (
                            code, name, market, weight_pct, entry_date, entry_price,
                            strategy_id, event_type, planned_exit_date, stage_tag, notes, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(code) DO UPDATE SET
                            name=excluded.name,
                            market=excluded.market,
                            weight_pct=excluded.weight_pct,
                            entry_price=CASE WHEN excluded.entry_price > 0 THEN excluded.entry_price ELSE portfolio_positions.entry_price END,
                            strategy_id=excluded.strategy_id,
                            event_type=excluded.event_type,
                            planned_exit_date=excluded.planned_exit_date,
                            stage_tag=excluded.stage_tag,
                            notes=excluded.notes,
                            updated_at=excluded.updated_at
                        """,
                        (
                            c_norm,
                            name or c_norm,
                            m_norm,
                            w,
                            ed,
                            float(entry_price or 0.0),
                            strategy_id,
                            event_type,
                            planned_exit_date,
                            stage_tag,
                            notes,
                            now_iso,
                        ),
                    )
                conn.commit()
            finally:
                conn.close()
        return self.get_portfolio_state()

    def record_hk_sell_lock(
        self,
        source_code: str,
        source_name: str,
        amount_pct: float,
        sell_date: str,
    ) -> Dict[str, Any]:
        """Records HK Stock Connect T+2 settlement lock (proceeds cannot buy A-shares until T+2)."""
        c_norm, _ = _norm_order_code(source_code, "HK_CONNECT")
        sell_iso = sell_date[:10]
        unlock_iso = self.hub.shift_trading_days(sell_iso, 2)
        lid = f"hklock_{c_norm}_{uuid.uuid4().hex[:6]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO portfolio_cash_locks (
                        lock_id, source_code, source_name, market, amount_pct,
                        sell_date, ashare_unlock_date, created_at
                    ) VALUES (?, ?, ?, 'HK_CONNECT', ?, ?, ?, ?)
                    """,
                    (lid, c_norm, source_name or c_norm, round(float(amount_pct), 2), sell_iso, unlock_iso, now_iso),
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "lock_id": lid,
            "source_code": c_norm,
            "amount_pct": round(float(amount_pct), 2),
            "sell_date": sell_iso,
            "ashare_unlock_date": unlock_iso,
        }

    def remove_position(self, code: str, sell_date: Optional[str] = None) -> Dict[str, Any]:
        c_raw = str(code).strip().upper()
        c_norm, _ = _norm_order_code(c_raw, "HK_CONNECT" if c_raw.endswith(".HK") else "A_SHARE")
        sd = (sell_date or self.hub.resolve_action_trading_context()["target_action_date"])[:10]
        removed_hk: Optional[Dict[str, Any]] = None
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                row = conn.execute("SELECT * FROM portfolio_positions WHERE code=?", (c_norm,)).fetchone()
                if row:
                    r_dict = dict(row)
                    conn.execute("DELETE FROM portfolio_positions WHERE code=?", (c_norm,))
                    conn.commit()
                    if r_dict.get("market") == "HK_CONNECT" and float(r_dict.get("weight_pct", 0.0)) > 0.05:
                        removed_hk = r_dict
            finally:
                conn.close()
        if removed_hk:
            self.record_hk_sell_lock(
                source_code=str(removed_hk["code"]),
                source_name=str(removed_hk["name"]),
                amount_pct=float(removed_hk["weight_pct"]),
                sell_date=sd,
            )
        return self.get_portfolio_state(sd)

    def reset_portfolio(self, clear_autopilot_history: bool = False) -> Dict[str, Any]:
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute("DELETE FROM portfolio_positions")
                conn.execute("DELETE FROM portfolio_cash_locks")
                if clear_autopilot_history:
                    conn.execute("DELETE FROM autopilot_trades")
                    conn.execute("DELETE FROM autopilot_nav_daily")
                    conn.execute("DELETE FROM autopilot_pending_orders")
                    conn.execute("DELETE FROM strategy_track_positions")
                    conn.execute("DELETE FROM strategy_track_trades")
                    conn.execute("DELETE FROM strategy_track_nav_daily")
                conn.commit()
            finally:
                conn.close()
        self._reconciled_nav_sig = None
        return self.get_portfolio_state()

    def _consume_hk_locks(self, amount_pct: float) -> None:
        rem = float(amount_pct)
        if rem <= 0:
            return
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                rows = conn.execute("SELECT lock_id, amount_pct FROM portfolio_cash_locks ORDER BY ashare_unlock_date ASC").fetchall()
                for r in rows:
                    if rem <= 0.01:
                        break
                    amt = float(r["amount_pct"])
                    if amt <= rem + 0.01:
                        conn.execute("DELETE FROM portfolio_cash_locks WHERE lock_id=?", (r["lock_id"],))
                        rem -= amt
                    else:
                        conn.execute(
                            "UPDATE portfolio_cash_locks SET amount_pct=? WHERE lock_id=?",
                            (round(amt - rem, 2), r["lock_id"]),
                        )
                        rem = 0.0
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _estimate_fee_bps(action: str, market: str, code: str) -> float:
        is_etf = market == "A_SHARE" and str(code).startswith(("51", "56", "58", "15"))
        if market == "HK_CONNECT":
            return 45.0  # Realistic HK Connect per-side friction: ~11.3bp stamp/levy/HKSCC + 18.7bp CSDC FX spread + 15bp comm/slip (~90bp RT)
        if is_etf:
            return 3.0   # Zero stamp duty, 1bp comm + 2bp slippage
        # A-share individual equity: 1bp comm + 4bp slip buy; + 5bp stamp duty on sell
        return 5.0 if action == "BUY" else 10.0

    def _resolve_settled_benchmark_close(
        self,
        index_code: str,
        target_date: str,
        cal_date: str,
        fallback_px: float,
    ) -> float:
        """
        Resolves the exact official closing level for `index_code` on `target_date` (`YYYY-MM-DD`).
        CRITICAL INVARIANT: Never returns today's intraday `price` as yesterday's (`target_date < cal_date`) close!
        """
        td = target_date[:10]
        try:
            cmap = self.hub.get_index_close_map(index_code, [td])
            if td in cmap and float(cmap[td]) > 0:
                return round(float(cmap[td]), 4)
        except Exception:
            pass

        idx_q = self.hub.get_live_quotes([index_code], is_index=True).get(index_code) or {}
        parsed = self.hub.parse_quote_datetime_bj(idx_q)
        if parsed is not None:
            q_date, q_hhmm = parsed
            q_px = float(idx_q.get("price") or 0.0)
            q_prev = float(idx_q.get("last_close") or 0.0)
            if q_date == td and q_hhmm >= 1500 and q_px > 0:
                return round(q_px, 4)
            if q_date > td and self.hub.get_prev_trading_day(q_date, include_self=False) == td and q_prev > 0:
                return round(q_prev, 4)
        else:
            # Quote has no timestamp (e.g. unit test mock): use `last_close` when target_date is prior day!
            if td < cal_date[:10]:
                px = float(idx_q.get("last_close") or idx_q.get("price") or 0.0)
            else:
                px = float(idx_q.get("price") or idx_q.get("last_close") or 0.0)
            if px > 0:
                return round(px, 4)

        return round(float(fallback_px), 4)

    def _reconcile_nav_benchmarks(self, nav_rows: List[Dict[str, Any]], force: bool = False) -> List[Dict[str, Any]]:
        """
        Audits and reconciles historical settled `autopilot_nav_daily` benchmark series (`000300` CSI 300
        and `000001` SSE Composite) against official exchange daily closes so:
          1. Corrupted intraday baseline levels (e.g. saving Day T intraday price as Day T-1 close) are
             automatically repaired;
          2. Newly added benchmark columns (`sh_index_close`, `sh_index_nav`, `sh_index_ret_pct`, `excess_sh_nav`)
             are cleanly backfilled across all settled days;
          3. Portfolio NAV (`nav`), portfolio returns (`daily_ret_pct`), and trades are NEVER altered.
        """
        if not nav_rows:
            return nav_rows

        dates = [str(r["trade_date"])[:10] for r in nav_rows]
        has_all_sh = all(float(r.get("sh_index_close") or 0.0) > 0 for r in nav_rows)
        sig = (dates[0], dates[-1], len(dates), has_all_sh, round(float(nav_rows[0].get("hs300_close") or 0.0), 2))
        if (not force) and self._reconciled_nav_sig == sig:
            return nav_rows

        hs_map = self.hub.get_index_close_map("000300", dates)
        sh_map = self.hub.get_index_close_map("000001", dates)

        # Ensure every row has baseline close values (preferring authoritative exchange closes)
        updated_rows: List[Dict[str, Any]] = []
        changed = False
        prev_hs_px = 0.0
        prev_sh_px = 0.0
        hs_nav = 1.0
        sh_nav = 1.0

        for idx, raw in enumerate(nav_rows):
            r = dict(raw)
            d = str(r["trade_date"])[:10]
            stored_hs = float(r.get("hs300_close") or 0.0)
            stored_sh = float(r.get("sh_index_close") or 0.0)

            auth_hs = float(hs_map.get(d) or 0.0)
            auth_sh = float(sh_map.get(d) or 0.0)

            use_hs = auth_hs if auth_hs > 0 else stored_hs
            use_sh = auth_sh if auth_sh > 0 else stored_sh

            if idx == 0:
                hs_ret = 0.0
                sh_ret = 0.0
                hs_nav = 1.0
                sh_nav = 1.0
            else:
                hs_ret = (use_hs / prev_hs_px - 1.0) if (prev_hs_px > 0 and use_hs > 0) else 0.0
                sh_ret = (use_sh / prev_sh_px - 1.0) if (prev_sh_px > 0 and use_sh > 0) else 0.0
                hs_nav = hs_nav * (1.0 + hs_ret)
                sh_nav = sh_nav * (1.0 + sh_ret)

            prev_hs_px = use_hs if use_hs > 0 else prev_hs_px
            prev_sh_px = use_sh if use_sh > 0 else prev_sh_px

            port_nav = float(r.get("nav") or 1.0)
            ex_hs = port_nav / max(hs_nav, 1e-6)
            ex_sh = port_nav / max(sh_nav, 1e-6)

            new_hs_close = round(use_hs, 4)
            new_sh_close = round(use_sh, 4)
            new_hs_nav = round(hs_nav, 6)
            new_sh_nav = round(sh_nav, 6)
            new_ex_hs = round(ex_hs, 6)
            new_ex_sh = round(ex_sh, 6)
            new_hs_ret = round(hs_ret * 100.0, 3)
            new_sh_ret = round(sh_ret * 100.0, 3)

            def _differs(a: Any, b: float, tol: float = 1e-4) -> bool:
                try:
                    return abs(float(a) - float(b)) > tol
                except Exception:
                    return True

            if (
                _differs(r.get("hs300_close"), new_hs_close, 1e-2)
                or _differs(r.get("hs300_nav"), new_hs_nav, 5e-5)
                or _differs(r.get("excess_nav"), new_ex_hs, 5e-5)
                or _differs(r.get("hs300_ret_pct"), new_hs_ret, 5e-3)
                or _differs(r.get("sh_index_close"), new_sh_close, 1e-2)
                or _differs(r.get("sh_index_nav"), new_sh_nav, 5e-5)
                or _differs(r.get("excess_sh_nav"), new_ex_sh, 5e-5)
                or _differs(r.get("sh_index_ret_pct"), new_sh_ret, 5e-3)
            ):
                changed = True
                r["hs300_close"] = new_hs_close
                r["hs300_nav"] = new_hs_nav
                r["excess_nav"] = new_ex_hs
                r["hs300_ret_pct"] = new_hs_ret
                r["sh_index_close"] = new_sh_close
                r["sh_index_nav"] = new_sh_nav
                r["excess_sh_nav"] = new_ex_sh
                r["sh_index_ret_pct"] = new_sh_ret

            updated_rows.append(r)

        if changed:
            now_iso = datetime.now(timezone.utc).isoformat()
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    for r in updated_rows:
                        conn.execute(
                            """
                            UPDATE autopilot_nav_daily
                            SET hs300_nav=?, excess_nav=?, hs300_ret_pct=?, hs300_close=?,
                                sh_index_nav=?, sh_index_ret_pct=?, sh_index_close=?, excess_sh_nav=?,
                                updated_at=?
                            WHERE trade_date=?
                            """,
                            (
                                r["hs300_nav"],
                                r["excess_nav"],
                                r["hs300_ret_pct"],
                                r["hs300_close"],
                                r["sh_index_nav"],
                                r["sh_index_ret_pct"],
                                r["sh_index_close"],
                                r["excess_sh_nav"],
                                now_iso,
                                r["trade_date"],
                            ),
                        )
                    conn.commit()
                finally:
                    conn.close()

        has_all_sh_after = all(float(r.get("sh_index_close") or 0.0) > 0 for r in updated_rows)
        self._reconciled_nav_sig = (
            dates[0],
            dates[-1],
            len(dates),
            has_all_sh_after,
            round(float(updated_rows[0].get("hs300_close") or 0.0), 2),
        )
        return updated_rows

    def _ensure_inception_baseline(self, base_date: str, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """Seeds the Day-0 inception NAV=1.0000 baseline once using exact closing levels for `base_date`."""
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                row = conn.execute("SELECT * FROM autopilot_nav_daily ORDER BY trade_date DESC LIMIT 1").fetchone()
                if row:
                    return dict(row)
            finally:
                conn.close()

        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        cal_iso = str(t_ctx["calendar_date"])
        hs300_px = self._resolve_settled_benchmark_close("000300", base_date[:10], cal_iso, fallback_px=3984.84)
        sh_px = self._resolve_settled_benchmark_close("000001", base_date[:10], cal_iso, fallback_px=3577.62)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO autopilot_nav_daily (
                        trade_date, nav, hs300_nav, excess_nav, daily_ret_pct, hs300_ret_pct,
                        invested_pct, ashare_cash_pct, hk_t2_locked_cash_pct, hs300_close,
                        sh_index_nav, sh_index_ret_pct, sh_index_close, excess_sh_nav,
                        trades_count, positions_json, updated_at
                    ) VALUES (?, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 100.0, 0.0, ?, 1.0, 0.0, ?, 1.0, 0, '[]', ?)
                    """,
                    (base_date[:10], round(hs300_px, 4), round(sh_px, 4), now_iso),
                )
                conn.commit()
                row = conn.execute("SELECT * FROM autopilot_nav_daily ORDER BY trade_date DESC LIMIT 1").fetchone()
                self._reconciled_nav_sig = None
                return dict(row) if row else {}
            finally:
                conn.close()

    @staticmethod
    def _pick_exec_price(
        quote: Optional[Dict[str, Any]],
        fallback_px: float,
        action: str,
        timing: str = "",
        mode: str = "open",
    ) -> float:
        """
        Selects realistic execution price without closing-price look-ahead / Day-1 PnL masking:
          - `mode == 'open'` (default for automated next-day order settlement):
              * BUY orders fill at today's official OPEN price (`open`), so Day-1 intraday movement
                (`open -> close`) is honestly booked into NAV and holding cost basis.
              * SELL orders fill at OPEN unless `timing` explicitly specifies closing-bell harvest
                (`尾盘` / `14:55` / `收盘前`), in which case they fill at CLOSE (`price`).
          - `mode == 'live'`: uses live/latest price (`price`).
        """
        q = quote or {}
        open_px = float(q.get("open") or 0.0)
        close_px = float(q.get("price") or q.get("last_close") or 0.0)
        if mode == "open":
            if action == "SELL" and any(k in str(timing or "") for k in ("尾盘", "14:55", "收盘前")):
                px = close_px or open_px or float(fallback_px or 0.0)
            else:
                px = open_px or close_px or float(fallback_px or 0.0)
        else:
            px = close_px or open_px or float(fallback_px or 0.0)
        return round(float(px), 4)

    def save_pending_order_sheet(self, order_sheet: Dict[str, Any], track_id: str = "master") -> None:
        action_iso = str(order_sheet.get("target_action_date") or "")[:10]
        if len(action_iso) != 10:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO autopilot_pending_orders (action_date, track_id, sheet_json, frozen_at) VALUES (?, ?, ?, ?)",
                    (action_iso, track_id, json.dumps(order_sheet, ensure_ascii=False), now_iso),
                )
                conn.commit()
            finally:
                conn.close()

    def load_pending_order_sheet(self, action_date: str, track_id: str = "master") -> Optional[Dict[str, Any]]:
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                row = conn.execute(
                    "SELECT sheet_json FROM autopilot_pending_orders WHERE action_date=? AND track_id=?",
                    (action_date[:10], track_id),
                ).fetchone()
                if row and row["sheet_json"]:
                    return json.loads(row["sheet_json"])
            except Exception:
                pass
            finally:
                conn.close()
        return None

    def reconcile_live_positions_drift(self) -> Dict[str, Any]:
        """Normalizes master `portfolio_positions` weights by mark-to-market drift so sum(weights) <= 100.0% (#07)."""
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                rows = [dict(r) for r in conn.execute("SELECT * FROM portfolio_positions WHERE weight_pct > 0.05").fetchall()]
            finally:
                conn.close()
        if not rows:
            return {"status": "EMPTY", "total_before": 0.0, "total_after": 0.0}
        tot_before = sum(float(r["weight_pct"]) for r in rows)
        if tot_before <= 100.0:
            return {"status": "OK", "total_before": round(tot_before, 2), "total_after": round(tot_before, 2)}
        scale = 100.0 / tot_before
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                for r in rows:
                    nw = round(float(r["weight_pct"]) * scale, 2)
                    conn.execute("UPDATE portfolio_positions SET weight_pct=? WHERE code=?", (nw, r["code"]))
                conn.commit()
            finally:
                conn.close()
        return {"status": "NORMALIZED", "total_before": round(tot_before, 2), "total_after": 100.0}

    @staticmethod
    def _is_trade_blocked_at_open(quote: Optional[Dict[str, Any]], action: str, market: str, code: str) -> Tuple[bool, Optional[float]]:
        """
        Checks A-share limit-up/limit-down & suspension at open (#07):
          - Buy: if open is locked limit-up and intraday low stays locked limit-up -> blocked (skip buy);
            if it opened limit-up but broke open intraday (`low < lim_up`), fills at limit-up price!
          - Sell: if suspended or locked limit-down all day (`high <= lim_dn`) -> deferred to next trading day!
        Returns `(is_blocked, override_fill_price)`.
        """
        if not quote or market == "HK_CONNECT":
            return False, None
        op = float(quote.get("open") or 0.0)
        hi = float(quote.get("high") or 0.0)
        lo = float(quote.get("low") or 0.0)
        pc = float(quote.get("last_close") or 0.0)
        vol = float(quote.get("volume_shares") or quote.get("volume") or 1.0)
        if vol <= 0:
            return True, None
        if pc <= 0 or op <= 0:
            return False, None
        lim = 0.196 if str(code)[:6].startswith(("688", "689", "300", "301")) else 0.0975
        if action == "BUY" and (op / pc - 1.0) >= lim:
            lim_px = round(pc * (1.0 + lim + 0.002), 2)
            if lo > 0 and lo < lim_px - 0.02:
                return False, lim_px
            return True, None
        if action == "SELL" and (op / pc - 1.0) <= -lim:
            lim_dn_px = round(pc * (1.0 - lim - 0.002), 2)
            if hi > 0 and hi > lim_dn_px + 0.02:
                return False, lim_dn_px
            return True, None
        return False, None

    def apply_order_sheet(
        self,
        order_sheet: Dict[str, Any],
        log_trades: bool = True,
        exec_price_mode: str = "open",
    ) -> Dict[str, Any]:
        """Commits an order sheet into `portfolio_positions`, `portfolio_cash_locks`, and `autopilot_trades`."""
        trade_date = str(order_sheet.get("target_action_date") or self.hub.resolve_action_trading_context()["target_action_date"])[:10]
        state = self.get_portfolio_state(trade_date)
        cur_by_code = {str(p["code"]): dict(p) for p in state["positions"]}
        now_iso = datetime.now(timezone.utc).isoformat()
        trade_records: List[Tuple[Any, ...]] = []
        executed_sells: List[Dict[str, Any]] = []
        executed_buys: List[Dict[str, Any]] = []

        # Pull latest prices for execution accuracy
        exec_codes = list(
            dict.fromkeys(
                [str(s["code"]) for s in (order_sheet.get("sell_orders") or [])]
                + [str(b["code"]) for b in (order_sheet.get("buy_orders") or [])]
            )
        )
        live_q = self.hub.get_live_quotes(exec_codes) if exec_codes else {}

        # 1. Execute SELL orders first
        for so in order_sheet.get("sell_orders") or []:
            c_norm, m_norm = _norm_order_code(so["code"], so.get("market", "A_SHARE"))
            sell_w = float(so.get("sell_weight_pct") or 0.0)
            existing = cur_by_code.get(c_norm)
            if not existing:
                continue
            q_rec = live_q.get(c_norm) or live_q.get(so["code"]) or {}
            blocked_s, ovr_s = self._is_trade_blocked_at_open(q_rec, "SELL", m_norm, c_norm) if exec_price_mode == "open" else (False, None)
            if blocked_s:
                continue
            rem_w = round(max(0.0, float(existing["weight_pct"]) - sell_w), 2)
            actual_sold = round(float(existing["weight_pct"]) - rem_w, 2)
            if rem_w <= 0.5:
                actual_sold = float(existing["weight_pct"])
                rem_w = 0.0
            q_px = ovr_s if ovr_s else self._pick_exec_price(
                q_rec,
                fallback_px=float(so.get("current_price") or existing.get("entry_price") or 0.0),
                action="SELL",
                timing=str(so.get("timing") or ""),
                mode=exec_price_mode,
            )
            epx = float(existing.get("entry_price") or q_px)
            buy_fee_bps = self._estimate_fee_bps("BUY", m_norm, c_norm)
            fee_bps = self._estimate_fee_bps("SELL", m_norm, c_norm)
            pnl_pct = round(((q_px / epx - 1.0) * 100.0 - (buy_fee_bps + fee_bps) / 100.0), 2) if (epx > 0 and q_px > 0) else 0.0

            self.upsert_position(
                code=c_norm,
                name=str(existing["name"]),
                weight_pct=rem_w,
                market=m_norm,
                entry_date=str(existing["entry_date"]),
                entry_price=epx,
                strategy_id=str(existing["strategy_id"]),
                event_type=str(existing.get("event_type") or ""),
                planned_exit_date=str(existing.get("planned_exit_date") or ""),
                stage_tag=str(existing.get("stage_tag") or ""),
                notes=str(existing.get("notes") or ""),
            )
            unlock_d = trade_date
            if m_norm == "HK_CONNECT" and actual_sold > 0.05:
                lk = self.record_hk_sell_lock(
                    source_code=c_norm,
                    source_name=str(existing["name"]),
                    amount_pct=actual_sold,
                    sell_date=trade_date,
                )
                unlock_d = lk["ashare_unlock_date"]
            if actual_sold > 0.05:
                executed_sells.append(
                    {
                        "code": c_norm,
                        "market": m_norm,
                        "weight_pct": round(actual_sold, 2),
                        "exec_price": round(q_px, 4),
                        "fee_bps": fee_bps,
                    }
                )
            if log_trades and actual_sold > 0.05:
                trade_records.append(
                    (
                        f"tr_{trade_date.replace('-', '')}_{c_norm}_S_{uuid.uuid4().hex[:5]}",
                        trade_date,
                        "SELL",
                        c_norm,
                        str(existing["name"]),
                        m_norm,
                        round(actual_sold, 2),
                        round(q_px, 4),
                        fee_bps,
                        pnl_pct,
                        str(order_sheet.get("regime_code") or ""),
                        str(so.get("reason") or ""),
                        unlock_d,
                        now_iso,
                    )
                )

        # 2. Execute BUY orders
        for bo in order_sheet.get("buy_orders") or []:
            c_norm, m_norm = _norm_order_code(bo["code"], bo.get("market", "A_SHARE"))
            buy_w = float(bo.get("buy_weight_pct") or bo.get("target_weight_pct") or 0.0)
            if buy_w <= 0.05:
                continue
            existing = cur_by_code.get(c_norm)
            q_rec = live_q.get(c_norm) or live_q.get(bo["code"]) or {}
            blocked_b, ovr_b = self._is_trade_blocked_at_open(q_rec, "BUY", m_norm, c_norm) if exec_price_mode == "open" else (False, None)
            if blocked_b:
                continue
            q_px = ovr_b if ovr_b else self._pick_exec_price(
                q_rec,
                fallback_px=float(bo.get("current_price") or 0.0),
                action="BUY",
                timing=str(bo.get("timing") or ""),
                mode=exec_price_mode,
            )
            old_w = float(existing["weight_pct"]) if existing else 0.0
            old_epx = float(existing.get("entry_price") or 0.0) if existing else 0.0
            new_w = round(min(100.0, old_w + buy_w), 2)
            blended_epx = (
                round((old_w * old_epx + buy_w * q_px) / max(old_w + buy_w, 1e-6), 4)
                if (old_w > 0.05 and old_epx > 0 and q_px > 0)
                else q_px
            )
            fee_bps = self._estimate_fee_bps("BUY", m_norm, c_norm)
            if m_norm == "HK_CONNECT":
                self._consume_hk_locks(buy_w)
            self.upsert_position(
                code=c_norm,
                name=str(bo.get("name") or c_norm),
                weight_pct=new_w,
                market=m_norm,
                entry_date=str(existing["entry_date"]) if (existing and old_w > 0.05) else trade_date,
                entry_price=blended_epx,
                strategy_id=str(bo.get("strategy_id") or "csi_index_rebalance"),
                event_type=str(bo.get("event_type") or ""),
                planned_exit_date=str(bo.get("planned_exit_date") or ""),
                stage_tag=str(bo.get("stage_tag") or order_sheet.get("regime_code") or ""),
                notes=str(bo.get("reason") or ""),
            )
            executed_buys.append(
                {
                    "code": c_norm,
                    "market": m_norm,
                    "weight_pct": round(buy_w, 2),
                    "exec_price": round(q_px, 4),
                    "fee_bps": fee_bps,
                }
            )
            if log_trades:
                trade_records.append(
                    (
                        f"tr_{trade_date.replace('-', '')}_{c_norm}_B_{uuid.uuid4().hex[:5]}",
                        trade_date,
                        "BUY",
                        c_norm,
                        str(bo.get("name") or c_norm),
                        m_norm,
                        round(buy_w, 2),
                        round(q_px, 4),
                        fee_bps,
                        None,
                        str(order_sheet.get("regime_code") or ""),
                        str(bo.get("reason") or ""),
                        "",
                        now_iso,
                    )
                )

        if log_trades and trade_records:
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO autopilot_trades (
                            trade_id, trade_date, action, code, name, market, weight_pct,
                            exec_price, fee_bps, realized_pnl_pct, regime_code, reason,
                            ashare_unlock_date, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        trade_records,
                    )
                    conn.commit()
                finally:
                    conn.close()

        out_state = self.get_portfolio_state(trade_date)
        out_state["executed_sells"] = executed_sells
        out_state["executed_buys"] = executed_buys
        return out_state

    def settle_completed_trading_day(
        self,
        recommendations: List[Dict[str, Any]],
        now_utc: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Automatic post-close daily settlement (runs strictly AFTER 15:00 BJ close on open trading days,
        idempotent per `trade_date`):
          1. Ensures Day-0 inception baseline exists (`NAV = 1.0000`).
          2. If today is an open trading day AND time >= 15:00 BJ AND today is NOT yet in `autopilot_nav_daily`:
             - Generates & executes today's official BUY/SELL order sheet at realistic OPEN prices
               (or CLOSE only for explicit closing-bell harvest sells) with realistic fees & HK T+2 lock.
             - Honestly marks ALL return slices for day T:
                 * Sold slice of prior holdings: `prev_close -> sell_exec_price`
                 * Retained slice of prior holdings: `prev_close -> today_close`
                 * Newly bought slice on day T: `buy_open_price -> today_close`
             - Deducts transaction costs and writes today's row into `autopilot_nav_daily` alongside
               exact official CSI 300 & SSE Composite closing returns!
        """
        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        cal_iso = str(t_ctx["calendar_date"])
        last_done_iso = str(t_ctx["last_completed_trading_day"])

        # Seed Day-0 baseline anchored to last completed trading day (e.g. 2026-11-19 -> NAV=1.0000, 100% cash)
        latest_nav = self._ensure_inception_baseline(last_done_iso, now_utc=now_utc)
        if not latest_nav:
            return None
        last_nav_date = str(latest_nav["trade_date"])[:10]

        # Only settle when an open trading day has CLOSED (`POST_CLOSE_NEXT_DAY` means cal_iso is open & >= 15:00 BJ)
        # and cal_iso is strictly newer than last_nav_date!
        if t_ctx["target_mode"] != "POST_CLOSE_NEXT_DAY" or cal_iso <= last_nav_date:
            return None

        # Ensure prior settled benchmark closes (CSI 300 & SSE Composite) are reconciled before computing daily returns
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                hist_rows = [dict(r) for r in conn.execute("SELECT * FROM autopilot_nav_daily ORDER BY trade_date ASC").fetchall()]
            finally:
                conn.close()
        hist_rows = self._reconcile_nav_benchmarks(hist_rows)
        if hist_rows:
            latest_nav = hist_rows[-1]

        # 1. Snapshot pre-trade holdings & resolve official closing levels for CSI 300 and SSE Composite
        pre_state = self.get_portfolio_state(cal_iso)
        pre_positions = list(pre_state["positions"])
        prev_hs300 = float(latest_nav.get("hs300_close") or 3984.84)
        prev_sh = float(latest_nav.get("sh_index_close") or 3577.62)
        hs300_px = self._resolve_settled_benchmark_close("000300", cal_iso, cal_iso, fallback_px=prev_hs300)
        sh_px = self._resolve_settled_benchmark_close("000001", cal_iso, cal_iso, fallback_px=prev_sh)
        hs300_ret = (hs300_px / prev_hs300 - 1.0) if (prev_hs300 > 0 and hs300_px > 0) else 0.0
        sh_ret = (sh_px / prev_sh - 1.0) if (prev_sh > 0 and sh_px > 0) else 0.0

        # Previous position prices snapshot from last nav row (for exact day-over-day close return)
        prev_px_map: Dict[str, float] = {}
        try:
            for item in json.loads(latest_nav.get("positions_json") or "[]"):
                if item.get("code") and float(item.get("close_price") or 0) > 0:
                    prev_px_map[str(item["code"])] = float(item["close_price"])
        except Exception:
            pass

        # 2. Load pre-open frozen order sheet if present, else generate & freeze at open
        day_sheet = self.load_pending_order_sheet(cal_iso, track_id="master")
        if day_sheet is None:
            dt_1430_utc = datetime.strptime(cal_iso, "%Y-%m-%d").replace(hour=14, minute=30, tzinfo=SHANGHAI_TZ).astimezone(timezone.utc)
            day_sheet = self.build_daily_order_sheet(recommendations, now_utc=dt_1430_utc, auto_settle=False)
            self.save_pending_order_sheet(day_sheet, track_id="master")

        executed_sells: List[Dict[str, Any]] = []
        executed_buys: List[Dict[str, Any]] = []
        n_trades = len(day_sheet.get("sell_orders") or []) + len(day_sheet.get("buy_orders") or [])
        if n_trades > 0:
            exec_res = self.apply_order_sheet(day_sheet, log_trades=True, exec_price_mode="open")
            executed_sells = list(exec_res.get("executed_sells") or [])
            executed_buys = list(exec_res.get("executed_buys") or [])

        post_state = self.get_portfolio_state(cal_iso)
        all_codes = list(
            dict.fromkeys(
                [str(p["code"]) for p in pre_positions]
                + [str(p["code"]) for p in post_state["positions"]]
                + [str(x["code"]) for x in executed_sells]
                + [str(x["code"]) for x in executed_buys]
            )
        )
        close_quotes = self.hub.get_live_quotes(all_codes) if all_codes else {}

        # 3. Exact 3-slice mark-to-market return for day `cal_iso`
        sold_by_code: Dict[str, Dict[str, Any]] = {}
        for sf in executed_sells:
            c = str(sf["code"])
            sold_by_code[c] = sf
        bought_by_code: Dict[str, Dict[str, Any]] = {str(bf["code"]): bf for bf in executed_buys}

        gross_port_ret = 0.0
        stock_day_mult: Dict[str, float] = {}
        for p in pre_positions:
            c = str(p["code"])
            w_pre = float(p["weight_pct"])
            q = close_quotes.get(c) or {}
            cur_close = float(q.get("price") or q.get("last_close") or p.get("entry_price") or 0.0)
            ref_prev = prev_px_map.get(c) or float(q.get("last_close") or p.get("entry_price") or cur_close)
            sf = sold_by_code.get(c)
            w_sold = min(w_pre, float(sf["weight_pct"])) if sf else 0.0
            w_keep = max(0.0, w_pre - w_sold)
            if w_sold > 0.05 and ref_prev > 0 and sf and float(sf["exec_price"]) > 0:
                gross_port_ret += (w_sold / 100.0) * (float(sf["exec_price"]) / ref_prev - 1.0)
            if w_keep > 0.05 and ref_prev > 0 and cur_close > 0:
                d_ret_k = cur_close / ref_prev - 1.0
                gross_port_ret += (w_keep / 100.0) * d_ret_k
                stock_day_mult[c] = 1.0 + d_ret_k

        # Newly bought shares on `cal_iso`: honestly book `buy_open_price -> today_close` intraday PnL!
        for bf in executed_buys:
            c = str(bf["code"])
            w_buy = float(bf["weight_pct"])
            buy_px = float(bf["exec_price"])
            q = close_quotes.get(c) or {}
            cur_close = float(q.get("price") or q.get("last_close") or buy_px)
            if w_buy > 0.05 and buy_px > 0 and cur_close > 0:
                b_ret = cur_close / buy_px - 1.0
                gross_port_ret += (w_buy / 100.0) * b_ret
                if c not in stock_day_mult:
                    stock_day_mult[c] = 1.0 + b_ret

        fee_drag = 0.0
        for sf in executed_sells:
            fee_drag += (float(sf["weight_pct"]) / 100.0) * (float(sf["fee_bps"]) / 10000.0)
        for bf in executed_buys:
            fee_drag += (float(bf["weight_pct"]) / 100.0) * (float(bf["fee_bps"]) / 10000.0)

        net_port_ret = gross_port_ret - fee_drag
        # Apply true mark-to-market drifting weights to post_state positions (#07)
        if abs(net_port_ret) > 1e-6 or stock_day_mult:
            port_mult = max(0.2, 1.0 + net_port_ret)
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    for p in post_state["positions"]:
                        c = str(p["code"])
                        s_mult = stock_day_mult.get(c, 1.0)
                        drifted_w = round(max(0.1, min(100.0, float(p["weight_pct"]) * s_mult / port_mult)), 2)
                        p["weight_pct"] = drifted_w
                        conn.execute("UPDATE portfolio_positions SET weight_pct=? WHERE code=?", (drifted_w, c))
                    conn.commit()
                finally:
                    conn.close()
            self.reconcile_live_positions_drift()
            post_state = self.get_portfolio_state(cal_iso)

        pos_snap = []
        for p in post_state["positions"]:
            c = str(p["code"])
            cpx = float((close_quotes.get(c) or {}).get("price") or (close_quotes.get(c) or {}).get("last_close") or p.get("entry_price") or 0.0)
            pos_snap.append({"code": c, "name": p["name"], "weight_pct": p["weight_pct"], "close_price": round(cpx, 4)})
        new_nav = float(latest_nav["nav"]) * (1.0 + net_port_ret)
        new_hs300_nav = float(latest_nav["hs300_nav"]) * (1.0 + hs300_ret)
        new_sh_nav = float(latest_nav.get("sh_index_nav") or 1.0) * (1.0 + sh_ret)
        new_excess_nav = new_nav / max(new_hs300_nav, 1e-6)
        new_excess_sh_nav = new_nav / max(new_sh_nav, 1e-6)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO autopilot_nav_daily (
                        trade_date, nav, hs300_nav, excess_nav, daily_ret_pct, hs300_ret_pct,
                        invested_pct, ashare_cash_pct, hk_t2_locked_cash_pct, hs300_close,
                        sh_index_nav, sh_index_ret_pct, sh_index_close, excess_sh_nav,
                        trades_count, positions_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cal_iso,
                        round(new_nav, 6),
                        round(new_hs300_nav, 6),
                        round(new_excess_nav, 6),
                        round(net_port_ret * 100.0, 3),
                        round(hs300_ret * 100.0, 3),
                        post_state["invested_pct"],
                        post_state["ashare_available_cash_pct"],
                        post_state["hk_t2_locked_cash_pct"],
                        round(hs300_px, 4),
                        round(new_sh_nav, 6),
                        round(sh_ret * 100.0, 3),
                        round(sh_px, 4),
                        round(new_excess_sh_nav, 6),
                        n_trades,
                        json.dumps(pos_snap, ensure_ascii=False),
                        now_iso,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        self._reconciled_nav_sig = None
        # Also settle the two standalone strategy tracks (`index_rebalance` & `u3_all_weather`) atomically
        for extra_tid in ("index_rebalance", "u3_all_weather"):
            try:
                self.settle_strategy_track(extra_tid, recommendations=recommendations, now_utc=now_utc)
            except Exception:
                pass
        return {"settled_date": cal_iso, "nav": round(new_nav, 4), "trades_executed": n_trades}

    # ── Multi-Track Standalone Strategy Accounts (`index_rebalance` & `u3_all_weather`) ──
    def _get_u3_strategy(self):
        from carbon_quant.strategies.u3_midsmall_multifactor import get_u3_midsmall_strategy
        return get_u3_midsmall_strategy()

    def _load_cached_u3_dashboard(self) -> Optional[Dict[str, Any]]:
        """Fast non-blocking load of the latest cached U3 O6 dashboard JSON (<2ms, never triggers heavy compute)."""
        try:
            u3_st = self._get_u3_strategy()
            if u3_st.cache_path.exists():
                data = json.loads(u3_st.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and (data.get("holdings") or data.get("ranked_pool_35") or data.get("holdings_top25")):
                    return data
        except Exception:
            pass
        return None

    def _build_score_refresh_status(self, now_utc: Optional[datetime] = None, u3_dashboard: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sched = self.hub.get_score_refresh_schedule(now_utc=now_utc)
        idx_updated_bj = ""
        idx_reason = ""
        try:
            rm = self.hub.get_recommendation_cache("active_champion", "000300,000905", True, 28)
            if rm and rm.get("generated_at"):
                idx_updated_bj = datetime.fromisoformat(str(rm["generated_at"]).replace("Z", "+00:00")).astimezone(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M")
                idx_reason = str(rm.get("trigger_reason") or "")
        except Exception:
            pass

        u3_updated_bj = ""
        u3_mode = "EOD_SETTLED"
        u3_asof = ""
        try:
            dash = u3_dashboard
            if dash is None:
                u3_st = self._get_u3_strategy()
                if u3_st.cache_path.exists():
                    dash = json.loads(u3_st.cache_path.read_text(encoding="utf-8"))
            if isinstance(dash, dict):
                u3_asof = str(dash.get("as_of_date") or "")
                u3_mode = str(dash.get("score_mode") or "EOD_SETTLED")
                u3_updated_bj = str(dash.get("score_updated_at_bj") or "")
                if not u3_updated_bj and dash.get("generated_at_utc"):
                    u3_updated_bj = datetime.fromisoformat(str(dash["generated_at_utc"]).replace("Z", "+00:00")).astimezone(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass

        u3_mode_cn = {
            "INTRADAY_LIVE": "🟢 盘中实时价算分",
            "LIVE_CLOSE_PREVIEW": "🟡 收盘实时价预估",
            "EOD_SETTLED": "📘 官方收盘日线算分",
        }.get(u3_mode, u3_mode)
        return {
            **sched,
            "index_updated_at_bj": idx_updated_bj or "--",
            "index_trigger_reason": idx_reason,
            "u3_updated_at_bj": u3_updated_bj or "--",
            "u3_as_of_date": u3_asof or "--",
            "u3_score_mode": u3_mode,
            "u3_score_mode_label": u3_mode_cn,
        }

    def get_track_state(self, track_id: str) -> Dict[str, Any]:
        if track_id == "combined":
            return self.get_portfolio_state()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM strategy_track_positions WHERE track_id=? AND weight_pct > 0.05 ORDER BY weight_pct DESC, code ASC",
                    (track_id,),
                ).fetchall()
            finally:
                conn.close()
        positions = [dict(r) for r in rows]
        invested_pct = round(sum(float(p["weight_pct"]) for p in positions), 2)
        cash_pct = round(max(0.0, 100.0 - invested_pct), 2)
        return {
            "track_id": track_id,
            "positions": positions,
            "invested_pct": invested_pct,
            "total_cash_pct": cash_pct,
            "ashare_available_cash_pct": cash_pct,
            "hk_t2_locked_cash_pct": 0.0,
        }

    def _upsert_track_position(
        self,
        track_id: str,
        code: str,
        name: str,
        weight_pct: float,
        market: str = "A_SHARE",
        entry_date: str = "",
        entry_price: float = 0.0,
        strategy_id: str = "u3_midsmall_multifactor",
        event_type: str = "",
        planned_exit_date: str = "",
        stage_tag: str = "",
        notes: str = "",
    ) -> None:
        c_norm, m_norm = _norm_order_code(code, market)
        w = round(max(0.0, min(100.0, float(weight_pct))), 2)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                if w <= 0.05:
                    conn.execute("DELETE FROM strategy_track_positions WHERE track_id=? AND code=?", (track_id, c_norm))
                else:
                    conn.execute(
                        """
                        INSERT INTO strategy_track_positions (
                            track_id, code, name, market, weight_pct, entry_date, entry_price,
                            strategy_id, event_type, planned_exit_date, stage_tag, notes, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(track_id, code) DO UPDATE SET
                            name=excluded.name,
                            market=excluded.market,
                            weight_pct=excluded.weight_pct,
                            entry_price=CASE WHEN excluded.entry_price > 0 THEN excluded.entry_price ELSE strategy_track_positions.entry_price END,
                            strategy_id=excluded.strategy_id,
                            event_type=excluded.event_type,
                            planned_exit_date=excluded.planned_exit_date,
                            stage_tag=excluded.stage_tag,
                            notes=excluded.notes,
                            updated_at=excluded.updated_at
                        """,
                        (
                            track_id, c_norm, name or c_norm, m_norm, w, entry_date[:10],
                            float(entry_price or 0.0), strategy_id, event_type,
                            planned_exit_date, stage_tag, notes, now_iso,
                        ),
                    )
                conn.commit()
            finally:
                conn.close()

    def _ensure_track_baseline(self, track_id: str, base_date: str, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM strategy_track_nav_daily WHERE track_id=? ORDER BY trade_date DESC LIMIT 1",
                    (track_id,),
                ).fetchone()
                if row:
                    return dict(row)
            finally:
                conn.close()

        # Special clean mirror for `index_rebalance`: if `combined` has ONLY index-event trades/positions so far,
        # seed `index_rebalance` with the exact same settled CSI rebalance history so inception stays 100% aligned!
        if track_id == "index_rebalance":
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    comb_nav = [dict(r) for r in conn.execute("SELECT * FROM autopilot_nav_daily ORDER BY trade_date ASC").fetchall()]
                    comb_pos = [dict(r) for r in conn.execute("SELECT * FROM portfolio_positions").fetchall()]
                    comb_tr = [dict(r) for r in conn.execute("SELECT * FROM autopilot_trades ORDER BY trade_date ASC").fetchall()]
                    all_idx_only = bool(comb_nav) and all(str(p.get("strategy_id") or "") in INDEX_EVENT_STRATEGY_IDS for p in comb_pos) and all(
                        "CSI_" in str(t.get("regime_code") or "") or "HSTECH" in str(t.get("regime_code") or "") or not t.get("regime_code")
                        for t in comb_tr
                    )
                    if all_idx_only:
                        dates = [str(r["trade_date"])[:10] for r in comb_nav]
                        c1k_map = self.hub.get_index_close_map("000852", dates)
                        prev_1k = 0.0
                        nav_1k = 1.0
                        for idx_r, r in enumerate(comb_nav):
                            d = str(r["trade_date"])[:10]
                            px_1k = float(c1k_map.get(d) or prev_1k or 6000.0)
                            ret_1k = (px_1k / prev_1k - 1.0) if (idx_r > 0 and prev_1k > 0 and px_1k > 0) else 0.0
                            nav_1k = 1.0 if idx_r == 0 else nav_1k * (1.0 + ret_1k)
                            prev_1k = px_1k
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO strategy_track_nav_daily (
                                    track_id, trade_date, nav, hs300_nav, excess_nav, daily_ret_pct, hs300_ret_pct,
                                    invested_pct, ashare_cash_pct, hk_t2_locked_cash_pct, hs300_close,
                                    sh_index_nav, sh_index_ret_pct, sh_index_close, excess_sh_nav,
                                    csi1000_nav, csi1000_ret_pct, csi1000_close, excess_1000_nav,
                                    trades_count, positions_json, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    "index_rebalance", d, r["nav"], r["hs300_nav"], r["excess_nav"],
                                    r["daily_ret_pct"], r["hs300_ret_pct"], r["invested_pct"],
                                    r["ashare_cash_pct"], r["hk_t2_locked_cash_pct"], r["hs300_close"],
                                    r.get("sh_index_nav", 1.0), r.get("sh_index_ret_pct", 0.0),
                                    r.get("sh_index_close", 0.0), r.get("excess_sh_nav", 1.0),
                                    round(nav_1k, 6), round(ret_1k * 100.0, 3), round(px_1k, 4),
                                    round(float(r["nav"]) / max(nav_1k, 1e-6), 6),
                                    r.get("trades_count", 0), r.get("positions_json", "[]"), r["updated_at"],
                                ),
                            )
                        for p in comb_pos:
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO strategy_track_positions (
                                    track_id, code, name, market, weight_pct, entry_date, entry_price,
                                    strategy_id, event_type, planned_exit_date, stage_tag, notes, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    "index_rebalance", p["code"], p["name"], p["market"], p["weight_pct"],
                                    p["entry_date"], p["entry_price"], p["strategy_id"], p.get("event_type", ""),
                                    p.get("planned_exit_date", ""), p.get("stage_tag", ""), p.get("notes", ""), p["updated_at"],
                                ),
                            )
                        for t in comb_tr:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO strategy_track_trades (
                                    trade_id, track_id, trade_date, action, code, name, market, weight_pct,
                                    exec_price, fee_bps, realized_pnl_pct, regime_code, reason,
                                    ashare_unlock_date, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    f"idx_{t['trade_id']}", "index_rebalance", t["trade_date"], t["action"],
                                    t["code"], t["name"], t["market"], t["weight_pct"], t["exec_price"],
                                    t["fee_bps"], t.get("realized_pnl_pct"), t.get("regime_code", ""),
                                    t.get("reason", ""), t.get("ashare_unlock_date", ""), t["created_at"],
                                ),
                            )
                        conn.commit()
                        row = conn.execute(
                            "SELECT * FROM strategy_track_nav_daily WHERE track_id='index_rebalance' ORDER BY trade_date DESC LIMIT 1"
                        ).fetchone()
                        if row:
                            return dict(row)
                finally:
                    conn.close()

        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        cal_iso = str(t_ctx["calendar_date"])
        hs300_px = self._resolve_settled_benchmark_close("000300", base_date[:10], cal_iso, fallback_px=3984.84)
        sh_px = self._resolve_settled_benchmark_close("000001", base_date[:10], cal_iso, fallback_px=3577.62)
        c1k_px = self._resolve_settled_benchmark_close("000852", base_date[:10], cal_iso, fallback_px=6052.82)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO strategy_track_nav_daily (
                        track_id, trade_date, nav, hs300_nav, excess_nav, daily_ret_pct, hs300_ret_pct,
                        invested_pct, ashare_cash_pct, hk_t2_locked_cash_pct, hs300_close,
                        sh_index_nav, sh_index_ret_pct, sh_index_close, excess_sh_nav,
                        csi1000_nav, csi1000_ret_pct, csi1000_close, excess_1000_nav,
                        trades_count, positions_json, updated_at
                    ) VALUES (?, ?, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 100.0, 0.0, ?, 1.0, 0.0, ?, 1.0, 1.0, 0.0, ?, 1.0, 0, '[]', ?)
                    """,
                    (track_id, base_date[:10], round(hs300_px, 4), round(sh_px, 4), round(c1k_px, 4), now_iso),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM strategy_track_nav_daily WHERE track_id=? ORDER BY trade_date DESC LIMIT 1",
                    (track_id,),
                ).fetchone()
                return dict(row) if row else {}
            finally:
                conn.close()

    def _build_u3_track_orders(
        self,
        held_positions: List[Dict[str, Any]],
        u3_dashboard: Dict[str, Any],
        action_iso: str,
        live_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        top_n: int = 5,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """Generates exact SELL & BUY order lists for the standalone `u3_all_weather` O6 track."""
        u3_strat = self._get_u3_strategy()
        rot = u3_strat.evaluate_daily_rotation(
            held_positions=held_positions,
            dashboard=u3_dashboard,
            action_date=action_iso,
            top_n=top_n,
            live_quotes=live_quotes,
        )
        exit_10d = self.hub.shift_trading_days(action_iso, 10)
        sells: List[Dict[str, Any]] = []
        buys: List[Dict[str, Any]] = []
        for sw in rot.get("sell_swaps") or []:
            sells.append(
                {
                    "code": sw["code"],
                    "name": sw["name"],
                    "market": "A_SHARE",
                    "sell_weight_pct": float(sw["weight_pct"]),
                    "current_price": float(sw.get("live_price") or sw.get("entry_price") or 0.0),
                    "timing": "次日早盘开盘卖出换仓",
                    "reason": sw.get("advice") or sw.get("status_badge") or "每日评分宽缓冲换弱留强",
                }
            )
        for bf in rot.get("buy_fills") or []:
            buys.append(
                {
                    "code": bf["code"],
                    "name": bf["name"],
                    "market": "A_SHARE",
                    "buy_weight_pct": float(bf["target_weight_pct"]),
                    "target_weight_pct": float(bf["target_weight_pct"]),
                    "current_price": float(bf.get("close") or 0.0),
                    "strategy_id": "u3_midsmall_multifactor",
                    "event_type": "U3_O6_DAILY_ROTATION",
                    "stage_tag": "U3_ALL_WEATHER",
                    "timing": "09:31–09:45 开盘限价买入",
                    "planned_exit_date": exit_10d,
                    "reason": f"O6全天候精选(排#{bf['rank']}·{bf['score_100']:.1f}分)：{bf.get('plain_reason','')}",
                }
            )
        return sells, buys, rot

    def _load_official_confirmed_sets(self, cycle_id: str) -> Tuple[set[str], set[str], set[str], set[str]]:
        """Returns (off_300_adds, off_500_fresh_adds, off_1000_pure_adds, off_confirmed_all) from official lists."""
        try:
            evs = self.hub.get_official_rebalance_events(cycle_id)
        except Exception:
            evs = []
        if not evs:
            return set(), set(), set(), set()
        a300 = {e["code"] for e in evs if e["index_code"] == "000300" and e["action"] == "add"}
        d300 = {e["code"] for e in evs if e["index_code"] == "000300" and e["action"] == "remove"}
        a500 = {e["code"] for e in evs if e["index_code"] == "000905" and e["action"] == "add"}
        d500 = {e["code"] for e in evs if e["index_code"] == "000905" and e["action"] == "remove"}
        a1000 = {e["code"] for e in evs if e["index_code"] == "000852" and e["action"] == "add"}
        fresh500 = a500 - d300
        pure1000 = a1000 - d500
        return a300, fresh500, pure1000, (a300 | fresh500 | pure1000)

    def _count_cycle_post_announce_swaps(
        self,
        ann_str: str,
        action_iso: str,
        track_id: Optional[str] = None,
    ) -> int:
        """Counts executed post-announce CSI swap sells in the current cycle prior to `action_iso`."""
        try:
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    if track_id:
                        row = conn.execute(
                            """
                            SELECT COUNT(*) AS cnt FROM strategy_track_trades
                            WHERE track_id=? AND action='SELL'
                              AND trade_date > ? AND trade_date < ?
                              AND reason LIKE '%官宣后换强%'
                            """,
                            (str(track_id), ann_str[:10], action_iso[:10]),
                        ).fetchone()
                    else:
                        row = conn.execute(
                            """
                            SELECT COUNT(*) AS cnt FROM autopilot_trades
                            WHERE action='SELL'
                              AND trade_date > ? AND trade_date < ?
                              AND reason LIKE '%官宣后换强%'
                            """,
                            (ann_str[:10], action_iso[:10]),
                        ).fetchone()
                    return int(row["cnt"] if row else 0)
                finally:
                    conn.close()
        except Exception:
            return 0

    def _build_index_only_orders(
        self,
        held_positions: List[Dict[str, Any]],
        recommendations: List[Dict[str, Any]],
        action_iso: str,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
        """Pure event-only order generator for the standalone `index_rebalance` track (100% cash off-season)."""
        held_by_code = {str(p["code"]): p for p in held_positions}
        invested = sum(float(p["weight_pct"]) for p in held_positions)
        cash = max(0.0, 100.0 - invested)
        cyc = self.registry.get_active_or_next_cycle(action_iso)
        cid = str(cyc.get("cycle_id", ""))
        ann_str = str(cyc.get("announce_date") or action_iso)[:10]
        e0_str = str(cyc.get("rebalance_close_date") or action_iso)[:10]
        ann_next_str = self.hub.get_next_trading_day(ann_str, include_self=False)
        ann_next_2_str = self.hub.shift_trading_days(ann_next_str, 1)
        e5_str = self.hub.shift_trading_days(e0_str, -5)
        e4_str = self.hub.shift_trading_days(e0_str, -CSI_POST_ANNOUNCE_SWAP_STOP_BEFORE_E)
        e3_str = self.hub.shift_trading_days(e0_str, -3)
        e2_str = self.hub.shift_trading_days(e0_str, -2)
        # Empirically verified in EXP 1 (18 cycles): Ann-8 outperforms Ann-15/Ann-10 on NVA vs O6 (+27.2% cap-ann excess)
        ambush_start_str = self.hub.shift_trading_days(ann_str, -8)

        recs_by_code = {str(r["code"]): r for r in recommendations}
        sells: List[Dict[str, Any]] = []
        buys: List[Dict[str, Any]] = []
        sold_codes: set[str] = set()
        freed_cash = 0.0

        in_csi = ambush_start_str <= action_iso <= e0_str
        off_300, off_500, off_1000, off_all = (
            self._load_official_confirmed_sets(cid) if (in_csi and action_iso > ann_str) else (set(), set(), set(), set())
        )

        for p in held_positions:
            c = str(p["code"])
            rec_ref = recs_by_code.get(c)
            p_exit = str(p.get("planned_exit_date") or "")[:10]
            stop_mistake = bool(off_300 and p["strategy_id"] == "csi_index_rebalance" and c not in (off_300 | off_500))
            if stop_mistake or (rec_ref and str(rec_ref.get("direction")) == "VETOED_AVOID") or (p_exit and action_iso > p_exit):
                sells.append({
                    "code": c, "name": p["name"], "market": p["market"],
                    "sell_weight_pct": float(p["weight_pct"]),
                    "current_price": float((rec_ref or {}).get("current_price") or p.get("entry_price") or 0.0),
                    "timing": "开盘全清",
                    "reason": "中证官方名单已公布：该股意外落选，开盘无条件卖出止错" if stop_mistake else "事件到期或触发排雷一票否决",
                })
                sold_codes.add(c)
                if p["market"] != "HK_CONNECT":
                    freed_cash += float(p["weight_pct"])
        regime = "INDEX_OFF_SEASON_CASH"
        if in_csi and action_iso <= ann_str:
            regime = "CSI_STAGE_1_AMBUSH"
            held_csi = sum(float(p["weight_pct"]) for p in held_positions if str(p["code"]) not in sold_codes and p["strategy_id"] == "csi_index_rebalance")
            avail = max(0.0, cash + freed_cash - 30.0)
            if held_csi < 55.0 and avail >= 8.0:
                for r, aw, rsn in _select_csi_stage1_plan(recommendations, held_by_code, avail):
                    buys.append({
                        "code": str(r["code"]), "name": str(r["name"]), "market": "A_SHARE",
                        "buy_weight_pct": aw, "current_price": float(r.get("current_price") or 0.0),
                        "strategy_id": "csi_index_rebalance", "event_type": str(r.get("event_type") or "FRESH_CSI300_ADD"),
                        "stage_tag": "STAGE_1_AMBUSH", "timing": "盘中分批限价买入",
                        "planned_exit_date": e0_str, "reason": rsn,
                    })
        elif in_csi and action_iso <= e3_str:
            regime = "CSI_STAGE_2_SNIPE" if action_iso <= ann_next_2_str else "CSI_STAGE_3_HOLD_AND_WEIGHT"
            prior_swaps = self._count_cycle_post_announce_swaps(ann_str, action_iso, track_id="index_rebalance")
            for pos, tgt, h_ev, ev_gap in _select_csi_post_announce_swaps(
                recommendations,
                held_positions,
                sold_codes,
                off_all,
                action_iso,
                ann_str,
                e4_str,
                self.hub,
                off_300_adds=off_300,
                prior_cycle_swaps=prior_swaps,
            ):
                sells.append({
                    "code": str(pos["code"]),
                    "name": str(pos["name"]),
                    "market": str(pos["market"]),
                    "sell_weight_pct": float(pos["weight_pct"]),
                    "current_price": float((recs_by_code.get(str(pos["code"])) or {}).get("current_price") or pos.get("entry_price") or 0.0),
                    "timing": "09:31–09:45 开盘/早盘限价卖出换强",
                    "reason": (
                        f"官宣后换强（17期实证正优化）：当前剩余期望仅 {h_ev:+.2f}%，"
                        f"落后沪深300确认标的 {tgt['code']}{tgt['name']}({float(tgt.get('expected_return_pct') or 0):+.2f}%) 达 +{ev_gap:.2f}%，切向高赔率300确认股"
                    ),
                })
                sold_codes.add(str(pos["code"]))
                freed_cash += float(pos["weight_pct"])

            avail = max(0.0, cash + freed_cash)
            for r, aw, is_add_on, cur_w in _select_csi_stage2_allocations(
                recommendations, held_positions, sold_codes, off_all, avail, off_300_adds=off_300
            ):
                cx_sum = str((r.get("extra") or {}).get("cross_index_flow_summary") or "")
                act_tag = f"加仓至 {round(cur_w + aw, 1):g}%" if is_add_on else "官方已确认开盘买入"
                buys.append({
                    "code": str(r["code"]), "name": str(r["name"]), "market": "A_SHARE",
                    "buy_weight_pct": aw, "current_price": float(r.get("current_price") or 0.0),
                    "strategy_id": str(r.get("strategy_id")), "event_type": str(r.get("event_type") or ""),
                    "stage_tag": "STAGE_2_SNIPE" if action_iso <= ann_next_2_str else "STAGE_3_ROTATE",
                    "timing": "官宣确认开盘买入",
                    "planned_exit_date": e0_str, "is_add_on": is_add_on,
                    "reason": f"✅ 中证官方名单确认（{act_tag}）" + (f" · {cx_sum}" if cx_sum else ""),
                })
                avail = max(0.0, avail - aw)
            if e5_str <= action_iso <= e3_str and avail >= 10.0:
                wt = [r for r in recommendations if r.get("strategy_id") == "index_weight_adjust" and str(r["code"]) not in held_by_code and "BUY" in str(r.get("direction", ""))][:2]
                if wt:
                    ew = round(min(12.0, avail / len(wt)), 1)
                    for r in wt:
                        buys.append({
                            "code": str(r["code"]), "name": str(r["name"]), "market": "A_SHARE",
                            "buy_weight_pct": ew, "current_price": float(r.get("current_price") or 0.0),
                            "strategy_id": "index_weight_adjust", "event_type": "WEIGHT_TIER_UP_DISPERSED",
                            "stage_tag": "STAGE_3_WEIGHT_UP", "timing": "盘中限价买入",
                            "planned_exit_date": e0_str, "reason": "分散解禁靠档权重上调",
                        })
        elif in_csi and action_iso <= e0_str:
            regime = "CSI_STAGE_4_HARVEST"
            for p in held_positions:
                c = str(p["code"])
                if c in sold_codes:
                    continue
                if p["strategy_id"] in INDEX_EVENT_STRATEGY_IDS:
                    sw = round(float(p["weight_pct"]) * 0.5, 1) if (action_iso == e2_str and float(p["weight_pct"]) >= 8.0) else float(p["weight_pct"])
                    sells.append({
                        "code": c, "name": p["name"], "market": p["market"],
                        "sell_weight_pct": sw, "current_price": float((recs_by_code.get(c) or {}).get("current_price") or p.get("entry_price") or 0.0),
                        "timing": "逢高全清（截止14:55）" if action_iso >= e0_str else "盘中冲高卖出",
                        "reason": f"进入 E-2~E-0 ({e0_str}) 统一收割窗兑现利润",
                    })
        return sells, buys, regime

    def _execute_and_book_track_day(
        self,
        track_id: str,
        trade_date: str,
        sell_orders: List[Dict[str, Any]],
        buy_orders: List[Dict[str, Any]],
        quotes_map: Dict[str, Dict[str, Any]],
        bm_closes: Dict[str, float],
        regime_code: str,
    ) -> Dict[str, Any]:
        """Atomically executes sells & buys at OPEN (or closing bell for harvest), computes exact 3-slice daily return, and persists track row."""
        pre_state = self.get_track_state(track_id)
        pre_positions = list(pre_state["positions"])
        cur_by_code = {str(p["code"]): dict(p) for p in pre_positions}
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                latest_nav = dict(
                    conn.execute(
                        "SELECT * FROM strategy_track_nav_daily WHERE track_id=? ORDER BY trade_date DESC LIMIT 1",
                        (track_id,),
                    ).fetchone()
                )
            finally:
                conn.close()

        prev_px_map: Dict[str, float] = {}
        try:
            for it in json.loads(latest_nav.get("positions_json") or "[]"):
                if it.get("code") and float(it.get("close_price") or 0) > 0:
                    prev_px_map[str(it["code"])] = float(it["close_price"])
        except Exception:
            pass

        now_iso = datetime.now(timezone.utc).isoformat()
        exec_sells: List[Dict[str, Any]] = []
        exec_buys: List[Dict[str, Any]] = []
        trade_rows: List[Tuple[Any, ...]] = []

        for so in sell_orders:
            c_norm, m_norm = _norm_order_code(so["code"], so.get("market", "A_SHARE"))
            existing = cur_by_code.get(c_norm)
            if not existing:
                continue
            q_rec = quotes_map.get(c_norm) or {}
            # Respect limit-down / suspension lock on historical or live bars if open/last_close available
            o_px = float(q_rec.get("open") or 0.0)
            p_px = float(q_rec.get("last_close") or 0.0)
            if q_rec.get("is_suspended"):
                continue
            if o_px > 0 and p_px > 0:
                lim_th = 0.190 if c_norm[:3] in ("300", "301", "688", "689") else 0.094
                if (o_px / p_px - 1.0) <= -lim_th:
                    continue
            sell_w = float(so.get("sell_weight_pct") or 0.0)
            rem_w = round(max(0.0, float(existing["weight_pct"]) - sell_w), 2)
            actual_sold = round(float(existing["weight_pct"]) - rem_w, 2)
            if rem_w <= 0.5:
                actual_sold = float(existing["weight_pct"])
                rem_w = 0.0
            exec_px = self._pick_exec_price(q_rec, float(so.get("current_price") or existing.get("entry_price") or 0.0), "SELL", str(so.get("timing") or ""), "open")
            epx = float(existing.get("entry_price") or exec_px)
            buy_fb = self._estimate_fee_bps("BUY", m_norm, c_norm)
            sell_fb = self._estimate_fee_bps("SELL", m_norm, c_norm)
            pnl_pct = round(((exec_px / epx - 1.0) * 100.0 - (buy_fb + sell_fb) / 100.0), 2) if (epx > 0 and exec_px > 0) else 0.0
            self._upsert_track_position(
                track_id, c_norm, str(existing["name"]), rem_w, m_norm, str(existing["entry_date"]),
                epx, str(existing["strategy_id"]), str(existing.get("event_type") or ""),
                str(existing.get("planned_exit_date") or ""), str(existing.get("stage_tag") or ""), str(existing.get("notes") or ""),
            )
            if actual_sold > 0.05:
                exec_sells.append({"code": c_norm, "weight_pct": actual_sold, "exec_price": exec_px, "fee_bps": sell_fb})
                trade_rows.append((
                    f"st_{track_id}_{trade_date.replace('-','')}_{c_norm}_S_{uuid.uuid4().hex[:5]}",
                    track_id, trade_date, "SELL", c_norm, str(existing["name"]), m_norm, actual_sold,
                    exec_px, sell_fb, pnl_pct, regime_code, str(so.get("reason") or ""), trade_date, now_iso,
                ))

        for bo in buy_orders:
            c_norm, m_norm = _norm_order_code(bo["code"], bo.get("market", "A_SHARE"))
            buy_w = float(bo.get("buy_weight_pct") or bo.get("target_weight_pct") or 0.0)
            if buy_w <= 0.05:
                continue
            q_rec = quotes_map.get(c_norm) or {}
            o_px = float(q_rec.get("open") or 0.0)
            p_px = float(q_rec.get("last_close") or 0.0)
            if q_rec.get("is_suspended"):
                continue
            if o_px > 0 and p_px > 0:
                lim_th = 0.190 if c_norm[:3] in ("300", "301", "688", "689") else 0.094
                if (o_px / p_px - 1.0) >= lim_th:
                    continue
            exec_px = self._pick_exec_price(q_rec, float(bo.get("current_price") or 0.0), "BUY", str(bo.get("timing") or ""), "open")
            existing = cur_by_code.get(c_norm)
            old_w = float(existing["weight_pct"]) if existing else 0.0
            old_epx = float(existing.get("entry_price") or 0.0) if existing else 0.0
            new_w = round(min(100.0, old_w + buy_w), 2)
            blended_epx = round((old_w * old_epx + buy_w * exec_px) / max(old_w + buy_w, 1e-6), 4) if (old_w > 0.05 and old_epx > 0 and exec_px > 0) else exec_px
            buy_fb = self._estimate_fee_bps("BUY", m_norm, c_norm)
            self._upsert_track_position(
                track_id, c_norm, str(bo.get("name") or c_norm), new_w, m_norm,
                str(existing["entry_date"]) if (existing and old_w > 0.05) else trade_date,
                blended_epx, str(bo.get("strategy_id") or "u3_midsmall_multifactor"),
                str(bo.get("event_type") or ""), str(bo.get("planned_exit_date") or ""),
                str(bo.get("stage_tag") or regime_code), str(bo.get("reason") or ""),
            )
            exec_buys.append({"code": c_norm, "weight_pct": buy_w, "exec_price": exec_px, "fee_bps": buy_fb})
            trade_rows.append((
                f"st_{track_id}_{trade_date.replace('-','')}_{c_norm}_B_{uuid.uuid4().hex[:5]}",
                track_id, trade_date, "BUY", c_norm, str(bo.get("name") or c_norm), m_norm, buy_w,
                exec_px, buy_fb, None, regime_code, str(bo.get("reason") or ""), "", now_iso,
            ))

        post_state = self.get_track_state(track_id)
        sold_map = {s["code"]: s for s in exec_sells}
        gross_ret = 0.0
        for p in pre_positions:
            c = str(p["code"])
            w_pre = float(p["weight_pct"])
            q = quotes_map.get(c) or {}
            cpx = float(q.get("price") or q.get("last_close") or p.get("entry_price") or 0.0)
            ref_prev = prev_px_map.get(c) or float(q.get("last_close") or p.get("entry_price") or cpx)
            sf = sold_map.get(c)
            w_sold = min(w_pre, float(sf["weight_pct"])) if sf else 0.0
            w_keep = max(0.0, w_pre - w_sold)
            if w_sold > 0.05 and ref_prev > 0 and sf and float(sf["exec_price"]) > 0:
                gross_ret += (w_sold / 100.0) * (float(sf["exec_price"]) / ref_prev - 1.0)
            if w_keep > 0.05 and ref_prev > 0 and cpx > 0:
                gross_ret += (w_keep / 100.0) * (cpx / ref_prev - 1.0)
        for bf in exec_buys:
            c = str(bf["code"])
            q = quotes_map.get(c) or {}
            cpx = float(q.get("price") or q.get("last_close") or bf["exec_price"])
            if bf["weight_pct"] > 0.05 and bf["exec_price"] > 0 and cpx > 0:
                gross_ret += (bf["weight_pct"] / 100.0) * (cpx / bf["exec_price"] - 1.0)
        fee_drag = sum((x["weight_pct"] / 100.0) * (x["fee_bps"] / 10000.0) for x in exec_sells + exec_buys)
        net_ret = gross_ret - fee_drag

        prev_hs = float(latest_nav.get("hs300_close") or 3984.84)
        prev_sh = float(latest_nav.get("sh_index_close") or 3577.62)
        prev_1k = float(latest_nav.get("csi1000_close") or 6052.82)
        hs_px = float(bm_closes.get("000300") or prev_hs)
        sh_px = float(bm_closes.get("000001") or prev_sh)
        c1k_px = float(bm_closes.get("000852") or prev_1k)
        hs_ret = (hs_px / prev_hs - 1.0) if (prev_hs > 0 and hs_px > 0) else 0.0
        sh_ret = (sh_px / prev_sh - 1.0) if (prev_sh > 0 and sh_px > 0) else 0.0
        c1k_ret = (c1k_px / prev_1k - 1.0) if (prev_1k > 0 and c1k_px > 0) else 0.0

        new_nav = float(latest_nav["nav"]) * (1.0 + net_ret)
        new_hs_nav = float(latest_nav["hs300_nav"]) * (1.0 + hs_ret)
        new_sh_nav = float(latest_nav.get("sh_index_nav") or 1.0) * (1.0 + sh_ret)
        new_1k_nav = float(latest_nav.get("csi1000_nav") or 1.0) * (1.0 + c1k_ret)

        pos_snap = []
        for p in post_state["positions"]:
            c = str(p["code"])
            q = quotes_map.get(c) or {}
            cpx = float(q.get("price") or q.get("last_close") or p.get("entry_price") or 0.0)
            pos_snap.append({"code": c, "name": p["name"], "weight_pct": p["weight_pct"], "close_price": round(cpx, 4)})

        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                if trade_rows:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO strategy_track_trades (
                            trade_id, track_id, trade_date, action, code, name, market, weight_pct,
                            exec_price, fee_bps, realized_pnl_pct, regime_code, reason,
                            ashare_unlock_date, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        trade_rows,
                    )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO strategy_track_nav_daily (
                        track_id, trade_date, nav, hs300_nav, excess_nav, daily_ret_pct, hs300_ret_pct,
                        invested_pct, ashare_cash_pct, hk_t2_locked_cash_pct, hs300_close,
                        sh_index_nav, sh_index_ret_pct, sh_index_close, excess_sh_nav,
                        csi1000_nav, csi1000_ret_pct, csi1000_close, excess_1000_nav,
                        trades_count, positions_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track_id, trade_date, round(new_nav, 6), round(new_hs_nav, 6),
                        round(new_nav / max(new_hs_nav, 1e-6), 6), round(net_ret * 100.0, 3), round(hs_ret * 100.0, 3),
                        post_state["invested_pct"], post_state["ashare_available_cash_pct"], 0.0, round(hs_px, 4),
                        round(new_sh_nav, 6), round(sh_ret * 100.0, 3), round(sh_px, 4), round(new_nav / max(new_sh_nav, 1e-6), 6),
                        round(new_1k_nav, 6), round(c1k_ret * 100.0, 3), round(c1k_px, 4), round(new_nav / max(new_1k_nav, 1e-6), 6),
                        len(exec_sells) + len(exec_buys), json.dumps(pos_snap, ensure_ascii=False), now_iso,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return {"track_id": track_id, "settled_date": trade_date, "nav": round(new_nav, 4), "trades_executed": len(exec_sells) + len(exec_buys)}

    def settle_strategy_track(
        self,
        track_id: str,
        recommendations: Optional[List[Dict[str, Any]]] = None,
        u3_dashboard: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Automatically settles a standalone track (`index_rebalance` or `u3_all_weather`) after 15:00 BJ close."""
        if track_id not in ("index_rebalance", "u3_all_weather"):
            return None
        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        cal_iso = str(t_ctx["calendar_date"])
        last_done_iso = str(t_ctx["last_completed_trading_day"])

        # Align baseline date with `combined` inception if present
        base_d = last_done_iso
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                r0 = conn.execute("SELECT trade_date FROM autopilot_nav_daily ORDER BY trade_date ASC LIMIT 1").fetchone()
                if r0 and r0["trade_date"]:
                    base_d = str(r0["trade_date"])[:10]
            finally:
                conn.close()

        latest_nav = self._ensure_track_baseline(track_id, base_d, now_utc=now_utc)
        if not latest_nav:
            return None
        last_nav_date = str(latest_nav["trade_date"])[:10]
        if t_ctx["target_mode"] != "POST_CLOSE_NEXT_DAY" or cal_iso <= last_nav_date:
            return None

        state = self.get_track_state(track_id)
        held = list(state["positions"])
        if track_id == "index_rebalance":
            sells, buys, regime = self._build_index_only_orders(held, list(recommendations or []), cal_iso)
        else:
            dash = u3_dashboard if u3_dashboard is not None else self._load_cached_u3_dashboard()
            if not dash:
                return None
            sells, buys, _ = self._build_u3_track_orders(held, dash, cal_iso, top_n=5)
            regime = "U3_ALL_WEATHER_DAILY"

        all_codes = list(dict.fromkeys([p["code"] for p in held] + [s["code"] for s in sells] + [b["code"] for b in buys]))
        quotes_map = self.hub.get_live_quotes(all_codes) if all_codes else {}
        bm_closes = {
            "000300": self._resolve_settled_benchmark_close("000300", cal_iso, cal_iso, float(latest_nav.get("hs300_close") or 3984.84)),
            "000001": self._resolve_settled_benchmark_close("000001", cal_iso, cal_iso, float(latest_nav.get("sh_index_close") or 3577.62)),
            "000852": self._resolve_settled_benchmark_close("000852", cal_iso, cal_iso, float(latest_nav.get("csi1000_close") or 6052.82)),
        }
        return self._execute_and_book_track_day(track_id, cal_iso, sells, buys, quotes_map, bm_closes, regime)

    def _load_historical_day_bar_map(self, trade_date: str, codes: List[str]) -> Dict[str, Dict[str, Any]]:
        """Loads exact official OPEN/CLOSE/PRECLOSE bars on `trade_date` from local TDX pack or `var/data/daily`."""
        out: Dict[str, Dict[str, Any]] = {}
        clean = {str(c)[:6].zfill(6) for c in codes}
        if not clean:
            return out
        try:
            mdf = self.hub.get_market_daily(trade_date, equities_only=False)
            if not mdf.empty:
                sub = mdf[mdf["code"].isin(clean) & mdf["market"].isin(["sh", "sz"])]
                for r in sub.itertuples(index=False):
                    c6 = str(r.code)
                    vol_v = int(r.volume_shares)
                    amt_v = float(r.amount)
                    out[c6] = {
                        "open": float(r.open),
                        "price": float(r.close),
                        "last_close": float(r.prev_close),
                        "is_suspended": (vol_v <= 0 or amt_v <= 0),
                    }
        except Exception:
            pass
        missing = [c for c in clean if c not in out]
        if missing and self.hub.has_var_warehouse() and self.hub.legacy_var_dir is not None:
            daily_dir = self.hub.legacy_var_dir / "daily"
            for c6 in missing:
                mkt = "SH" if c6.startswith(("6", "5")) else "SZ"
                fp = daily_dir / f"{c6}.{mkt}.parquet"
                if not fp.exists():
                    continue
                try:
                    df = pd.read_parquet(fp, columns=["date", "open", "close", "preclose", "amount", "tradestatus"])
                    df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                    hit = df[df["dstr"] == trade_date[:10]]
                    if not hit.empty:
                        row = hit.iloc[-1]
                        out[c6] = {
                            "open": float(row["open"]),
                            "price": float(row["close"]),
                            "last_close": float(row["preclose"]),
                            "is_suspended": (int(row.get("tradestatus") or 1) != 1 or float(row.get("amount") or 0) <= 0),
                        }
                except Exception:
                    continue
        return out

    def backfill_u3_all_weather_pit(
        self,
        inception_date: Optional[str] = None,
        end_date: Optional[str] = None,
        force_reset: bool = False,
    ) -> Dict[str, Any]:
        """
        Strictly Point-in-Time historical replay for `u3_all_weather` from `inception_date` (aligned
        to `combined`'s Day-0 baseline) through `end_date` (`last_completed_trading_day`).
        Zero look-ahead: Day T orders are generated strictly from `as_of_date = prev_trading_day(T)`,
        filled at Day T's exact official OPEN price, and marked to Day T's official CLOSE price minus fees!
        """
        t_ctx = self.hub.resolve_action_trading_context()
        end_iso = (end_date or str(t_ctx["last_completed_trading_day"]))[:10]
        if inception_date is None:
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    r0 = conn.execute("SELECT trade_date FROM autopilot_nav_daily ORDER BY trade_date ASC LIMIT 1").fetchone()
                    inception_date = str(r0["trade_date"])[:10] if r0 else end_iso
                finally:
                    conn.close()
        inc_iso = inception_date[:10]

        if force_reset:
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    conn.execute("DELETE FROM strategy_track_positions WHERE track_id='u3_all_weather'")
                    conn.execute("DELETE FROM strategy_track_trades WHERE track_id='u3_all_weather'")
                    conn.execute("DELETE FROM strategy_track_nav_daily WHERE track_id='u3_all_weather'")
                    conn.commit()
                finally:
                    conn.close()

        latest_row = self._ensure_track_baseline("u3_all_weather", inc_iso)
        last_settled = str(latest_row.get("trade_date") or inc_iso)[:10]
        if last_settled >= end_iso:
            return {"status": "UP_TO_DATE", "inception_date": inc_iso, "last_settled": last_settled, "days_replayed": []}

        next_start = (date.fromisoformat(last_settled) + timedelta(days=1)).isoformat()
        replay_days = self.hub.get_trading_days(next_start, end_iso)
        if not replay_days:
            return {"status": "UP_TO_DATE", "inception_date": inc_iso, "last_settled": last_settled, "days_replayed": []}

        u3_strat = self._get_u3_strategy()
        hs_map = self.hub.get_index_close_map("000300", replay_days)
        sh_map = self.hub.get_index_close_map("000001", replay_days)
        c1k_map = self.hub.get_index_close_map("000852", replay_days)
        replayed: List[Dict[str, Any]] = []

        for td in replay_days:
            prev_td = self.hub.get_prev_trading_day(td, include_self=False)
            try:
                pit_dash = u3_strat.compute_live_dashboard(
                    as_of_date=prev_td,
                    force_refresh=True,
                    top_n=5,
                    allow_cninfo_live=False,
                    include_intraday=False,
                    write_cache=False,
                )
            except Exception:
                break
            st = self.get_track_state("u3_all_weather")
            held = list(st["positions"])
            held_codes = [p["code"] for p in held]
            prev_bars = self._load_historical_day_bar_map(prev_td, held_codes) if held_codes else {}
            sells, buys, _ = self._build_u3_track_orders(held, pit_dash, td, live_quotes=prev_bars, top_n=5)
            # If initial/fill candidate opens limit-up on day `td`, fall through cleanly to reserves!
            pool_cands = [str(x.get("code") or "")[:6].zfill(6) for x in (pit_dash.get("ranked_pool_35") or [])[:15]]
            day_codes = list(dict.fromkeys(held_codes + [s["code"] for s in sells] + [b["code"] for b in buys] + pool_cands))
            day_bars = self._load_historical_day_bar_map(td, day_codes)
            if not day_bars:
                break
            bm_closes = {
                "000300": float(hs_map.get(td) or self._resolve_settled_benchmark_close("000300", td, td, 0.0)),
                "000001": float(sh_map.get(td) or self._resolve_settled_benchmark_close("000001", td, td, 0.0)),
                "000852": float(c1k_map.get(td) or self._resolve_settled_benchmark_close("000852", td, td, 0.0)),
            }
            res_d = self._execute_and_book_track_day("u3_all_weather", td, sells, buys, day_bars, bm_closes, "U3_ALL_WEATHER_PIT")
            replayed.append(res_d)

        return {"status": "OK", "inception_date": inc_iso, "days_replayed": replayed}

    def get_track_performance(
        self,
        track_id: str,
        now_utc: Optional[datetime] = None,
        recommendations: Optional[List[Dict[str, Any]]] = None,
        u3_dashboard: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Returns the full standalone performance payload (NAV curve, KPIs, holdings, trades) for `index_rebalance` or `u3_all_weather`."""
        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        last_done_iso = str(t_ctx["last_completed_trading_day"])
        base_d = last_done_iso
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                r0 = conn.execute("SELECT trade_date FROM autopilot_nav_daily ORDER BY trade_date ASC LIMIT 1").fetchone()
                if r0 and r0["trade_date"]:
                    base_d = str(r0["trade_date"])[:10]
            finally:
                conn.close()

        self._ensure_track_baseline(track_id, base_d, now_utc=now_utc)
        try:
            self.settle_strategy_track(track_id, recommendations=recommendations, u3_dashboard=u3_dashboard, now_utc=now_utc)
        except Exception:
            pass

        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                nav_rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM strategy_track_nav_daily WHERE track_id=? ORDER BY trade_date ASC",
                        (track_id,),
                    ).fetchall()
                ]
                trade_rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM strategy_track_trades WHERE track_id=? ORDER BY trade_date DESC, created_at DESC LIMIT 120",
                        (track_id,),
                    ).fetchall()
                ]
            finally:
                conn.close()

        state = self.get_track_state(track_id)
        positions = list(state["positions"])
        pos_codes = [str(p["code"]) for p in positions]
        quotes = self.hub.get_live_quotes(pos_codes) if pos_codes else {}
        idx_quotes = self.hub.get_live_quotes(["000300", "000001", "000852"], is_index=True)
        q300 = idx_quotes.get("000300") or {}
        qsh = idx_quotes.get("000001") or {}
        q1k = idx_quotes.get("000852") or {}

        last_row = nav_rows[-1] if nav_rows else {
            "trade_date": base_d, "nav": 1.0, "hs300_nav": 1.0, "sh_index_nav": 1.0, "csi1000_nav": 1.0,
            "excess_nav": 1.0, "excess_sh_nav": 1.0, "excess_1000_nav": 1.0,
            "hs300_close": float(q300.get("last_close") or q300.get("price") or 3984.84),
            "sh_index_close": float(qsh.get("last_close") or qsh.get("price") or 3577.62),
            "csi1000_close": float(q1k.get("last_close") or q1k.get("price") or 6052.82),
            "positions_json": "[]",
        }
        prev_px_map = {
            str(x["code"]): float(x["close_price"])
            for x in json.loads(last_row.get("positions_json") or "[]")
            if x.get("code") and float(x.get("close_price") or 0) > 0
        }

        holdings_view: List[Dict[str, Any]] = []
        intraday_ret = 0.0
        for p in positions:
            c = str(p["code"])
            q = quotes.get(c) or {}
            epx = float(p.get("entry_price") or 0.0)
            cpx = float(q.get("price") or q.get("last_close") or epx)
            ref_prev = prev_px_map.get(c) or float(q.get("last_close") or epx or cpx)
            pnl_pct = ((cpx / epx - 1.0) * 100.0) if (epx > 0 and cpx > 0) else 0.0
            day_chg = ((cpx / ref_prev - 1.0) * 100.0) if (ref_prev > 0 and cpx > 0) else 0.0
            w = float(p["weight_pct"])
            intraday_ret += (w / 100.0) * (day_chg / 100.0)
            p_exit = str(p.get("planned_exit_date") or "")[:10]
            rem_td = self.hub.count_trading_days_between(t_ctx["calendar_date"], p_exit) if len(p_exit) == 10 else None
            holdings_view.append({
                "code": c, "name": str(p["name"]), "market": str(p["market"]),
                "market_label": "港股通" if p["market"] == "HK_CONNECT" else "A股",
                "weight_pct": round(w, 2), "entry_date": str(p["entry_date"]),
                "entry_price": round(epx, 3), "live_price": round(cpx, 3),
                "day_change_pct": round(day_chg, 2), "pnl_pct": round(pnl_pct, 2),
                "pnl_contribution_pct": round((w / 100.0) * pnl_pct, 3),
                "planned_exit_date": p_exit or "--", "remaining_trading_days": rem_td,
                "strategy_id": str(p["strategy_id"]),
                "strategy_label": STRATEGY_LABELS_CN.get(str(p["strategy_id"]), str(p["strategy_id"])),
            })

        curve = [
            {
                "date": str(r["trade_date"]),
                "nav": round(float(r["nav"]), 4),
                "hs300_nav": round(float(r["hs300_nav"]), 4),
                "sh_index_nav": round(float(r.get("sh_index_nav") or 1.0), 4),
                "csi1000_nav": round(float(r.get("csi1000_nav") or 1.0), 4),
                "excess_nav": round(float(r["excess_nav"]), 4),
                "excess_sh_nav": round(float(r.get("excess_sh_nav") or 1.0), 4),
                "excess_1000_nav": round(float(r.get("excess_1000_nav") or (float(r["nav"]) / max(float(r.get("csi1000_nav") or 1.0), 1e-6))), 4),
                "daily_ret_pct": round(float(r["daily_ret_pct"]), 2),
                "hs300_ret_pct": round(float(r["hs300_ret_pct"]), 2),
                "sh_index_ret_pct": round(float(r.get("sh_index_ret_pct") or 0.0), 2),
                "csi1000_ret_pct": round(float(r.get("csi1000_ret_pct") or 0.0), 2),
                "hs300_close": round(float(r.get("hs300_close") or 0.0), 2),
                "sh_index_close": round(float(r.get("sh_index_close") or 0.0), 2),
                "csi1000_close": round(float(r.get("csi1000_close") or 0.0), 2),
                "invested_pct": round(float(r["invested_pct"]), 1),
                "is_live_intraday": False,
            }
            for r in nav_rows
        ]

        is_live = bool(
            t_ctx["is_today_trading_day"]
            and t_ctx["calendar_date"] > str(last_row["trade_date"])[:10]
            and t_ctx["market_session"] in ("TRADING_AM", "LUNCH_BREAK", "TRADING_PM")
        )
        cur_nav = float(last_row["nav"])
        cur_hs = float(last_row["hs300_nav"])
        cur_sh = float(last_row.get("sh_index_nav") or 1.0)
        cur_1k = float(last_row.get("csi1000_nav") or 1.0)
        cur_hs_c = float(last_row.get("hs300_close") or 0.0)
        cur_sh_c = float(last_row.get("sh_index_close") or 0.0)
        cur_1k_c = float(last_row.get("csi1000_close") or 0.0)

        if is_live:
            cal_iso = str(t_ctx["calendar_date"])
            live_hs = float(q300.get("price") or q300.get("last_close") or cur_hs_c)
            live_sh = float(qsh.get("price") or qsh.get("last_close") or cur_sh_c)
            live_1k = float(q1k.get("price") or q1k.get("last_close") or cur_1k_c)
            p300 = self.hub.parse_quote_datetime_bj(q300)
            psh = self.hub.parse_quote_datetime_bj(qsh)
            p1k = self.hub.parse_quote_datetime_bj(q1k)
            hs_d = (live_hs / cur_hs_c - 1.0) if ((p300 is None or p300[0] == cal_iso) and cur_hs_c > 0 and live_hs > 0) else 0.0
            sh_d = (live_sh / cur_sh_c - 1.0) if ((psh is None or psh[0] == cal_iso) and cur_sh_c > 0 and live_sh > 0) else 0.0
            k1_d = (live_1k / cur_1k_c - 1.0) if ((p1k is None or p1k[0] == cal_iso) and cur_1k_c > 0 and live_1k > 0) else 0.0
            cur_nav *= (1.0 + intraday_ret)
            cur_hs *= (1.0 + hs_d)
            cur_sh *= (1.0 + sh_d)
            cur_1k *= (1.0 + k1_d)
            cur_hs_c = live_hs if (p300 is None or p300[0] == cal_iso) else cur_hs_c
            cur_sh_c = live_sh if (psh is None or psh[0] == cal_iso) else cur_sh_c
            cur_1k_c = live_1k if (p1k is None or p1k[0] == cal_iso) else cur_1k_c
            curve.append({
                "date": f"{cal_iso} (盘中)",
                "nav": round(cur_nav, 4), "hs300_nav": round(cur_hs, 4),
                "sh_index_nav": round(cur_sh, 4), "csi1000_nav": round(cur_1k, 4),
                "excess_nav": round(cur_nav / max(cur_hs, 1e-6), 4),
                "excess_sh_nav": round(cur_nav / max(cur_sh, 1e-6), 4),
                "excess_1000_nav": round(cur_nav / max(cur_1k, 1e-6), 4),
                "daily_ret_pct": round(intraday_ret * 100.0, 2),
                "hs300_ret_pct": round(hs_d * 100.0, 2),
                "sh_index_ret_pct": round(sh_d * 100.0, 2),
                "csi1000_ret_pct": round(k1_d * 100.0, 2),
                "hs300_close": round(cur_hs_c, 2), "sh_index_close": round(cur_sh_c, 2), "csi1000_close": round(cur_1k_c, 2),
                "invested_pct": round(state["invested_pct"], 1), "is_live_intraday": True,
            })

        nav_vals = [c["nav"] for c in curve] or [1.0]
        pk = nav_vals[0]
        mdd = 0.0
        for v in nav_vals:
            pk = max(pk, v)
            mdd = min(mdd, (v / pk - 1.0) * 100.0 if pk > 0 else 0.0)
        tot_ret = (cur_nav - 1.0) * 100.0
        hs_ret = (cur_hs - 1.0) * 100.0
        sh_ret = (cur_sh - 1.0) * 100.0
        c1k_ret = (cur_1k - 1.0) * 100.0
        n_days = max(0, len(nav_rows) - 1) + (1 if is_live else 0)
        ann_ret = ((cur_nav ** (252.0 / n_days) - 1.0) * 100.0) if n_days >= 5 else tot_ret
        closed_sells = [t for t in trade_rows if t["action"] == "SELL" and t.get("realized_pnl_pct") is not None]
        win_cnt = sum(1 for t in closed_sells if float(t["realized_pnl_pct"]) > 0)
        win_rate = round((win_cnt / len(closed_sells)) * 100.0, 1) if closed_sells else None

        daily_rot = None
        if track_id == "u3_all_weather":
            try:
                dash = u3_dashboard if u3_dashboard is not None else self._load_cached_u3_dashboard()
                if dash:
                    daily_rot = self._get_u3_strategy().evaluate_daily_rotation(
                        held_positions=positions,
                        dashboard=dash,
                        action_date=str(t_ctx["target_action_date"]),
                        top_n=5,
                        live_quotes=quotes,
                    )
            except Exception:
                daily_rot = None

        meta = TRACK_METADATA.get(track_id, {"track_id": track_id, "title": track_id, "subtitle": "", "primary_benchmark": "000300", "primary_benchmark_label": "沪深300"})
        return {
            **meta,
            "inception_date": str(nav_rows[0]["trade_date"]) if nav_rows else base_d,
            "is_live_intraday": is_live,
            "metrics": {
                "current_nav": round(cur_nav, 4),
                "hs300_nav": round(cur_hs, 4),
                "sh_index_nav": round(cur_sh, 4),
                "csi1000_nav": round(cur_1k, 4),
                "excess_nav": round(cur_nav / max(cur_hs, 1e-6), 4),
                "excess_sh_nav": round(cur_nav / max(cur_sh, 1e-6), 4),
                "excess_1000_nav": round(cur_nav / max(cur_1k, 1e-6), 4),
                "hs300_close": round(cur_hs_c, 2),
                "sh_index_close": round(cur_sh_c, 2),
                "csi1000_close": round(cur_1k_c, 2),
                "total_return_pct": round(tot_ret, 2),
                "hs300_return_pct": round(hs_ret, 2),
                "sh_index_return_pct": round(sh_ret, 2),
                "csi1000_return_pct": round(c1k_ret, 2),
                "excess_return_pct": round(tot_ret - hs_ret, 2),
                "excess_sh_return_pct": round(tot_ret - sh_ret, 2),
                "excess_1000_return_pct": round(tot_ret - c1k_ret, 2),
                "annualized_return_pct": round(ann_ret, 2),
                "max_drawdown_pct": round(mdd, 2),
                "trading_days_tracked": n_days,
                "total_trades_count": len(trade_rows),
                "closed_trades_count": len(closed_sells),
                "closed_win_rate_pct": win_rate,
                "invested_pct": state["invested_pct"],
                "ashare_available_cash_pct": state["ashare_available_cash_pct"],
                "hk_t2_locked_cash_pct": 0.0,
            },
            "nav_curve": curve,
            "current_holdings": holdings_view,
            "trade_history": trade_rows,
            "daily_rotation_advice": daily_rot,
        }

    def get_autopilot_performance(
        self,
        now_utc: Optional[datetime] = None,
        recommendations: Optional[List[Dict[str, Any]]] = None,
        u3_dashboard: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Returns the full live forward track record of the Autopilot Model Account:
        NAV curve vs CSI 300 & SSE Composite, live intraday mark-to-market, current holdings,
        HK T+2 cash locks, and complete auditable trade ledger (`autopilot_trades`).
        """
        if recommendations is not None:
            try:
                self.settle_completed_trading_day(recommendations, now_utc=now_utc)
            except Exception:
                pass
        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        last_done_iso = str(t_ctx["last_completed_trading_day"])
        self._ensure_inception_baseline(last_done_iso, now_utc=now_utc)

        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                nav_rows = [dict(r) for r in conn.execute("SELECT * FROM autopilot_nav_daily ORDER BY trade_date ASC").fetchall()]
                trade_rows = [dict(r) for r in conn.execute("SELECT * FROM autopilot_trades ORDER BY trade_date DESC, created_at DESC LIMIT 120").fetchall()]
            finally:
                conn.close()

        # Reconcile benchmark closing levels (CSI 300 & SSE Composite) against official daily closes
        nav_rows = self._reconcile_nav_benchmarks(nav_rows)

        state = self.get_portfolio_state(t_ctx["target_action_date"])
        positions = list(state["positions"])
        pos_codes = [str(p["code"]) for p in positions]
        quotes = self.hub.get_live_quotes(pos_codes) if pos_codes else {}
        idx_quotes = self.hub.get_live_quotes(["000300", "000001"], is_index=True)
        idx_q_300 = idx_quotes.get("000300") or {}
        idx_q_sh = idx_quotes.get("000001") or {}

        last_nav_row = (
            nav_rows[-1]
            if nav_rows
            else {
                "trade_date": last_done_iso,
                "nav": 1.0,
                "hs300_nav": 1.0,
                "sh_index_nav": 1.0,
                "excess_nav": 1.0,
                "excess_sh_nav": 1.0,
                "hs300_close": float(idx_q_300.get("last_close") or idx_q_300.get("price") or 3984.84),
                "sh_index_close": float(idx_q_sh.get("last_close") or idx_q_sh.get("price") or 3577.62),
                "positions_json": "[]",
            }
        )
        live_hs300 = float(idx_q_300.get("price") or idx_q_300.get("last_close") or last_nav_row.get("hs300_close") or 3984.84)
        live_sh = float(idx_q_sh.get("price") or idx_q_sh.get("last_close") or last_nav_row.get("sh_index_close") or 3577.62)

        # Mark current holdings to live quotes
        holdings_view: List[Dict[str, Any]] = []
        intraday_port_ret = 0.0
        prev_px_map = {str(x["code"]): float(x["close_price"]) for x in json.loads(last_nav_row.get("positions_json") or "[]") if x.get("code") and float(x.get("close_price") or 0) > 0}

        for p in positions:
            c = str(p["code"])
            q = quotes.get(c) or {}
            epx = float(p.get("entry_price") or 0.0)
            cpx = float(q.get("price") or q.get("last_close") or epx)
            ref_prev = prev_px_map.get(c) or float(q.get("last_close") or epx or cpx)
            pnl_pct = ((cpx / epx - 1.0) * 100.0) if (epx > 0 and cpx > 0) else 0.0
            day_chg = ((cpx / ref_prev - 1.0) * 100.0) if (ref_prev > 0 and cpx > 0) else 0.0
            w = float(p["weight_pct"])
            intraday_port_ret += (w / 100.0) * (day_chg / 100.0)
            p_exit = str(p.get("planned_exit_date") or "")[:10]
            rem_td = self.hub.count_trading_days_between(t_ctx["calendar_date"], p_exit) if len(p_exit) == 10 else None
            holdings_view.append(
                {
                    "code": c,
                    "name": str(p["name"]),
                    "market": str(p["market"]),
                    "market_label": "港股通" if p["market"] == "HK_CONNECT" else "A股",
                    "weight_pct": round(w, 2),
                    "entry_date": str(p["entry_date"]),
                    "entry_price": round(epx, 3),
                    "live_price": round(cpx, 3),
                    "day_change_pct": round(day_chg, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "pnl_contribution_pct": round((w / 100.0) * pnl_pct, 3),
                    "planned_exit_date": p_exit or "--",
                    "remaining_trading_days": rem_td,
                    "strategy_id": str(p["strategy_id"]),
                    "strategy_label": STRATEGY_LABELS_CN.get(str(p["strategy_id"]), str(p["strategy_id"])),
                }
            )

        curve = [
            {
                "date": str(r["trade_date"]),
                "nav": round(float(r["nav"]), 4),
                "hs300_nav": round(float(r["hs300_nav"]), 4),
                "sh_index_nav": round(float(r.get("sh_index_nav") or 1.0), 4),
                "excess_nav": round(float(r["excess_nav"]), 4),
                "excess_sh_nav": round(float(r.get("excess_sh_nav") or (float(r["nav"]) / max(float(r.get("sh_index_nav") or 1.0), 1e-6))), 4),
                "daily_ret_pct": round(float(r["daily_ret_pct"]), 2),
                "hs300_ret_pct": round(float(r["hs300_ret_pct"]), 2),
                "sh_index_ret_pct": round(float(r.get("sh_index_ret_pct") or 0.0), 2),
                "hs300_close": round(float(r.get("hs300_close") or 0.0), 2),
                "sh_index_close": round(float(r.get("sh_index_close") or 0.0), 2),
                "invested_pct": round(float(r["invested_pct"]), 1),
                "is_live_intraday": False,
            }
            for r in nav_rows
        ]

        # Append live intraday mark-to-market point if open trading day & not yet settled
        is_live_intraday = bool(
            t_ctx["is_today_trading_day"]
            and t_ctx["calendar_date"] > str(last_nav_row["trade_date"])[:10]
            and t_ctx["market_session"] in ("TRADING_AM", "LUNCH_BREAK", "TRADING_PM")
        )
        cur_nav = float(last_nav_row["nav"])
        cur_hs_nav = float(last_nav_row["hs300_nav"])
        cur_sh_nav = float(last_nav_row.get("sh_index_nav") or 1.0)
        cur_hs_close = float(last_nav_row.get("hs300_close") or live_hs300)
        cur_sh_close = float(last_nav_row.get("sh_index_close") or live_sh)

        if is_live_intraday:
            cal_iso = str(t_ctx["calendar_date"])
            p300 = self.hub.parse_quote_datetime_bj(idx_q_300)
            psh = self.hub.parse_quote_datetime_bj(idx_q_sh)
            # Only apply intraday index move when quote timestamp matches today (or has no timestamp in mock tests)
            hs_live_valid = (p300 is None) or (p300[0] == cal_iso)
            sh_live_valid = (psh is None) or (psh[0] == cal_iso)
            prev_hs = float(last_nav_row.get("hs300_close") or live_hs300)
            prev_sh = float(last_nav_row.get("sh_index_close") or live_sh)
            hs_day = ((live_hs300 / prev_hs - 1.0) if (hs_live_valid and prev_hs > 0) else 0.0)
            sh_day = ((live_sh / prev_sh - 1.0) if (sh_live_valid and prev_sh > 0) else 0.0)
            cur_nav = cur_nav * (1.0 + intraday_port_ret)
            cur_hs_nav = cur_hs_nav * (1.0 + hs_day)
            cur_sh_nav = cur_sh_nav * (1.0 + sh_day)
            cur_hs_close = live_hs300 if hs_live_valid else prev_hs
            cur_sh_close = live_sh if sh_live_valid else prev_sh
            curve.append(
                {
                    "date": f"{cal_iso} (盘中)",
                    "nav": round(cur_nav, 4),
                    "hs300_nav": round(cur_hs_nav, 4),
                    "sh_index_nav": round(cur_sh_nav, 4),
                    "excess_nav": round(cur_nav / max(cur_hs_nav, 1e-6), 4),
                    "excess_sh_nav": round(cur_nav / max(cur_sh_nav, 1e-6), 4),
                    "daily_ret_pct": round(intraday_port_ret * 100.0, 2),
                    "hs300_ret_pct": round(hs_day * 100.0, 2),
                    "sh_index_ret_pct": round(sh_day * 100.0, 2),
                    "hs300_close": round(cur_hs_close, 2),
                    "sh_index_close": round(cur_sh_close, 2),
                    "invested_pct": round(state["invested_pct"], 1),
                    "is_live_intraday": True,
                }
            )

        # Compute performance summary metrics
        nav_vals = [c["nav"] for c in curve] or [1.0]
        peak = nav_vals[0]
        max_dd = 0.0
        for v in nav_vals:
            peak = max(peak, v)
            dd = (v / peak - 1.0) * 100.0 if peak > 0 else 0.0
            max_dd = min(max_dd, dd)

        tot_ret_pct = (cur_nav - 1.0) * 100.0
        hs_ret_pct = (cur_hs_nav - 1.0) * 100.0
        sh_ret_pct = (cur_sh_nav - 1.0) * 100.0
        ex_ret_pct = tot_ret_pct - hs_ret_pct
        ex_sh_ret_pct = tot_ret_pct - sh_ret_pct
        n_days = max(0, len(nav_rows) - 1) + (1 if is_live_intraday else 0)
        ann_ret_pct = ((cur_nav ** (252.0 / n_days) - 1.0) * 100.0) if n_days >= 5 else tot_ret_pct

        closed_sells = [t for t in trade_rows if t["action"] == "SELL" and t.get("realized_pnl_pct") is not None]
        win_cnt = sum(1 for t in closed_sells if float(t["realized_pnl_pct"]) > 0)
        win_rate = round((win_cnt / len(closed_sells)) * 100.0, 1) if closed_sells else None

        combined_metrics = {
            "current_nav": round(cur_nav, 4),
            "hs300_nav": round(cur_hs_nav, 4),
            "sh_index_nav": round(cur_sh_nav, 4),
            "excess_nav": round(cur_nav / max(cur_hs_nav, 1e-6), 4),
            "excess_sh_nav": round(cur_nav / max(cur_sh_nav, 1e-6), 4),
            "hs300_close": round(cur_hs_close, 2),
            "sh_index_close": round(cur_sh_close, 2),
            "total_return_pct": round(tot_ret_pct, 2),
            "hs300_return_pct": round(hs_ret_pct, 2),
            "sh_index_return_pct": round(sh_ret_pct, 2),
            "excess_return_pct": round(ex_ret_pct, 2),
            "excess_sh_return_pct": round(ex_sh_ret_pct, 2),
            "annualized_return_pct": round(ann_ret_pct, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "trading_days_tracked": n_days,
            "total_trades_count": len(trade_rows),
            "closed_trades_count": len(closed_sells),
            "closed_win_rate_pct": win_rate,
            "invested_pct": state["invested_pct"],
            "ashare_available_cash_pct": state["ashare_available_cash_pct"],
            "hk_t2_locked_cash_pct": state["hk_t2_locked_cash_pct"],
        }
        inception_iso = str(nav_rows[0]["trade_date"]) if nav_rows else last_done_iso
        combined_track = {
            **TRACK_METADATA["combined"],
            "inception_date": inception_iso,
            "is_live_intraday": is_live_intraday,
            "metrics": combined_metrics,
            "nav_curve": curve,
            "current_holdings": holdings_view,
            "trade_history": trade_rows,
        }
        idx_track = self.get_track_performance("index_rebalance", now_utc=now_utc, recommendations=recommendations)
        u3_track = self.get_track_performance("u3_all_weather", now_utc=now_utc, recommendations=recommendations, u3_dashboard=u3_dashboard)

        return {
            "status": "OK",
            "inception_date": inception_iso,
            "trading_context": t_ctx,
            "is_live_intraday": is_live_intraday,
            "benchmark_data_source": "TDX官方盘后包 / 腾讯日K线与实时行情（按交易日收盘价严格对齐）",
            "metrics": combined_metrics,
            "nav_curve": curve,
            "current_holdings": holdings_view,
            "active_cash_locks": state["active_cash_locks"],
            "trade_history": trade_rows,
            "tracks": {
                "combined": combined_track,
                "index_rebalance": idx_track,
                "u3_all_weather": u3_track,
            },
            "strategy_expectations": STRATEGY_ANNUAL_EXPECTATIONS,
            "score_refresh_status": self._build_score_refresh_status(now_utc=now_utc, u3_dashboard=u3_dashboard),
        }

    # ── Core Actionable Daily Order Sheet Builder ────────────────────────────
    def build_daily_order_sheet(
        self,
        recommendations: List[Dict[str, Any]],
        now_utc: Optional[datetime] = None,
        auto_settle: bool = True,
        u3_dashboard: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generates a single, zero-clutter executable order sheet for the next trading day
        (or today before 15:00 BJ on an open trading day), with automatic post-close autopilot
        settlement, explicit `预计资金占用` & `预计年化收益率` on every BUY order, and strict
        Hong Kong Stock Connect T+2 settlement cash protection.
        """
        if auto_settle:
            try:
                self.settle_completed_trading_day(recommendations, now_utc=now_utc)
            except Exception:
                pass

        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        action_iso = str(t_ctx["target_action_date"])
        action_wk = str(t_ctx["target_weekday_cn"])
        scope_label = str(t_ctx["action_scope_label"])

        state = self.get_portfolio_state(action_iso)
        held_positions = list(state["positions"])
        held_by_code = {str(p["code"]): p for p in held_positions}
        ashare_cash = float(state["ashare_available_cash_pct"])
        hk_locked_cash = float(state["hk_t2_locked_cash_pct"])
        active_locks = list(state["active_cash_locks"])

        # Active CSI semi-annual cycle timing (exact trading calendar)
        cyc = self.registry.get_active_or_next_cycle(action_iso)
        cid = str(cyc.get("cycle_id", ""))
        ann_str = str(cyc.get("announce_date") or action_iso)[:10]
        e0_str = str(cyc.get("rebalance_close_date") or action_iso)[:10]
        eff_str = str(cyc.get("effective_date") or action_iso)[:10]
        ann_next_str = self.hub.get_next_trading_day(ann_str, include_self=False)
        ann_next_2_str = self.hub.shift_trading_days(ann_next_str, 1)
        e5_str = self.hub.shift_trading_days(e0_str, -5)
        e4_str = self.hub.shift_trading_days(e0_str, -CSI_POST_ANNOUNCE_SWAP_STOP_BEFORE_E)
        e3_str = self.hub.shift_trading_days(e0_str, -3)
        e2_str = self.hub.shift_trading_days(e0_str, -2)
        # Empirically verified in EXP 1 (18 cycles): Ann-8 outperforms Ann-15/Ann-10 on NVA vs O6 (+27.2% cap-ann excess)
        ambush_start_str = self.hub.shift_trading_days(ann_str, -8)

        hs_sched = self.registry.get_index_next_rebalance("HSTECH", ref_date=action_iso, hub=self.hub)
        hs_e0 = str(hs_sched["rebalance_close_date"])
        hs_unlock_if_sold_e0 = self.hub.shift_trading_days(hs_e0, 2)

        recs_by_code = {str(r["code"]): r for r in recommendations}
        sell_orders: List[Dict[str, Any]] = []
        buy_orders: List[Dict[str, Any]] = []
        hold_positions: List[Dict[str, Any]] = []
        sold_codes: set[str] = set()
        freed_ashare_cash = 0.0
        new_hk_t2_lock_pct = 0.0

        def _score_and_range(rec: Optional[Dict[str, Any]], fallback_score: float = 80.0, fallback_range: str = "-5.0% ~ +8.0%", fallback_win: float = 60.0) -> Dict[str, Any]:
            if not rec:
                return {
                    "quant_score": round(float(fallback_score), 1),
                    "return_interval_label": fallback_range,
                    "return_interval_win_pct": round(float(fallback_win), 1),
                }
            sc = float(rec.get("final_score") or rec.get("quant_score") or rec.get("strategy_scientific_score") or fallback_score)
            sf = rec.get("scenario_forecast") or {}
            inc = sf.get("included") or sf.get("normal") or {}
            lo = inc.get("ci90_low_pct")
            hi = inc.get("ci90_high_pct")
            wr = inc.get("win_rate_pct")
            if lo is not None and hi is not None:
                rng = f"{float(lo):+.1f}% ~ {float(hi):+.1f}% (90%区间)"
            else:
                rng = fallback_range
            return {
                "quant_score": round(sc, 1),
                "return_interval_label": rng,
                "return_interval_win_pct": round(float(wr) if wr is not None else fallback_win, 1),
            }

        def _occupancy_fields(planned_exit: str, market: str, exp_ret_pct: float, default_tdays: int = 15) -> Dict[str, Any]:
            is_hk = market == "HK_CONNECT"
            if len(planned_exit) == 10 and planned_exit >= action_iso:
                hold_td = max(1, self.hub.count_trading_days_between(action_iso, planned_exit))
                hold_cal = max(1, (date.fromisoformat(planned_exit) - date.fromisoformat(action_iso)).days)
            else:
                hold_td = default_tdays
                hold_cal = int(round(default_tdays * 1.45))
            # True A-share capital occupancy includes +2 trading days settlement lock for HK Stock Connect!
            occ_td = hold_td + (2 if is_hk else 0)
            occ_cal = hold_cal + (3 if is_hk else 0)
            occ_label = (
                f"{hold_td}+2={occ_td} 交易日 (约{occ_cal}天·含港股通T+2)"
                if is_hk
                else f"{occ_td} 交易日 (约{occ_cal}自然日)"
            )
            ann_pct = _compute_capital_ann_pct(exp_ret_pct, occ_td)
            return {
                "expected_holding_days": occ_td,
                "expected_holding_cal_days": occ_cal,
                "capital_occupancy_label": occ_label,
                "expected_return_pct": round(float(exp_ret_pct), 2),
                "capital_annualized_return_pct": ann_pct,
            }

        def _queue_sell(
            pos: Dict[str, Any],
            sell_pct: float,
            reason: str,
            timing: str = "开盘/盘中分批卖出",
            score_override: Optional[float] = None,
            expected_return_override: Optional[float] = None,
        ) -> None:
            nonlocal freed_ashare_cash, new_hk_t2_lock_pct
            w = round(min(float(pos["weight_pct"]), max(0.0, sell_pct)), 2)
            if w <= 0.1:
                return
            is_hk = pos["market"] == "HK_CONNECT"
            unlock_d = self.hub.shift_trading_days(action_iso, 2) if is_hk else action_iso
            if is_hk:
                new_hk_t2_lock_pct += w
                settle_note = f"⚠️ 港股通卖出资金 T+2 ({unlock_d}) 才可买A股（期间仅可复投港股通）"
            else:
                freed_ashare_cash += w
                settle_note = "A股卖出资金当日立即可用于买入A股"
            rec_ref = recs_by_code.get(str(pos["code"]))
            sid = str(pos.get("strategy_id") or "")
            p_exit = str(pos.get("planned_exit_date") or "")[:10]

            raw_sc = score_override
            if raw_sc is None and rec_ref:
                raw_sc = rec_ref.get("final_score") if rec_ref.get("final_score") is not None else rec_ref.get("quant_score")
            q_score = round(float(raw_sc), 1) if raw_sc is not None else None

            raw_ev = expected_return_override
            if raw_ev is None and rec_ref:
                raw_ev = rec_ref.get("expected_return_pct")
            exp_ret = round(float(raw_ev), 2) if raw_ev is not None else None

            cap_ann: Optional[float] = None
            if exp_ret is not None:
                _, _, def_hd, _, _ = STRATEGY_EMPIRICAL_DEFAULTS.get(sid, (2.0, 15.0, 80.0, "-6.0% ~ +12.0%", 60.0))
                cap_ann = _occupancy_fields(p_exit, str(pos["market"]), exp_ret, default_tdays=int(def_hd))["capital_annualized_return_pct"]

            is_official_sell = bool(
                rec_ref and (rec_ref.get("is_official_confirmed") or (rec_ref.get("extra") or {}).get("is_official_announced"))
            )
            mf_sell = _extract_modal_fields(rec_ref if rec_ref else None, is_official_default=is_official_sell)
            sell_item: Dict[str, Any] = {
                "code": str(pos["code"]),
                "name": str(pos["name"]),
                "market": str(pos["market"]),
                "market_label": "港股通" if is_hk else "A股",
                "action_label": "全清卖出" if w >= float(pos["weight_pct"]) - 0.5 else f"减仓 {w:g}%",
                "sell_weight_pct": w,
                "current_weight_pct": round(float(pos["weight_pct"]), 2),
                "current_price": float((rec_ref or {}).get("current_price") or pos.get("entry_price") or 0.0),
                "timing": timing,
                "reason": reason,
                "settlement_note": settle_note,
                "ashare_unlock_date": unlock_d,
                "strategy_id": sid,
                "strategy_label": STRATEGY_LABELS_CN.get(sid, sid),
                "score_basis_label": "全站统一期望口径",
                "quant_score": q_score,
                "expected_return_pct": exp_ret,
                "capital_annualized_return_pct": cap_ann,
                "planned_exit_date": p_exit,
                **mf_sell,
            }
            if rec_ref:
                sr_sell = _score_and_range(rec_ref, q_score if q_score is not None else 0.0)
                sell_item["return_interval_label"] = sr_sell["return_interval_label"]
                sell_item["return_interval_win_pct"] = sr_sell["return_interval_win_pct"]
            sell_orders.append(sell_item)
            if w >= float(pos["weight_pct"]) - 0.5:
                sold_codes.add(str(pos["code"]))

        in_csi_campaign = ambush_start_str <= action_iso <= e0_str
        off_300_adds, off_500_adds, off_1000_adds, off_confirmed_all = (
            self._load_official_confirmed_sets(cid)
            if (in_csi_campaign and action_iso > ann_str)
            else (set(), set(), set(), set())
        )

        # ── Step 1: Universal Expiry, Post-Announce Stop-Mistake & Veto Sell Checks ──
        for p in held_positions:
            c = str(p["code"])
            rec_ref = recs_by_code.get(c)
            p_exit = str(p.get("planned_exit_date") or "")[:10]
            if off_300_adds and p["strategy_id"] == "csi_index_rebalance" and c not in (off_300_adds | off_500_adds):
                _queue_sell(p, float(p["weight_pct"]), "中证官方名单已公布：该股意外落选，开盘无条件卖出止错", "开盘全清止错")
            elif rec_ref and str(rec_ref.get("direction")) == "VETOED_AVOID":
                _queue_sell(p, float(p["weight_pct"]), "触发排雷一票否决，无条件清仓避险", "开盘卖出")
            elif p_exit and action_iso > p_exit and p["strategy_id"] in (
                "csi_index_rebalance",
                "csi1000_rebalance_flow",
                "index_weight_adjust",
                "hstech_weight_cap",
            ):
                _queue_sell(p, float(p["weight_pct"]), f"已越过计划退出日 ({p_exit})，事件兑现结束立即清仓释放资金", "开盘全清")
            elif p["market"] == "HK_CONNECT" and p["strategy_id"] == "hstech_weight_cap" and p_exit == action_iso:
                _queue_sell(p, float(p["weight_pct"]), f"恒生科技调权执行日 E-0 ({p_exit})，收盘前兑现（卖出资金 T+2 解锁买A股）", "盘中/尾盘全清")

        cached_u3_dash = u3_dashboard if u3_dashboard is not None else self._load_cached_u3_dashboard()
        # ── Step 2: Regime-Specific Target Portfolio & Orders ────────────────
        regime_code = "OFF_SEASON_CALENDAR_ETF"
        regime_label = "常年全天候·法定日历宽基轮动"
        target_reserve_cash_pct = 0.0
        hk_t2_guard_note = ""
        next_milestone = ""
        hk_conflicts_with_ashare = (ambush_start_str <= hs_e0 <= e0_str) or (ambush_start_str <= hs_unlock_if_sold_e0 <= e0_str)
        hs_e1_thu = self.hub.get_prev_trading_day(hs_e0, include_self=False)

        def _csi_marginal_hurdle(require_confirmed: bool = False) -> float:
            cands_h = [
                r
                for r in recommendations
                if r.get("strategy_id") in ("csi_index_rebalance", "csi1000_rebalance_flow")
                and "BUY" in str(r.get("direction", ""))
                and float(r.get("risk_penalty", 0.0)) < 4.0
                and (
                    (not require_confirmed)
                    or (not off_confirmed_all)
                    or (str(r["code"]) in off_confirmed_all)
                    or bool((r.get("extra") or {}).get("is_official_announced"))
                )
            ]
            cands_h.sort(key=_rec_score_key, reverse=True)
            if not cands_h:
                return 78.0
            k_ref = min(CSI_MAX_STOCKS - 1, len(cands_h) - 1)
            return round(float(cands_h[k_ref].get("final_score") or cands_h[k_ref].get("quant_score") or 78.0), 1)

        def _emit_meritocratic_hk(
            hurdle_score: float,
            max_hk_budget: float,
            avail_ashare_cash: float,
            stage_tag: str,
            reason_prefix: str = "港股通跨市场择优（已扣92bp双边费与T+2占资，净评分跑赢当前A股门槛）",
        ) -> Tuple[float, List[Dict[str, Any]]]:
            """
            Meritocratically allocates HK Connect BUY picks whenever net unified score beats `hurdle_score`.
            Returns (ashare_cash_consumed_pct, qualified_hk_candidates).
            """
            if action_iso >= hs_e0:
                return 0.0, []
            hk_cands = [
                r
                for r in recommendations
                if r.get("strategy_id") == "hstech_weight_cap"
                and r.get("event_type") in ("HSTECH_WEIGHT_CAP_UP", "HSTECH_ADD")
                and "BUY" in str(r.get("direction", ""))
                and float(r.get("risk_penalty", 0.0)) < 4.0
                and float(r.get("final_score") or r.get("quant_score") or 0.0) >= hurdle_score
            ]
            hk_cands.sort(key=_rec_score_key, reverse=True)
            hk_cands = hk_cands[:2]
            if not hk_cands:
                return 0.0, []

            held_hk_pct_now = sum(
                float(p["weight_pct"])
                for p in held_positions
                if str(p["code"]) not in sold_codes and p["market"] == "HK_CONNECT"
            )
            if held_hk_pct_now >= max_hk_budget - 5.0:
                return 0.0, hk_cands

            new_hk = [r for r in hk_cands if str(r["code"]) not in held_by_code or str(r["code"]) in sold_codes]
            if not new_hk:
                return 0.0, hk_cands

            cur_slots = len([p for p in held_positions if str(p["code"]) not in sold_codes]) + len(buy_orders)
            free_slots = max(0, 5 - cur_slots)
            if free_slots <= 0:
                return 0.0, hk_cands
            new_hk = new_hk[:free_slots]

            total_deployable_hk = round(max(0.0, avail_ashare_cash + hk_locked_cash), 2)
            alloc_hk = round(min(max_hk_budget - held_hk_pct_now, total_deployable_hk), 1)
            if alloc_hk < 8.0:
                return 0.0, hk_cands

            conv_hk = _conviction_weight_targets(new_hk, avail_pct=alloc_hk, max_cap_steady=25.0, max_cap_high_vol=25.0)
            bought_tot = 0.0
            for r in new_hk:
                c_hk = str(r["code"])
                each_hk = round(float(conv_hk.get(c_hk) or (alloc_hk / len(new_hk))), 1)
                if each_hk < 5.0:
                    continue
                sp_hk = r.get("sell_plan") or {}
                ex_hk = r.get("extra") or {}
                p_exit_hk = str(sp_hk.get("target_exit_date") or hs_e1_thu)[:10]
                unlock_hk = self.hub.shift_trading_days(p_exit_hk, 2)
                hk_hold_d = int(ex_hk.get("canonical_hk_hold_days") or sp_hk.get("expected_holding_days") or 7)
                occ = _occupancy_fields(p_exit_hk, "HK_CONNECT", float(r.get("expected_return_pct") or 2.16), default_tdays=hk_hold_d)
                sr = _score_and_range(r, 76.0, str(ex_hk.get("return_interval_label") or "-5.5% ~ +12.5% (80%区间)"), float(ex_hk.get("empirical_win_rate_pct") or 66.7))
                cur_hk_px = float(r.get("current_price") or 0.0)
                lim_hk_px = float(r.get("suggested_buy_limit_price") or ex_hk.get("suggested_buy_limit_price") or (round(cur_hk_px * 1.02, 2) if cur_hk_px > 0 else 0.0))
                buy_orders.append(
                    {
                        "code": c_hk,
                        "name": str(r["name"]),
                        "market": "HK_CONNECT",
                        "market_label": "港股通",
                        "action_label": f"买入 {each_hk:g}%",
                        "buy_weight_pct": each_hk,
                        "target_weight_pct": each_hk,
                        "current_price": cur_hk_px,
                        "suggested_buy_limit_price": lim_hk_px or None,
                        "gap_up_score_rule": str(r.get("gap_up_score_rule") or (f"建议最高买入限价 HK${lim_hk_px:.2f}（防高开追高）" if lim_hk_px > 0 else "")),
                        "risk_tier_code": str(r.get("risk_tier_code") or "HIGH_BETA_AGGRESSIVE"),
                        "risk_tier_badge": str(r.get("risk_tier_badge") or "⚡ 高弹性·高波动"),
                        "plain_tag": f"{reason_prefix} (门槛 {hurdle_score:.1f}分)",
                        "strategy_id": "hstech_weight_cap",
                        "event_type": str(r.get("event_type") or "HSTECH_WEIGHT_CAP_UP"),
                        "stage_tag": stage_tag,
                        "timing": str(r.get("entry_window") or "港股通限价买入"),
                        "planned_exit_date": p_exit_hk,
                        "reason": str(r.get("rationale") or f"恒生科技季检 (权重+{r.get('est_weight_delta_pct', 0):.2f}% · {reason_prefix})"),
                        "settlement_note": f"⚠️ 港股通 {p_exit_hk} 卖出后资金 T+2 ({unlock_hk}) 才可买 A 股（期内可 T+0 复投港股通）",
                        **occ,
                        **sr,
                    }
                )
                bought_tot += each_hk
            ashare_consumed = round(max(0.0, bought_tot - hk_locked_cash), 2)
            return ashare_consumed, hk_cands

        if in_csi_campaign and action_iso <= ann_str:
            # EXP 2 verified: Keep existing O6 holdings in the 30% Stage-1 reserve instead of forcing dead idle cash (+0.35%~+0.53%/cycle)
            kept_u3_reserve_pct = 0.0
            u3_holds_now = [p for p in held_positions if str(p["code"]) not in sold_codes and p["strategy_id"] == "u3_midsmall_multifactor"]
            for p in held_positions:
                if str(p["code"]) not in sold_codes and p["strategy_id"] == "calendar_style_rotation":
                    _queue_sell(p, float(p["weight_pct"]), f"进入 {cid} 沪深300调仓潜伏窗，切换宽基ETF至高赔率指数调仓主仓", "开盘/早盘卖出")
            if u3_holds_now:
                # Retain highest-scoring O6 holdings up to 30% as active Stage-1 reserve, liquidate excess to fund 70% CSI ambush
                u3_ranked = sorted(
                    u3_holds_now,
                    key=lambda p: float((recs_by_code.get(str(p["code"])) or {}).get("final_score") or float(p.get("weight_pct") or 0.0)),
                    reverse=True,
                )
                for p in u3_ranked:
                    pw = float(p["weight_pct"])
                    if kept_u3_reserve_pct + pw <= 30.5:
                        kept_u3_reserve_pct += pw
                    elif kept_u3_reserve_pct < 30.0:
                        keep_w = round(30.0 - kept_u3_reserve_pct, 1)
                        kept_u3_reserve_pct += keep_w
                        _queue_sell(p, round(pw - keep_w, 1), f"进入 {cid} 潜伏窗：保留 {keep_w:g}% O6底仓作Stage-1滚动收益(+0.35%/期)，减仓多余头寸备70%主仓", "开盘/早盘卖出")
                    else:
                        _queue_sell(p, pw, f"进入 {cid} 沪深300调仓潜伏窗（仅留最多30% O6作机动储备），切出腾挪70%指数调仓主仓", "开盘/早盘卖出")

            regime_code = "CSI_STAGE_1_AMBUSH"
            target_reserve_cash_pct = round(max(0.0, 30.0 - kept_u3_reserve_pct), 1)
            if kept_u3_reserve_pct > 0.5:
                regime_label = f"{cid} 沪深300调仓潜伏期（70%主仓 + {kept_u3_reserve_pct:g}% O6活水机动备战官宣·实证+0.35%/期）"
            else:
                regime_label = f"{cid} 沪深300调仓潜伏期（70%主仓 + 30%留现金等官宣）"
            next_milestone = f"{ann_str} (周五盘后) 中证官方公布名单 → 15:00后系统自动结算并生成 {ann_next_str} 止错与 30% 弹药加仓指令"

            held_stage1_pct = sum(
                float(p["weight_pct"])
                for p in held_positions
                if str(p["code"]) not in sold_codes and p["strategy_id"] == "csi_index_rebalance"
            )
            avail_for_stage1 = round(max(0.0, ashare_cash + freed_ashare_cash - target_reserve_cash_pct), 2)
            csi_hurdle_s1 = _csi_marginal_hurdle(require_confirmed=False) + 0.5
            hk_used_s1, hk_wins_s1 = _emit_meritocratic_hk(
                csi_hurdle_s1,
                max_hk_budget=25.0,
                avail_ashare_cash=avail_for_stage1,
                stage_tag="STAGE_1_HK_MERIT",
                reason_prefix="港股通净分超越潜伏期沪深300边际门槛",
            )
            avail_for_stage1 = round(max(0.0, avail_for_stage1 - hk_used_s1), 2)
            if hk_used_s1 > 0 or hk_wins_s1:
                hk_t2_guard_note = (
                    f"港股通择优机制触发：即使在 {cid} 调仓期，港股通在扣除92bp+T+2占资(-0.26%重叠成本)后仍跑赢A股门槛 ({csi_hurdle_s1:.1f}分)，"
                    f"已自动配置港股通（卖出后 {hs_unlock_if_sold_e0} 解锁回A股）。"
                )
            else:
                hk_t2_guard_note = (
                    f"港股通与A股统一期望竞价：扣除92bp与T+2锁金({hs_e0}→{hs_unlock_if_sold_e0})后，当前港股通未超越 {cid} 潜伏门槛 ({csi_hurdle_s1:.1f}分)，"
                    "故资金优中选优保留在A股70%主仓+30%机动弹药。"
                )

            if held_stage1_pct < 55.0 and avail_for_stage1 >= 8.0:
                for r, alloc_w, rsn in _select_csi_stage1_plan(recommendations, held_by_code, avail_for_stage1):
                    occ = _occupancy_fields(e0_str, "A_SHARE", float(r.get("expected_return_pct") or 2.5))
                    sr = _score_and_range(r, 85.0, "-9.4% ~ +24.0% (90%区间)", 60.5)
                    mf = _extract_modal_fields(r, is_official_default=False)
                    buy_orders.append(
                        {
                            "code": str(r["code"]),
                            "name": str(r["name"]),
                            "market": "A_SHARE",
                            "market_label": "A股",
                            "action_label": f"新买入 {alloc_w:g}%",
                            "is_add_on": False,
                            "existing_weight_pct": 0.0,
                            "buy_weight_pct": alloc_w,
                            "target_weight_pct": alloc_w,
                            "current_price": float(r.get("current_price") or 0.0),
                            "strategy_id": "csi_index_rebalance",
                            "event_type": str(r.get("event_type") or "FRESH_CSI300_ADD"),
                            "stage_tag": "STAGE_1_AMBUSH",
                            "timing": "盘中分批限价买入（不追涨停）",
                            "planned_exit_date": e0_str,
                            "reason": rsn,
                            "settlement_note": "A股 T+1，事件策略不设盘中固定止损",
                            **occ,
                            **sr,
                            **mf,
                        }
                    )

        elif in_csi_campaign and action_iso <= e3_str:
            is_snipe = action_iso <= ann_next_2_str
            regime_code = "CSI_STAGE_2_SNIPE" if is_snipe else "CSI_STAGE_3_HOLD_AND_WEIGHT"
            regime_label = (
                f"{cid} 官方名单已锁定·按实时赔率精选/换强（最多{CSI_MAX_STOCKS}只）"
                if is_snipe
                else f"{cid} 持有换强与靠档加餐窗（E-{CSI_POST_ANNOUNCE_SWAP_STOP_BEFORE_E}前落后期望≥{CSI_POST_ANNOUNCE_SWAP_EV_GAP:.1f}%可换高赔率300确认股；E-5~E-3 靠档）"
            )
            target_reserve_cash_pct = 0.0
            next_milestone = f"{e5_str} 靠档加餐窗；{e2_str}~{e0_str} 统一分批全清收割"

            prior_swaps = self._count_cycle_post_announce_swaps(ann_str, action_iso, track_id=None)
            for pos, tgt, h_ev, ev_gap in _select_csi_post_announce_swaps(
                recommendations,
                held_positions,
                sold_codes,
                off_confirmed_all,
                action_iso,
                ann_str,
                e4_str,
                self.hub,
                off_300_adds=off_300_adds,
                prior_cycle_swaps=prior_swaps,
            ):
                rec_h = recs_by_code.get(str(pos["code"])) or {}
                ex10_h = float(rec_h.get("recent_10d_excess_pct") or (rec_h.get("extra") or {}).get("recent_10d_excess_pct") or 0.0)
                t_ev = float(tgt.get("expected_return_pct") or 0.0)
                _queue_sell(
                    pos,
                    float(pos["weight_pct"]),
                    (
                        f"官宣后换强（17期实证正优化）：近10日相对沪深300 {ex10_h:+.1f}%、剩余期望仅 {h_ev:+.2f}%，"
                        f"落后沪深300确认标的 {tgt['code']}{tgt['name']}({t_ev:+.2f}%) 达 +{ev_gap:.2f}%，卖出切向高赔率300确认股"
                    ),
                    "09:31–09:45 开盘/早盘限价卖出换强",
                )

            avail_now = round(max(0.0, ashare_cash + freed_ashare_cash), 2)
            csi_hurdle_s2 = _csi_marginal_hurdle(require_confirmed=True) + 0.5
            # If cash is tight, allow an exceptional HK BUY beating weakest CSI holding by >=1.5 pts to rotate one slot
            if avail_now < 12.0 and action_iso < hs_e0:
                best_hk_rec = next(
                    (
                        r
                        for r in sorted(
                            [
                                r
                                for r in recommendations
                                if r.get("strategy_id") == "hstech_weight_cap"
                                and r.get("event_type") in ("HSTECH_WEIGHT_CAP_UP", "HSTECH_ADD")
                                and "BUY" in str(r.get("direction", ""))
                                and float(r.get("risk_penalty", 0.0)) < 4.0
                            ],
                            key=_rec_score_key,
                            reverse=True,
                        )
                        if str(r["code"]) not in held_by_code or str(r["code"]) in sold_codes
                    ),
                    None,
                )
                if best_hk_rec is not None:
                    hk_sc_top = float(best_hk_rec.get("final_score") or best_hk_rec.get("quant_score") or 0.0)
                    csi_kept = [
                        p
                        for p in held_positions
                        if str(p["code"]) not in sold_codes
                        and p.get("market") == "A_SHARE"
                        and p.get("strategy_id") in ("csi_index_rebalance", "csi1000_rebalance_flow")
                    ]
                    if csi_kept and hk_sc_top >= csi_hurdle_s2:
                        weak_pos = min(
                            csi_kept,
                            key=lambda p: float((recs_by_code.get(str(p["code"])) or {}).get("final_score") or 80.0),
                        )
                        weak_sc = float((recs_by_code.get(str(weak_pos["code"])) or {}).get("final_score") or 80.0)
                        if hk_sc_top >= weak_sc + 1.5:
                            _queue_sell(
                                weak_pos,
                                min(25.0, float(weak_pos["weight_pct"])),
                                f"跨市场择优换仓：港股通 {best_hk_rec['code']}{best_hk_rec['name']} 净分({hk_sc_top:.1f})领先在持A股({weak_sc:.1f})达 +{hk_sc_top - weak_sc:.1f}分",
                                "09:31–09:45 开盘/早盘卖出腾挪港股通配额",
                            )
                            avail_now = round(max(0.0, ashare_cash + freed_ashare_cash), 2)

            hk_used_s2, hk_wins_s2 = _emit_meritocratic_hk(
                csi_hurdle_s2,
                max_hk_budget=25.0,
                avail_ashare_cash=avail_now,
                stage_tag="STAGE_2_HK_MERIT",
                reason_prefix="港股通净分超越官宣期A股调仓门槛",
            )
            avail_now = round(max(0.0, avail_now - hk_used_s2), 2)
            if hk_used_s2 > 0 or hk_wins_s2:
                hk_t2_guard_note = (
                    f"港股通跨市场择优生效：恒生科技标的在扣92bp与T+2重叠成本后仍超越 {cid} 门槛 ({csi_hurdle_s2:.1f}分)，"
                    f"已分配港股通仓位（卖出后 {hs_unlock_if_sold_e0} 解锁买A股）。"
                )
            else:
                hk_t2_guard_note = (
                    f"统一期望择优：当前无港股通候选得分超越 {cid} 官宣期A股门槛 ({csi_hurdle_s2:.1f}分)，A股可用现金优先投向更高赔率官方名单股。"
                )

            for r, alloc_w, is_add_on, cur_w in _select_csi_stage2_allocations(
                recommendations, held_positions, sold_codes, off_confirmed_all, avail_now, off_300_adds=off_300_adds
            ):
                occ = _occupancy_fields(e0_str, "A_SHARE", float(r.get("expected_return_pct") or 2.2), default_tdays=9)
                sr = _score_and_range(r, 82.0, "-8.0% ~ +18.0% (90%区间)", 60.0)
                mf = _extract_modal_fields(r, is_official_default=True)
                target_w = round(cur_w + alloc_w, 1)
                act_lbl = f"加仓 +{alloc_w:g}%" if is_add_on else f"新买入 {alloc_w:g}%"
                tgt_lbl = f"现有 {cur_w:g}% → 目标 {target_w:g}%" if is_add_on else f"目标仓位 {target_w:g}%"
                why_short = mf["plain_tag"] or (f"跨指数资金 {mf['cross_index_flow_summary']}" if mf["cross_index_flow_summary"] else "官方名单确认纳入，按剩余赔率靠前")
                buy_orders.append(
                    {
                        "code": str(r["code"]),
                        "name": str(r["name"]),
                        "market": "A_SHARE",
                        "market_label": "A股",
                        "action_label": act_lbl,
                        "target_weight_label": tgt_lbl,
                        "is_add_on": is_add_on,
                        "existing_weight_pct": cur_w,
                        "buy_weight_pct": alloc_w,
                        "target_weight_pct": target_w,
                        "current_price": float(r.get("current_price") or 0.0),
                        "strategy_id": str(r.get("strategy_id")),
                        "event_type": str(r.get("event_type") or ""),
                        "stage_tag": "STAGE_2_SNIPE" if is_snipe else "STAGE_3_ROTATE",
                        "timing": "开盘/盘中限价买入（不追涨停）",
                        "planned_exit_date": e0_str,
                        "reason": f"✅ 官方名单确认（{why_short}）",
                        "settlement_note": "A股 T+1，持有至 E-2~E-0 统一收割",
                        **occ,
                        **sr,
                        **mf,
                    }
                )
                avail_now = round(max(0.0, avail_now - alloc_w), 2)

            if e5_str <= action_iso <= e3_str and avail_now >= 10.0:
                wt_cands = [
                    r
                    for r in recommendations
                    if r.get("strategy_id") == "index_weight_adjust"
                    and str(r["code"]) not in held_by_code
                    and "BUY" in str(r.get("direction", ""))
                ][:2]
                if wt_cands:
                    each_w = round(min(12.0, avail_now / len(wt_cands)), 1)
                    for r in wt_cands:
                        occ = _occupancy_fields(e0_str, "A_SHARE", float(r.get("expected_return_pct") or 1.8), default_tdays=5)
                        sr = _score_and_range(r, 80.0, "-4.5% ~ +9.5% (90%区间)", 63.0)
                        buy_orders.append(
                            {
                                "code": str(r["code"]),
                                "name": str(r["name"]),
                                "market": "A_SHARE",
                                "market_label": "A股",
                                "action_label": f"买入 {each_w:g}%",
                                "buy_weight_pct": each_w,
                                "target_weight_pct": each_w,
                                "current_price": float(r.get("current_price") or 0.0),
                                "strategy_id": "index_weight_adjust",
                                "event_type": "WEIGHT_TIER_UP_DISPERSED",
                                "stage_tag": "STAGE_3_WEIGHT_UP",
                                "timing": "盘中限价买入（短持3~5交易日）",
                                "planned_exit_date": e0_str,
                                "reason": f"分散解禁靠档权重上调 (被动冲击 {r.get('flow_impact_days', 0):.1f}天)",
                                "settlement_note": f"与主仓同步于 {e0_str} 收盘前清仓",
                                **occ,
                                **sr,
                            }
                        )

        elif in_csi_campaign and action_iso < e2_str:
            regime_code = "CSI_STAGE_3_HOLD_AND_WEIGHT"
            regime_label = f"{cid} 持有待涨期（待收割兑现）"
            target_reserve_cash_pct = 0.0
            next_milestone = f"{e2_str} ~ {e0_str} (E-2~E-0) 自动触发统一分批全清收割指令"
            hk_t2_guard_note = "若前期有港股通卖出处于 T+2 锁定中，本阶段严格禁止挪用锁定资金买 A 股靠档股。"

        elif in_csi_campaign and action_iso <= e0_str:
            regime_code = "CSI_STAGE_4_HARVEST"
            regime_label = f"{cid} 统一收割兑现窗（E-2~E-0，截止 {e0_str} 15:00 全清！）"
            target_reserve_cash_pct = 100.0
            next_milestone = f"{eff_str} 生效后自动无缝切换接力全天候中小盘多因子 (O6) 精选 5 股"
            hk_t2_guard_note = "A股收割卖出资金当日即转为可用现金，无 T+2 锁定期。"

            for p in held_positions:
                if str(p["code"]) in sold_codes:
                    continue
                if p["strategy_id"] in ("csi_index_rebalance", "csi1000_rebalance_flow", "index_weight_adjust"):
                    if action_iso == e2_str and float(p["weight_pct"]) >= 8.0:
                        _queue_sell(p, round(float(p["weight_pct"]) * 0.5, 1), f"进入 E-2 ({e2_str}) 收割窗，先逢高锁定 50% 利润", "盘中冲高卖出50%")
                    else:
                        _queue_sell(
                            p,
                            float(p["weight_pct"]),
                            f"{'最后兑现日 E-0' if action_iso == e0_str else 'E-1 兑现峰值窗'}，必须于 {e0_str} 15:00 前全清避开生效后回吐",
                            "逢高全清（截止14:55）",
                        )

        else:
            cur_d = date.fromisoformat(action_iso)
            cur_m = cur_d.month
            month_end_d = (date(cur_d.year + 1, 1, 1) if cur_m == 12 else date(cur_d.year, cur_m + 1, 1)) - timedelta(days=1)
            month_end_td = self.hub.get_prev_trading_day(month_end_d.isoformat(), include_self=True)

            u3_top_pool = (cached_u3_dash.get("holdings") or cached_u3_dash.get("ranked_pool_35") or []) if cached_u3_dash else []
            u3_hurdle = float((u3_top_pool[min(4, len(u3_top_pool) - 1)] if u3_top_pool else {}).get("score_100") or 65.5)

            hk_used_off, hk_cands = _emit_meritocratic_hk(
                u3_hurdle + 0.5,
                max_hk_budget=25.0,
                avail_ashare_cash=round(ashare_cash + freed_ashare_cash, 2),
                stage_tag="HSTECH_QUARTERLY",
                reason_prefix="港股通恒科季检 · 扣92bp+T+2后跑赢O6",
            )
            hk_budget = 25.0 if (hk_cands and action_iso < hs_e0) else 0.0
            if hk_budget > 0:
                hk_t2_guard_note = (
                    f"非 A 股大调主窗，港股通候选评分超越全天候 O6 门槛 ({u3_hurdle:.1f}分)，"
                    f"稳健分配 {hk_budget:g}%（{hs_e1_thu} 兑现卖出后资金 T+2 解锁回 A 股，期间可 T+0 复投港股通）。"
                )
            else:
                hk_t2_guard_note = f"当前无跑赢 O6 门槛 ({u3_hurdle:.1f}分·已扣92bp双边费与T+2占资) 的港股通标的，100% 留守 A 股更优。"
            held_hk_list = [p for p in held_positions if str(p["code"]) not in sold_codes and p["market"] == "HK_CONNECT"]

            # Compare O6 top score head-to-head against monthly Calendar ETF score before defaulting (#18)
            cur_d_tmp = date.fromisoformat(action_iso)
            etf_exp_cmp = 1.35 if cur_d_tmp.month in (1, 4, 12) else (1.75 if cur_d_tmp.month == 2 else 0.50)
            etf_sc_cmp = _unified_score_from_ev(etf_exp_cmp, 20.0, 83.0)
            u3_top_sc = float((u3_top_pool[0] if u3_top_pool else {}).get("score_100") or 66.0)
            hk_slots_used = len(held_hk_list) + len([b for b in buy_orders if b["market"] == "HK_CONNECT"])
            u3_slot_cap = max(1, 5 - hk_slots_used)
            if cached_u3_dash and u3_top_pool and (u3_top_sc >= etf_sc_cmp - 1.5 or hk_budget <= 0):
                regime_code = "OFF_SEASON_U3_O6"
                regime_label = "非调仓空窗期·全天候中小盘多因子 (O6) 精选 5 股自动接力"
                for p in held_positions:
                    if str(p["code"]) not in sold_codes and p["strategy_id"] == "calendar_style_rotation":
                        _queue_sell(p, float(p["weight_pct"]), "非调仓期由全天候中小盘多因子(O6)精选5股无缝接力替代宽基ETF", "开盘/早盘卖出")

                held_u3 = [p for p in held_positions if str(p["code"]) not in sold_codes and p["strategy_id"] == "u3_midsmall_multifactor"]
                u3_codes = [str(p["code"]) for p in held_u3]
                u3_live_q = self.hub.get_live_quotes(u3_codes) if u3_codes else {}
                u3_rot = self._get_u3_strategy().evaluate_daily_rotation(
                    held_positions=held_u3,
                    dashboard=cached_u3_dash,
                    action_date=action_iso,
                    top_n=u3_slot_cap,
                    live_quotes=u3_live_q,
                )
                for sw in u3_rot.get("sell_swaps") or []:
                    pos_ref = held_by_code.get(str(sw["code"]))
                    if pos_ref and str(sw["code"]) not in sold_codes:
                        _queue_sell(
                            pos_ref,
                            float(pos_ref["weight_pct"]),
                            f"{sw.get('status_badge', '换仓建议')}：{sw.get('advice', '')}",
                            "09:31–09:45 早盘限价卖出换仓",
                            score_override=sw.get("current_score_100"),
                        )

                avail_u3_cash = round(max(0.0, ashare_cash + freed_ashare_cash - sum(b["buy_weight_pct"] for b in buy_orders if b["market"] == "A_SHARE")), 2)
                hk_buy_tot = sum(b["buy_weight_pct"] for b in buy_orders if b["market"] == "HK_CONNECT")
                avail_u3_cash = round(max(0.0, avail_u3_cash - max(0.0, hk_buy_tot - hk_locked_cash)), 2)

                u3_fills = [bf for bf in (u3_rot.get("buy_fills") or []) if str(bf["code"]) not in held_by_code or str(bf["code"]) in sold_codes]
                exit_10d = self.hub.shift_trading_days(action_iso, 10)
                if u3_fills and avail_u3_cash >= 5.0:
                    conv_u3 = _conviction_weight_targets(
                        [
                            {
                                "code": str(bf["code"]),
                                "score_100": float(bf.get("score_100") or 66.0),
                                "expected_return_pct": float(bf.get("expected_10d_excess_pct") or bf.get("expected_excess_10d_pct") or 1.02),
                                "strategy_id": "u3_midsmall_multifactor",
                                "risk_tier_code": "HIGH_BETA_AGGRESSIVE",
                            }
                            for bf in u3_fills
                        ],
                        avail_pct=min(avail_u3_cash, sum(float(bf.get("target_weight_pct") or 20.0) for bf in u3_fills)),
                        max_cap_steady=30.0,
                        max_cap_high_vol=25.0,
                    )
                    for bf in u3_fills:
                        c_bf = str(bf["code"])
                        bw = round(float(conv_u3.get(c_bf) or 0.0), 1)
                        if bw < 3.0:
                            continue
                        exp_r = float(bf.get("expected_10d_excess_pct") or bf.get("expected_excess_10d_pct") or 1.02)
                        rec_u3 = recs_by_code.get(c_bf) or {}
                        cur_bf_px = float(bf.get("close") or rec_u3.get("current_price") or 0.0)
                        lim_px_bf = float(rec_u3.get("suggested_buy_limit_price") or (round(cur_bf_px * 1.02, 2) if cur_bf_px > 0 else 0.0))
                        occ = _occupancy_fields(exit_10d, "A_SHARE", exp_r, default_tdays=10)
                        sr = {
                            "quant_score": round(float(bf.get("score_100") or 66.0), 1),
                            "return_interval_label": str(bf.get("expected_return_range_80") or "-7.0% ~ +9.5% (80%区间)"),
                            "return_interval_win_pct": 57.5,
                        }
                        buy_orders.append(
                            {
                                "code": c_bf,
                                "name": str(bf["name"]),
                                "market": "A_SHARE",
                                "market_label": "A股",
                                "action_label": f"买入 {bw:g}%",
                                "buy_weight_pct": bw,
                                "target_weight_pct": bw,
                                "current_price": cur_bf_px,
                                "suggested_buy_limit_price": lim_px_bf or None,
                                "gap_up_score_rule": str(rec_u3.get("gap_up_score_rule") or (f"次日开盘最高买入限价 ¥{lim_px_bf:.2f}（高开>2.5%防追高扣分）" if lim_px_bf > 0 else "")),
                                "risk_tier_code": str(rec_u3.get("risk_tier_code") or "HIGH_BETA_AGGRESSIVE"),
                                "risk_tier_badge": str(rec_u3.get("risk_tier_badge") or "⚡ 高弹性·高波动"),
                                "strategy_id": "u3_midsmall_multifactor",
                                "event_type": "U3_O6_DAILY_ROTATION",
                                "stage_tag": "U3_ALL_WEATHER_O6",
                                "timing": "09:31–09:45 开盘限价买入（不追涨停）",
                                "planned_exit_date": exit_10d,
                                "reason": f"O6全天候精选 Top-5 (全市场排#{bf['rank']}·{bf.get('industry','')})：{bf.get('plain_reason','')}",
                                "settlement_note": "A股 T+1；无机械价格止损，趋势延续优先持有或按O6换仓",
                                **occ,
                                **sr,
                            }
                        )
                next_milestone = f"交易日 10:30/11:35/14:30/15:15/16:20 关键节点自动重算全站评分（支持随时手动刷新）；下一次指数调仓黄金潜伏窗为 {ambush_start_str}"
            else:
                if cur_m in (1, 4, 12):
                    etf_targets = [("510300", "沪深300ETF", 100.0, 1.35, f"{cur_m}月法定披露/防守季：全仓大盘沪深300ETF (11年实证t=+4.12)")]
                elif cur_m == 2:
                    etf_targets = [("512100", "中证1000ETF", 100.0, 1.75, "2月业绩真空+春季躁动：全仓中证1000ETF (11年10年跑赢)")]
                else:
                    etf_targets = [
                        ("510300", "沪深300ETF", 50.0, 0.50, f"{cur_m}月中性月：50%大盘+50%小盘均衡底仓"),
                        ("512100", "中证1000ETF", 50.0, 0.50, f"{cur_m}月中性月：50%大盘+50%小盘均衡底仓"),
                    ]

                etf_scale = (100.0 - hk_budget) / 100.0
                target_etf_map = {code: (nm, round(w * etf_scale, 1), exp_r, rsn) for code, nm, w, exp_r, rsn in etf_targets}

                for p in held_positions:
                    c = str(p["code"])
                    if c in sold_codes or p["strategy_id"] != "calendar_style_rotation":
                        continue
                    tgt_w = target_etf_map[c][1] if c in target_etf_map else 0.0
                    if float(p["weight_pct"]) - tgt_w >= 15.0:
                        _queue_sell(p, round(float(p["weight_pct"]) - tgt_w, 1), f"法定披露日历月度切换（目标仓位 {tgt_w:g}%）", "开盘/早盘调仓卖出")

                avail_etf_cash = round(max(0.0, ashare_cash + freed_ashare_cash - sum(b["buy_weight_pct"] for b in buy_orders if b["market"] == "A_SHARE")), 2)
                hk_buy_tot = sum(b["buy_weight_pct"] for b in buy_orders if b["market"] == "HK_CONNECT")
                avail_etf_cash = round(max(0.0, avail_etf_cash - max(0.0, hk_buy_tot - hk_locked_cash)), 2)

                for code, (nm, tgt_w, exp_r, rsn) in target_etf_map.items():
                    cur_w = float(held_by_code[code]["weight_pct"]) if (code in held_by_code and code not in sold_codes) else 0.0
                    gap = round(tgt_w - cur_w, 1)
                    if gap >= 15.0 and avail_etf_cash >= 10.0:
                        buy_w = round(min(gap, avail_etf_cash), 1)
                        avail_etf_cash = round(max(0.0, avail_etf_cash - buy_w), 1)
                        etf_q = self.hub.get_live_quotes([code]).get(code, {})
                        occ = _occupancy_fields(month_end_td, "A_SHARE", exp_r, default_tdays=20)
                        etf_rng = "-3.5% ~ +6.5% (80%区间)" if code == "510300" else "-5.2% ~ +8.8% (80%区间)"
                        etf_ev15 = float(exp_r) * (15.0 / 20.0)
                        etf_unified_sc = round(max(12.0, min(98.0, 54.0 + etf_ev15 * 8.2 * (0.45 + 0.55 * 0.83))), 1)
                        sr = _score_and_range(None, etf_unified_sc, etf_rng, 76.7)
                        buy_orders.append(
                            {
                                "code": code,
                                "name": nm,
                                "market": "A_SHARE",
                                "market_label": "A股ETF",
                                "action_label": f"买入 {buy_w:g}%",
                                "buy_weight_pct": buy_w,
                                "target_weight_pct": round(cur_w + buy_w, 1),
                                "current_price": float(etf_q.get("price") or etf_q.get("last_close") or 0.0),
                                "strategy_id": "calendar_style_rotation",
                                "event_type": "CALENDAR_ETF_CORE",
                                "stage_tag": f"MONTH_{cur_m:02d}",
                                "timing": "盘中随时限价买入（ETF免印花税）",
                                "planned_exit_date": month_end_td,
                                "reason": rsn,
                                "settlement_note": "A股宽基ETF，免印花税、流动性百亿级",
                                **occ,
                                **sr,
                            }
                        )

                next_milestone = f"下一次月度日历切换为 {month_end_td} 收盘，或进入下一期中证半年度调仓潜伏窗 ({ambush_start_str})"

        # ── Step 3: Remaining Hold Positions & Projected Post-Trade Cash ─────
        sell_w_by_code = {str(s["code"]): float(s["sell_weight_pct"]) for s in sell_orders}
        rem_held_codes = [
            str(p["code"])
            for p in held_positions
            if round(float(p["weight_pct"]) - sell_w_by_code.get(str(p["code"]), 0.0), 2) > 0.5
        ]
        held_live_quotes = self.hub.get_live_quotes(rem_held_codes) if rem_held_codes else {}

        for p in held_positions:
            c = str(p["code"])
            rem = round(float(p["weight_pct"]) - sell_w_by_code.get(c, 0.0), 2)
            if rem > 0.5:
                rec_ref = recs_by_code.get(c) or {}
                q_ref = held_live_quotes.get(c) or {}
                sid = str(p.get("strategy_id") or "csi_index_rebalance")
                is_hk = str(p.get("market") or "A_SHARE") == "HK_CONNECT"
                is_etf = (not is_hk) and c.startswith(("51", "56", "58", "15"))
                epx = float(p.get("entry_price") or 0.0)
                cpx = float(q_ref.get("price") or q_ref.get("last_close") or rec_ref.get("current_price") or epx or 0.0)
                day_chg = float(q_ref.get("change_pct") or 0.0)
                pnl_pct = round(((cpx / epx - 1.0) * 100.0), 2) if (epx > 0 and cpx > 0) else 0.0
                p_exit = str(p.get("planned_exit_date") or "")[:10]
                rem_td = max(0, self.hub.count_trading_days_between(action_iso, p_exit)) if len(p_exit) == 10 else None

                is_official_pos = bool(
                    in_csi_campaign
                    and action_iso > ann_str
                    and sid in ("csi_index_rebalance", "csi1000_rebalance_flow")
                    and (not off_confirmed_all or c in off_confirmed_all or bool((rec_ref.get("extra") or {}).get("is_official_announced")))
                )
                def_ev, def_hd, def_sci, def_rng, def_win = STRATEGY_EMPIRICAL_DEFAULTS.get(
                    sid, (2.0, 15.0, 80.0, "-6.0% ~ +12.0% (90%区间)", 60.0)
                )
                if not rec_ref and is_official_pos and sid == "csi_index_rebalance":
                    def_ev = 2.1
                    def_hd = 9.0
                exp_ret = float(rec_ref.get("expected_return_pct") if rec_ref.get("expected_return_pct") is not None else def_ev)
                occ = _occupancy_fields(p_exit, str(p["market"]), exp_ret, default_tdays=int(def_hd))
                fallback_unified_sc = _unified_score_from_ev(exp_ret, 15.0 if (is_official_pos and sid == "csi_index_rebalance") else def_hd, def_sci)
                sr = _score_and_range(rec_ref if rec_ref else None, fallback_unified_sc, def_rng, def_win)

                if regime_code == "CSI_STAGE_4_HARVEST" or (rem_td is not None and rem_td <= 2):
                    catchup_advice = "临近兑现收割窗：已持有按计划逢高分批止盈；空仓未买者不建议此时追高"
                elif not (sell_orders or buy_orders):
                    if is_hk:
                        catchup_advice = f"今日无调仓指令，已跟单安心持仓；空仓参考目标 {rem:g}%（港股通卖出T+2解锁）"
                    elif is_etf:
                        catchup_advice = f"今日无调仓指令，已跟单安心持仓；空仓可限价低吸目标 {rem:g}%"
                    else:
                        catchup_advice = f"今日无调仓指令，已跟单安心持仓；空仓参考限价配置 {rem:g}%（不追高）"
                elif is_hk:
                    catchup_advice = f"已跟车持仓不动；未跟车可通过港股通限价补齐 {rem:g}%（注意卖出资金 T+2 解锁买A股）"
                elif is_etf:
                    catchup_advice = f"已跟车持仓不动；未跟车可盘中随时限价买入 {rem:g}%（ETF免印花税）"
                else:
                    catchup_advice = f"已跟车持仓不动；未跟车可盘中分批限价补齐至 {rem:g}%（不追涨停）"
                cx_sum_hold = str((rec_ref.get("extra") or {}).get("cross_index_flow_summary") or "")
                if sid == "csi_index_rebalance":
                    if is_official_pos:
                        timing_note = f"✅ 中证官方已确认纳入（100%）：不做固定价格止损，持有至 {p_exit or e0_str} (E-0) 前逢高分批收割"
                    else:
                        timing_note = f"不设盘中固定止损；{ann_str}官宣若落选次日开盘止错，入选则持有至 {p_exit or e0_str} 分批收割"
                elif sid == "u3_midsmall_multifactor":
                    timing_note = "无机械价格止损；盘中定时重算全市场评分，仅10日暴涨≥+20%止盈或持满3日且排名跌出前80/新股分差≥0.80σ再换仓"
                elif sid == "calendar_style_rotation":
                    timing_note = f"宽基底仓持有至月末切换日 ({p_exit or '--'})，无须盘中频繁操作"
                elif sid == "hstech_weight_cap":
                    timing_note = f"持有至调权执行日 ({p_exit or hs_e0}) 收盘前兑现，卖出资金 T+2 解锁回A股"
                else:
                    timing_note = f"按事件/周期计划持有至 {p_exit or '--'}，不设机械价格止损"

                reason_txt = str(p.get("notes") or "").strip()
                if is_official_pos:
                    idx_lbl = "中证1000纯新进" if sid == "csi1000_rebalance_flow" else ("中证500新进" if c in off_500_adds else "沪深300新进")
                    reason_txt = f"✅ 中证官方已公布确认纳入{idx_lbl}（100%）" + (f" · {cx_sum_hold}" if cx_sum_hold else "")
                elif not reason_txt and rec_ref:
                    prob = rec_ref.get("inclusion_prob")
                    if prob is not None and sid == "csi_index_rebalance":
                        tier_cn = "前排240真空席位" if rec_ref.get("consensus_tier") == "VACUUM_240_SLOT" else "沪深300主力新进"
                        reason_txt = f"{tier_cn} (纳入概率 {float(prob) * 100:.0f}%)"
                    else:
                        reason_txt = str(rec_ref.get("rationale") or STRATEGY_LABELS_CN.get(sid, sid))
                if not reason_txt:
                    reason_txt = STRATEGY_LABELS_CN.get(sid, sid)

                mf_hold = _extract_modal_fields(rec_ref if rec_ref else None, is_official_default=is_official_pos)
                addon_w = sum(float(b["buy_weight_pct"]) for b in buy_orders if str(b["code"]) == c)
                hold_positions.append(
                    {
                        "code": c,
                        "name": str(p["name"]),
                        "market": str(p["market"]),
                        "market_label": "港股通" if is_hk else ("A股ETF" if is_etf else "A股"),
                        "action_label": f"继续持有 {rem:g}%",
                        "weight_pct": rem,
                        "has_addon_order": addon_w > 0.05,
                        "addon_weight_pct": round(addon_w, 1),
                        "target_weight_after_pct": round(rem + addon_w, 1),
                        "ref_amount_100w_wan": round(rem, 1),
                        "ref_amount_200w_wan": round(rem * 2.0, 2),
                        "catchup_advice": catchup_advice,
                        "entry_date": str(p["entry_date"]),
                        "entry_price": round(epx, 3),
                        "current_price": round(cpx, 3),
                        "day_change_pct": round(day_chg, 2),
                        "pnl_pct": pnl_pct,
                        "planned_exit_date": p_exit,
                        "remaining_trading_days": rem_td,
                        "timing_note": timing_note,
                        "strategy_id": sid,
                        "strategy_label": STRATEGY_LABELS_CN.get(sid, sid),
                        "score_basis_label": "全站统一期望口径",
                        "reason": reason_txt,
                        **occ,
                        **sr,
                        **mf_hold,
                    }
                )

        for bo in buy_orders:
            bw_v = float(bo.get("buy_weight_pct") or 0.0)
            bo.setdefault("ref_amount_100w_wan", round(bw_v, 1))
            bo.setdefault("ref_amount_200w_wan", round(bw_v * 2.0, 2))
            bo.setdefault("score_basis_label", "全站统一期望口径")
            bo.setdefault("strategy_label", STRATEGY_LABELS_CN.get(str(bo.get("strategy_id") or ""), str(bo.get("strategy_id") or "")))
            bo.setdefault("is_add_on", False)

        # Build concise "if starting with empty cash, top-5 conviction CSI picks" reference plan
        fresh_top4_plan: List[Dict[str, Any]] = []
        if in_csi_campaign and regime_code != "CSI_STAGE_4_HARVEST":
            csi_pool = [
                r
                for r in recommendations
                if r.get("strategy_id") in ("csi_index_rebalance", "csi1000_rebalance_flow")
                and "BUY" in str(r.get("direction", ""))
                and float(r.get("risk_penalty", 0.0)) < 4.0
                and (
                    not off_confirmed_all
                    or str(r["code"]) in off_confirmed_all
                    or bool((r.get("extra") or {}).get("is_official_announced"))
                )
            ]
            # Meritocratic cross-market inclusion: also compete HK Connect BUY picks into empty-cash top-4 plan if they outscore CSI!
            if action_iso < hs_e0:
                hk_merit_4 = [
                    r
                    for r in recommendations
                    if r.get("strategy_id") == "hstech_weight_cap"
                    and r.get("event_type") in ("HSTECH_WEIGHT_CAP_UP", "HSTECH_ADD")
                    and "BUY" in str(r.get("direction", ""))
                    and float(r.get("risk_penalty", 0.0)) < 4.0
                    and float(r.get("final_score") or r.get("quant_score") or 0.0) >= (_csi_marginal_hurdle(require_confirmed=bool(off_confirmed_all)) + 0.5)
                ]
                csi_pool.extend(hk_merit_4[:1])
            csi_pool.sort(key=_rec_score_key, reverse=True)
            top4_src = csi_pool[:CSI_MAX_STOCKS]
            if top4_src:
                conv_w4 = _conviction_weight_targets(top4_src, avail_pct=100.0, max_cap_steady=35.0, max_cap_high_vol=25.0)
                for r in top4_src:
                    cw4 = round(float(conv_w4.get(str(r["code"])) or (100.0 / len(top4_src))), 1)
                    is_hk4 = r.get("strategy_id") == "hstech_weight_cap"
                    exit4 = str((r.get("sell_plan") or {}).get("target_exit_date") or hs_e1_thu)[:10] if is_hk4 else e0_str
                    occ4 = _occupancy_fields(exit4, "HK_CONNECT" if is_hk4 else "A_SHARE", float(r.get("expected_return_pct") or 2.2), default_tdays=7 if is_hk4 else 9)
                    sr4 = _score_and_range(r, 82.0, "-8.0% ~ +18.0% (90%区间)", 60.0)
                    mf4 = _extract_modal_fields(r, is_official_default=bool(off_confirmed_all))
                    fresh_top4_plan.append(
                        {
                            "code": str(r["code"]),
                            "name": str(r["name"]),
                            "weight_pct": cw4,
                            "ref_amount_100w_wan": cw4,
                            "ref_amount_200w_wan": round(cw4 * 2.0, 2),
                            "current_price": float(r.get("current_price") or 0.0),
                            "planned_exit_date": exit4,
                            **occ4,
                            **sr4,
                            **mf4,
                        }
                    )

        try:
            idx_c = [str(x["code"]) for x in sell_orders + buy_orders + hold_positions if x.get("strategy_id") != "u3_midsmall_multifactor"]
            u3_c = [str(x["code"]) for x in sell_orders + buy_orders + hold_positions if x.get("strategy_id") == "u3_midsmall_multifactor"]
            idx_tr = self.hub.get_score_history_batch("index_rebalance", idx_c) if idx_c else {}
            u3_tr = self.hub.get_score_history_batch("u3_o6", u3_c) if u3_c else {}
            for x in sell_orders + buy_orders + hold_positions:
                c_up = str(x["code"]).upper()
                is_u3 = x.get("strategy_id") == "u3_midsmall_multifactor"
                x["score_trend"] = (u3_tr.get(c_up) if is_u3 else idx_tr.get(c_up)) or idx_tr.get(c_up) or u3_tr.get(c_up)
                x["score_group"] = "u3_o6" if is_u3 else "index_rebalance"
        except Exception:
            pass

        buy_orders.sort(key=lambda b: (float(b.get("quant_score") or 0.0), float(b.get("expected_return_pct") or 0.0)), reverse=True)
        hold_positions.sort(key=lambda h: (float(h.get("quant_score") or 0.0), float(h.get("weight_pct") or 0.0)), reverse=True)
        total_buy_pct = round(sum(float(b["buy_weight_pct"]) for b in buy_orders), 1)
        total_sell_pct = round(sum(float(s["sell_weight_pct"]) for s in sell_orders), 1)
        invested_after = round(max(0.0, state["invested_pct"] - total_sell_pct + total_buy_pct), 1)
        cash_after = round(max(0.0, 100.0 - invested_after), 1)
        hk_locked_after = round(
            max(0.0, hk_locked_cash + new_hk_t2_lock_pct - min(hk_locked_cash, sum(b["buy_weight_pct"] for b in buy_orders if b["market"] == "HK_CONNECT"))),
            1,
        )
        ashare_cash_after = round(max(0.0, cash_after - hk_locked_after), 1)

        has_action = bool(sell_orders or buy_orders)
        if not has_action:
            verdict_code = "NO_ACTION"
            if hold_positions:
                verdict_badge = "🟡 今日无新增买卖 · 展示当前建议持仓"
                verdict_headline = f"{scope_label}（{action_iso} {action_wk}）：无新增买卖指令，按下方 {len(hold_positions)} 只建议持仓不动"
                summary_line = (
                    f"模拟跟单账户当前建议持有 {len(hold_positions)} 只标的（目标仓位 {state['invested_pct']:g}%，A股可用现金 {ashare_cash:g}%）："
                    "已跟车保持持仓不动即可；若前期未跟车，可直接对照下方「当前建议持仓清单」分批补齐。"
                )
            else:
                verdict_badge = "🟡 无操作建议 · 空仓观望"
                verdict_headline = f"{scope_label}（{action_iso} {action_wk}）：无操作建议，保持现金观望"
                summary_line = f"当前模拟账户为空仓状态（A股可用现金 {ashare_cash:g}%），暂未触发建仓窗口，耐心等待下一个信号节点即可。"
        else:
            verdict_code = "EXECUTE_ORDERS"
            parts = []
            if sell_orders:
                parts.append(f"卖出 {len(sell_orders)} 只（释放 {total_sell_pct:g}%）")
            if buy_orders:
                add_cnt = sum(1 for b in buy_orders if b.get("is_add_on"))
                new_cnt = len(buy_orders) - add_cnt
                if add_cnt > 0 and new_cnt == 0:
                    parts.append(f"加仓 {add_cnt} 只（投入 {total_buy_pct:g}% 现金）")
                elif add_cnt > 0 and new_cnt > 0:
                    parts.append(f"加仓 {add_cnt} 只 + 新买入 {new_cnt} 只（共投入 {total_buy_pct:g}%）")
                else:
                    parts.append(f"买入 {len(buy_orders)} 只（建仓 {total_buy_pct:g}%）")
            verdict_badge = "🟢 有明确买卖指令" if buy_orders and not sell_orders else ("🔴 有明确卖出指令" if sell_orders and not buy_orders else "🔵 有调仓买卖指令")
            verdict_headline = f"{scope_label}（{action_iso} {action_wk}）：{' + '.join(parts)}"
            summary_line = (
                f"按指令执行后仓位 {invested_after:g}%（A股可用现金 {ashare_cash_after:g}%"
                + (f"，另有港股通 T+2 锁定资金 {hk_locked_after:g}%" if hk_locked_after > 0 else "")
                + "）；每日15:00收盘后系统自动记账并更新净值曲线，无需你手动维护持仓。"
            )

        u3_rotation_preview = None
        if cached_u3_dash and (cached_u3_dash.get("holdings") or cached_u3_dash.get("ranked_pool_35") or cached_u3_dash.get("holdings_top25")):
            try:
                u3_track_pos = list(self.get_track_state("u3_all_weather")["positions"])
                u3_t_codes = [str(p["code"]) for p in u3_track_pos]
                u3_t_q = self.hub.get_live_quotes(u3_t_codes) if u3_t_codes else {}
                u3_rotation_preview = self._get_u3_strategy().evaluate_daily_rotation(
                    held_positions=u3_track_pos,
                    dashboard=cached_u3_dash,
                    action_date=action_iso,
                    top_n=5,
                    live_quotes=u3_t_q,
                )
            except Exception:
                u3_rotation_preview = None

        # Persistent Exit & Risk Guidance Zone (always present so unfavorable changes / dropped candidates never vanish silently)
        immediate_exits: List[Dict[str, Any]] = [
            {
                "code": str(so["code"]),
                "name": str(so["name"]),
                "market_label": str(so.get("market_label") or "A股"),
                "action_label": str(so.get("action_label") or "卖出"),
                "timing": str(so.get("timing") or "开盘/盘中分批卖出"),
                "reason": str(so.get("reason") or ""),
                "settlement_note": str(so.get("settlement_note") or ""),
                "quant_score": so.get("quant_score"),
                "expected_return_pct": so.get("expected_return_pct"),
                "score_basis_label": so.get("score_basis_label") or "全站统一期望口径",
                "severity": "EXIT",
            }
            for so in sell_orders
        ]
        sold_code_upper = {str(s["code"]).upper() for s in immediate_exits}

        home_warning_watch: List[Dict[str, Any]] = []
        for h in hold_positions:
            hc = str(h["code"]).upper()
            if hc in sold_code_upper:
                continue
            sid_h = str(h.get("strategy_id") or "")
            qsc_h = float(h.get("quant_score") or 0.0)
            exp_r_h = float(h.get("expected_return_pct") or 0.0)
            ex10_h = float(h.get("recent_10d_excess_pct") or 0.0)
            rem_td_h = h.get("remaining_trading_days")
            risk_pens = h.get("risk_penalties") or []
            tr_h = h.get("score_trend") or {}
            d1_h = tr_h.get("score_delta_1d")

            h_warns: List[Tuple[str, str]] = []
            if risk_pens:
                p_txt = "；".join(str(p.get("short") or p.get("detail") or "风险提示") for p in risk_pens[:2])
                h_warns.append(("⚠️ 出现风险扣分", f"{p_txt}（已自动在评分中扣减；若后续升级为立案/重大减持红牌将触发清仓）"))
            if rem_td_h is not None and int(rem_td_h) <= 3:
                h_warns.append((
                    f"⏰ 临近计划退出窗 (剩{int(rem_td_h)}日)",
                    f"计划退出日 {h.get('planned_exit_date') or '--'}：进入 E-2~E-0 兑现期请按计划逢高分批收割，避免生效后被动买盘回吐",
                ))
            if sid_h in ("csi_index_rebalance", "csi1000_rebalance_flow") and (exp_r_h <= 0.8 or ex10_h >= 12.0):
                h_warns.append((
                    "📉 剩余空间收窄 / 涨幅提前兑现",
                    f"当前剩余预期 {exp_r_h:+.2f}%（近10日相对沪深300 {ex10_h:+.1f}%）：建议不再加仓，冲高可提前兑现部分仓位",
                ))
            if d1_h is not None and float(d1_h) <= -4.0:
                h_warns.append((
                    f"📉 评分单日明显回落 ({float(d1_h):+.1f}分)",
                    f"综合评分现为 {qsc_h:.1f} 分，持续跟踪是否继续走弱",
                ))
            if qsc_h < 62.0:
                h_warns.append((
                    f"🟡 综合评分偏低 ({qsc_h:.1f}分)",
                    "当前剩余性价比偏低，若持有的是全天候O6且持满3天，跌出前80或落后候补≥0.80σ将自动提示卖出换股",
                ))

            for bw, nw in h_warns:
                home_warning_watch.append(
                    {
                        "code": str(h["code"]),
                        "name": str(h["name"]),
                        "badge": bw,
                        "note": nw,
                        "quant_score": qsc_h,
                    }
                )

        downgraded_candidates: List[Dict[str, Any]] = []
        for r_cand in recommendations:
            dir_c = str(r_cand.get("direction") or "")
            rp_c = float(r_cand.get("risk_penalty") or 0.0)
            if dir_c == "VETOED_AVOID" or rp_c >= 4.0:
                r_pens = r_cand.get("risk_penalties") or []
                rsn_parts = [str(p.get("short") or p.get("detail") or "") for p in r_pens[:2] if p]
                if not rsn_parts:
                    rsn_parts = ["触发风控一票否决或风险扣分 ≥ 4.0" if dir_c == "VETOED_AVOID" else f"风险扣分 -{rp_c:.1f} 分（已降级避开）"]
                downgraded_candidates.append(
                    {
                        "code": str(r_cand.get("code") or ""),
                        "name": str(r_cand.get("name") or ""),
                        "score": round(float(r_cand.get("final_score") or r_cand.get("quant_score") or 0.0), 1),
                        "reason": "；".join(rsn_parts),
                    }
                )
                if len(downgraded_candidates) >= 5:
                    break

        u3_independent_alert = None
        if u3_rotation_preview and isinstance(u3_rotation_preview.get("exit_guidance"), dict):
            u3_eg = u3_rotation_preview["exit_guidance"]
            cnt_u3 = len(u3_eg.get("immediate_exits") or []) + len(u3_eg.get("warning_watch") or [])
            if cnt_u3 > 0:
                u3_independent_alert = {
                    "status_code": u3_eg.get("status_code", "ALL_CLEAR"),
                    "headline": u3_eg.get("headline", ""),
                    "count": cnt_u3,
                }

        if in_csi_campaign:
            home_exit_rules = [
                "① 官方落选止错 / 排雷红牌（一票否决）：次日开盘无条件清仓",
                "② 指数调仓事件窗结束（E-2 减半 / E-1~E-0 全清）：截止调仓执行日 15:00 前统一收割兑现",
                "③ 港股通卖出提示：成交后资金 T+2 才解锁回 A 股，期间严禁误挪锁定资金",
            ]
        else:
            home_exit_rules = [
                "① 排雷红牌（解禁≥5% / 大股东减持 / 立案 / 退市警示）：无视3天观察期，次日开盘清仓",
                "② 暴涨止盈（累计涨幅 ≥+20% 且评分跌出前15）：无视3天观察期，次日开盘止盈换入新#1",
                "③ 常规换弱（持满3交易日后，O6排名跌出前80 或 跌出前35且落后候补≥0.80σ）：换弱留强",
            ]

        if immediate_exits:
            home_eg_status = "ACTION_EXIT"
            home_eg_headline = f"🔴 已触发 {len(immediate_exits)} 笔退出/卖出指令，请优先按上方卖出清单执行"
        elif home_warning_watch:
            home_eg_status = "CAUTION_WATCH"
            home_eg_headline = f"🟡 当前无强制卖出；有 {len(home_warning_watch)} 项临近退出窗或空间收窄提示，请留意以下边界"
        else:
            home_eg_status = "ALL_CLEAR"
            home_eg_headline = "✅ 当前持仓未触发任何退出条件，拿稳即可（系统按以下红线持续自动盯盘）"

        exit_guidance = {
            "status_code": home_eg_status,
            "headline": home_eg_headline,
            "immediate_exits": immediate_exits,
            "warning_watch": home_warning_watch,
            "downgraded_candidates": downgraded_candidates,
            "u3_independent_alert": u3_independent_alert,
            "exit_rules_summary": home_exit_rules,
        }

        is_off_conf_sheet = bool(in_csi_campaign and action_iso > ann_str and (off_confirmed_all or any((r.get("extra") or {}).get("is_official_announced") for r in recommendations)))
        return {
            "status": "OK",
            "autopilot_mode": True,
            "target_action_date": action_iso,
            "target_weekday_cn": action_wk,
            "action_scope_label": scope_label,
            "is_next_trading_day_preview": bool(t_ctx["is_next_trading_day_preview"]),
            "trading_context": t_ctx,
            "regime_code": regime_code,
            "regime_label": regime_label,
            "is_official_confirmed": is_off_conf_sheet,
            "max_stocks_limit": CSI_MAX_STOCKS if in_csi_campaign else 5,
            "reference_capital_wan": REFERENCE_CAPITAL_WAN,
            "reference_capital_rmb": REFERENCE_CAPITAL_RMB,
            "has_action": has_action,
            "verdict_code": verdict_code,
            "verdict_badge": verdict_badge,
            "verdict_headline": verdict_headline,
            "summary_line": summary_line,
            "sell_orders": sell_orders,
            "buy_orders": buy_orders,
            "hold_positions": hold_positions,
            "fresh_top4_plan": fresh_top4_plan,
            "exit_guidance": exit_guidance,
            "strategy_expectations": STRATEGY_ANNUAL_EXPECTATIONS,
            "cash_summary": {
                "invested_before_pct": state["invested_pct"],
                "invested_after_pct": invested_after,
                "total_cash_after_pct": cash_after,
                "ashare_available_cash_before_pct": ashare_cash,
                "ashare_available_cash_after_pct": ashare_cash_after,
                "hk_t2_locked_cash_before_pct": hk_locked_cash,
                "hk_t2_locked_cash_after_pct": hk_locked_after,
                "reserved_dry_powder_pct": target_reserve_cash_pct,
                "active_cash_locks": active_locks,
            },
            "hk_t2_guard_note": hk_t2_guard_note,
            "next_milestone": next_milestone,
            "score_refresh_status": self._build_score_refresh_status(now_utc=now_utc, u3_dashboard=cached_u3_dash),
            "u3_rotation_preview": u3_rotation_preview,
        }

    def build_optional_ipo_overlay(
        self,
        base_order_sheet: Dict[str, Any],
        as_of_date: Optional[str] = None,
        radar_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Read-only optional overlay that evaluates whether any `ipo_subnew_contrarian` BUY signal
        beats the active primary strategy hurdle, without ever mutating SQLite `portfolio_positions`
        or `autopilot_pending_orders`.
        """
        from carbon_quant.strategies.ipo_subnew_contrarian import get_ipo_subnew_strategy

        cutoff = str(as_of_date or base_order_sheet.get("target_action_date") or date.today().isoformat())[:10]
        radar = radar_payload or get_ipo_subnew_strategy().build_live_optional_radar(
            as_of_date=cutoff,
            allow_live_quotes=False,
        )
        hurdle = radar.get("hurdle_comparison") or {}
        cands = list(radar.get("candidates") or [])
        held_codes = {str(p.get("code") or "")[:6] for p in (base_order_sheet.get("hold_positions") or [])}
        buy_beats = [c for c in cands if c.get("direction") == "BUY" and c.get("beats_hurdle") and str(c.get("code") or "")[:6] not in held_codes]

        suggested_orders: List[Dict[str, Any]] = []
        rem_cap = 25.0
        for c in buy_beats[:2]:
            if rem_cap < 10.0:
                break
            w_pct = min(20.0, rem_cap, float(c.get("target_weight_pct") or 15.0))
            rem_cap = round(rem_cap - w_pct, 1)
            suggested_orders.append(
                {
                    "code": c["code"],
                    "name": c["name"],
                    "market": c.get("market", "SZ"),
                    "strategy_id": "ipo_subnew_contrarian",
                    "strategy_label": STRATEGY_LABELS_CN["ipo_subnew_contrarian"],
                    "action": "OPTIONAL_BUY",
                    "action_label": f"可选卫星买入 {w_pct:g}%",
                    "risk_tier_code": "HIGH_BETA_AGGRESSIVE",
                    "risk_tier_badge": "⚡ 高弹性·高波动",
                    "weight_pct": w_pct,
                    "ref_amount_200w_wan": round(w_pct * 2.0, 1),
                    "quant_score": float(c["final_score"]),
                    "current_price": float(c["current_price"]),
                    "suggested_buy_limit_price": float(c["suggested_buy_limit_price"]),
                    "gap_up_score_rule": c.get("gap_up_score_rule", ""),
                    "entry_window": c.get("entry_window", ""),
                    "expected_holding_days": 15,
                    "planned_exit_date": c.get("planned_exit_date", ""),
                    "expected_return_pct": float(c["expected_return_pct"]),
                    "return_interval_label": c.get("return_interval_label", "-8.5% ~ +14.8% (80%区间)"),
                    "win_rate_pct": float(c.get("win_rate_pct") or 63.6),
                    "plain_reason": c.get("plain_reason", ""),
                }
            )

        watch_preview = [c for c in cands if c.get("direction") == "WATCH"][:3]
        has_action = len(suggested_orders) > 0
        if has_action:
            names = "、".join(f"{x['code']} {x['name']}(评分{x['quant_score']:.1f})" for x in suggested_orders)
            summary = f"发现 {len(suggested_orders)} 只新股/次新深度错杀买点超越主策略门槛：{names}（单股上限≤20%/40万，总卫星仓位≤25%）。"
        else:
            summary = "今日暂无评分超越主策略门槛的新股错杀买点，建议100%维持主策略持仓"

        return {
            "enabled": True,
            "as_of_date": cutoff,
            "has_action": has_action,
            "competing_strategy_label": hurdle.get("competing_strategy_label", "全天候 O6"),
            "hurdle_score": float(hurdle.get("hurdle_score") or 65.7),
            "summary": summary,
            "suggested_orders": suggested_orders,
            "watch_preview": watch_preview,
        }


_ORDER_ENGINE_SINGLETON: Optional[PortfolioOrderEngine] = None


def get_portfolio_order_engine() -> PortfolioOrderEngine:
    global _ORDER_ENGINE_SINGLETON
    if _ORDER_ENGINE_SINGLETON is None:
        _ORDER_ENGINE_SINGLETON = PortfolioOrderEngine()
    return _ORDER_ENGINE_SINGLETON
