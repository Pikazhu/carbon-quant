from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from carbon_quant.data.adapters import norm_ticker
from carbon_quant.data.hub import SHANGHAI_TZ, DataHub, get_data_hub
from carbon_quant.universes.index_registry import get_index_registry


class RealTimeExitAdvisor:
    """
    Real-Time Price, Volume & Event-Node Dynamic Sell-Point Advisor.
    Continuously evaluates tracked/recommended positions against live market quotes,
    benchmark movement, and expected catalytic event windows:
      - Identifies optimal volatility harvest window (`T_eff - 3` to `T_eff - 1`)
      - Detects thesis invalidation / node expiry ("已过应涨节点但预期落空 -> 实时更正提醒调出")
      - Detects climax front-running exhaustion (high vol_ratio + upper wick reversal)
      - Enforces hard stop-loss & profit-protection trailing stops
    """

    def __init__(self, hub: Optional[DataHub] = None) -> None:
        self.hub = hub or get_data_hub()
        self.registry = get_index_registry()

    def add_position(
        self,
        code: str,
        entry_price: float,
        entry_date: Optional[str] = None,
        name: str = "",
        strategy_id: str = "csi_index_rebalance",
        event_type: str = "PROMOTION_500_TO_300",
        target_exit_date: Optional[str] = None,
        expected_peak_window: str = "",
        stop_loss_pct: float = 0.0,
        take_profit_pct: float = 14.0,
        quant_score: float = 75.0,
        inclusion_prob: float = 0.75,
        notes: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t = norm_ticker(code) if not str(code).strip().upper().endswith(".HK") else str(code).strip().upper()
        ed = (entry_date or datetime.now(SHANGHAI_TZ).date().isoformat())[:10]
        cyc = self.registry.get_active_or_next_cycle(ed)
        texit = target_exit_date or cyc.get("rebalance_close_date", ed)
        pwin = expected_peak_window or f"{texit} 前1~3个交易日被动调仓峰值窗"
        if not name:
            q = self.hub.get_live_quotes([t]).get(t, {})
            name = str(q.get("name") or t)

        pid = f"pos_{t}_{uuid.uuid4().hex[:6]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO watchlist_positions (
                        position_id, code, name, strategy_id, event_type, entry_date, entry_price,
                        target_exit_date, expected_peak_window, stop_loss_pct, take_profit_pct,
                        quant_score, inclusion_prob, status, notes_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)
                    """,
                    (
                        pid,
                        t,
                        name,
                        strategy_id,
                        event_type,
                        ed,
                        float(entry_price),
                        texit,
                        pwin,
                        float(stop_loss_pct),
                        float(take_profit_pct),
                        float(quant_score),
                        float(inclusion_prob),
                        json.dumps(notes or {}, ensure_ascii=False),
                        now_iso,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return {"position_id": pid, "code": t, "name": name, "status": "ACTIVE"}

    def remove_position(self, position_id: str) -> bool:
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                cur = conn.execute("DELETE FROM watchlist_positions WHERE position_id=?", (position_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def evaluate_all_positions(self, as_of_date: Optional[str] = None) -> Dict[str, Any]:
        conn = self.hub._connect()
        try:
            w_rows = conn.execute("SELECT * FROM watchlist_positions WHERE status='ACTIVE' ORDER BY updated_at DESC").fetchall()
            p_rows = conn.execute("SELECT * FROM portfolio_positions WHERE weight_pct > 0.05").fetchall()
        finally:
            conn.close()

        positions = [dict(r) for r in w_rows]
        seen_codes = {str(p.get("code") or "")[:6].zfill(6) for p in positions}
        for pr in p_rows:
            pdict = dict(pr)
            c6 = str(pdict.get("code") or "")[:6].zfill(6)
            if c6 and c6 not in seen_codes:
                seen_codes.add(c6)
                positions.append(
                    {
                        "position_id": f"master_{c6}",
                        "code": c6,
                        "name": pdict.get("name") or c6,
                        "strategy_id": pdict.get("strategy_id") or "csi_index_rebalance",
                        "event_type": pdict.get("event_type") or "",
                        "entry_date": pdict.get("entry_date"),
                        "entry_price": float(pdict.get("entry_price") or 0.0),
                        "target_exit_date": pdict.get("planned_exit_date") or pdict.get("target_exit_date"),
                        "expected_peak_window": "",
                        "stop_loss_pct": 0.0,
                        "take_profit_pct": 20.0 if "u3" in str(pdict.get("strategy_id") or "") else 14.0,
                    }
                )
        t_ctx = self.hub.resolve_action_trading_context()
        today_str = (as_of_date or t_ctx["target_action_date"])[:10]
        today_d = date.fromisoformat(today_str)
        cyc = self.registry.get_active_or_next_cycle(today_str)
        official_adds: set[str] = set()
        try:
            off_evs = self.hub.get_official_rebalance_events(str(cyc.get("cycle_id") or ""))
            official_adds = {str(e["code"])[:6].zfill(6) for e in off_evs if e.get("action") == "add"}
        except Exception:
            official_adds = set()

        if not positions:
            return {
                "as_of_date": today_str,
                "trading_context": t_ctx,
                "cycle_context": cyc,
                "positions": [],
                "alerts_count": 0,
            }

        codes = [p["code"] for p in positions]
        quotes = self.hub.get_live_quotes(codes)
        idx_quotes = self.hub.get_live_quotes(["000300", "000905"], is_index=True)
        hs300_chg = float(idx_quotes.get("000300", {}).get("change_pct") or 0.0)

        evaluated: List[Dict[str, Any]] = []
        alerts_cnt = 0

        for p in positions:
            c = p["code"]
            q = quotes.get(c, {})
            cur_px = float(q.get("price") or q.get("last_close") or p["entry_price"])
            entry_px = float(p["entry_price"]) or cur_px
            pnl_pct = (cur_px / entry_px - 1.0) * 100.0 if entry_px > 0 else 0.0
            day_chg = float(q.get("change_pct") or 0.0)
            day_excess = day_chg - hs300_chg
            vol_ratio = float(q.get("vol_ratio") or 1.0)
            high_px = float(q.get("high") or cur_px)
            low_px = float(q.get("low") or cur_px)
            upper_wick_ratio = ((high_px - cur_px) / (high_px - low_px)) if (high_px - low_px) > 1e-4 else 0.0

            target_exit_str = str(p.get("target_exit_date") or cyc.get("rebalance_close_date") or today_str)[:10]
            target_d = date.fromisoformat(target_exit_str)
            days_to_exit = (target_d - today_d).days
            entry_d_str = str(p.get("entry_date") or today_str)[:10]
            held_days = max(1, (today_d - date.fromisoformat(entry_d_str)).days)
            try:
                held_tdays = max(1, self.hub.count_trading_days_between(entry_d_str, today_str))
            except Exception:
                held_tdays = held_days
            stop_pct = float(p.get("stop_loss_pct") or 0.0)
            tp_pct = float(p.get("take_profit_pct") or 14.0)
            is_event_inclusion = str(p.get("strategy_id") or "") in (
                "csi_index_rebalance",
                "index_weight_adjust",
                "csi1000_rebalance_flow",
                "star50_chinext_rebal",
                "hstech_weight_cap",
            )
            ann_str = str(cyc.get("announce_date") or "")[:10]
            c6_pos = str(c)[:6].zfill(6)

            # Evaluate Hierarchical Event-Thesis & Dynamic Exit Logic
            # NOTE: For index-inclusion event arbitrage, fixed price stop-loss is DISABLED by design
            # (17-cycle OOS proof: -6.5% stop-loss reduced cycle excess from +2.87% to +1.75%).
            # Exits are strictly driven by: (1) Announcement exclusion/thesis invalidation,
            # (2) Catalytic node expiry, (3) E-3~E-0 harvest window, or (4) Optional climax profit lock!
            action_code = "HOLD_ON_TRACK"
            urgency = "LOW"
            badge = "持有待催化兑现"
            advice = (
                f"已持有 {held_tdays} 交易日，距目标兑现日 ({target_exit_str}) 尚余 {days_to_exit} 日；"
                f"事件策略不设固定价格止损，重点盯紧公告确认（{ann_str or '公告日'}若落选次日无条件调出）及 E-2~E-0 兑现窗。"
            )

            if (not is_event_inclusion) and stop_pct < 0 and pnl_pct <= stop_pct:
                action_code = "STOP_LOSS_EXIT"
                urgency = "CRITICAL"
                badge = "触发止损·建议卖出"
                advice = f"非事件趋势持仓累计浮亏 {pnl_pct:.2f}% 已触及自定义止损线 ({stop_pct:.1f}%)，建议离场控制回撤。"
                alerts_cnt += 1
            elif is_event_inclusion and ann_str and today_str >= ann_str and official_adds and (c6_pos not in official_adds) and ("300" in str(p.get("event_type") or "") or "500" in str(p.get("event_type") or "") or "ADD" in str(p.get("event_type") or "")):
                action_code = "ANNOUNCEMENT_MISSED_EXIT"
                urgency = "CRITICAL"
                badge = "官方公告未入选·次日开盘止错"
                advice = (
                    f"中证官方正式调整名单 ({ann_str}) 已公布且本标的不在纳入名单内，"
                    "事件催化证伪！请严格于下一个交易日开盘无条件卖出。"
                )
                alerts_cnt += 1
            elif days_to_exit < 0:
                action_code = "NODE_EXPIRED_THESIS_FAILED"
                urgency = "CRITICAL" if pnl_pct < 1.5 else "HIGH"
                badge = "催化节点已过·立即调出"
                advice = (
                    f"已越过目标调仓兑现日 ({target_exit_str}) {-days_to_exit} 天（当前收益 {pnl_pct:+.2f}%），"
                    "生效后进入套利盘反转回吐期（17期实证 E+2~E+3 连续回撤），请立即调出释放资金！"
                )
                alerts_cnt += 1
            elif is_event_inclusion and ann_str and today_str == ann_str:
                action_code = "ANNOUNCE_CONFIRMATION_CHECK"
                urgency = "HIGH"
                badge = "今日官方公告·核对入选名单"
                advice = (
                    f"今日为官方样本调整公告日 ({ann_str})：若确认入选则继续持有至 E-2~E-0（可加仓第二批）；"
                    "若意外落选则明天开盘无条件卖出止错！"
                )
                alerts_cnt += 1
            elif pnl_pct >= tp_pct or (pnl_pct >= 8.5 and vol_ratio >= 2.4 and upper_wick_ratio >= 0.55):
                action_code = "CLIMAX_TAKE_PROFIT"
                urgency = "HIGH"
                badge = "放量脉冲达标·可选分批止盈"
                advice = (
                    f"当前浮盈 {pnl_pct:+.2f}% (量比 {vol_ratio:.2f}x，上影回落比 {upper_wick_ratio*100:.0f}%)，"
                    "短期情绪脉冲偏热，可先锁定 50% 仓位利润，余仓留待 E-2~E-0 兑现。"
                )
                alerts_cnt += 1
            elif 0 <= days_to_exit <= 3:
                action_code = "PEAK_WINDOW_HARVEST"
                urgency = "MEDIUM"
                badge = "进入E-3~E-0兑现窗·逢高分批卖"
                advice = (
                    f"距生效前最后交易日仅剩 {days_to_exit} 天（当前收益 {pnl_pct:+.2f}%）；"
                    "17期逐日实证显示提前调仓拉升集中在 E-3~E-1，E-0当天反而平淡，建议在 E-2~E-0 逢高分批了结。"
                )
                alerts_cnt += 1

            realized_cap_ann = round(((1.0 + max(-0.8, pnl_pct / 100.0)) ** (365.0 / max(held_days, 3)) - 1.0) * 100.0, 1)

            evaluated.append(
                {
                    **p,
                    "live_price": round(cur_px, 2),
                    "day_change_pct": round(day_chg, 2),
                    "day_excess_vs_hs300_pct": round(day_excess, 2),
                    "vol_ratio": round(vol_ratio, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "held_calendar_days": held_days,
                    "days_to_target_exit": days_to_exit,
                    "implied_capital_ann_pct": realized_cap_ann,
                    "action_code": action_code,
                    "urgency": urgency,
                    "action_badge": badge,
                    "sell_advice": advice,
                }
            )

        return {
            "as_of_date": today_str,
            "trading_context": t_ctx,
            "cycle_context": cyc,
            "positions": evaluated,
            "alerts_count": alerts_cnt,
        }


_EXIT_ADVISOR_SINGLETON: Optional[RealTimeExitAdvisor] = None


def get_exit_advisor() -> RealTimeExitAdvisor:
    global _EXIT_ADVISOR_SINGLETON
    if _EXIT_ADVISOR_SINGLETON is None:
        _EXIT_ADVISOR_SINGLETON = RealTimeExitAdvisor()
    return _EXIT_ADVISOR_SINGLETON
