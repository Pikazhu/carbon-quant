from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from carbon_quant.data.adapters import get_market_prefix, norm_ticker
from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.llm.semantic_quant import SemanticQuantAnalyzer, SemanticScoreCard
from carbon_quant.strategies.base import BaseQuantStrategy, SellPlan, StrategySignal


class LLMSemanticCatalystStrategy(BaseQuantStrategy):
    """
    Extensible Strategy #5: LLM-Driven Point-in-Time Semantic Catalyst & Risk-Veto Strategy.
    Evaluates official CNINFO announcements + financial news for a target watchlist/candidate pool
    and outputs structured StrategySignals (including VETO signals when red flags appear).
    """

    strategy_id = "llm_semantic_catalyst"
    display_name = "LLM公告舆情语义催化与排雷策略"
    supported_markets = ["CN_ASHARE", "US_EQUITY"]
    horizon_days_default = 12

    def __init__(self, hub: Optional[DataHub] = None, analyzer: Optional[SemanticQuantAnalyzer] = None) -> None:
        self.hub = hub or get_data_hub()
        self.analyzer = analyzer or SemanticQuantAnalyzer()

    def score_candidates(
        self,
        codes: List[str],
        as_of_date: Optional[str] = None,
        quant_context_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, SemanticScoreCard]:
        cutoff = (as_of_date or date.today().isoformat())[:10]
        quotes = self.hub.get_live_quotes(codes)
        results: Dict[str, SemanticScoreCard] = {}
        for c in codes:
            t = norm_ticker(c)
            q = quotes.get(t, {})
            q_ctx = (quant_context_map or {}).get(t, {})
            card = self.analyzer.analyze_stock(
                code=t,
                name=str(q.get("name") or q_ctx.get("name") or t),
                as_of_date=cutoff,
                quant_features=q_ctx,
            )
            results[t] = card
        return results

    def generate_signals(
        self,
        as_of_date: Optional[str] = None,
        codes: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[StrategySignal]:
        if not codes:
            return []
        cutoff = (as_of_date or date.today().isoformat())[:10]
        quotes = self.hub.get_live_quotes(codes)
        cards = self.score_candidates(codes, as_of_date=cutoff)
        d_end = date.fromisoformat(cutoff)
        out: List[StrategySignal] = []

        for t, card in cards.items():
            q = quotes.get(t, {})
            px = float(q.get("price") or q.get("last_close") or 0.0)
            direction = "AVOID_OR_REDUCE" if card.risk_veto else ("BUY" if card.semantic_score_0_100 >= 63.0 else "WATCH")
            exp_ret = round((card.semantic_score_0_100 - 50.0) * 0.16, 2)
            cap_ann = round(((1.0 + max(-0.2, exp_ret / 100.0)) ** (252.0 / 12.0) - 1.0) * 100.0, 2)
            out.append(
                StrategySignal(
                    code=t,
                    name=card.name,
                    market=get_market_prefix(t).upper(),
                    strategy_id=self.strategy_id,
                    index_code="MULTI",
                    event_type="SEMANTIC_RISK_VETO" if card.risk_veto else "SEMANTIC_CATALYST",
                    direction=direction,
                    consensus_tier="NON_CONSENSUS_SWEET_SPOT"
                    if card.crowdedness_assessment == "LOW_NON_CONSENSUS"
                    else "DEEP_CONSENSUS",
                    quant_score=card.semantic_score_0_100,
                    inclusion_prob=1.0,
                    confidence=0.75,
                    current_price=round(px, 2),
                    admc_yi=round(float(q.get("mcap_yi") or 0.0), 2),
                    adv20_yi=round(float(q.get("amount_rmb") or 0.0) / 1e8, 2),
                    est_weight_delta_pct=0.0,
                    net_passive_flow_yi=0.0,
                    flow_impact_days=0.0,
                    expected_return_pct=exp_ret,
                    capital_annualized_return_pct=cap_ann,
                    as_of_date=cutoff,
                    entry_window=cutoff,
                    sell_plan=SellPlan(
                        expected_peak_window=card.holding_window_advice or "10~15交易日催化消化窗",
                        target_exit_date=(d_end + timedelta(days=16)).isoformat(),
                        expected_holding_days=12,
                        take_profit_pct=11.0,
                        stop_loss_pct=-6.0,
                        time_stop_rule="公告催化5日内无正向价格响应则减仓离场",
                        crowding_exit_rule="舆情过热一致看多时兑现",
                    ),
                    factor_scores={"llm_semantic": card.semantic_score_0_100},
                    rationale=card.summary,
                    extra={"semantic_card": card.to_dict()},
                )
            )
        return out
