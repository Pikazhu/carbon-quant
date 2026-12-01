from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SellPlan:
    expected_peak_window: str          # e.g. '2026-12-07 ~ 2026-12-10 (生效日前1-3个交易日)'
    target_exit_date: str              # e.g. '2026-12-09'
    expected_holding_days: int
    take_profit_pct: float
    stop_loss_pct: float
    time_stop_rule: str                # Thesis-invalidation rule if expected rally fails by node
    crowding_exit_rule: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StrategySignal:
    code: str
    name: str
    market: str                        # 'SH' | 'SZ' | 'BJ' | 'US'
    strategy_id: str
    index_code: str                    # '000300' | '000905' | '000688' | 'MULTI'
    event_type: str                    # 'PROMOTION_500_TO_300' | 'FRESH_CSI300_ADD' | 'CSI500_ADD' | 'WEIGHT_UP' | ...
    direction: str                     # 'BUY' | 'WATCH' | 'AVOID_OR_REDUCE'
    consensus_tier: str                # 'NON_CONSENSUS_SWEET_SPOT' | 'DEEP_CONSENSUS' | 'CROWDED_WATCH'
    quant_score: float                 # [0, 100]
    inclusion_prob: float              # [0, 1]
    confidence: float                  # [0, 1]
    current_price: float
    admc_yi: float                     # Review-period avg market cap (亿元)
    adv20_yi: float                    # Recent 20d avg daily turnover (亿元)
    est_weight_delta_pct: float        # Estimated index weight change (%)
    net_passive_flow_yi: float         # Net ETF buying/selling flow (亿元)
    flow_impact_days: float            # NetPassiveFlow / ADV20
    expected_return_pct: float         # Expected window excess return (%)
    capital_annualized_return_pct: float  # Active Capital Annualized Return (资金占用年化收益率 %)
    as_of_date: str
    entry_window: str
    sell_plan: SellPlan
    factor_scores: Dict[str, float] = field(default_factory=dict)
    rationale: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class BaseQuantStrategy(ABC):
    strategy_id: str = "base"
    display_name: str = "Base Strategy"
    supported_markets: List[str] = ["CN_ASHARE"]
    horizon_days_default: int = 15

    @abstractmethod
    def generate_signals(self, as_of_date: Optional[str] = None, **kwargs: Any) -> List[StrategySignal]:
        raise NotImplementedError
