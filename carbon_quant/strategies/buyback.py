from __future__ import annotations

from datetime import date, timedelta
from typing import Any, List, Optional

import numpy as np
import pandas as pd

from carbon_quant.data.adapters import SinaEastmoneyAdapter, get_market_prefix
from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.factors.library import CrossSectionalFactorProcessor
from carbon_quant.strategies.base import BaseQuantStrategy, SellPlan, StrategySignal


class ShareBuybackEventStrategy(BaseQuantStrategy):
    """
    Extensible Strategy #4: A-Share Active Share Buyback (`股份回购·注销/市值管理`) Strategy.
    Scores active buyback programs (`实施中` / `股东大会通过`) by buyback-to-cap ratio,
    cancellation objective bonus (`注销` / `市值管理`), and headroom below `price_cap`.
    """

    strategy_id = "share_buyback_event"
    display_name = "上市公司主动回购与注销事件策略"
    supported_markets = ["CN_ASHARE"]
    horizon_days_default = 20

    def __init__(self, hub: Optional[DataHub] = None) -> None:
        self.hub = hub or get_data_hub()

    def _load_buybacks_cached(self, cutoff: str) -> pd.DataFrame:
        """Daily local cache for Eastmoney share buybacks (max 1 HTTP fetch per Beijing day to prevent rate limits)."""
        cache_dir = self.hub.data_dir / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_fp = cache_dir / f"em_buybacks_{cutoff}.parquet"
        if cache_fp.exists():
            try:
                return pd.read_parquet(cache_fp)
            except Exception:
                pass
        try:
            df = SinaEastmoneyAdapter.fetch_share_buybacks(limit=220)
            if not df.empty:
                tmp = cache_fp.with_suffix(".tmp.parquet")
                df.to_parquet(tmp, index=False)
                tmp.replace(cache_fp)
                # Keep only the 3 most recent daily cache files
                old_files = sorted(cache_dir.glob("em_buybacks_*.parquet"))[:-3]
                for of in old_files:
                    try:
                        of.unlink()
                    except Exception:
                        pass
            return df
        except Exception:
            # Graceful fallback to most recent cached snapshot if Eastmoney throttles/fails
            prev = sorted(cache_dir.glob("em_buybacks_*.parquet"))
            if prev:
                try:
                    return pd.read_parquet(prev[-1])
                except Exception:
                    pass
            return pd.DataFrame()

    def generate_signals(self, as_of_date: Optional[str] = None, top_n: int = 12, **kwargs: Any) -> List[StrategySignal]:
        cutoff = (as_of_date or date.today().isoformat())[:10]
        bb = self._load_buybacks_cached(cutoff)
        if bb.empty:
            return []

        bb = bb[bb["progress"].isin(["实施中", "股东大会通过"]) & (bb["latest_notice"] <= cutoff)].copy()
        bb = bb[~bb["code"].str.startswith(("4", "8", "92"))].copy()
        if bb.empty:
            return []

        quotes = self.hub.get_live_quotes(bb["code"].tolist())
        bb["px"] = bb["code"].map(lambda c: float(quotes.get(c, {}).get("price") or 0.0))
        bb["mcap_yi"] = bb["code"].map(lambda c: float(quotes.get(c, {}).get("mcap_yi") or 0.0))
        bb["adv_yi"] = bb["code"].map(lambda c: max(0.05, float(quotes.get(c, {}).get("amount_rmb") or 3e7) / 1e8))
        bb = bb[(bb["px"] > 0) & (bb["mcap_yi"] > 30.0)].copy()
        if bb.empty:
            return []

        bb["cap_headroom"] = np.where(
            bb["price_cap"].notna() & (bb["price_cap"] > 0),
            (bb["price_cap"] - bb["px"]) / bb["px"],
            0.15,
        )
        bb = bb[bb["cap_headroom"] > 0.03].copy()
        if bb.empty:
            return []

        is_cancel = bb["objective"].str.contains("注销|减少注册资本", na=False).astype(float)
        is_sfisf = bb["objective"].str.contains("再贷款|专项贷款|增持回购|市值管理", na=False).astype(float)
        is_incentive_only = (~bb["objective"].str.contains("注销|减少注册资本|再贷款|专项贷款|市值管理", na=False)).astype(float)
        rem_amt_yi = np.maximum(0.0, (bb["amount_upper"] - bb["done_amount"]) / 1e8)
        amt_low = (
            pd.to_numeric(bb["amount_lower"], errors="coerce").fillna(0.0)
            if "amount_lower" in bb.columns
            else (bb["amount_upper"] * 0.5)
        )
        exec_ratio = np.where(amt_low > 0, (bb["done_amount"] / amt_low).clip(0.0, 1.5), 0.0)
        bb["exec_ratio"] = exec_ratio
        bb["is_cancel"] = is_cancel
        bb["is_sfisf"] = is_sfisf
        bb["buyback_flow_days"] = rem_amt_yi / bb["adv_yi"]

        # #38: Strongly reward cancellation + SFISF loan + >=30% real execution progress; discount pure ESOP/verbal pledges
        progress_bonus = np.where(exec_ratio >= 0.30, 0.8 + 0.4 * exec_ratio, 0.0)
        raw_alpha = (
            0.35 * CrossSectionalFactorProcessor.zscore(bb["pct_total_upper"].clip(upper=8.0), True)
            + 0.30 * CrossSectionalFactorProcessor.zscore(bb["buyback_flow_days"], True)
            + 0.20 * (is_cancel * 1.8 + is_sfisf * 0.9 - is_incentive_only * 0.7)
            + 0.15 * progress_bonus
        )
        bb["quant_score"] = CrossSectionalFactorProcessor.score_0_100(raw_alpha, True).round(2)
        bb = bb.sort_values("quant_score", ascending=False).drop_duplicates(subset=["code"]).head(top_n)

        d_end = date.fromisoformat(cutoff)
        target_exit = (d_end + timedelta(days=28)).isoformat()
        out: List[StrategySignal] = []
        for r in bb.to_dict("records"):
            rem_yi = max(0.0, (float(r["amount_upper"]) - float(r["done_amount"])) / 1e8)
            # Conservative un-backtested empirical cap (NO fabricated +6% expected return!)
            exp_ret = round(min(1.60, max(0.30, 0.40 + 0.25 * min(4.0, float(r["pct_total_upper"])))), 2)
            cap_ann = round(((1.0 + exp_ret / 100.0) ** (252.0 / 20.0) - 1.0) * 100.0, 2)
            out.append(
                StrategySignal(
                    code=str(r["code"]),
                    name=str(r["name"]),
                    market=get_market_prefix(str(r["code"])).upper(),
                    strategy_id=self.strategy_id,
                    index_code="MULTI",
                    event_type="SHARE_BUYBACK_ACTIVE",
                    direction="WATCH",  # Satellite / un-backtested sleeve capped at WATCH unless confirmed by core strategy
                    consensus_tier="NON_CONSENSUS_SWEET_SPOT",
                    quant_score=float(r["quant_score"]),
                    inclusion_prob=1.0,
                    confidence=0.60,
                    current_price=round(float(r["px"]), 2),
                    admc_yi=round(float(r["mcap_yi"]), 2),
                    adv20_yi=round(float(r["adv_yi"]), 2),
                    est_weight_delta_pct=round(float(r["pct_total_upper"]), 2),
                    net_passive_flow_yi=round(rem_yi, 3),
                    flow_impact_days=round(float(r["buyback_flow_days"]), 2),
                    expected_return_pct=exp_ret,
                    capital_annualized_return_pct=cap_ann,
                    as_of_date=cutoff,
                    entry_window=f"{cutoff} 逢回调依托公司回购护盘吸纳 (辅助策略)",
                    sell_plan=SellPlan(
                        expected_peak_window=f"{cutoff} 后15~25交易日回购执行窗",
                        target_exit_date=target_exit,
                        expected_holding_days=20,
                        take_profit_pct=10.0,
                        stop_loss_pct=-6.0,
                        time_stop_rule="若股价逼近回购上限价97%以上或公告完成实施则分批止盈",
                        crowding_exit_rule="短期急涨脱离回购价格区间时兑现",
                    ),
                    factor_scores={"buyback_yield": float(r["quant_score"])},
                    rationale=(
                        f"[{r['progress']}·{r['objective'] or '主动回购'}·辅助观察] 拟回购上限占总股本 {r['pct_total_upper']:.2f}%，"
                        f"剩余可买额度约 {rem_yi:.2f}亿元，距回购上限溢价空间 {r['cap_headroom']*100:.1f}%（尚缺10年历史全样本回测，仅作共振加分）。"
                    ),
                    extra={"backtest_verified": False},
                )
            )
        return out
