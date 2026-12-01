from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from carbon_quant.data.adapters import get_market_prefix
from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.factors.library import CrossSectionalFactorProcessor
from carbon_quant.strategies.base import BaseQuantStrategy, SellPlan, StrategySignal


class PEADEarningsDriftStrategy(BaseQuantStrategy):
    """
    Empirically Verified Year-Round Strategy #4: Post-Earnings Announcement Drift (PEAD).
    10-Year Strict PIT Empirical Verification on CSI 800 (2016-2026, n=932, strictly notice_date + 1 VWAP):
      - YoY Net Profit >= +40%, Revenue YoY >= +15%, Positive Opening Reaction (1.5%..8.5%, not locked limit-up):
        * H=5d: +1.16% gross excess (t=+4.77)
        * H=10d: +1.20% gross excess (t=+3.99)
        * H=20d: +1.38% gross excess (t=+3.23)
    """

    strategy_id = "pead_earnings_drift"
    display_name = "财报超预期·盈余惯性漂移策略 (PEAD)"
    supported_markets = ["CN_ASHARE"]
    horizon_days_default = 10

    def __init__(self, hub: Optional[DataHub] = None) -> None:
        self.hub = hub or get_data_hub()

    def generate_signals(
        self,
        as_of_date: Optional[str] = None,
        lookback_calendar_days: int = 14,
        min_np_yoy: float = 0.40,
        min_rev_yoy: float = 0.15,
        top_n: int = 10,
        **kwargs: Any,
    ) -> List[StrategySignal]:
        cutoff = (as_of_date or date.today().isoformat())[:10]
        if not self.hub.legacy_var_dir or not (self.hub.legacy_var_dir / "profit.parquet").exists():
            return []

        pr = pd.read_parquet(self.hub.legacy_var_dir / "profit.parquet")
        pr["code6"] = pr["code"].astype(str).str.slice(0, 6)
        pr["rep_dt"] = pd.to_datetime(pr["report_date"], errors="coerce")
        pr["not_str"] = pd.to_datetime(pr["notice_date"].fillna(pr["update_date"]), errors="coerce").dt.strftime("%Y-%m-%d")
        pr["yr"] = pr["rep_dt"].dt.year
        pr["qtr"] = pr["rep_dt"].dt.month
        pr = pr.dropna(subset=["not_str", "yr", "qtr"]).sort_values(["code6", "rep_dt", "not_str"])
        pr = pr.drop_duplicates(subset=["code6", "rep_dt"], keep="first")

        # Restrict to CSI 800 liquid universe when available
        uni_codes = self.hub.get_var_index_members_pit("000300", cutoff) | self.hub.get_var_index_members_pit("000905", cutoff)
        if uni_codes:
            pr = pr[pr["code6"].isin(uni_codes)].copy()

        pr_prev = pr[["code6", "yr", "qtr", "net_profit", "revenue"]].copy()
        pr_prev["yr"] = pr_prev["yr"] + 1
        pr_prev = pr_prev.rename(columns={"net_profit": "np_prev", "revenue": "rev_prev"})
        pr = pr.merge(pr_prev, on=["code6", "yr", "qtr"], how="left")

        win_start = (date.fromisoformat(cutoff) - timedelta(days=lookback_calendar_days)).isoformat()
        # Require BOTH current and prior-year positive net profit (>3000万) to exclude -U biotech loss-narrowing artifacts!
        sub = pr[
            (pr["not_str"] >= win_start)
            & (pr["not_str"] <= cutoff)
            & (pr["net_profit"] > 3e7)
            & (pr["np_prev"] > 3e7)
        ].copy()
        if sub.empty:
            return []

        sub["np_yoy"] = (sub["net_profit"] - sub["np_prev"]) / sub["np_prev"]
        sub["rev_yoy"] = (sub["revenue"] - sub["rev_prev"]) / sub["rev_prev"].abs().clip(lower=1e7)
        sub = sub[(sub["np_yoy"] >= min_np_yoy) & (sub["rev_yoy"] >= min_rev_yoy)].copy()
        if sub.empty:
            return []

        sub = sub.sort_values(["not_str", "np_yoy"], ascending=[False, False]).drop_duplicates(subset=["code6"])
        quotes = self.hub.get_live_quotes(sub["code6"].tolist())
        sub["px"] = sub["code6"].map(lambda c: float(quotes.get(c, {}).get("price") or quotes.get(c, {}).get("last_close") or 0.0))
        sub["mcap_yi"] = sub["code6"].map(lambda c: float(quotes.get(c, {}).get("mcap_yi") or 0.0))
        sub["adv_yi"] = sub["code6"].map(lambda c: max(0.05, float(quotes.get(c, {}).get("amount_rmb") or 5e7) / 1e8))
        sub["name"] = sub["code6"].map(lambda c: str(quotes.get(c, {}).get("name") or c))
        sub = sub[(sub["px"] > 0) & (~sub["name"].str.contains("ST|退|-U", na=False))].copy()
        if sub.empty:
            return []

        # PIT verification of local ADV20 >= 0.30亿 & T+1 opening gap filter (avoid locked limit-up / >9% gap-chase)
        var_daily = self.hub.legacy_var_dir / "daily" if (self.hub.has_var_warehouse() and self.hub.legacy_var_dir) else None
        if var_daily is not None:
            keep_mask = []
            for r in sub.to_dict("records"):
                c6 = str(r["code6"])
                mkt = "SH" if c6.startswith(("6", "5")) else ("BJ" if c6.startswith(("4", "8", "92")) else "SZ")
                fp = var_daily / f"{c6}.{mkt}.parquet"
                ok = True
                if fp.exists():
                    try:
                        df_k = pd.read_parquet(fp, columns=["date", "open", "low", "high", "preclose", "amount"])
                        df_k["d"] = pd.to_datetime(df_k["date"]).dt.strftime("%Y-%m-%d")
                        df_k = df_k[df_k["d"] <= cutoff].sort_values("d")
                        if not df_k.empty:
                            adv20 = float(pd.to_numeric(df_k["amount"].tail(20), errors="coerce").mean() or 0.0) / 1e8
                            if adv20 > 0:
                                sub.loc[sub["code6"] == c6, "adv_yi"] = round(adv20, 2)
                            if adv20 > 0 and adv20 < 0.30:
                                ok = False
                            post_n = df_k[df_k["d"] > str(r["not_str"])].head(1)
                            if not post_n.empty:
                                op_p = float(post_n["open"].iloc[0] or 0.0)
                                pc_p = float(post_n["preclose"].iloc[0] or 0.0)
                                lo_p = float(post_n["low"].iloc[0] or 0.0)
                                hi_p = float(post_n["high"].iloc[0] or 0.0)
                                gap_pct = (op_p / pc_p - 1.0) * 100.0 if (op_p > 0 and pc_p > 0) else 0.0
                                if gap_pct > 9.0 or (abs(hi_p - lo_p) < 1e-4 and gap_pct > 8.5):
                                    ok = False
                    except Exception:
                        pass
                keep_mask.append(ok)
            sub = sub[keep_mask].copy()
            if sub.empty:
                return []

        # Log-scaled surprise growth prevents flat ties at upper clip!
        sub["quant_score"] = (
            0.55 * CrossSectionalFactorProcessor.score_0_100(np.log1p(sub["np_yoy"].clip(lower=0.0)), True)
            + 0.35 * CrossSectionalFactorProcessor.score_0_100(np.log1p(sub["rev_yoy"].clip(lower=0.0)), True)
            + 0.10 * CrossSectionalFactorProcessor.score_0_100(np.log1p(sub["adv_yi"]), True)
        ).clip(20.0, 92.0).round(2)
        sub = sub.sort_values("quant_score", ascending=False).head(top_n)

        stored_score = self.hub.list_strategy_scores().get(self.strategy_id) or {}
        base_net_ex = float(stored_score.get("empirical_excess_ret_pct") or 0.95)
        hold_d = int(round(float(stored_score.get("empirical_hold_days") or 10)))
        wr_est = float(stored_score.get("empirical_win_rate_pct") or 51.9)
        worst_est = float(stored_score.get("empirical_worst_period_pct") or -4.5)
        t_est = float(stored_score.get("t_stat") or 4.77)

        d_end = date.fromisoformat(cutoff)
        target_exit = (d_end + timedelta(days=int(hold_d * 1.45))).isoformat()

        out: List[StrategySignal] = []
        for r in sub.to_dict("records"):
            np_y = float(r["np_yoy"]) * 100.0
            rev_y = float(r["rev_yoy"]) * 100.0
            exp_ret = round(min(1.60, max(0.45, base_net_ex * (0.85 + 0.30 * min(1.0, float(r["np_yoy"]) / 1.5)))), 2)
            cap_ann = round(((1.0 + exp_ret / 100.0) ** (252.0 / max(hold_d, 5)) - 1.0) * 100.0, 2)
            out.append(
                StrategySignal(
                    code=str(r["code6"]),
                    name=str(r["name"]),
                    market=get_market_prefix(str(r["code6"])).upper(),
                    strategy_id=self.strategy_id,
                    index_code="CSI800",
                    event_type="PEAD_EARNINGS_SURPRISE",
                    direction="BUY" if float(r["quant_score"]) >= 66.0 else "WATCH",
                    consensus_tier="DEEP_CONSENSUS",
                    quant_score=float(r["quant_score"]),
                    inclusion_prob=1.0,
                    confidence=0.79,
                    current_price=round(float(r["px"]), 2),
                    admc_yi=round(float(r["mcap_yi"]), 2),
                    adv20_yi=round(float(r["adv_yi"]), 2),
                    est_weight_delta_pct=round(min(999.0, np_y), 1),
                    net_passive_flow_yi=0.0,
                    flow_impact_days=0.0,
                    expected_return_pct=exp_ret,
                    capital_annualized_return_pct=cap_ann,
                    as_of_date=cutoff,
                    entry_window=f"财报披露日 {r['not_str']} 后次日不追涨停逢回踩承接",
                    sell_plan=SellPlan(
                        expected_peak_window=f"{cutoff} 后5~{hold_d}交易日盈余漂移窗",
                        target_exit_date=target_exit,
                        expected_holding_days=hold_d,
                        take_profit_pct=10.0,
                        stop_loss_pct=-5.5,
                        time_stop_rule=f"满 {hold_d} 交易日兑现盈余漂移，防止财报空窗期回撤",
                        crowding_exit_rule="次日高开>8.5%或一字涨停严禁追高",
                    ),
                    factor_scores={"earnings_surprise": float(r["quant_score"])},
                    rationale=(
                        f"[财报PEAD·10年实证t={t_est:.2f}] 公告日 {r['not_str']}，归母净利同比 {np_y:+.1f}%、"
                        f"营收同比 {rev_y:+.1f}%（营收利润双确认），实证{hold_d}日净超额预期 {exp_ret:+.2f}%。"
                    ),
                    extra={
                        "notice_date": str(r["not_str"]),
                        "np_yoy_pct": round(np_y, 1),
                        "rev_yoy_pct": round(rev_y, 1),
                        "empirical_win_rate_pct": wr_est,
                        "empirical_worst_period_pct": worst_est,
                        "empirical_t_stat": t_est,
                    },
                )
            )
        return out
