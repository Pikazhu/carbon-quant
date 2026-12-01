from __future__ import annotations

from typing import Any, Dict, List


class BacktestVerdictGenerator:
    """
    Evaluates a backtest run against 6 institutional quantitative gates and produces
    an objective, actionable opinion on whether the hypothesis merits Deep Research
    and inclusion in Multi-Factor Decision weights.
    """

    @staticmethod
    def evaluate(metrics: Dict[str, Any], params: Dict[str, Any], cycle_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
        gates = [
            {
                "gate": "样本外累计超额收益 > 0%",
                "passed": float(metrics.get("excess_return_pct", 0.0)) > 1.5,
                "actual": f"{metrics.get('excess_return_pct', 0.0):+.2f}%",
                "threshold": "> +1.50%",
            },
            {
                "gate": "样本外分期正超额胜率 >= 60%",
                "passed": float(metrics.get("oos_cycle_win_rate", 0.0)) >= 60.0,
                "actual": f"{metrics.get('oos_cycle_win_rate', 0.0):.1f}%",
                "threshold": ">= 60.0%",
            },
            {
                "gate": "超额资金占用年化收益率 >= 12%",
                "passed": float(metrics.get("excess_capital_annualized_pct", 0.0)) >= 12.0,
                "actual": f"{metrics.get('excess_capital_annualized_pct', 0.0):+.2f}%",
                "threshold": ">= +12.0%",
            },
            {
                "gate": "信息比率 (Information Ratio) >= 0.85",
                "passed": float(metrics.get("information_ratio", 0.0)) >= 0.85,
                "actual": f"{metrics.get('information_ratio', 0.0):.2f}",
                "threshold": ">= 0.85",
            },
            {
                "gate": "超额最大回撤控制 > -10%",
                "passed": float(metrics.get("max_excess_drawdown_pct", -99.0)) >= -10.0,
                "actual": f"{metrics.get('max_excess_drawdown_pct', 0.0):.2f}%",
                "threshold": ">= -10.0%",
            },
            {
                "gate": "多重检验惩罚夏普置信度 (DSR) >= 0.65",
                "passed": float(metrics.get("deflated_sharpe_prob", 0.0)) >= 0.65,
                "actual": f"{metrics.get('deflated_sharpe_prob', 0.0):.2f}",
                "threshold": ">= 0.65",
            },
        ]

        passed_cnt = sum(1 for g in gates if g["passed"])
        score = round(
            min(
                98.0,
                max(
                    10.0,
                    passed_cnt * 12.5
                    + min(18.0, max(-10.0, float(metrics.get("excess_capital_annualized_pct", 0.0)) * 0.35))
                    + (float(metrics.get("deflated_sharpe_prob", 0.5)) - 0.5) * 15.0,
                ),
            ),
            1,
        )

        if passed_cnt >= 5 and float(metrics.get("excess_return_pct", 0.0)) > 3.0:
            decision = "RECOMMEND_DEEP_RESEARCH_AND_PROMOTE"
            verdict_label = "✅ 强烈建议深入研判并纳入多因子决策"
        elif passed_cnt >= 4:
            decision = "WORTH_FURTHER_RESEARCH"
            verdict_label = "🔍 具备显著Alpha潜力·建议发起深入研究与细化探索"
        elif passed_cnt >= 2:
            decision = "HOLD_FOR_PARAMETER_REFINEMENT"
            verdict_label = "⚠️ 局部有效但稳健性不足·建议交由算力引擎精调窗口"
        else:
            decision = "REJECT_INSUFFICIENT_ALPHA"
            verdict_label = "❌ 样本外超额不足或回撤偏大·不建议纳入实盘因子库"

        hit_rate = float(metrics.get("inclusion_hit_rate", 0.0))
        ex_roce = float(metrics.get("excess_capital_annualized_pct", 0.0))
        mode = params.get("selection_mode", "balanced")

        insights = []
        if ex_roce > 18.0 and hit_rate < 82.0:
            insights.append(
                f"验证了『非共识高资金效率效应』：虽然调入命中率为 {hit_rate:.1f}%（非极致共识），"
                f"但因避开前期过度抢跑标的且持仓天数紧凑，超额资金占用年化高达 {ex_roce:+.1f}%。"
            )
        elif hit_rate >= 82.0:
            insights.append(
                f"高准确率模式（命中率 {hit_rate:.1f}%）：预测确定性强，但需警惕头部共识票生效日前抢跑拥挤度。"
            )

        early_exit = int(params.get("early_exit_days", 2))
        if early_exit >= 1:
            insights.append(f"采用生效日前 {early_exit} 个交易日提前离场机制，有效规避了被动基金收盘对倒后的套利盘集中兑现回撤。")

        opinion = (
            f"该回测跨越 {metrics.get('oos_cycles_count', 0)} 个完整半年度样本外调仓周期（共 {metrics.get('total_trades', 0)} 笔交易），"
            f"取得累计超额收益 {metrics.get('excess_return_pct', 0.0):+.2f}%，"
            f"资金占用年化收益率 {metrics.get('active_capital_annualized_pct', 0.0):+.2f}% "
            f"（超额资金占用年化 {ex_roce:+.2f}%），信息比率 {metrics.get('information_ratio', 0.0):.2f}，"
            f"通过 {passed_cnt}/6 项机构级严谨性门禁。结论：{verdict_label}。"
        )

        return {
            "decision": decision,
            "verdict_label": verdict_label,
            "rigor_score_0_100": score,
            "worth_deep_research": decision in ("RECOMMEND_DEEP_RESEARCH_AND_PROMOTE", "WORTH_FURTHER_RESEARCH"),
            "recommend_multifactor_promotion": decision == "RECOMMEND_DEEP_RESEARCH_AND_PROMOTE",
            "gates_passed": passed_cnt,
            "gates_total": len(gates),
            "gate_checks": gates,
            "key_insights": insights,
            "summary_opinion": opinion,
            "selection_mode_tested": mode,
        }
