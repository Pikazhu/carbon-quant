from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carbon_quant.backtest import IndexRebalanceBacktestEngine
from carbon_quant.data import get_data_hub
from carbon_quant.explorer import get_explorer_engine
from carbon_quant.llm import get_llm_driver
from carbon_quant.monitor import get_exit_advisor
from carbon_quant.scoring import get_composer
from carbon_quant.strategies import CSIRebalanceStrategy
from carbon_quant.universes import get_index_registry


def main() -> None:
    t0 = time.time()
    hub = get_data_hub()
    reg = get_index_registry()
    strat = CSIRebalanceStrategy(hub, reg)
    bt = IndexRebalanceBacktestEngine(hub=hub)
    explorer = get_explorer_engine()
    composer = get_composer()
    advisor = get_exit_advisor()

    print("=== [1/7] 同步深交所官方交易日历、中证公告与沪深ETF实时被动规模 ===")
    tdays = hub.get_trading_days("2022-05-01", "2026-12-31")
    print(f"  交易日历已缓存: {len(tdays)} 个交易日 ({tdays[0]} ~ {tdays[-1]})")

    anns = hub.sync_csindex_announcements()
    print(f"  中证指数官方公告已同步: {len(anns)} 条 (最新: {anns[0]['publish_date']} {anns[0]['title'] if anns else ''})")

    aum_map = hub.get_total_passive_aum_by_index()
    for idx_c, info in aum_map.items():
        print(f"  指数 {idx_c} 被动追踪总规模: {info.get('total_passive_aum_yi')} 亿元 (场内ETF {info.get('etf_aum_yi')} 亿)")

    print("\n=== [2/7] 执行多数据源交叉印证自检 (TDX盘后包 × 腾讯K线 × Baostock × 新浪复权) ===")
    for sym, dt in [("600519", "2026-10-30"), ("688041", "2026-10-30"), ("300750", "2026-10-30"), ("002594", "2026-06-26")]:
        rec = hub.cross_validate_stock_date(sym, dt)
        print(f"  [{rec.status}] {sym} @ {dt}: {rec.reason}")

    print("\n=== [3/7] 构建各半年度无前视偏差(Point-in-Time)特征截面 (2023-06 ~ 2026-12) ===")
    all_cycles = reg.get_csi_cycles(include_upcoming=True)
    for cyc in all_cycles:
        tc = time.time()
        df_c = strat.build_cycle_features(cyc)
        add300 = int((df_c["actual_add_300"] == 1).sum()) if cyc.is_announced_official else -1
        add500 = int((df_c["actual_add_500"] == 1).sum()) if cyc.is_announced_official else -1
        print(
            f"  周期 {cyc.cycle_id} (考察截止 {cyc.review_end}, 公告 {cyc.announce_date}): "
            f"候选池 {len(df_c)} 只 | 实际新进300={add300} 实际新进500={add500} ({time.time()-tc:.1f}s)"
        )

    print("\n=== [4/7] 评估样本外滚动调仓预测准确率 (Walk-Forward Out-of-Sample Accuracy) ===")
    acc = strat.evaluate_walk_forward_accuracy(model_type="ensemble")
    for idx_c, summary in acc.items():
        print(
            f"  指数 {idx_c}: 平均 Top-K 准确率={summary.avg_precision_top_k*100:.1f}% | "
            f"平均召回率={summary.avg_recall*100:.1f}% | ROC-AUC={summary.avg_roc_auc:.3f} | Brier={summary.avg_brier_score:.4f}"
        )

    print("\n=== [5/7] 运行基准与非共识高资金效率回测对比 (T+1 · 涨跌停 · 真实交易成本) ===")
    res_cons = bt.run_backtest(
        window_mode="pre_announce_ambush",
        selection_mode="high_precision_consensus",
        model_type="ensemble",
        prob_min=0.72,
        prob_max=0.99,
        entry_offset_days=8,
        early_exit_days=2,
        persist=True,
    )
    print(
        f"  [对照组·高准确率头部共识] 命中率={res_cons['metrics']['inclusion_hit_rate']}% | "
        f"累计超额={res_cons['metrics']['excess_return_pct']:+.2f}% | "
        f"超额资金占用年化={res_cons['metrics']['excess_capital_annualized_pct']:+.2f}% | "
        f"IR={res_cons['metrics']['information_ratio']}"
    )

    res_roce = bt.run_backtest(
        window_mode="staged_two_tranche",
        selection_mode="non_consensus_roce",
        model_type="ensemble",
        prob_min=0.46,
        prob_max=0.88,
        entry_offset_days=8,
        early_exit_days=2,
        persist=True,
    )
    print(
        f"  [实验组·非共识两段式ROCE] 命中率={res_roce['metrics']['inclusion_hit_rate']}% | "
        f"累计超额={res_roce['metrics']['excess_return_pct']:+.2f}% | "
        f"超额资金占用年化={res_roce['metrics']['excess_capital_annualized_pct']:+.2f}% | "
        f"IR={res_roce['metrics']['information_ratio']} | 结论={res_roce['verdict']['verdict_label']}"
    )

    print("\n=== [6/7] 启动本地算力引擎执行粗筛 → 精调寻优并自动更新多因子权重 ===")
    seed_info = explorer.seed_coarse_to_fine_campaign()
    print(f"  已播种粗筛探索任务: {seed_info}")
    # Execute full coarse batch + automatic fine refinement spawn!
    batch_1 = explorer.run_batch_sync(max_tasks=20)
    batch_2 = explorer.run_batch_sync(max_tasks=10)
    status = explorer.get_status_and_leaderboard(limit=5)
    print(f"  算力探索完成统计: {status['counts_by_status']} | 阶段分布: {status['counts_by_stage']}")
    if status["leaderboard"]:
        champ = status["leaderboard"][0]
        print(
            f"  🏆 最优参数高原冠军: [{champ['stage']}] {champ['hypothesis_family']} | "
            f"科学分={champ['score']} | 超额资金年化={champ['metrics'].get('excess_capital_annualized_pct')}% | "
            f"IR={champ['metrics'].get('information_ratio')}"
        )

    print("\n=== [7/7] 输出 2026-12 最新一期多策略融合荐股并初始化实时卖点监控样板 ===")
    rec_bundle = composer.build_recommendations(selection_mode="active_champion", enable_companion_strategies=True, top_k=15)
    top_picks = rec_bundle["recommendations"]
    print(f"  激活权重版本: {rec_bundle['weights_info']['version_id']} (来源: {rec_bundle['weights_info']['source']})")
    for i, r in enumerate(top_picks[:8], 1):
        print(
            f"  #{i} {r['code']} {r['name']} [{r['index_code']}·{r['event_type']}] "
            f"总分={r['final_score']} | P_inc={r['inclusion_prob']*100:.1f}% | "
            f"净买盘={r['net_passive_flow_yi']:.2f}亿 ({r['flow_impact_days']:.2f}天) | "
            f"预期资金年化={r['capital_annualized_return_pct']}% | 目标离场={r['sell_plan']['target_exit_date']}"
        )

    # Seed top 3 picks into real-time exit monitor if empty
    cur_pos = advisor.evaluate_all_positions()["positions"]
    if not cur_pos and top_picks:
        for r in top_picks[:3]:
            advisor.add_position(
                code=r["code"],
                name=r["name"],
                entry_price=r["current_price"],
                strategy_id=r["strategy_id"],
                event_type=r["event_type"],
                target_exit_date=r["sell_plan"]["target_exit_date"],
                expected_peak_window=r["sell_plan"]["expected_peak_window"],
                quant_score=r["final_score"],
                inclusion_prob=r["inclusion_prob"],
            )
        print("  已将前 3 只高分候选股载入『实时价格与动态卖点纠偏监控』。")

    # Quick LLM connectivity check on default cc-switch gpt-6.2-sol
    try:
        ping = get_llm_driver().invoke(
            '请返回严格JSON: {"llm_ready": true, "mode": "carbon_quant"}',
            expect_json=True,
            task_type="bootstrap_check",
        )
        print(f"  LLM 驱动器就绪: model={ping['model']} source={ping['provider_source']} latency={ping['latency_ms']}ms")
    except Exception as exc:
        print(f"  LLM 驱动器提示: {exc}")

    print(f"\n✅ 全流程初始化、多源核验、滚动训练与算力寻优全部完成！总耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
