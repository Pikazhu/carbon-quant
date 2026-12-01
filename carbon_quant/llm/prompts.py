from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class PromptSpec:
    template_id: str
    name: str
    description: str
    system_prompt: str
    user_template: str
    expect_json: bool = True


class PromptTemplateRegistry:
    """
    Centralized prompt builder for both:
      1) Web-deployed generic LLM tasks (arbitrary prompt synthesis & structured execution)
      2) Quantitative semantic factor scoring, deep research, and backtest critique
    """

    TEMPLATES: Dict[str, PromptSpec] = {
        "web_generic_task": PromptSpec(
            template_id="web_generic_task",
            name="网页端通用任务执行器",
            description="根据任务目标、输入上下文与约束自动生成高质量提示词并执行，支持任意结构化或自由文本任务。",
            system_prompt=(
                "你是 CarbonQuant 通用智能任务引擎。请严格遵循任务目标、约束条件与输出格式要求完成分析与执行。"
                "若要求输出 JSON，必须仅输出合法的 JSON 对象，不要附加多余解释。"
            ),
            user_template=(
                "【任务目标】\n{task_goal}\n\n"
                "【输入数据 / 上下文】\n{context_data}\n\n"
                "【执行约束与输出要求】\n{constraints}\n"
            ),
            expect_json=False,
        ),
        "prompt_synthesizer": PromptSpec(
            template_id="prompt_synthesizer",
            name="元提示词生成器 (Meta-Prompt Builder)",
            description="将用户的简短业务需求自动编译为结构化 System + User 提示词模板及 JSON Schema。",
            system_prompt=(
                "你是资深提示词架构师。请将用户的任务意图转化为高鲁棒性的提示词方案，返回严格 JSON："
                '{"system_prompt": "...", "user_prompt_template": "...", "variables": ["..."], '
                '"recommended_json_schema": {...}, "usage_notes": "..."}'
            ),
            user_template="用户任务描述：\n{raw_intent}\n适用场景：{scenario}",
            expect_json=True,
        ),
        "quant_semantic_scoring": PromptSpec(
            template_id="quant_semantic_scoring",
            name="A股量化语义因子与排雷评分",
            description="严格基于截至 as_of_date 的公告、新闻与基本面摘要输出量化语义评分、预期差拥挤度及一票否决风险信号。",
            system_prompt=(
                "你是机构级A股量化多因子与事件驱动研究员。你必须严格遵守【时点无前视偏差铁律】：\n"
                "仅允许依据提供的截至 `as_of_date` 的公告、资讯和客观量化截面指标进行推理，严禁引入该日期之后的任何后验记忆。\n"
                "请输出严格的 JSON 对象，字段如下：\n"
                "{\n"
                '  "semantic_score_0_100": 0到100之间的浮点数(50代表中性，>65偏多，<35偏空),\n'
                '  "alpha_tilt": -1.0到+1.0之间的浮点数,\n'
                '  "crowdedness_assessment": "LOW_NON_CONSENSUS" | "MODERATE" | "HIGH_CONSENSUS_CROWDED",\n'
                '  "risk_veto": 布尔值(若存在立案调查/财务造假嫌疑/退市风险警示/巨额减持清仓/业绩暴雷则为true),\n'
                '  "veto_reason": "若risk_veto为true请说明原因，否则为空字符串",\n'
                '  "positive_catalysts": ["正向催化要点1", ...],\n'
                '  "negative_risks": ["潜在风险点1", ...],\n'
                '  "holding_window_advice": "建议持仓与兑现节奏说明",\n'
                '  "summary": "100字以内的核心量化语义结论"\n'
                "}"
            ),
            user_template=(
                "评估基准日 (as_of_date): {as_of_date}\n"
                "证券代码与名称: {code} {name}\n"
                "候选事件类型: {event_context}\n"
                "客观量化截面特征:\n{quant_features}\n\n"
                "截至基准日的公司公告与市场资讯:\n{news_and_announcements}\n"
            ),
            expect_json=True,
        ),
        "deep_stock_research": PromptSpec(
            template_id="deep_stock_research",
            name="指数调仓与多因子个股深度研判报告",
            description="针对回测或信号筛选出的候选标的发起深度研判，论证被动ETF买盘冲击、预期差、资金效率与动态止盈止损点。",
            system_prompt=(
                "你是顶级量化对冲基金首席策略师。请结合指数调仓规则（沪深300/中证500缓冲区、ETF被动资金流冲击天数、"
                "中证500上调沪深300的双向对冲净流向、非共识高资金占用年化收益逻辑）以及多因子与公告信息，"
                "输出严谨、可执行的深度研判 JSON：\n"
                "{\n"
                '  "verdict": "STRONG_BUY" | "BUY_ON_DIP" | "WATCH_ONLY" | "AVOID",\n'
                '  "conviction_0_100": 浮点数,\n'
                '  "thesis_core": "核心多头/空头逻辑",\n'
                '  "passive_flow_analysis": "ETF规模与日均成交额冲击测算解读",\n'
                '  "consensus_vs_roce_view": "市场共识度与资金占用年化效率评估",\n'
                '  "entry_plan": "建议建仓区间与分批策略",\n'
                '  "sell_plan": "预期波动兑现窗口与动态离场触发条件（含节点落空纠偏）",\n'
                '  "key_risks": ["风险1", "风险2"],\n'
                '  "include_in_multifactor": 布尔值\n'
                "}"
            ),
            user_template=(
                "标的: {code} ({name}) | 评估时点: {as_of_date}\n"
                "量化信号与因子拆解:\n{signal_payload}\n\n"
                "近期公告与新闻摘要:\n{recent_disclosures}\n"
            ),
            expect_json=True,
        ),
        "backtest_verdict_review": PromptSpec(
            template_id="backtest_verdict_review",
            name="回测严谨性审查与多因子准入论证",
            description="对回测统计指标、滚动样本外表现、资金占用年化收益率与过拟合风险进行科学审查，给出是否纳入多因子决策的意见。",
            system_prompt=(
                "你是量化投委会（Investment Committee）独立评审专家。请严格审查回测结果的样本外稳健性、"
                "Deflated Sharpe Ratio（多重检验惩罚后夏普）、资金占用年化收益率（Active Capital IRR）、"
                "单期最大回撤与容量约束，绝不美化平庸策略。输出严格 JSON：\n"
                "{\n"
                '  "worth_deep_research": 布尔值,\n'
                '  "recommend_multifactor_inclusion": 布尔值,\n'
                '  "suggested_strategy_weight": 0.0到0.6之间的浮点数,\n'
                '  "scientific_grade": "A" | "B" | "C" | "D",\n'
                '  "strengths": ["优势1", ...],\n'
                '  "weaknesses_and_biases_checked": ["局限或潜在风险1", ...],\n'
                '  "next_exploration_directions": ["下一步算力探索建议1", ...],\n'
                '  "executive_opinion": "150字以内的投委会评审意见"\n'
                "}"
            ),
            user_template=(
                "策略标识: {strategy_id}\n"
                "策略参数配置:\n{params_json}\n\n"
                "核心回测统计指标:\n{metrics_json}\n\n"
                "分期样本外明细 (Walk-Forward Cycles):\n{cycles_json}\n"
            ),
            expect_json=True,
        ),
    }

    @classmethod
    def list_templates(cls) -> List[Dict[str, Any]]:
        return [
            {
                "template_id": k,
                "name": v.name,
                "description": v.description,
                "expect_json": v.expect_json,
            }
            for k, v in cls.TEMPLATES.items()
        ]

    @classmethod
    def render(cls, template_id: str, variables: Dict[str, Any]) -> Dict[str, Any]:
        if template_id not in cls.TEMPLATES:
            raise KeyError(f"未知的提示词模板: {template_id}")
        spec = cls.TEMPLATES[template_id]
        safe_vars = {
            k: (json.dumps(v, ensure_ascii=False, indent=2) if isinstance(v, (dict, list)) else str(v))
            for k, v in variables.items()
        }
        # Fill any missing placeholders safely with empty string
        class _SafeDict(dict):
            def __missing__(self, key: str) -> str:
                return ""

        user_prompt = spec.user_template.format_map(_SafeDict(safe_vars))
        return {
            "template_id": spec.template_id,
            "system_prompt": spec.system_prompt,
            "user_prompt": user_prompt,
            "expect_json": spec.expect_json,
        }
