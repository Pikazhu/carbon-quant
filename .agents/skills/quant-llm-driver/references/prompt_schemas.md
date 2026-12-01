# CarbonQuant LLM Prompt Schemas & Anti-Lookahead Guardrails

## 1. Point-in-Time (`as_of_date`) Guardrail
When invoking `quant_semantic_scoring` for any historical or live evaluation date `as_of_date`:
1. All CNINFO announcements and Eastmoney news items MUST be filtered by `timestamp <= as_of_date` before prompt construction (`SemanticQuantAnalyzer` enforces this automatically).
2. Never inject future prices, post-cutoff index inclusion outcomes, or ex-post earnings into `quant_features`.
3. In historical walk-forward backtesting over hundreds of stocks, quantitative factors provide the deterministic point-in-time base score, while LLM semantic scoring operates as an on-demand / live candidate overlay (`semantic_blend_max_weight <= 0.20`) + **Red-Flag Risk Veto (`risk_veto=True`)** so backtests remain 100% reproducible and free of LLM pretraining leakage.

## 2. Built-in Template JSON Contracts

### `quant_semantic_scoring`
```json
{
  "semantic_score_0_100": 72.5,
  "alpha_tilt": 0.45,
  "crowdedness_assessment": "LOW_NON_CONSENSUS",
  "risk_veto": false,
  "veto_reason": "",
  "positive_catalysts": ["三季报扣非净利高增", "股份回购注销实施中"],
  "negative_risks": ["短期行业估值波动"],
  "holding_window_advice": "建议于公告日前后逢低分批介入，生效日前2个交易日兑现",
  "summary": "基本面扎实且舆情尚未过度发酵，具备非共识指数调仓博弈价值。"
}
```

### `deep_stock_research`
```json
{
  "verdict": "STRONG_BUY",
  "conviction_0_100": 81.0,
  "thesis_core": "...",
  "passive_flow_analysis": "...",
  "consensus_vs_roce_view": "...",
  "entry_plan": "...",
  "sell_plan": "...",
  "key_risks": ["..."],
  "include_in_multifactor": true
}
```

### `backtest_verdict_review`
```json
{
  "worth_deep_research": true,
  "recommend_multifactor_inclusion": true,
  "suggested_strategy_weight": 0.35,
  "scientific_grade": "A",
  "strengths": ["..."],
  "weaknesses_and_biases_checked": ["..."],
  "next_exploration_directions": ["..."],
  "executive_opinion": "..."
}
```
