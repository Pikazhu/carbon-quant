---
name: quant-llm-driver
description: >-
  Guides the agent and external callers on using CarbonQuant's universal LLM Driver
  to synthesize prompts, execute web-deployed tasks, run point-in-time A-share semantic
  factor scoring, generate deep stock research memos, and manage custom API keys or
  the auto-discovered cc-switch default profile (gpt-6.2-sol). Use this skill whenever
  invoking LLMs inside CarbonQuant, deploying web LLM tasks, or running semantic quant analysis.
---

# CarbonQuant Universal LLM Driver Skill (`quant-llm-driver`)

CarbonQuant provides a unified, provider-agnostic LLM Driver (`carbon_quant.llm`) capable of:
1. **Synthesizing & executing generic Web-deployed tasks** (arbitrary business/automation prompts with optional meta-prompt compilation and strict JSON extraction).
2. **Running Point-in-Time Quantitative Semantic Analysis** (scoring A-share news, CNINFO official announcements, index rebalance catalysts, crowdedness, and red-flag risk vetoes without future-date leakage).
3. **Generating Deep Research Memos & Investment Committee Backtest Critiques**.

## Key & Model Resolution Priority (`default` = `gpt-6.2-sol`)

1. **Environment Override (Highest Priority — for external custom keys)**:
   Set `CARBON_LLM_API_KEY` (and optional `CARBON_LLM_BASE_URL`, `CARBON_LLM_MODEL`) in `.env` or process environment.
2. **Web UI / Local Custom Profile (`config/llm_profiles.local.json`, gitignored)**:
   Register or switch named profiles via `POST /api/llm/profiles` or the Web Workbench **LLM驱动中心** tab.
3. **Automatic `cc-switch` Extraction (`default` fallback)**:
   Automatically reads the currently selected Codex/ChatGPT provider key and `base_url` from `~/.cc-switch/cc-switch.db` in read-only mode, defaulting to model `gpt-6.2-sol` and supporting both `/v1/chat/completions` and `/v1/responses` wire APIs seamlessly.

## Quick Start Workflows

### 1. CLI Execution (Standalone Helper Script)

Use [invoke_llm.py](./scripts/invoke_llm.py) from the workspace root `e:\carbon量化`:

```powershell
# A. Execute a generic Web/automation task (with optional meta-prompt synthesis)
python .agents/skills/quant-llm-driver/scripts/invoke_llm.py web-task --goal "提炼中证指数样本调整规则核心变化" --synthesize --json

# B. Run point-in-time A-share semantic scoring on a ticker
python .agents/skills/quant-llm-driver/scripts/invoke_llm.py semantic --code 301308 --name 江波龙 --as-of 2026-11-18

# C. Inspect active LLM profiles (keys are safely masked)
python .agents/skills/quant-llm-driver/scripts/invoke_llm.py profiles
```

### 2. Python SDK Usage (Inside Strategies, Factors, or Scripts)

```python
from carbon_quant.llm import get_llm_driver, SemanticQuantAnalyzer

driver = get_llm_driver()

# Generic prompt execution or Web-deployed task
res = driver.execute_web_task(
    task_goal="总结以下回购公告的注销比例与价格上限吸引力",
    context_data={"code": "600519", "objective": "注销并减少注册资本", "pct_upper": 1.2},
    constraints="输出JSON，包含 attractiveness_0_100 与 key_takeaway",
    expect_json=True,
    auto_synthesize_prompt=False,
)
print(res["json"])

# Point-in-time Quant Semantic Factor & Veto Analysis
analyzer = SemanticQuantAnalyzer(driver)
card = analyzer.analyze_stock(
    code="688041",
    name="海光信息",
    as_of_date="2026-11-18",
    event_context="沪深300权重调整与多因子评分",
)
print(card.to_dict())
```

### 3. External HTTP REST API (When CarbonQuant Server is Running on `:8688`)

- `GET /api/llm/profiles` — List configured & auto-discovered profiles (`default` -> `gpt-6.2-sol`).
- `POST /api/llm/profiles` — Add or update a custom API key / base URL / model.
- `POST /api/llm/web-task` — Run any deployed Web task (`task_goal`, `context_data`, `constraints`, `auto_synthesize_prompt`, `expect_json`).
- `POST /api/llm/semantic-score` — Run point-in-time semantic quant scoring for a ticker (`code`, `as_of_date`, `event_context`).
- `POST /api/research/deep-dive` — Trigger full quant + LLM deep-research report on a candidate stock.

## Schema & Anti-Bias Reference

See [prompt_schemas.md](./references/prompt_schemas.md) for full JSON output contracts and point-in-time (`as_of_date`) anti-lookahead rules.

## Validation Step

Run `python .agents/skills/quant-llm-driver/scripts/invoke_llm.py ping` to verify live connectivity, model (`gpt-6.2-sol`), wire protocol, and latency.
