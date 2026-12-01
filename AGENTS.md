# CarbonQuant Project Rules & Agent Guide

> 本文件为 `CarbonQuant` 项目的长期强约束规范，每次对话自动生效。所有新增策略、回测研究、后端接口、前端界面与线上运维改动均须严格遵守。

---

## 1. 严格 Point-in-Time 与实证纪律（Zero Look-Ahead / Zero Survivorship Bias）
1. **历史数据严禁未来函数**：
   - 历史指数成分必须经由 `DataHub.get_index_members_pit()` 获取，严禁拿当前最新权重表（`closeweight.xls`）反推历史。
   - 历史股本必须走 `get_shares_as_of(codes, cutoff)`（严格 `END_DATE <= cutoff`）。
   - 新闻与巨潮公告在传入 `SemanticQuantAnalyzer` 前必须过滤 `date <= as_of_date`。
   - 财报、预告、减持、解禁、股东户数、龙虎榜等事件/基本面特征拼接必须采用严格向后滞后对齐（`merge_asof(..., direction="backward", allow_exact_matches=False)`，按真实披露日次日生效），严禁财报报告期当日泄露。
2. **先严谨样本外实证，再上线改动**：
   - 任何新因子、模型架构、止损/止盈规则、仓位配比或集中度调整，必须先通过多年份样本外滚动回测（扣除真实双边佣金、印花税与滑点）且证实正优化后才可上线；禁止凭直觉添加负优化逻辑。
   - 已实证证伪的规则不得反复引入（例如：对全天候中小盘 O6 强加 `-8%/-10%` 价格止损、一刀切硬剔除所有财报亏损股、盲目改用分数 Softmax 动态加权取代 Top-5 等权、或强行提高调仓频次至日频/2日频触发换手成本墙）。
   - 已实证正优化的硬排雷门禁（`Gate_4+CSRC`：未来 30 日解禁 `≥5%`、近 30 日大股东减持、近 30 日董监高减持 `≥1,000万`、高商誉 `≥35%`、近 180 日证监会立案/退市警示）必须保持默认开启；巨潮公告核验采用礼貌单线程防 403 缓存与双向分值修正（确认无负面小幅加分、司法拍卖/轮候冻结/监管问询/低现金扣分、拉取受限时绝不阻塞并以页面小浮层提醒缺失明细）。

---

## 2. 全站统一量化综合评分规范（严禁跨策略分数倒挂）
1. **唯一全局打分尺子**：
   - 全站所有策略（指数调整、240 真空席位、全天候中小盘多因子、日历宽基 ETF、港股通及任何未来新增策略）的 `score_100` / `final_score` / `quant_score` **必须共用与 `carbon_quant/scoring/composer.py` 完全一致的单位时间预期超额映射公式**：
     ```text
     ev_15d_equiv   = expected_excess_pct * (15.0 / expected_holding_trading_days)
     cred_factor    = 0.45 + 0.55 * clamp(strategy_scientific_score / 100.0, 0.0, 1.0)
     unified_score  = clamp(54.0 + ev_15d_equiv * 8.2 * cred_factor, 12.0, 98.0)
     ```
   - **严禁**任何单策略私自用池内 Z-score 或排名百分位强行拉伸成 `85–95` 分，避免出现「单期期望收益低但评分反而更高」的跨策略倒挂。
   - **严禁**硬编码未按公式折算的兜底评分（如直接写死 `83.0`）。
2. **跨策略单调阶梯参考与回归保护**：
   - 正常状态下全站评分应严格单调对应单位时间预期超额：指数调仓主力新进（`+4.0%~+4.3%/15日` → `84~87分`）> 指数调仓 240 真空席位（`+2.7%/15日` → `75分`）> 全天候中小盘 O6 精选 5 股（`+1.0%/10日 ≈ +1.5%/15日` → `65~67分`）> 全天候中小盘递补候选（`~63分`）> 日历宽基 ETF（`+1.35%/20日 ≈ +1.0%/15日` → `~61.5分`）。
   - 单期分数反映**当下窗口爆发力**（决定主页资金优先级），全年复合超额则反映**复利频次**（如 O6 每年 24 期滚动）；页面与解读应同时说清两者，避免误解。
   - 新增或修改任意策略评分后，必须在 `tests/test_system_rigor.py` 中覆盖跨策略单调性断言。

---

## 3. 实盘执行约束、集中度与券商合规红线
1. **券商合规底线**：
   - 券商已明确禁用 QMT `mini/独立交易`、策略文件读写及外网访问；**严禁**提出任何绕过券商风控、模拟键鼠外挂或违规接入方案。
   - 所有线上主动策略必须设计为**低维护、手机/终端 2 分钟可手动完成执行**。
2. **持仓集中度与仓位配比**：
   - 主动选股策略默认参考资金基准为 **200 万元**（`2,000,000 RMB`），单期持仓上限为 **≤ 5 只**（支持独立策略/高信念信号动态信念加权：`🛡️ 稳健高胜率` / `⚖️ 均衡性价比` 单股上限 `35%`，`⚡ 高弹性·高波动` 单股控仓上限 `≤ 25%`）；全天候 `U3MidSmallMultiFactorStrategy` 常规单池默认 `top_n=5`（每只等权 `20%`，同行业严格 `≤ 2` 只），并标注每只标的「建议最高买入限价」及高开减分规则。
3. **持有期波动与止盈止损铁律**：
   - 全天候中小盘 O6：**禁止机械价格止损**（仅突发证监会立案调查、ST/退市风险警示等极端基本面黑天鹅才人工无条件清仓）；采用**趋势感知平滑超涨止盈与换弱留强**（暴涨且排名转弱才止盈换股，强趋势主升浪继续持有），同时开启**短期 20% 分红红利税扣分**（`DividendTaxEvaluator`）与**跨指数剔除负向冲击防御盾**（`get_active_index_deletion_shield`）。
   - 指数调仓策略：覆盖沪深 300 / 中证 500 / 中证 1000 及 **科创 50 / 创业板指（`STAR50ChiNextRebalanceStrategy`）**，遵循四阶段时间轴，收割期区分 `E-2~E-1` 提前兑现与 `E-0 14:57` 尾盘狙击；港股通实证证伪 `E+1` 追买（仅保留剔除规避防御），严格执行港股通卖出 `T+2` 现金隔离。

---

## 4. 前端 UI 布局与信息呈现规范
1. **页面 Tab 结构与顺序（未经用户明确要求不得破坏）**：
   1. `🎯 今日最优操作主页`（`tab-home`）：**只展示今日最优操作指令单 + 实时收益曲线**，不得塞入杂项分析模块；自动持仓明细与历史成交流水默认折叠在 `<details>` 内。
   2. `📊 指数调整策略`（`tab-index-rebal`）：专注中证指数调仓/权重新进预测与排雷。
   3. `🚀 全天候中小盘多因子 (O6)`（`tab-u3-o6`）：专注常规窗口期的主动 Top-5 精选、接力状态与实证记录。
   4. 其余数据体检、策略排雷与工具类页签统一后置；**严禁恢复已删除的无用「立项论证（`tab-backtest`）」页签**。
2. **操作指引必须「说人话」且必备字段齐全**：
   - 禁止向用户直接暴露晦涩内部术语作为操作指示（如 `池排1`、`切片A/B` 替代买卖建议）。
   - **主页与每个策略页的每一行推荐标的，必须同时包含以下 4 项核心信息**：
     1. 明确操作指令、风险收益分级徽章与目标仓位（百分比 + 200 万对应参考金额）；
     2. **全站统一量化综合评分**（`XX.X / 100`，并注明「全站统一期望口径」）；
     3. 清晰时间窗（建议买入时段、建议最高买入限价、预计持有交易日数、计划退出/检验日）；
     4. 预期收益与**大概率收益区间**（如 `80%` 或 `90%` 历史实证区间 + 历史胜率）。
3. **数据看板指标必须区分口径，杜绝歧义**：
   - 展示本地数据时必须同时写清**长期历史主仓**（如 `5,544 只` 12 年日线主库 `2015–至今`）与**短期全市场日截面快照**（如近 1 年通达信 `~314 天` 截面包）的用途边界，避免用户误以为只有 314 天历史数据。

---

## 5. 数据工程、架构扩展与密钥安全
1. **Local-First Multi-Source Data Hygiene**：
   - 所有行情、指数、ETF 与个股数据查询必须统一走 `carbon_quant.data.get_data_hub()`。
   - 严格保持科创板（`688`/`689`）股数与手数成交量归一化（`volume_shares`）及腾讯实时行情 `f[44]`（流通市值）与 `f[45]`（总市值）字段顺序。
   - 新增 A 股数据接口必须参考 `.agents/skills/a-stock-data/SKILL.md`，优先选用腾讯/交易所官方等稳定源，东财接口必须走限流封装（`em_get`）。
2. **LLM Driver & Secret Hygiene**：
   - 网页端 LLM 工作台与 `/api/llm/*`、`/api/research/deep-dive` 默认关闭并隐藏（`enable_web_llm: false`），公网/反向代理写接口强制隔离；`LLMDriver.upsert_profile()` 强制禁止非授权外泄与内网 SSRF。
   - 所有内部 Python 大模型调用必须经由 `.agents/skills/quant-llm-driver/SKILL.md` 与 `carbon_quant.llm.get_llm_driver()`；严禁在任何源码中硬编码原始 API Key，密钥仅从 `~/.cc-switch/cc-switch.db`（`default` -> `gpt-6.2-sol`）、`.env` 或被 `.gitignore` 忽略的 `config/llm_profiles.local.json` 动态发现。
3. **Multi-Strategy & Multi-Index Extensibility**：
   - 所有新策略必须继承 `BaseQuantStrategy`（`carbon_quant/strategies/base.py`）并输出标准 `StrategySignal` + `SellPlan`。
   - 新增指数必须先在 `carbon_quant/universes/index_registry.py` 注册 `IndexDefinition`。

---

## 6. 远程算力、部署上线与验证闭环
1. **外部 GPU 算力用完必停必核账**：
   - 使用 Colab GPU（如 A100）完成实验后，必须立即彻底关闭/断开 runtime，并核查活跃会话为 `0 active / 0.00/hr` 及剩余算力点数，严禁后台空转烧额度。
2. **生产环境基准与发布闭环**：
   - 生产服务器：SSH 别名 `portfolio-server`，代码目录 `/srv/quant/app`，Python 虚拟环境 `/srv/quant/.venv/bin/python`，主服务 `quant-api.service`（`127.0.0.1:8100`）与 `quant-explorer.service`，线上域名 `https://gupiao.maochudao.online/`。
   - O6 定时任务：由 `portfolio-server` crontab（工作日 `18:30` 北京时间，自动每季度用近 3 年 PIT 数据滚动重训）自动维护。
   - **完整交付验收流程（缺一不可）**：本地静态检查（`py_compile` / `node --check`）→ 本地 `pytest tests/test_system_rigor.py` 全通过 → 同步至 `portfolio-server` 并重启服务 → 远程 `pytest` 全通过 → 线上 `https://gupiao.maochudao.online/` 真实 API 返回值复核。

---

## 7. Git 版本管理、自动提交与适时推送规范
1. **仓库与分支基准**：
   - 主分支：`main`；私有远端：`origin`（`https://github.com/Pikazhu/carbon-quant.git`）。
   - 常规功能与修复在验证通过后直接提交至 `main`，保持清晰线性历史；高风险架构重构或大型实验可先开 `feat/<topic>` 或 `exp/<topic>` 分支，实证与测试通过后再合并回 `main`。
2. **重大更新自动提交**：
   - 每当完成独立里程碑或重大更新（新增/调优策略、实证通过的模型或风控升级、前后端核心功能变更、核心测试补全、线上部署闭环、项目规范更新等）并在本地静态检查与相关测试通过后，Agent 须**主动执行 `git add` + `git commit`**，无需等待用户再次提醒。
   - 提交信息统一采用 Conventional Commits 规范：`feat:`、`fix:`、`refactor:`、`perf:`、`test:`、`docs:`、`chore:`（可带模块作用域，如 `feat(u3): ...`、`fix(api): ...`），简明概括改动内容与原因。
3. **提交前安全与体积红线**：
   - 每次提交前必须先核对 `git status` 与 `git diff --cached --stat`。
   - **严禁**将 `.env*`、`config/llm_profiles.local.json`、原始 API Key/密钥、`data_store/`、`*.db`/`*.sqlite`/`*.parquet`、`catboost_info/`、模型权重（`*.pt`/`*.cbm`/`*.pkl` 等）或临时日志纳入版本库。
4. **适时推送远端（`origin/main`）**：
   - 在以下时机自动执行 `git push origin main`（非交互式 `GIT_TERMINAL_PROMPT=0`）：
     1. 完成线上生产部署与验收闭环后；
     2. 完成重大功能、策略或项目规范里程碑提交后；
     3. 本地提交领先 `origin/main` ≥ 3 个 commit，或单次重要开发会话收尾时。
   - **严禁**推送未通过本地检查/测试的半成品代码；**严禁**对 `main` 分支执行 `git push --force`。

