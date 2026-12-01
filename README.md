# CarbonQuant — A股多因子与指数调仓智能量化系统

CarbonQuant 是一个面向**A股指数定期调整/权重调整与多策略协同**的机构级量化研究与交易决策系统。系统从底层消除前视偏差与幸存者偏差，融合**多源本地数据交叉印证、被动ETF规模冲击测算、非共识资金占用年化收益率（Active Capital IRR）寻优、实时动态卖点纠偏监控、本地算力由粗到精持续探索引擎**以及**通用 LLM 语义驱动服务**。

---

## 核心特性与架构总览

1. **多因子 + LLM 联合评分与多策略科学评分底座 (`carbon_quant/scoring` & `strategies`)**
   - 内置十一大可插拔策略模块（10个量化策略 + 按需LLM语义排雷，共享统一 `BaseQuantStrategy` / `StrategySignal` 协议，由 3 核并行算力探索引擎实时输出多策略科学评分卡动态定权）：
     - `csi_index_rebalance`：**核心旗舰策略（v2精准A股规则）** — 242日逐日 `close × total_a_shares` 精准市值、科创/创业上市满1年与时点盈利核验（覆盖96.6%实际调入）、E-0（第二个周五收盘）兑现（17期实证胜率 82.4%，`t=+3.20`）。
     - `csi1000_rebalance_flow`：**核心实证策略（新增）** — 中证1000纯新进调仓被动资金流策略（严格剔除 500→1000 降级卖盘陷阱，公告后零预测误差！22期实证 `ANN+1→E-0` 净超额 `+1.69%`，2023–26 达 `+4.25%/期 t=+3.23`，`E-5→E-0` 达 `t=+5.78`）。
     - `calendar_style_rotation`：**核心全天候ETF策略（新增）** — A股法定披露日历大小盘风格轮动（`510300` 沪深300ETF ↔ `512100` 中证1000ETF，1/4/12月切大盘防守、2月春季躁动切中证1000；11年实证年化超额 `+5.36%~+6.33%`，`10/11`~`11/11` 年正超额，`t=+4.02~+4.81`）。
     - `index_weight_adjust`：**因果实证核心策略** — 中证分散解禁靠档权重上调策略（结合 `em/lockup` 股东户数区分 `<5%` 分散解禁与 `>=5%` 控股股东伪解禁，19期安慰剂实验验证真解禁组 `E-5/E-3→E-0` 显著正超额而单一大股东组≈0）。
     - `dividend_fcf_quality`：**全天候基本面选股核心（新增）** — 红利自由现金流 + 盈利收益率 + 低换手低波排雷多因子策略（CSI 800，严格剔除亏损股与高质押 `>=20%` 地雷，全收益+真实增量换手成本实证 2023–26 年化超额 `+16.8%~+17.6%`）。
     - `hstech_weight_cap`：**跨市场季度辅助策略（新增）** — 恒生科技指数（`$37.1B` 被动AUM，港股通可买，3/6/9/12月一年4期）季度 8% 权重上限调权策略（权重上调 `dw>=+1%` 17期胜率 `70.6%`，规避权重压回8%下调股 `-1.58% t=-2.24`）。
     - `pead_earnings_drift`：**财报季实证策略** — 财报超预期盈余惯性漂移策略（严格 `notice_date+1` 建仓，营收+净利双确认且温和跳空）。
     - `chip_concentration` / `cross_sectional_momentum`：股东户数骤降筹码集中 & 低换手低波趋势策略（由科学评分卡自动按样本外聚类 t 值动态调权）。
     - `share_buyback_event`：上市公司主动回购事件策略（未完备历史回测，自动限权且仅作共振加分）。
     - `llm_semantic_catalyst`：基于巨潮官方公告 + 东财新闻的无前视偏差 LLM 语义打分与一票否决排雷（`risk_veto`，按需触发）。
   - 指数注册中心（`carbon_quant/universes/index_registry.py`）与跨指数调权雷达（`carbon_quant/monitor/index_weight_monitor.py`）已覆盖 17 只 A股与港股通核心高被动资金指数：`000300`（沪深300）、`000510`（中证A500）、`000905`（中证500）、`000852`（中证1000）、`000688`（科创50·季度10%/40%上限）、`399006`（创业板指·渐进压降至15%新规）、`000016`（上证50）、`H30269`/`000922`（红利低波/中证红利年度调权）、`FTSE_A50`（富时中国A50）、`HSTECH`/`HSI`/`HSCEI`（恒生系季度8%上限）、`931637`/`931573`（港股通互联网/港股通科技）、`HSCI_CONNECT`（港股通定期纳调）与 `MSCI_CHINA`（MSCI中国/A股季度尾盘调权）。

2. **通用 LLM 驱动服务与专属 Skill (`carbon_quant/llm` & `.agents/skills/quant-llm-driver`)**
   - 默认自动从本机 `~/.cc-switch/cc-switch.db` 只读提取当前选中的 Codex/ChatGPT 通道接入 `default` 配置，默认模型锁定 `gpt-6.2-sol`，自动兼容 `/v1/chat/completions` 与 `/v1/responses` 双协议。
   - 支持通过 `.env`（`CARBON_LLM_API_KEY`）、网页端或 `POST /api/llm/profiles` 随时接入自定义 Key 与模型。
   - 同时支持**网页端通用提示词任务部署执行（含元提示词自动编译）**与**量化时点语义评分 / 深度个股研判 / 投委会回测审查**。

3. **本地优先多源数据仓与交叉印证纠偏 (`carbon_quant/data` & `.agents/skills/a-stock-data`)**
   - 集成 6 大独立源：通达信官网每日全市场盘后包（`tdx_pack`）、腾讯实时与复权K线（自动对齐科创板 `688` 股/手单位与总市值/流通市值字段）、Baostock 历史时点成分与估值、中证指数官网权重与调样公告、上交所/深交所官方 ETF 份额、新浪比例复权因子与东财限流股本历史（`RPT_F10_EH_EQUITY`）。
   - **本地优先（Local-First）**：所有日截面、K线、时点股本与指数快照优先读取 `data_store/` 本地 Parquet + SQLite；缺失时增量拉取落盘。
   - **可疑数据多源互验（`DataCrossValidator`）**：自动检测异常跳空、OHLC越界、停牌零量等异常，调取 3 源比对投票纠偏（`VERIFIED` / `RECONCILED` / `SUSPICIOUS`）并写入审计表。

4. **严谨 A 股微结构回测与立项论证 (`carbon_quant/backtest`)**
   - 严格执行 Expanding Walk-Forward（仅用历史前期周期训练预测器）、`T+1` 交割、一字涨停禁买、跌停/停牌顺延卖出、2023-08-28 前后差异化印花税率及成交额参与率冲击滑点。
   - 同时核算日历年化与**资金占用年化收益率（Active Capital IRR）**，引入 **Deflated Sharpe Ratio（DSR，多重检验惩罚夏普置信度）** 防止参数过拟合，自动输出 6 门禁立项意见并支持一键纳入激活多因子权重。

5. **非共识高资金效率寻优 & 实时动态卖点纠偏 (`carbon_quant/explorer` & `monitor`)**
   - 显式对比**头部高命中率共识组合**与**缓冲区非共识高赔率组合（`non_consensus_roce`）**，挖掘未被过度抢跑、被动冲击天数高且持仓紧凑的高资金占用年化标的。
   - 本地算力持续探索引擎内置 `P0~P3` 优先级队列，采用 **Stage-1 粗筛 → Stage-2 局部平原精调（Plateau Stability）** 架构持续迭代。
   - 实时卖点监控器结合最新盘口价格、量比脉冲与目标催化节点，提供**最佳波动兑现窗提示**及**已过应涨节点预期落空实时更正卖出提醒**。

---

## 快速启动

### 1. 初始化本地多源数据、滚动训练与算力粗精寻优
```powershell
python scripts/bootstrap_data_and_train.py
```

### 2. 启动量化 API 与可视化决策工作台（默认 `http://127.0.0.1:8688`）
```powershell
python scripts/run_server.py --start-explorer-daemon
```

### 3. 运行单元测试与严谨性核验
```powershell
python -m unittest discover -s tests -v
```

### 4. 命令行调用通用 LLM 驱动器 Skill
```powershell
python .agents/skills/quant-llm-driver/scripts/invoke_llm.py ping
python .agents/skills/quant-llm-driver/scripts/invoke_llm.py semantic --code 301308 --name 江波龙
```
