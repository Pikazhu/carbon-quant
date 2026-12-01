from __future__ import annotations

import calendar
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

SHANGHAI_TZ = timezone(timedelta(hours=8))


@dataclass
class RebalanceCycle:
    cycle_id: str                # e.g. '2026-12'
    review_start: str            # e.g. '2025-11-01'
    review_end: str              # e.g. '2026-10-30'
    announce_date: str           # Official or expected announcement date (late May / late Nov)
    rebalance_close_date: str    # Passive ETF trade execution close (2nd Friday of Jun / Dec)
    effective_date: str          # Next trading day open after 2nd Friday
    is_announced_official: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IndexDefinition:
    index_code: str
    name: str
    market_scope: str            # 'CN_ASHARE' | 'HK_CONNECT' | 'CN_HK_CROSS' | 'US_EQUITY'
    provider: str                # 'csi' | 'cni' | 'hsi' | 'msci' | 'ftse' | 'nasdaq'
    constituent_count: int
    rebalance_months: List[int]
    turnover_cap_pct: float
    buffer_in_rank: int
    buffer_keep_rank: int
    liquidity_keep_top_pct: float
    benchmark_etf: str
    enabled: bool = True
    notes: str = ""
    # Extended scientific weight-adjustment monitoring metadata
    rebalance_frequency: str = "SEMI_ANNUAL"      # 'QUARTERLY' | 'SEMI_ANNUAL' | 'ANNUAL'
    rebalance_rule: str = "SECOND_FRIDAY"         # 'FIRST_FRIDAY' | 'SECOND_FRIDAY' | 'THIRD_FRIDAY' | 'LAST_TRADING_DAY'
    single_stock_cap_pct: Optional[float] = None  # e.g. 10.0, 8.0, 15.0
    top5_cap_pct: Optional[float] = None          # e.g. 40.0, 60.0
    weight_scheme: str = "FREE_FLOAT_TIERED"      # 'FREE_FLOAT_TIERED' | 'FREE_FLOAT_CAPPED' | 'DIVIDEND_YIELD_CAPPED' | 'MSCI_FIF_MCAP' | 'FTSE_FREE_FLOAT' | 'CONNECT_ELIGIBILITY'
    monitoring_tier: str = "MONITORED_RULE_BASED" # 'ACTIVE_SCORED' | 'MONITORED_RULE_BASED' | 'ARCHIVED_OFF_FOCUS'
    weight_data_source: str = "csindex"           # 'csindex' | 'cnindex' | 'hsi_local' | 'calendar_only'

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _nth_friday(year: int, month: int, n: int) -> date:
    cal = calendar.monthcalendar(year, month)
    fridays = [week[calendar.FRIDAY] for week in cal if week[calendar.FRIDAY] != 0]
    return date(year, month, fridays[n - 1])


def _second_friday(year: int, month: int) -> date:
    return _nth_friday(year, month, 2)


def _last_weekday_of_month(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _next_monday(d: date) -> date:
    days_ahead = (7 - d.weekday()) % 7
    return d + timedelta(days=days_ahead or 7)


# Verified historical CSIndex semi-annual rebalancing calendar (from csindex.com.cn official notices)
VERIFIED_CSI_CYCLES: List[RebalanceCycle] = [
    RebalanceCycle("2018-06", "2017-05-01", "2018-04-27", "2018-05-28", "2018-06-08", "2018-06-11", True),
    RebalanceCycle("2018-12", "2017-11-01", "2018-10-31", "2018-12-03", "2018-12-14", "2018-12-17", True),
    RebalanceCycle("2019-06", "2018-05-01", "2019-04-30", "2019-06-03", "2019-06-14", "2019-06-17", True),
    RebalanceCycle("2019-12", "2018-11-01", "2019-10-31", "2019-12-02", "2019-12-13", "2019-12-16", True),
    RebalanceCycle("2020-06", "2019-05-01", "2020-04-30", "2020-06-01", "2020-06-12", "2020-06-15", True),
    RebalanceCycle("2020-12", "2019-11-01", "2020-10-30", "2020-11-27", "2020-12-11", "2020-12-14", True),
    RebalanceCycle("2021-06", "2020-05-01", "2021-04-30", "2021-05-28", "2021-06-10", "2021-06-11", True),
    RebalanceCycle("2021-12", "2020-11-01", "2021-10-29", "2021-11-26", "2021-12-10", "2021-12-13", True),
    RebalanceCycle("2022-06", "2021-05-01", "2022-04-29", "2022-05-27", "2022-06-10", "2022-06-13", True),
    RebalanceCycle("2022-12", "2021-11-01", "2022-10-31", "2022-11-25", "2022-12-09", "2022-12-12", True),
    RebalanceCycle("2023-06", "2022-05-01", "2023-04-28", "2023-05-26", "2023-06-09", "2023-06-12", True),
    RebalanceCycle("2023-12", "2022-11-01", "2023-10-31", "2023-11-24", "2023-12-08", "2023-12-11", True),
    RebalanceCycle("2024-06", "2023-05-01", "2024-04-30", "2024-05-31", "2024-06-14", "2024-06-17", True),
    RebalanceCycle("2024-12", "2023-11-01", "2024-10-31", "2024-11-29", "2024-12-13", "2024-12-16", True),
    RebalanceCycle("2025-06", "2024-05-01", "2025-04-30", "2025-05-30", "2025-06-13", "2025-06-16", True),
    RebalanceCycle("2025-12", "2024-11-01", "2025-10-31", "2025-11-28", "2025-12-12", "2025-12-15", True),
    RebalanceCycle("2026-06", "2025-05-01", "2026-04-30", "2026-05-29", "2026-06-12", "2026-06-15", True),
    RebalanceCycle("2026-12", "2025-11-01", "2026-10-30", "2026-11-27", "2026-12-11", "2026-12-14", True),
]

# Verified official 2026-2027 cross-provider schedules (announce_date, rebalance_close_date, effective_date, is_announced, note)
VERIFIED_PROVIDER_SCHEDULES: Dict[str, List[Tuple[str, str, str, str, bool, str]]] = {
    "hsi": [
        ("2026-03", "2026-02-13", "2026-03-06", "2026-03-09", True, "恒生2025Q4季检"),
        ("2026-06", "2026-05-22", "2026-06-05", "2026-06-08", True, "恒生2026Q1季检"),
        ("2026-09", "2026-08-21", "2026-09-04", "2026-09-07", True, "恒生2026Q2季检"),
        ("2026-12", "2026-11-20", "2026-12-04", "2026-12-07", True, "恒生2026Q3季检（恒生科技30→50扩编·已官方公告）"),
        ("2027-03", "2027-02-19", "2027-03-05", "2027-03-08", False, "恒生2026Q4季检 + 港股通半年度全面调整"),
    ],
    "msci": [
        ("2026-02", "2026-02-10", "2026-02-27", "2026-03-02", True, "MSCI 2026年2月季度审议"),
        ("2026-05", "2026-05-12", "2026-05-29", "2026-06-01", True, "MSCI 2026年5月半年度大调"),
        ("2026-08", "2026-08-12", "2026-08-31", "2026-09-01", True, "MSCI 2026年8月季度审议"),
        ("2026-11", "2026-11-11", "2026-11-30", "2026-12-01", True, "MSCI 2026年11月半年度大调（已公告·尾盘集中执行）"),
        ("2027-02", "2027-02-10", "2027-02-26", "2027-03-01", False, "MSCI 2027年2月季度审议"),
    ],
    "ftse": [
        ("2026-03", "2026-03-04", "2026-03-20", "2026-03-23", True, "富时中国A50 2026年3月季检"),
        ("2026-06", "2026-06-03", "2026-06-19", "2026-06-22", True, "富时中国A50 2026年6月季检"),
        ("2026-09", "2026-09-02", "2026-09-18", "2026-09-21", True, "富时中国A50 2026年9月季检"),
        ("2026-12", "2026-12-02", "2026-12-18", "2026-12-21", False, "富时中国A50 2026年12月季检（第3个周五收盘执行）"),
        ("2027-03", "2027-03-03", "2027-03-19", "2027-03-22", False, "富时中国A50 2027年3月季检"),
    ],
}


class IndexRegistry:
    """
    Extensible multi-market index registry focused on A-Share & Hong Kong Stock Connect (港股通)
    high-AUM passive benchmarks, with exact weight-cap & rebalance-calendar specifications.
    """

    def __init__(self) -> None:
        self._indices: Dict[str, IndexDefinition] = {
            # ── A-Share Core Active-Scored Indices ───────────────────────────
            "000300": IndexDefinition(
                index_code="000300",
                name="沪深300",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=300,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=240,
                buffer_keep_rank=360,
                liquidity_keep_top_pct=50.0,
                benchmark_etf="510300",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=None,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_TIERED",
                monitoring_tier="ACTIVE_SCORED",
                weight_data_source="csindex",
                notes="日均成交额前50%后按日均总市值前300，240/360缓冲区，单次调整比例一般不超过10%，自由流通分级靠档",
            ),
            "000905": IndexDefinition(
                index_code="000905",
                name="中证500",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=500,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=400,
                buffer_keep_rank=600,
                liquidity_keep_top_pct=80.0,
                benchmark_etf="510500",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=None,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_TIERED",
                monitoring_tier="ACTIVE_SCORED",
                weight_data_source="csindex",
                notes="剔除沪深300样本及总市值前300后，日均成交额前80%按总市值前500，400/600缓冲区，自由流通分级靠档",
            ),
            "000852": IndexDefinition(
                index_code="000852",
                name="中证1000",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=1000,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=800,
                buffer_keep_rank=1200,
                liquidity_keep_top_pct=80.0,
                benchmark_etf="512100",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=None,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_TIERED",
                monitoring_tier="ACTIVE_SCORED",
                weight_data_source="csindex",
                notes="剔除中证800样本后规模偏小且流动性良好的1000只证券，半年度调样（公告后纯新进剔除500降级实证超额显著）",
            ),
            # ── A-Share High-AUM Weight-Cap & Rebalance Monitored Indices ────
            "000510": IndexDefinition(
                index_code="000510",
                name="中证A500",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=500,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=400,
                buffer_keep_rank=600,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="563360",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=10.0,
                top5_cap_pct=40.0,
                weight_scheme="FREE_FLOAT_TIERED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="A股第二大宽基ETF集群(>2000亿)，行业均衡+ESG+互联互通筛选，6/12月第2周五收盘调权与自由流通靠档，单票上限10%",
            ),
            "000688": IndexDefinition(
                index_code="000688",
                name="科创50",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=50,
                rebalance_months=[3, 6, 9, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=40,
                buffer_keep_rank=60,
                liquidity_keep_top_pct=80.0,
                benchmark_etf="588000",
                enabled=True,
                rebalance_frequency="QUARTERLY",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=10.0,
                top5_cap_pct=40.0,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="季度调权（3/6/9/12月第2周五收盘，一年4期，ETF>2000亿），硬性单票上限10%与前五大合计40%，超限必触发机械压仓",
            ),
            "399006": IndexDefinition(
                index_code="399006",
                name="创业板指",
                market_scope="CN_ASHARE",
                provider="cni",
                constituent_count=100,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=70,
                buffer_keep_rank=130,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="159915",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=15.0,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="cnindex",
                notes="国证指数编制（159915等ETF>1500亿），6/12月第2周五收盘调仓；2026-11-06新规自2026-12-14起分级靠档逐步压降单票上限至15%(只降不升)",
            ),
            "000016": IndexDefinition(
                index_code="000016",
                name="上证50",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=50,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=40,
                buffer_keep_rank=60,
                liquidity_keep_top_pct=50.0,
                benchmark_etf="510050",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=10.0,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="上证超大盘蓝筹50只（510050等>600亿），6/12月第2周五收盘调权，单票权重上限10% + 自由流通靠档",
            ),
            "000010": IndexDefinition(
                index_code="000010",
                name="上证180",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=180,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=144,
                buffer_keep_rank=216,
                liquidity_keep_top_pct=80.0,
                benchmark_etf="510180",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=10.0,
                top5_cap_pct=40.0,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="上证核心蓝筹180只（510180/530300等），6/12月第2周五收盘调仓，单票上限10%、前五大上限40%",
            ),
            "000009": IndexDefinition(
                index_code="000009",
                name="上证380",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=380,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=304,
                buffer_keep_rank=456,
                liquidity_keep_top_pct=80.0,
                benchmark_etf="510290",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=None,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_TIERED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="上证中盘成长380只（剔除上证180），6/12月第2周五收盘调仓，承接上证180与沪深300升/降级流动",
            ),
            "930050": IndexDefinition(
                index_code="930050",
                name="中证A50",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=50,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=40,
                buffer_keep_rank=60,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="560350",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=10.0,
                top5_cap_pct=40.0,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="中证A50行业龙头指数（560350/159591等），6/12月第2周五收盘调仓，单票上限10%、前五大上限40%",
            ),
            "000903": IndexDefinition(
                index_code="000903",
                name="中证A100",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=100,
                rebalance_months=[6, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=80,
                buffer_keep_rank=120,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="512910",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=10.0,
                top5_cap_pct=40.0,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="中证A100大盘行业均衡指数（512910/159923等），6/12月第2周五收盘调仓，单票上限10%",
            ),
            "H30269": IndexDefinition(
                index_code="H30269",
                name="中证红利低波",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=50,
                rebalance_months=[12],
                turnover_cap_pct=20.0,
                buffer_in_rank=40,
                buffer_keep_rank=60,
                liquidity_keep_top_pct=80.0,
                benchmark_etf="512890",
                enabled=True,
                rebalance_frequency="ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=15.0,
                top5_cap_pct=None,
                weight_scheme="DIVIDEND_YIELD_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="每年12月第2周五收盘年度大调（512890+563020等>500亿），股息率加权+单票上限15%，年度换手集中冲击显著",
            ),
            "000922": IndexDefinition(
                index_code="000922",
                name="中证红利",
                market_scope="CN_ASHARE",
                provider="csi",
                constituent_count=100,
                rebalance_months=[12],
                turnover_cap_pct=20.0,
                buffer_in_rank=80,
                buffer_keep_rank=120,
                liquidity_keep_top_pct=80.0,
                benchmark_etf="515180",
                enabled=True,
                rebalance_frequency="ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=10.0,
                top5_cap_pct=None,
                weight_scheme="DIVIDEND_YIELD_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="每年12月第2周五收盘年度调仓（515180+515080等>400亿），股息率加权，单票上限10%且百亿市值以下上限0.5%",
            ),
            "FTSE_A50": IndexDefinition(
                index_code="FTSE_A50",
                name="富时中国A50",
                market_scope="CN_ASHARE",
                provider="ftse",
                constituent_count=50,
                rebalance_months=[3, 6, 9, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=40,
                buffer_keep_rank=60,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="2823.HK",
                enabled=True,
                rebalance_frequency="QUARTERLY",
                rebalance_rule="THIRD_FRIDAY",
                single_stock_cap_pct=None,
                top5_cap_pct=None,
                weight_scheme="FTSE_FREE_FLOAT",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="calendar_only",
                notes="季度调仓（3/6/9/12月第3个周五收盘执行，首周三盘后公告），覆盖A股50只超大盘，与中证第2周五错峰一周",
            ),
            # ── Hong Kong Stock Connect (港股通) & Cross-Border Indices ──────
            "HSTECH": IndexDefinition(
                index_code="HSTECH",
                name="恒生科技指数 (港股通核心)",
                market_scope="HK_CONNECT",
                provider="hsi",
                constituent_count=50,
                rebalance_months=[3, 6, 9, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=40,
                buffer_keep_rank=60,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="513180",
                enabled=True,
                rebalance_frequency="QUARTERLY",
                rebalance_rule="FIRST_FRIDAY",
                single_stock_cap_pct=8.0,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="ACTIVE_SCORED",
                weight_data_source="hsi_local",
                notes="港股通可买，全球+境内被动AUM约2680亿人民币；3/6/9/12月首个周五收盘调权，单票8%上限季度重置（2026-12-07起由30只扩编至50只）",
            ),
            "HSI": IndexDefinition(
                index_code="HSI",
                name="恒生指数 (港股通旗舰)",
                market_scope="HK_CONNECT",
                provider="hsi",
                constituent_count=85,
                rebalance_months=[3, 6, 9, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=70,
                buffer_keep_rank=100,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="159920",
                enabled=True,
                rebalance_frequency="QUARTERLY",
                rebalance_rule="FIRST_FRIDAY",
                single_stock_cap_pct=8.0,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="calendar_only",
                notes="盈富基金(2800.HK)等追踪超2000亿人民币，与恒生科技同日季度调权（3/6/9/12月首个周五收盘），单票权重上限8%",
            ),
            "HSCEI": IndexDefinition(
                index_code="HSCEI",
                name="恒生中国企业指数 (港股通)",
                market_scope="HK_CONNECT",
                provider="hsi",
                constituent_count=50,
                rebalance_months=[3, 6, 9, 12],
                turnover_cap_pct=10.0,
                buffer_in_rank=40,
                buffer_keep_rank=60,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="510900",
                enabled=True,
                rebalance_frequency="QUARTERLY",
                rebalance_rule="FIRST_FRIDAY",
                single_stock_cap_pct=8.0,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="calendar_only",
                notes="2828.HK+510900等追踪超800亿人民币，与恒指/恒科同日季度调权（3/6/9/12月首个周五收盘），单票8%上限重置",
            ),
            "931637": IndexDefinition(
                index_code="931637",
                name="中证港股通互联网",
                market_scope="HK_CONNECT",
                provider="csi",
                constituent_count=30,
                rebalance_months=[6, 12],
                turnover_cap_pct=15.0,
                buffer_in_rank=24,
                buffer_keep_rank=36,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="159792",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=15.0,
                top5_cap_pct=60.0,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="100%港股通标的（159792富国单只270亿+），6/12月第2周五收盘调权，硬性单票上限15%与前五大合计上限60%",
            ),
            "931573": IndexDefinition(
                index_code="931573",
                name="中证港股通科技",
                market_scope="HK_CONNECT",
                provider="csi",
                constituent_count=50,
                rebalance_months=[6, 12],
                turnover_cap_pct=15.0,
                buffer_in_rank=40,
                buffer_keep_rank=60,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="513860",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="SECOND_FRIDAY",
                single_stock_cap_pct=10.0,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="csindex",
                notes="100%港股通科技标的，6/12月第2周五收盘调权，单票权重硬上限10%（头部重仓常突破10%触发机械减仓）",
            ),
            "HSCI_CONNECT": IndexDefinition(
                index_code="HSCI_CONNECT",
                name="港股通定期纳调 (恒生综合指数)",
                market_scope="HK_CONNECT",
                provider="hsi",
                constituent_count=500,
                rebalance_months=[3, 9],
                turnover_cap_pct=10.0,
                buffer_in_rank=450,
                buffer_keep_rank=550,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="HK_CONNECT",
                enabled=True,
                rebalance_frequency="SEMI_ANNUAL",
                rebalance_rule="FIRST_FRIDAY",
                single_stock_cap_pct=None,
                top5_cap_pct=None,
                weight_scheme="CONNECT_ELIGIBILITY",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="calendar_only",
                notes="3月/9月首个周五收盘后生效（2月/8月中下旬公告），决定港股通标的池新进与剔除（剔除股南向只能卖不能买）",
            ),
            "MSCI_CHINA": IndexDefinition(
                index_code="MSCI_CHINA",
                name="MSCI 中国 / MSCI 中国A股",
                market_scope="CN_HK_CROSS",
                provider="msci",
                constituent_count=600,
                rebalance_months=[2, 5, 8, 11],
                turnover_cap_pct=10.0,
                buffer_in_rank=500,
                buffer_keep_rank=700,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="MCHI/512160",
                enabled=True,
                rebalance_frequency="QUARTERLY",
                rebalance_rule="LAST_TRADING_DAY",
                single_stock_cap_pct=None,
                top5_cap_pct=None,
                weight_scheme="MSCI_FIF_MCAP",
                monitoring_tier="MONITORED_RULE_BASED",
                weight_data_source="calendar_only",
                notes="同时覆盖A股与港股通核心股；2/5/8/11月最后交易日收盘执行（5/11月半年度大调），尾盘集合竞价放量脉冲极强",
            ),
            # ── Archived Off-Focus US Index (kept registered for compatibility) ──
            "NDX": IndexDefinition(
                index_code="NDX",
                name="纳斯达克100 (NASDAQ-100)",
                market_scope="US_EQUITY",
                provider="nasdaq",
                constituent_count=100,
                rebalance_months=[12],
                turnover_cap_pct=15.0,
                buffer_in_rank=75,
                buffer_keep_rank=125,
                liquidity_keep_top_pct=90.0,
                benchmark_etf="QQQ",
                enabled=False,
                rebalance_frequency="ANNUAL",
                rebalance_rule="THIRD_FRIDAY",
                single_stock_cap_pct=None,
                top5_cap_pct=None,
                weight_scheme="FREE_FLOAT_CAPPED",
                monitoring_tier="ARCHIVED_OFF_FOCUS",
                weight_data_source="calendar_only",
                notes="美股扩展预留（当前系统聚焦A股与港股通标的，默认不纳入调权雷达）",
            ),
        }

    def list_indices(self, enabled_only: bool = False, market_scopes: Optional[Tuple[str, ...]] = None) -> List[Dict[str, Any]]:
        out = []
        for v in self._indices.values():
            if enabled_only and not v.enabled:
                continue
            if market_scopes and v.market_scope not in market_scopes:
                continue
            out.append(v.to_dict())
        return out

    def get(self, index_code: str) -> IndexDefinition:
        if index_code not in self._indices:
            raise KeyError(f"未注册的指数代码: {index_code}")
        return self._indices[index_code]

    def register(self, definition: IndexDefinition) -> None:
        self._indices[definition.index_code] = definition

    @staticmethod
    def build_csi_cycle(year: int, month: int) -> RebalanceCycle:
        cid = f"{year}-{month:02d}"
        for c in VERIFIED_CSI_CYCLES:
            if c.cycle_id == cid:
                return c
        reb_fri = _second_friday(year, month)
        eff_mon = _next_monday(reb_fri)
        ann_fri = reb_fri - timedelta(days=14)
        if month == 6:
            rev_s, rev_e = f"{year-1}-05-01", f"{year}-04-30"
        else:
            rev_s, rev_e = f"{year-1}-11-01", f"{year}-10-31"
        return RebalanceCycle(
            cycle_id=cid,
            review_start=rev_s,
            review_end=rev_e,
            announce_date=ann_fri.isoformat(),
            rebalance_close_date=reb_fri.isoformat(),
            effective_date=eff_mon.isoformat(),
            is_announced_official=False,
        )

    def get_csi_cycles(self, include_upcoming: bool = True, min_cycle_id: Optional[str] = None) -> List[RebalanceCycle]:
        cycs = list(VERIFIED_CSI_CYCLES) if include_upcoming else [c for c in VERIFIED_CSI_CYCLES if c.is_announced_official]
        if min_cycle_id:
            cycs = [c for c in cycs if c.cycle_id >= min_cycle_id]
        return cycs

    def get_active_or_next_cycle(self, as_of_date: Optional[str] = None) -> Dict[str, Any]:
        today_d = date.fromisoformat((as_of_date or datetime.now(SHANGHAI_TZ).date().isoformat())[:10])
        for c in VERIFIED_CSI_CYCLES:
            eff_d = date.fromisoformat(c.effective_date)
            if eff_d >= today_d - timedelta(days=5):
                ann_d = date.fromisoformat(c.announce_date)
                reb_d = date.fromisoformat(c.rebalance_close_date)
                if today_d < ann_d:
                    phase = "PRE_ANNOUNCEMENT_AMBUSH (考察期已收官·公告前潜伏博弈窗)"
                elif today_d <= reb_d:
                    phase = "POST_ANNOUNCEMENT_DRIFT (已公告待生效·被动建仓冲击窗)"
                else:
                    phase = "POST_EFFECTIVE_DIGESTION (刚生效·拥挤兑现消化期)"
                return {
                    **c.to_dict(),
                    "as_of_date": today_d.isoformat(),
                    "days_to_announce": (ann_d - today_d).days,
                    "days_to_rebalance_close": (reb_d - today_d).days,
                    "days_to_effective": (eff_d - today_d).days,
                    "current_phase": phase,
                }
        next_m = 6 if today_d.month < 6 else (12 if today_d.month < 12 else 6)
        next_y = today_d.year + (1 if today_d.month == 12 else 0)
        c = self.build_csi_cycle(next_y, next_m)
        ann_d = date.fromisoformat(c.announce_date)
        reb_d = date.fromisoformat(c.rebalance_close_date)
        eff_d = date.fromisoformat(c.effective_date)
        return {
            **c.to_dict(),
            "as_of_date": today_d.isoformat(),
            "days_to_announce": (ann_d - today_d).days,
            "days_to_rebalance_close": (reb_d - today_d).days,
            "days_to_effective": (eff_d - today_d).days,
            "current_phase": "MONITORING",
        }

    def get_index_next_rebalance(
        self,
        index_code: str,
        ref_date: Optional[str] = None,
        hub: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Computes the exact upcoming (or just-concluded within 3 days) weight-adjustment /
        rebalance schedule for ANY registered index, snapping nominal execution dates to
        actual open trading days whenever `hub` is provided.
        """
        defn = self.get(index_code)
        ref_iso = (ref_date or datetime.now(SHANGHAI_TZ).date().isoformat())[:10]
        ref_d = date.fromisoformat(ref_iso)

        chosen: Optional[Dict[str, Any]] = None
        # 1. Prefer verified official provider schedules first
        if defn.provider in ("csi", "cni") and set(defn.rebalance_months).issubset({6, 12}):
            for c in VERIFIED_CSI_CYCLES:
                if int(c.cycle_id.split("-")[1]) not in defn.rebalance_months:
                    continue
                if date.fromisoformat(c.effective_date) >= ref_d - timedelta(days=3):
                    chosen = {
                        "cycle_id": c.cycle_id,
                        "announce_date": c.announce_date,
                        "rebalance_close_date": c.rebalance_close_date,
                        "effective_date": c.effective_date,
                        "is_announced_official": c.is_announced_official or (ref_iso > c.announce_date),
                        "schedule_note": f"{defn.provider.upper()} 官方半年度/年度定期调整日历",
                    }
                    break
        elif defn.provider in VERIFIED_PROVIDER_SCHEDULES:
            for cid, ann_s, reb_s, eff_s, is_off, note in VERIFIED_PROVIDER_SCHEDULES[defn.provider]:
                if int(cid.split("-")[1]) not in defn.rebalance_months:
                    continue
                if date.fromisoformat(eff_s) >= ref_d - timedelta(days=3):
                    chosen = {
                        "cycle_id": cid,
                        "announce_date": ann_s,
                        "rebalance_close_date": reb_s,
                        "effective_date": eff_s,
                        "is_announced_official": is_off or (ref_iso > ann_s),
                        "schedule_note": note,
                    }
                    break

        # 2. Rule-based dynamic schedule generator (for quarterly CSI like 000688 in Mar/Sep, or 2027+ dates)
        if chosen is None:
            cand_ym: List[Tuple[int, int]] = []
            for y in (ref_d.year, ref_d.year + 1):
                for m in sorted(defn.rebalance_months):
                    cand_ym.append((y, m))
            for y, m in cand_ym:
                if defn.rebalance_rule == "FIRST_FRIDAY":
                    reb_nom = _nth_friday(y, m, 1)
                    ann_nom = reb_nom - timedelta(days=14)
                elif defn.rebalance_rule == "THIRD_FRIDAY":
                    reb_nom = _nth_friday(y, m, 3)
                    ann_nom = _nth_friday(y, m, 1) - timedelta(days=2)  # Wednesday before 1st Friday
                elif defn.rebalance_rule == "LAST_TRADING_DAY":
                    reb_nom = _last_weekday_of_month(y, m)
                    ann_nom = date(y, m, 12)
                else:  # SECOND_FRIDAY
                    reb_nom = _nth_friday(y, m, 2)
                    ann_nom = reb_nom - timedelta(days=14)

                reb_iso = hub.get_prev_trading_day(reb_nom.isoformat(), include_self=True) if hub else reb_nom.isoformat()
                eff_iso = hub.get_next_trading_day(reb_iso, include_self=False) if hub else _next_monday(reb_nom).isoformat()
                ann_iso = hub.get_prev_trading_day(ann_nom.isoformat(), include_self=True) if hub else ann_nom.isoformat()

                if date.fromisoformat(eff_iso) >= ref_d - timedelta(days=3):
                    chosen = {
                        "cycle_id": f"{y}-{m:02d}",
                        "announce_date": ann_iso,
                        "rebalance_close_date": reb_iso,
                        "effective_date": eff_iso,
                        "is_announced_official": ref_iso > ann_iso,
                        "schedule_note": f"按 {defn.provider.upper()} 编制规则自动推算（已对齐交易日历）",
                    }
                    break

        assert chosen is not None
        ann_iso = chosen["announce_date"]
        reb_iso = chosen["rebalance_close_date"]
        eff_iso = chosen["effective_date"]

        if hub is not None:
            tdays_to_ann = hub.count_trading_days_between(ref_iso, ann_iso)
            tdays_to_reb = hub.count_trading_days_between(ref_iso, reb_iso)
            e5_iso = hub.shift_trading_days(reb_iso, -5)
            e2_iso = hub.shift_trading_days(reb_iso, -2)
        else:
            tdays_to_ann = int(round((date.fromisoformat(ann_iso) - ref_d).days * 5 / 7))
            tdays_to_reb = int(round((date.fromisoformat(reb_iso) - ref_d).days * 5 / 7))
            e5_iso = (date.fromisoformat(reb_iso) - timedelta(days=7)).isoformat()
            e2_iso = (date.fromisoformat(reb_iso) - timedelta(days=2)).isoformat()

        cal_days_to_ann = (date.fromisoformat(ann_iso) - ref_d).days
        cal_days_to_reb = (date.fromisoformat(reb_iso) - ref_d).days

        if ref_iso > reb_iso:
            phase_code, phase_label, urgency = "POST_EFFECTIVE", "刚生效·消化期", "LOW"
        elif ref_iso == reb_iso:
            phase_code, phase_label, urgency = "REBALANCE_CLOSE_DAY", "🔴 今日收盘调权执行日(E-0)", "CRITICAL"
        elif tdays_to_reb <= 5:
            phase_code, phase_label, urgency = "EXECUTION_PEAK_WINDOW", f"🟠 调权冲刺窗 (距E-0仅{tdays_to_reb}交易日)", "HIGH"
        elif ref_iso >= ann_iso:
            phase_code, phase_label, urgency = "ANNOUNCED_DRIFT", f"🟢 已公告待执行 (距E-0 {tdays_to_reb}交易日)", "HIGH"
        elif tdays_to_ann <= 3:
            phase_code, phase_label, urgency = "IMMINENT_ANNOUNCEMENT", f"⚡ 临近公告 (距公告{max(0, tdays_to_ann)}交易日)", "HIGH"
        elif tdays_to_reb <= 20:
            phase_code, phase_label, urgency = "PRE_ANNOUNCE_MONITOR", f"🟡 备战窗口 (距E-0 {tdays_to_reb}交易日)", "MEDIUM"
        else:
            phase_code, phase_label, urgency = "DORMANT_WATCH", f"⚪ 远期监控 (距E-0 {tdays_to_reb}交易日)", "LOW"

        return {
            **chosen,
            "ref_date": ref_iso,
            "e5_date": e5_iso,
            "e2_date": e2_iso,
            "calendar_days_to_announce": cal_days_to_ann,
            "calendar_days_to_rebalance_close": cal_days_to_reb,
            "trading_days_to_announce": tdays_to_ann,
            "trading_days_to_rebalance_close": tdays_to_reb,
            "phase_code": phase_code,
            "phase_label": phase_label,
            "urgency": urgency,
        }


_REGISTRY_SINGLETON: Optional[IndexRegistry] = None


def get_index_registry() -> IndexRegistry:
    global _REGISTRY_SINGLETON
    if _REGISTRY_SINGLETON is None:
        _REGISTRY_SINGLETON = IndexRegistry()
    return _REGISTRY_SINGLETON
