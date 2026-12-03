from __future__ import annotations

import json
import math
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

SHANGHAI_TZ = timezone(timedelta(hours=8))

# Core default views pre-computed in background by `quant-explorer.service` so web visits load in <20ms!
DEFAULT_PRECOMPUTED_CACHE_PROFILES: Tuple[Tuple[str, Tuple[str, ...], bool, int], ...] = (
    ("active_champion", ("000300", "000905"), True, 40),
    ("non_consensus_roce", ("000300", "000905"), True, 40),
    ("balanced", ("000300", "000905"), True, 40),
)

# Indices supplied exclusively by companion strategies (`star50_chinext_rebal` / `csi1000_rebalance_flow`);
# `CSIRebalanceStrategy.generate_cycle_signals()` ignores them, so canonicalizing prevents duplicate cache keys.
COMPANION_ONLY_REBAL_INDICES = frozenset({"000852", "000688", "399006"})


def canonicalize_rebalance_indices(
    target_indices: Tuple[str, ...],
    enable_companion_strategies: bool,
) -> Tuple[str, ...]:
    dedup = tuple(dict.fromkeys(str(x).strip() for x in target_indices if str(x).strip()))
    if not dedup:
        return ("000300", "000905")
    if enable_companion_strategies:
        core = tuple(x for x in dedup if x not in COMPANION_ONLY_REBAL_INDICES)
        if core:
            return core
    return dedup


def get_shanghai_market_session(
    now_utc: Optional[datetime] = None,
    hub: Optional[Any] = None,
) -> str:
    """
    Returns current A-share market session in Asia/Shanghai timezone,
    accounting for BOTH weekends AND China statutory holidays via the official trading calendar.
    """
    try:
        use_hub = hub if hub is not None else get_data_hub()
        return str(use_hub.resolve_action_trading_context(now_utc=now_utc)["market_session"])
    except Exception:
        dt_bj = (now_utc or datetime.now(timezone.utc)).astimezone(SHANGHAI_TZ)
        if dt_bj.weekday() >= 5:
            return "WEEKEND_OFF"
        hhmm = dt_bj.hour * 100 + dt_bj.minute
        if hhmm < 915:
            return "PRE_MARKET_EARLY"
        if hhmm < 930:
            return "PRE_OPEN"
        if hhmm <= 1130:
            return "TRADING_AM"
        if hhmm < 1300:
            return "LUNCH_BREAK"
        if hhmm < 1500:
            return "TRADING_PM"
        if hhmm <= 1830:
            return "POST_CLOSE"
        return "AFTER_HOURS"

from carbon_quant.config import AppSettings, get_settings
from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.factors.library import FactorLibrary
from carbon_quant.scoring.risk_overlay import EmpiricalRiskPenaltyEngine
from carbon_quant.strategies import (
    CalendarStyleRotationStrategy,
    ChipConcentrationStrategy,
    CrossSectionalMomentumStrategy,
    CSI1000RebalanceFlowStrategy,
    CSIRebalanceStrategy,
    DividendFCFQualityStrategy,
    HSTECHWeightCapStrategy,
    IndexWeightAdjustStrategy,
    IPOSubNewContrarianStrategy,
    LLMSemanticCatalystStrategy,
    PEADEarningsDriftStrategy,
    ShareBuybackEventStrategy,
    STAR50ChiNextRebalanceStrategy,
    StrategySignal,
    get_u3_midsmall_strategy,
)


# Empirically grounded baseline strategy scores (updated dynamically by multi-strategy ComputeExplorer!)
DEFAULT_STRATEGY_SCORECARD: Dict[str, Dict[str, Any]] = {
    "csi_index_rebalance": {
        "strategy_id": "csi_index_rebalance",
        "display_name": "沪深300/中证500指数调仓与被动资金流策略",
        "scientific_score": 84.9,
        "recommended_weight": 0.22,
        "empirical_expected_ret_pct": 2.95,
        "empirical_excess_ret_pct": 2.67,
        "empirical_win_rate_pct": 82.4,
        "empirical_worst_period_pct": -3.70,
        "empirical_hold_days": 14.0,
        "t_stat": 3.20,
        "dsr_prob": 0.988,
        "sample_size": 196,
        "status": "VALIDATED_CORE",
        "best_params": {"window_mode": "pre_announce_ambush", "target_indices": ["000300"], "entry_offset_days": 10, "early_exit_days": 0},
        "oos_metrics": {"cycles": 17, "regime": "2018-2026"},
    },
    "csi1000_rebalance_flow": {
        "strategy_id": "csi1000_rebalance_flow",
        "display_name": "中证1000纯新进调仓被动资金流策略 (剔除500降级)",
        "scientific_score": 85.5,
        "recommended_weight": 0.22,
        "empirical_expected_ret_pct": 1.85,
        "empirical_excess_ret_pct": 1.69,
        "empirical_win_rate_pct": 72.7,
        "empirical_worst_period_pct": -1.63,
        "empirical_hold_days": 8.0,
        "t_stat": 2.75,
        "dsr_prob": 0.94,
        "sample_size": 1785,
        "status": "VALIDATED_CORE",
        "best_params": {"entry_mode": "ANN+1", "exit_before_e0": 0, "exclude_500_demotion": True, "max_pre_runup": 0.99},
        "oos_metrics": {"cycles": 22, "regime": "2016-2026 (2023-26 +4.25%/期 t=+3.23; E-5→E0 t=+5.78)"},
    },
    "calendar_style_rotation": {
        "strategy_id": "calendar_style_rotation",
        "display_name": "A股法定披露日历·大小盘ETF风格轮动 (510300↔512100)",
        "scientific_score": 83.0,
        "recommended_weight": 0.20,
        "empirical_expected_ret_pct": 1.45,
        "empirical_excess_ret_pct": 1.35,
        "empirical_win_rate_pct": 76.7,
        "empirical_worst_period_pct": -3.52,
        "empirical_hold_days": 20.0,
        "t_stat": 4.12,
        "dsr_prob": 0.96,
        "sample_size": 86,
        "status": "VALIDATED_CORE",
        "best_params": {"large_months": [1, 4, 12], "small_months": [2], "small_index": "000852", "tilt_weight": 1.0},
        "oos_metrics": {"years": 11, "regime": "2016-2026 (10/11年正超额 +5.36%/年)"},
    },
    "index_weight_adjust": {
        "strategy_id": "index_weight_adjust",
        "display_name": "指数分散解禁靠档权重上调策略 (CSI300/500)",
        "scientific_score": 74.5,
        "recommended_weight": 0.14,
        "empirical_expected_ret_pct": 0.86,
        "empirical_excess_ret_pct": 0.54,
        "empirical_win_rate_pct": 63.2,
        "empirical_worst_period_pct": -1.78,
        "empirical_hold_days": 5.0,
        "t_stat": 2.12,
        "dsr_prob": 0.84,
        "sample_size": 425,
        "status": "VALIDATED_CORE",
        "best_params": {"entry_before_e0": 5, "exit_before_e0": 0, "dispersed_only": True, "max_avg_holder_pct": 0.05},
        "oos_metrics": {"cycles": 19, "regime": "2017-2026 (Causal Placebo Verified)"},
    },
    "dividend_fcf_quality": {
        "strategy_id": "dividend_fcf_quality",
        "display_name": "红利自由现金流·低波价值质量多因子策略 (CSI800排雷)",
        "scientific_score": 68.5,
        "recommended_weight": 0.10,
        "empirical_expected_ret_pct": 1.55,
        "empirical_excess_ret_pct": 1.08,
        "empirical_win_rate_pct": 64.1,
        "empirical_worst_period_pct": -12.36,
        "empirical_hold_days": 40.0,
        "t_stat": 1.55,
        "dsr_prob": 0.68,
        "sample_size": 1920,
        "status": "VALIDATED_YEAR_ROUND",
        "best_params": {"w_dy": 0.25, "w_ep": 0.20, "w_cfp": 0.20, "w_low_turn": 0.20, "w_low_vol": 0.15, "rebal_days": 40, "top_n": 30},
        "oos_metrics": {"years": 10, "regime": "2016-2026 (2023-26 年化超额 +16.8%~+17.6%)"},
    },
    "hstech_weight_cap": {
        "strategy_id": "hstech_weight_cap",
        "display_name": "港股通恒生科技季检新进与8%调权策略 (一年4期·含T+2)",
        "scientific_score": 68.5,
        "recommended_weight": 0.05,
        "empirical_expected_ret_pct": 3.10,
        "empirical_excess_ret_pct": 2.16,
        "empirical_win_rate_pct": 66.7,
        "empirical_worst_period_pct": -5.50,
        "empirical_hold_days": 8.0,
        "t_stat": 1.89,
        "dsr_prob": 0.72,
        "sample_size": 38,
        "status": "VALIDATED_SATELLITE",
        "best_params": {"action_mode": "add_and_weight_up", "entry_mode": "Ann+1_open", "exit_mode": "E-1_Thu", "min_delta_weight": 0.005},
        "oos_metrics": {"quarters": 23, "regime": "2021-2026 (~2680亿被动AUM · 已扣92bp双边成本+T+2占资)"},
    },
    "pead_earnings_drift": {
        "strategy_id": "pead_earnings_drift",
        "display_name": "财报超预期·盈余惯性漂移策略 (PEAD)",
        "scientific_score": 49.8,
        "recommended_weight": 0.02,
        "empirical_expected_ret_pct": 1.10,
        "empirical_excess_ret_pct": 0.75,
        "empirical_win_rate_pct": 58.1,
        "empirical_worst_period_pct": -6.69,
        "empirical_hold_days": 10.0,
        "t_stat": 1.77,
        "dsr_prob": 0.67,
        "sample_size": 1595,
        "status": "VALIDATED_SEASONAL",
        "best_params": {"min_np_yoy": 0.40, "min_rev_yoy": 0.15, "gap_min": 0.015, "gap_max": 0.085, "holding_days": 10},
        "oos_metrics": {"years": 10, "regime": "2016-2026"},
    },
    "chip_concentration": {
        "strategy_id": "chip_concentration",
        "display_name": "股东户数骤降·筹码集中事件策略",
        "scientific_score": 34.3,
        "recommended_weight": 0.02,
        "empirical_expected_ret_pct": 0.62,
        "empirical_excess_ret_pct": 0.26,
        "empirical_win_rate_pct": 54.6,
        "empirical_worst_period_pct": -7.16,
        "empirical_hold_days": 10.0,
        "t_stat": 1.56,
        "dsr_prob": 0.59,
        "sample_size": 6698,
        "status": "WEAK_DEMOTED",
        "best_params": {"max_holder_ratio": -15.0, "max_interval_chg": 10.0, "holding_days": 10, "entry_lag": 1},
        "oos_metrics": {"years": 10, "regime": "2016-2026"},
    },
    "cross_sectional_momentum": {
        "strategy_id": "cross_sectional_momentum",
        "display_name": "低换手低波·稳健趋势多因子策略 (CSI800)",
        "scientific_score": 15.0,
        "recommended_weight": 0.01,
        "empirical_expected_ret_pct": 0.60,
        "empirical_excess_ret_pct": 0.44,
        "empirical_win_rate_pct": 55.6,
        "empirical_worst_period_pct": -10.07,
        "empirical_hold_days": 20.0,
        "t_stat": 1.23,
        "dsr_prob": 0.44,
        "sample_size": 3150,
        "status": "WEAK_DEMOTED",
        "best_params": {"w_low_turn": 0.45, "w_low_vol": 0.25, "w_trend": 0.30, "rebal_days": 20, "top_n": 20},
        "oos_metrics": {"months": 126, "regime": "2016-2026"},
    },
    "pv_rebalance_ml": {
        "strategy_id": "pv_rebalance_ml",
        "display_name": "调仓量价微观结构 ML 滚动叠加模型 (22特征非线性寻优)",
        "scientific_score": 45.0,
        "recommended_weight": 0.0,
        "empirical_expected_ret_pct": 0.0,
        "empirical_excess_ret_pct": 0.0,
        "empirical_win_rate_pct": 50.0,
        "empirical_worst_period_pct": -5.0,
        "empirical_hold_days": 14.0,
        "t_stat": 0.0,
        "dsr_prob": 0.50,
        "sample_size": 0,
        "status": "WEAK_DEMOTED",
        "best_params": {},
        "oos_metrics": {"note": "后台3核持续寻优中，仅当样本外Rank-IC>=0.04且t>=1.8自动激活量价ML加减分"},
    },
    "u3_midsmall_multifactor": {
        "strategy_id": "u3_midsmall_multifactor",
        "display_name": "全天候中小盘多因子冠军策略 (O6四模型·精选5股)",
        "scientific_score": 91.2,
        "recommended_weight": 0.25,
        "empirical_expected_ret_pct": 1.15,
        "empirical_excess_ret_pct": 0.96,
        "empirical_win_rate_pct": 57.0,
        "empirical_worst_period_pct": -11.8,
        "empirical_hold_days": 10.0,
        "t_stat": 3.85,
        "dsr_prob": 0.98,
        "sample_size": 1920,
        "status": "VALIDATED_YEAR_ROUND",
        "best_params": {
            "universe": "U3_MIDSMALL_LIQ(20~250亿 & ADV>=5000万)",
            "features": "34纯PIT量价 + 11严格PIT财务/筹码/机构龙虎榜",
            "models": "LGBM(40%)+CatBoost(30%)+XGB(20%)+Ridge(10%)",
            "cadence": "精选Top-5(每只20%·同行业<=2只·每10日换2~3只·暴涨>=20%提前止盈)",
        },
        "oos_metrics": {
            "years": 8,
            "regime": "2019-2026严格PIT双切片OOS (8/8年全正, Top-5 8年绝对+28.0% / 超中证1000 +23.2% / IR 0.97, 近5年IR 0.98, 24年初股灾 -0.6%)",
        },
    },
    "star50_chinext_rebal": {
        "strategy_id": "star50_chinext_rebal",
        "display_name": "科创50季度·创业板半年调仓策略",
        "scientific_score": 66.3,
        "recommended_weight": 0.08,
        "empirical_expected_ret_pct": 2.40,
        "empirical_excess_ret_pct": 2.25,
        "empirical_win_rate_pct": 62.0,
        "empirical_worst_period_pct": -5.80,
        "empirical_hold_days": 9.0,
        "t_stat": 2.20,
        "dsr_prob": 0.78,
        "sample_size": 280,
        "status": "VALIDATED_CORE",
        "best_params": {},
        "oos_metrics": {"cycles": 39, "regime": "2018-2026 (创业板+3.61% t=+3.46; 科创50 E-1 +1.19%)"},
    },
    "share_buyback_event": {
        "strategy_id": "share_buyback_event",
        "display_name": "上市公司主动回购与注销事件策略 (未完备回测辅助)",
        "scientific_score": 38.0,
        "recommended_weight": 0.02,
        "empirical_expected_ret_pct": 0.80,
        "empirical_excess_ret_pct": 0.40,
        "empirical_win_rate_pct": 50.0,
        "empirical_worst_period_pct": -7.50,
        "empirical_hold_days": 20.0,
        "t_stat": 0.0,
        "dsr_prob": 0.50,
        "sample_size": 0,
        "status": "UNVERIFIED_SATELLITE",
        "best_params": {},
        "oos_metrics": {"note": "缺少全样本历史回购公告表，仅用于多策略共振加分，禁止单独主导荐股"},
    },
    "ipo_subnew_contrarian": {
        "strategy_id": "ipo_subnew_contrarian",
        "display_name": "注册制新股次新·散户退潮错杀反转策略 (可选卫星)",
        "scientific_score": 73.2,
        "recommended_weight": 0.04,
        "empirical_expected_ret_pct": 3.17,
        "empirical_excess_ret_pct": 2.15,
        "empirical_win_rate_pct": 66.7,
        "empirical_worst_period_pct": -17.7,
        "empirical_hold_days": 15.0,
        "t_stat": 3.42,
        "dsr_prob": 0.990,
        "sample_size": 347,
        "status": "VALIDATED_OPTIONAL_SATELLITE",
        "best_params": {
            "lk_entry_mode": "F0_open",
            "lk_pre20_ex_max": -0.07,
            "lk_rel_iss_max": 0.90,
            "lk_turn_max": 8.0,
            "wash_rel_iss_max": 0.25,
            "wash_ex5_max": -0.10,
            "wash_turn_max": 5.5,
            "take_profit_pct": 0.18,
            "hold_days": 15,
            "orthogonalize_u3": True,
            "orthogonalize_rebal": True,
        },
        "oos_metrics": {
            "years": 7,
            "regime": "2019-2026 1,359只注册制新股正交去噪实证 (7/7年全正 · F+0早盘+18%次日止盈 · N=347, t=+3.42, DSR=0.990)",
        },
    },
}


class MultiStrategyComposer:
    """
    Unified Multi-Strategy & Multi-Factor Decision Aggregator (10 Institutional Sleeves).
    Every strategy's influence is strictly governed by its empirical OOS Scientific Score (0-100)
    from `strategy_scores` so un-backtested or weak strategies can NEVER hijack Top-10 picks!
    """

    def __init__(self, settings: Optional[AppSettings] = None, hub: Optional[DataHub] = None) -> None:
        self.settings = settings or get_settings()
        self.hub = hub or get_data_hub()
        self.rebalance_strat = CSIRebalanceStrategy(self.hub)
        self.weight_strat = IndexWeightAdjustStrategy(self.hub)
        self.csi1000_strat = CSI1000RebalanceFlowStrategy(self.hub)
        self.star50_strat = STAR50ChiNextRebalanceStrategy(self.hub)
        self.u3_strat = get_u3_midsmall_strategy()
        self.calendar_strat = CalendarStyleRotationStrategy(self.hub)
        self.div_fcf_strat = DividendFCFQualityStrategy(self.hub)
        self.hstech_strat = HSTECHWeightCapStrategy(self.hub)
        self.ipo_subnew_strat = IPOSubNewContrarianStrategy(self.hub)
        self.chip_strat = ChipConcentrationStrategy(self.hub)
        self.pead_strat = PEADEarningsDriftStrategy(self.hub)
        self.momentum_strat = CrossSectionalMomentumStrategy(self.hub)
        self.buyback_strat = ShareBuybackEventStrategy(self.hub)
        self.semantic_strat = LLMSemanticCatalystStrategy(self.hub)
        self.risk_overlay = EmpiricalRiskPenaltyEngine(self.hub)
        self._rec_lock_guard = threading.Lock()
        self._rec_key_locks: Dict[str, threading.Lock] = {}
        self._rec_revalidating: set[str] = set()

    def get_strategy_scorecard(self) -> Dict[str, Dict[str, Any]]:
        """Returns merged empirical scorecard (SQLite explorer-verified overrides baseline defaults)."""
        stored = self.hub.list_strategy_scores()
        merged: Dict[str, Dict[str, Any]] = {}
        for sid, default_row in DEFAULT_STRATEGY_SCORECARD.items():
            if sid in stored:
                merged[sid] = stored[sid]
            else:
                merged[sid] = dict(default_row)
        for sid, row in stored.items():
            if sid not in merged:
                merged[sid] = row
        return merged

    def get_active_weights(self) -> Dict[str, Any]:
        scorecard = self.get_strategy_scorecard()
        scorecard_sw = {sid: float(v.get("recommended_weight", 0.05)) for sid, v in scorecard.items()}
        sw_sum = sum(scorecard_sw.values()) or 1.0
        scorecard_sw = {k: round(v / sw_sum, 4) for k, v in scorecard_sw.items()}

        conn = self.hub._connect()
        try:
            row = conn.execute(
                "SELECT * FROM model_weights WHERE is_active=1 ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            if row:
                stored_sw = json.loads(row["strategy_weights_json"])
                # Merge any newly added verified strategies cleanly
                required_keys = {"chip_concentration", "pead_earnings_drift", "csi1000_rebalance_flow", "calendar_style_rotation", "dividend_fcf_quality", "hstech_weight_cap"}
                if not required_keys.issubset(stored_sw.keys()):
                    eff_sw = scorecard_sw
                else:
                    eff_sw = stored_sw
                return {
                    "version_id": row["version_id"],
                    "created_at": row["created_at"],
                    "source": row["source"],
                    "strategy_weights": eff_sw,
                    "factor_weights": json.loads(row["factor_weights_json"]),
                    "oos_metrics": json.loads(row["oos_metrics_json"] or "{}"),
                }
        finally:
            conn.close()

        return {
            "version_id": "v2_scientific_scorecard",
            "created_at": "initial",
            "source": "empirical_10yr_scorecard",
            "strategy_weights": scorecard_sw,
            "factor_weights": dict(FactorLibrary.DEFAULT_FACTOR_WEIGHTS),
            "oos_metrics": {},
        }

    def update_weights(
        self,
        strategy_weights: Optional[Dict[str, float]] = None,
        factor_weights: Optional[Dict[str, float]] = None,
        source: str = "walk_forward_optimization",
        oos_metrics: Optional[Dict[str, Any]] = None,
        force_new_version: bool = False,
    ) -> Dict[str, Any]:
        cur = self.get_active_weights()
        sw = dict(cur["strategy_weights"])
        if strategy_weights:
            for k, v in strategy_weights.items():
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"Invalid strategy weight for {k}: {v}")
                sw[k] = fv
        sw_sum = sum(max(0.0, float(v)) for v in sw.values())
        if not math.isfinite(sw_sum) or sw_sum <= 1e-6:
            raise ValueError("Refusing to write zero/invalid strategy weights")
        sw = {k: round(max(0.0, float(v)) / sw_sum, 4) for k, v in sw.items()}

        fw = dict(cur["factor_weights"])
        if factor_weights:
            for k, v in factor_weights.items():
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"Invalid factor weight for {k}: {v}")
                fw[k] = fv
        fw_sum = sum(max(0.0, float(v)) for v in fw.values())
        if not math.isfinite(fw_sum) or fw_sum <= 1e-6:
            raise ValueError("Refusing to write zero/invalid factor weights")
        fw = {k: round(max(0.0, float(v)) / fw_sum, 4) for k, v in fw.items()}

        # Guard 1: Content-hash deduplication — never mint no-op duplicate versions when weights haven't changed!
        def _same_map(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
            if set(a.keys()) != set(b.keys()):
                return False
            return all(abs(float(a[k]) - float(b[k])) <= 1e-4 for k in a)

        if (
            not force_new_version
            and cur.get("version_id") not in ("", "v2_scientific_scorecard")
            and cur.get("source") == source
            and _same_map(cur.get("strategy_weights") or {}, sw)
            and _same_map(cur.get("factor_weights") or {}, fw)
        ):
            return cur

        vid = f"mw_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        # Guard 2: Cross-process atomic SQLite BEGIN IMMEDIATE transaction so quant-api & quant-explorer never race!
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.isolation_level = None
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("UPDATE model_weights SET is_active=0 WHERE is_active=1")
                conn.execute(
                    """
                    INSERT INTO model_weights (version_id, created_at, source, is_active, strategy_weights_json, factor_weights_json, oos_metrics_json)
                    VALUES (?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        vid,
                        now_iso,
                        source,
                        json.dumps(sw, ensure_ascii=False),
                        json.dumps(fw, ensure_ascii=False),
                        json.dumps(oos_metrics or {}, ensure_ascii=False),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
        return self.get_active_weights()

    def _collect_active_held_codes(self) -> set[str]:
        """Collects normalized active held codes so held positions are never truncated from recommendations."""
        held: set[str] = set()
        queries = (
            "SELECT code FROM portfolio_positions WHERE weight_pct > 0.1",
            "SELECT code FROM strategy_track_positions WHERE track_id='index_rebalance' AND weight_pct > 0.1",
        )
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                for sql in queries:
                    try:
                        for r in conn.execute(sql).fetchall():
                            raw = str(r["code"] or "").strip().upper()
                            if not raw:
                                continue
                            if raw.endswith(".HK"):
                                held.add(raw)
                            elif raw[:6].isdigit():
                                held.add(raw[:6].zfill(6))
                    except Exception:
                        continue
            finally:
                conn.close()
        return held

    @staticmethod
    def _slice_preserving_held(rows: List[Dict[str, Any]], top_k: int, held_codes: set[str]) -> List[Dict[str, Any]]:
        head = list(rows[:top_k])
        if not held_codes and not any(r.get("included_for_active_holding") for r in rows[top_k:]):
            return head
        seen = {str(r.get("code") or "").strip().upper() for r in head}
        for r in rows[top_k:]:
            c_up = str(r.get("code") or "").strip().upper()
            c6 = c_up[:6].zfill(6) if c_up[:6].isdigit() else c_up
            if c_up in held_codes or c6 in held_codes or r.get("included_for_active_holding"):
                if c_up not in seen:
                    rc = dict(r)
                    rc["included_for_active_holding"] = True
                    head.append(rc)
                    seen.add(c_up)
        return head

    def build_recommendations(
        self,
        selection_mode: str = "balanced",
        enable_companion_strategies: bool = True,
        enable_llm_semantic_top_n: int = 0,
        top_k: int = 25,
        target_indices: Tuple[str, ...] = ("000300", "000905"),
        enable_optional_ipo: bool = False,
    ) -> Dict[str, Any]:
        """
        Generates the unified multi-strategy ranked stock recommendation table where EVERY
        strategy's score & weight is anchored to its real OOS Scientific Strategy Score.
        """
        w_bundle = self.get_active_weights()
        scorecard = self.get_strategy_scorecard()
        sw = w_bundle["strategy_weights"]
        custom_fw = w_bundle["factor_weights"] if selection_mode == "active_champion" else None

        # Pull optimal early_exit_days from scorecard (empirically E-0 = 2nd Friday close!)
        reb_best = (scorecard.get("csi_index_rebalance") or {}).get("best_params") or {}
        opt_early_exit = int(reb_best.get("early_exit_days", 0))

        reb_signals = self.rebalance_strat.generate_cycle_signals(
            selection_mode="balanced" if selection_mode == "active_champion" else selection_mode,
            target_indices=target_indices,
            top_n_per_index=16,
            early_exit_days=opt_early_exit,
            custom_factor_weights=custom_fw,
        )

        all_by_code: Dict[str, List[StrategySignal]] = {}
        for s in reb_signals:
            all_by_code.setdefault(s.code, []).append(s)

        if enable_companion_strategies:
            companion_list = [
                self.weight_strat,
                self.star50_strat,
                self.csi1000_strat,
                self.u3_strat,
                self.calendar_strat,
                self.div_fcf_strat,
                self.hstech_strat,
                self.chip_strat,
                self.pead_strat,
                self.momentum_strat,
                self.buyback_strat,
            ]
            allowed_kw = (
                "w_low_turn",
                "w_low_vol",
                "w_trend",
                "w_dy",
                "w_ep",
                "w_cfp",
                "min_dy",
                "max_pledge_pct",
                "min_np_yoy",
                "min_rev_yoy",
                "max_holder_ratio_pct",
                "min_mcap_yi",
                "large_months",
                "small_months",
                "min_delta_weight",
            )
            for strat in companion_list:
                try:
                    best_p = (scorecard.get(strat.strategy_id) or {}).get("best_params") or {}
                    call_kw: Dict[str, Any] = {}
                    for k, v in best_p.items():
                        if k in allowed_kw:
                            call_kw[k] = tuple(v) if k in ("large_months", "small_months") and isinstance(v, list) else v
                    if strat.strategy_id == "u3_midsmall_multifactor":
                        call_kw["top_n"] = 8
                        call_kw["allow_cninfo_live"] = False
                    sigs = strat.generate_signals(**call_kw)
                    for s in sigs:
                        all_by_code.setdefault(s.code, []).append(s)
                except Exception:
                    continue

        if enable_optional_ipo:
            try:
                for s in self.ipo_subnew_strat.generate_signals(include_watch=False, top_n=6, allow_live_quotes=False):
                    all_by_code.setdefault(s.code, []).append(s)
            except Exception:
                pass

        # Optional live LLM semantic overlay on top candidates
        semantic_cards = {}
        if enable_llm_semantic_top_n > 0 and reb_signals:
            top_codes = [s.code for s in reb_signals[:enable_llm_semantic_top_n]]
            ctx_map = {
                s.code: {
                    "name": s.name,
                    "event_type": s.event_type,
                    "inclusion_prob": s.inclusion_prob,
                    "flow_impact_days": s.flow_impact_days,
                    "quant_score": s.quant_score,
                }
                for s in reb_signals[:enable_llm_semantic_top_n]
            }
            try:
                semantic_cards = self.semantic_strat.score_candidates(top_codes, quant_context_map=ctx_map)
            except Exception:
                semantic_cards = {}

        merged_rows: List[Dict[str, Any]] = []
        max_llm_blend = float(self.settings.raw.get("llm", {}).get("semantic_blend_max_weight", 0.20))

        # Pre-anchor each candidate to its primary strategy so EmpiricalRiskPenaltyEngine applies
        # strict regime-aware calibration (event_rebalance cap 8.5 vs general_multifactor cap 12.0)
        # and phased PRE vs POST mutual-fund crowding!
        NON_RESONANCE_ISOLATED_SATELLITES = frozenset({"ipo_subnew_contrarian"})
        CORE_PRIMARY_STRATEGIES = frozenset(
            {
                "csi_index_rebalance",
                "csi1000_rebalance_flow",
                "star50_chinext_rebal",
                "index_weight_adjust",
                "hstech_weight_cap",
                "u3_midsmall_multifactor",
                "calendar_style_rotation",
                "dividend_fcf_quality",
                "pead_earnings_drift",
            }
        )
        isolated_excluded_by_code: Dict[str, List[str]] = {}
        for code in list(all_by_code.keys()):
            raw_sigs = all_by_code[code]
            if any(s.strategy_id in CORE_PRIMARY_STRATEGIES for s in raw_sigs) and any(
                s.strategy_id in NON_RESONANCE_ISOLATED_SATELLITES for s in raw_sigs
            ):
                all_by_code[code] = [s for s in raw_sigs if s.strategy_id not in NON_RESONANCE_ISOLATED_SATELLITES]
                isolated_excluded_by_code[code] = list(
                    dict.fromkeys(s.strategy_id for s in raw_sigs if s.strategy_id in NON_RESONANCE_ISOLATED_SATELLITES)
                )

        def _anchor_key(x: StrategySignal) -> Tuple[float, float]:
            sc_meta = scorecard.get(x.strategy_id) or {}
            sci = float(sc_meta.get("scientific_score", 40.0))
            return (sci * 0.5 + x.quant_score * 0.5, float(sw.get(x.strategy_id, 0.03)))

        today_iso = datetime.now(SHANGHAI_TZ).date().isoformat()
        strategy_regime_map: Dict[str, str] = {}
        post_announce_codes: List[str] = []
        for code, sig_list in all_by_code.items():
            sig_list.sort(key=_anchor_key, reverse=True)
            prim = sig_list[0]
            strategy_regime_map[code] = prim.strategy_id
            ann_d = str((prim.extra or {}).get("announce_date") or "")[:10]
            if ann_d and today_iso >= ann_d:
                post_announce_codes.append(code)

        # Bidirectional Multi-Strategy Risk & Active Mutual Fund Crowding Overlay (strict PIT <= today)
        risk_map = self.risk_overlay.evaluate_batch(
            all_by_code.keys(),
            as_of_date=today_iso,
            strategy_regime_map=strategy_regime_map,
            post_announce_codes=post_announce_codes,
        )

        # Non-Linear OOS-Verified Price-Volume ML Overlay (only active when background explorer verifies OOS IC>=0.04 & t>=1.8!)
        pv_ml_map: Dict[str, Dict[str, Any]] = {}
        pv_ml_champ_meta: Optional[Dict[str, Any]] = None
        try:
            from carbon_quant.ml import get_pv_ml_researcher

            pv_res = get_pv_ml_researcher()
            pv_ml_champ_meta = pv_res.get_rebalance_champion_meta()
            champ_scope = str((pv_ml_champ_meta or {}).get("universe_scope") or "all_adds")
            ev_codes = []
            for c, sid in strategy_regime_map.items():
                if sid not in ("csi_index_rebalance", "index_weight_adjust", "csi1000_rebalance_flow"):
                    continue
                if champ_scope == "csi300_only":
                    prim_sig = all_by_code[c][0]
                    is_300_sig = (
                        str(prim_sig.index_code or "").startswith("000300")
                        or "300" in str(prim_sig.event_type or "")
                    )
                    if not is_300_sig:
                        continue
                ev_codes.append(c)
            if ev_codes and pv_ml_champ_meta:
                pv_ml_map = pv_res.score_live_rebalance_candidates(ev_codes, as_of_date=today_iso)
        except Exception:
            pv_ml_map = {}

        large_cap_resonance_allowed = {
            "csi_index_rebalance",
            "index_weight_adjust",
            "star50_chinext_rebal",
            "pead_earnings_drift",
            "csi1000_rebalance_flow",
            "u3_midsmall_multifactor",
        }
        strategy_family_map = {
            "csi_index_rebalance": "PASSIVE_INDEX",
            "index_weight_adjust": "PASSIVE_INDEX",
            "star50_chinext_rebal": "PASSIVE_INDEX",
            "csi1000_rebalance_flow": "PASSIVE_INDEX",
            "hstech_weight_cap": "PASSIVE_INDEX",
            "pead_earnings_drift": "FUNDAMENTAL_EVENT",
            "dividend_fcf_quality": "FUNDAMENTAL_EVENT",
            "share_buyback_event": "FUNDAMENTAL_EVENT",
            "chip_concentration": "CHIP_SUPPLY",
            "u3_midsmall_multifactor": "QUANT_ML_TREND",
            "cross_sectional_momentum": "QUANT_ML_TREND",
            "calendar_style_rotation": "QUANT_ML_TREND",
            "ipo_subnew_contrarian": "SUBNEW_CONTRARIAN",
        }
        live_q_gap_map: Dict[str, Dict[str, Any]] = {}
        try:
            a_codes = [str(c) for c in all_by_code.keys() if not str(c).upper().endswith(".HK")]
            if a_codes and enable_companion_strategies:
                live_q_gap_map = self.hub.get_live_quotes(a_codes)
        except Exception:
            live_q_gap_map = {}

        hk_t2_overlaps_csi = False
        try:
            from carbon_quant.universes.index_registry import get_index_registry

            reg_hk = get_index_registry()
            csi_c = reg_hk.get_active_or_next_cycle(today_iso)
            ann_csi = str(csi_c.get("announce_date") or "")[:10]
            e0_csi = str(csi_c.get("rebalance_close_date") or "")[:10]
            amb_csi = self.hub.shift_trading_days(ann_csi, -8) if ann_csi else ""
            hs_c = reg_hk.get_index_next_rebalance("HSTECH", ref_date=today_iso, hub=self.hub)
            hs_e0_c = str(hs_c.get("rebalance_close_date") or "")[:10]
            hs_t2_c = self.hub.shift_trading_days(hs_e0_c, 2) if hs_e0_c else ""
            if amb_csi and e0_csi and hs_e0_c:
                hk_t2_overlaps_csi = (amb_csi <= hs_e0_c <= e0_csi) or (amb_csi <= hs_t2_c <= e0_csi)
        except Exception:
            hk_t2_overlaps_csi = False

        for code, sig_list in all_by_code.items():
            primary = sig_list[0]
            pre_dropped = isolated_excluded_by_code.get(code) or []
            if primary.strategy_id == "csi_index_rebalance":
                effective_sigs = [
                    s
                    for s in sig_list
                    if s.strategy_id in large_cap_resonance_allowed
                    and (
                        s.strategy_id == primary.strategy_id
                        or float((scorecard.get(s.strategy_id) or {}).get("scientific_score", 0.0)) >= 70.0
                    )
                ] or [primary]
                excluded_satellites = list(dict.fromkeys([*pre_dropped, *(s.strategy_id for s in sig_list if s not in effective_sigs)]))
                large_cap_isolated = True
            else:
                effective_sigs = sig_list
                excluded_satellites = list(pre_dropped)
                large_cap_isolated = False

            # Credibility-calibrated weighted composite
            weighted_sum = 0.0
            weight_used = 0.0
            active_strats = []
            merged_factors: Dict[str, float] = {}
            for s in effective_sigs:
                sc_meta = scorecard.get(s.strategy_id) or {}
                strat_sci = float(sc_meta.get("scientific_score", 40.0))
                w_s = float(sw.get(s.strategy_id, sc_meta.get("recommended_weight", 0.03)))
                cred_mult = 0.35 + 0.65 * min(1.0, max(0.0, strat_sci / 100.0))
                cal_score = 45.0 + (s.quant_score - 50.0) * cred_mult + (strat_sci - 58.0) * 0.32
                cal_score = max(15.0, min(95.0, cal_score))
                weighted_sum += cal_score * max(w_s, 0.02)
                weight_used += max(w_s, 0.02)
                active_strats.append(s.strategy_id)
                merged_factors.update(s.factor_scores)

            base_composite = (weighted_sum / weight_used) if weight_used > 0 else primary.quant_score
            # Orthogonal multi-strategy resonance (#20): NEVER double-count correlated passive-index
            # or non-orthogonal satellite strategies (`ipo_subnew_contrarian`)!
            unique_strats = list(dict.fromkeys(active_strats))
            if primary.strategy_id in NON_RESONANCE_ISOLATED_SATELLITES:
                resonance_bonus = 0.0
            else:
                unique_families = list(
                    dict.fromkeys(
                        strategy_family_map.get(s, s)
                        for s in unique_strats
                        if s not in NON_RESONANCE_ISOLATED_SATELLITES
                    )
                )
                resonance_bonus = min(10.0, 4.5 * max(0, len(unique_families) - 1))

            # Empirical negative/bearish risk & crowding penalty deduction (regime-capped: 8.5 event / 12.0 general)
            risk_info = risk_map.get(str(code)[:6]) or {
                "regime": "general_multifactor",
                "total_penalty": 0.0,
                "penalties": [],
                "fund_crowding": None,
            }
            risk_pen = float(risk_info.get("total_penalty", 0.0))
            risk_items = list(risk_info.get("penalties") or [])
            fund_crowd = risk_info.get("fund_crowding")
            if risk_pen > 0:
                merged_factors["empirical_risk_penalty"] = -round(risk_pen, 2)

            # Non-linear Price-Volume ML Alpha adjustment (smoothly bounded [-4.5, +4.5], strictly OOS-verified)
            pv_ml_info = pv_ml_map.get(str(code)[:6])
            pv_ml_adj = float(pv_ml_info.get("pv_ml_adj", 0.0)) if pv_ml_info else 0.0
            if pv_ml_info:
                merged_factors["pv_ml_alpha_adj"] = round(pv_ml_adj, 2)

            prim_meta = scorecard.get(primary.strategy_id) or {}
            prim_sci = float(prim_meta.get("scientific_score", 50.0))
            is_unverified = prim_meta.get("status") == "UNVERIFIED_SATELLITE" and len(unique_strats) == 1
            all_watch_only = all(s.direction == "WATCH" for s in effective_sigs)

            # ── Unified Total Expected Excess Return (%) & Transparent Additive Breakdown ──
            # Express ALL validated alpha / penalty components in the SAME currency (% expected excess):
            #   1. Event / Strategy Base Expectation (E_event)
            #   2. OOS-verified PV-ML timing delta with Empirical Bayes sample-size shrinkage
            #      (17 cycles / N~410 -> shrunk to conservative ±0.80% cap so small-sample ML guides rather than overrides core event probability!)
            #   3. Empirical risk & mutual-fund crowding drag (-0.25% per penalty pt)
            #   4. Orthogonal multi-strategy resonance uplift (+0.12% per resonance pt)
            prim_extra = primary.extra or {}
            is_official_conf = bool(prim_extra.get("official_confirmed_mode") or prim_extra.get("is_official_announced"))
            raw_move_delta = float(prim_extra.get("realized_move_ev_delta_pct") or 0.0)
            ex10_pct = float(prim_extra.get("recent_10d_excess_pct") or 0.0)
            abs10_pct = float(prim_extra.get("recent_10d_abs_pct") or 0.0)
            ex2_pct = float(prim_extra.get("recent_2d_excess_pct") or 0.0)
            abs2_pct = float(prim_extra.get("recent_2d_abs_pct") or 0.0)
            spike_2d_pen = float(prim_extra.get("spike_2d_ev_penalty_pct") or 0.0)
            ann_pulse_abs_pct = float(prim_extra.get("ann_pulse_abs_pct") or 0.0)
            ann_pulse_ex_pct = float(prim_extra.get("ann_pulse_excess_pct") or 0.0)
            ann_pulse_pen = float(prim_extra.get("ann_pulse_ev_penalty_pct") or 0.0)
            rem_tdays_exact = prim_extra.get("remaining_trading_days_to_exit")

            base_ev_pct = round(float(primary.expected_return_pct), 2)
            # Risk guard: NEVER award a pullback odds bonus when risk/minefield penalty >= 4.0!
            if raw_move_delta > 0 and risk_pen >= 4.0:
                move_ev_delta_pct = 0.0
            else:
                move_ev_delta_pct = round(raw_move_delta, 2)
            pv_ev_delta_pct = round(max(-0.80, min(0.80, pv_ml_adj * 0.18)), 2) if pv_ml_info else 0.0
            risk_ev_delta_pct = -round(risk_pen * 0.25, 2) if risk_pen > 0 else 0.0
            res_ev_delta_pct = round(resonance_bonus * 0.12, 2) if resonance_bonus > 0 else 0.0
            # Intraday open gap-up EV decay (#25): penalize chasing if live price already gapped > +2.5% above prev_close
            q_live_c = live_q_gap_map.get(str(code)[:6]) or {}
            live_px_c = float(q_live_c.get("price") or primary.current_price or 0.0)
            prev_c_c = float(q_live_c.get("last_close") or live_px_c or 0.0)
            live_gap_pct = ((live_px_c / prev_c_c - 1.0) * 100.0) if (live_px_c > 0 and prev_c_c > 0) else 0.0
            gap_ev_delta_pct = -round(min(1.80, (live_gap_pct - 2.5) * 0.25), 2) if live_gap_pct > 2.5 else 0.0
            total_ev_pct = round(base_ev_pct + move_ev_delta_pct + pv_ev_delta_pct + risk_ev_delta_pct + res_ev_delta_pct + gap_ev_delta_pct, 2)

            ev_breakdown: List[Dict[str, Any]] = [
                {
                    "key": "event_base",
                    "label": "事件/策略剩余基准期望" if is_official_conf else "事件/策略基准期望",
                    "delta_pct": base_ev_pct,
                    "detail": (
                        (
                            f"✅ 官方已公布确认纳入 (100%确认，已按公告后剩余约9交易日校准；跨指数净被动流 {primary.net_passive_flow_yi:+.2f}亿 / {primary.flow_impact_days:.2f}天ADV)"
                            if is_official_conf
                            else f"概率 {primary.inclusion_prob*100:.1f}% 加权（17期按冲击天数 {primary.flow_impact_days:.2f}天 分档校准）"
                        )
                        if primary.strategy_id == "csi_index_rebalance"
                        else f"策略 {primary.strategy_id} 实证超额基线"
                    ),
                }
            ]
            if is_official_conf or abs(move_ev_delta_pct) >= 0.01 or (raw_move_delta > 0 and risk_pen >= 4.0):
                ann_pulse_seg = f"；官宣以来累计超额 {ann_pulse_ex_pct:+.1f}% (涨幅{ann_pulse_abs_pct:+.1f}%)" if is_official_conf else ""
                if raw_move_delta > 0 and risk_pen >= 4.0:
                    move_detail = f"近10日虽回踩 {ex10_pct:+.1f}%{ann_pulse_seg}，但存在风控扣分(-{risk_pen:.1f})，安全起见不给回踩加分"
                elif ann_pulse_pen <= -0.05 and move_ev_delta_pct < -0.01:
                    move_detail = f"官宣以来累计超额 {ann_pulse_ex_pct:+.1f}% (涨幅{ann_pulse_abs_pct:+.1f}%) 触发防透支扣减 {ann_pulse_pen:+.2f}%；近10日超额 {ex10_pct:+.1f}%{f'、近2日急涨扣 {spike_2d_pen:+.2f}%' if spike_2d_pen <= -0.05 else ''}，下调剩余期望"
                elif move_ev_delta_pct < -0.01 and spike_2d_pen <= -0.05:
                    move_detail = f"近2日急涨 {abs2_pct:+.1f}%(超额{ex2_pct:+.1f}%)触发防追高扣分 {spike_2d_pen:+.2f}%；近10日相对沪深300 {ex10_pct:+.1f}%(涨跌{abs10_pct:+.1f}%){ann_pulse_seg}，按17期实证下调剩余期望"
                elif move_ev_delta_pct < -0.01:
                    move_detail = f"近10日相对沪深300已涨 {ex10_pct:+.1f}%（涨跌 {abs10_pct:+.1f}%）{ann_pulse_seg}，部分收益已兑现，按17期实证适当下调剩余期望"
                elif move_ev_delta_pct > 0.01 and spike_2d_pen <= -0.05:
                    move_detail = f"近10日相对沪深300回踩 {ex10_pct:+.1f}%{ann_pulse_seg}，但近2日急涨 {abs2_pct:+.1f}%(超额{ex2_pct:+.1f}%)已扣减防追高分 {spike_2d_pen:+.2f}%"
                elif move_ev_delta_pct > 0.01:
                    move_detail = f"近10日相对沪深300回踩 {ex10_pct:+.1f}%（涨跌 {abs10_pct:+.1f}%）{ann_pulse_seg}，无雷前提下剩余赔率抬升（17期回踩股后段胜率61%~69%）"
                else:
                    move_detail = f"近10日相对沪深300涨跌 {ex10_pct:+.1f}%（涨跌 {abs10_pct:+.1f}%）{ann_pulse_seg}，处于中性区间"
                ev_breakdown.append(
                    {
                        "key": "realized_move_odds",
                        "label": "近期涨跌赔率修正",
                        "delta_pct": move_ev_delta_pct,
                        "detail": move_detail,
                    }
                )
            if pv_ml_info:
                pv_drivers = "；".join((pv_ml_info.get("drivers") or [])[:2])
                pv_base_det = pv_drivers or f"{pv_ml_info.get('model_type', 'ridge')} z={pv_ml_info.get('pv_ml_zscore', 0):+.2f}"
                if pv_ev_delta_pct > 0 and move_ev_delta_pct < 0:
                    pv_base_det += "（量价模型走强，部分对冲已涨衰减）"
                ev_breakdown.append(
                    {
                        "key": "pv_ml",
                        "label": f"量价ML择时修正 (IC={pv_ml_info.get('oos_rank_ic', 0):.2f})",
                        "delta_pct": pv_ev_delta_pct,
                        "detail": pv_base_det,
                    }
                )
            if risk_pen > 0:
                r_desc = "；".join(f"{p.get('short', '')}(-{p.get('deduct', 0)})" for p in risk_items[:3])
                ev_breakdown.append(
                    {
                        "key": "risk_overlay",
                        "label": "风控与拥挤排雷折损",
                        "delta_pct": risk_ev_delta_pct,
                        "detail": r_desc or "实证负面风控因子扣减",
                    }
                )
            if res_ev_delta_pct > 0:
                ev_breakdown.append(
                    {
                        "key": "resonance",
                        "label": "多策略正交家族共振增益",
                        "delta_pct": res_ev_delta_pct,
                        "detail": " + ".join(unique_strats),
                    }
                )
            if gap_ev_delta_pct < 0:
                ev_breakdown.append(
                    {
                        "key": "intraday_gap_chase",
                        "label": "高开追价溢价扣减",
                        "delta_pct": gap_ev_delta_pct,
                        "detail": f"盘中相对昨收已涨 +{live_gap_pct:.1f}% (>2.5% 防追高线)，扣减预期追价空间",
                    }
                )

            is_hk_mkt = (primary.market in ("HK", "HK_CONNECT")) or (primary.strategy_id == "hstech_weight_cap") or str(code).upper().endswith(".HK")

            # ── Strictly Monotonic Unified 15d Equivalent Score (AGENTS.md Sec 2.1, no >20d kink) ──
            EVENT_WINDOW_STRATEGIES = {
                "csi_index_rebalance",
                "csi1000_rebalance_flow",
                "star50_chinext_rebal",
                "index_weight_adjust",
                "pv_rebalance_ml",
            }
            sp_days = primary.sell_plan.expected_holding_days if primary.sell_plan else 0
            if is_hk_mkt:
                hk_hold = float(prim_extra.get("canonical_hk_hold_days") or sp_days or 7.0)
                red_drag = float(prim_extra.get("redemption_ev_drag_pct") or 0.0)
                if red_drag < 0:
                    hs_f15 = float(prim_extra.get("hstech_15d_net_flow_yi") or 0.0)
                    ev_breakdown.append(
                        {
                            "key": "hk_etf_redemption_drift",
                            "label": "恒科30→50扩编稀释与ETF赎回风险",
                            "delta_pct": 0.0,
                            "detail": f"底层基础期望已预先扣除 {red_drag:+.2f}% 风险折损（恒科30→50扩编稀释 + 近15日境内ETF净流动 {hs_f15:+.1f}亿）",
                        }
                    )
                if hk_t2_overlaps_csi and primary.direction == "BUY":
                    total_ev_pct = round(total_ev_pct - 0.26, 3)
                    ev_breakdown.append(
                        {
                            "key": "hk_csi_t2_overlap",
                            "label": "港股通T+2与中证大调窗重叠机会成本",
                            "delta_pct": -0.26,
                            "detail": "卖出港股通触发 T+2 锁金与 6/12 月 A 股半年度调仓窗重叠，扣减额外机会成本 -0.26%",
                        }
                    )
                # Charge mandatory +2 trading days of T+2 A-share settlement cash lockup!
                hold_days = max(10.0, hk_hold + 2.0)
                ev_breakdown.append(
                    {
                        "key": "hk_connect_t2",
                        "label": "港股通92bp费率与T+2占资折算",
                        "delta_pct": 0.0,
                        "detail": f"预期超额已净扣约92bp港股通双边税费/换汇/滑点；统一评分按 {hk_hold:g}+2(T+2)={hk_hold+2:g} 占资交易日折算",
                    }
                )
            elif primary.strategy_id in EVENT_WINDOW_STRATEGIES:
                hold_days = 15.0
            else:
                hold_days = max(10.0, float(prim_meta.get("empirical_hold_days") or sp_days or 15.0))
            ev_15d_equiv = round(total_ev_pct * (15.0 / hold_days), 3)
            cred_factor = 0.45 + 0.55 * min(1.0, max(0.0, prim_sci / 100.0))
            ev_core_score = 54.0 + ev_15d_equiv * 8.2 * cred_factor
            quality_tie = max(-0.02, min(0.02, (base_composite - 78.0) * 0.001))
            final_score = max(12.0, min(98.0, ev_core_score + quality_tie))

            vetoed = False
            sem_info = None
            if code in semantic_cards:
                card = semantic_cards[code]
                sem_info = card.to_dict()
                merged_factors["llm_semantic"] = card.semantic_score_0_100
                if card.risk_veto:
                    vetoed = True
                    final_score = min(25.0, final_score * 0.35)
                else:
                    w_sem = min(max_llm_blend, 0.12)
                    final_score = (1.0 - w_sem) * final_score + w_sem * card.semantic_score_0_100

            if vetoed:
                direction = "VETOED_AVOID"
            elif is_unverified or prim_sci < 50.0 or all_watch_only:
                direction = "WATCH"
                # Prevent empirically verified >+30% blow-off stocks (17-cycle CSI300 mean -3.01%, wr 37.5%, modest n=13 shrinkage)
                if primary.consensus_tier == "CROWDED_WATCH":
                    runup_pct = float((primary.extra or {}).get("pre_runup_20d_pct", 31.0))
                    overheat_drag = -round(min(2.2, max(1.0, (runup_pct - 28.0) * 0.12)), 2)
                    total_ev_pct = round(total_ev_pct + overheat_drag, 2)
                    ev_breakdown.append(
                        {
                            "key": "crowded_overheat",
                            "label": "极端暴涨过热扣减 (实证红线>30%)",
                            "delta_pct": overheat_drag,
                            "detail": f"近20日已暴涨 {runup_pct:+.1f}% (>30% 实证红线：17期300调入均值-3.01%、胜率仅37.5%，已按小样本保守收缩)",
                        }
                    )
                    final_score = min(63.5, max(12.0, 54.0 + total_ev_pct * 8.2 * cred_factor))
            elif final_score >= 76.0 and total_ev_pct >= 1.8 and risk_pen < 6.0:
                direction = "STRONG_BUY"
            elif final_score >= 64.0 and total_ev_pct >= 0.8:
                direction = "BUY"
            else:
                direction = "WATCH"

            # Disciplined diversified position cap (max 6% per single stock to protect against idiosyncratic -7% tail!)
            pos_weight_pct = 0.0 if vetoed or direction == "WATCH" else round(min(6.0, max(2.0, (final_score - 55.0) * 0.14)), 2)

            # Build clear, user-friendly scenario forecast & 90% single-stock probability interval for ALL strategies
            cond_ev = prim_extra.get("empirical_cond_ev_pct")
            cond_wr = prim_extra.get("empirical_cond_win_rate_pct")
            raw_scen_fc = (primary.extra or {}).get("scenario_forecast")
            if raw_scen_fc:
                scen_fc = dict(raw_scen_fc)
                scen_fc["base_event_expected_pct"] = base_ev_pct
                scen_fc["expected_excess_pct"] = total_ev_pct
                scen_fc["breakdown"] = ev_breakdown
                if is_official_conf and cond_wr is not None:
                    scen_fc["win_rate_pct"] = float(cond_wr)
                    scen_fc["empirical_cond_ev_pct"] = float(cond_ev) if cond_ev is not None else None
                    scen_fc["empirical_cond_win_rate_pct"] = float(cond_wr)
            else:
                mu = total_ev_pct
                hd = max(5.0, float(prim_meta.get("empirical_hold_days", 12.0)))
                half_w = round(min(22.0, max(6.5, 1.65 * 2.4 * math.sqrt(hd))), 1)
                scen_fc = {
                    "is_binary_inclusion": False,
                    "base_event_expected_pct": base_ev_pct,
                    "expected_excess_pct": mu,
                    "ci90_low_pct": round(mu - half_w, 1),
                    "ci90_high_pct": round(mu + half_w * 1.15, 1),
                    "win_rate_pct": float(primary.extra.get("empirical_win_rate_pct", prim_meta.get("empirical_win_rate_pct", 55.0))),
                    "interval_label": "单票90%历史概率区间(P5~P95，总期望已整合事件基线+量价ML+风控折损)",
                    "breakdown": ev_breakdown,
                }

            # #25 Buy Limit Price & morning gap-up discipline
            cur_px_eff = float(live_px_c or primary.current_price or 0.0)
            prev_c_eff = float(prev_c_c or cur_px_eff or 0.0)
            max_chase_pct = round(min(4.5, max(1.2, total_ev_pct * 0.65)), 1)
            buy_limit_px = round(prev_c_eff * (1.0 + max_chase_pct / 100.0), 2) if prev_c_eff > 0 else round(cur_px_eff * 1.02, 2)
            ccy = "HK$" if is_hk_mkt else "¥"
            gap_rule_txt = (
                f"建议最高买入限价 {ccy}{buy_limit_px:.2f}（较昨收最多高开 +{max_chase_pct:.1f}%）；"
                f"若早盘高开超过限价或{'大幅高开' if is_hk_mkt else '直接涨停'}切勿追高（每多高开1%评分下调约2分）"
                if buy_limit_px > 0
                else ""
            )

            # #40 Risk-Reward Tier Badge
            c_str = str(code)[:6]
            worst_per_val = float(prim_extra.get("empirical_worst_period_pct", prim_meta.get("empirical_worst_period_pct", -5.0)))
            wr_eff = float(scen_fc.get("win_rate_pct") or prim_meta.get("empirical_win_rate_pct", 55.0))
            is_etf_c = c_str.startswith(("51", "56", "58", "159"))
            if is_etf_c or (str(primary.index_code) == "000300" and is_official_conf and wr_eff >= 62.0 and not c_str.startswith(("688", "689", "300", "301"))):
                risk_tier_code, risk_tier_badge = "LOW_VOL_STEADY", "🛡️ 稳健高胜率"
            elif c_str.startswith(("688", "689", "300", "301")) or abs(worst_per_val) >= 9.0 or primary.strategy_id in ("u3_midsmall_multifactor", "ipo_subnew_contrarian"):
                risk_tier_code, risk_tier_badge = "HIGH_BETA_AGGRESSIVE", "⚡ 高弹性·高波动"
            else:
                risk_tier_code, risk_tier_badge = "BALANCED_CORE", "⚖️ 均衡性价比"

            div_tax_info = risk_info.get("dividend_tax")
            del_shield_info = risk_info.get("deletion_shield")

            d = primary.to_dict()
            d.update(
                {
                    "final_score": round(final_score, 2),
                    "base_quant_score": round(base_composite, 2),
                    "expected_return_pct": total_ev_pct,
                    "base_expected_return_pct": base_ev_pct,
                    "suggested_buy_limit_price": buy_limit_px,
                    "max_chase_pct": max_chase_pct,
                    "live_gap_pct": round(live_gap_pct, 2),
                    "gap_up_score_rule": gap_rule_txt,
                    "risk_tier_code": risk_tier_code,
                    "risk_tier_badge": risk_tier_badge,
                    "dividend_tax_warning": (div_tax_info or {}).get("warning_badge") or "",
                    "deletion_shield_warning": (del_shield_info or {}).get("summary") or "",
                    "realized_move_ev_delta_pct": move_ev_delta_pct,
                    "recent_10d_abs_pct": round(abs10_pct, 2),
                    "recent_10d_excess_pct": round(ex10_pct, 2),
                    "recent_2d_abs_pct": round(abs2_pct, 2),
                    "recent_2d_excess_pct": round(ex2_pct, 2),
                    "spike_2d_ev_penalty_pct": round(spike_2d_pen, 2),
                    "ann_pulse_abs_pct": round(ann_pulse_abs_pct, 2),
                    "ann_pulse_excess_pct": round(ann_pulse_ex_pct, 2),
                    "ann_pulse_ev_penalty_pct": round(ann_pulse_pen, 2),
                    "remaining_trading_days_to_exit": int(rem_tdays_exact) if rem_tdays_exact is not None else None,
                    "empirical_cond_ev_pct": cond_ev,
                    "empirical_cond_win_rate_pct": cond_wr,
                    "is_official_confirmed": is_official_conf,
                    "pv_ml_expected_delta_pct": pv_ev_delta_pct,
                    "risk_expected_delta_pct": risk_ev_delta_pct,
                    "resonance_expected_delta_pct": res_ev_delta_pct,
                    "expected_return_breakdown": ev_breakdown,
                    "resonance_bonus": round(resonance_bonus, 2),
                    "risk_penalty": round(risk_pen, 2),
                    "risk_penalties": risk_items,
                    "risk_regime": risk_info.get("regime", "general_multifactor"),
                    "fund_crowding": fund_crowd,
                    "pv_ml_adj": round(pv_ml_adj, 2),
                    "pv_ml_signal": pv_ml_info,
                    "scenario_forecast": scen_fc,
                    "contributing_strategies": unique_strats,
                    "large_cap_isolated": large_cap_isolated,
                    "isolated_excluded_strategies": excluded_satellites,
                    "strategy_scientific_score": round(prim_sci, 1),
                    "strategy_status": prim_meta.get("status", "VALIDATED"),
                    "empirical_stats": {
                        "strategy_excess_pct": prim_meta.get("empirical_excess_ret_pct", primary.expected_return_pct),
                        "win_rate_pct": primary.extra.get("empirical_win_rate_pct", prim_meta.get("empirical_win_rate_pct", 55.0)),
                        "worst_period_pct": primary.extra.get("empirical_worst_period_pct", prim_meta.get("empirical_worst_period_pct", -5.0)),
                        "t_stat": primary.extra.get("empirical_t_stat", prim_meta.get("t_stat", 0.0)),
                        "dsr_prob": prim_meta.get("dsr_prob", 0.5),
                        "sample_size": prim_meta.get("sample_size", 0),
                    },
                    "direction": direction,
                    "suggested_position_pct": pos_weight_pct,
                    "factor_scores": merged_factors,
                    "llm_semantic": sem_info,
                }
            )
            merged_rows.append(d)

        merged_rows.sort(key=lambda r: (float(r["final_score"]), float(r["expected_return_pct"])), reverse=True)
        now_utc = datetime.now(timezone.utc)
        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        held_active_codes = self._collect_active_held_codes()
        out_rows = self._slice_preserving_held(merged_rows, top_k, held_active_codes)
        if selection_mode == "active_champion" and enable_companion_strategies and merged_rows:
            try:
                snap_rows = []
                snap_candidates = self._slice_preserving_held(merged_rows, 35, held_active_codes)
                for r_idx, row in enumerate(snap_candidates, 1):
                    bd = row.get("expected_return_breakdown") or []
                    brief_parts = []
                    for item in bd[:3]:
                        dl = float(item.get("delta_pct") or 0.0)
                        lbl = str(item.get("label") or "").split("(")[0].strip()
                        det = str(item.get("detail") or "")
                        if item.get("key") == "pv_ml" and det:
                            brief_parts.append(f"量价ML{dl:+.2f}%({det[:36]})")
                        elif item.get("key") == "realized_move_odds":
                            brief_parts.append(f"涨跌赔率{dl:+.2f}%")
                        elif item.get("key") == "risk_overlay" and det:
                            brief_parts.append(f"风控{dl:+.2f}%({det[:24]})")
                        else:
                            brief_parts.append(f"{lbl}{dl:+.2f}%")
                    try:
                        univ_pos = merged_rows.index(row) + 1
                    except ValueError:
                        univ_pos = r_idx
                    snap_rows.append(
                        {
                            "code": row["code"],
                            "name": row.get("name", row["code"]),
                            "score_100": row["final_score"],
                            "expected_excess_pct": row["expected_return_pct"],
                            "price": row.get("current_price", 0.0),
                            "rank_pos": univ_pos,
                            "reason_brief": " | ".join(brief_parts),
                        }
                    )
                self.hub.record_score_snapshots("index_rebalance", snap_rows)
            except Exception:
                pass
        try:
            tr_map = self.hub.get_score_history_batch("index_rebalance", [r["code"] for r in out_rows])
            for row in out_rows:
                row["score_trend"] = tr_map.get(str(row["code"]).upper())
        except Exception:
            pass
        playbook = self._build_daily_action_playbook(merged_rows, now_utc=now_utc)
        active_panorama, demoted_strats = self._build_active_strategy_panorama(merged_rows, scorecard, t_ctx)
        return {
            "weights_info": w_bundle,
            "strategy_scorecard": list(scorecard.values()),
            "active_strategy_panorama": active_panorama,
            "demoted_inactive_strategies": demoted_strats,
            "pv_ml_champion": pv_ml_champ_meta,
            "trading_context": t_ctx,
            "daily_action_playbook": playbook,
            "is_official_confirmed": any(bool(r.get("is_official_confirmed")) for r in merged_rows),
            "selection_mode": selection_mode,
            "total_candidates": len(merged_rows),
            "recommendations": out_rows,
        }

    def _build_active_strategy_panorama(
        self,
        merged_rows: List[Dict[str, Any]],
        scorecard: Dict[str, Dict[str, Any]],
        t_ctx: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Builds user-facing 10-strategy live status panorama & untruncated per-strategy top rows."""
        action_iso = str((t_ctx or {}).get("target_action_date") or "")[:10]
        try:
            action_month = int(action_iso[5:7]) if len(action_iso) >= 7 else datetime.now(SHANGHAI_TZ).month
        except Exception:
            action_month = datetime.now(SHANGHAI_TZ).month

        rank_by_code = {str(r.get("code") or ""): i for i, r in enumerate(merged_rows, 1)}
        active_specs = [
            {
                "strategy_id": "csi_index_rebalance",
                "title_cn": "沪深300 / 中证500 半年度调仓",
                "short_pill": "沪深300/500",
                "role_cn": "6/12月黄金窗头号主仓",
                "target_tab": "tab-index-rebal",
                "filter_mode": "composer",
                "silent_note": f"当前 {action_month} 月不在沪深300/500半年度调仓潜伏或生效窗口（固定在每年5~6月、11~12月开启），自动休眠空仓。",
            },
            {
                "strategy_id": "csi1000_rebalance_flow",
                "title_cn": "中证1000 纯新进调仓",
                "short_pill": "中证1000新进",
                "role_cn": "6/12月高弹性调仓主仓",
                "target_tab": "tab-index-rebal",
                "filter_mode": "composer",
                "silent_note": f"当前 {action_month} 月暂无符合门槛的中证1000纯新进候选（已严格剔除中证500降级股与高开>6%追涨标的）。",
            },
            {
                "strategy_id": "index_weight_adjust",
                "title_cn": "沪深300/500 分散解禁靠档上调",
                "short_pill": "分散解禁靠档",
                "role_cn": "生效前 E-5~E-3 择优加配",
                "target_tab": "tab-index-rebal",
                "filter_mode": "composer",
                "silent_note": "待官方分散股东解禁靠档窗口（主要集中在季调/半年调生效前 E-5~E-3）触发后自动生成信号。",
            },
            {
                "strategy_id": "star50_chinext_rebal",
                "title_cn": "科创50 季度 / 创业板指半年调仓",
                "short_pill": "科创50/创业板指",
                "role_cn": "双创指数调样专项",
                "target_tab": "tab-index-rebal",
                "filter_mode": "composer",
                "silent_note": "科创50在3/6/9/12月季度调样、创业板指在6/12月半年度调样公告后自动推送入选买点。",
            },
            {
                "strategy_id": "hstech_weight_cap",
                "title_cn": "港股通恒生科技季检与 8% 调权",
                "short_pill": "港股通季检",
                "role_cn": "3/6/9/12月跨市场择优",
                "target_tab": "tab-index-rebal",
                "filter_mode": "composer",
                "silent_note": "仅在3/6/9/12月恒科季检窗口按公告后权重变化触发；详情可见下方「港股通指数调整雷达」。",
            },
            {
                "strategy_id": "u3_midsmall_multifactor",
                "title_cn": "全天候中小盘多因子 O6",
                "short_pill": "全天候 O6",
                "role_cn": "非大调仓期常驻复利主力",
                "target_tab": "tab-u3-o6",
                "filter_mode": "dedicated_tab",
                "silent_note": "独立全天候主力模块：每日 18:30 滚动更新 35 只高分候选与 Top-5 换仓体检，详见「全天候中小盘 O6」专页。",
            },
            {
                "strategy_id": "ipo_subnew_contrarian",
                "title_cn": "注册制新股次新·散户退潮错杀反转",
                "short_pill": "新股次新反转",
                "role_cn": "O6盲区正交卫星 (默认开启)",
                "target_tab": "tab-ipo-subnew",
                "filter_mode": "dedicated_tab",
                "silent_note": "已默认开启主页联动（单股 ≤20%、零跨策略共振加分）：实时扫描 6 个月机构配售解禁 F+0 与破发缩量买点，详见「新股次新反转」专页。",
            },
            {
                "strategy_id": "calendar_style_rotation",
                "title_cn": "法定披露日历·宽基 ETF 轮动",
                "short_pill": "日历宽基ETF",
                "role_cn": "1/2/4/12月宽基宏观底仓",
                "target_tab": "tab-index-rebal",
                "filter_mode": "composer",
                "silent_note": "仅在 1/4/12 月配置沪深300ETF(510300)、2 月配置中证1000ETF(512100)，其余月份主动空仓让位。",
            },
            {
                "strategy_id": "dividend_fcf_quality",
                "title_cn": "沪深300+500 红利自由现金流低波",
                "short_pill": "红利现金流",
                "role_cn": "长周期防御底仓与质量辅助",
                "target_tab": "tab-index-rebal",
                "filter_mode": "composer",
                "silent_note": "常年以低波高分红自由现金流池对长周期大盘做防御筛选，并与核心仓做质量校验。",
            },
            {
                "strategy_id": "pead_earnings_drift",
                "title_cn": "财报超预期跳空漂移 (PEAD)",
                "short_pill": "财报超预期",
                "role_cn": "1/4/8/10月财报季共振辅助",
                "target_tab": "tab-index-rebal",
                "filter_mode": "composer",
                "silent_note": (
                    "当前处于 12 月财报空窗期（三季报已于 10 月底收官），将在 1 月年报预告及 4/8/10 月季报披露期自动唤醒。"
                    if action_month in (3, 5, 6, 9, 11, 12)
                    else "当前财报季暂无同时满足净利同比≥40%、营收≥15%且公告跳空+1.5%~+8.5%的标的。"
                ),
            },
        ]

        panorama: List[Dict[str, Any]] = []
        for spec in active_specs:
            sid = spec["strategy_id"]
            sc_meta = scorecard.get(sid) or {}
            sci = round(float(sc_meta.get("scientific_score", 0.0)), 1)
            if spec["filter_mode"] == "dedicated_tab":
                panorama.append(
                    {
                        "strategy_id": sid,
                        "title_cn": spec["title_cn"],
                        "short_pill": spec["short_pill"],
                        "role_cn": spec["role_cn"],
                        "target_tab": spec["target_tab"],
                        "filter_mode": spec["filter_mode"],
                        "scientific_score": sci,
                        "status": str(sc_meta.get("status") or "VALIDATED"),
                        "total_count": None,
                        "buy_count": None,
                        "top_score": None,
                        "min_overall_rank": None,
                        "window_note_cn": spec["silent_note"],
                        "top_rows": [],
                    }
                )
                continue

            matched = [
                r
                for r in merged_rows
                if str(r.get("strategy_id") or "") == sid
                or sid in (r.get("contributing_strategies") or [])
            ]
            matched.sort(
                key=lambda r: (
                    1 if str(r.get("strategy_id") or "") == sid else 0,
                    float(r.get("final_score", 0.0)),
                    float(r.get("expected_return_pct", 0.0)),
                ),
                reverse=True,
            )
            buy_cnt = sum(1 for r in matched if "BUY" in str(r.get("direction", "")))
            top_sc = round(float(matched[0].get("final_score", 0.0)), 2) if matched else None
            ranks = [rank_by_code.get(str(r.get("code") or ""), 9999) for r in matched]
            best_rank = min(ranks) if ranks else None

            if matched:
                if best_rank is not None and best_rank > 24:
                    note_cn = (
                        f"今日已有 {len(matched)} 只候选（建议买入 {buy_cnt} 只，最高 {top_sc:.1f} 分），"
                        f"在综合总榜起排 #{best_rank} 位，之前因前 24 名被更高分调仓股占满而未露出；点击筛选即可完整查看。"
                    )
                else:
                    note_cn = (
                        f"今日处于活跃窗口：生成 {len(matched)} 只候选（建议买入 {buy_cnt} 只，最高 {top_sc:.1f} 分，"
                        f"综合榜起排 #{best_rank or '-'} 位）。"
                    )
            else:
                note_cn = spec["silent_note"]

            panorama.append(
                {
                    "strategy_id": sid,
                    "title_cn": spec["title_cn"],
                    "short_pill": spec["short_pill"],
                    "role_cn": spec["role_cn"],
                    "target_tab": spec["target_tab"],
                    "filter_mode": spec["filter_mode"],
                    "scientific_score": sci,
                    "status": str(sc_meta.get("status") or "VALIDATED"),
                    "total_count": len(matched),
                    "buy_count": buy_cnt,
                    "top_score": top_sc,
                    "min_overall_rank": best_rank,
                    "window_note_cn": note_cn,
                    "top_rows": [dict(r) for r in matched[:12]],
                }
            )

        demoted_specs = [
            ("chip_concentration", "股东户数骤降·筹码集中事件"),
            ("cross_sectional_momentum", "低换手低波·稳健趋势多因子"),
            ("share_buyback_event", "上市公司主动回购与注销事件"),
            ("pv_rebalance_ml", "调仓量价微观结构 ML 滚动叠加"),
        ]
        demoted_list: List[Dict[str, Any]] = []
        for sid, title_cn in demoted_specs:
            sc_meta = scorecard.get(sid) or {}
            demoted_list.append(
                {
                    "strategy_id": sid,
                    "title_cn": title_cn,
                    "scientific_score": round(float(sc_meta.get("scientific_score", 0.0)), 1),
                    "status": str(sc_meta.get("status") or "WEAK_DEMOTED"),
                    "reason_cn": "样本外显著性不足或未通过多重检验/全样本回测门槛，系统已自动冻结为「仅观察(WATCH)」，绝不生成实盘买入指令。",
                }
            )
        return panorama, demoted_list

    def _build_daily_action_playbook(
        self,
        merged_rows: List[Dict[str, Any]],
        today_iso: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Generates a dead-simple, trading-calendar-aware action card:
          - Before 15:00 BJ on an open trading day -> displays TODAY's actionable instructions.
          - After 15:00 BJ close OR on weekends / China statutory holidays -> automatically rolls
            over to the NEXT open A-share trading day (`target_action_date`), advancing stage
            transitions (e.g. post-announcement snipe, harvest window) cleanly at market close!
          - Uses the official SSE/SZSE holiday calendar for E-5, E-3, E-2, ANN+1, and trading-day
            countdowns, plus injects imminent cross-index weight-adjustment alerts (A-share & HK Connect).
        """
        from carbon_quant.universes import get_index_registry

        if now_utc is not None or today_iso is None:
            t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        else:
            # Explicit date override (primarily for deterministic back-check / tests): anchor at 10:00 BJ of that date
            d_over = datetime.strptime(today_iso[:10], "%Y-%m-%d").replace(hour=10, minute=0, tzinfo=SHANGHAI_TZ)
            t_ctx = self.hub.resolve_action_trading_context(now_utc=d_over.astimezone(timezone.utc))

        action_iso = str(t_ctx["target_action_date"])
        action_wk = str(t_ctx["target_weekday_cn"])
        scope_label = str(t_ctx["action_scope_label"])  # "今日" or "下个交易日"
        is_next_preview = bool(t_ctx["is_next_trading_day_preview"])

        cyc = get_index_registry().get_active_or_next_cycle(action_iso)
        cid = str(cyc.get("cycle_id", ""))
        ann_str = str(cyc.get("announce_date") or action_iso)[:10]
        e0_str = str(cyc.get("rebalance_close_date") or action_iso)[:10]
        eff_str = str(cyc.get("effective_date") or action_iso)[:10]

        # Exact official trading-calendar offsets (immune to Dragon Boat / National Day / Spring Festival shifts!)
        ann_next_str = self.hub.get_next_trading_day(ann_str, include_self=False)
        ann_next_2_str = self.hub.shift_trading_days(ann_next_str, 1)
        e5_str = self.hub.shift_trading_days(e0_str, -5)
        e3_str = self.hub.shift_trading_days(e0_str, -3)
        e2_str = self.hub.shift_trading_days(e0_str, -2)

        tdays_to_ann = self.hub.count_trading_days_between(action_iso, ann_str)
        tdays_to_e0 = self.hub.count_trading_days_between(action_iso, e0_str)

        # Dynamically bucket live top picks so user sees concrete names & codes without hardcoded tickers!
        def _fmt_pick(r: Dict[str, Any]) -> str:
            is_off = bool((r.get("extra") or {}).get("is_official_announced")) or float(r.get("inclusion_prob") or 0) >= 0.999
            prob_tag = "官方已确认100%" if is_off else f"概率{r['inclusion_prob']*100:.0f}%"
            return f"{r['code']} {r['name']}(期望{r['expected_return_pct']:+.2f}%, {prob_tag})"

        main_picks = [
            r for r in merged_rows
            if r.get("strategy_id") == "csi_index_rebalance"
            and r.get("index_code") == "000300"
            and r.get("consensus_tier") not in ("VACUUM_240_SLOT", "CROWDED_WATCH")
            and "BUY" in str(r.get("direction", ""))
        ][:4]
        front_vac = [
            r for r in merged_rows
            if r.get("consensus_tier") == "VACUUM_240_SLOT"
            and float(r.get("inclusion_prob", 0)) >= 0.65
            and "BUY" in str(r.get("direction", ""))
        ][:2]
        tail_vac = [
            r for r in merged_rows
            if r.get("consensus_tier") == "VACUUM_240_SLOT"
            and float(r.get("inclusion_prob", 0)) < 0.65
        ][:3]
        crowded_avoid = [
            r for r in merged_rows if r.get("consensus_tier") == "CROWDED_WATCH"
        ][:2]
        weight_picks = [
            r for r in merged_rows if r.get("strategy_id") == "index_weight_adjust"
        ][:2]

        main_txt = "、".join(_fmt_pick(r) for r in main_picks) or "关注下方排名前3~4只沪深300场外直入股"
        low_adv_pick = next((r for r in main_picks if float(r.get("adv20_yi", 99.0)) < 4.5), None)
        liq_note = (
            f"单票建议 15%~20%，如 {low_adv_pick['name']} 日均成交 {low_adv_pick['adv20_yi']:.1f}亿，拆2天挂限价单买"
            if low_adv_pick
            else "单票建议 15%~20%，分2天挂限价单控制冲击滑点"
        )
        main_names_short = "/".join(r["name"] for r in main_picks[:3]) or "已入选主力股"
        fvac_txt = "、".join(_fmt_pick(r) for r in front_vac) or "暂无前排240真空标的"
        tvac_txt = "、".join(f"{r['code']} {r['name']}(概率{r['inclusion_prob']*100:.0f}%)" for r in tail_vac) or "无"
        crowd_txt = "、".join(
            f"{r['code']} {r['name']}(近20日涨{(r.get('extra') or {}).get('pre_runup_20d_pct', 0):+.1f}%)"
            for r in crowded_avoid
        )
        wt_txt = "、".join(f"{r['code']} {r['name']}(冲击{r['flow_impact_days']:.1f}天)" for r in weight_picks) or "分散解禁靠档标的"

        if action_iso <= ann_str:
            stage_idx = 1
            stage_code = "PHASE_1_PRE_ANNOUNCE_AMBUSH"
            if action_iso == ann_str:
                headline = f"阶段①收官：官方公告日 ({ann_str}) 尾盘前完成主仓就位，静待盘后发榜"
            else:
                headline = f"阶段①：公告前潜伏建主仓（距 {ann_str} 官方公告还有 {tdays_to_ann} 个交易日）"
            badge_color = "#38bdf8"
            do_today = [
                f"【主仓 60%~70% 分2~3天限价买】分散买入前 3~4 只高期望 300 主力：{main_txt}（{liq_note}）。",
                f"【前排240真空配 10% 小仓】可小仓位配 {fvac_txt}，吃公告日 +1.01% 意外跳空。",
                f"【留 20%~30% 现金别满仓】留作弹药，等 {ann_str} 盘后官方名单落地后，于 {ann_next_str} 开盘零误判出击。",
            ]
            dont_today = [
                f"不要提前赌后排 240 真空（{tvac_txt}），落选风险 >35%，等 {ann_str} 盘后官宣上榜后再买也不迟。",
                (f"不要追高已过热观望股（{crowd_txt}）。" if crowd_txt else "不要追高单日放量暴涨股。"),
                "不要设固定价格止损（17期实证 -6.5% 止损每期反而多亏 -1.12%），盘中正常波动拿稳即可。",
            ]
            next_trigger = f"下个关键日：{ann_str} 15:00 收盘后本卡片自动切入『阶段② ({ann_next_str}) 官宣零误判狙击指令』。"
        elif action_iso <= ann_next_2_str:
            stage_idx = 2
            stage_code = "PHASE_2_ANNOUNCE_SNIPE"
            headline = f"阶段②：官方名单已锁定·按剩余赔率精选与加仓（距 {e0_str} 调仓日还有 {tdays_to_e0} 个交易日）"
            badge_color = "#34d399"
            top_official = [
                r for r in merged_rows
                if r.get("strategy_id") in ("csi_index_rebalance", "csi1000_rebalance_flow")
                and "BUY" in str(r.get("direction", ""))
                and float(r.get("risk_penalty") or 0.0) < 4.0
            ][:4]
            top_off_txt = "、".join(f"{r['code']} {r['name']}(评分{float(r.get('final_score') or 0):.1f})" for r in top_official) or main_names_short
            do_today = [
                f"【中证官方名单已锁定 · 无需再猜概率】已入选持仓继续拿稳，若落选则开盘无条件卖出止错。",
                f"【聚焦最推荐的前 4 只（不刻意避开已持仓）】按实时剩余赔率与买盘冲击精选：{top_off_txt}；可用现金优先配置或加仓最推荐标的。",
            ]
            dont_today = [
                f"不要频繁换股追高近10日已大幅拉升、剩余赔率变低的标的；拿稳优质入选股至 {e2_str}~{e0_str} 分批兑现。",
            ]
            next_trigger = f"下个关键日：{e5_str} 进入『阶段③ 靠档加餐窗』，{e2_str}~{e0_str} 进入统一收割窗。"
        elif action_iso < e2_str:
            stage_idx = 3
            stage_code = "PHASE_3_HOLD_AND_WEIGHT_UP"
            headline = f"阶段③：主仓持有 + 分散解禁靠档加餐窗（距 {e0_str} 收割日还有 {tdays_to_e0} 个交易日）"
            badge_color = "#fbbf24"
            do_today = [
                "【调仓主力与真空股】全部继续持有，等待 E-3~E-1（提前调仓加速段）拉升；若单票单日放量脉冲大涨可先锁半仓。",
                f"【靠档加餐窗 {e5_str}~{e3_str}】若有闲置或止盈回笼资金，可切入分散解禁靠档标的：{wt_txt}（只拿3~5交易日，{e0_str[5:]} 收盘前一起卖）。",
            ]
            dont_today = [
                "不要临近生效日追高已经拉飞的成分股；不做固定价格止损。",
            ]
            next_trigger = f"下个关键日：{e2_str} ~ {e0_str} (E-2~E-0) 本卡片将自动提示『阶段④ 分批全清收割』。"
        elif action_iso <= e0_str:
            stage_idx = 4
            stage_code = "PHASE_4_HARVEST_EXIT"
            if action_iso == e0_str:
                headline = f"阶段④终章：今日为被动调仓日 E-0 ({e0_str})，务必 15:00 收盘前全部清仓！"
            else:
                headline = f"阶段④：统一收割兑现窗（E-2 ~ E-0，距最后卖出截止 {e0_str} 剩 {tdays_to_e0} 交易日）"
            badge_color = "#f97316"
            do_today = [
                f"【逢高分批全清】17期逐日实证显示提前拉升集中在 E-3~E-1、E-0 当天反而平淡，建议在 {e2_str}~{e0_str} 逢高分 2~3 笔全部卖出！",
                f"【⚠️ 240 真空红线】所有 240 真空股必须在 {e0_str} 15:00 前清完（生效后 3 天平均暴跌 -1.90%）。",
            ]
            dont_today = [
                f"严禁心存侥幸持有过 {e0_str} 收盘进入下周（生效后 E+2~E+3 连续回吐）。",
            ]
            next_trigger = f"{e0_str} 15:00 收盘后调仓战役收官，{eff_str} 正式生效。"
        else:
            stage_idx = 5
            stage_code = "PHASE_5_POST_EFFECTIVE_REST"
            headline = f"阶段⑤：本期已生效（{eff_str}），严禁追高·空仓休整"
            badge_color = "#94a3b8"
            do_today = [
                "【调仓事件结束】若手里仍有残留调仓股请立即清仓；可转向常年有效策略（如 12月/1月大盘300 ↔ 2月中证1000 日历风格轮动）。",
            ]
            dont_today = ["严禁在生效后追涨已调入成分股（实证显著均值回归）。"]
            next_trigger = "等待下一半年度调仓窗口自动唤醒（可同步盯下方『A股+港股通跨指数调权雷达』的季度调权机会）。"

        # Inject concise imminent cross-index alerts (HSTECH/HSI/HSCEI, MSCI, 科创50, 创业板指, 港股通科技等)
        cross_index_alerts: List[str] = []
        try:
            from carbon_quant.monitor.index_weight_monitor import get_index_weight_monitor

            cross_index_alerts = get_index_weight_monitor().get_imminent_playbook_alerts(
                now_utc=now_utc if now_utc is not None else None,
                max_tdays=12,
            )
        except Exception:
            cross_index_alerts = []

        return {
            "as_of_date": action_iso,
            "target_action_date": action_iso,
            "target_weekday_cn": action_wk,
            "calendar_date": t_ctx["calendar_date"],
            "is_next_trading_day_preview": is_next_preview,
            "action_scope_label": scope_label,
            "trading_context": t_ctx,
            "cycle_id": cid,
            "stage_idx": stage_idx,
            "stage_code": stage_code,
            "headline": headline,
            "badge_color": badge_color,
            "key_dates": {
                "announce_date": ann_str,
                "announce_next_open": ann_next_str,
                "weight_up_start": e5_str,
                "weight_up_end": e3_str,
                "harvest_start": e2_str,
                "rebalance_close_date": e0_str,
                "effective_date": eff_str,
            },
            "timeline": [
                {"step": 1, "label": f"① 潜伏主仓 (至{ann_str[5:]})", "active": stage_idx == 1, "done": stage_idx > 1},
                {"step": 2, "label": f"② 官宣狙击 ({ann_next_str[5:]})", "active": stage_idx == 2, "done": stage_idx > 2},
                {"step": 3, "label": f"③ 靠档加餐 ({e5_str[5:]}起)", "active": stage_idx == 3, "done": stage_idx > 3},
                {"step": 4, "label": f"④ 统一全清 ({e2_str[5:]}~{e0_str[5:]})", "active": stage_idx == 4, "done": stage_idx > 4},
            ],
            "do_today": do_today,
            "dont_today": dont_today,
            "cross_index_alerts": cross_index_alerts,
            "next_trigger": next_trigger,
            "cost_note": "交易费率已按实盘校准：万1佣金(双边0.02%) + 千0.5卖印花税(0.05%) + 过户费(0.002%) = 双边显性仅 0.072%（百万元来回约720元）；回测另加轻滑点按0.15%~0.22%保守扣费。",
        }

    def _get_rec_key_lock(self, key: str) -> threading.Lock:
        with self._rec_lock_guard:
            lk = self._rec_key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._rec_key_locks[key] = lk
            return lk

    def _evaluate_rec_cache_entry(
        self,
        cached: Optional[Dict[str, Any]],
        cur_vid: str,
        now_utc: datetime,
        live_t_ctx: Dict[str, Any],
    ) -> Tuple[bool, bool, float]:
        if not cached or not isinstance(cached.get("payload"), dict):
            return False, True, 99999.0
        payload = cached["payload"]
        recs_raw = payload.get("recommendations") or []
        if not recs_raw:
            return False, True, 99999.0
        gen_iso = str(cached.get("generated_at", ""))
        try:
            age_sec = max(0.0, (now_utc - datetime.fromisoformat(gen_iso)).total_seconds())
        except Exception:
            age_sec = 99999.0
        cached_td = str(((payload.get("trading_context") or {}).get("target_action_date")) or "")[:10]
        cached_vid = str(cached.get("weights_version_id") or "")
        try:
            cyc_c = self.rebalance_strat.registry.get_active_or_next_cycle(live_t_ctx["target_action_date"])
            cur_off_cnt = len(self.hub.get_official_rebalance_events(str(cyc_c.get("cycle_id") or "")))
        except Exception:
            cur_off_cnt = -1
        cached_off_cnt = int(payload.get("official_events_count", -1))
        is_live = live_t_ctx.get("market_session") in ("TRADING_AM", "LUNCH_BREAK", "TRADING_PM")
        age_stale = (age_sec > 14400.0) if is_live else False
        cache_stale = (
            age_stale
            or (bool(cached_td) and cached_td != str(live_t_ctx["target_action_date"])[:10])
            or (bool(cur_vid) and bool(cached_vid) and cached_vid != cur_vid)
            or (cur_off_cnt >= 0 and cached_off_cnt >= 0 and cur_off_cnt != cached_off_cnt)
        )
        return True, cache_stale, age_sec

    def _hydrate_cached_payload(
        self,
        cached: Dict[str, Any],
        top_k: int,
        live_t_ctx: Dict[str, Any],
        cur_vid: str,
        now_utc: datetime,
        age_sec: float,
        stale_revalidating: bool = False,
    ) -> Dict[str, Any]:
        payload = dict(cached["payload"])
        all_cached_recs = list(payload.get("recommendations") or [])
        held_active_codes = self._collect_active_held_codes()
        recs = self._slice_preserving_held(all_cached_recs, top_k, held_active_codes)
        try:
            tr_map = self.hub.get_score_history_batch("index_rebalance", [r["code"] for r in recs])
            for row in recs:
                if str(row["code"]).upper() in tr_map:
                    row["score_trend"] = tr_map[str(row["code"]).upper()]
        except Exception:
            pass
        payload["recommendations"] = recs
        payload["is_official_confirmed"] = any(
            bool(r.get("is_official_confirmed")) or bool((r.get("extra") or {}).get("is_official_announced"))
            for r in all_cached_recs
        )
        # Always attach latest lightweight strategy scorecard + LIVE trading_context & daily playbook
        # so the action card flips IMMEDIATELY at 15:00 BJ close or on holidays without cache staleness!
        scorecard_dict = self.get_strategy_scorecard()
        payload["strategy_scorecard"] = list(scorecard_dict.values())
        payload["trading_context"] = live_t_ctx
        payload["daily_action_playbook"] = self._build_daily_action_playbook(all_cached_recs, now_utc=now_utc)
        if not payload.get("active_strategy_panorama"):
            pan, dem = self._build_active_strategy_panorama(all_cached_recs, scorecard_dict, live_t_ctx)
            payload["active_strategy_panorama"] = pan
            payload["demoted_inactive_strategies"] = dem
        gen_iso = str(cached.get("generated_at", ""))
        gen_bj = ""
        if gen_iso:
            try:
                gen_bj = datetime.fromisoformat(gen_iso).astimezone(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                gen_bj = gen_iso[:19]
        payload["cache_meta"] = {
            "cache_hit": True,
            "stale_revalidating": stale_revalidating,
            "cache_key": cached["cache_key"],
            "generated_at": gen_iso,
            "generated_at_bj": gen_bj,
            "age_sec": round(age_sec, 1),
            "trigger_reason": cached.get("trigger_reason", "background_cache"),
            "market_session": live_t_ctx["market_session"],
            "weights_version_id": cached.get("weights_version_id", ""),
            "weights_synced": cached.get("weights_version_id") == cur_vid,
            "compute_ms": cached.get("compute_ms", 0.0),
            "policy": "交易日统一在 10:30 / 11:35 / 14:30 / 15:15 / 16:20 关键节点刷新，节假日零轮询，支持随时手动点「立即重算」",
        }
        return payload

    def get_recommendations_cached(
        self,
        selection_mode: str = "active_champion",
        enable_companion_strategies: bool = True,
        enable_llm_semantic_top_n: int = 0,
        top_k: int = 28,
        target_indices: Tuple[str, ...] = ("000300", "000905"),
        force_refresh: bool = False,
        trigger_reason: str = "on_demand_cache_miss",
        enable_optional_ipo: bool = False,
    ) -> Dict[str, Any]:
        """
        Cache-First Instant Read Architecture with Stale-While-Revalidate (SWR):
          - Normal web visits (`force_refresh=False`, `llm_top_n=0`) read directly from SQLite
            `recommendation_cache` in <20ms with ZERO blocking computation!
          - During closed market sessions, healthy cached recommendations never expire solely on wall-clock age.
          - When a cached entry is usable but stale (e.g. session rollover or weights update), SWR returns
            the cached payload immediately while a single background thread refreshes it.
        """
        eff_indices = canonicalize_rebalance_indices(target_indices, enable_companion_strategies)
        indices_key = ",".join(eff_indices)
        cur_w = self.get_active_weights()
        cur_vid = str(cur_w.get("version_id", ""))
        now_utc = datetime.now(timezone.utc)
        rec_lock_key = f"{selection_mode}|{indices_key}|{1 if enable_companion_strategies else 0}"

        if enable_optional_ipo:
            return self.build_recommendations(
                selection_mode=selection_mode,
                enable_companion_strategies=enable_companion_strategies,
                enable_llm_semantic_top_n=enable_llm_semantic_top_n,
                top_k=top_k,
                target_indices=eff_indices,
                enable_optional_ipo=True,
            )

        if not force_refresh and enable_llm_semantic_top_n == 0:
            cached = self.hub.get_recommendation_cache(selection_mode, indices_key, enable_companion_strategies, top_k)
            used_smaller_topk_fallback = False
            if cached is None and top_k > 1:
                cached = self.hub.get_recommendation_cache(selection_mode, indices_key, enable_companion_strategies, 1)
                used_smaller_topk_fallback = cached is not None
            live_t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
            usable, cache_stale, age_sec = self._evaluate_rec_cache_entry(cached, cur_vid, now_utc, live_t_ctx)
            if used_smaller_topk_fallback:
                cache_stale = True
            if usable and cached is not None:
                if cache_stale:
                    should_spawn = False
                    with self._rec_lock_guard:
                        if rec_lock_key not in self._rec_revalidating:
                            self._rec_revalidating.add(rec_lock_key)
                            should_spawn = True
                    if should_spawn:
                        def _bg_swr() -> None:
                            try:
                                self.get_recommendations_cached(
                                    selection_mode=selection_mode,
                                    enable_companion_strategies=enable_companion_strategies,
                                    enable_llm_semantic_top_n=0,
                                    top_k=max(top_k, 40),
                                    target_indices=eff_indices,
                                    force_refresh=True,
                                    trigger_reason="swr_background_refresh",
                                )
                            except Exception:
                                pass
                            finally:
                                with self._rec_lock_guard:
                                    self._rec_revalidating.discard(rec_lock_key)
                        threading.Thread(target=_bg_swr, daemon=True, name=f"rec-swr-{selection_mode}").start()
                return self._hydrate_cached_payload(
                    cached,
                    top_k=top_k,
                    live_t_ctx=live_t_ctx,
                    cur_vid=cur_vid,
                    now_utc=now_utc,
                    age_sec=age_sec,
                    stale_revalidating=cache_stale,
                )

        def _compute_and_store() -> Dict[str, Any]:
            if not force_refresh and enable_llm_semantic_top_n == 0:
                cached2 = self.hub.get_recommendation_cache(selection_mode, indices_key, enable_companion_strategies, top_k)
                live_t_ctx2 = self.hub.resolve_action_trading_context(now_utc=datetime.now(timezone.utc))
                usable2, stale2, age2 = self._evaluate_rec_cache_entry(cached2, cur_vid, datetime.now(timezone.utc), live_t_ctx2)
                if usable2 and not stale2 and cached2 is not None:
                    return self._hydrate_cached_payload(
                        cached2,
                        top_k=top_k,
                        live_t_ctx=live_t_ctx2,
                        cur_vid=cur_vid,
                        now_utc=datetime.now(timezone.utc),
                        age_sec=age2,
                        stale_revalidating=False,
                    )

            t0 = time.perf_counter()
            store_k = max(top_k, 40)
            res = self.build_recommendations(
                selection_mode=selection_mode,
                enable_companion_strategies=enable_companion_strategies,
                enable_llm_semantic_top_n=enable_llm_semantic_top_n,
                top_k=store_k if enable_llm_semantic_top_n == 0 else top_k,
                target_indices=eff_indices,
            )
            comp_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            sess = get_shanghai_market_session(now_utc)
            res_vid = str((res.get("weights_info") or {}).get("version_id", cur_vid))
            try:
                t_ctx_save = self.hub.resolve_action_trading_context(now_utc=now_utc)["target_action_date"]
                cyc_s = self.rebalance_strat.registry.get_active_or_next_cycle(t_ctx_save)
                res["official_events_count"] = len(self.hub.get_official_rebalance_events(str(cyc_s.get("cycle_id") or "")))
            except Exception:
                res["official_events_count"] = 0

            cache_preserved_last_good = False
            if enable_llm_semantic_top_n == 0:
                recs_all = list(res.get("recommendations") or [])
                scores_finite = all(math.isfinite(float(x.get("final_score", 0.0))) for x in recs_all)
                existing_good = self.hub.get_recommendation_cache(selection_mode, indices_key, enable_companion_strategies, top_k)
                min_healthy_rows = 5 if existing_good is not None else 1
                # Guard 4: Zero-Poisoning Cache Guard — NEVER overwrite a healthy cache with an empty/degraded result!
                if len(recs_all) >= min_healthy_rows and scores_finite:
                    meta_saved = self.hub.upsert_recommendation_cache(
                        selection_mode=selection_mode,
                        indices_key=indices_key,
                        enable_companion=enable_companion_strategies,
                        top_k=store_k,
                        weights_version_id=res_vid,
                        trigger_reason="manual_force_refresh" if force_refresh else trigger_reason,
                        market_session=sess,
                        compute_ms=comp_ms,
                        payload=res,
                    )
                    gen_iso = meta_saved["generated_at"]
                elif existing_good and isinstance(existing_good.get("payload"), dict):
                    # Preserve previous healthy cache snapshot on transient upstream data hiccup!
                    cache_preserved_last_good = True
                    res = dict(existing_good["payload"])
                    gen_iso = str(existing_good.get("generated_at", datetime.now(timezone.utc).isoformat()))
                else:
                    gen_iso = datetime.now(timezone.utc).isoformat()
            else:
                gen_iso = datetime.now(timezone.utc).isoformat()

            held_active_codes = self._collect_active_held_codes()
            res["recommendations"] = self._slice_preserving_held(
                list(res.get("recommendations") or []),
                top_k,
                held_active_codes,
            )
            res["cache_meta"] = {
                "cache_hit": cache_preserved_last_good,
                "cache_guard_preserved_last_good": cache_preserved_last_good,
                "cache_key": self.hub.make_recommendation_cache_key(selection_mode, indices_key, enable_companion_strategies, store_k),
                "generated_at": gen_iso,
                "generated_at_bj": datetime.fromisoformat(gen_iso).astimezone(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                "age_sec": 0.0,
                "trigger_reason": "manual_force_refresh" if force_refresh else trigger_reason,
                "market_session": sess,
                "weights_version_id": res_vid,
                "weights_synced": True,
                "compute_ms": comp_ms,
                "policy": "交易日统一在 10:30 / 11:35 / 14:30 / 15:15 / 16:20 关键节点自动刷新，支持随时手动重算，网页毫秒级直读缓存",
            }
            return res

        if enable_llm_semantic_top_n == 0:
            with self._get_rec_key_lock(rec_lock_key):
                return _compute_and_store()
        return _compute_and_store()

    def refresh_recommendation_cache_matrix(
        self,
        trigger_reason: str = "scheduled_background",
        profiles: Optional[Tuple[Tuple[str, Tuple[str, ...], bool, int], ...]] = None,
    ) -> Dict[str, Any]:
        """Rebuilds & persists all default pre-computed recommendation views in background."""
        use_profiles = profiles or DEFAULT_PRECOMPUTED_CACHE_PROFILES
        summary = []
        t_all = time.perf_counter()
        for mode, idxs, comp, tk in use_profiles:
            res = self.get_recommendations_cached(
                selection_mode=mode,
                enable_companion_strategies=comp,
                enable_llm_semantic_top_n=0,
                top_k=tk,
                target_indices=idxs,
                force_refresh=True,
                trigger_reason=trigger_reason,
            )
            # Only update trigger_reason when cache actually refreshed (not preserved-last-good fallback!)
            cm = res.get("cache_meta") or {}
            if not cm.get("cache_guard_preserved_last_good") and len(res.get("recommendations") or []) >= 1:
                self.hub.upsert_recommendation_cache(
                    selection_mode=mode,
                    indices_key=",".join(idxs),
                    enable_companion=comp,
                    top_k=tk,
                    weights_version_id=str(cm.get("weights_version_id", "")),
                    trigger_reason=trigger_reason,
                    market_session=str(cm.get("market_session", get_shanghai_market_session())),
                    compute_ms=float(cm.get("compute_ms", 0.0)),
                    payload={k: v for k, v in res.items() if k != "cache_meta"},
                )
            summary.append(
                {
                    "mode": mode,
                    "indices": ",".join(idxs),
                    "candidates": res.get("total_candidates", 0),
                    "compute_ms": cm.get("compute_ms", 0.0),
                }
            )
        return {
            "status": "OK",
            "trigger_reason": trigger_reason,
            "market_session": get_shanghai_market_session(),
            "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
            "refreshed": summary,
        }


_COMPOSER_SINGLETON: Optional[MultiStrategyComposer] = None


def get_composer() -> MultiStrategyComposer:
    global _COMPOSER_SINGLETON
    if _COMPOSER_SINGLETON is None:
        _COMPOSER_SINGLETON = MultiStrategyComposer()
    return _COMPOSER_SINGLETON
