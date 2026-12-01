from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from carbon_quant.backtest.engine import IndexRebalanceBacktestEngine
from carbon_quant.backtest.multi_strategy import MultiStrategyBacktester
from carbon_quant.config import AppSettings, get_settings
from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.scoring.composer import DEFAULT_STRATEGY_SCORECARD, get_composer

ACTIVE_ENGINE_VERSION = "v2"
MIN_TASKS_FOR_AUTO_APPROVAL = 5

STRATEGY_DISPLAY_NAMES: Dict[str, str] = {
    "csi_index_rebalance": "沪深300/中证500指数调仓与被动资金流策略",
    "index_weight_adjust": "指数分散解禁靠档权重上调策略 (CSI300/500)",
    "csi1000_rebalance_flow": "中证1000纯新进调仓被动资金流策略 (剔除500降级)",
    "calendar_style_rotation": "A股法定披露日历·大小盘ETF风格轮动 (510300↔512100)",
    "dividend_fcf_quality": "红利自由现金流·低波价值质量多因子策略 (CSI800排雷)",
    "hstech_weight_cap": "恒生科技季度8%上限调权策略 (港股通·一年4期)",
    "chip_concentration": "股东户数骤降·筹码集中事件策略",
    "pead_earnings_drift": "财报超预期·盈余惯性漂移策略 (PEAD)",
    "cross_sectional_momentum": "低换手低波·稳健趋势多因子策略 (CSI800)",
    "pv_rebalance_ml": "调仓量价微观结构 ML 滚动叠加模型 (22特征非线性寻优)",
    "pv_market_ml": "全市场量价微观结构 ML 滚动多因子策略 (CSI800 10年OOS)",
    "share_buyback_event": "上市公司主动回购与注销事件策略 (辅助)",
}

EXPLORED_STRATEGIES: Tuple[str, ...] = (
    "csi_index_rebalance",
    "index_weight_adjust",
    "csi1000_rebalance_flow",
    "calendar_style_rotation",
    "dividend_fcf_quality",
    "hstech_weight_cap",
    "chip_concentration",
    "pead_earnings_drift",
    "cross_sectional_momentum",
    "pv_rebalance_ml",
    "pv_market_ml",
)


class ComputeExplorerEngine:
    """
    Multi-Strategy Parallel Continuous Compute Exploration & Scientific Scoring Engine (v2).
    - Explores ALL 5 empirically testable strategy families across comprehensive parameter grids:
        1. `csi_index_rebalance` (Exact A-share CSI 300/500 rebalance windows, universes, prob bands, factor simplexes)
        2. `index_weight_adjust` (CSIndex dispersed-unlock free-float tier-up timing, holder dispersion, index scope)
        3. `chip_concentration` (Shareholder count drop threshold, uncrowded filter, holding period, lag)
        4. `pead_earnings_drift` (Profit/revenue YoY thresholds, opening surprise gap band, holding period)
        5. `cross_sectional_momentum` (Low-turnover + Low-volatility + Quality-trend weight simplex & rebalance period)
    - Supports multi-process parallel execution (`claim_pending_batch` + `save_task_result`) to maximize
      server CPU utilization (e.g., 3 workers on 4 vCPUs, reserving 1 vCPU for foreground Web/API).
    - Computes plateau-verified Scientific Strategy Scores (0-100) for every strategy and automatically
      merges validated strategy scores & normalized weights into `strategy_scores` & `model_weights`!
    """

    def __init__(self, settings: Optional[AppSettings] = None, hub: Optional[DataHub] = None) -> None:
        self.settings = settings or get_settings()
        self.hub = hub or get_data_hub()
        self.bt_engine = IndexRebalanceBacktestEngine(self.settings, self.hub)
        self.multi_bt = MultiStrategyBacktester(self.settings, self.hub)
        self._daemon_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running_lock = threading.Lock()

    @staticmethod
    def compute_scientific_score(metrics: Dict[str, Any], plateau_bonus: float = 0.0) -> float:
        if "scientific_score" in metrics and metrics["scientific_score"] is not None:
            return round(max(5.0, min(98.0, float(metrics["scientific_score"]) + plateau_bonus)), 2)
        ex_roce = float(metrics.get("excess_capital_annualized_pct", 0.0))
        ir = float(metrics.get("information_ratio", 0.0))
        win_cyc = float(metrics.get("oos_cycle_win_rate", metrics.get("oos_win_rate_pct", 50.0))) / 100.0
        dsr = float(metrics.get("deflated_sharpe_prob", 0.5))
        max_ex_dd = abs(min(0.0, float(metrics.get("max_excess_drawdown_pct", 0.0))))
        roce_term = max(-15.0, min(25.0, 12.0 * math.copysign(math.log1p(abs(ex_roce) / 12.0), ex_roce)))
        ir_term = 12.0 * max(-1.5, min(2.5, ir))
        win_term = 22.0 * win_cyc
        dsr_term = 18.0 * dsr
        dd_penalty = 0.9 * max(0.0, max_ex_dd - 6.0)
        return round(max(5.0, min(98.0, 18.0 + roce_term + ir_term + win_term + dsr_term - dd_penalty + plateau_bonus)), 2)

    @staticmethod
    def _config_sig(config: Dict[str, Any]) -> str:
        clean = {k: v for k, v in config.items() if k not in ("hypothesis_note", "parent_coarse_id")}
        return json.dumps(clean, sort_keys=True, ensure_ascii=True)

    def enqueue_task(
        self,
        priority: int,
        stage: str,
        hypothesis_family: str,
        config: Dict[str, Any],
        deduplicate: bool = True,
    ) -> str:
        cfg = dict(config)
        cfg.setdefault("strategy_id", "csi_index_rebalance")
        cfg.setdefault("engine_version", "v2")
        sig = self._config_sig(cfg)
        tid = f"exp_{stage.lower()[:4]}_{uuid.uuid4().hex[:8]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                if deduplicate:
                    existing = conn.execute("SELECT config_json FROM explorer_tasks").fetchall()
                    for er in existing:
                        try:
                            if self._config_sig(json.loads(er["config_json"])) == sig:
                                return ""
                        except Exception:
                            continue
                conn.execute(
                    """
                    INSERT INTO explorer_tasks (task_id, priority, stage, hypothesis_family, status, config_json, created_at)
                    VALUES (?, ?, ?, ?, 'PENDING', ?, ?)
                    """,
                    (tid, int(priority), stage, hypothesis_family, json.dumps(cfg, ensure_ascii=False), now_iso),
                )
                conn.commit()
            finally:
                conn.close()
        return tid

    def enqueue_many(self, items: List[Tuple[int, str, str, Dict[str, Any]]], batch_limit: int = 120) -> int:
        """Fast bulk deduplicated enqueue for large multi-strategy parameter grids."""
        now_iso = datetime.now(timezone.utc).isoformat()
        added = 0
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                existing_sigs = set()
                for er in conn.execute("SELECT config_json FROM explorer_tasks").fetchall():
                    try:
                        existing_sigs.add(self._config_sig(json.loads(er["config_json"])))
                    except Exception:
                        continue
                to_insert = []
                for prio, stg, fam, raw_cfg in items:
                    cfg = dict(raw_cfg)
                    cfg.setdefault("strategy_id", "csi_index_rebalance")
                    cfg.setdefault("engine_version", "v2")
                    sig = self._config_sig(cfg)
                    if sig in existing_sigs:
                        continue
                    existing_sigs.add(sig)
                    tid = f"exp_{stg.lower()[:4]}_{uuid.uuid4().hex[:8]}"
                    to_insert.append((tid, int(prio), stg, fam, "PENDING", json.dumps(cfg, ensure_ascii=False), now_iso))
                    added += 1
                    if added >= batch_limit:
                        break
                if to_insert:
                    conn.executemany(
                        """
                        INSERT INTO explorer_tasks (task_id, priority, stage, hypothesis_family, status, config_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        to_insert,
                    )
                    conn.commit()
            finally:
                conn.close()
        return added

    def record_worker_heartbeat(self, extra: Optional[Dict[str, Any]] = None) -> None:
        hb_file = self.hub.data_dir / "explorer_heartbeat.json"
        payload = {"ts": time.time(), "iso": datetime.now(timezone.utc).isoformat(), **(extra or {})}
        try:
            hb_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def get_worker_heartbeat(self) -> Dict[str, Any]:
        hb_file = self.hub.data_dir / "explorer_heartbeat.json"
        if not hb_file.exists():
            return {}
        try:
            return json.loads(hb_file.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def is_external_worker_alive(self, max_age_sec: float = 120.0) -> bool:
        d = self.get_worker_heartbeat()
        if not d:
            return False
        return (time.time() - float(d.get("ts", 0.0))) <= max_age_sec

    # ── Multi-Strategy Parameter Wave Generators ─────────────────────────────
    def seed_coarse_to_fine_campaign(self) -> Dict[str, Any]:
        """
        Seeds Stage-1 Priority-1/2 multi-strategy coarse screening across ALL 5 strategies
        so every strategy gets an immediate scientific baseline before deep matrix expansion!
        """
        items: List[Tuple[int, str, str, Dict[str, Any]]] = []

        # 1. Index Free-Float Weight Tier-Up (P1 — fast, causal placebo verified!)
        for idxs, u_tag in [(["000300"], "CSI300"), (["000300", "000905"], "JOINT"), (["000905"], "CSI500")]:
            for e_in in (2, 3, 5, 7, 10):
                for e_out in (0, 1):
                    for disp in (True, False):
                        if not disp and e_in not in (3, 5):
                            continue
                        items.append(
                            (
                                1,
                                "COARSE",
                                f"WEIGHT_ADJUST::{u_tag}",
                                {
                                    "strategy_id": "index_weight_adjust",
                                    "engine_version": "v2",
                                    "target_indices": idxs,
                                    "entry_before_e0": e_in,
                                    "exit_before_e0": e_out,
                                    "min_unlock_ratio": 0.06,
                                    "max_avg_holder_pct": 0.05,
                                    "dispersed_only": disp,
                                    "min_digest_days": 10,
                                    "hypothesis_note": f"{u_tag} 靠档调权 E-{e_in}→E-{e_out} dispersed={disp}",
                                },
                            )
                        )

        # 2. Chip Concentration (Shareholder Count Drop, P1)
        for max_r in (-12.0, -15.0, -18.0, -22.0):
            for hold_d in (5, 10, 15, 20):
                for lag in (1, 2):
                    items.append(
                        (
                            1,
                            "COARSE",
                            "CHIP_CONCENTRATION::GRID",
                            {
                                "strategy_id": "chip_concentration",
                                "engine_version": "v2",
                                "max_holder_ratio": max_r,
                                "max_interval_chg": 10.0,
                                "min_mcap_yi": 50.0,
                                "holding_days": hold_d,
                                "entry_lag": lag,
                                "min_adv_yi": 0.50,
                                "hypothesis_note": f"股东户数<={max_r}% 持有{hold_d}日 lag=T+{lag}",
                            },
                        )
                    )

        # 3. PEAD Earnings Surprise Drift (P1)
        for min_np in (0.35, 0.50, 0.80, 1.00):
            for gap_min, gap_max in [(0.01, 0.07), (0.015, 0.085), (0.02, 0.06)]:
                for hold_d in (5, 10, 20):
                    items.append(
                        (
                            1,
                            "COARSE",
                            "PEAD_EARNINGS::GRID",
                            {
                                "strategy_id": "pead_earnings_drift",
                                "engine_version": "v2",
                                "min_np_yoy": min_np,
                                "min_rev_yoy": 0.15,
                                "gap_min": gap_min,
                                "gap_max": gap_max,
                                "holding_days": hold_d,
                                "hypothesis_note": f"PEAD 净利>={int(min_np*100)}% 跳空[{gap_min*100:.1f}%,{gap_max*100:.1f}%] H={hold_d}d",
                            },
                        )
                    )

        # 4. Cross-Sectional Low-Turnover + Low-Vol + Quality-Trend (P1)
        for wt, wv, wtr in [(0.50, 0.30, 0.20), (0.45, 0.25, 0.30), (0.35, 0.25, 0.40), (0.60, 0.20, 0.20), (0.0, 0.0, 1.0)]:
            for reb_d in (10, 20, 30):
                for topn in (15, 25):
                    items.append(
                        (
                            1,
                            "COARSE",
                            "CROSS_SECTIONAL_FACTOR::GRID",
                            {
                                "strategy_id": "cross_sectional_momentum",
                                "engine_version": "v2",
                                "w_low_turn": wt,
                                "w_low_vol": wv,
                                "w_trend": wtr,
                                "rebal_days": reb_d,
                                "top_n": topn,
                                "lookback_trend": 60,
                                "hypothesis_note": f"低换手{wt}/低波{wv}/趋势{wtr} {reb_d}日调仓 Top{topn}",
                            },
                        )
                    )

        # 5. CSI 300 / 500 Exact-Rule Rebalance (v2 engine — 17 cycles 2018-2026!)
        for idxs, u_tag in [(["000300"], "CSI300"), (["000300", "000905"], "JOINT"), (["000905"], "CSI500")]:
            for wmode in ("pre_announce_ambush", "post_announce_drift", "staged_two_tranche"):
                e_offs = [1] if wmode == "post_announce_drift" else [3, 6, 10]
                for e_in in e_offs:
                    for e_out in (0, 1, 2):
                        for smode in ("balanced", "high_precision_consensus", "non_consensus_roce"):
                            items.append(
                                (
                                    1,
                                    "COARSE",
                                    f"CSI_REBALANCE_V2::{u_tag}::{wmode}",
                                    {
                                        "strategy_id": "csi_index_rebalance",
                                        "engine_version": "v2",
                                        "window_mode": wmode,
                                        "selection_mode": smode,
                                        "model_type": "ensemble",
                                        "target_indices": idxs,
                                        "top_n_per_index": 12,
                                        "prob_min": 0.50,
                                        "prob_max": 0.99,
                                        "entry_offset_days": e_in,
                                        "early_exit_days": e_out,
                                        "stop_loss_pct": -7.5,
                                        "hypothesis_note": f"v2精准规则 {u_tag} {wmode} {smode} T-{e_in}→E-{e_out}",
                                    },
                                )
                            )

        # 6. CSI 1000 Pure-Fresh Rebalance Passive Flow (P0 — immediate screening on 22 cycles!)
        for emode in ("ANN+1", "ANN+2", "E-5", "E-3"):
            for ex_off in (0, 1):
                for excl_dem in (True, False):
                    if not excl_dem and (emode not in ("ANN+1", "E-5") or ex_off != 0):
                        continue
                    for max_ru in (0.99, 0.15):
                        if not excl_dem and max_ru < 0.90:
                            continue
                        items.append(
                            (
                                0,
                                "COARSE",
                                "CSI1000_REBALANCE::GRID",
                                {
                                    "strategy_id": "csi1000_rebalance_flow",
                                    "engine_version": "v2",
                                    "entry_mode": emode,
                                    "exit_before_e0": ex_off,
                                    "exclude_500_demotion": excl_dem,
                                    "max_pre_runup": max_ru,
                                    "top_n": 0,
                                    "hypothesis_note": f"中证1000 {emode}→E-{ex_off} 剔除500降级={excl_dem} preRun<{max_ru*100:.0f}%",
                                },
                            )
                        )

        # 7. Statutory Disclosure Calendar ETF Style Rotation (P0 — 11 years 2016-2026!)
        for lm, sm, tag in [
            ([1, 4, 12], [2], "CORE_JAN_APR_DEC_vs_FEB"),
            ([1, 4, 12], [2, 3, 6, 8], "EXT_VACUUM_MONTHS"),
            ([1, 4], [2], "APR_JAN_ONLY"),
            ([1, 4, 9, 12], [2, 3], "Q1Q4_DEFENSE"),
        ]:
            for s_idx in ("000852", "000905"):
                for tw in (0.85, 1.0):
                    items.append(
                        (
                            0,
                            "COARSE",
                            "CALENDAR_ROTATION::GRID",
                            {
                                "strategy_id": "calendar_style_rotation",
                                "engine_version": "v2",
                                "large_months": lm,
                                "small_months": sm,
                                "small_index": s_idx,
                                "tilt_weight": tw,
                                "etf_switch_cost": 0.0010,
                                "hypothesis_note": f"日历轮动 {tag} 小盘={s_idx} 偏离权重={tw:.2f}",
                            },
                        )
                    )

        # 8. Dividend + Free Cash Flow + Value + Low-Vol Clean Quality (P0 — CSI 800 exact TR!)
        for w_dy, w_ep, w_cfp, w_bp, w_lt, w_lv, tag in [
            (0.25, 0.20, 0.20, 0.00, 0.20, 0.15, "DIV_FCF_EP_LT_LV"),
            (0.30, 0.25, 0.00, 0.20, 0.25, 0.00, "DIV_EP_BP_LT"),
            (0.30, 0.25, 0.20, 0.00, 0.00, 0.25, "DIV_FCF_EP_LV"),
            (0.45, 0.20, 0.20, 0.00, 0.15, 0.00, "HIGH_DIV_CASHCOW"),
        ]:
            for reb_d in (20, 40, 60):
                for topn in (20, 30):
                    items.append(
                        (
                            0,
                            "COARSE",
                            "DIVIDEND_FCF_QUALITY::GRID",
                            {
                                "strategy_id": "dividend_fcf_quality",
                                "engine_version": "v2",
                                "w_dy": w_dy,
                                "w_ep": w_ep,
                                "w_cfp": w_cfp,
                                "w_bp": w_bp,
                                "w_low_turn": w_lt,
                                "w_low_vol": w_lv,
                                "rebal_days": reb_d,
                                "top_n": topn,
                                "min_dy": 0.02 if tag == "HIGH_DIV_CASHCOW" else 0.0,
                                "max_pledge_pct": 20.0,
                                "hypothesis_note": f"红利现金流 {tag} {reb_d}日调仓 Top{topn}",
                            },
                        )
                    )

        # 9. HSTECH Quarterly 8% Weight-Cap Reset (P0 — 2020-2026 HK Stock Connect!)
        for act_m, emodes in [("weight_up", ("ANN+1", "E-5", "E-3")), ("weight_down_rebound", ("POST_10D",))]:
            for em in emodes:
                for mdw in (0.005, 0.008, 0.010, 0.012):
                    items.append(
                        (
                            0,
                            "COARSE",
                            "HSTECH_WEIGHT_CAP::GRID",
                            {
                                "strategy_id": "hstech_weight_cap",
                                "engine_version": "v2",
                                "action_mode": act_m,
                                "entry_mode": em,
                                "min_delta_weight": mdw,
                                "hypothesis_note": f"恒生科技 {act_m} {em} |dw|>={mdw*100:.1f}%",
                            },
                        )
                    )

        # 10. Event-Conditioned Non-Linear Price-Volume ML Overlay (P0 — 17-cycle Walk-Forward OOS!)
        for m_type, regs in [
            ("ridge", (15.0, 60.0, 180.0)),
            ("huber", (2.0, 15.0)),
            ("lgbm_d2", (25.0, 70.0)),
            ("ensemble_ridge_lgbm", (30.0, 80.0)),
        ]:
            for fg in ("full_22", "drawdown_vol_coupling", "pv_microstructure", "reversal_liquidity"):
                for tmode in ("winsorized_pre", "rank_pre"):
                    for reg in regs[:2]:
                        items.append(
                            (
                                0,
                                "COARSE",
                                f"PV_REBALANCE_ML::{m_type.upper()}",
                                {
                                    "strategy_id": "pv_rebalance_ml",
                                    "engine_version": "v2",
                                    "model_type": m_type,
                                    "feature_group": fg,
                                    "reg_strength": reg,
                                    "target_mode": tmode,
                                    "top_quantile": 0.30,
                                    "universe_scope": "actual_adds",
                                    "hypothesis_note": f"调仓量价ML {m_type} {fg} {tmode} reg={reg}",
                                },
                            )
                        )

        # 11. All-A-Share CSI800 10-Year Rolling Price-Volume ML Strategy (P0 — 80+ OOS Months!)
        for m_type, reg in [("ridge", 80.0), ("huber", 10.0), ("lgbm_d2", 50.0), ("ensemble_ridge_lgbm", 60.0)]:
            for fg in ("full_22", "pv_microstructure", "reversal_liquidity"):
                for h_d in (10, 20):
                    items.append(
                        (
                            0,
                            "COARSE",
                            f"PV_MARKET_ML::{m_type.upper()}",
                            {
                                "strategy_id": "pv_market_ml",
                                "engine_version": "v2",
                                "model_type": m_type,
                                "feature_group": fg,
                                "reg_strength": reg,
                                "horizon_days": h_d,
                                "top_n": 20,
                                "train_window_months": 36,
                                "rank_target": True,
                                "hypothesis_note": f"全市场量价ML {m_type} {fg} H={h_d}d Top20",
                            },
                        )
                    )

        added = self.enqueue_many(items, batch_limit=800)
        return {"seeded": added}

    def _spawn_extended_research_wave(self, batch_limit: int = 90) -> int:
        """
        Progressive multi-strategy deep parameter expansion once Stage-1 coarse grids complete:
        Interleaves fine & extended grids across ALL 5 strategy families so server CPU continuously
        refines every strategy's optimal operating rules & plateau stability!
        """
        candidates: List[Tuple[int, str, str, Dict[str, Any]]] = []

        # A. Deep Index Weight Adjust Parameter Matrix (min_unlock_ratio x holder dispersion x digest days x window)
        for idxs, u_tag in [(["000300"], "CSI300"), (["000300", "000905"], "JOINT"), (["000905"], "CSI500")]:
            for e_in in (1, 2, 3, 4, 5, 6, 8, 10, 12):
                for e_out in (0, 1, 2):
                    if e_in <= e_out:
                        continue
                    for min_r in (0.04, 0.06, 0.08, 0.10, 0.15):
                        for max_h in (0.03, 0.05, 0.08):
                            for dig in (5, 10, 20):
                                candidates.append(
                                    (
                                        2,
                                        "EXTENDED_FINE",
                                        f"WEIGHT_ADJUST_DEEP::{u_tag}",
                                        {
                                            "strategy_id": "index_weight_adjust",
                                            "engine_version": "v2",
                                            "target_indices": idxs,
                                            "entry_before_e0": e_in,
                                            "exit_before_e0": e_out,
                                            "min_unlock_ratio": min_r,
                                            "max_avg_holder_pct": max_h,
                                            "dispersed_only": True,
                                            "min_digest_days": dig,
                                            "hypothesis_note": f"{u_tag} E-{e_in}→E-{e_out} ratio>={min_r*100:.0f}% holder<{max_h*100:.0f}% dig={dig}d",
                                        },
                                    )
                                )

        # B. Deep Chip Concentration Matrix
        for max_r in (-10.0, -12.0, -14.0, -16.0, -18.0, -20.0, -25.0):
            for max_ic in (0.0, 5.0, 10.0, 15.0, 20.0):
                for min_mc in (30.0, 50.0, 80.0, 120.0):
                    for hold_d in (5, 8, 10, 12, 15, 20):
                        for lag in (1, 2):
                            candidates.append(
                                (
                                    2,
                                    "EXTENDED_FINE",
                                    "CHIP_CONCENTRATION_DEEP",
                                    {
                                        "strategy_id": "chip_concentration",
                                        "engine_version": "v2",
                                        "max_holder_ratio": max_r,
                                        "max_interval_chg": max_ic,
                                        "min_mcap_yi": min_mc,
                                        "holding_days": hold_d,
                                        "entry_lag": lag,
                                        "min_adv_yi": 0.50,
                                        "hypothesis_note": f"筹码<={max_r}% 涨幅<={max_ic}% 市值>={min_mc:.0f}亿 H={hold_d}d lag={lag}",
                                    },
                                )
                            )

        # C. Deep PEAD Matrix
        for min_np in (0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.50):
            for min_rev in (0.10, 0.15, 0.25, 0.35):
                for g_min, g_max in [(0.005, 0.06), (0.01, 0.08), (0.015, 0.085), (0.02, 0.07), (0.025, 0.09)]:
                    for hold_d in (3, 5, 8, 10, 15, 20):
                        candidates.append(
                            (
                                2,
                                "EXTENDED_FINE",
                                "PEAD_EARNINGS_DEEP",
                                {
                                    "strategy_id": "pead_earnings_drift",
                                    "engine_version": "v2",
                                    "min_np_yoy": min_np,
                                    "min_rev_yoy": min_rev,
                                    "gap_min": g_min,
                                    "gap_max": g_max,
                                    "holding_days": hold_d,
                                    "hypothesis_note": f"PEAD 净利>={min_np*100:.0f}% 营收>={min_rev*100:.0f}% gap[{g_min*100:.1f},{g_max*100:.1f}] H={hold_d}d",
                                },
                            )
                        )

        # D. Deep Cross-Sectional Factor Matrix
        for wt in (0.20, 0.35, 0.50, 0.65):
            for wv in (0.15, 0.25, 0.35, 0.50):
                wtr = round(max(0.0, 1.0 - wt - wv), 2)
                if wt + wv > 1.01:
                    continue
                for reb_d in (10, 15, 20, 30, 40):
                    for topn in (10, 15, 20, 30):
                        for lb in (30, 60, 90):
                            candidates.append(
                                (
                                    2,
                                    "EXTENDED_FINE",
                                    "CROSS_SECTIONAL_DEEP",
                                    {
                                        "strategy_id": "cross_sectional_momentum",
                                        "engine_version": "v2",
                                        "w_low_turn": wt,
                                        "w_low_vol": wv,
                                        "w_trend": wtr,
                                        "rebal_days": reb_d,
                                        "top_n": topn,
                                        "lookback_trend": lb,
                                        "hypothesis_note": f"截面因子 T={wt}/V={wv}/M={wtr} lb={lb}d {reb_d}d调仓 Top{topn}",
                                    },
                                )
                            )

        # E. Deep CSI Rebalance v2 Matrix
        for idxs, u_tag in [(["000300"], "CSI300"), (["000300", "000905"], "JOINT"), (["000905"], "CSI500")]:
            for wmode in ("pre_announce_ambush", "post_announce_drift", "staged_two_tranche"):
                e_offs = [1] if wmode == "post_announce_drift" else [2, 4, 5, 6, 8, 10, 12, 14]
                for smode in ("balanced", "high_precision_consensus", "non_consensus_roce"):
                    for pmin, pmax in [(0.45, 0.99), (0.55, 0.99), (0.65, 0.99), (0.50, 0.88)]:
                        for e_in in e_offs:
                            for e_out in (0, 1, 2, 3):
                                for topn in (8, 12, 16):
                                    candidates.append(
                                        (
                                            3,
                                            "EXTENDED_COARSE",
                                            f"CSI_REBALANCE_V2_DEEP::{u_tag}::{wmode}",
                                            {
                                                "strategy_id": "csi_index_rebalance",
                                                "engine_version": "v2",
                                                "window_mode": wmode,
                                                "selection_mode": smode,
                                                "model_type": "ensemble",
                                                "target_indices": idxs,
                                                "top_n_per_index": topn,
                                                "prob_min": pmin,
                                                "prob_max": pmax,
                                                "entry_offset_days": e_in,
                                                "early_exit_days": e_out,
                                                "stop_loss_pct": -7.5,
                                                "hypothesis_note": f"v2 {u_tag} {wmode} {smode} P[{pmin},{pmax}] T-{e_in}→E-{e_out} N={topn}",
                                            },
                                        )
                                    )

        # F. Deep CSI 1000 Pure-Fresh Rebalance Matrix
        for emode in ("ANN+1", "ANN+2", "E-5", "E-3"):
            for ex_off in (0, 1, 2):
                for max_ru in (0.99, 0.25, 0.15, 0.10):
                    for topn in (0, 20, 35, 50):
                        candidates.append(
                            (
                                2,
                                "EXTENDED_FINE",
                                "CSI1000_REBALANCE_DEEP",
                                {
                                    "strategy_id": "csi1000_rebalance_flow",
                                    "engine_version": "v2",
                                    "entry_mode": emode,
                                    "exit_before_e0": ex_off,
                                    "exclude_500_demotion": True,
                                    "max_pre_runup": max_ru,
                                    "top_n": topn,
                                    "hypothesis_note": f"中证1000深调 {emode}→E-{ex_off} pre<{max_ru*100:.0f}% N={topn or 'ALL'}",
                                },
                            )
                        )

        # G. Deep Calendar Style Rotation Matrix
        for lm in ([1, 4, 12], [1, 4, 9, 12], [1, 4], [1, 4, 10, 12]):
            for sm in ([2], [2, 3], [2, 3, 6], [2, 3, 6, 8], [2, 6, 8]):
                for s_idx in ("000852", "000905"):
                    for tw in (0.75, 0.85, 0.95, 1.0):
                        candidates.append(
                            (
                                2,
                                "EXTENDED_FINE",
                                "CALENDAR_ROTATION_DEEP",
                                {
                                    "strategy_id": "calendar_style_rotation",
                                    "engine_version": "v2",
                                    "large_months": lm,
                                    "small_months": sm,
                                    "small_index": s_idx,
                                    "tilt_weight": tw,
                                    "etf_switch_cost": 0.0010,
                                    "hypothesis_note": f"日历深调 大盘{lm} 小盘{sm} {s_idx} w={tw}",
                                },
                            )
                        )

        # H. Deep Dividend + FCF + Quality Multi-Factor Matrix
        for w_dy in (0.20, 0.30, 0.40):
            for w_ep in (0.15, 0.25):
                for w_cfp in (0.15, 0.25):
                    for w_lt in (0.10, 0.20, 0.30):
                        w_lv = round(max(0.0, 1.0 - w_dy - w_ep - w_cfp - w_lt), 2)
                        if w_dy + w_ep + w_cfp + w_lt > 1.01:
                            continue
                        for reb_d in (20, 40, 60):
                            for topn in (15, 25, 35):
                                for min_dy in (0.0, 0.02, 0.03):
                                    candidates.append(
                                        (
                                            2,
                                            "EXTENDED_FINE",
                                            "DIVIDEND_FCF_DEEP",
                                            {
                                                "strategy_id": "dividend_fcf_quality",
                                                "engine_version": "v2",
                                                "w_dy": w_dy,
                                                "w_ep": w_ep,
                                                "w_cfp": w_cfp,
                                                "w_bp": 0.0,
                                                "w_low_turn": w_lt,
                                                "w_low_vol": w_lv,
                                                "rebal_days": reb_d,
                                                "top_n": topn,
                                                "min_dy": min_dy,
                                                "max_pledge_pct": 18.0,
                                                "hypothesis_note": f"红利FCF深调 DY={w_dy}/EP={w_ep}/CF={w_cfp}/LT={w_lt} {reb_d}d Top{topn} minDY={min_dy*100:.0f}%",
                                            },
                                        )
                                    )

        # I. Deep HSTECH Quarterly Weight-Cap Matrix
        for act_m in ("weight_up", "weight_down_rebound"):
            for em in (("ANN+1", "E-5", "E-3") if act_m == "weight_up" else ("POST_10D",)):
                for mdw in (0.004, 0.006, 0.008, 0.010, 0.012, 0.015):
                    candidates.append(
                        (
                            2,
                            "EXTENDED_FINE",
                            "HSTECH_WEIGHT_CAP_DEEP",
                            {
                                "strategy_id": "hstech_weight_cap",
                                "engine_version": "v2",
                                "action_mode": act_m,
                                "entry_mode": em,
                                "min_delta_weight": mdw,
                                "hypothesis_note": f"恒生科技深调 {act_m} {em} |dw|>={mdw*100:.1f}%",
                            },
                        )
                    )

        # J. Continuous Deep Price-Volume ML Research Waves (Rebalance Overlay + CSI800 Market)
        for m_type in ("ridge", "huber", "blend_huber_ridge", "elasticnet", "lgbm_d2", "lgbm_d3", "ensemble_ridge_lgbm"):
            for fg in ("smooth_reversal_liquidity", "smooth_compact_5", "reversal_liquidity", "drawdown_vol_coupling", "pv_microstructure", "full_22"):
                for reg in (10.0, 30.0, 80.0, 150.0, 200.0, 250.0):
                    for tmode in ("winsorized_pre", "rank_pre", "winsorized_post"):
                        for scope in ("actual_adds", "all_adds", "csi300_only"):
                            candidates.append(
                                (
                                    1,
                                    "EXTENDED_FINE",
                                    f"PV_REBALANCE_ML_DEEP::{m_type.upper()}",
                                    {
                                        "strategy_id": "pv_rebalance_ml",
                                        "engine_version": "v2",
                                        "model_type": m_type,
                                        "feature_group": fg,
                                        "reg_strength": reg,
                                        "target_mode": tmode,
                                        "top_quantile": 0.30,
                                        "universe_scope": scope,
                                        "hypothesis_note": f"调仓量价ML深调 {m_type} {fg} {scope} {tmode} reg={reg}",
                                    },
                                )
                            )

        for m_type in ("ridge", "huber", "lgbm_d2", "lgbm_d3", "ensemble_ridge_lgbm"):
            for fg in ("full_22", "drawdown_vol_coupling", "pv_microstructure", "reversal_liquidity"):
                for reg in (25.0, 80.0, 200.0):
                    for h_d in (10, 20):
                        for topn in (15, 25):
                            for tw in (36, 60, 999):
                                for mtq, hbuf in ((1.0, 1.0), (0.60, 2.0), (0.45, 2.5)):
                                    candidates.append(
                                        (
                                            1,
                                            "EXTENDED_FINE",
                                            f"PV_MARKET_ML_DEEP::{m_type.upper()}",
                                            {
                                                "strategy_id": "pv_market_ml",
                                                "engine_version": "v2",
                                                "model_type": m_type,
                                                "feature_group": fg,
                                                "reg_strength": reg,
                                                "horizon_days": h_d,
                                                "top_n": topn,
                                                "train_window_months": tw,
                                                "rank_target": True,
                                                "max_turn_quantile": mtq,
                                                "hold_buffer_mult": hbuf,
                                                "hypothesis_note": f"全市场量价ML+CH4低换手深调 {m_type} {fg} H={h_d}d Top{topn} turnQ={mtq} buf={hbuf}",
                                            },
                                        )
                                    )

        # Interleave across all strategy families round-robin so every wave explores all strategies fairly!
        by_strat: Dict[str, List[Tuple[int, str, str, Dict[str, Any]]]] = {}
        for item in candidates:
            sid = item[3]["strategy_id"]
            by_strat.setdefault(sid, []).append(item)
        interleaved: List[Tuple[int, str, str, Dict[str, Any]]] = []
        max_len = max((len(v) for v in by_strat.values()), default=0)
        for idx in range(max_len):
            for sid in EXPLORED_STRATEGIES:
                arr = by_strat.get(sid) or []
                if idx < len(arr):
                    interleaved.append(arr[idx])

        return self.enqueue_many(interleaved, batch_limit=batch_limit)

    # ── Atomic Batch Claim & Save (For Multi-Process Parallel Workers!) ──────
    def recover_stale_running_tasks(self, max_age_minutes: int = 20) -> int:
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                cur = conn.execute(
                    "UPDATE explorer_tasks SET status='PENDING', started_at=NULL "
                    "WHERE status='RUNNING' AND started_at IS NOT NULL AND datetime(started_at) < datetime('now', ?)",
                    (f"-{int(max_age_minutes)} minutes",),
                )
                conn.commit()
                return int(cur.rowcount)
            finally:
                conn.close()

    def claim_pending_batch(self, batch_size: int = 6) -> List[Dict[str, Any]]:
        """Atomically claims up to `batch_size` PENDING tasks and marks them RUNNING."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                rows = conn.execute(
                    "SELECT task_id, priority, stage, hypothesis_family, config_json "
                    "FROM explorer_tasks WHERE status='PENDING' ORDER BY priority ASC, created_at ASC LIMIT ?",
                    (int(batch_size),),
                ).fetchall()
            finally:
                conn.close()

        if not rows:
            spawned = self._spawn_extended_research_wave(batch_limit=120)
            if spawned == 0:
                return []

        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                rows = conn.execute(
                    "SELECT task_id, priority, stage, hypothesis_family, config_json "
                    "FROM explorer_tasks WHERE status='PENDING' ORDER BY priority ASC, created_at ASC LIMIT ?",
                    (int(batch_size),),
                ).fetchall()
                if not rows:
                    return []

                total_done = conn.execute("SELECT count(*) FROM explorer_tasks WHERE status='DONE'").fetchone()[0]
                claimed = []
                for idx, r in enumerate(rows):
                    conn.execute(
                        "UPDATE explorer_tasks SET status='RUNNING', started_at=? WHERE task_id=?",
                        (now_iso, r["task_id"]),
                    )
                    cfg = json.loads(r["config_json"])
                    claimed.append(
                        {
                            "task_id": r["task_id"],
                            "priority": r["priority"],
                            "stage": r["stage"],
                            "hypothesis_family": r["hypothesis_family"],
                            "config": cfg,
                            "n_trials_context": max(1, int(total_done) + idx + 1),
                        }
                    )
                conn.commit()
                return claimed
            finally:
                conn.close()

    def save_task_outcome(
        self,
        task_id: str,
        status: str,
        summary_payload: Dict[str, Any],
        score: Optional[float] = None,
    ) -> None:
        done_iso = datetime.now(timezone.utc).isoformat()
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute(
                    "UPDATE explorer_tasks SET status=?, result_json=?, score=?, completed_at=? WHERE task_id=?",
                    (status, json.dumps(summary_payload, ensure_ascii=False), score, done_iso, task_id),
                )
                conn.commit()
            finally:
                conn.close()

    # ── Plateau-Verified Strategy Scorecard & Automatic Weight Calibration ───
    def recompute_strategy_scorecard_and_weights(self, force_override_manual: bool = False) -> Dict[str, Any]:
        """
        Aggregates ALL current-version (`ACTIVE_ENGINE_VERSION`) DONE explorer tasks per strategy:
          - Strict Version Isolation: rejects legacy v1/incompatible tasks (`cfg['engine_version'] != ACTIVE_ENGINE_VERSION`).
          - Minimum Evidence Gate: requires `>= MIN_TASKS_FOR_AUTO_APPROVAL` (5) completed tasks before
            overriding a strategy's baseline scorecard (prevents 1 noisy early run from hijacking weights!).
          - Plateau-Verified Score: `0.60 * top1 + 0.40 * mean(top5)` penalizes overfitted single spikes.
          - Anti-Corruption Circuit Breaker: aborts weight promotion if sanity checks fail (NaN/0 validated pool).
          - Content-Hash Deduplication: identical weights never mint duplicate `model_weights` rows!
          - Respects Explicit Manual Override: if user manually pinned a backtest run, preserves it unless
            `force_override_manual=True` (explicit user click on '刷新策略评分').
        """
        conn = self.hub._connect()
        try:
            rows = conn.execute(
                "SELECT task_id, stage, hypothesis_family, score, config_json, result_json "
                "FROM explorer_tasks WHERE status='DONE' AND score IS NOT NULL ORDER BY score DESC"
            ).fetchall()
        finally:
            conn.close()

        by_strat: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            try:
                cfg = json.loads(r["config_json"])
                if cfg.get("engine_version") != ACTIVE_ENGINE_VERSION:
                    continue
                sc_val = float(r["score"])
                if not math.isfinite(sc_val):
                    continue
                res = json.loads(r["result_json"] or "{}")
                sid = str(cfg.get("strategy_id", "csi_index_rebalance"))
                by_strat.setdefault(sid, []).append(
                    {
                        "task_id": r["task_id"],
                        "stage": r["stage"],
                        "score": sc_val,
                        "config": cfg,
                        "metrics": res.get("metrics") or {},
                    }
                )
            except Exception:
                continue

        updated_cards: Dict[str, Dict[str, Any]] = {}
        for sid in EXPLORED_STRATEGIES:
            entries = by_strat.get(sid) or []
            if len(entries) < MIN_TASKS_FOR_AUTO_APPROVAL:
                # Guard: keep empirically grounded baseline until >= 5 plateau samples complete!
                if sid in DEFAULT_STRATEGY_SCORECARD:
                    updated_cards[sid] = dict(DEFAULT_STRATEGY_SCORECARD[sid])
                continue
            entries.sort(key=lambda x: x["score"], reverse=True)
            top1 = entries[0]
            top5 = entries[: min(5, len(entries))]
            top5_mean = float(np.mean([x["score"] for x in top5]))
            # Plateau-verified score penalizes spiky single-point peaks
            plateau_score = round(0.60 * top1["score"] + 0.40 * top5_mean, 2)
            m = top1["metrics"]
            ex_per = float(m.get("excess_per_period_pct", m.get("excess_return_pct", 0.0)))
            net_per = float(m.get("net_per_period_pct", m.get("total_return_pct", 0.0)))
            t_stat = float(m.get("t_stat", 0.0))
            dsr = float(m.get("deflated_sharpe_prob", 0.5))
            win_r = float(m.get("oos_win_rate_pct", m.get("oos_cycle_win_rate", 50.0)))
            worst_p = float(m.get("worst_period_pct", m.get("max_excess_drawdown_pct", -5.0)))
            hold_d = float(m.get("hold_days", m.get("avg_holding_days", 10.0)))
            n_samp = int(m.get("sample_size", m.get("total_trades", 0)))

            if sid == "pv_rebalance_ml":
                oos_ic = float(m.get("oos_rank_ic", 0.0))
                if plateau_score >= 60.0 and t_stat >= 1.50 and oos_ic >= 0.045:
                    st = "VALIDATED_ML_OVERLAY"
                    try:
                        from carbon_quant.ml import get_pv_ml_researcher

                        pv_res = get_pv_ml_researcher()
                        cur_meta = pv_res.get_rebalance_champion_meta() or {}
                        cur_fg = str(cur_meta.get("feature_group") or "")
                        top_fg = str(top1["config"].get("feature_group") or "")
                        # Never let legacy cliff-prone dd120 groups overwrite a verified zero-cliff smooth_* champion
                        allow_replace = (not cur_fg.startswith("smooth_")) or top_fg.startswith("smooth_")
                        # Refit & persist champion model whenever new winner improves or model absent
                        if allow_replace and (
                            not pv_res.rebalance_champion_model_path.exists()
                            or float(cur_meta.get("plateau_score", 0.0)) < plateau_score - 0.1
                            or cur_meta.get("model_type") != top1["config"].get("model_type")
                        ):
                            pv_res.train_and_save_rebalance_champion(top1["config"], m, plateau_score)
                    except Exception:
                        pass
                else:
                    st = "WEAK_DEMOTED"
            elif sid == "futures_basis_calendar":
                st = "VALIDATED_FUTURES" if (plateau_score >= 65.0 and t_stat >= 1.8 and ex_per > 0.25) else "WEAK_DEMOTED"
            elif plateau_score >= 68.0 and t_stat >= 1.5 and ex_per > 0.25:
                st = (
                    "VALIDATED_CORE"
                    if sid in ("csi_index_rebalance", "index_weight_adjust", "csi1000_rebalance_flow", "calendar_style_rotation")
                    else "VALIDATED_YEAR_ROUND"
                )
            elif plateau_score >= 52.0 and t_stat >= 1.2 and ex_per > 0.15:
                st = "VALIDATED_SATELLITE"
            else:
                st = "WEAK_DEMOTED"

            updated_cards[sid] = {
                "strategy_id": sid,
                "display_name": STRATEGY_DISPLAY_NAMES.get(sid, sid),
                "scientific_score": plateau_score,
                "best_params": {k: v for k, v in top1["config"].items() if k not in ("engine_version", "hypothesis_note", "strategy_id")},
                "oos_metrics": {
                    **m,
                    "tasks_tested": len(entries),
                    "top1_score": round(top1["score"], 2),
                    "top5_plateau_mean": round(top5_mean, 2),
                    "champion_task_id": top1["task_id"],
                },
                "empirical_expected_ret_pct": round(net_per, 2),
                "empirical_excess_ret_pct": round(ex_per, 2),
                "empirical_win_rate_pct": round(win_r, 1),
                "empirical_worst_period_pct": round(worst_p, 2),
                "empirical_hold_days": round(hold_d, 1),
                "t_stat": round(t_stat, 2),
                "dsr_prob": round(dsr, 4),
                "sample_size": n_samp,
                "status": st,
            }

        # Include un-backtested buyback satellite transparently capped at 3%
        bb_card = dict(DEFAULT_STRATEGY_SCORECARD["share_buyback_event"])
        updated_cards["share_buyback_event"] = bb_card

        # Diversified risk-parity-inspired weight allocation proportional to validated scientific score
        # (Unverified/demoted strategies capped at 3-5%; single strategy capped at 42% for diversification!)
        raw_w: Dict[str, float] = {}
        for sid, card in updated_cards.items():
            sc_v = float(card["scientific_score"])
            ex_v = float(card["empirical_excess_ret_pct"])
            t_v = float(card["t_stat"])
            if sid in ("pv_rebalance_ml", "futures_basis_calendar"):
                # Dedicated ML overlay or separate CFFEX futures account (does NOT dilute stock-account budget!)
                raw_w[sid] = 0.0
            elif sid == "share_buyback_event" or card["status"] == "UNVERIFIED_SATELLITE":
                raw_w[sid] = 0.03
            elif card["status"] == "WEAK_DEMOTED" or ex_v <= 0.0 or t_v < 1.0:
                raw_w[sid] = 0.04
            else:
                raw_w[sid] = max(2.0, (sc_v - 32.0)) ** 1.35

        # Normalize validated pool to remaining budget after fixed low-weight satellites, with 42% single-strategy cap
        fixed_keys = {
            k
            for k, v in updated_cards.items()
            if k in ("share_buyback_event", "pv_rebalance_ml", "futures_basis_calendar")
            or v["status"] in ("UNVERIFIED_SATELLITE", "WEAK_DEMOTED")
            or float(v["empirical_excess_ret_pct"]) <= 0.0
            or float(v["t_stat"]) < 1.0
        }
        fixed_sum = sum(raw_w[k] for k in fixed_keys)
        budget = max(0.20, 1.0 - fixed_sum)
        val_keys = [k for k in updated_cards if k not in fixed_keys]
        norm_sw: Dict[str, float] = {k: round(raw_w[k], 4) for k in fixed_keys}
        if val_keys:
            v_tot = sum(raw_w[k] for k in val_keys) or 1.0
            for k in val_keys:
                norm_sw[k] = round(budget * (raw_w[k] / v_tot), 4)
            # Iterative cap at 28% so across 5+ validated strategies no single strategy monopolizes recommendations
            for _ in range(4):
                excess = sum(max(0.0, norm_sw[k] - 0.28) for k in val_keys)
                if excess <= 1e-4:
                    break
                under = [k for k in val_keys if norm_sw[k] < 0.279]
                for k in val_keys:
                    if norm_sw[k] > 0.28:
                        norm_sw[k] = 0.28
                if under:
                    u_sum = sum(norm_sw[k] for k in under) or 1.0
                    for k in under:
                        norm_sw[k] = round(norm_sw[k] + excess * (norm_sw[k] / u_sum), 4)
        # Final exact normalization to 1.0
        s_all = sum(norm_sw.values()) or 1.0
        norm_sw = {k: round(v / s_all, 4) for k, v in norm_sw.items()}

        for sid, card in updated_cards.items():
            card["recommended_weight"] = norm_sw[sid]
            self.hub.upsert_strategy_score(card)

        # Promote v2 CSI rebalance champion's factor weights (or reset legacy v1 weights to clean balanced defaults!)
        from carbon_quant.factors.library import FactorLibrary
        csi_entries = by_strat.get("csi_index_rebalance") or []
        best_fw = dict(FactorLibrary.DEFAULT_FACTOR_WEIGHTS)
        if csi_entries:
            top_csi = csi_entries[0]["config"]
            if top_csi.get("custom_factor_weights"):
                best_fw = top_csi["custom_factor_weights"]
            else:
                sm = top_csi.get("selection_mode", "balanced")
                if sm == "non_consensus_roce":
                    best_fw = {
                        "f_passive_flow_days": 0.30,
                        "f_inclusion_prob": 0.18,
                        "f_non_consensus_asymmetry": 0.28,
                        "f_anti_crowding": 0.16,
                        "f_residual_momentum": 0.04,
                        "f_liquidity_quality": 0.04,
                    }
                elif sm == "high_precision_consensus":
                    best_fw = {
                        "f_passive_flow_days": 0.32,
                        "f_inclusion_prob": 0.38,
                        "f_non_consensus_asymmetry": 0.10,
                        "f_anti_crowding": 0.12,
                        "f_residual_momentum": 0.06,
                        "f_liquidity_quality": 0.02,
                    }

        # Circuit Breaker: refuse auto-promotion if weights are non-finite or NO validated strategy survived!
        max_val_score = max((float(updated_cards[k]["scientific_score"]) for k in val_keys), default=0.0)
        weights_healthy = (
            bool(val_keys)
            and max_val_score >= 55.0
            and all(math.isfinite(v) and v >= 0.0 for v in norm_sw.values())
            and 0.98 <= sum(norm_sw.values()) <= 1.02
        )
        comp = get_composer()
        cur_active = comp.get_active_weights()
        is_manual_pinned = str(cur_active.get("source", "")).startswith("backtest_promotion_") and not force_override_manual

        if not weights_healthy or is_manual_pinned:
            return {
                "strategy_scorecard": list(updated_cards.values()),
                "active_weights": cur_active,
                "auto_promotion_skipped": "manual_override_pinned" if is_manual_pinned else "circuit_breaker_failed_sanity",
            }

        updated_weights = comp.update_weights(
            strategy_weights=norm_sw,
            factor_weights=best_fw,
            source="multi_strategy_explorer_v2_plateau",
            oos_metrics={
                "engine_version": ACTIVE_ENGINE_VERSION,
                "strategy_scores": {k: v["scientific_score"] for k, v in updated_cards.items()},
                "total_v2_tasks": sum(len(v) for v in by_strat.values()),
            },
        )
        return {"strategy_scorecard": list(updated_cards.values()), "active_weights": updated_weights}

    # ── Single-Task Execution (Used by Web API /step & In-Process Daemon) ────
    def execute_next_task(self) -> Optional[Dict[str, Any]]:
        with self._running_lock:
            claimed = self.claim_pending_batch(batch_size=1)
            if not claimed:
                return None
            item = claimed[0]
            tid = item["task_id"]
            cfg = item["config"]
            sid = str(cfg.get("strategy_id", "csi_index_rebalance"))
            try:
                res = self.multi_bt.run_task(sid, cfg, n_trials=item["n_trials_context"])
                sci_score = float(res["scientific_score"])
                summary_payload = {
                    "strategy_id": sid,
                    "metrics": res.get("metrics", {}),
                    "verdict": res.get("verdict"),
                    "cycle_breakdown": res.get("cycle_breakdown", []),
                    "scientific_score": sci_score,
                }
                self.save_task_outcome(tid, "DONE", summary_payload, score=sci_score)
                self.recompute_strategy_scorecard_and_weights()
                return {
                    "task_id": tid,
                    "strategy_id": sid,
                    "stage": item["stage"],
                    "hypothesis_family": item["hypothesis_family"],
                    "score": sci_score,
                    "config": cfg,
                    "metrics": res.get("metrics", {}),
                }
            except Exception as exc:
                self.save_task_outcome(tid, "ERROR", {"error": str(exc)}, score=None)
                return {"task_id": tid, "strategy_id": sid, "status": "ERROR", "error": str(exc)}

    def run_batch_sync(self, max_tasks: int = 20) -> List[Dict[str, Any]]:
        results = []
        for _ in range(max_tasks):
            r = self.execute_next_task()
            if r is None:
                break
            results.append(r)
        return results

    # ── Background Daemon Controls ───────────────────────────────────────────
    def start_daemon(self, poll_interval_sec: float = 3.0) -> Dict[str, Any]:
        if self._daemon_thread and self._daemon_thread.is_alive():
            return {"daemon_running": True, "note": "后台算力探索线程已在运行"}
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                res = self.execute_next_task()
                if res is None:
                    self._stop_event.wait(poll_interval_sec)
                else:
                    self._stop_event.wait(0.2)

        self._daemon_thread = threading.Thread(target=_loop, name="CarbonComputeExplorer", daemon=True)
        self._daemon_thread.start()
        return {"daemon_running": True}

    def stop_daemon(self) -> Dict[str, Any]:
        self._stop_event.set()
        return {"daemon_running": False}

    def get_status_and_leaderboard(self, limit: int = 25) -> Dict[str, Any]:
        conn = self.hub._connect()
        try:
            counts = dict(conn.execute("SELECT status, count(*) FROM explorer_tasks GROUP BY status").fetchall())
            stage_counts = dict(conn.execute("SELECT stage, count(*) FROM explorer_tasks GROUP BY stage").fetchall())
            top_rows = conn.execute(
                "SELECT * FROM explorer_tasks WHERE status='DONE' AND config_json LIKE '%\"engine_version\": \"v2\"%' ORDER BY score DESC LIMIT ?",
                (limit,),
            ).fetchall()
            if not top_rows:
                top_rows = conn.execute(
                    "SELECT * FROM explorer_tasks WHERE status='DONE' ORDER BY score DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            pending_rows = conn.execute(
                "SELECT task_id, priority, stage, hypothesis_family, config_json, created_at "
                "FROM explorer_tasks WHERE status IN ('PENDING', 'RUNNING') ORDER BY priority ASC, created_at ASC LIMIT 15"
            ).fetchall()
            # Per-strategy v2 done count
            all_v2 = conn.execute(
                "SELECT config_json, status FROM explorer_tasks WHERE config_json LIKE '%\"engine_version\": \"v2\"%'"
            ).fetchall()
        finally:
            conn.close()

        by_strategy_counts: Dict[str, Dict[str, int]] = {}
        for r in all_v2:
            try:
                sid = json.loads(r["config_json"]).get("strategy_id", "csi_index_rebalance")
                d = by_strategy_counts.setdefault(sid, {"DONE": 0, "PENDING": 0, "RUNNING": 0, "ERROR": 0})
                d[r["status"]] = d.get(r["status"], 0) + 1
            except Exception:
                continue

        leaderboard = []
        for r in top_rows:
            res = json.loads(r["result_json"] or "{}")
            cfg = json.loads(r["config_json"])
            leaderboard.append(
                {
                    "task_id": r["task_id"],
                    "strategy_id": cfg.get("strategy_id", "csi_index_rebalance"),
                    "priority": r["priority"],
                    "stage": r["stage"],
                    "hypothesis_family": r["hypothesis_family"],
                    "score": r["score"],
                    "config": cfg,
                    "metrics": res.get("metrics", {}),
                    "verdict_label": (res.get("verdict") or {}).get("verdict_label", ""),
                    "plateau_bonus": res.get("plateau_bonus", 0.0),
                    "completed_at": r["completed_at"],
                }
            )

        queue_preview = [
            {
                "task_id": r["task_id"],
                "priority": r["priority"],
                "stage": r["stage"],
                "hypothesis_family": r["hypothesis_family"],
                "config": json.loads(r["config_json"]),
                "created_at": r["created_at"],
            }
            for r in pending_rows
        ]

        hb = self.get_worker_heartbeat()
        daemon_alive = bool((self._daemon_thread and self._daemon_thread.is_alive()) or self.is_external_worker_alive())
        pv_champ = None
        try:
            from carbon_quant.ml import get_pv_ml_researcher

            pv_champ = get_pv_ml_researcher().get_rebalance_champion_meta()
        except Exception:
            pv_champ = None
        return {
            "daemon_running": daemon_alive,
            "worker_info": {
                "parallel_workers": hb.get("workers", 1),
                "cpu_count": hb.get("cpu_count", os.cpu_count() or 1),
                "last_heartbeat": hb.get("iso", ""),
                "tasks_per_min": hb.get("tasks_per_min", 0.0),
            },
            "pv_ml_champion": pv_champ,
            "counts_by_status": counts,
            "counts_by_stage": stage_counts,
            "counts_by_strategy": by_strategy_counts,
            "strategy_scorecard": list(get_composer().get_strategy_scorecard().values()),
            "active_champion_weights": get_composer().get_active_weights(),
            "leaderboard": leaderboard,
            "queue_preview": queue_preview,
        }


_EXPLORER_SINGLETON: Optional[ComputeExplorerEngine] = None


def get_explorer_engine() -> ComputeExplorerEngine:
    global _EXPLORER_SINGLETON
    if _EXPLORER_SINGLETON is None:
        _EXPLORER_SINGLETON = ComputeExplorerEngine()
    return _EXPLORER_SINGLETON
