from __future__ import annotations

import atexit
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not os.environ.get("CARBON_QUANT_DB_PATH"):
    _tmp_db_dir = tempfile.mkdtemp(prefix="cq_rigor_db_")
    _tmp_db_file = Path(_tmp_db_dir) / "carbon_quant.db"
    _cfg_file = ROOT / "config" / "settings.yaml"
    _cfg_data_dir = (
        (yaml.safe_load(_cfg_file.read_text(encoding="utf-8")) or {}).get("system", {}).get("data_dir", "data_store")
        if _cfg_file.exists()
        else "data_store"
    )
    _src_db_dir = Path(_cfg_data_dir)
    if not _src_db_dir.is_absolute():
        _src_db_dir = ROOT / _src_db_dir
    _src_db_file = _src_db_dir / "carbon_quant.db"
    if _src_db_file.exists():
        _src_conn = sqlite3.connect(str(_src_db_file), timeout=30)
        _dst_conn = sqlite3.connect(str(_tmp_db_file), timeout=30)
        try:
            _src_conn.backup(_dst_conn)
        finally:
            _dst_conn.close()
            _src_conn.close()
    os.environ["CARBON_QUANT_DB_PATH"] = str(_tmp_db_file)
    atexit.register(lambda: shutil.rmtree(_tmp_db_dir, ignore_errors=True))

from fastapi.testclient import TestClient

from carbon_quant.api.app import app
from carbon_quant.backtest.metrics import compute_deflated_sharpe_ratio
from carbon_quant.config import get_settings
from carbon_quant.data.adapters import get_market_prefix, norm_ticker
from carbon_quant.data.validator import DataCrossValidator
from carbon_quant.factors.library import CrossSectionalFactorProcessor, FactorLibrary
from carbon_quant.universes import get_index_registry


class TestCarbonQuantRigor(unittest.TestCase):
    def test_ticker_normalization_and_index_ambiguity(self) -> None:
        self.assertEqual(norm_ticker("SH600519"), "600519")
        self.assertEqual(norm_ticker("300750.XSHE"), "300750")
        self.assertEqual(get_market_prefix("000300", is_index=True), "sh")
        self.assertEqual(get_market_prefix("000001", is_index=False), "sz")
        self.assertEqual(get_market_prefix("sh000001", is_index=False), "sh")
        with self.assertRaises(ValueError):
            norm_ticker("sh000300", stock_only=True)

    def test_csindex_free_float_tiering(self) -> None:
        # Official CSIndex tiering: <=15% ceil to 1%, (15%, 80%] ceil to 10%, >80% -> 100%
        self.assertAlmostEqual(FactorLibrary.csindex_free_float_ratio(0.112), 0.12)
        self.assertAlmostEqual(FactorLibrary.csindex_free_float_ratio(0.23), 0.30)
        self.assertAlmostEqual(FactorLibrary.csindex_free_float_ratio(0.84), 1.00)

    def test_cross_validator_reconcile_and_suspicious_detection(self) -> None:
        v = DataCrossValidator(price_tol_pct=0.35, vol_tol_pct=3.0)
        # Case 1: 3 sources agree (including STAR Market share volume alignment)
        rec_ok = v.reconcile_bar_across_sources(
            "688041",
            "2026-10-30",
            {
                "tdx_pack": {"close": 125.50, "volume_shares": 18450200},
                "tencent_kline": {"close": 125.50, "volume_shares": 18450200},
                "baostock": {"close": 125.50, "volume_shares": 18450200},
            },
        )
        self.assertEqual(rec_ok.status, "VERIFIED")

        # Case 2: 2 sources agree, 1 corrupted outlier -> RECONCILED via majority vote
        rec_fix = v.reconcile_bar_across_sources(
            "600519",
            "2026-10-30",
            {
                "tdx_pack": {"close": 1520.0, "volume_shares": 3200000},
                "tencent_kline": {"close": 1520.0, "volume_shares": 3200100},
                "corrupt_feed": {"close": 1690.0, "volume_shares": 3200000},
            },
        )
        self.assertEqual(rec_fix.status, "RECONCILED")
        self.assertAlmostEqual(rec_fix.reconciled_close or 0.0, 1520.0)

        # Case 3: 2 sources diverge sharply -> SUSPICIOUS
        rec_sus = v.reconcile_bar_across_sources(
            "002594",
            "2026-10-30",
            {
                "tdx_pack": {"close": 280.0, "volume_shares": 9000000},
                "tencent_kline": {"close": 295.0, "volume_shares": 9000000},
            },
        )
        self.assertEqual(rec_sus.status, "SUSPICIOUS")

    def test_deflated_sharpe_penalizes_multiple_testing(self) -> None:
        import numpy as np

        rng = np.random.default_rng(7)
        rets = rng.normal(0.0025, 0.012, size=80)
        sr = float(rets.mean() / rets.std(ddof=1))
        dsr_1 = compute_deflated_sharpe_ratio(rets, sr, n_trials=1)
        dsr_100 = compute_deflated_sharpe_ratio(rets, sr, n_trials=100)
        self.assertGreater(dsr_1, dsr_100)

    def test_cc_switch_default_profile_and_api_routes(self) -> None:
        settings = get_settings()
        profs = settings.load_llm_profiles()
        self.assertIn("default", profs)
        self.assertEqual(profs["default"].model, "gpt-6.2-sol")

        reg = get_index_registry()
        codes = {i["index_code"] for i in reg.list_indices()}
        self.assertTrue({"000300", "000905", "000852", "000688", "HSTECH", "NDX"}.issubset(codes))

        client = TestClient(app)
        r = client.get("/api/universes")
        self.assertEqual(r.status_code, 200)
        self.assertGreaterEqual(len(r.json()["strategies"]), 10)

        r_sc = client.get("/api/strategies/scorecard")
        self.assertEqual(r_sc.status_code, 200)
        cards = {c["strategy_id"]: c for c in r_sc.json()["strategy_scorecard"]}
        self.assertIn("index_weight_adjust", cards)
        self.assertIn("csi1000_rebalance_flow", cards)
        self.assertIn("calendar_style_rotation", cards)
        self.assertIn("dividend_fcf_quality", cards)
        self.assertIn("hstech_weight_cap", cards)
        self.assertIn("chip_concentration", cards)
        self.assertIn("pead_earnings_drift", cards)
        # Verify un-backtested satellite buyback weight is strictly capped below validated core strategies
        self.assertLess(cards["share_buyback_event"]["recommended_weight"], cards["csi1000_rebalance_flow"]["recommended_weight"])

    def test_unified_strategy_scorer_distinguishes_real_alpha_from_noise(self) -> None:
        from carbon_quant.backtest.multi_strategy import compute_unified_strategy_score

        strong = compute_unified_strategy_score(
            period_excess_rets=[0.015, 0.022, -0.004, 0.018, 0.031, 0.012, 0.025, 0.009, 0.014, 0.019],
            period_net_rets=[0.018, 0.025, -0.006, 0.020, 0.028, 0.010, 0.022, 0.011, 0.016, 0.020],
            hold_days=5.0,
            sample_size=200,
            recent_excess_mean=0.020,
            n_trials=20,
        )
        noise = compute_unified_strategy_score(
            period_excess_rets=[-0.012, 0.005, -0.018, 0.002, -0.009, -0.015, 0.004, -0.010, 0.001, -0.008],
            period_net_rets=[-0.015, 0.004, -0.020, 0.001, -0.011, -0.018, 0.002, -0.012, 0.000, -0.010],
            hold_days=20.0,
            sample_size=200,
            recent_excess_mean=-0.010,
            n_trials=20,
        )
        self.assertGreater(strong["scientific_score"], 75.0)
        self.assertLess(noise["scientific_score"], 40.0)
        self.assertGreater(strong["t_stat"], 3.0)

    def test_all_strategies_instantiate_and_follow_protocol(self) -> None:
        from carbon_quant.strategies import (
            BaseQuantStrategy,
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
        )

        for cls in (
            CSIRebalanceStrategy,
            CSI1000RebalanceFlowStrategy,
            CalendarStyleRotationStrategy,
            IndexWeightAdjustStrategy,
            DividendFCFQualityStrategy,
            HSTECHWeightCapStrategy,
            IPOSubNewContrarianStrategy,
            ChipConcentrationStrategy,
            PEADEarningsDriftStrategy,
            CrossSectionalMomentumStrategy,
            ShareBuybackEventStrategy,
            LLMSemanticCatalystStrategy,
        ):
            inst = cls()
            self.assertIsInstance(inst, BaseQuantStrategy)
            self.assertTrue(bool(inst.strategy_id))
            self.assertTrue(bool(inst.display_name))

    def test_recommendation_cache_instant_hit_and_slice(self) -> None:
        from carbon_quant.data import get_data_hub

        hub = get_data_hub()
        test_mode = "__unit_test_cache_mode__"
        sample_payload = {
            "weights_info": {"version_id": "test_v2"},
            "strategy_scorecard": [],
            "selection_mode": test_mode,
            "total_candidates": 3,
            "recommendations": [
                {"code": "600487", "final_score": 90.0},
                {"code": "002379", "final_score": 88.0},
                {"code": "688525", "final_score": 87.0},
            ],
        }
        ck = hub.make_recommendation_cache_key(test_mode, "000300,000905", True, 28)
        try:
            hub.upsert_recommendation_cache(
                selection_mode=test_mode,
                indices_key="000300,000905",
                enable_companion=True,
                top_k=28,
                weights_version_id="test_v2",
                trigger_reason="unit_test_warmup",
                market_session="TRADING_PM",
                compute_ms=12.5,
                payload=sample_payload,
            )
            # Exact key hit & smaller top_k slice fallback hit!
            hit = hub.get_recommendation_cache(test_mode, "000300,000905", True, 10)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit["trigger_reason"], "unit_test_warmup")
            self.assertEqual(len(hit["payload"]["recommendations"]), 3)

            client = TestClient(app)
            r_st = client.get("/api/signals/cache/status")
            self.assertEqual(r_st.status_code, 200)
            self.assertIn("cached_views", r_st.json())
            self.assertIn("policy", r_st.json())
        finally:
            with hub._db_lock:
                conn = hub._connect()
                try:
                    conn.execute("DELETE FROM recommendation_cache WHERE cache_key=?", (ck,))
                    conn.commit()
                finally:
                    conn.close()

    def test_auto_approval_version_dedup_and_sanity_guards(self) -> None:
        from carbon_quant.scoring import get_composer

        comp = get_composer()
        cur = comp.get_active_weights()
        # 1. Identical weights with same source must NOT mint a duplicate version_id!
        same = comp.update_weights(
            strategy_weights=cur["strategy_weights"],
            factor_weights=cur["factor_weights"],
            source=cur["source"],
        )
        self.assertEqual(same["version_id"], cur["version_id"])

        # 2. Corrupted NaN/negative weight must be rejected before touching SQLite!
        with self.assertRaises(ValueError):
            comp.update_weights(strategy_weights={"csi_index_rebalance": float("nan")})
        with self.assertRaises(ValueError):
            comp.update_weights(strategy_weights={"csi_index_rebalance": -0.5})

    def test_bidirectional_empirical_risk_penalty_overlay(self) -> None:
        import pandas as pd
        from carbon_quant.data.hub import DataHub
        from carbon_quant.scoring import EmpiricalRiskPenaltyEngine
        from carbon_quant.strategies.csi_rebalance import CSIRebalanceStrategy

        # 1. Strict PIT published mutual-fund quarter (zero look-ahead)
        self.assertEqual(DataHub.latest_published_fund_quarter("2026-11-19"), "2026-09-30")
        self.assertEqual(DataHub.latest_published_fund_quarter("2026-10-15"), "2026-06-30")
        self.assertEqual(DataHub.latest_published_fund_quarter("2026-05-10"), "2026-03-31")
        self.assertEqual(DataHub.latest_published_fund_quarter("2026-03-10"), "2025-12-31")
        self.assertEqual(DataHub.latest_published_fund_quarter("2026-01-15"), "2025-09-30")

        # 2. Regime-aware penalty engine (event_rebalance cap 8.5 vs general_multifactor cap 12.0)
        eng = EmpiricalRiskPenaltyEngine()
        res = eng.evaluate_batch(
            ["600487", "002379", "HSTECH", "510300"],
            strategy_regime_map={"600487": "csi_index_rebalance", "002379": "dividend_fcf_quality"},
            allow_live_fund_fetch=False,
        )
        self.assertIn("600487", res)
        self.assertIn("002379", res)
        self.assertNotIn("HSTECH", res)
        self.assertNotIn("510300", res)
        self.assertEqual(res["600487"]["regime"], "event_rebalance")
        self.assertEqual(res["002379"]["regime"], "general_multifactor")
        self.assertLessEqual(float(res["600487"]["total_penalty"]), EmpiricalRiskPenaltyEngine.MAX_EVENT_PENALTY)
        self.assertLessEqual(float(res["002379"]["total_penalty"]), EmpiricalRiskPenaltyEngine.MAX_GENERAL_PENALTY)

        # 3. Deterministic 240-vacuum vacancy arithmetic (261 kept + 24 in <=240 -> 30 cap -> 6 vacuum slots in 241..300)
        rows = []
        for i in range(1, 262):
            rows.append({"code": f"600{i:03d}", "in_300_before": 1, "pass_liq_300": True, "rank_300": float(i), "is_profitable_pit": 1})
        for i in range(1, 25):
            rows.append({"code": f"002{i:03d}", "in_300_before": 0, "pass_liq_300": True, "rank_300": float(200 + i), "is_profitable_pit": 1})
        for i in range(1, 10):
            rows.append({"code": f"300{i:03d}", "in_300_before": 0, "pass_liq_300": True, "rank_300": float(240 + i), "is_profitable_pit": 1})
        ann = CSIRebalanceStrategy._annotate_240_vacuum(pd.DataFrame(rows))
        self.assertEqual(int(ann["vacuum_slots_open"].iloc[0]), 6)
        self.assertEqual(int(ann["is_240_vacuum"].sum()), 6)
        self.assertEqual(int(ann["det_slot_300"].sum()), 30)

    def test_pv_ml_feature_builder_and_blend_model(self) -> None:
        import math
        import numpy as np
        from carbon_quant.ml.pv_alpha_engine import (
            PV_FEATURE_COLS,
            PV_FEATURE_GROUPS,
            PriceVolumeFeatureBuilder,
            _BlendModel,
            _HuberRidgeBlend,
        )

        rng = np.random.default_rng(123)
        n = 200
        rets = rng.normal(0.0005, 0.022, size=n)
        close = 20.0 * np.cumprod(1.0 + rets)
        pre = np.concatenate(([20.0], close[:-1]))
        open_ = pre * (1.0 + rng.normal(0.0, 0.005, size=n))
        high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.01, size=n)))
        low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.01, size=n)))
        amt = rng.uniform(1e8, 5e8, size=n)
        turn = rng.uniform(0.8, 4.5, size=n)

        feats = PriceVolumeFeatureBuilder.compute_from_arrays(open_, high, low, close, pre, amt, turn)
        self.assertIsNotNone(feats)
        assert feats is not None
        self.assertEqual(set(feats.keys()), set(PV_FEATURE_COLS))
        self.assertTrue(all(math.isfinite(v) for v in feats.values()))
        self.assertIn("smooth_reversal_liquidity", PV_FEATURE_GROUPS)
        self.assertIn("smooth_compact_5", PV_FEATURE_GROUPS)

        # Synthetic 119->120->121 peak-expiry cliff guard: when an old +25% peak exits the 120d window
        # while the stock stays completely flat, hard dd120 jumps massively whereas smooth dd_band stays gentle!
        c_flat = np.full(180, 10.0)
        c_flat[59] = 12.5  # Exactly 120 bars before index 178 -> inside 120d on day 178, drops out on day 179!
        p_flat = np.concatenate(([10.0], c_flat[:-1]))
        f_d1 = PriceVolumeFeatureBuilder.compute_from_arrays(c_flat[:-1], c_flat[:-1], c_flat[:-1], c_flat[:-1], p_flat[:-1], np.full(179, 2e8), np.full(179, 1.5))
        f_d2 = PriceVolumeFeatureBuilder.compute_from_arrays(c_flat, c_flat, c_flat, c_flat, p_flat, np.full(180, 2e8), np.full(180, 1.5))
        assert f_d1 is not None and f_d2 is not None
        jump_dd120 = abs(f_d2["dd120"] - f_d1["dd120"])
        jump_ddband = abs(f_d2["dd_band"] - f_d1["dd_band"])
        self.assertGreater(jump_dd120, 0.15)
        self.assertLess(jump_ddband, 0.03)

        X = rng.normal(0, 1, size=(120, len(PV_FEATURE_COLS)))
        y = -0.03 * X[:, 0] + 0.02 * X[:, 6] + rng.normal(0, 0.05, size=120)
        bm = _BlendModel(reg_strength=30.0).fit(X, y)
        preds = bm.predict(X[:10])
        self.assertEqual(len(preds), 10)
        self.assertTrue(all(math.isfinite(float(p)) for p in preds))

        hr = _HuberRidgeBlend(reg_strength=150.0).fit(X, y)
        preds_hr = hr.predict(X[:10])
        self.assertEqual(len(preds_hr), 10)
        self.assertTrue(all(math.isfinite(float(p)) for p in preds_hr))

    def test_event_exit_advisor_disables_price_stop_loss(self) -> None:
        from unittest.mock import patch
        from carbon_quant.monitor.exit_advisor import RealTimeExitAdvisor

        adv = RealTimeExitAdvisor()
        p_ev = adv.add_position(
            code="002080",
            name="中材科技",
            entry_price=100.0,
            entry_date="2026-11-10",
            strategy_id="csi_index_rebalance",
            event_type="FRESH_CSI300_ADD",
            target_exit_date="2026-12-11",
            expected_peak_window="E-2~E-0",
            stop_loss_pct=-6.5,  # Even legacy stored stop-loss must NOT fire on event inclusion!
            take_profit_pct=14.0,
        )
        p_mom = adv.add_position(
            code="600519",
            name="贵州茅台",
            entry_price=100.0,
            entry_date="2026-11-10",
            strategy_id="momentum_rs_breakout",
            event_type="MOMENTUM",
            target_exit_date="2026-12-11",
            expected_peak_window="20d",
            stop_loss_pct=-5.5,
            take_profit_pct=14.0,
        )
        fake_quotes = {
            "002080": {"price": 88.0, "last_close": 90.0, "change_pct": -2.2, "vol_ratio": 1.1, "high": 90.5, "low": 87.5},
            "600519": {"price": 93.0, "last_close": 95.0, "change_pct": -2.1, "vol_ratio": 1.0, "high": 95.5, "low": 92.8},
            "000300": {"price": 4000.0, "last_close": 4000.0, "change_pct": 0.0},
            "000905": {"price": 6000.0, "last_close": 6000.0, "change_pct": 0.0},
        }
        try:
            with patch.object(adv.hub, "get_live_quotes", side_effect=lambda codes, **kw: {c: fake_quotes.get(c, {}) for c in codes}):
                res = adv.evaluate_all_positions(as_of_date="2026-11-19")
            by_id = {p["position_id"]: p for p in res["positions"]}
            self.assertEqual(by_id[p_ev["position_id"]]["action_code"], "HOLD_ON_TRACK")
            self.assertEqual(by_id[p_mom["position_id"]]["action_code"], "STOP_LOSS_EXIT")
        finally:
            adv.remove_position(p_ev["position_id"])
            adv.remove_position(p_mom["position_id"])

    def test_score_strictly_coupled_to_unified_total_expected_excess(self) -> None:
        from unittest.mock import patch
        from carbon_quant.scoring.composer import MultiStrategyComposer
        from carbon_quant.strategies.base import SellPlan, StrategySignal

        comp = MultiStrategyComposer()
        sp = SellPlan(
            expected_peak_window="E-2~E-0",
            target_exit_date="2026-12-11",
            expected_holding_days=12,
            take_profit_pct=14.0,
            stop_loss_pct=0.0,
            time_stop_rule="E-0 exit",
            crowding_exit_rule="none",
        )
        s_hi = StrategySignal(
            code="001248", name="华润新能源", market="SZ", strategy_id="csi_index_rebalance",
            index_code="000300", event_type="FRESH_CSI300_ADD", direction="BUY",
            consensus_tier="DEEP_CONSENSUS", quant_score=80.0, inclusion_prob=0.93, confidence=0.9,
            current_price=10.0, admc_yi=1686.0, adv20_yi=2.7, est_weight_delta_pct=0.5,
            net_passive_flow_yi=1.2, flow_impact_days=0.45, expected_return_pct=4.45,
            capital_annualized_return_pct=90.0, as_of_date="2026-11-19", entry_window="pre",
            sell_plan=sp, factor_scores={}, rationale="hi", extra={},
        )
        s_lo = StrategySignal(
            code="601231", name="环旭电子", market="SH", strategy_id="csi_index_rebalance",
            index_code="000300", event_type="FRESH_CSI300_ADD", direction="BUY",
            consensus_tier="VACUUM_240_SLOT", quant_score=95.0, inclusion_prob=0.56, confidence=0.7,
            current_price=15.0, admc_yi=728.0, adv20_yi=5.7, est_weight_delta_pct=0.3,
            net_passive_flow_yi=4.8, flow_impact_days=0.84, expected_return_pct=1.88,
            capital_annualized_return_pct=40.0, as_of_date="2026-11-19", entry_window="post",
            sell_plan=sp, factor_scores={}, rationale="lo", extra={},
        )
        fake_risk = {
            "001248": {"regime": "event_rebalance", "total_penalty": 0.0, "penalties": [], "fund_crowding": None},
            "601231": {"regime": "event_rebalance", "total_penalty": 2.0, "penalties": [{"short": "拥挤", "deduct": 2.0}], "fund_crowding": None},
        }
        fake_pv = {
            "001248": {"pv_ml_adj": 1.0, "pv_ml_zscore": 0.5, "oos_rank_ic": 0.2, "drivers": ["深回撤利多"]},
            "601231": {"pv_ml_adj": 2.0, "pv_ml_zscore": 0.9, "oos_rank_ic": 0.2, "drivers": ["量价正相关"]},
        }
        with patch.object(comp.rebalance_strat, "generate_cycle_signals", return_value=[s_hi, s_lo]), \
             patch.object(comp.risk_overlay, "evaluate_batch", return_value=fake_risk), \
             patch("carbon_quant.ml.get_pv_ml_researcher") as mock_pv:
            mock_pv.return_value.get_rebalance_champion_meta.return_value = {"model_type": "ridge", "oos_rank_ic": 0.2}
            mock_pv.return_value.score_live_rebalance_candidates.return_value = fake_pv
            out = comp.build_recommendations(enable_companion_strategies=False, top_k=10)

        recs = out["recommendations"]
        self.assertEqual(len(recs), 2)
        # Higher total expected excess MUST strictly outscore lower expected excess even if raw quant_score differed!
        self.assertEqual(recs[0]["code"], "001248")
        self.assertGreater(recs[0]["expected_return_pct"], recs[1]["expected_return_pct"])
        self.assertGreater(recs[0]["final_score"], recs[1]["final_score"])
        for r in recs:
            bd_sum = round(sum(float(x["delta_pct"]) for x in r["expected_return_breakdown"]), 2)
            self.assertAlmostEqual(bd_sum, float(r["expected_return_pct"]), places=2)

    def test_post_close_and_non_trading_day_action_rollover(self) -> None:
        from datetime import datetime, timedelta, timezone
        from carbon_quant.data import get_data_hub
        from carbon_quant.scoring import get_composer

        hub = get_data_hub()
        comp = get_composer()
        bj = timezone(timedelta(hours=8))

        # 1. Open trading day BEFORE 15:00 BJ -> targets TODAY
        ctx_intraday = hub.resolve_action_trading_context(
            now_utc=datetime(2026, 11, 19, 14, 30, tzinfo=bj).astimezone(timezone.utc)
        )
        self.assertTrue(ctx_intraday["is_today_trading_day"])
        self.assertEqual(ctx_intraday["market_session"], "TRADING_PM")
        self.assertEqual(ctx_intraday["target_action_date"], "2026-11-19")
        self.assertFalse(ctx_intraday["is_next_trading_day_preview"])
        self.assertEqual(ctx_intraday["action_scope_label"], "今日")

        # 2. Open trading day AFTER 15:00 BJ -> rolls to NEXT trading day (Fri 11-20)
        ctx_post = hub.resolve_action_trading_context(
            now_utc=datetime(2026, 11, 19, 15, 5, tzinfo=bj).astimezone(timezone.utc)
        )
        self.assertEqual(ctx_post["market_session"], "POST_CLOSE")
        self.assertEqual(ctx_post["target_action_date"], "2026-11-20")
        self.assertTrue(ctx_post["is_next_trading_day_preview"])
        self.assertEqual(ctx_post["target_mode"], "POST_CLOSE_NEXT_DAY")
        self.assertEqual(ctx_post["action_scope_label"], "下个交易日")

        # 3. Friday AFTER 15:00 BJ -> skips Saturday & Sunday to Monday 11-23
        ctx_fri_post = hub.resolve_action_trading_context(
            now_utc=datetime(2026, 11, 20, 15, 10, tzinfo=bj).astimezone(timezone.utc)
        )
        self.assertEqual(ctx_fri_post["target_action_date"], "2026-11-23")
        self.assertEqual(ctx_fri_post["non_trading_days_skipped"], ["2026-11-21", "2026-11-22"])

        # 4. Weekend (Saturday) -> WEEKEND_OFF, targets Monday 11-23
        ctx_sat = hub.resolve_action_trading_context(
            now_utc=datetime(2026, 11, 21, 10, 0, tzinfo=bj).astimezone(timezone.utc)
        )
        self.assertFalse(ctx_sat["is_today_trading_day"])
        self.assertEqual(ctx_sat["market_session"], "WEEKEND_OFF")
        self.assertEqual(ctx_sat["target_mode"], "WEEKEND_NEXT_DAY")
        self.assertEqual(ctx_sat["target_action_date"], "2026-11-23")

        # 5. China statutory holiday on a weekday (National Day 2026-10-01 Thursday) -> HOLIDAY_OFF & skips full break
        ctx_hol = hub.resolve_action_trading_context(
            now_utc=datetime(2026, 10, 1, 10, 0, tzinfo=bj).astimezone(timezone.utc)
        )
        self.assertFalse(ctx_hol["is_today_trading_day"])
        self.assertEqual(ctx_hol["market_session"], "HOLIDAY_OFF")
        self.assertEqual(ctx_hol["target_mode"], "HOLIDAY_NEXT_DAY")
        self.assertGreater(ctx_hol["target_action_date"], "2026-10-07")
        self.assertGreaterEqual(ctx_hol["non_trading_days_skipped_count"], 7)

        # 6. Playbook stage transitions cleanly at 15:00 on Announce Day (11-27) & E-0 Day (12-11)
        pb_ann_pre = comp._build_daily_action_playbook(
            [], now_utc=datetime(2026, 11, 27, 14, 30, tzinfo=bj).astimezone(timezone.utc)
        )
        pb_ann_post = comp._build_daily_action_playbook(
            [], now_utc=datetime(2026, 11, 27, 15, 5, tzinfo=bj).astimezone(timezone.utc)
        )
        self.assertEqual(pb_ann_pre["stage_code"], "PHASE_1_PRE_ANNOUNCE_AMBUSH")
        self.assertEqual(pb_ann_pre["target_action_date"], "2026-11-27")
        self.assertEqual(pb_ann_post["stage_code"], "PHASE_2_ANNOUNCE_SNIPE")
        self.assertEqual(pb_ann_post["target_action_date"], "2026-11-30")

        pb_e0_pre = comp._build_daily_action_playbook(
            [], now_utc=datetime(2026, 12, 11, 14, 30, tzinfo=bj).astimezone(timezone.utc)
        )
        pb_e0_post = comp._build_daily_action_playbook(
            [], now_utc=datetime(2026, 12, 11, 15, 5, tzinfo=bj).astimezone(timezone.utc)
        )
        self.assertEqual(pb_e0_pre["stage_code"], "PHASE_4_HARVEST_EXIT")
        self.assertEqual(pb_e0_post["stage_code"], "PHASE_5_POST_EFFECTIVE_REST")
        self.assertEqual(pb_e0_post["target_action_date"], "2026-12-14")

    def test_multi_index_weight_adjustment_monitor_ashare_and_hk_connect(self) -> None:
        import pandas as pd
        from unittest.mock import patch
        from carbon_quant.monitor import IndexWeightMonitor

        reg = get_index_registry()
        enabled_codes = {i["index_code"] for i in reg.list_indices(enabled_only=True)}
        self.assertTrue(
            {"000300", "000510", "000905", "000852", "000688", "399006", "000016", "H30269", "000922",
             "HSTECH", "HSI", "HSCEI", "931637", "931573", "HSCI_CONNECT", "MSCI_CHINA", "FTSE_A50"}.issubset(enabled_codes)
        )
        self.assertNotIn("NDX", enabled_codes)

        # Test exact cap-breach + Top-5 concentration detection on mock 000688 (科创50: 10% single / 40% Top5)
        mon = IndexWeightMonitor()
        mock_w = pd.DataFrame([
            {"date": "2026-10-30", "index_code": "000688", "code": "688256", "name": "寒武纪", "exchange": "SH", "weight_pct": 11.20},
            {"date": "2026-10-30", "index_code": "000688", "code": "688981", "name": "中芯国际", "exchange": "SH", "weight_pct": 8.60},
            {"date": "2026-10-30", "index_code": "000688", "code": "688008", "name": "澜起科技", "exchange": "SH", "weight_pct": 7.90},
            {"date": "2026-10-30", "index_code": "000688", "code": "688012", "name": "中微公司", "exchange": "SH", "weight_pct": 7.10},
            {"date": "2026-10-30", "index_code": "000688", "code": "688041", "name": "海光信息", "exchange": "SH", "weight_pct": 6.80},
        ])
        with patch.object(mon.hub, "get_index_weights_current", return_value=mock_w):
            diag = mon._analyze_official_weights(reg.get("000688"), passive_aum_yi=2500.0)
        self.assertEqual(len(diag["cap_breaches"]), 1)
        self.assertEqual(diag["cap_breaches"][0]["code"], "688256")
        self.assertAlmostEqual(diag["cap_breaches"][0]["est_passive_flow_yi"], -30.0, places=1)
        self.assertTrue(diag["top5_breach"])
        self.assertAlmostEqual(diag["top5_weight_pct"], 41.6, places=1)

        # Verify API endpoint filters cleanly to A-share & HK Stock Connect only (no US_EQUITY)
        from carbon_quant.monitor import get_index_weight_monitor

        singleton_mon = get_index_weight_monitor()
        singleton_mon._mem_cache.clear()
        client = TestClient(app)
        with patch.object(singleton_mon.hub, "get_index_weights_current", return_value=mock_w), \
             patch.object(singleton_mon.hub, "get_total_passive_aum_by_index", return_value={"HSTECH": {"etf_aum_yi": 1200.0, "offshore_passive_yi": 1250.0, "total_passive_aum_yi": 2666.0}}):
            r_hk = client.get("/api/monitor/index-weights?market_scope=HK_CONNECT")
        singleton_mon._mem_cache.clear()
        self.assertEqual(r_hk.status_code, 200)
        body = r_hk.json()
        self.assertGreaterEqual(body["total_monitored_indices"], 6)
        self.assertTrue(all(x["market_scope"] in ("HK_CONNECT", "CN_HK_CROSS") for x in body["indices"]))
        hk_codes = {x["index_code"] for x in body["indices"]}
        self.assertTrue({"HSTECH", "HSI", "HSCEI", "931637", "931573", "HSCI_CONNECT", "MSCI_CHINA"}.issubset(hk_codes))

    @staticmethod
    def _snapshot_autopilot_tables(hub) -> dict:
        tables = (
            "portfolio_positions",
            "portfolio_cash_locks",
            "autopilot_trades",
            "autopilot_nav_daily",
            "strategy_track_positions",
            "strategy_track_trades",
            "strategy_track_nav_daily",
        )
        snap = {}
        with hub._db_lock:
            conn = hub._connect()
            try:
                for tbl in tables:
                    snap[tbl] = [dict(r) for r in conn.execute(f"SELECT * FROM {tbl}").fetchall()]
            finally:
                conn.close()
        return snap

    @staticmethod
    def _restore_autopilot_tables(hub, snap: dict) -> None:
        tables = (
            "portfolio_positions",
            "portfolio_cash_locks",
            "autopilot_trades",
            "autopilot_nav_daily",
            "strategy_track_positions",
            "strategy_track_trades",
            "strategy_track_nav_daily",
        )
        with hub._db_lock:
            conn = hub._connect()
            try:
                for tbl in tables:
                    conn.execute(f"DELETE FROM {tbl}")
                    rows = snap.get(tbl) or []
                    if rows:
                        cols = list(rows[0].keys())
                        ph = ",".join("?" for _ in cols)
                        col_sql = ",".join(cols)
                        conn.executemany(
                            f"INSERT INTO {tbl} ({col_sql}) VALUES ({ph})",
                            [tuple(r[c] for c in cols) for r in rows],
                        )
                conn.commit()
            finally:
                conn.close()

    def test_portfolio_order_engine_t2_hk_lock_and_no_action_state_machine(self) -> None:
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        from carbon_quant.monitor import PortfolioOrderEngine

        eng = PortfolioOrderEngine()
        bj = timezone(timedelta(hours=8))
        # Snapshot ALL autopilot SQLite tables so production history is 100% preserved!
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        sample_recs = [
            {"code": "001248", "name": "华润新能源", "strategy_id": "csi_index_rebalance", "index_code": "000300", "consensus_tier": "DEEP_CONSENSUS", "direction": "STRONG_BUY", "inclusion_prob": 0.93, "expected_return_pct": 4.30, "final_score": 86.4, "current_price": 10.21, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD"},
            {"code": "002080", "name": "中材科技", "strategy_id": "csi_index_rebalance", "index_code": "000300", "consensus_tier": "DEEP_CONSENSUS", "direction": "STRONG_BUY", "inclusion_prob": 0.82, "expected_return_pct": 4.23, "final_score": 85.8, "current_price": 30.29, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD"},
            {"code": "002379", "name": "宏桥控股", "strategy_id": "csi_index_rebalance", "index_code": "000300", "consensus_tier": "DEEP_CONSENSUS", "direction": "STRONG_BUY", "inclusion_prob": 0.94, "expected_return_pct": 4.09, "final_score": 84.7, "current_price": 12.93, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD"},
            {"code": "688729", "name": "屹唐股份", "strategy_id": "csi_index_rebalance", "index_code": "000300", "consensus_tier": "NON_CONSENSUS_SWEET_SPOT", "direction": "STRONG_BUY", "inclusion_prob": 0.77, "expected_return_pct": 4.05, "final_score": 84.6, "current_price": 21.58, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD"},
            {"code": "688249", "name": "晶合集成", "strategy_id": "csi_index_rebalance", "index_code": "000300", "consensus_tier": "VACUUM_240_SLOT", "direction": "BUY", "inclusion_prob": 0.71, "expected_return_pct": 2.78, "final_score": 74.9, "current_price": 29.98, "risk_penalty": 1.0, "event_type": "FRESH_CSI300_ADD"},
        ]
        mock_quotes = {
            "001248": {"open": 10.11, "price": 9.97, "last_close": 10.21},
            "002080": {"open": 29.64, "price": 30.06, "last_close": 30.29},
            "002379": {"open": 12.75, "price": 12.65, "last_close": 12.93},
            "688729": {"open": 20.98, "price": 20.35, "last_close": 21.58},
            "688249": {"open": 29.44, "price": 28.20, "last_close": 29.98},
            "000300": {"open": 3925.74, "price": 3954.57, "last_close": 3984.84},
            "000001": {"open": 3527.30, "price": 3533.79, "last_close": 3577.62},
        }
        mock_idx_map = {
            "000300": {"2026-11-19": 3984.84, "2026-11-20": 3954.57},
            "000001": {"2026-11-19": 3577.62, "2026-11-20": 3533.79},
        }
        try:
            eng.reset_portfolio(clear_autopilot_history=True)
            with patch.object(eng.hub, "get_live_quotes", side_effect=lambda codes, is_index=False: {c: mock_quotes[c] for c in codes if c in mock_quotes}), \
                 patch.object(eng.hub, "get_index_close_map", side_effect=lambda code, dates, **kw: {d: mock_idx_map[code][d] for d in dates if d in mock_idx_map.get(code, {})}):
                # 1. Thu 2026-11-19 22:00 BJ -> seeds Day-0 baseline on 2026-11-19 & generates 70% BUY orders for Fri 2026-11-20
                sheet1 = eng.build_daily_order_sheet(sample_recs, now_utc=datetime(2026, 11, 19, 22, 0, tzinfo=bj).astimezone(timezone.utc))
                self.assertTrue(sheet1["has_action"])
                self.assertTrue(sheet1["autopilot_mode"])
                self.assertEqual(sheet1["target_action_date"], "2026-11-20")
                self.assertEqual(len(sheet1["buy_orders"]), 4)
                self.assertAlmostEqual(sum(b["buy_weight_pct"] for b in sheet1["buy_orders"]), 70.0, places=1)
                self.assertAlmostEqual(sheet1["cash_summary"]["ashare_available_cash_after_pct"], 30.0, places=1)
                # Verify new required columns: 预计资金占用 & 预计年化收益率
                for bo in sheet1["buy_orders"]:
                    self.assertEqual(bo["expected_holding_days"], 15)
                    self.assertIn("15 交易日", bo["capital_occupancy_label"])
                    self.assertGreater(bo["capital_annualized_return_pct"], 40.0)
                    self.assertGreater(bo["expected_return_pct"], 2.0)

                # 2. Fri 2026-11-20 16:00 BJ (post-close) -> ZERO manual confirmation needed!
                # System automatically settles Fri's orders, logs 4 trades + NAV point, and emits NO_ACTION for Mon 2026-11-23!
                sheet2 = eng.build_daily_order_sheet(sample_recs, now_utc=datetime(2026, 11, 20, 16, 0, tzinfo=bj).astimezone(timezone.utc))
                self.assertFalse(sheet2["has_action"])
                self.assertEqual(sheet2["verdict_code"], "NO_ACTION")
                self.assertEqual(sheet2["target_action_date"], "2026-11-23")
                self.assertEqual(len(sheet2["hold_positions"]), 4)
                # NO_ACTION day MUST expose rich target holding advice (all 4 mandatory fields + catchup guidance)
                for hp in sheet2["hold_positions"]:
                    self.assertGreaterEqual(float(hp["quant_score"]), 12.0)
                    self.assertLessEqual(float(hp["quant_score"]), 98.0)
                    self.assertGreater(float(hp["weight_pct"]), 0.0)
                    self.assertIn("ref_amount_100w_wan", hp)
                    self.assertTrue(bool(hp.get("return_interval_label")))
                    self.assertTrue(bool(hp.get("catchup_advice")))
                    self.assertTrue(bool(hp.get("timing_note")))
                    self.assertTrue(bool(hp.get("strategy_label")))
                # Descending quant_score order on hold_positions
                for i in range(len(sheet2["hold_positions"]) - 1):
                    self.assertGreaterEqual(float(sheet2["hold_positions"][i]["quant_score"]), float(sheet2["hold_positions"][i + 1]["quant_score"]))

                # Idempotency check: calling post-close settlement a second time on same day does NOT duplicate trades!
                res_dup = eng.settle_completed_trading_day(sample_recs, now_utc=datetime(2026, 11, 20, 16, 30, tzinfo=bj).astimezone(timezone.utc))
                self.assertIsNone(res_dup)
                perf = eng.get_autopilot_performance(now_utc=datetime(2026, 11, 20, 16, 30, tzinfo=bj).astimezone(timezone.utc))
                self.assertEqual(perf["metrics"]["total_trades_count"], 4)
                self.assertEqual(len(perf["nav_curve"]), 2)
                self.assertEqual(len(perf["current_holdings"]), 4)
                # Mark-to-market open->close drift adjusts 70.0% initial cash deployment to ~69.82% (#07)
                self.assertAlmostEqual(perf["metrics"]["invested_pct"], 69.82, places=1)
                self.assertGreater(perf["metrics"]["invested_pct"], 68.5)
                self.assertLess(perf["metrics"]["invested_pct"], 71.5)
                # Verify BOTH CSI 300 (-0.76%) and SSE Composite (-1.23%) benchmarks are exact!
                self.assertAlmostEqual(perf["metrics"]["hs300_return_pct"], -0.76, places=1)
                self.assertAlmostEqual(perf["metrics"]["sh_index_return_pct"], -1.23, places=1)
                self.assertIn("sh_index_nav", perf["nav_curve"][-1])
                self.assertIn("excess_sh_nav", perf["nav_curve"][-1])
                # Verify realistic OPEN-price execution honestly books Day-1 open->close loss for 4 equal-weighted picks (-0.69%), NOT -0.03%!
                self.assertAlmostEqual(perf["metrics"]["total_return_pct"], -0.69, places=1)
                self.assertAlmostEqual(perf["metrics"]["current_nav"], 0.9931, places=3)
                h_by_code = {h["code"]: h for h in perf["current_holdings"]}
                self.assertAlmostEqual(h_by_code["001248"]["entry_price"], 10.11, places=2)
                self.assertAlmostEqual(h_by_code["688729"]["entry_price"], 20.98, places=2)
                self.assertAlmostEqual(h_by_code["688729"]["pnl_pct"], -3.00, places=1)
                self.assertAlmostEqual(h_by_code["002080"]["pnl_pct"], 1.42, places=1)

            # 3. Hong Kong Stock Connect T+2 Cross-Market Cash Lock verification
            eng.reset_portfolio(clear_autopilot_history=True)
            eng.upsert_position(code="00981.HK", name="中芯国际", weight_pct=40.0, market="HK_CONNECT", entry_date="2026-11-25", strategy_id="hstech_weight_cap", planned_exit_date="2026-12-04")
            eng.remove_position("00981.HK", sell_date="2026-12-04")
            st_t1 = eng.get_portfolio_state("2026-12-07")  # Monday = T+1 -> STILL LOCKED from buying A-shares!
            self.assertAlmostEqual(st_t1["hk_t2_locked_cash_pct"], 40.0, places=1)
            self.assertAlmostEqual(st_t1["ashare_available_cash_pct"], 60.0, places=1)
            st_t2 = eng.get_portfolio_state("2026-12-08")  # Tuesday = T+2 -> UNLOCKED!
            self.assertAlmostEqual(st_t2["hk_t2_locked_cash_pct"], 0.0, places=1)
            self.assertAlmostEqual(st_t2["ashare_available_cash_pct"], 100.0, places=1)

            # 4. API endpoint `/api/portfolio/performance` check
            from carbon_quant.scoring import get_composer
            client = TestClient(app)
            with patch.object(eng.hub, "get_live_quotes", side_effect=lambda codes, is_index=False: {c: mock_quotes[c] for c in codes if c in mock_quotes}), \
                 patch.object(eng.hub, "get_index_close_map", side_effect=lambda code, dates, **kw: {d: mock_idx_map[code][d] for d in dates if d in mock_idx_map.get(code, {})}), \
                 patch.object(get_composer(), "get_recommendations_cached", return_value={"recommendations": sample_recs}):
                r_perf = client.get("/api/portfolio/performance?force_refresh=true")
            self.assertEqual(r_perf.status_code, 200)
            p_body = r_perf.json()
            self.assertIn("metrics", p_body)
            self.assertIn("sh_index_return_pct", p_body["metrics"])
            self.assertIn("nav_curve", p_body)
            self.assertIn("current_holdings", p_body)
            self.assertIn("trade_history", p_body)
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

    def test_benchmark_intraday_baseline_bug_prevented_and_corrupted_history_repaired(self) -> None:
        """Regression guard: Day-0 baseline seeded intraday NEVER stores Day T intraday price as Day T-1 close, and corrupted CSI300 rows auto-repair with SSE Composite backfill."""
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        from carbon_quant.monitor import PortfolioOrderEngine

        eng = PortfolioOrderEngine()
        bj = timezone(timedelta(hours=8))
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        try:
            # Case A: Intraday seeding at 2026-11-20 11:41 BJ for base_date=2026-11-19 when CSI300 is 3916.96 intraday (last_close=3984.84)
            eng.reset_portfolio(clear_autopilot_history=True)
            intraday_q = {
                "000300": {"price": 3916.96, "last_close": 3984.84, "quote_time": "20261120114100"},
                "000001": {"price": 3510.10, "last_close": 3577.62, "quote_time": "20261120114100"},
            }
            with patch.object(eng.hub, "get_index_close_map", return_value={}), \
                 patch.object(eng.hub, "get_live_quotes", side_effect=lambda codes, is_index=False: {c: intraday_q[c] for c in codes if c in intraday_q}):
                row0 = eng._ensure_inception_baseline(
                    "2026-11-19",
                    now_utc=datetime(2026, 11, 20, 11, 41, tzinfo=bj).astimezone(timezone.utc),
                )
            self.assertAlmostEqual(float(row0["hs300_close"]), 3984.84, places=2)
            self.assertAlmostEqual(float(row0["sh_index_close"]), 3577.62, places=2)

            # Case B: Pre-existing corrupted DB rows (11-19 stored intraday 3916.96 -> 11-20 showed bogus +0.96%, no SSE data)
            eng.reset_portfolio(clear_autopilot_history=True)
            with eng.hub._db_lock:
                conn = eng.hub._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO autopilot_nav_daily (
                            trade_date, nav, hs300_nav, excess_nav, daily_ret_pct, hs300_ret_pct,
                            invested_pct, ashare_cash_pct, hk_t2_locked_cash_pct, hs300_close,
                            sh_index_nav, sh_index_ret_pct, sh_index_close, excess_sh_nav,
                            trades_count, positions_json, updated_at
                        ) VALUES
                            ('2026-11-19', 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 100.0, 0.0, 3916.96, 1.0, 0.0, 0.0, 1.0, 0, '[]', '2026-11-20T03:41:00Z'),
                            ('2026-11-20', 0.99965, 1.009602, 0.990143, -0.035, 0.96, 70.0, 30.0, 0.0, 3954.57, 1.0, 0.0, 0.0, 1.0, 5, '[]', '2026-11-20T07:02:00Z')
                        """
                    )
                    conn.commit()
                finally:
                    conn.close()

            auth_map = {
                "000300": {"2026-11-19": 3984.84, "2026-11-20": 3954.57},
                "000001": {"2026-11-19": 3577.62, "2026-11-20": 3533.79},
            }
            close_q = {
                "000300": {"price": 3954.57, "last_close": 3984.84, "quote_time": "20261120161409"},
                "000001": {"price": 3533.79, "last_close": 3577.62, "quote_time": "20261120161427"},
            }
            with patch.object(eng.hub, "get_index_close_map", side_effect=lambda code, dates, **kw: {d: auth_map[code][d] for d in dates if d in auth_map.get(code, {})}), \
                 patch.object(eng.hub, "get_live_quotes", side_effect=lambda codes, is_index=False: {c: close_q[c] for c in codes if c in close_q}):
                perf = eng.get_autopilot_performance(now_utc=datetime(2026, 11, 20, 18, 30, tzinfo=bj).astimezone(timezone.utc))

            m = perf["metrics"]
            c0, c1 = perf["nav_curve"][0], perf["nav_curve"][1]
            # Portfolio NAV strictly preserved; CSI 300 repaired from +0.96% -> -0.76%; SSE Composite backfilled to -1.23%!
            self.assertAlmostEqual(m["current_nav"], 0.9997, places=4)
            self.assertAlmostEqual(c0["hs300_close"], 3984.84, places=2)
            self.assertAlmostEqual(c0["sh_index_close"], 3577.62, places=2)
            self.assertAlmostEqual(c1["hs300_ret_pct"], -0.76, places=2)
            self.assertAlmostEqual(c1["sh_index_ret_pct"], -1.23, places=2)
            self.assertAlmostEqual(m["hs300_return_pct"], -0.76, places=2)
            self.assertAlmostEqual(m["sh_index_return_pct"], -1.23, places=2)
            self.assertGreater(m["excess_return_pct"], 0.70)
            self.assertGreater(m["excess_sh_return_pct"], 1.15)
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

    def test_futures_basis_calendar_strategy_and_contracts(self) -> None:
        from datetime import date
        from unittest.mock import patch
        from carbon_quant.data.adapters import SinaFuturesAdapter
        from carbon_quant.strategies import BaseQuantStrategy, FuturesBasisCalendarStrategy

        yms = SinaFuturesAdapter.active_contract_yms(date(2026, 11, 20))
        self.assertEqual([x[0] for x in yms], ["2611", "2612", "2703", "2706"])
        yms_after = SinaFuturesAdapter.active_contract_yms(date(2026, 11, 21))
        self.assertEqual([x[0] for x in yms_after], ["2612", "2701", "2703", "2706"])

        strat = FuturesBasisCalendarStrategy()
        self.assertIsInstance(strat, BaseQuantStrategy)
        fake_q = {
            "IF2612": {"contract": "IF2612", "product": "IF", "spot_index": "000300", "price": 3925.8, "settle": 3925.4, "spot_price": 3984.8, "basis_pts": -59.0, "basis_pct": -1.48, "ann_basis_pct": -18.65, "expiry_date": "2026-12-18", "days_to_expiry": 28, "volume": 84000, "open_interest": 185000, "notional_wan": 117.77, "quote_date": "2026-11-19"},
            "IC2612": {"contract": "IC2612", "product": "IC", "spot_index": "000905", "price": 6179.0, "settle": 6201.2, "spot_price": 6252.0, "basis_pts": -73.0, "basis_pct": -1.17, "ann_basis_pct": -14.69, "expiry_date": "2026-12-18", "days_to_expiry": 28, "volume": 132000, "open_interest": 181000, "notional_wan": 123.58, "quote_date": "2026-11-19"},
        }
        with patch.object(strat, "_get_live_cffex_quotes", return_value=fake_q):
            dash = strat.get_live_futures_dashboard(as_of_date="2026-11-26")
        self.assertEqual(dash["regime"], "LARGE_DEFENSE_IF")
        self.assertEqual(len(dash["contracts"]), 2)

    def test_u3_midsmall_o6_multifactor_strategy_and_api(self) -> None:
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import app
        from carbon_quant.strategies import BaseQuantStrategy, U3MidSmallMultiFactorStrategy, get_u3_midsmall_strategy

        strat = get_u3_midsmall_strategy()
        self.assertIsInstance(strat, BaseQuantStrategy)
        self.assertIsInstance(strat, U3MidSmallMultiFactorStrategy)
        self.assertEqual(strat.strategy_id, "u3_midsmall_multifactor")

        # Verify Top-5 default & Top-3 ultra-concentrated modes + strict industry caps + human-readable return range
        dash5 = strat.compute_live_dashboard(force_refresh=False, top_n=5)
        self.assertEqual(dash5["status"], "OK")
        self.assertEqual(len(dash5["holdings"]), 5)
        self.assertLessEqual(dash5["industry_cap_check"]["actual_max_per_industry"], 2)
        for h in dash5["holdings"]:
            self.assertGreaterEqual(h["fcap_yi"], 20.0)
            self.assertLessEqual(h["fcap_yi"], 250.0)
            self.assertGreaterEqual(h["adv20_yi"], 0.50)
            self.assertIn("expected_return_range_80", h)
            self.assertTrue(bool(h.get("buy_window_text")))
            self.assertTrue(bool(h.get("hold_window_text")))
            # Cross-strategy score alignment: ~+1.0%/10d U3 stock must score in ~60-72 range (strictly below +4.2%/15d CSI300 ~86)
            self.assertGreaterEqual(h["score_100"], 60.0)
            self.assertLessEqual(h["score_100"], 72.0)

        dash3 = strat.compute_live_dashboard(force_refresh=False, top_n=3)
        self.assertEqual(len(dash3["holdings"]), 3)
        self.assertLessEqual(dash3["industry_cap_check"]["actual_max_per_industry"], 1)

        sigs = strat.generate_signals(top_n=5)
        self.assertEqual(len(sigs), 5)
        self.assertEqual(sigs[0].sell_plan.take_profit_pct, 20.0)
        self.assertEqual(sigs[0].sell_plan.stop_loss_pct, 0.0)

        client = TestClient(app)
        resp = client.get("/api/u3-multifactor/dashboard?top_n=5")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["strategy_id"], "u3_midsmall_multifactor")
        self.assertEqual(len(resp.json()["holdings"]), 5)

    def test_project_spec_ui_and_score_guards(self) -> None:
        """Guards user-mandated UI Tab order, removal of tab-backtest, and mandatory Home Page score + return interval."""
        from pathlib import Path
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import app

        html_path = Path(__file__).resolve().parents[1] / "carbon_quant" / "web" / "index.html"
        html = html_path.read_text(encoding="utf-8")
        i_home = html.find('data-tab="tab-home"')
        i_idx = html.find('data-tab="tab-index-rebal"')
        i_u3 = html.find('data-tab="tab-u3-o6"')
        self.assertGreater(i_home, 0)
        self.assertGreater(i_idx, i_home)
        self.assertGreater(i_u3, i_idx)
        self.assertNotIn("tab-backtest", html)

        client = TestClient(app)
        resp = client.get("/api/portfolio/orders")
        self.assertEqual(resp.status_code, 200)
        orders = resp.json()
        for b in orders.get("buy_orders") or []:
            self.assertIn("quant_score", b)
            self.assertGreaterEqual(float(b["quant_score"]), 12.0)
            self.assertLessEqual(float(b["quant_score"]), 98.0)
            self.assertTrue(bool(b.get("return_interval_label")))
            self.assertIn("expected_return_pct", b)

        # Verify floating completeness popover, interactive chart legend, SSE Composite benchmark, 3-chart layout, and holding table UI exist
        self.assertIn('id="mfPopover"', html)
        self.assertIn('id="mfFloatBtn"', html)
        self.assertIn('id="apNavLegend"', html)
        self.assertIn('id="autopilotNavCanvas"', html)
        self.assertIn('id="indexRebalNavCanvas"', html)
        self.assertIn('id="u3AllWeatherNavCanvas"', html)
        self.assertIn('id="idxTabNavCanvas"', html)
        self.assertIn('id="u3TabNavCanvas"', html)
        self.assertIn('id="u3DailyRotationCard"', html)
        self.assertIn('id="scoreHistoryModal"', html)
        self.assertIn('id="scoreHistCanvas"', html)
        self.assertIn('id="stockDetailModal"', html)
        self.assertIn('id="freshTop4Modal"', html)
        self.assertIn('id="infoDrawerModal"', html)
        self.assertIn('id="u3RulesModal"', html)
        self.assertIn("上证指数", html)
        js_path = Path(__file__).resolve().parents[1] / "carbon_quant" / "web" / "app.js"
        js_src = js_path.read_text(encoding="utf-8")
        self.assertIn("sh_index_nav", js_src)
        self.assertIn("当前建议持仓清单", js_src)
        self.assertIn("renderApLegend", js_src)
        self.assertIn("refreshAllLiveScores", js_src)
        self.assertIn("selectLedgerTrack", js_src)
        self.assertIn("openScoreHistoryModal", js_src)
        self.assertIn("renderScoreSparklineBtn", js_src)
        self.assertIn("homeExitGuidanceBox", js_src)
        self.assertIn("u3ExitGuidanceBox", js_src)

    def test_cninfo_minefield_vault_bidirectional_overlay_and_completeness(self) -> None:
        """Guards bidirectional CNINFO scoring (verified-clean uplift, negative penalty, unverified zero-adj + reminder)."""
        from carbon_quant.data.cninfo_minefield_vault import CninfoMinefieldVault

        # 1. Verified clean profitable stock -> positive uplift (+0.10%/10d)
        ov_clean = CninfoMinefieldVault.evaluate_bidirectional_overlay(
            {"status": "VERIFIED", "hard_legal_veto": False, "flags": {}, "flag_counts": {}},
            pit_is_loss=0, pit_debt_ratio=45.0, pit_cash_yi=3.5,
        )
        self.assertTrue(ov_clean["clean_verified_bonus"])
        self.assertGreater(ov_clean["ev_adj_10d_pct"], 0.05)
        self.assertGreater(ov_clean["est_score_delta"], 0.5)

        # 2. Judicial auction + share freeze -> strong negative penalty
        ov_bad = CninfoMinefieldVault.evaluate_bidirectional_overlay(
            {
                "status": "VERIFIED",
                "hard_legal_veto": False,
                "flags": {
                    "judicial_auc": [{"date": "2026-11-13", "title": "关于股份将被司法拍卖的公告"}],
                    "share_freeze": [{"date": "2026-10-27", "title": "关于股份被轮候冻结的公告"}],
                },
                "flag_counts": {"judicial_auc": 1, "share_freeze": 1},
            },
            pit_is_loss=1, pit_debt_ratio=35.7, pit_cash_yi=3.06,
        )
        self.assertTrue(ov_bad["has_cninfo_negative"])
        self.assertFalse(ov_bad["clean_verified_bonus"])
        self.assertLessEqual(ov_bad["ev_adj_10d_pct"], -0.35)
        self.assertLessEqual(ov_bad["est_score_delta"], -3.5)

        # 3. Unverified CNINFO -> NO false clean bonus, explicit unverified status
        ov_unver = CninfoMinefieldVault.evaluate_bidirectional_overlay(
            {"status": "UNVERIFIED", "error": "HTTP 403", "hard_legal_veto": False, "flags": {}, "flag_counts": {}},
            pit_is_loss=0, pit_debt_ratio=45.0, pit_cash_yi=3.5,
        )
        self.assertEqual(ov_unver["cninfo_status"], "UNVERIFIED")
        self.assertFalse(ov_unver["clean_verified_bonus"])
        self.assertEqual(ov_unver["ev_adj_10d_pct"], 0.0)

        # 4. Dashboard always exposes structured data_completeness object AND strict monotonic score ordering
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import app
        client = TestClient(app)
        resp = client.get("/api/u3-multifactor/dashboard?top_n=5")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        dc = body.get("data_completeness")
        self.assertIsInstance(dc, dict)
        self.assertIn("all_complete", dc)
        self.assertIn("pill_text", dc)
        self.assertIn("backfill_progress", dc)
        for lst in (body.get("holdings") or [], body.get("reserve_candidates") or []):
            for i in range(len(lst) - 1):
                self.assertGreaterEqual(float(lst[i]["score_100"]), float(lst[i + 1]["score_100"]))
                self.assertGreaterEqual(float(lst[i]["expected_10d_excess_pct"]), float(lst[i + 1]["expected_10d_excess_pct"]) - 1e-6)

        # 5. Home Page /api/portfolio/orders buy_orders are strictly descending in score and cached statically
        ord1 = client.get("/api/portfolio/orders")
        self.assertEqual(ord1.status_code, 200)
        buys = ord1.json().get("buy_orders") or []
        for i in range(len(buys) - 1):
            self.assertGreaterEqual(float(buys[i]["quant_score"]), float(buys[i + 1]["quant_score"]))
        import time as _t
        t_s = _t.perf_counter()
        ord2 = client.get("/api/portfolio/orders")
        self.assertEqual(ord2.status_code, 200)
        self.assertLess(_t.perf_counter() - t_s, 0.25)

    def test_three_standalone_tracks_daily_rotation_and_intraday_schedule(self) -> None:
        """Guards the 3 standalone strategy tracks (combined / index_rebalance / u3_all_weather), daily opportunistic rotation rules, and intraday live score schedule."""
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        from carbon_quant.data.hub import DataHub
        from carbon_quant.monitor import PortfolioOrderEngine
        from carbon_quant.strategies.u3_midsmall_multifactor import U3MidSmallMultiFactorStrategy

        bj = timezone(timedelta(hours=8))

        # 1. Intraday volume projection & score refresh schedule accuracy
        self.assertAlmostEqual(
            DataHub.compute_intraday_volume_scale(datetime(2026, 11, 25, 10, 30, tzinfo=bj).astimezone(timezone.utc)),
            4.0,
            places=1,
        )
        self.assertAlmostEqual(
            DataHub.compute_intraday_volume_scale(datetime(2026, 11, 25, 11, 30, tzinfo=bj).astimezone(timezone.utc)),
            2.0,
            places=1,
        )
        self.assertAlmostEqual(
            DataHub.compute_intraday_volume_scale(datetime(2026, 11, 25, 15, 0, tzinfo=bj).astimezone(timezone.utc)),
            1.0,
            places=2,
        )
        eng = PortfolioOrderEngine()
        sched = eng.hub.get_score_refresh_schedule(datetime(2026, 11, 25, 10, 45, tzinfo=bj).astimezone(timezone.utc))
        self.assertIn("11:35", sched["next_checkpoint_bj"])
        self.assertEqual(sched["checkpoints_bj"], ["10:30", "11:35", "14:30", "15:15", "16:20"])
        sched_pm = eng.hub.get_score_refresh_schedule(datetime(2026, 11, 25, 15, 30, tzinfo=bj).astimezone(timezone.utc))
        self.assertIn("16:20", sched_pm["next_checkpoint_bj"])

        # Buyback daily cache prevents repeated Eastmoney calls on the same day
        import pandas as pd
        from carbon_quant.strategies.buyback import ShareBuybackEventStrategy
        bb_strat = ShareBuybackEventStrategy(eng.hub)
        dummy_bb = pd.DataFrame([{"code": "000001", "name": "测试", "progress": "实施中", "latest_notice": "2026-11-20", "price_cap": 20.0, "objective": "注销", "amount_upper": 2e8, "done_amount": 0.0, "pct_total_upper": 1.5}])
        test_cutoff = "2099-12-31"
        cache_fp = eng.hub.data_dir / "cache" / f"em_buybacks_{test_cutoff}.parquet"
        try:
            with patch("carbon_quant.strategies.buyback.SinaEastmoneyAdapter.fetch_share_buybacks", return_value=dummy_bb) as mock_em:
                df1 = bb_strat._load_buybacks_cached(test_cutoff)
                df2 = bb_strat._load_buybacks_cached(test_cutoff)
                self.assertEqual(len(df1), 1)
                self.assertEqual(len(df2), 1)
                self.assertEqual(mock_em.call_count, 1)
        finally:
            if cache_fp.exists():
                cache_fp.unlink()

        # 2. Daily opportunistic rotation champion rules (T+1 lock, min_hold=3d, rank>80, z_gap>=0.80 & rank>35, +20% TP & rank>15, hard veto, industry cap<=2)
        u3 = U3MidSmallMultiFactorStrategy()
        mock_dash = {
            "as_of_date": "2026-11-25",
            "score_mode": "INTRADAY_LIVE",
            "score_updated_at_bj": "2026-11-25 10:30",
            "holdings": [
                {"code": "600001", "name": "新星A", "industry": "机械设备", "rank": 1, "score_100": 67.5, "close": 15.0, "expected_10d_excess_pct": 1.15, "expected_return_range_80": "-6.8% ~ +9.6%", "plain_reason": "量价强"},
                {"code": "600002", "name": "新星B", "industry": "化工", "rank": 2, "score_100": 66.8, "close": 12.0, "expected_10d_excess_pct": 1.08, "expected_return_range_80": "-7.0% ~ +9.4%", "plain_reason": "资金流入"},
                {"code": "600003", "name": "新星C", "industry": "电子", "rank": 3, "score_100": 66.2, "close": 22.0, "expected_10d_excess_pct": 1.04, "expected_return_range_80": "-7.0% ~ +9.3%", "plain_reason": "业绩稳"},
                {"code": "600004", "name": "新星D", "industry": "汽车", "rank": 4, "score_100": 65.9, "close": 18.0, "expected_10d_excess_pct": 1.00, "expected_return_range_80": "-7.1% ~ +9.2%", "plain_reason": "低波反转"},
                {"code": "600005", "name": "新星E", "industry": "医药", "rank": 5, "score_100": 65.5, "close": 30.0, "expected_10d_excess_pct": 0.98, "expected_return_range_80": "-7.1% ~ +9.1%", "plain_reason": "筹码集中"},
            ],
            "ranked_pool_35": [
                {"code": "600001", "name": "新星A", "industry": "机械设备", "rank": 1, "score_100": 67.5, "ema_z": 2.40, "close": 15.0, "expected_10d_excess_pct": 1.15, "expected_return_range_80": "-6.8% ~ +9.6%", "plain_reason": "量价强"},
                {"code": "600002", "name": "新星B", "industry": "化工", "rank": 2, "score_100": 66.8, "ema_z": 2.25, "close": 12.0, "expected_10d_excess_pct": 1.08, "expected_return_range_80": "-7.0% ~ +9.4%", "plain_reason": "资金流入"},
                {"code": "600003", "name": "新星C", "industry": "电子", "rank": 3, "score_100": 66.2, "ema_z": 2.15, "close": 22.0, "expected_10d_excess_pct": 1.04, "expected_return_range_80": "-7.0% ~ +9.3%", "plain_reason": "业绩稳"},
                {"code": "600004", "name": "新星D", "industry": "汽车", "rank": 4, "score_100": 65.9, "ema_z": 2.05, "close": 18.0, "expected_10d_excess_pct": 1.00, "expected_return_range_80": "-7.1% ~ +9.2%", "plain_reason": "低波反转"},
                {"code": "600005", "name": "新星E", "industry": "医药", "rank": 5, "score_100": 65.5, "ema_z": 1.95, "close": 30.0, "expected_10d_excess_pct": 0.98, "expected_return_range_80": "-7.1% ~ +9.1%", "plain_reason": "筹码集中"},
            ],
            "ranked_scores_map": {
                "600001": {"rank": 1, "ema_z": 2.40, "score_100": 67.5, "hard_blocked": False, "industry": "机械设备", "close": 15.0},
                "600002": {"rank": 2, "ema_z": 2.25, "score_100": 66.8, "hard_blocked": False, "industry": "化工", "close": 12.0},
                "600003": {"rank": 3, "ema_z": 2.15, "score_100": 66.2, "hard_blocked": False, "industry": "电子", "close": 22.0},
                "600004": {"rank": 4, "ema_z": 2.05, "score_100": 65.9, "hard_blocked": False, "industry": "汽车", "close": 18.0},
                "600005": {"rank": 5, "ema_z": 1.95, "score_100": 65.5, "hard_blocked": False, "industry": "医药", "close": 30.0},
                "000101": {"rank": 20, "ema_z": 1.70, "score_100": 63.0, "hard_blocked": False, "industry": "电力", "close": 10.2},     # steady hold
                "000102": {"rank": 95, "ema_z": 0.80, "score_100": 58.0, "hard_blocked": False, "industry": "煤炭", "close": 9.8},      # rank>80 & held>=3d -> SELL
                "000103": {"rank": 45, "ema_z": 1.40, "score_100": 61.0, "hard_blocked": False, "industry": "有色", "close": 12.4},     # hold=1d & +24% TP & rank>15 -> SELL
                "000104": {"rank": 110, "ema_z": 0.50, "score_100": 56.0, "hard_blocked": False, "industry": "纺织", "close": 8.0},     # hold=1d & no TP -> HOLD (wait min 3d)
                "000105": {"rank": 12, "ema_z": 1.85, "score_100": 64.0, "hard_blocked": True, "hard_reasons": ["未来30日解禁≥5%"], "industry": "建筑", "close": 7.5}, # hard veto -> SELL
            },
        }
        held = [
            {"code": "000101", "name": "稳健股", "weight_pct": 20.0, "entry_date": "2026-11-18", "entry_price": 10.0},
            {"code": "000102", "name": "走弱股", "weight_pct": 20.0, "entry_date": "2026-11-18", "entry_price": 10.0},
            {"code": "000103", "name": "暴涨股", "weight_pct": 20.0, "entry_date": "2026-11-24", "entry_price": 10.0},
            {"code": "000104", "name": "新买股", "weight_pct": 20.0, "entry_date": "2026-11-24", "entry_price": 8.0},
            {"code": "000105", "name": "踩雷股", "weight_pct": 20.0, "entry_date": "2026-11-24", "entry_price": 7.5},
        ]
        rot = u3.evaluate_daily_rotation(held, mock_dash, action_date="2026-11-25", top_n=5)
        sell_codes = {s["code"] for s in rot["sell_swaps"]}
        keep_codes = {k["code"] for k in rot["keep_holdings"]}
        self.assertEqual(sell_codes, {"000102", "000103", "000105"})
        self.assertEqual(keep_codes, {"000101", "000104"})
        self.assertEqual(len(rot["buy_fills"]), 3)
        self.assertEqual([b["code"] for b in rot["buy_fills"]], ["600001", "600002", "600003"])

        # 3. Three standalone tracks diverge cleanly in off-season (2026-09-10):
        #    `combined` relays into U3 O6 Top-5, `index_rebalance` stays 100% cash, `u3_all_weather` runs continuously!
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        mock_quotes = {
            "600001": {"open": 15.0, "price": 15.45, "last_close": 14.9},
            "600002": {"open": 12.0, "price": 12.12, "last_close": 12.0},
            "600003": {"open": 22.0, "price": 22.44, "last_close": 21.9},
            "600004": {"open": 18.0, "price": 18.18, "last_close": 18.0},
            "600005": {"open": 30.0, "price": 30.30, "last_close": 29.8},
            "000300": {"open": 4000.0, "price": 4020.0, "last_close": 4000.0},
            "000001": {"open": 3500.0, "price": 3510.0, "last_close": 3500.0},
            "000852": {"open": 6000.0, "price": 6030.0, "last_close": 6000.0},
        }
        mock_idx_map = {
            "000300": {"2026-09-09": 4000.0, "2026-09-10": 4020.0},
            "000001": {"2026-09-09": 3500.0, "2026-09-10": 3510.0},
            "000852": {"2026-09-09": 6000.0, "2026-09-10": 6030.0},
        }
        try:
            eng.reset_portfolio(clear_autopilot_history=True)
            with patch.object(eng.hub, "get_live_quotes", side_effect=lambda codes, is_index=False: {c: mock_quotes[c] for c in codes if c in mock_quotes}), \
                 patch.object(eng.hub, "get_index_close_map", side_effect=lambda code, dates, **kw: {d: mock_idx_map[code][d] for d in dates if d in mock_idx_map.get(code, {})}), \
                 patch.object(eng, "_load_cached_u3_dashboard", return_value=mock_dash):
                # Off-season day 2026-09-10 morning -> combined relays into U3 O6 Top-5 (5 stocks x 20%)
                off_sheet = eng.build_daily_order_sheet([], now_utc=datetime(2026, 9, 10, 10, 0, tzinfo=bj).astimezone(timezone.utc), u3_dashboard=mock_dash)
                self.assertEqual(off_sheet["regime_code"], "OFF_SEASON_U3_O6")
                self.assertEqual(len(off_sheet["buy_orders"]), 5)
                self.assertAlmostEqual(sum(b["buy_weight_pct"] for b in off_sheet["buy_orders"]), 100.0, places=1)
                self.assertIn("score_refresh_status", off_sheet)

                # Post-close settlement on 2026-09-10 -> combined buys 5 O6, index_rebalance stays 0% cash, u3_all_weather buys 5 O6!
                eng.settle_completed_trading_day([], now_utc=datetime(2026, 9, 10, 16, 0, tzinfo=bj).astimezone(timezone.utc))
                perf = eng.get_autopilot_performance(now_utc=datetime(2026, 9, 10, 16, 10, tzinfo=bj).astimezone(timezone.utc), u3_dashboard=mock_dash)
                self.assertIn("tracks", perf)
                self.assertEqual(set(perf["tracks"].keys()), {"combined", "index_rebalance", "u3_all_weather"})
                self.assertAlmostEqual(perf["tracks"]["combined"]["metrics"]["invested_pct"], 100.0, places=1)
                self.assertAlmostEqual(perf["tracks"]["index_rebalance"]["metrics"]["invested_pct"], 0.0, places=1)
                self.assertAlmostEqual(perf["tracks"]["index_rebalance"]["metrics"]["total_return_pct"], 0.0, places=2)
                self.assertAlmostEqual(perf["tracks"]["u3_all_weather"]["metrics"]["invested_pct"], 100.0, places=1)
                self.assertGreater(perf["tracks"]["u3_all_weather"]["metrics"]["total_return_pct"], 1.0)
                self.assertIn("csi1000_nav", perf["tracks"]["u3_all_weather"]["nav_curve"][-1])
                self.assertIn("excess_1000_nav", perf["tracks"]["u3_all_weather"]["nav_curve"][-1])
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

        # 4. Per-stock score history ledger & `/api/scores/history/{code}` trajectory check
        test_code = "999998"
        try:
            eng.hub.record_score_snapshots(
                "index_rebalance",
                [{"code": test_code, "name": "轨迹测试", "score_100": 85.0, "expected_excess_pct": 4.10, "price": 10.0, "rank_pos": 2, "reason_brief": "Day1起点"}],
                snap_time_bj="2026-11-24 15:00",
            )
            eng.hub.record_score_snapshots(
                "index_rebalance",
                [{"code": test_code, "name": "轨迹测试", "score_100": 86.5, "expected_excess_pct": 4.30, "price": 10.5, "rank_pos": 1, "reason_brief": "Day2走强"}],
                snap_time_bj="2026-11-25 11:35",
            )
            tr_map = eng.hub.get_score_history_batch("index_rebalance", [test_code])
            tr = tr_map[test_code]
            self.assertAlmostEqual(tr["score_delta_prev"], 1.5, places=2)
            self.assertAlmostEqual(tr["score_delta_1d"], 1.5, places=2)
            self.assertAlmostEqual(tr["price_delta_span_pct"], 5.0, places=2)
            self.assertEqual(tr["trend_code"], "UP")
            self.assertEqual(len(tr["history"]), 2)

            client = TestClient(app)
            r_h = client.get(f"/api/scores/history/{test_code}?strategy_group=index_rebalance")
            self.assertEqual(r_h.status_code, 200)
            self.assertEqual(r_h.json()["trend"]["points_count"], 2)
        finally:
            with eng.hub._db_lock:
                conn = eng.hub._connect()
                try:
                    conn.execute("DELETE FROM stock_score_history WHERE code=?", (test_code,))
                    conn.commit()
                finally:
                    conn.close()

    def test_official_rebalance_sync_cross_index_flow_and_v3_prediction_rules(self) -> None:
        """Guards 2026-12 official 10-index sync, cross-index flow netting, V3 STAR profit exemption, and Stage-2 stop-mistake guard."""
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        import pandas as pd
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import app
        from carbon_quant.data import get_data_hub
        from carbon_quant.monitor import PortfolioOrderEngine
        from carbon_quant.strategies.csi_rebalance import CSIRebalanceStrategy
        from carbon_quant.universes import get_index_registry

        hub = get_data_hub()
        reg = get_index_registry()
        codes_reg = {i["index_code"] for i in reg.list_indices(enabled_only=True)}
        self.assertTrue({"000016", "000688", "000010", "000009", "930050", "000903"}.issubset(codes_reg))

        # 1. Verify 2026-12 official events cover all 10 CSIndex/SSE benchmarks with exact swap counts
        evs = hub.get_official_rebalance_events("2026-12")
        self.assertGreaterEqual(len(evs), 600)
        by_idx_add = {}
        for e in evs:
            if e["action"] == "add":
                by_idx_add[e["index_code"]] = by_idx_add.get(e["index_code"], 0) + 1
        self.assertEqual(by_idx_add.get("000300"), 30)
        self.assertEqual(by_idx_add.get("000905"), 50)
        self.assertEqual(by_idx_add.get("000852"), 100)
        self.assertEqual(by_idx_add.get("000510"), 40)
        self.assertEqual(by_idx_add.get("000016"), 5)
        self.assertEqual(by_idx_add.get("000688"), 5)
        self.assertEqual(by_idx_add.get("000010"), 18)
        self.assertEqual(by_idx_add.get("000009"), 38)
        self.assertEqual(by_idx_add.get("930050"), 5)
        self.assertEqual(by_idx_add.get("000903"), 12)

        # 2. Verify cross-index flow netting (688783 multi-index inflows; 688498 inflows vs 500/380 outflows)
        with patch.object(hub, "get_live_quotes", return_value={}):
            ledger = hub.compute_official_cross_index_flow_ledger("2026-12")
        self.assertEqual(ledger["status"], "OK")
        self.assertGreaterEqual(len(ledger["indices_summary"]), 10)
        rec_xyc = ledger["by_code"].get("688783")
        self.assertIsNotNone(rec_xyc)
        self.assertEqual({x["index_code"] for x in rec_xyc["inflow_indices"]}, {"000300", "000688", "000010"})
        rec_yj = ledger["by_code"].get("688498")
        self.assertIsNotNone(rec_yj)
        self.assertEqual({x["index_code"] for x in rec_yj["inflow_indices"]}, {"000300", "000016", "000010"})
        self.assertEqual({x["index_code"] for x in rec_yj["outflow_indices"]}, {"000905", "000009"})

        # 3. Verify V3 STAR Market Rule 2.4.5 profit exemption & CSI 500 slot margin
        rows = []
        for i in range(1, 272):
            rows.append({
                "code": f"600{i:03d}", "in_300_before": 1, "in_500_before": 0,
                "pass_liq_300": True, "pass_liq_500": True, "rank_300": float(i), "rank_500": 9999.0,
                "is_profitable_pit": 1, "buffer_dist_300": (240.0 - i) / 240.0, "buffer_dist_500": -1.0,
                "mcap_growth_half": 0.0,
            })
        rows.append({
            "code": "688783", "in_300_before": 0, "in_500_before": 0,
            "pass_liq_300": True, "pass_liq_500": True, "rank_300": 133.0, "rank_500": 9999.0,
            "is_profitable_pit": 0, "buffer_dist_300": (240.0 - 133.0) / 240.0, "buffer_dist_500": -1.0,
            "mcap_growth_half": 0.1,
        })
        rows.append({
            "code": "601231", "in_300_before": 0, "in_500_before": 1,
            "pass_liq_300": True, "pass_liq_500": True, "rank_300": 247.0, "rank_500": 9999.0,
            "is_profitable_pit": 1, "buffer_dist_300": (240.0 - 247.0) / 240.0, "buffer_dist_500": -1.0,
            "mcap_growth_half": 0.0,
        })
        ann = CSIRebalanceStrategy._annotate_240_vacuum(pd.DataFrame(rows))
        xyc_row = ann[ann["code"] == "688783"].iloc[0]
        self.assertEqual(int(xyc_row["prof_ok_300"]), 1)
        self.assertEqual(int(xyc_row["det_slot_300"]), 1)
        p3_rule = CSIRebalanceStrategy._rule_prob_300(ann)
        self.assertGreater(float(p3_rule[ann["code"] == "688783"][0]), 0.85)

        # 4. Verify Stage-2 stop-mistake guard & official confirmation in PortfolioOrderEngine (2026-11-30)
        eng = PortfolioOrderEngine()
        bj = timezone(timedelta(hours=8))
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        recs_mock = [
            {"code": "601231", "name": "环旭电子", "strategy_id": "csi_index_rebalance", "index_code": "000300", "consensus_tier": "VACUUM_240_SLOT", "direction": "BUY", "inclusion_prob": 0.56, "expected_return_pct": 2.5, "final_score": 76.0, "current_price": 15.0, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD"},
            {"code": "002128", "name": "电投能源", "strategy_id": "csi_index_rebalance", "index_code": "000300", "consensus_tier": "VACUUM_240_SLOT", "direction": "BUY", "inclusion_prob": 1.0, "expected_return_pct": 3.5, "final_score": 81.0, "current_price": 20.0, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD", "extra": {"is_official_announced": True, "cross_index_flow_summary": "+沪深300(+8.5亿)"}},
        ]
        try:
            eng.reset_portfolio(clear_autopilot_history=True)
            eng.upsert_position("001248", "华润新能源", 16.0, "A_SHARE", "2026-11-20", 10.0, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11", notes="沪深300主力新进 (纳入概率 93%)")
            eng.upsert_position("601231", "环旭电子", 10.0, "A_SHARE", "2026-11-20", 15.0, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11", notes="前排240真空席位 (纳入概率 56%)")
            with patch.object(eng.hub, "get_live_quotes", return_value={}):
                sheet = eng.build_daily_order_sheet(
                    recs_mock,
                    now_utc=datetime(2026, 11, 30, 10, 0, tzinfo=bj).astimezone(timezone.utc),
                    auto_settle=False,
                )
            self.assertEqual(sheet["regime_code"], "CSI_STAGE_2_SNIPE")
            sell_codes = {s["code"] for s in sheet["sell_orders"]}
            buy_codes = {b["code"] for b in sheet["buy_orders"]}
            self.assertIn("601231", sell_codes)
            self.assertNotIn("601231", buy_codes)
            self.assertIn("002128", buy_codes)
            hold_001248 = next(h for h in sheet["hold_positions"] if h["code"] == "001248")
            self.assertIn("官方已公布确认", hold_001248["reason"])
            self.assertNotIn("纳入概率", hold_001248["reason"])
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

        # 5. API `/api/index/official-rebalance-flows` returns 200 with 10 indices
        client = TestClient(app)
        with patch.object(hub, "get_live_quotes", return_value={}):
            r_fl = client.get("/api/index/official-rebalance-flows?cycle_id=2026-12&force_refresh=true")
        self.assertEqual(r_fl.status_code, 200)
        self.assertGreaterEqual(len(r_fl.json()["indices_summary"]), 10)

    def test_post_announce_skip_prob_move_odds_and_max4_addon_allocation(self) -> None:
        """Guards skipping probability model after official list, bidirectional move-odds EV, and max-4 add-on Stage-2 allocation."""
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        import pandas as pd
        from carbon_quant.data import get_data_hub
        from carbon_quant.monitor.portfolio_orders import CSI_MAX_STOCKS, CSI_SINGLE_STOCK_CAP_PCT, PortfolioOrderEngine
        from carbon_quant.scoring.composer import MultiStrategyComposer
        from carbon_quant.strategies.base import SellPlan, StrategySignal
        from carbon_quant.strategies.csi_rebalance import CSIRebalanceStrategy
        from carbon_quant.universes.index_registry import RebalanceCycle

        hub = get_data_hub()
        strat = CSIRebalanceStrategy(hub)
        cyc_2612 = RebalanceCycle(
            cycle_id="2026-12",
            review_start="2025-11-01",
            review_end="2026-10-31",
            announce_date="2026-11-27",
            rebalance_close_date="2026-12-11",
            effective_date="2026-12-14",
            is_announced_official=True,
        )
        fake_feat = pd.DataFrame([
            {
                "code": "002080", "market": "sz", "name": "中材科技", "close": 33.5, "signal_price": 32.0,
                "admc_yi": 600.0, "adv20_yi": 10.0, "free_float_mcap_yi": 200.0, "pre_runup_20d": 0.03,
                "in_300_before": 0, "in_500_before": 0, "pass_liq_300": True, "pass_liq_500": True,
                "rank_300": 150.0, "rank_500": 9999.0, "buffer_dist_300": 0.375, "buffer_dist_500": -1.0,
                "mcap_growth_half": 0.1, "is_profitable_pit": 1, "actual_add_300": 1, "actual_add_500": 0,
                "adt_pct_rank": 0.9, "review_ret": 0.2,
            },
            {
                "code": "600001", "market": "sh", "name": "旧成分", "close": 10.0, "signal_price": 10.0,
                "admc_yi": 1000.0, "adv20_yi": 5.0, "free_float_mcap_yi": 500.0, "pre_runup_20d": 0.0,
                "in_300_before": 1, "in_500_before": 0, "pass_liq_300": True, "pass_liq_500": True,
                "rank_300": 50.0, "rank_500": 9999.0, "buffer_dist_300": 0.79, "buffer_dist_500": -1.0,
                "mcap_growth_half": 0.0, "is_profitable_pit": 1, "actual_add_300": 0, "actual_add_500": 0,
                "adt_pct_rank": 0.9, "review_ret": 0.0,
            },
        ])
        with patch.object(strat, "build_cycle_features", return_value=fake_feat), \
             patch.object(strat, "predict_cycle_probabilities", side_effect=AssertionError("Should skip prob model when official list confirmed!")), \
             patch.object(strat, "_compute_recent_10d_moves", return_value={"002080": (4.0, 3.0)}), \
             patch.object(hub, "get_live_quotes", return_value={}), \
             patch.object(hub, "compute_official_cross_index_flow_ledger", return_value={"by_code": {"002080": {"net_passive_flow_yi": 8.1, "flow_impact_days": 0.81, "events": [], "flow_summary_text": "+沪深300(+8.1亿)"}}}):
            sigs = strat.generate_cycle_signals(cycle=cyc_2612, target_indices=("000300",), entry_mode="post_announce")
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0].code, "002080")
        self.assertEqual(sigs[0].inclusion_prob, 1.0)
        self.assertTrue(bool(sigs[0].extra.get("official_confirmed_mode")))
        self.assertLess(float(sigs[0].extra.get("realized_move_ev_delta_pct", 0.0)), 0.0)

        # 2. Composer bidirectional move-odds EV + risk guard
        comp = MultiStrategyComposer()
        sp = SellPlan("E-2~E-0", "2026-12-11", 9, 10.0, 0.0, "E-0 exit", "none")
        def _mk_sig(code: str, name: str, move_delta: float, ex10: float) -> StrategySignal:
            return StrategySignal(
                code=code, name=name, market="SZ", strategy_id="csi_index_rebalance",
                index_code="000300", event_type="FRESH_CSI300_ADD", direction="BUY",
                consensus_tier="DEEP_CONSENSUS", quant_score=80.0, inclusion_prob=1.0, confidence=0.96,
                current_price=20.0, admc_yi=900.0, adv20_yi=6.0, est_weight_delta_pct=0.4,
                net_passive_flow_yi=6.0, flow_impact_days=0.7, expected_return_pct=2.8,
                capital_annualized_return_pct=70.0, as_of_date="2026-11-30", entry_window="post",
                sell_plan=sp, factor_scores={}, rationale="test",
                extra={"official_confirmed_mode": True, "is_official_announced": True, "realized_move_ev_delta_pct": move_delta, "recent_10d_excess_pct": ex10, "recent_10d_abs_pct": ex10},
            )
        s_pull_clean = _mk_sig("001399", "回踩无雷", 0.95, -8.0)
        s_pull_risky = _mk_sig("001400", "回踩高危", 0.95, -8.0)
        s_rally = _mk_sig("002080", "已涨兑现", -0.75, 6.2)
        fake_risk = {
            "001399": {"regime": "event_rebalance", "total_penalty": 0.0, "penalties": [], "fund_crowding": None},
            "001400": {"regime": "event_rebalance", "total_penalty": 5.0, "penalties": [{"short": "大额减持", "deduct": 5.0, "detail": "减持"}], "fund_crowding": None},
            "002080": {"regime": "event_rebalance", "total_penalty": 0.0, "penalties": [], "fund_crowding": None},
        }
        fake_pv = {
            "001399": {"pv_ml_adj": 0.0, "pv_ml_zscore": 0.0, "oos_rank_ic": 0.2, "drivers": []},
            "001400": {"pv_ml_adj": 0.0, "pv_ml_zscore": 0.0, "oos_rank_ic": 0.2, "drivers": []},
            "002080": {"pv_ml_adj": 2.5, "pv_ml_zscore": 1.1, "oos_rank_ic": 0.2, "drivers": ["量价走强"]},
        }
        with patch.object(comp.rebalance_strat, "generate_cycle_signals", return_value=[s_pull_clean, s_pull_risky, s_rally]), \
             patch.object(comp.risk_overlay, "evaluate_batch", return_value=fake_risk), \
             patch("carbon_quant.ml.get_pv_ml_researcher") as mock_pv:
            mock_pv.return_value.get_rebalance_champion_meta.return_value = {"model_type": "ridge", "oos_rank_ic": 0.2}
            mock_pv.return_value.score_live_rebalance_candidates.return_value = fake_pv
            out = comp.build_recommendations(enable_companion_strategies=False, top_k=10)
        by_c = {r["code"]: r for r in out["recommendations"]}
        self.assertGreater(by_c["001399"]["final_score"], by_c["002080"]["final_score"])
        self.assertEqual(by_c["001400"]["realized_move_ev_delta_pct"], 0.0)
        self.assertGreater(by_c["001399"]["realized_move_ev_delta_pct"], 0.9)
        for r in out["recommendations"]:
            bd_sum = round(sum(float(x["delta_pct"]) for x in r["expected_return_breakdown"]), 2)
            self.assertAlmostEqual(bd_sum, float(r["expected_return_pct"]), places=2)

        # 3. PortfolioOrderEngine Stage-2 allows add-on to held stock & caps total picks at 4
        eng = PortfolioOrderEngine()
        bj = timezone(timedelta(hours=8))
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        recs_s2 = [
            {"code": "002379", "name": "宏桥控股", "strategy_id": "csi_index_rebalance", "index_code": "000300", "direction": "STRONG_BUY", "inclusion_prob": 1.0, "expected_return_pct": 3.8, "final_score": 84.0, "current_price": 13.2, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD", "extra": {"is_official_announced": True}},
            {"code": "001248", "name": "华润新能源", "strategy_id": "csi_index_rebalance", "index_code": "000300", "direction": "STRONG_BUY", "inclusion_prob": 1.0, "expected_return_pct": 3.5, "final_score": 81.5, "current_price": 10.0, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD", "extra": {"is_official_announced": True}},
            {"code": "001399", "name": "惠科股份", "strategy_id": "csi_index_rebalance", "index_code": "000300", "direction": "STRONG_BUY", "inclusion_prob": 1.0, "expected_return_pct": 4.2, "final_score": 87.0, "current_price": 14.8, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD", "extra": {"is_official_announced": True}},
            {"code": "601168", "name": "西部矿业", "strategy_id": "csi_index_rebalance", "index_code": "000300", "direction": "STRONG_BUY", "inclusion_prob": 1.0, "expected_return_pct": 3.2, "final_score": 79.0, "current_price": 25.2, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD", "extra": {"is_official_announced": True}},
            {"code": "603228", "name": "景旺电子", "strategy_id": "csi_index_rebalance", "index_code": "000300", "direction": "BUY", "inclusion_prob": 1.0, "expected_return_pct": 1.6, "final_score": 66.0, "current_price": 64.9, "risk_penalty": 0.0, "event_type": "FRESH_CSI300_ADD", "extra": {"is_official_announced": True}},
        ]
        try:
            eng.reset_portfolio(clear_autopilot_history=True)
            eng.upsert_position("002379", "宏桥控股", 23.3, "A_SHARE", "2026-11-20", 12.75, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            eng.upsert_position("001248", "华润新能源", 23.3, "A_SHARE", "2026-11-20", 10.11, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            eng.upsert_position("002080", "中材科技", 23.4, "A_SHARE", "2026-11-20", 29.64, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            with patch.object(eng.hub, "get_live_quotes", return_value={}):
                sheet = eng.build_daily_order_sheet(
                    recs_s2,
                    now_utc=datetime(2026, 11, 30, 10, 0, tzinfo=bj).astimezone(timezone.utc),
                    auto_settle=False,
                )
            self.assertTrue(sheet["is_official_confirmed"])
            self.assertEqual(sheet["max_stocks_limit"], CSI_MAX_STOCKS)
            self.assertLessEqual(len(sheet["fresh_top4_plan"]), CSI_MAX_STOCKS)
            buy_by_c = {b["code"]: b for b in sheet["buy_orders"]}
            self.assertIn("001399", buy_by_c)
            self.assertIn("002379", buy_by_c)
            self.assertTrue(buy_by_c["002379"]["is_add_on"])
            self.assertLessEqual(buy_by_c["002379"]["target_weight_pct"], CSI_SINGLE_STOCK_CAP_PCT)
            # Total distinct stocks held after execution must stay <= CSI_MAX_STOCKS (4)
            distinct_after = {h["code"] for h in sheet["hold_positions"]} | set(buy_by_c.keys())
            self.assertLessEqual(len(distinct_after), CSI_MAX_STOCKS)
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

    def test_u3_intraday_turnover_gate_and_force_include_held_scoring(self):
        import pandas as pd
        import numpy as np
        from carbon_quant.strategies.u3_midsmall_multifactor import (
            U3MidSmallMultiFactorStrategy,
            _extract_single_stock_features_from_df,
        )

        n = 140
        dates = pd.bdate_range("2026-05-01", periods=n).strftime("%Y-%m-%d").tolist()
        closes = np.linspace(12.0, 14.5, n)
        df_ok = pd.DataFrame(
            {
                "dstr": dates,
                "tradestatus": np.ones(n, dtype=float),
                "is_st": np.zeros(n, dtype=int),
                "amount": np.full(n, 50_567_000.0),  # 5056.7万 > 5000万
                "close": closes,
                "open": closes * 0.995,
                "high": closes * 1.01,
                "low": closes * 0.99,
                "preclose": np.roll(closes, 1),
                "volume": np.full(n, 3_500_000.0),
                "turnover_pct": np.full(n, 1.8),
            }
        )
        df_ok.loc[0, "preclose"] = closes[0]

        # 1) Intraday overlay must compute adv20_wan from completed bars (ignoring noisy half-day quote volume)
        feat_live = _extract_single_stock_features_from_df(
            df_ok.copy(),
            "603066.SH",
            live_quote={
                "close": 14.8,
                "open": 14.5,
                "high": 14.9,
                "low": 14.4,
                "preclose": float(closes[-1]),
                "volume": 1_400_000.0,
                "amount": 20_980_000.0,  # 2098万 half-day turnover
            },
            live_quote_date="2026-11-30",
            intraday_vol_scale=2.0,
            force_include=False,
        )
        self.assertIsNotNone(feat_live)
        self.assertGreaterEqual(float(feat_live["adv20_wan"]), 5000.0)
        self.assertTrue(bool(feat_live["eligible_new_buy"]))
        self.assertFalse(bool(feat_live["below_liq_gate"]))

        # 2) Below 5000万 (e.g. EOD 4851.8万): force_include=False returns None; force_include=True keeps features flagged as below_liq_gate
        df_low = df_ok.copy()
        df_low["amount"] = 48_518_000.0  # 4851.8万 < 5000万
        self.assertIsNone(
            _extract_single_stock_features_from_df(
                df_low.copy(),
                "603066.SH",
                force_include=False,
            )
        )
        feat_forced = _extract_single_stock_features_from_df(
            df_low.copy(),
            "603066.SH",
            force_include=True,
        )
        self.assertIsNotNone(feat_forced)
        self.assertAlmostEqual(float(feat_forced["adv20_wan"]), 4851.8, places=1)
        self.assertFalse(bool(feat_forced["eligible_new_buy"]))
        self.assertTrue(bool(feat_forced["below_liq_gate"]))

        # 3) evaluate_daily_rotation uses real rank/score_100, populates exit_guidance for below_liq_gate,
        #    and guards missing scores without fabricating 52.0 or triggering fake RANK_DECAY_SWAP
        strat = U3MidSmallMultiFactorStrategy()
        dashboard = {
            "as_of_date": "2026-11-30",
            "picks": [
                {"code": "300001", "name": "替补甲", "rank": 1, "score_100": 68.5, "composite_z": 1.85},
                {"code": "300002", "name": "替补乙", "rank": 2, "score_100": 67.8, "composite_z": 1.70},
                {"code": "300003", "name": "替补丙", "rank": 3, "score_100": 67.2, "composite_z": 1.60},
                {"code": "300004", "name": "替补丁", "rank": 4, "score_100": 66.8, "composite_z": 1.50},
                {"code": "300005", "name": "替补戊", "rank": 5, "score_100": 66.4, "composite_z": 1.45},
            ],
            "ranked_pool_35": [
                {"code": "300001", "name": "替补甲", "rank": 1, "score_100": 68.5, "composite_z": 1.85},
                {"code": "300006", "name": "门外最强", "rank": 6, "score_100": 65.9, "composite_z": 1.32},
            ],
            "ranked_scores_map": {
                "603066": {
                    "code": "603066",
                    "name": "音飞储存",
                    "rank": 1,
                    "score_100": 68.0,
                    "composite_z": 1.80,
                    "adv20_wan": 4851.8,
                    "eligible_new_buy": False,
                    "below_liq_gate": True,
                }
            },
        }
        held = [
            {
                "code": "603066",
                "name": "音飞储存",
                "entry_date": "2026-11-26",
                "entry_price": 7.72,
                "current_price": 8.19,
                "shares": 10000,
                "industry": "机械设备",
            },
            {
                "code": "300999",
                "name": "停牌测试",
                "entry_date": "2026-11-20",
                "entry_price": 10.0,
                "current_price": 10.0,
                "shares": 10000,
                "industry": "电子",
            },
        ]
        rot = strat.evaluate_daily_rotation(
            held_positions=held,
            dashboard=dashboard,
            action_date="2026-11-30",
            top_n=5,
            live_quotes={"603066": {"price": 8.19, "last_close": 8.10}, "300999": {"price": 10.0, "last_close": 10.0}},
        )
        evals_by_c = {e["code"]: e for e in (rot.get("holding_evaluations") or [])}
        self.assertEqual(len(evals_by_c), 2)
        ev_603066 = evals_by_c["603066"]
        self.assertEqual(int(ev_603066["current_rank"]), 1)
        self.assertAlmostEqual(float(ev_603066["current_score_100"]), 68.0, places=2)
        self.assertTrue(bool(ev_603066.get("gap_plain")))
        self.assertNotIn("#池外", str(ev_603066.get("advice", "")))

        ev_miss = evals_by_c["300999"]
        self.assertEqual(ev_miss["status_code"], "DATA_UNAVAILABLE")
        self.assertEqual(ev_miss["action"], "HOLD")
        self.assertIsNone(ev_miss["current_score_100"])

        eg_u3 = rot.get("exit_guidance") or {}
        self.assertEqual(eg_u3.get("status_code"), "CAUTION_WATCH")
        self.assertTrue(bool(eg_u3.get("exit_rules_summary")))
        warn_codes = {w["code"] for w in (eg_u3.get("warning_watch") or [])}
        self.assertIn("603066", warn_codes)
        self.assertIn("300999", warn_codes)

    def test_u3_collect_held_force_codes_and_order_expectations_exit_guidance(self):
        from datetime import datetime, timezone
        from carbon_quant.monitor.portfolio_orders import get_portfolio_order_engine
        from carbon_quant.strategies.u3_midsmall_multifactor import U3MidSmallMultiFactorStrategy

        eng = get_portfolio_order_engine()
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        try:
            with eng.hub._db_lock:
                conn = eng.hub._connect()
                try:
                    conn.execute("DELETE FROM portfolio_positions")
                    conn.execute("DELETE FROM strategy_track_positions")
                    conn.execute(
                        """
                        INSERT INTO strategy_track_positions (track_id, code, name, market, weight_pct, entry_date, entry_price, strategy_id, event_type, planned_exit_date, stage_tag, notes, updated_at)
                        VALUES ('u3_all_weather', '603066', '音飞储存', 'A_SHARE', 20.0, '2026-11-26', 7.72, 'u3_midsmall_multifactor', 'U3_O6_DAILY_ROTATION', '2026-12-10', 'U3_ALL_WEATHER', '', '2026-11-30T00:00:00Z')
                        """
                    )
                    conn.execute(
                        """
                        INSERT INTO portfolio_positions (code, name, market, weight_pct, entry_date, entry_price, strategy_id, event_type, planned_exit_date, stage_tag, notes, updated_at)
                        VALUES ('301026', '浩通科技', 'A_SHARE', 20.0, '2026-11-20', 14.29, 'u3_midsmall_multifactor', 'U3_O6_DAILY_ROTATION', '2026-12-04', 'U3_ALL_WEATHER', '', '2026-11-30T00:00:00Z')
                        """
                    )
                    conn.commit()
                finally:
                    conn.close()

            strat = U3MidSmallMultiFactorStrategy()
            strat.hub = eng.hub
            forced = strat._collect_held_force_codes()
            self.assertIn("603066", forced)
            self.assertIn("301026", forced)

            now_u = datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)
            sheet = eng.build_daily_order_sheet([], now_utc=now_u, auto_settle=False)
            perf = eng.get_autopilot_performance(now_utc=now_u, recommendations=None)
            for payload in (sheet, perf):
                se = payload.get("strategy_expectations") or {}
                self.assertIn("combined", se)
                self.assertIn("index_rebalance", se)
                self.assertIn("u3_all_weather", se)
            eg = sheet.get("exit_guidance") or {}
            self.assertIn(eg.get("status_code"), ("ALL_CLEAR", "CAUTION_WATCH", "ACTION_EXIT"))
            self.assertIsInstance(eg.get("immediate_exits"), list)
            self.assertIsInstance(eg.get("warning_watch"), list)
            self.assertTrue(bool(eg.get("exit_rules_summary")))
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

    def test_v2_editorial_copy_routes_and_untouched_original(self):
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import create_app

        app = create_app()
        client = TestClient(app)

        r_root = client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertIn("/static/v2.css", r_root.text)
        self.assertIn("/static/v2.js", r_root.text)
        self.assertNotIn("tab-backtest", r_root.text)
        i_home = r_root.text.find('data-tab="tab-home"')
        i_idx = r_root.text.find('data-tab="tab-index-rebal"')
        i_u3 = r_root.text.find('data-tab="tab-u3-o6"')
        self.assertGreater(i_home, 0)
        self.assertGreater(i_idx, i_home)
        self.assertGreater(i_u3, i_idx)

        r_v2 = client.get("/v2")
        self.assertEqual(r_v2.status_code, 200)
        self.assertIn("/static/v2.js", r_v2.text)

        r_leg = client.get("/legacy")
        self.assertEqual(r_leg.status_code, 200)
        self.assertIn("/static/app.js", r_leg.text)
        self.assertNotIn("/static/v2.js", r_leg.text)

        web_dir = Path(__file__).resolve().parents[1] / "carbon_quant" / "web"
        v2_css = (web_dir / "v2.css").read_text(encoding="utf-8")
        v2_js = (web_dir / "v2.js").read_text(encoding="utf-8")
        self.assertNotIn("transition: all", v2_css)
        self.assertIn("prefers-reduced-motion", v2_css)
        self.assertIn(".m-card", v2_css)
        self.assertIn("max-width: 768px", v2_css)
        self.assertIn("buildMobileDecisionCard", v2_js)
        for card_id in ("v2IdxSignalsCards", "v2HkCandidatesCards", "v2U3BuyCards", "v2IpoCandidatesCards"):
            self.assertIn(card_id, r_root.text)

    def test_csi_held_real_breakdown_largecap_isolation_and_post_announce_swap(self):
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        from carbon_quant.monitor.portfolio_orders import (
            CSI_MAX_STOCKS,
            CSI_SINGLE_STOCK_CAP_PCT,
            PortfolioOrderEngine,
        )
        from carbon_quant.scoring.composer import MultiStrategyComposer
        from carbon_quant.strategies.base import SellPlan, StrategySignal

        comp = MultiStrategyComposer()
        eng = PortfolioOrderEngine()
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        sp = SellPlan("E-2~E-0", "2026-12-11", 9, 10.0, 0.0, "E-0 exit", "none")

        def _mk_csi(code: str, name: str, base_ev: float, move_d: float, ex10: float, flow_yi: float, direction: str = "BUY") -> StrategySignal:
            return StrategySignal(
                code=code, name=name, market="SH" if code.startswith("6") else "SZ",
                strategy_id="csi_index_rebalance", index_code="000300", event_type="FRESH_CSI300_ADD",
                direction=direction, consensus_tier="DEEP_CONSENSUS", quant_score=78.0,
                inclusion_prob=1.0, confidence=0.96, current_price=30.0, admc_yi=700.0, adv20_yi=5.0,
                est_weight_delta_pct=0.14, net_passive_flow_yi=flow_yi, flow_impact_days=2.0,
                expected_return_pct=base_ev, capital_annualized_return_pct=45.0, as_of_date="2026-11-30",
                entry_window="post", sell_plan=sp, factor_scores={}, rationale="test",
                extra={
                    "official_confirmed_mode": True,
                    "is_official_announced": True,
                    "realized_move_ev_delta_pct": move_d,
                    "recent_10d_excess_pct": ex10,
                    "recent_10d_abs_pct": ex10 + 3.0,
                },
            )

        def _mk_comp(code: str, name: str, sid: str, qscore: float = 82.0) -> StrategySignal:
            return StrategySignal(
                code=code, name=name, market="SH" if code.startswith("6") else "SZ",
                strategy_id=sid, index_code="000300", event_type="COMPANION", direction="BUY",
                consensus_tier="COMPANION", quant_score=qscore, inclusion_prob=1.0, confidence=0.8,
                current_price=30.0, admc_yi=700.0, adv20_yi=5.0, est_weight_delta_pct=0.0,
                net_passive_flow_yi=0.0, flow_impact_days=0.0, expected_return_pct=1.4,
                capital_annualized_return_pct=20.0, as_of_date="2026-11-30", entry_window="post",
                sell_plan=sp, factor_scores={}, rationale="companion", extra={},
            )

        try:
            eng.reset_portfolio(clear_autopilot_history=True)
            eng.upsert_position("688249", "晶合集成", 8.0, "A_SHARE", "2026-11-20", 29.44, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            eng.upsert_position("002080", "中材科技", 26.0, "A_SHARE", "2026-11-20", 30.97, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            eng.upsert_position("001248", "华润新能源", 33.0, "A_SHARE", "2026-11-20", 10.09, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            eng.upsert_position("002379", "宏桥控股", 33.0, "A_SHARE", "2026-11-20", 12.97, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")

            s_001399 = _mk_csi("001399", "惠科股份", 3.12, 0.33, -1.35, 1.38, "STRONG_BUY")
            s_001248 = _mk_csi("001248", "华润新能源", 3.12, 0.30, -5.40, 1.53, "STRONG_BUY")
            s_002379 = _mk_csi("002379", "宏桥控股", 3.12, 0.06, -1.19, 2.12, "STRONG_BUY")
            s_002080 = _mk_csi("002080", "中材科技", 3.12, -0.75, 10.0, 9.71, "BUY")
            s_688249 = _mk_csi("688249", "晶合集成", 2.09, -1.52, 12.67, 10.01, "WATCH")

            # Weak/small-cap satellites on 001399 must be isolated (resonance_bonus == 0), while PEAD (sci>=70) on 001248 is allowed
            s_mom_iso = _mk_comp("001399", "惠科股份", "cross_sectional_momentum", 88.0)
            s_chip_iso = _mk_comp("001399", "惠科股份", "chip_concentration", 85.0)
            s_pead_ok = _mk_comp("001248", "华润新能源", "pead_earnings_drift", 84.0)

            fake_risk = {c: {"regime": "event_rebalance", "total_penalty": 0.0, "penalties": [], "fund_crowding": None}
                         for c in ("001399", "001248", "002379", "002080", "688249")}
            with patch.object(comp.rebalance_strat, "generate_cycle_signals", return_value=[s_001399, s_001248, s_002379, s_002080, s_688249]), \
                 patch.object(comp.momentum_strat, "generate_signals", return_value=[s_mom_iso]), \
                 patch.object(comp.chip_strat, "generate_signals", return_value=[s_chip_iso]), \
                 patch.object(comp.pead_strat, "generate_signals", return_value=[s_pead_ok]), \
                 patch.object(comp.weight_strat, "generate_signals", return_value=[]), \
                 patch.object(comp.star50_strat, "generate_signals", return_value=[]), \
                 patch.object(comp.csi1000_strat, "generate_signals", return_value=[]), \
                 patch.object(comp.u3_strat, "generate_signals", return_value=[]), \
                 patch.object(comp.calendar_strat, "generate_signals", return_value=[]), \
                 patch.object(comp.div_fcf_strat, "generate_signals", return_value=[]), \
                 patch.object(comp.hstech_strat, "generate_signals", return_value=[]), \
                 patch.object(comp.buyback_strat, "generate_signals", return_value=[]), \
                 patch.object(comp.risk_overlay, "evaluate_batch", return_value=fake_risk), \
                 patch("carbon_quant.ml.get_pv_ml_researcher") as mock_pv:
                mock_pv.return_value.get_rebalance_champion_meta.return_value = None
                out = comp.build_recommendations(enable_companion_strategies=True, top_k=2)

            recs = out["recommendations"]
            by_c = {r["code"]: r for r in recs}
            # 1) Held 688249 preserved even with top_k=2, with real breakdown & flow
            self.assertIn("688249", by_c)
            self.assertTrue(bool(by_c["688249"].get("included_for_active_holding")))
            self.assertAlmostEqual(float(by_c["688249"]["expected_return_pct"]), 0.57, places=2)
            self.assertGreaterEqual(len(by_c["688249"].get("expected_return_breakdown") or []), 2)
            self.assertGreater(float(by_c["688249"].get("net_passive_flow_yi") or 0.0), 9.0)

            # 2) Large-cap isolation strips momentum/chip on 001399, allows high-sci PEAD on 001248
            self.assertTrue(bool(by_c["001399"].get("large_cap_isolated")))
            self.assertEqual(float(by_c["001399"].get("resonance_bonus") or 0.0), 0.0)
            self.assertIn("cross_sectional_momentum", by_c["001399"].get("isolated_excluded_strategies") or [])
            if (comp.get_strategy_scorecard().get("pead_earnings_drift") or {}).get("scientific_score", 0.0) >= 70.0:
                self.assertGreater(float(by_c["001248"].get("resonance_bonus") or 0.0), 0.0)

            # 3) Post-announce EV-gap swap sells low-EV 688249 (+0.57%) into 001399 (+3.45%) while keeping 002080 (gap < 1.7%)
            # Normalize weights so total distinct <= 4 after swap
            eng.upsert_position("001248", "华润新能源", 26.0, "A_SHARE", "2026-11-20", 10.09, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            eng.upsert_position("002379", "宏桥控股", 26.0, "A_SHARE", "2026-11-20", 12.97, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            bj = timezone(timedelta(hours=8))
            eng.upsert_position("688249", "晶合集成", 22.0, "A_SHARE", "2026-11-20", 29.44, "csi_index_rebalance", "FRESH_CSI300_ADD", "2026-12-11")
            with patch.object(eng.hub, "get_live_quotes", return_value={}):
                sheet = eng.build_daily_order_sheet(
                    list(by_c.values()),
                    now_utc=datetime(2026, 11, 30, 16, 0, tzinfo=bj).astimezone(timezone.utc),
                    auto_settle=False,
                )
            sell_by_c = {s["code"]: s for s in sheet["sell_orders"]}
            sell_codes = set(sell_by_c.keys())
            buy_by_c = {b["code"]: b for b in sheet["buy_orders"]}
            hold_codes = {h["code"] for h in sheet["hold_positions"]}
            self.assertIn("688249", sell_codes)
            self.assertIsNotNone(sell_by_c["688249"].get("quant_score"))
            self.assertAlmostEqual(float(sell_by_c["688249"]["quant_score"]), round(float(by_c["688249"]["final_score"]), 1), places=1)
            self.assertEqual(sell_by_c["688249"].get("score_basis_label"), "全站统一期望口径")
            self.assertAlmostEqual(float(sell_by_c["688249"]["expected_return_pct"]), 0.57, places=2)
            self.assertGreaterEqual(len(sell_by_c["688249"].get("ev_breakdown") or []), 2)
            exits_by_c = {e["code"]: e for e in (sheet.get("exit_guidance") or {}).get("immediate_exits") or []}
            self.assertIn("688249", exits_by_c)
            self.assertEqual(exits_by_c["688249"].get("quant_score"), sell_by_c["688249"]["quant_score"])
            self.assertNotIn("002080", sell_codes)
            self.assertIn("001399", buy_by_c)
            self.assertLessEqual(len(hold_codes | set(buy_by_c.keys())), CSI_MAX_STOCKS)
            for b in buy_by_c.values():
                self.assertLessEqual(float(b["target_weight_pct"]), CSI_SINGLE_STOCK_CAP_PCT)
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

    def test_csi_post_announce_swap_optimal_parameters_and_guards(self):
        from pathlib import Path
        from carbon_quant.data import get_data_hub
        from carbon_quant.monitor.portfolio_orders import (
            CSI_MAX_STOCKS,
            CSI_POST_ANNOUNCE_SWAP_EV_GAP,
            CSI_POST_ANNOUNCE_SWAP_MAX_PER_CYCLE,
            CSI_POST_ANNOUNCE_SWAP_MAX_PER_DAY,
            CSI_POST_ANNOUNCE_SWAP_MIN_HOLD_DAYS,
            CSI_POST_ANNOUNCE_SWAP_MIN_TARGET_EV,
            CSI_POST_ANNOUNCE_SWAP_STOP_BEFORE_E,
            CSI_SINGLE_STOCK_CAP_PCT,
            _select_csi_post_announce_swaps,
            _select_csi_stage2_allocations,
        )

        self.assertEqual(CSI_POST_ANNOUNCE_SWAP_EV_GAP, 1.8)
        self.assertEqual(CSI_POST_ANNOUNCE_SWAP_MIN_TARGET_EV, 2.2)
        self.assertEqual(CSI_POST_ANNOUNCE_SWAP_MIN_HOLD_DAYS, 1)
        self.assertEqual(CSI_POST_ANNOUNCE_SWAP_MAX_PER_DAY, 3)
        self.assertEqual(CSI_POST_ANNOUNCE_SWAP_MAX_PER_CYCLE, 8)
        self.assertEqual(CSI_POST_ANNOUNCE_SWAP_STOP_BEFORE_E, 4)

        csi_src = (Path(__file__).resolve().parents[1] / "carbon_quant" / "strategies" / "csi_rebalance.py").read_text(encoding="utf-8")
        self.assertIn("spike_2d_pen = round(-0.25 * max(0.0, ex_2d - 5.0), 2)", csi_src)
        self.assertIn("np.clip(-0.12 * ex_10d + spike_2d_pen, -3.00, 2.50)", csi_src)

        hub = get_data_hub()
        recs = [
            {
                "code": "001399", "name": "惠科股份", "strategy_id": "csi_index_rebalance",
                "index_code": "000300", "direction": "STRONG_BUY", "risk_penalty": 0.0,
                "expected_return_pct": 3.50, "final_score": 84.0, "is_official_confirmed": True,
            },
            {
                "code": "300999", "name": "CSI500高分", "strategy_id": "csi_index_rebalance",
                "index_code": "000905", "direction": "STRONG_BUY", "risk_penalty": 0.0,
                "expected_return_pct": 5.20, "final_score": 92.0, "is_official_confirmed": True,
            },
            {
                "code": "688249", "name": "晶合集成", "strategy_id": "csi_index_rebalance",
                "index_code": "000300", "direction": "WATCH", "risk_penalty": 0.0,
                "expected_return_pct": 0.60, "final_score": 56.0, "is_official_confirmed": True,
            },
            {
                "code": "688729", "name": "屹唐股份", "strategy_id": "csi_index_rebalance",
                "index_code": "000300", "direction": "BUY", "risk_penalty": 0.0,
                "expected_return_pct": 1.65, "final_score": 68.0, "is_official_confirmed": True,
            },
            {
                "code": "002080", "name": "中材科技", "strategy_id": "csi_index_rebalance",
                "index_code": "000300", "direction": "WATCH", "risk_penalty": 0.0,
                "expected_return_pct": 1.13, "final_score": 62.6, "is_official_confirmed": True,
            },
            {
                "code": "000958", "name": "电投产融", "strategy_id": "csi_index_rebalance",
                "index_code": "000300", "direction": "BUY", "risk_penalty": 2.0,
                "expected_return_pct": 1.40, "final_score": 64.6, "is_official_confirmed": True,
            },
        ]
        # Note: 688729 gap vs 001399 is +1.85% (>= 1.8%); 688249 held 1 trading day (2026-11-30 -> 2026-12-01)
        held = [
            {"code": "688249", "name": "晶合集成", "market": "A_SHARE", "weight_pct": 25.0, "entry_date": "2026-11-30", "strategy_id": "csi_index_rebalance"},
            {"code": "688729", "name": "屹唐股份", "market": "A_SHARE", "weight_pct": 25.0, "entry_date": "2026-11-28", "strategy_id": "csi_index_rebalance"},
            {"code": "001248", "name": "华润新能源", "market": "A_SHARE", "weight_pct": 25.0, "entry_date": "2026-11-20", "strategy_id": "csi_index_rebalance"},
        ]

        # 1) Pure CSI 300 isolation ignores high-EV CSI 500 (300999) + min_hold=1d allows 688249 entered prior trading day
        sw_ok = _select_csi_post_announce_swaps(
            recs, held, set(), {"001399", "300999"}, "2026-12-01", "2026-11-28", "2026-12-07", hub,
            off_300_adds={"001399"}, prior_cycle_swaps=0,
        )
        self.assertEqual(len(sw_ok), 2)
        self.assertEqual([x[0]["code"] for x in sw_ok], ["688249", "688729"])
        self.assertTrue(all(x[1]["code"] == "001399" for x in sw_ok))

        # 1b) Up to 3 weak positions swap in a single day, while the 4th is capped by max_per_day=3
        held_4weak = [
            {"code": "688249", "name": "晶合集成", "market": "A_SHARE", "weight_pct": 20.0, "entry_date": "2026-11-20", "strategy_id": "csi_index_rebalance"},
            {"code": "002080", "name": "中材科技", "market": "A_SHARE", "weight_pct": 25.0, "entry_date": "2026-11-20", "strategy_id": "csi_index_rebalance"},
            {"code": "000958", "name": "电投产融", "market": "A_SHARE", "weight_pct": 25.0, "entry_date": "2026-11-20", "strategy_id": "csi_index_rebalance"},
            {"code": "688729", "name": "屹唐股份", "market": "A_SHARE", "weight_pct": 30.0, "entry_date": "2026-11-20", "strategy_id": "csi_index_rebalance"},
        ]
        sw_cap3 = _select_csi_post_announce_swaps(
            recs, held_4weak, set(), {"001399"}, "2026-12-01", "2026-11-28", "2026-12-07", hub,
            off_300_adds={"001399"}, prior_cycle_swaps=0,
        )
        self.assertEqual(len(sw_cap3), 3)
        self.assertEqual([x[0]["code"] for x in sw_cap3], ["688249", "002080", "000958"])

        # 2) Same-day entry (0 trading days held) is blocked by A-share T+1 floor (min_hold=1)
        held_today = [
            {"code": "688249", "name": "晶合集成", "market": "A_SHARE", "weight_pct": 25.0, "entry_date": "2026-12-01", "strategy_id": "csi_index_rebalance"},
        ]
        self.assertEqual(
            _select_csi_post_announce_swaps(
                recs, held_today, set(), {"001399"}, "2026-12-01", "2026-11-28", "2026-12-07", hub,
                off_300_adds={"001399"}, prior_cycle_swaps=0,
            ),
            [],
        )

        # 3) Window cutoff after E-4 (e.g. 2026-12-08 > 2026-12-07) yields no swaps
        self.assertEqual(
            _select_csi_post_announce_swaps(
                recs, held, set(), {"001399"}, "2026-12-08", "2026-11-28", "2026-12-07", hub,
                off_300_adds={"001399"}, prior_cycle_swaps=0,
            ),
            [],
        )

        # 4) Cycle swap budget cap (max_per_cycle = 8) enforces remaining quota & 1.8% gap floor
        sw_cap1 = _select_csi_post_announce_swaps(
            recs, held, set(), {"001399", "300999"}, "2026-12-01", "2026-11-28", "2026-12-07", hub,
            off_300_adds={"001399"}, prior_cycle_swaps=7,
        )
        self.assertEqual(len(sw_cap1), 1)
        self.assertEqual(sw_cap1[0][0]["code"], "688249")
        self.assertEqual(
            _select_csi_post_announce_swaps(
                recs, held, set(), {"001399"}, "2026-12-01", "2026-11-28", "2026-12-07", hub,
                off_300_adds={"001399"}, prior_cycle_swaps=8,
            ),
            [],
        )
        # With EV gap strictly below 1.8% (e.g. 688729 EV 1.65 vs 001399 EV 3.40 -> 1.75%), swap does not fire
        recs_narrow = [dict(r, expected_return_pct=3.40) if r["code"] == "001399" else r for r in recs]
        sw_narrow = _select_csi_post_announce_swaps(
            recs_narrow, [held[1]], set(), {"001399"}, "2026-12-01", "2026-11-28", "2026-12-07", hub,
            off_300_adds={"001399"}, prior_cycle_swaps=7,
        )
        self.assertEqual(sw_narrow, [])

        # 5) Stage-2 cash allocation deploys full freed cash without stranding when top held slots hit 30% cap,
        #    and prioritizes Pure CSI 300 over higher-EV CSI 500 candidates
        stage2_recs = [
            {"code": "300999", "name": "CSI500干扰", "strategy_id": "csi_index_rebalance", "index_code": "000905", "direction": "STRONG_BUY", "risk_penalty": 0.0, "expected_return_pct": 5.20, "final_score": 92.0},
            {"code": "001248", "name": "华润新能源", "strategy_id": "csi_index_rebalance", "index_code": "000300", "direction": "STRONG_BUY", "risk_penalty": 0.0, "expected_return_pct": 3.42, "final_score": 80.0},
            {"code": "002379", "name": "宏桥控股", "strategy_id": "csi_index_rebalance", "index_code": "000300", "direction": "STRONG_BUY", "risk_penalty": 0.0, "expected_return_pct": 3.18, "final_score": 78.2},
            {"code": "601168", "name": "西部矿业", "strategy_id": "csi_index_rebalance", "index_code": "000300", "direction": "STRONG_BUY", "risk_penalty": 0.0, "expected_return_pct": 2.71, "final_score": 74.7},
        ]
        stage2_held = [
            {"code": "001248", "name": "华润新能源", "weight_pct": 26.0},
            {"code": "002379", "name": "宏桥控股", "weight_pct": 26.0},
            {"code": "002080", "name": "中材科技", "weight_pct": 26.0},
        ]
        allocs = _select_csi_stage2_allocations(
            stage2_recs, stage2_held, sold_codes=set(), off_confirmed_all={"001248", "002379", "601168", "300999"},
            avail_now=22.0, off_300_adds={"001248", "002379", "601168"},
        )
        alloc_map = {r["code"]: (aw, cur_w) for r, aw, _, cur_w in allocs}
        self.assertNotIn("300999", alloc_map)
        self.assertEqual(set(alloc_map.keys()), {"001248", "002379", "601168"})
        self.assertAlmostEqual(sum(aw for aw, _ in alloc_map.values()), 22.0, places=1)
        for aw, cur_w in alloc_map.values():
            self.assertLessEqual(cur_w + aw, CSI_SINGLE_STOCK_CAP_PCT + 0.01)
        self.assertLessEqual(len({p["code"] for p in stage2_held} | set(alloc_map.keys())), CSI_MAX_STOCKS)

        # 6) Test DB isolation via CARBON_QUANT_DB_PATH & monotone 17-cycle isotonic conditional EV forecast
        from carbon_quant.strategies.csi_rebalance import _predict_post_announce_conditional_ev

        self.assertNotEqual(str(hub.db_path.resolve()), str((ROOT / "data_store" / "carbon_quant.db").resolve()))
        ev_hi, wr_hi = _predict_post_announce_conditional_ev(3.7, remaining_tdays=9)
        ev_xb, wr_xb = _predict_post_announce_conditional_ev(3.0, remaining_tdays=9)
        ev_hk, wr_hk = _predict_post_announce_conditional_ev(2.1, remaining_tdays=9)
        ev_lo, wr_lo = _predict_post_announce_conditional_ev(-1.0, remaining_tdays=9)
        self.assertGreater(ev_hi, ev_xb)
        self.assertGreater(ev_xb, ev_hk)
        self.assertGreater(ev_hk, ev_lo)
        self.assertGreater(wr_hi, wr_hk)
        self.assertGreater(wr_hk, wr_lo)
        self.assertGreaterEqual(ev_xb, 1.5)
        self.assertGreaterEqual(wr_xb, 57.0)
        self.assertLessEqual(ev_hk, 0.2)
        self.assertLess(wr_hk, 50.0)

    def test_security_web_llm_disabled_and_proxied_mutation_lockdown(self) -> None:
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import create_app

        app = create_app()
        client = TestClient(app)

        for method, path in [
            ("GET", "/api/llm/profiles"),
            ("GET", "/api/llm/templates"),
            ("GET", "/api/llm/tasks"),
            ("POST", "/api/llm/web-task"),
            ("POST", "/api/llm/semantic-score"),
            ("POST", "/api/research/deep-dive"),
        ]:
            resp = client.get(path) if method == "GET" else client.post(path, json={})
            self.assertEqual(resp.status_code, 403, f"Expected 403 for {method} {path}, got {resp.status_code}")

        # Proxied (X-Forwarded-For) POST mutations MUST be blocked with 403
        for mpath in ("/api/portfolio/reset", "/api/explorer/seed"):
            r_mut = client.post(
                mpath,
                headers={"X-Forwarded-For": "203.0.113.99"},
            )
            self.assertEqual(r_mut.status_code, 403, f"Expected 403 for proxied {mpath}, got {r_mut.status_code}")

    def test_unified_15d_score_no_kink_dividend_tax_deletion_shield_and_v2_ui_ops(self) -> None:
        from pathlib import Path
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import create_app
        from carbon_quant.scoring.composer import MultiStrategyComposer
        from carbon_quant.scoring.dividend_tax import DividendTaxEvaluator
        from carbon_quant.strategies.base import SellPlan, StrategySignal

        comp = MultiStrategyComposer()

        def _mk_sig(code: str, sid: str, idx: str, ev: float, hold_d: int, q_raw: float = 80.0) -> StrategySignal:
            return StrategySignal(
                code=code, name=code, market="SZ" if code.startswith(("0", "3")) else "SH",
                strategy_id=sid, index_code=idx, event_type=sid.upper(), direction="BUY",
                consensus_tier="CORE", quant_score=q_raw, inclusion_prob=1.0, confidence=0.85,
                current_price=20.0, admc_yi=300.0, adv20_yi=3.0, est_weight_delta_pct=0.2,
                net_passive_flow_yi=1.2, flow_impact_days=2.0, expected_return_pct=ev,
                capital_annualized_return_pct=40.0, as_of_date="2026-11-30", entry_window="09:35",
                sell_plan=SellPlan("E0", "2026-12-15", hold_d, 15.0, 0.0, "exit", "none"),
                factor_scores={"alpha": 1.0}, rationale="test", extra={},
            )

        sig_csi_hi = _mk_sig("001399", "csi_index_rebalance", "000300", 3.78, 5)
        sig_csi_lo = _mk_sig("601168", "csi_index_rebalance", "000300", 2.61, 5)
        sig_star = _mk_sig("300001", "star50_chinext_rebal", "399006", 3.61, 15)
        sig_o6 = _mk_sig("000001", "u3_midsmall_multifactor", "000852", 1.00, 10)
        sig_cal20 = _mk_sig("510300", "calendar_beta_etf", "000300", 1.35, 20)
        sig_cal25 = _mk_sig("510500", "calendar_beta_etf", "000905", 1.35, 25)
        fake_risk = {c: {"regime": "general", "total_penalty": 0.0, "penalties": [], "fund_crowding": None} for c in ("001399", "601168", "300001", "000001", "510300", "510500")}
        with patch.object(comp.rebalance_strat, "generate_cycle_signals", return_value=[sig_csi_hi, sig_csi_lo]), \
             patch.object(comp.weight_strat, "generate_signals", return_value=[]), \
             patch.object(comp.star50_strat, "generate_signals", return_value=[sig_star]), \
             patch.object(comp.csi1000_strat, "generate_signals", return_value=[]), \
             patch.object(comp.u3_strat, "generate_signals", return_value=[sig_o6]), \
             patch.object(comp.calendar_strat, "generate_signals", return_value=[sig_cal20, sig_cal25]), \
             patch.object(comp.div_fcf_strat, "generate_signals", return_value=[]), \
             patch.object(comp.hstech_strat, "generate_signals", return_value=[]), \
             patch.object(comp.chip_strat, "generate_signals", return_value=[]), \
             patch.object(comp.pead_strat, "generate_signals", return_value=[]), \
             patch.object(comp.momentum_strat, "generate_signals", return_value=[]), \
             patch.object(comp.buyback_strat, "generate_signals", return_value=[]), \
             patch.object(comp.risk_overlay, "evaluate_batch", return_value=fake_risk), \
             patch.object(comp.hub, "get_live_quotes", return_value={}):
            out = comp.build_recommendations(enable_companion_strategies=True, top_k=10)
        by_c = {r["code"]: r for r in out["recommendations"]}
        # Guard against countdown hold_days=5 inflating event payoff into 98.0 ceiling
        score_378 = float(by_c["001399"]["final_score"])
        score_261 = float(by_c["601168"]["final_score"])
        self.assertGreaterEqual(score_378, 78.0)
        self.assertLessEqual(score_378, 86.0)
        self.assertGreaterEqual(score_261, 70.0)
        self.assertLessEqual(score_261, 77.0)
        self.assertGreaterEqual(score_378 - score_261, 5.0)
        self.assertGreater(by_c["300001"]["final_score"], by_c["000001"]["final_score"])
        self.assertGreater(by_c["000001"]["final_score"], by_c["510300"]["final_score"])
        # Smooth continuous 15/hold_days scaling (no discrete jump at >20d)
        self.assertGreater(by_c["510300"]["final_score"], by_c["510500"]["final_score"])

        import pandas as pd
        from unittest.mock import patch as _patch
        fake_div_df = pd.DataFrame([
            {
                "code": "600000",
                "PLAN_NOTICE_DATE": "2026-06-01",
                "EQUITY_RECORD_DATE": "2026-06-15",
                "EX_DIVIDEND_DATE": "2026-06-16",
                "PRETAX_BONUS_RMB": 5.0,
            }
        ])
        ev = DividendTaxEvaluator()
        with _patch("carbon_quant.scoring.dividend_tax.pd.read_parquet", return_value=fake_div_df), \
             _patch("pathlib.Path.exists", return_value=True), \
             _patch("pathlib.Path.glob", return_value=[Path("em_div_test.parquet")]):
            dtax = ev.evaluate_batch(["600000"], as_of_date="2026-06-10", hold_calendar_days=15, prices={"600000": 10.0})
        self.assertIn("600000", dtax)
        self.assertAlmostEqual(dtax["600000"]["tax_drag_pct"], 1.0, places=2)
        self.assertIn("分红税", dtax["600000"]["warning_badge"])

        app = create_app()
        client = TestClient(app)

        r_ord = client.get("/api/portfolio/orders")
        self.assertEqual(r_ord.status_code, 200)
        ord_data = r_ord.json()
        all_rows = (ord_data.get("buy_orders") or []) + (ord_data.get("hold_positions") or [])
        self.assertLessEqual(len(ord_data.get("hold_positions") or []), 5)
        for row in ord_data.get("buy_orders") or []:
            self.assertIn("ref_amount_200w_wan", row)
            self.assertIn("risk_tier_badge", row)
            self.assertIn("suggested_buy_limit_price", row)
        for row in all_rows:
            self.assertIn("quant_score", row)

        self.assertEqual(client.get("/api/data/freshness").status_code, 200)
        self.assertEqual(client.get("/api/explorer/campaigns").status_code, 200)

        v2_html = (Path(__file__).resolve().parents[1] / "carbon_quant" / "web" / "v2.html").read_text(encoding="utf-8")
        self.assertNotIn("fonts.googleapis.com", v2_html)
        self.assertNotIn("tab-backtest", v2_html)
        self.assertLess(v2_html.index('data-tab="tab-u3-o6"'), v2_html.index('data-tab="tab-ops"'))

    def test_prewarmed_snapshot_cache_multisource_swr_and_canonical_rec_keys(self) -> None:
        import json
        import os
        import time
        from datetime import datetime, timezone
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import create_app
        from carbon_quant.api.snapshot_cache import (
            StaticSnapshotCache,
            build_overview_snapshot,
            build_portfolio_orders_snapshot,
        )
        from carbon_quant.data import get_data_hub
        from carbon_quant.scoring.composer import (
            DEFAULT_PRECOMPUTED_CACHE_PROFILES,
            MultiStrategyComposer,
            canonicalize_rebalance_indices,
        )

        # 1. Canonicalization & precomputed profile coverage
        self.assertEqual(
            canonicalize_rebalance_indices(("000300", "000905", "000852", "000688", "399006"), True),
            ("000300", "000905"),
        )
        for _mode, _idxs, _comp, tk in DEFAULT_PRECOMPUTED_CACHE_PROFILES:
            self.assertGreaterEqual(tk, 32)

        # 2. Multi-process disk mtime detection & Stale-While-Revalidate (SWR)
        with tempfile.TemporaryDirectory(prefix="cq_snap_swr_") as tmpd:
            sc = StaticSnapshotCache(Path(tmpd))
            v1 = sc.get_or_build("demo", "v1|t1", lambda: {"ver": 1}, max_age_sec=60.0)
            self.assertEqual(v1["ver"], 1)

            # Simulate another process (e.g. quant-explorer) writing a newer snapshot directly to disk
            fp = Path(tmpd) / "demo.json"
            fp.write_text(json.dumps({"_tag": "v1|t1", "_ts": time.time() + 10.0, "data": {"ver": 2}}), encoding="utf-8")
            os.utime(fp, (time.time() + 20.0, time.time() + 20.0))
            v2 = sc.get_or_build("demo", "v1|t1", lambda: {"ver": 999}, max_age_sec=60.0)
            self.assertEqual(v2["ver"], 2)

            # SWR returns stale cached value immediately without blocking while rebuilding in background
            called = {"n": 0}
            done_ev = __import__("threading").Event()

            def _slow_builder() -> dict:
                called["n"] += 1
                time.sleep(0.05)
                done_ev.set()
                return {"ver": 3}

            swr_res = sc.get_or_build(
                "demo",
                "v1|t2",
                _slow_builder,
                max_age_sec=60.0,
                allow_stale_revalidate=True,
                schema_prefix="v1|",
            )
            self.assertEqual(swr_res["ver"], 2)
            self.assertTrue(done_ev.wait(timeout=3.0))
            time.sleep(0.05)
            v3 = sc.get_or_build("demo", "v1|t2", _slow_builder, max_age_sec=60.0)
            self.assertEqual(v3["ver"], 3)
            self.assertEqual(called["n"], 1)

        # 3. Recommendation cache hits canonical 5-index URL & does not expire off-hours (>4h age)
        hub = get_data_hub()
        comp = MultiStrategyComposer(hub=hub)
        test_mode = "__unit_test_swr_mode__"
        ck = hub.make_recommendation_cache_key(test_mode, "000300,000905", True, 40)
        cur_vid = str(comp.get_active_weights().get("version_id", ""))
        live_ctx = hub.resolve_action_trading_context()
        try:
            cyc_id = str(comp.rebalance_strat.registry.get_active_or_next_cycle(live_ctx["target_action_date"]).get("cycle_id") or "")
            off_cnt = len(hub.get_official_rebalance_events(cyc_id))
        except Exception:
            off_cnt = 0
        sample_payload = {
            "weights_info": {"version_id": cur_vid},
            "strategy_scorecard": [],
            "trading_context": {"target_action_date": live_ctx["target_action_date"]},
            "official_events_count": off_cnt,
            "selection_mode": test_mode,
            "total_candidates": 2,
            "recommendations": [
                {
                    "code": "600487",
                    "name": "亨通光电",
                    "strategy_id": "csi_index_rebalance",
                    "index_code": "000300",
                    "event_type": "FRESH_CSI300_ADD",
                    "direction": "STRONG_BUY",
                    "consensus_tier": "CORE",
                    "inclusion_prob": 1.0,
                    "adv20_yi": 10.0,
                    "flow_impact_days": 0.8,
                    "expected_return_pct": 3.5,
                    "final_score": 82.0,
                    "extra": {"is_official_announced": True},
                },
                {
                    "code": "002379",
                    "name": "中科曙光",
                    "strategy_id": "csi_index_rebalance",
                    "index_code": "000300",
                    "event_type": "FRESH_CSI300_ADD",
                    "direction": "BUY",
                    "consensus_tier": "CORE",
                    "inclusion_prob": 0.8,
                    "adv20_yi": 12.0,
                    "flow_impact_days": 0.6,
                    "expected_return_pct": 2.4,
                    "final_score": 74.0,
                    "extra": {},
                },
            ],
        }
        try:
            hub.upsert_recommendation_cache(
                selection_mode=test_mode,
                indices_key="000300,000905",
                enable_companion=True,
                top_k=40,
                weights_version_id=cur_vid,
                trigger_reason="unit_test_offhours",
                market_session="AFTER_HOURS",
                compute_ms=10.0,
                payload=sample_payload,
            )
            # Backdate generated_at by 7 hours (>14400s) and verify ZERO recompute during AFTER_HOURS
            seven_h_ago = datetime.fromtimestamp(time.time() - 25200.0, tz=timezone.utc).isoformat()
            with hub._db_lock:
                conn = hub._connect()
                try:
                    conn.execute("UPDATE recommendation_cache SET generated_at=? WHERE cache_key=?", (seven_h_ago, ck))
                    conn.commit()
                finally:
                    conn.close()

            off_ctx = {**live_ctx, "market_session": "AFTER_HOURS"}
            with patch.object(hub, "resolve_action_trading_context", return_value=off_ctx), \
                 patch.object(comp, "build_recommendations", side_effect=AssertionError("Should NOT recompute on off-hours cache hit")):
                got = comp.get_recommendations_cached(
                    selection_mode=test_mode,
                    enable_companion_strategies=True,
                    enable_llm_semantic_top_n=0,
                    top_k=32,
                    target_indices=("000300", "000905", "000852", "000688", "399006"),
                    force_refresh=False,
                )
            self.assertTrue(got["cache_meta"]["cache_hit"])
            self.assertFalse(got["cache_meta"]["stale_revalidating"])
            self.assertEqual(len(got["recommendations"]), 2)
        finally:
            with hub._db_lock:
                conn = hub._connect()
                try:
                    conn.execute("DELETE FROM recommendation_cache WHERE cache_key=?", (ck,))
                    conn.commit()
                finally:
                    conn.close()

        # 4. Snapshot tags ignore unrelated SQLite writes and POST_CLOSE <-> AFTER_HOURS flips
        with tempfile.TemporaryDirectory(prefix="cq_tag_stable_") as tmpd2:
            sc2 = StaticSnapshotCache(Path(tmpd2))
            ctx_post = {**live_ctx, "market_session": "POST_CLOSE"}
            ctx_after = {**live_ctx, "market_session": "AFTER_HOURS"}
            with patch.object(hub, "resolve_action_trading_context", return_value=ctx_post), \
                 patch.object(hub, "storage_summary", return_value={}):
                build_overview_snapshot(sc2, force_refresh=True, allow_swr=False)
            # Unrelated table write in recommendation_cache
            hub.upsert_recommendation_cache(
                selection_mode="__unrelated_noise__",
                indices_key="000300",
                enable_companion=True,
                top_k=40,
                weights_version_id="v",
                trigger_reason="noise",
                market_session="AFTER_HOURS",
                compute_ms=1.0,
                payload={"recommendations": [{"code": "000001"}]},
            )
            try:
                with patch.object(hub, "resolve_action_trading_context", return_value=ctx_after), \
                     patch.object(hub, "get_total_passive_aum_by_index", side_effect=AssertionError("Overview tag should remain valid")):
                    ov_hit = build_overview_snapshot(sc2, force_refresh=False, allow_swr=False)
                self.assertEqual(ov_hit["trading_context"]["market_session"], "AFTER_HOURS")
            finally:
                with hub._db_lock:
                    conn = hub._connect()
                    try:
                        conn.execute("DELETE FROM recommendation_cache WHERE selection_mode='__unrelated_noise__'")
                        conn.commit()
                    finally:
                        conn.close()

        # 5. All 4-tab read endpoints return HTTP 200 (keep test fast via accuracy stub & smaller-top_k SWR verification)
        from carbon_quant.strategies.csi_rebalance import CSIRebalanceStrategy

        app = create_app()
        client = TestClient(app)
        with patch.object(CSIRebalanceStrategy, "evaluate_walk_forward_accuracy", return_value={}), \
             patch.object(MultiStrategyComposer, "build_recommendations", side_effect=AssertionError("Should hit cache / SWR without blocking")):
            for ep in (
                "/api/portfolio/orders",
                "/api/portfolio/performance",
                "/api/overview",
                "/api/signals/recommendations?selection_mode=active_champion&indices=000300%2C000905%2C000852%2C000688%2C399006&enable_companion=true&llm_top_n=0&top_k=28&force_refresh=false",
                "/api/signals/recommendations?selection_mode=active_champion&indices=000300%2C000905%2C000852%2C000688%2C399006&enable_companion=true&llm_top_n=0&top_k=32&force_refresh=false",
                "/api/index/official-rebalance-flows?force_refresh=false",
                "/api/signals/accuracy?model_type=ensemble&force_refresh=false",
                "/api/u3-multifactor/dashboard?top_n=5&strict_veto=false&force_refresh=false&include_intraday=true",
                "/api/data/freshness",
                "/api/explorer/campaigns",
            ):
                r_ep = client.get(ep)
                self.assertEqual(r_ep.status_code, 200, f"{ep} returned {r_ep.status_code}")

    def test_hk_connect_radar_t2_scoring_and_opportunity_cost_hurdle(self) -> None:
        from datetime import datetime, timedelta, timezone
        from pathlib import Path
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from carbon_quant.api.app import create_app
        from carbon_quant.monitor import get_index_weight_monitor, PortfolioOrderEngine
        from carbon_quant.scoring import MultiStrategyComposer
        from carbon_quant.strategies.base import SellPlan, StrategySignal
        from carbon_quant.strategies.hstech_weight_cap import HSTECHWeightCapStrategy

        # 1. Verify IndexWeightMonitor & HSTECHWeightCapStrategy read `data_store/hstech/constituents.parquet` & `events.parquet`
        mon = get_index_weight_monitor()
        hdir = mon._resolve_hstech_dir()
        if hdir is not None and (hdir / "events.parquet").exists():
            diag_ann = mon._analyze_hstech_live_weights("2026-12-01", passive_aum_yi=2680.0)
            self.assertEqual(diag_ann["data_mode"], "OFFICIAL_ANNOUNCED")
            self.assertTrue(len(diag_ann["cap_reset_ups"]) > 0 or len(diag_ann["cap_breaches"]) > 0)
            diag_pre = mon._analyze_hstech_live_weights("2026-08-10", passive_aum_yi=2680.0)
            self.assertIn(diag_pre["data_mode"], ("LIVE_DRIFT_DIAGNOSTIC", "OFFICIAL_ANNOUNCED"))

            hs = HSTECHWeightCapStrategy(mon.hub)
            sigs_dec = hs.generate_signals(as_of_date="2026-12-01", top_n=8)
            self.assertGreater(len(sigs_dec), 0)
            for s in sigs_dec:
                self.assertIn("canonical_hk_hold_days", s.extra)
                self.assertEqual(s.extra.get("ashare_occupied_days_incl_t2"), int(s.extra["canonical_hk_hold_days"]) + 2)

        # 2. Verify Composer (hold + 2) T+2 penalty scoring & cross-strategy monotonicity
        comp = MultiStrategyComposer()
        comp.hub.list_strategy_scores = lambda: {}  # type: ignore[method-assign]

        def _mk(code: str, sid: str, idx: str, ev: float, hd: int, mkt: str = "CN", direc: str = "BUY", ex: dict = None):
            return StrategySignal(
                code=code,
                name=code,
                market=mkt,
                strategy_id=sid,
                index_code=idx,
                event_type="TEST_EV",
                direction=direc,
                consensus_tier="NON_CONSENSUS_SWEET_SPOT",
                quant_score=75.0,
                inclusion_prob=0.95,
                confidence=0.85,
                current_price=20.0,
                admc_yi=100.0,
                adv20_yi=1.0,
                est_weight_delta_pct=1.0,
                net_passive_flow_yi=5.0,
                flow_impact_days=3.0,
                expected_return_pct=ev,
                capital_annualized_return_pct=60.0,
                as_of_date="2026-09-01",
                entry_window="TEST",
                sell_plan=SellPlan("E0", "2026-09-15", hd, 10.0, 0.0, "E0", "None"),
                factor_scores={sid: 75.0},
                rationale="test",
                extra=ex or {},
            )

        sig_csi = _mk("001399", "csi_index_rebalance", "000300", 3.80, 10)
        sig_hk_buy = _mk("03750.HK", "hstech_weight_cap", "HSTECH", 2.35, 7, mkt="HK", direc="BUY", ex={"canonical_hk_hold_days": 7})
        sig_o6 = _mk("000001", "u3_midsmall_multifactor", "000852", 1.00, 10)
        sig_hk_watch = _mk("09988.HK", "hstech_weight_cap", "HSTECH", 0.45, 8, mkt="HK", direc="WATCH", ex={"canonical_hk_hold_days": 8})
        fake_risk = {c: {"regime": "general", "total_penalty": 0.0, "penalties": [], "fund_crowding": None} for c in ("001399", "03750.", "000001", "09988.")}
        with patch.object(comp.rebalance_strat, "generate_cycle_signals", return_value=[sig_csi]), \
             patch.object(comp.weight_strat, "generate_signals", return_value=[]), \
             patch.object(comp.star50_strat, "generate_signals", return_value=[]), \
             patch.object(comp.csi1000_strat, "generate_signals", return_value=[]), \
             patch.object(comp.u3_strat, "generate_signals", return_value=[sig_o6]), \
             patch.object(comp.calendar_strat, "generate_signals", return_value=[]), \
             patch.object(comp.div_fcf_strat, "generate_signals", return_value=[]), \
             patch.object(comp.hstech_strat, "generate_signals", return_value=[sig_hk_buy, sig_hk_watch]), \
             patch.object(comp.chip_strat, "generate_signals", return_value=[]), \
             patch.object(comp.pead_strat, "generate_signals", return_value=[]), \
             patch.object(comp.momentum_strat, "generate_signals", return_value=[]), \
             patch.object(comp.buyback_strat, "generate_signals", return_value=[]), \
             patch.object(comp.risk_overlay, "evaluate_batch", return_value=fake_risk), \
             patch.object(comp.hub, "get_live_quotes", return_value={}):
            out = comp.build_recommendations(enable_companion_strategies=True, top_k=10)
        by_c = {r["code"]: r for r in out["recommendations"]}
        self.assertGreater(by_c["001399"]["final_score"], by_c["03750.HK"]["final_score"])
        self.assertGreater(by_c["03750.HK"]["final_score"], by_c["000001"]["final_score"])
        self.assertGreater(by_c["000001"]["final_score"], by_c["09988.HK"]["final_score"])
        self.assertLess(by_c["03750.HK"]["final_score"], 85.0)
        self.assertIn("T+2", " ".join(x.get("detail", "") for x in by_c["03750.HK"]["expected_return_breakdown"]))

        # 3. Verify PortfolioOrderEngine off-season (2026-09-01) opportunity-cost hurdle vs O6 & <= 5 cap
        eng = PortfolioOrderEngine()
        bj = timezone(timedelta(hours=8))
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        mock_u3 = {
            "as_of_date": "2026-08-31",
            "holdings": [
                {"slot": i + 1, "code": f"30000{i}", "name": f"O6_{i}", "score_100": 66.0 - i * 0.2, "expected_10d_excess_pct": 1.0, "industry": f"IND{i}", "close": 20.0}
                for i in range(6)
            ],
            "ranked_pool_35": [
                {"rank": i + 1, "code": f"30000{i}", "name": f"O6_{i}", "score_100": 66.0 - i * 0.2, "expected_10d_excess_pct": 1.0, "industry": f"IND{i}", "close": 20.0}
                for i in range(10)
            ],
        }
        hk_strong = {
            "code": "09961.HK", "name": "携程集团-S", "market": "HK", "strategy_id": "hstech_weight_cap",
            "event_type": "HSTECH_ADD", "direction": "BUY", "final_score": 74.5, "expected_return_pct": 2.35,
            "current_price": 420.0, "suggested_buy_limit_price": 428.4, "risk_penalty": 0.0, "est_weight_delta_pct": 1.6,
            "sell_plan": {"target_exit_date": "2026-09-03", "expected_holding_days": 4},
            "extra": {"canonical_hk_hold_days": 4, "empirical_win_rate_pct": 71.4, "return_interval_label": "-6.5% ~ +12.5% (80%区间)"},
        }
        hk_weak = {**hk_strong, "code": "09988.HK", "final_score": 60.0, "expected_return_pct": 0.45}
        try:
            eng.reset_portfolio(clear_autopilot_history=True)
            with patch.object(eng.hub, "get_live_quotes", return_value={"000300": {"price": 3900.0, "last_close": 3900.0}, "000001": {"price": 3500.0, "last_close": 3500.0}}), \
                 patch.object(eng.hub, "get_index_close_map", return_value={"2026-08-31": 3900.0}):
                sheet_win = eng.build_daily_order_sheet([hk_strong], now_utc=datetime(2026, 8, 31, 20, 0, tzinfo=bj).astimezone(timezone.utc), auto_settle=False, u3_dashboard=mock_u3)
                hk_buys = [b for b in sheet_win["buy_orders"] if b["market"] == "HK_CONNECT"]
                self.assertEqual(len(hk_buys), 1)
                self.assertIn("T+2", hk_buys[0]["capital_occupancy_label"])
                self.assertIn("ref_amount_200w_wan", hk_buys[0])
                self.assertIn("risk_tier_badge", hk_buys[0])
                self.assertIsNotNone(hk_buys[0]["suggested_buy_limit_price"])
                self.assertLessEqual(len(sheet_win["buy_orders"]), 5)

                sheet_lose = eng.build_daily_order_sheet([hk_weak], now_utc=datetime(2026, 8, 31, 20, 0, tzinfo=bj).astimezone(timezone.utc), auto_settle=False, u3_dashboard=mock_u3)
                self.assertEqual(len([b for b in sheet_lose["buy_orders"] if b["market"] == "HK_CONNECT"]), 0)
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

        # 4. API endpoint & V2 frontend guards
        app = create_app()
        client = TestClient(app)
        r_hk = client.get("/api/index/hk-connect-radar")
        self.assertEqual(r_hk.status_code, 200)
        body = r_hk.json()
        self.assertEqual(body["status"], "OK")
        self.assertIn("schedule_and_overlap", body)
        self.assertEqual(len(body["schedule_and_overlap"]["four_quarters_overview"]), 4)
        self.assertIn("radar", body)
        self.assertIn("empirical_study", body)

        web_dir = Path(__file__).resolve().parents[1] / "carbon_quant" / "web"
        v2_html = (web_dir / "v2.html").read_text(encoding="utf-8")
        v2_js = (web_dir / "v2.js").read_text(encoding="utf-8")
        self.assertIn("v2HkRadarSection", v2_html)
        self.assertIn("v2HkCandidatesBody", v2_html)
        self.assertIn("v2HkDriftBox", v2_html)
        self.assertIn("v2InstParamStudyBody", v2_html)
        self.assertIn("style_drift_and_etf_flow", v2_js)
        self.assertIn("loadV2HkConnectRadar", v2_js)
        self.assertLess(v2_html.index('data-tab="tab-home"'), v2_html.index('data-tab="tab-index-rebal"'))
        self.assertLess(v2_html.index('data-tab="tab-index-rebal"'), v2_html.index('data-tab="tab-u3-o6"'))
        self.assertLess(v2_html.index('data-tab="tab-u3-o6"'), v2_html.index('data-tab="tab-ops"'))
        self.assertIn("style_drift_and_etf_flow", body)
        self.assertIn("institutional_param_study", body)
        if body["institutional_param_study"].get("available"):
            self.assertEqual(len(body["institutional_param_study"]["rows"]), 5)

    def test_tencent_hk_quote_string_field_meritocratic_hk_csi_routing_and_drift_advice(self) -> None:
        from datetime import datetime, timedelta, timezone
        from unittest.mock import MagicMock, patch
        from carbon_quant.data.adapters import TencentAdapter
        from carbon_quant.monitor.portfolio_orders import PortfolioOrderEngine
        from carbon_quant.strategies.hstech_weight_cap import (
            build_holder_trim_advice,
            get_hk_etf_redemption_and_drift_status,
        )

        # 1. Tencent HK quote with non-numeric 'XIAOMI-W' at index 46 must parse cleanly
        hk_fields = ["0"] * 50
        hk_fields[1] = "小米集团-W"
        hk_fields[3] = "25.66"
        hk_fields[4] = "26.72"
        hk_fields[5] = "26.10"
        hk_fields[31] = "-1.06"
        hk_fields[32] = "-3.97"
        hk_fields[44] = "510.2"
        hk_fields[45] = "640.5"
        hk_fields[46] = "XIAOMI-W"
        fake_raw = f'v_r_hk01810="{"~".join(hk_fields)}";\n'.encode("gbk")
        mock_resp = MagicMock()
        mock_resp.content = fake_raw
        mock_resp.read.return_value = fake_raw
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False
        ad = TencentAdapter()
        with patch("requests.Session.get", return_value=mock_resp), \
             patch("urllib.request.urlopen", return_value=mock_resp):
            q_out = ad.fetch_quotes(["01810.HK"])
        self.assertIn("01810.HK", q_out)
        self.assertAlmostEqual(q_out["01810.HK"]["price"], 25.66, places=2)
        self.assertAlmostEqual(q_out["01810.HK"]["change_pct"], -3.97, places=2)

        # 2. HSTECH style drift + ETF redemption status & Xiaomi holder advice
        eng = PortfolioOrderEngine()
        ds = get_hk_etf_redemption_and_drift_status(eng.hub, as_of_date="2026-12-01", allow_network=False)
        self.assertIn("redemption_ev_drag_pct", ds)
        self.assertIn("style_drift_note", ds)
        if ds["redemption_pressure_active"]:
            self.assertLess(ds["redemption_ev_drag_pct"], 0.0)
        adv = build_holder_trim_advice(
            {"code": "01810.HK", "name": "小米集团-W", "index_code": "HSTECH", "current_weight_pct": 10.36, "cap_pct": 8.0, "delta_pct": -2.36, "est_passive_flow_yi": -63.2},
            as_of_date="2026-12-01",
            hub=eng.hub,
            e0_date="2026-12-04",
        )
        self.assertEqual(adv["remaining_tdays_to_e0"], 3)
        self.assertIn("勿追跌做T", adv["action_badge"])
        self.assertIn("E+2", adv["holder_advice"])

        # 3. Meritocratic HK BUY inside CSI campaign (2026-12-01) must enter buy_orders when beating CSI hurdle
        bj = timezone(timedelta(hours=8))
        csi_recs = [
            {
                "code": f"00000{i+1}", "name": f"CSI_{i}", "market": "CN", "strategy_id": "csi_index_rebalance",
                "index_code": "000300", "event_type": "FRESH_CSI300_ADD", "direction": "BUY",
                "final_score": 81.0 - i * 0.5, "expected_return_pct": 2.4 - i * 0.1,
                "current_price": 15.0, "risk_penalty": 0.0, "extra": {"is_official_announced": True},
            }
            for i in range(4)
        ]
        hk_champ = {
            "code": "03750.HK", "name": "宁德时代", "market": "HK", "strategy_id": "hstech_weight_cap",
            "event_type": "HSTECH_ADD", "direction": "BUY", "final_score": 84.5, "expected_return_pct": 3.1,
            "current_price": 260.0, "suggested_buy_limit_price": 265.2, "risk_penalty": 0.0, "est_weight_delta_pct": 2.17,
            "sell_plan": {"target_exit_date": "2026-12-03", "expected_holding_days": 3},
            "extra": {"canonical_hk_hold_days": 3, "empirical_win_rate_pct": 71.4, "return_interval_label": "-6.5% ~ +12.5% (80%区间)"},
        }
        hk_laggard = {**hk_champ, "code": "06869.HK", "final_score": 74.0, "expected_return_pct": 1.6}
        db_snap = self._snapshot_autopilot_tables(eng.hub)
        try:
            eng.reset_portfolio(clear_autopilot_history=True)
            with patch.object(eng.hub, "get_live_quotes", return_value={"000300": {"price": 3950.0, "last_close": 3950.0}, "000001": {"price": 3550.0, "last_close": 3550.0}}), \
                 patch.object(eng.hub, "get_index_close_map", return_value={"2026-12-01": 3950.0}):
                sh_win = eng.build_daily_order_sheet(csi_recs + [hk_champ], now_utc=datetime(2026, 12, 1, 10, 0, tzinfo=bj).astimezone(timezone.utc), auto_settle=False)
                self.assertTrue(any(b["code"] == "03750.HK" and b["market"] == "HK_CONNECT" for b in sh_win["buy_orders"]))
                sh_lose = eng.build_daily_order_sheet(csi_recs + [hk_laggard], now_utc=datetime(2026, 12, 1, 10, 0, tzinfo=bj).astimezone(timezone.utc), auto_settle=False)
                self.assertFalse(any(b["market"] == "HK_CONNECT" for b in sh_lose["buy_orders"]))
        finally:
            self._restore_autopilot_tables(eng.hub, db_snap)
            eng._reconciled_nav_sig = None

    def test_ipo_subnew_optional_strategy_pit_rigor_monotonic_score_and_ui(self) -> None:
        """Guards PIT lockup filtering, unified 15d score monotonicity, read-only optional order overlay, and V2 UI tab order."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import pandas as pd
        from fastapi.testclient import TestClient

        from carbon_quant.api.app import create_app
        from carbon_quant.monitor.portfolio_orders import PortfolioOrderEngine
        from carbon_quant.scoring.composer import MultiStrategyComposer
        from carbon_quant.strategies.base import SellPlan, StrategySignal
        from carbon_quant.strategies.ipo_subnew_contrarian import IPOSubNewContrarianStrategy

        # 1. Exact lockup classification: 首发机构配售 ONLY (never 定向增发 or 原股东)
        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp)
            lk_dir = vdir / "em" / "lockup"
            lk_dir.mkdir(parents=True)
            pd.DataFrame(
                [
                    {"code": "001237.SZ", "SECURITY_NAME_ABBR": "惠康科技", "FREE_DATE": "2026-11-23", "FREE_SHARES_TYPE": "首发机构配售股份", "LIFT_MARKET_CAP": 9717.0, "FREE_SHARES": 2000000},
                    {"code": "600367.SH", "SECURITY_NAME_ABBR": "红星发展", "FREE_DATE": "2026-11-23", "FREE_SHARES_TYPE": "定向增发机构配售股份", "LIFT_MARKET_CAP": 50000.0, "FREE_SHARES": 5000000},
                    {"code": "301449.SZ", "SECURITY_NAME_ABBR": "天溯计量", "FREE_DATE": "2026-12-23", "FREE_SHARES_TYPE": "首发原股东限售股份", "LIFT_MARKET_CAP": 80000.0, "FREE_SHARES": 8000000},
                ]
            ).to_parquet(lk_dir / "lockup_test.parquet", index=False)
            strat = IPOSubNewContrarianStrategy()
            inst_df, all_map, orig_avoid = strat._build_lockup_tables(
                vdir, {"001237", "600367", "301449"}, cutoff="2026-12-01", d_plus_30_cal="2026-12-31"
            )
            self.assertEqual(list(inst_df["c6"]), ["001237"])
            self.assertNotIn("600367", set(inst_df["c6"]))
            self.assertIn("301449", orig_avoid)
            self.assertIn("001237", all_map)

        # 2. Strict PIT cutoff check: historical signals never leak post-cutoff IPOs
        strat_live = IPOSubNewContrarianStrategy()
        hist_sigs = strat_live.generate_signals(as_of_date="2026-06-01", include_watch=True, top_n=10, allow_live_quotes=False)
        for s in hist_sigs:
            self.assertLessEqual(str((s.extra or {}).get("ipo_date") or ""), "2026-06-01")
            self.assertGreaterEqual(s.quant_score, 12.0)
            self.assertLessEqual(s.quant_score, 98.0)

        # 3. Cross-strategy 15d unified score monotonicity in MultiStrategyComposer
        comp = MultiStrategyComposer()

        def _mk(code: str, sid: str, idx: str, ev: float, hold_d: int, q_raw: float = 75.0) -> StrategySignal:
            return StrategySignal(
                code=code, name=code, market="SZ" if code.startswith(("0", "3")) else "SH",
                strategy_id=sid, index_code=idx, event_type=sid.upper(), direction="BUY",
                consensus_tier="CORE", quant_score=q_raw, inclusion_prob=1.0, confidence=0.80,
                current_price=20.0, admc_yi=100.0, adv20_yi=1.5, est_weight_delta_pct=0.0,
                net_passive_flow_yi=0.0, flow_impact_days=0.0, expected_return_pct=ev,
                capital_annualized_return_pct=35.0, as_of_date="2026-12-01", entry_window="09:35",
                sell_plan=SellPlan("15d", "2026-12-22", hold_d, 16.0, 0.0, "exit", "none"),
                factor_scores={"alpha": 1.0}, rationale="test", extra={},
            )

        sig_csi = _mk("001399", "csi_index_rebalance", "000300", 3.78, 15, 85.0)
        sig_240 = _mk("601168", "csi_index_rebalance", "000300", 2.61, 15, 76.0)
        sig_u3 = _mk("002460", "u3_midsmall_multifactor", "000852", 1.05, 10, 67.5)
        sig_star = _mk("688041", "star50_chinext_rebal", "000688", 1.80, 9, 68.0)
        sig_ipo = _mk("001237", "ipo_subnew_contrarian", "000852", 2.15, 15, 69.2)
        # Deliberate adversarial duplicates on U3 / STAR50 codes + minor satellite overlap on separate IPO code 001238
        sig_ipo_u3_dup = _mk("002460", "ipo_subnew_contrarian", "000852", 2.40, 15, 71.0)
        sig_ipo_star_dup = _mk("688041", "ipo_subnew_contrarian", "000852", 2.40, 15, 71.0)
        sig_ipo_minor = _mk("001238", "ipo_subnew_contrarian", "000852", 2.15, 15, 69.2)
        sig_chip_dup = _mk("001238", "chip_concentration", "000852", 0.30, 10, 45.0)
        sig_buyback_dup = _mk("001238", "share_buyback_event", "000852", 0.40, 20, 42.0)
        sig_cal = _mk("510300", "calendar_beta_etf", "000300", 1.35, 20, 62.0)
        fake_risk = {
            c: {"regime": "general", "total_penalty": 0.0, "penalties": [], "fund_crowding": None}
            for c in ("001399", "601168", "002460", "688041", "001237", "001238", "510300")
        }
        with patch.object(comp.rebalance_strat, "generate_cycle_signals", return_value=[sig_csi, sig_240]), \
             patch.object(comp.weight_strat, "generate_signals", return_value=[]), \
             patch.object(comp.star50_strat, "generate_signals", return_value=[sig_star]), \
             patch.object(comp.csi1000_strat, "generate_signals", return_value=[]), \
             patch.object(comp.u3_strat, "generate_signals", return_value=[sig_u3]), \
             patch.object(comp.calendar_strat, "generate_signals", return_value=[sig_cal]), \
             patch.object(comp.div_fcf_strat, "generate_signals", return_value=[]), \
             patch.object(comp.hstech_strat, "generate_signals", return_value=[]), \
             patch.object(comp.chip_strat, "generate_signals", return_value=[sig_chip_dup]), \
             patch.object(comp.pead_strat, "generate_signals", return_value=[]), \
             patch.object(comp.momentum_strat, "generate_signals", return_value=[]), \
             patch.object(comp.buyback_strat, "generate_signals", return_value=[sig_buyback_dup]), \
             patch.object(comp.ipo_subnew_strat, "generate_signals", return_value=[sig_ipo, sig_ipo_u3_dup, sig_ipo_star_dup, sig_ipo_minor]), \
             patch.object(comp.risk_overlay, "evaluate_batch", return_value=fake_risk), \
             patch.object(comp.hub, "get_live_quotes", return_value={}):
            out_default = comp.build_recommendations(enable_companion_strategies=True, top_k=15)
            out_with_ipo = comp.build_recommendations(enable_companion_strategies=True, top_k=15, enable_optional_ipo=True)
        by_def = {r["code"]: r for r in out_default["recommendations"]}
        by_opt = {r["code"]: r for r in out_with_ipo["recommendations"]}
        self.assertNotIn("001237", by_def)
        self.assertIn("001237", by_opt)
        self.assertGreater(by_opt["001399"]["final_score"], by_opt["601168"]["final_score"])
        self.assertGreater(by_opt["601168"]["final_score"], by_opt["001237"]["final_score"])
        self.assertGreater(by_opt["001237"]["final_score"], by_opt["510300"]["final_score"])
        self.assertEqual(by_opt["001237"]["risk_tier_code"], "HIGH_BETA_AGGRESSIVE")
        # Core strategy invariance & zero resonance bonus assertions:
        self.assertEqual(by_opt["002460"]["final_score"], by_def["002460"]["final_score"])
        self.assertEqual(by_opt["002460"]["expected_return_pct"], by_def["002460"]["expected_return_pct"])
        self.assertEqual(by_opt["688041"]["final_score"], by_def["688041"]["final_score"])
        self.assertEqual(by_opt["688041"]["strategy_id"], "star50_chinext_rebal")
        self.assertEqual(by_opt["001238"]["resonance_bonus"], 0.0)
        self.assertFalse(
            any(b.get("key") == "resonance" for b in ((by_opt["001238"].get("scenario_forecast") or {}).get("breakdown") or []))
        )
        # 3b. Active 10-strategy panorama + demoted 4 strategies + zero truncation under small top_k
        pan = out_default.get("active_strategy_panorama") or []
        dem = out_default.get("demoted_inactive_strategies") or []
        self.assertEqual(len(pan), 10)
        self.assertEqual(len(dem), 4)
        pan_ids = {p["strategy_id"]: p for p in pan}
        for exp_sid in (
            "csi_index_rebalance",
            "csi1000_rebalance_flow",
            "index_weight_adjust",
            "star50_chinext_rebal",
            "hstech_weight_cap",
            "u3_midsmall_multifactor",
            "ipo_subnew_contrarian",
            "calendar_style_rotation",
            "dividend_fcf_quality",
            "pead_earnings_drift",
        ):
            self.assertIn(exp_sid, pan_ids)
        self.assertGreaterEqual(len(pan_ids["star50_chinext_rebal"]["top_rows"]), 1)
        self.assertEqual(pan_ids["star50_chinext_rebal"]["top_rows"][0]["code"], "688041")
        with patch.object(comp.rebalance_strat, "generate_cycle_signals", return_value=[sig_csi, sig_240]), \
             patch.object(comp.weight_strat, "generate_signals", return_value=[]), \
             patch.object(comp.star50_strat, "generate_signals", return_value=[sig_star]), \
             patch.object(comp.csi1000_strat, "generate_signals", return_value=[]), \
             patch.object(comp.u3_strat, "generate_signals", return_value=[sig_u3]), \
             patch.object(comp.calendar_strat, "generate_signals", return_value=[]), \
             patch.object(comp.div_fcf_strat, "generate_signals", return_value=[]), \
             patch.object(comp.hstech_strat, "generate_signals", return_value=[]), \
             patch.object(comp.chip_strat, "generate_signals", return_value=[]), \
             patch.object(comp.pead_strat, "generate_signals", return_value=[]), \
             patch.object(comp.momentum_strat, "generate_signals", return_value=[]), \
             patch.object(comp.buyback_strat, "generate_signals", return_value=[]), \
             patch.object(comp.ipo_subnew_strat, "generate_signals", return_value=[]), \
             patch.object(comp.risk_overlay, "evaluate_batch", return_value=fake_risk), \
             patch.object(comp.hub, "get_live_quotes", return_value={}):
            out_small = comp.build_recommendations(enable_companion_strategies=True, top_k=1)
        small_pan = {p["strategy_id"]: p for p in out_small["active_strategy_panorama"]}
        self.assertLess(len(out_small["recommendations"]), 4)
        self.assertNotIn("688041", {r["code"] for r in out_small["recommendations"]})
        self.assertEqual(small_pan["star50_chinext_rebal"]["top_rows"][0]["code"], "688041")

        # 4. Read-only optional order overlay + API contract + zero SQLite mutation
        eng = PortfolioOrderEngine()
        fake_radar = {
            "status": "OK",
            "strategy_id": "ipo_subnew_contrarian",
            "as_of_date": "2026-12-01",
            "hurdle_comparison": {"competing_strategy_label": "全天候 O6", "hurdle_score": 65.7, "beats_hurdle_count": 1},
            "strategy_meta": {"scientific_score": 73.19, "excess_per_period_pct": 2.96, "t_stat": 3.42, "dsr_prob": 0.9896, "win_rate_pct": 66.7, "sample_size": 347},
            "candidates": [
                {
                    "code": "001237", "name": "惠康科技", "market": "SZ", "strategy_id": "ipo_subnew_contrarian",
                    "event_type": "IPO_6M_INST_LOCKUP_CLEARING", "direction": "BUY", "beats_hurdle": True,
                    "action_label": "可选配置 20% (过门槛)", "risk_tier_code": "HIGH_BETA_AGGRESSIVE",
                    "risk_tier_badge": "⚡ 高弹性·高波动", "target_weight_pct": 20.0, "ref_amount_200w_wan": 40.0,
                    "final_score": 69.2, "quant_score": 69.2, "current_price": 37.70,
                    "suggested_buy_limit_price": 38.25, "gap_up_score_rule": "限价38.25",
                    "entry_window": "建议 2026-12-02 09:30~09:40 限价 ≤¥38.25（期间+18%次日早盘止盈）", "expected_holding_days": 15,
                    "planned_exit_date": "2026-12-23", "occupied_days_label": "15 交易日",
                    "expected_return_pct": 2.15, "return_interval_label": "-8.9% ~ +16.5% (80%区间)",
                    "win_rate_pct": 66.7, "plain_reason": "测试信号",
                }
            ],
            "upcoming_6m_unlocks": [],
            "retail_frenzy_avoid": [],
            "empirical_report": strat_live.load_empirical_report(),
        }
        ov_hit = eng.build_optional_ipo_overlay({"hold_positions": [], "target_action_date": "2026-12-01"}, radar_payload=fake_radar)
        self.assertTrue(ov_hit["has_action"])
        self.assertEqual(len(ov_hit["suggested_orders"]), 1)
        ord0 = ov_hit["suggested_orders"][0]
        self.assertLessEqual(float(ord0["weight_pct"]), 20.0)
        for req_k in ("action_label", "risk_tier_badge", "ref_amount_200w_wan", "quant_score", "suggested_buy_limit_price", "expected_holding_days", "planned_exit_date", "expected_return_pct", "return_interval_label", "win_rate_pct"):
            self.assertIn(req_k, ord0)

        ov_empty = eng.build_optional_ipo_overlay({"hold_positions": [], "target_action_date": "2026-12-01"}, radar_payload={**fake_radar, "candidates": []})
        self.assertFalse(ov_empty["has_action"])
        self.assertIn("100%维持主策略持仓", ov_empty["summary"])

        app = create_app()
        client = TestClient(app)
        before_pos = eng.get_portfolio_state()["positions"]
        with patch("carbon_quant.api.app.build_ipo_subnew_radar_snapshot", return_value=fake_radar):
            r_rad = client.get("/api/ipo-subnew/radar")
            self.assertEqual(r_rad.status_code, 200)
            self.assertEqual(r_rad.json()["strategy_id"], "ipo_subnew_contrarian")
            # Default /api/portfolio/orders now enables IPO overlay automatically
            r_ord_def = client.get("/api/portfolio/orders")
            self.assertEqual(r_ord_def.status_code, 200)
            self.assertIn("optional_ipo_overlay", r_ord_def.json())
            self.assertTrue(r_ord_def.json()["optional_ipo_overlay"]["has_action"])
            r_ord_off = client.get("/api/portfolio/orders?include_optional_ipo=false")
            self.assertEqual(r_ord_off.status_code, 200)
            self.assertNotIn("optional_ipo_overlay", r_ord_off.json())
        after_pos = eng.get_portfolio_state()["positions"]
        self.assertEqual(before_pos, after_pos)

        # 5. V2 UI tab order & guards
        v2_html = (Path(__file__).resolve().parents[1] / "carbon_quant" / "web" / "v2.html").read_text(encoding="utf-8")
        self.assertNotIn("tab-backtest", v2_html)
        i_home = v2_html.index('data-tab="tab-home"')
        i_idx = v2_html.index('data-tab="tab-index-rebal"')
        i_u3 = v2_html.index('data-tab="tab-u3-o6"')
        i_ipo = v2_html.index('data-tab="tab-ipo-subnew"')
        i_ops = v2_html.index('data-tab="tab-ops"')
        self.assertLess(i_home, i_idx)
        self.assertLess(i_idx, i_u3)
        self.assertLess(i_u3, i_ipo)
        self.assertLess(i_ipo, i_ops)
        self.assertIn('id="v2ChkIncludeOptIpo" checked', v2_html)
        self.assertIn('id="v2IpoCandidatesBody"', v2_html)
        self.assertIn('id="v2SelRecStrategy"', v2_html)
        self.assertIn('id="v2ActivePanoramaBox"', v2_html)

        # 6. Empirical JSON sections, +18% TP rule, and orthogonal diagnostics
        emp_json = strat_live.load_empirical_report()
        self.assertIn("lockup_timing_curve", emp_json)
        self.assertIn("cross_strategy_overlap_audit", emp_json)
        self.assertIn("day1_to_10_ml_audit", emp_json)
        for s in hist_sigs:
            self.assertEqual(float(s.sell_plan.take_profit_pct), 18.0)
        if strat_live.hub.has_var_warehouse():
            _, _, _, diag_meta = strat_live._scan_universe_features(cutoff="2026-12-01", allow_live_quotes=False, allow_cninfo_live=False)
            self.assertIn("orthogonal_excluded_u3_count", diag_meta)
            self.assertIn("orthogonal_excluded_index_count", diag_meta)

    def test_cache_freshest_superset_and_post_announce_pulse_time_decay(self) -> None:
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        import pandas as pd
        from carbon_quant.data import get_data_hub
        from carbon_quant.strategies.csi_rebalance import (
            CSIRebalanceStrategy,
            _predict_post_announce_conditional_ev,
        )
        from carbon_quant.universes.index_registry import RebalanceCycle

        # 1. Recommendation cache: fresher top_k=40 wins over stale top_k=28, and upsert purges stale smaller keys
        hub = get_data_hub()
        mode_t = "__unit_test_fresh_superset__"
        ck28 = hub.make_recommendation_cache_key(mode_t, "000300,000905", True, 28)
        ck40 = hub.make_recommendation_cache_key(mode_t, "000300,000905", True, 40)
        try:
            hub.upsert_recommendation_cache(
                selection_mode=mode_t,
                indices_key="000300,000905",
                enable_companion=True,
                top_k=28,
                weights_version_id="v1",
                trigger_reason="old_28",
                market_session="POST_CLOSE",
                compute_ms=10.0,
                payload={"recommendations": [{"code": "000001"}]},
            )
            # Backdate top_k=28 entry
            old_iso = (datetime.now(timezone.utc) - timedelta(hours=40)).isoformat()
            with hub._db_lock:
                conn = hub._connect()
                try:
                    conn.execute("UPDATE recommendation_cache SET generated_at=? WHERE cache_key=?", (old_iso, ck28))
                    conn.commit()
                finally:
                    conn.close()

            # Insert fresher top_k=40 entry -> get(top_k=28) MUST return fresher top_k=40 & purge stale top_k=28!
            hub.upsert_recommendation_cache(
                selection_mode=mode_t,
                indices_key="000300,000905",
                enable_companion=True,
                top_k=40,
                weights_version_id="v1",
                trigger_reason="fresh_40",
                market_session="POST_CLOSE",
                compute_ms=12.0,
                payload={"recommendations": [{"code": "001399"}]},
            )
            hit28 = hub.get_recommendation_cache(mode_t, "000300,000905", True, 28)
            self.assertIsNotNone(hit28)
            assert hit28 is not None
            self.assertEqual(hit28["trigger_reason"], "fresh_40")
            self.assertEqual(hit28["payload"]["recommendations"][0]["code"], "001399")
            with hub._db_lock:
                conn = hub._connect()
                try:
                    left_old = conn.execute("SELECT 1 FROM recommendation_cache WHERE cache_key=?", (ck28,)).fetchone()
                finally:
                    conn.close()
            self.assertIsNone(left_old)
        finally:
            with hub._db_lock:
                conn = hub._connect()
                try:
                    conn.execute("DELETE FROM recommendation_cache WHERE cache_key IN (?, ?)", (ck28, ck40))
                    conn.commit()
                finally:
                    conn.close()

        # 2. Smooth monotone remaining-day calibration (exact preservation at 9, strictly decreasing 9 > 6 > 4 > 2)
        ev9, wr9 = _predict_post_announce_conditional_ev(3.2, remaining_tdays=9)
        ev6, _ = _predict_post_announce_conditional_ev(3.2, remaining_tdays=6)
        ev4, _ = _predict_post_announce_conditional_ev(3.2, remaining_tdays=4)
        ev2, _ = _predict_post_announce_conditional_ev(3.2, remaining_tdays=2)
        self.assertGreater(ev9, ev6)
        self.assertGreater(ev6, ev4)
        self.assertGreater(ev4, ev2)
        self.assertGreater(ev2, 0.0)
        self.assertGreater(wr9, 55.0)
        ev9_hi, _ = _predict_post_announce_conditional_ev(3.7, remaining_tdays=9)
        self.assertGreater(ev9_hi, ev9)

        # 3. Persistent ann_pulse_pen (> +12% penalized even when ex_2d < 0; <= +12% zero penalty)
        strat = CSIRebalanceStrategy(hub=hub)
        cyc = RebalanceCycle(
            cycle_id="2026-12",
            review_start="2025-11-01",
            review_end="2026-10-31",
            announce_date="2026-11-27",
            rebalance_close_date="2026-12-11",
            effective_date="2026-12-14",
            is_announced_official=True,
        )
        fake_feat = pd.DataFrame([
            {
                "code": "688525", "market": "sh", "name": "佰维存储", "close": 146.0, "signal_price": 146.0,
                "in_300_before": 0, "in_500_before": 0, "pass_liq_300": True, "pass_liq_500": True,
                "rank_300": 80.0, "rank_500": 9999.0, "admc_yi": 600.0, "free_float_mcap_yi": 200.0,
                "adv20_yi": 10.0, "adt_yi": 10.0, "adt_pct_rank": 0.9, "mcap_growth_half": 0.2,
                "pre_runup_20d": 0.10, "buffer_dist_300": 0.6, "buffer_dist_500": -1.0,
                "rule_add_300": 1, "rule_del_300": 0, "rule_add_500": 0,
                "is_profitable_pit": 1, "st_recent_90d": 0, "max_consec_susp": 0,
                "actual_add_300": 1, "actual_add_500": 0,
            },
            {
                "code": "001399", "market": "sz", "name": "惠科股份", "close": 15.3, "signal_price": 15.3,
                "in_300_before": 0, "in_500_before": 0, "pass_liq_300": True, "pass_liq_500": True,
                "rank_300": 85.0, "rank_500": 9999.0, "admc_yi": 580.0, "free_float_mcap_yi": 180.0,
                "adv20_yi": 9.0, "adt_yi": 9.0, "adt_pct_rank": 0.88, "mcap_growth_half": 0.1,
                "pre_runup_20d": 0.02, "buffer_dist_300": 0.6, "buffer_dist_500": -1.0,
                "rule_add_300": 1, "rule_del_300": 0, "rule_add_500": 0,
                "is_profitable_pit": 1, "st_recent_90d": 0, "max_consec_susp": 0,
                "actual_add_300": 1, "actual_add_500": 0,
            },
        ])
        fake_evs = [
            {"index_code": "000300", "action": "add", "code": "688525", "name": "佰维存储", "announce_date": "2026-11-27"},
            {"index_code": "000300", "action": "add", "code": "001399", "name": "惠科股份", "announce_date": "2026-11-27"},
        ]
        fake_recent = {
            "688525": (15.0, 13.0, -0.5, -1.0),
            "001399": (0.0, -2.0, 0.5, 0.2),
        }
        fake_pulse = {
            "688525": (20.0, 18.0),
            "001399": (10.5, 8.5),
        }
        with patch.object(strat, "_get_available_cycles", return_value=[cyc]), \
             patch.object(strat.hub, "get_official_rebalance_events", return_value=fake_evs), \
             patch.object(strat, "build_cycle_features", return_value=fake_feat), \
             patch.object(strat.hub, "compute_official_cross_index_flow_ledger", return_value={}), \
             patch.object(strat.hub, "get_live_quotes", return_value={}), \
             patch.object(strat, "_compute_recent_moves", return_value=fake_recent), \
             patch.object(strat, "_compute_ann_pulse_moves", return_value=fake_pulse):
            sigs = strat.generate_cycle_signals(cycle=cyc, target_indices=("000300",), entry_mode="post_announce")
        by_s = {s.code: s for s in sigs}
        self.assertIn("688525", by_s)
        self.assertIn("001399", by_s)
        self.assertAlmostEqual(float(by_s["688525"].extra["ann_pulse_ev_penalty_pct"]), -1.20, places=2)
        self.assertAlmostEqual(float(by_s["001399"].extra["ann_pulse_ev_penalty_pct"]), 0.0, places=2)


if __name__ == "__main__":
    unittest.main()
