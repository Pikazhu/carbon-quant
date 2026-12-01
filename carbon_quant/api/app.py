from __future__ import annotations

import hmac
import json
import os
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from carbon_quant.backtest import IndexRebalanceBacktestEngine
from carbon_quant.config import get_settings
from carbon_quant.data import get_data_hub
from carbon_quant.data.adapters import SinaEastmoneyAdapter, norm_ticker
from carbon_quant.explorer import get_explorer_engine
from carbon_quant.llm import PromptTemplateRegistry, SemanticQuantAnalyzer, get_llm_driver
from carbon_quant.monitor import get_exit_advisor, get_index_weight_monitor, get_portfolio_order_engine
from carbon_quant.scoring import get_composer
from carbon_quant.strategies import CSIRebalanceStrategy, FuturesBasisCalendarStrategy, get_u3_midsmall_strategy
from carbon_quant.universes import get_index_registry

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class _StaticSnapshotCache:
    """
    Ultra-fast RAM + disk static JSON snapshot store so normal page loads read pre-computed
    static payloads in <5ms with ZERO live calculation wait.
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._mem: Dict[str, Dict[str, Any]] = {}

    def get_or_build(
        self,
        key: str,
        tag: str,
        builder: Callable[[], Dict[str, Any]],
        max_age_sec: Optional[float] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        now = time.time()
        if not force_refresh:
            with self._lock:
                entry = self._mem.get(key)
            if entry is None:
                fp = self.base_dir / f"{key}.json"
                if fp.exists():
                    try:
                        entry = json.loads(fp.read_text(encoding="utf-8"))
                        with self._lock:
                            self._mem[key] = entry
                    except Exception:
                        entry = None
            if entry is not None:
                e_tag = str(entry.get("_tag") or "")
                e_ts = float(entry.get("_ts") or 0.0)
                age_ok = (max_age_sec is None) or ((now - e_ts) <= max_age_sec)
                if e_tag == tag and age_ok and isinstance(entry.get("data"), dict):
                    return entry["data"]

        data = builder()
        wrapped = {"_tag": tag, "_ts": now, "data": data}
        with self._lock:
            self._mem[key] = wrapped
        try:
            fp = self.base_dir / f"{key}.json"
            tmp = fp.with_suffix(".tmp")
            tmp.write_text(json.dumps(wrapped, ensure_ascii=False), encoding="utf-8")
            tmp.replace(fp)
        except Exception:
            pass
        return data

    def invalidate(self, *keys: str) -> None:
        with self._lock:
            for k in keys:
                self._mem.pop(k, None)
        for k in keys:
            fp = self.base_dir / f"{k}.json"
            try:
                if fp.exists():
                    fp.unlink()
            except Exception:
                pass


# ── Pydantic Request Schemas ─────────────────────────────────────────────────
class BacktestRequest(BaseModel):
    window_mode: str = Field(default="pre_announce_ambush", description="pre_announce_ambush | post_announce_drift | staged_two_tranche")
    selection_mode: str = Field(default="balanced", description="non_consensus_roce | balanced | high_precision_consensus")
    model_type: str = Field(default="ensemble", description="ensemble | lgbm_calibrated | logistic_l2 | rule_buffer")
    target_indices: List[str] = Field(default_factory=lambda: ["000300", "000905"])
    top_n_per_index: int = Field(default=12, ge=3, le=35)
    prob_min: float = Field(default=0.50, ge=0.10, le=0.98)
    prob_max: float = Field(default=0.99, ge=0.20, le=1.00)
    entry_offset_days: int = Field(default=6, ge=1, le=20)
    early_exit_days: int = Field(default=0, ge=0, le=8)
    stop_loss_pct: float = Field(default=0.0, le=0.0, ge=-25.0)
    portfolio_capital_yi: float = Field(default=0.50, gt=0.01, le=50.0)
    attach_llm_review: bool = Field(default=False)


class PromoteBacktestRequest(BaseModel):
    new_strategy_weight: Optional[float] = Field(default=None, ge=0.05, le=0.85)


class DeepResearchRequest(BaseModel):
    code: str
    name: str = ""
    as_of_date: Optional[str] = None
    signal_payload: Dict[str, Any] = Field(default_factory=dict)
    auto_add_watchlist: bool = False


class AddPositionRequest(BaseModel):
    code: str
    entry_price: float
    entry_date: Optional[str] = None
    name: str = ""
    strategy_id: str = "csi_index_rebalance"
    event_type: str = "PROMOTION_500_TO_300"
    target_exit_date: Optional[str] = None
    expected_peak_window: str = ""
    stop_loss_pct: float = 0.0
    take_profit_pct: float = 14.0
    quant_score: float = 75.0
    inclusion_prob: float = 0.75


class ExplorerTaskSubmitRequest(BaseModel):
    priority: int = Field(default=0, ge=0, le=3)
    stage: str = Field(default="COARSE")
    hypothesis_family: str = Field(default="USER_HIGH_PRIORITY_EXPLORATION")
    config: Dict[str, Any]


class ExplorerDaemonRequest(BaseModel):
    enable: bool = True


class LLMProfileUpsertRequest(BaseModel):
    name: str = "default"
    base_url: str
    api_key: str = ""
    model: str = "gpt-6.2-sol"
    wire_api: str = "auto"
    provider_label: str = ""


class LLMWebTaskRequest(BaseModel):
    task_goal: str
    context_data: Any = ""
    constraints: str = ""
    expect_json: bool = False
    auto_synthesize_prompt: bool = False
    profile_name: Optional[str] = None
    model: Optional[str] = None


class LLMSemanticScoreRequest(BaseModel):
    code: str
    name: str = ""
    as_of_date: Optional[str] = None
    event_context: str = "沪深300/中证500调仓与多因子联合语义评估"
    profile_name: Optional[str] = None
    model: Optional[str] = None


class CrossValidateRequest(BaseModel):
    code: str
    trade_date: str


class PortfolioPositionUpsertRequest(BaseModel):
    code: str
    name: str = ""
    weight_pct: float = Field(..., ge=0.0, le=100.0)
    market: str = Field(default="A_SHARE", description="A_SHARE | HK_CONNECT")
    entry_date: Optional[str] = None
    entry_price: float = 0.0
    strategy_id: str = "csi_index_rebalance"
    planned_exit_date: str = ""
    notes: str = ""


def create_app() -> FastAPI:
    application = FastAPI(
        title="CarbonQuant — A股多因子与指数调仓智能量化系统",
        version="1.0.0",
        description="支持多源本地数据交叉核验、沪深300/中证500调仓预测与非共识资金效率寻优、严谨滚动回测论证、实时卖点纠偏监控及LLM通用语义驱动。",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "https://gupiao.maochudao.online",
            "http://127.0.0.1:8688",
            "http://localhost:8688",
            "http://127.0.0.1:8100",
            "http://localhost:8100",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Carbon-Admin-Token"],
    )

    _refresh_cooldown_lock = threading.Lock()
    _last_proxied_refresh_ts: Dict[str, float] = {}

    def _is_proxied_request(request: Request) -> bool:
        return bool(request.headers.get("x-real-ip") or request.headers.get("x-forwarded-for"))

    def _require_web_llm_enabled() -> None:
        if not get_settings().enable_web_llm:
            raise HTTPException(status_code=403, detail="Web LLM endpoints are disabled")

    def _require_admin_or_direct_local(request: Request) -> None:
        token = get_settings().admin_token
        hdr = (request.headers.get("x-carbon-admin-token") or "").strip()
        if token and hdr and hmac.compare_digest(hdr, token):
            return
        client_host = (request.client.host if request.client else "") or ""
        if client_host in ("127.0.0.1", "::1", "localhost", "testclient") and not _is_proxied_request(request):
            return
        raise HTTPException(status_code=403, detail="Admin authentication or direct local access required")

    if WEB_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    snap_cache = _StaticSnapshotCache(get_settings().data_dir / "static_snapshots")

    def _rec_cache_stamp() -> str:
        hub = get_data_hub()
        t_ctx = hub.resolve_action_trading_context()
        rec_meta = hub.get_recommendation_cache("active_champion", "000300,000905", True, 28)
        rec_ts = str((rec_meta or {}).get("generated_at") or "")
        db_mtime = str(int(hub.db_path.stat().st_mtime)) if hub.db_path.exists() else "0"
        try:
            u3_cp = get_u3_midsmall_strategy().cache_path
            u3_mtime = str(int(u3_cp.stat().st_mtime)) if u3_cp.exists() else "0"
        except Exception:
            u3_mtime = "0"
        return f"v6|{t_ctx['target_action_date']}|{t_ctx['market_session']}|{rec_ts}|{db_mtime}|{u3_mtime}"

    @application.on_event("startup")
    def _warmup_static_snapshots() -> None:
        def _bg() -> None:
            try:
                api_overview(force_refresh=False)
                api_portfolio_orders(force_refresh=False)
                api_portfolio_performance(force_refresh=False)
                api_prediction_accuracy(model_type="ensemble", force_refresh=False)
            except Exception:
                pass
        threading.Thread(target=_bg, daemon=True, name="static-snapshot-warmup").start()

    @application.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_index() -> Any:
        v2_file = WEB_DIR / "v2.html"
        if v2_file.exists():
            return FileResponse(str(v2_file))
        idx_file = WEB_DIR / "index.html"
        if idx_file.exists():
            return FileResponse(str(idx_file))
        return {"service": "CarbonQuant API", "status": "running"}

    @application.api_route("/v2", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_v2() -> Any:
        v2_file = WEB_DIR / "v2.html"
        if v2_file.exists():
            return FileResponse(str(v2_file))
        raise HTTPException(status_code=404, detail="v2 frontend not found")

    @application.api_route("/legacy", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_legacy() -> Any:
        idx_file = WEB_DIR / "index.html"
        if idx_file.exists():
            return FileResponse(str(idx_file))
        raise HTTPException(status_code=404, detail="legacy frontend not found")

    # ── 1. System Overview & Calendar / ETF AUM ──────────────────────────────
    @application.get("/api/overview")
    def api_overview(force_refresh: bool = Query(default=False)) -> Dict[str, Any]:
        hub = get_data_hub()
        t_ctx = hub.resolve_action_trading_context()
        db_mtime = str(int(hub.db_path.stat().st_mtime)) if hub.db_path.exists() else "0"
        tag = f"{t_ctx['target_action_date']}|{t_ctx['market_session']}|{db_mtime}"

        def _build() -> Dict[str, Any]:
            reg = get_index_registry()
            comp = get_composer()
            exp = get_explorer_engine()
            driver = get_llm_driver()

            conn = hub._connect()
            try:
                anns = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT notice_id, publish_date, title, theme FROM index_announcements ORDER BY publish_date DESC LIMIT 8"
                    ).fetchall()
                ]
            finally:
                conn.close()

            exp_brief = exp.get_status_and_leaderboard(limit=3)
            act_cyc = reg.get_active_or_next_cycle(t_ctx["target_action_date"])
            act_cyc["trading_days_to_announce"] = hub.count_trading_days_between(
                t_ctx["target_action_date"], str(act_cyc.get("announce_date") or t_ctx["target_action_date"])
            )
            act_cyc["trading_days_to_rebalance_close"] = hub.count_trading_days_between(
                t_ctx["target_action_date"], str(act_cyc.get("rebalance_close_date") or t_ctx["target_action_date"])
            )
            off_evs = hub.get_official_rebalance_events(str(act_cyc.get("cycle_id") or ""))
            return {
                "status": "OK",
                "as_of_date": t_ctx["calendar_date"],
                "trading_context": t_ctx,
                "active_cycle": act_cyc,
                "official_rebalance_summary": {
                    "cycle_id": act_cyc.get("cycle_id"),
                    "synced": len(off_evs) > 0,
                    "total_events": len(off_evs),
                },
                "passive_etf_aum": hub.get_total_passive_aum_by_index(),
                "active_weights": comp.get_active_weights(),
                "strategy_scorecard": list(comp.get_strategy_scorecard().values()),
                "storage": hub.storage_summary(),
                "explorer_brief": exp_brief,
                "web_llm_enabled": get_settings().enable_web_llm,
                "llm_profiles": (
                    driver.list_profiles()
                    if get_settings().enable_web_llm
                    else []
                ),
                "recent_announcements": anns,
                "registered_indices": reg.list_indices(),
            }

        return snap_cache.get_or_build("overview", tag=tag, builder=_build, max_age_sec=120.0, force_refresh=force_refresh)

    @application.get("/api/universes")
    def api_universes() -> Dict[str, Any]:
        reg = get_index_registry()
        return {
            "indices": reg.list_indices(),
            "cycles": [c.to_dict() for c in reg.get_csi_cycles(include_upcoming=True)],
            "strategies": [
                {"id": "csi_index_rebalance", "name": "沪深300/中证500指数调仓与被动资金流策略 (v2精准规则)", "status": "VALIDATED_CORE"},
                {"id": "csi1000_rebalance_flow", "name": "中证1000纯新进调仓被动资金流策略 (剔除500降级)", "status": "VALIDATED_CORE"},
                {"id": "calendar_style_rotation", "name": "A股法定披露日历·大小盘ETF风格轮动 (510300↔512100)", "status": "VALIDATED_CORE"},
                {"id": "index_weight_adjust", "name": "指数分散解禁靠档权重上调策略 (CSI300/500)", "status": "VALIDATED_CORE"},
                {"id": "dividend_fcf_quality", "name": "红利自由现金流·低波价值质量多因子策略 (CSI800排雷)", "status": "VALIDATED_YEAR_ROUND"},
                {"id": "hstech_weight_cap", "name": "恒生科技季度8%上限调权策略 (港股通·一年4期)", "status": "VALIDATED_SATELLITE"},
                {"id": "pead_earnings_drift", "name": "财报超预期·盈余惯性漂移策略 (PEAD)", "status": "VALIDATED_SEASONAL"},
                {"id": "chip_concentration", "name": "股东户数骤降·筹码集中事件策略", "status": "WEAK_DEMOTED"},
                {"id": "cross_sectional_momentum", "name": "低换手低波·稳健趋势多因子策略 (CSI800)", "status": "WEAK_DEMOTED"},
                {"id": "share_buyback_event", "name": "上市公司主动回购与注销事件策略 (共振辅助)", "status": "UNVERIFIED_SATELLITE"},
                {"id": "llm_semantic_catalyst", "name": "LLM公告舆情语义催化与排雷策略", "status": "ACTIVE_ON_DEMAND"},
            ],
        }

    @application.get("/api/strategies/scorecard")
    def api_strategy_scorecard() -> Dict[str, Any]:
        comp = get_composer()
        return {
            "strategy_scorecard": list(comp.get_strategy_scorecard().values()),
            "active_weights": comp.get_active_weights(),
        }

    @application.post("/api/strategies/recompute-scores", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_recompute_strategy_scores() -> Dict[str, Any]:
        return get_explorer_engine().recompute_strategy_scorecard_and_weights(force_override_manual=True)

    # ── 2. Recommendations (Cache-First Instant Read) & Accuracy ─────────────
    @application.get("/api/signals/recommendations")
    def api_recommendations(
        selection_mode: str = Query(default="active_champion"),
        enable_companion: bool = Query(default=True),
        llm_top_n: int = Query(default=0, ge=0, le=8),
        top_k: int = Query(default=28, ge=5, le=60),
        indices: str = Query(default="000300,000905"),
        force_refresh: bool = Query(default=False),
    ) -> Dict[str, Any]:
        idx_tuple = tuple(x.strip() for x in indices.split(",") if x.strip()) or ("000300", "000905")
        return get_composer().get_recommendations_cached(
            selection_mode=selection_mode,
            enable_companion_strategies=enable_companion,
            enable_llm_semantic_top_n=llm_top_n,
            top_k=top_k,
            target_indices=idx_tuple,
            force_refresh=force_refresh,
        )

    @application.get("/api/signals/cache/status")
    def api_recommendations_cache_status() -> Dict[str, Any]:
        hub = get_data_hub()
        comp = get_composer()
        t_ctx = hub.resolve_action_trading_context()
        return {
            "market_session": t_ctx["market_session"],
            "trading_context": t_ctx,
            "active_weights_version": comp.get_active_weights().get("version_id"),
            "policy": {
                "startup_warmup": "服务启动立即预计算 3 套主力视图",
                "trading_hours": "交易日统一在 10:30 / 11:35 / 14:30 三大关键节点刷新实时评分（已关闭10分钟高频轮询防限流，支持随时手动点「立即重算」）",
                "post_close": "15:15 A股收盘自动结算三套曲线；16:20 港股收盘+通达信官方日线包(16:10放包)入库并完成官方收盘正式评分",
                "event_driven": "多策略探索器更新权重后自动触发刷新（15 分钟防抖）",
                "off_hours": "节假日/周末/非交易时段零重复计算（自动对齐官方休市日历并展示下个交易日计划）",
            },
            "cached_views": hub.list_recommendation_cache_meta(),
        }

    @application.post("/api/signals/cache/refresh", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_recommendations_cache_refresh() -> Dict[str, Any]:
        res = get_composer().refresh_recommendation_cache_matrix(trigger_reason="manual_api_refresh")
        snap_cache.invalidate("portfolio_orders", "portfolio_performance", "overview")
        return res

    @application.post("/api/scores/refresh-all")
    def api_refresh_all_live_scores(
        request: Request,
        include_intraday: bool = Query(default=True),
    ) -> Dict[str, Any]:
        """Immediately recomputes live scores for BOTH Index Rebalance & All-Weather O6 using latest real-time quotes."""
        if _is_proxied_request(request):
            now_m = time.monotonic()
            with _refresh_cooldown_lock:
                prev_m = _last_proxied_refresh_ts.get("scores_refresh", 0.0)
                if (now_m - prev_m) < 180.0:
                    rem = int(180 - (now_m - prev_m))
                    raise HTTPException(status_code=429, detail=f"刷新冷却中，请 {rem} 秒后再试")
                _last_proxied_refresh_ts["scores_refresh"] = now_m
        t0 = time.perf_counter()
        idx_res = get_composer().refresh_recommendation_cache_matrix(trigger_reason="manual_live_score_refresh")
        u3_dash = get_u3_midsmall_strategy().compute_live_dashboard(
            force_refresh=True,
            top_n=5,
            include_intraday=include_intraday,
        )
        snap_cache.invalidate("portfolio_orders", "portfolio_performance", "overview")
        status = get_portfolio_order_engine()._build_score_refresh_status(u3_dashboard=u3_dash)
        return {
            "status": "OK",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "index_refresh": idx_res,
            "u3_as_of_date": u3_dash.get("as_of_date"),
            "u3_score_mode": u3_dash.get("score_mode"),
            "u3_updated_at_bj": u3_dash.get("score_updated_at_bj"),
            "score_refresh_status": status,
        }

    @application.get("/api/scores/history/{code}")
    def api_stock_score_history(
        code: str,
        strategy_group: Optional[str] = Query(default=None, description="index_rebalance | u3_o6"),
        limit: int = Query(default=30, ge=2, le=90),
    ) -> Dict[str, Any]:
        """Returns chronological score vs price history + per-step factor explanations for a stock."""
        hub = get_data_hub()
        c_up = str(code).strip().upper()
        groups = [strategy_group] if strategy_group else ["index_rebalance", "u3_o6"]
        found: Dict[str, Any] = {}
        primary = None
        for g in groups:
            res = hub.get_score_history_batch(g, [c_up], limit_per_code=limit).get(c_up)
            if res:
                found[g] = res
                if primary is None:
                    primary = res
        return {
            "status": "OK",
            "code": c_up,
            "primary_group": primary["strategy_group"] if primary else (strategy_group or "index_rebalance"),
            "trend": primary,
            "by_group": found,
        }

    @application.get("/api/index/official-rebalance-flows")
    def api_official_rebalance_flows(
        cycle_id: Optional[str] = Query(default=None),
        force_refresh: bool = Query(default=False),
    ) -> Dict[str, Any]:
        hub = get_data_hub()
        t_ctx = hub.resolve_action_trading_context()
        cid = cycle_id or str(get_index_registry().get_active_or_next_cycle(t_ctx["target_action_date"])["cycle_id"])
        tag = f"v1|{cid}|{t_ctx['target_action_date']}"
        return snap_cache.get_or_build(
            f"official_flows_{cid}",
            tag=tag,
            builder=lambda: hub.compute_official_cross_index_flow_ledger(cid),
            max_age_sec=900.0,
            force_refresh=force_refresh,
        )

    @application.post("/api/index/sync-official-rebalance", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_sync_official_rebalance(cycle_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        hub = get_data_hub()
        res = hub.sync_official_rebalance_lists(cycle_id=cycle_id, force_refresh=True)
        cid = str(res.get("cycle_id") or "")
        if res.get("rows", 0) > 0:
            try:
                reg = get_index_registry()
                cyc = next((c for c in reg.get_csi_cycles(True) if c.cycle_id == cid), None)
                if cyc and hub.has_var_warehouse():
                    CSIRebalanceStrategy(hub, reg).build_cycle_features(cyc, force_rebuild=True)
            except Exception:
                pass
            get_composer().refresh_recommendation_cache_matrix(trigger_reason="official_announcement_synced")
            snap_cache.invalidate("portfolio_orders", "portfolio_performance", "overview", f"official_flows_{cid}")
        return res

    @application.get("/api/signals/accuracy")
    def api_prediction_accuracy(
        model_type: str = Query(default="ensemble"),
        force_refresh: bool = Query(default=False),
    ) -> Dict[str, Any]:
        hub = get_data_hub()
        t_ctx = hub.resolve_action_trading_context()
        tag = f"{model_type}|{t_ctx['target_action_date']}"

        def _build() -> Dict[str, Any]:
            strat = CSIRebalanceStrategy(hub, get_index_registry())
            acc = strat.evaluate_walk_forward_accuracy(model_type=model_type)
            return {k: v.to_dict() for k, v in acc.items()}

        return snap_cache.get_or_build(f"accuracy_{model_type}", tag=tag, builder=_build, max_age_sec=86400.0, force_refresh=force_refresh)

    # ── 3. Rigorous Backtest, Verdict & Promotion ────────────────────────────
    @application.post("/api/backtest/run", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_run_backtest(req: BacktestRequest) -> Dict[str, Any]:
        eng = IndexRebalanceBacktestEngine(get_settings(), get_data_hub())
        allow_llm = bool(req.attach_llm_review and get_settings().enable_web_llm)
        return eng.run_backtest(
            window_mode=req.window_mode,
            selection_mode=req.selection_mode,
            model_type=req.model_type,
            target_indices=tuple(req.target_indices),
            top_n_per_index=req.top_n_per_index,
            prob_min=req.prob_min,
            prob_max=req.prob_max,
            entry_offset_days=req.entry_offset_days,
            early_exit_days=req.early_exit_days,
            stop_loss_pct=req.stop_loss_pct,
            portfolio_capital_yi=req.portfolio_capital_yi,
            attach_llm_review=allow_llm,
            persist=True,
        )

    @application.get("/api/backtest/runs")
    def api_list_backtest_runs(limit: int = Query(default=20, ge=1, le=100)) -> List[Dict[str, Any]]:
        return IndexRebalanceBacktestEngine(get_settings(), get_data_hub()).list_runs(limit=limit)

    @application.get("/api/backtest/runs/{run_id}")
    def api_get_backtest_run(run_id: str) -> Dict[str, Any]:
        res = IndexRebalanceBacktestEngine(get_settings(), get_data_hub()).get_run(run_id)
        if not res:
            raise HTTPException(status_code=404, detail=f"Backtest run {run_id} not found")
        return res

    @application.post("/api/backtest/runs/{run_id}/promote", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_promote_backtest_run(run_id: str, req: PromoteBacktestRequest) -> Dict[str, Any]:
        try:
            updated = IndexRebalanceBacktestEngine(get_settings(), get_data_hub()).promote_run_to_multifactor(
                run_id, new_strategy_weight=req.new_strategy_weight
            )
            return {"status": "PROMOTED", "run_id": run_id, "active_weights": updated}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ── 4. Deep Research Endpoint (Quant + Multi-Source Disclosures + LLM) ───
    @application.post("/api/research/deep-dive", dependencies=[Depends(_require_web_llm_enabled), Depends(_require_admin_or_direct_local)])
    def api_deep_research(req: DeepResearchRequest) -> Dict[str, Any]:
        t = norm_ticker(req.code)
        hub = get_data_hub()
        today_str = date.today().isoformat()
        cutoff = (req.as_of_date or today_str)[:10]
        is_hist = cutoff < today_str
        q = {} if is_hist else (hub.get_live_quotes([t]).get(t, {}))
        name = req.name or str(q.get("name") or t)

        anns_raw = SinaEastmoneyAdapter.fetch_cninfo_announcements(t, limit=25)
        news_raw = SinaEastmoneyAdapter.fetch_stock_news(t, page_size=25)
        anns = [a for a in anns_raw if str(a.get("date") or "")[:10] and str(a.get("date"))[:10] <= cutoff]
        news = [n for n in news_raw if str(n.get("time") or "")[:10] and str(n.get("time"))[:10] <= cutoff]
        disc_lines = [f"[公告 {a.get('date','')}] {a.get('title','')}" for a in anns[:6]] + [
            f"[新闻 {str(n.get('time',''))[:10]}] {n.get('title','')}" for n in news[:6]
        ]

        sig_info = dict(req.signal_payload or {})
        if q:
            sig_info["live_quote"] = q

        llm_res = get_llm_driver().invoke_template(
            "deep_stock_research",
            {
                "code": t,
                "name": name,
                "as_of_date": cutoff,
                "signal_payload": sig_info,
                "recent_disclosures": "\n".join(disc_lines) or "近期无异常监管公告。",
            },
        )
        memo = llm_res.get("json") or {}

        added_pos = None
        if req.auto_add_watchlist and memo.get("verdict") in ("STRONG_BUY", "BUY_ON_DIP"):
            px = float(q.get("price") or q.get("last_close") or sig_info.get("current_price") or 0.0)
            if px > 0:
                added_pos = get_exit_advisor().add_position(
                    code=t,
                    name=name,
                    entry_price=px,
                    event_type=str(sig_info.get("event_type", "DEEP_RESEARCH_PICK")),
                    quant_score=float(memo.get("conviction_0_100", 75.0)),
                )

        return {
            "code": t,
            "name": name,
            "as_of_date": cutoff,
            "model": llm_res.get("model"),
            "latency_ms": llm_res.get("latency_ms"),
            "live_quote": q,
            "disclosures": disc_lines,
            "research_memo": memo,
            "watchlist_added": added_pos,
        }

    # ── 5. Single-Account Actionable Order Sheet, Futures & Weight Radar ─────
    @application.get("/api/portfolio/orders")
    def api_portfolio_orders(force_refresh: bool = Query(default=False)) -> Dict[str, Any]:
        tag = _rec_cache_stamp()

        def _build() -> Dict[str, Any]:
            rec_bundle = get_composer().get_recommendations_cached(
                selection_mode="active_champion",
                enable_companion_strategies=True,
                enable_llm_semantic_top_n=0,
                top_k=28,
                target_indices=("000300", "000905"),
                force_refresh=False,
            )
            recs = list(rec_bundle.get("recommendations") or [])
            return get_portfolio_order_engine().build_daily_order_sheet(recs)

        return snap_cache.get_or_build("portfolio_orders", tag=tag, builder=_build, max_age_sec=None, force_refresh=force_refresh)

    @application.get("/api/portfolio/performance")
    def api_portfolio_performance(force_refresh: bool = Query(default=False)) -> Dict[str, Any]:
        hub = get_data_hub()
        t_ctx = hub.resolve_action_trading_context()
        tag = _rec_cache_stamp()
        is_trading = t_ctx["market_session"] in ("TRADING_AM", "TRADING_PM")

        def _build() -> Dict[str, Any]:
            rec_bundle = get_composer().get_recommendations_cached(
                selection_mode="active_champion",
                enable_companion_strategies=True,
                enable_llm_semantic_top_n=0,
                top_k=28,
                target_indices=("000300", "000905"),
                force_refresh=False,
            )
            recs = list(rec_bundle.get("recommendations") or [])
            return get_portfolio_order_engine().get_autopilot_performance(recommendations=recs)

        return snap_cache.get_or_build(
            "portfolio_performance",
            tag=tag,
            builder=_build,
            max_age_sec=(60.0 if is_trading else None),
            force_refresh=force_refresh,
        )

    @application.post("/api/portfolio/orders/apply", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_portfolio_orders_apply() -> Dict[str, Any]:
        rec_bundle = get_composer().get_recommendations_cached(
            selection_mode="active_champion",
            enable_companion_strategies=True,
            enable_llm_semantic_top_n=0,
            top_k=28,
            target_indices=("000300", "000905"),
            force_refresh=False,
        )
        recs = list(rec_bundle.get("recommendations") or [])
        eng = get_portfolio_order_engine()
        sheet = eng.build_daily_order_sheet(recs)
        eng.apply_order_sheet(sheet)
        snap_cache.invalidate("portfolio_orders", "portfolio_performance")
        return api_portfolio_orders(force_refresh=True)

    @application.post("/api/portfolio/positions", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_portfolio_position_upsert(req: PortfolioPositionUpsertRequest) -> Dict[str, Any]:
        eng = get_portfolio_order_engine()
        eng.upsert_position(
            code=req.code,
            name=req.name,
            weight_pct=req.weight_pct,
            market=req.market,
            entry_date=req.entry_date,
            entry_price=req.entry_price,
            strategy_id=req.strategy_id,
            planned_exit_date=req.planned_exit_date,
            notes=req.notes,
        )
        snap_cache.invalidate("portfolio_orders", "portfolio_performance")
        return api_portfolio_orders(force_refresh=True)

    @application.delete("/api/portfolio/positions/{code}", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_portfolio_position_delete(code: str) -> Dict[str, Any]:
        eng = get_portfolio_order_engine()
        eng.remove_position(code)
        snap_cache.invalidate("portfolio_orders", "portfolio_performance")
        return api_portfolio_orders(force_refresh=True)

    @application.post("/api/portfolio/reset", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_portfolio_reset() -> Dict[str, Any]:
        eng = get_portfolio_order_engine()
        eng.reset_portfolio()
        snap_cache.invalidate("portfolio_orders", "portfolio_performance")
        return api_portfolio_orders(force_refresh=True)

    @application.get("/api/futures/dashboard")
    def api_futures_dashboard(force_refresh: bool = Query(default=False)) -> Dict[str, Any]:
        return FuturesBasisCalendarStrategy(get_data_hub()).get_live_futures_dashboard(force_refresh=force_refresh)

    @application.get("/api/monitor/index-weights")
    def api_index_weight_radar(
        market_scope: str = Query(default="ALL", description="ALL | CN_ASHARE | HK_CONNECT"),
        force_refresh: bool = Query(default=False),
    ) -> Dict[str, Any]:
        return get_index_weight_monitor().get_weight_adjustment_radar(
            market_scope=market_scope,
            force_refresh=force_refresh,
        )

    @application.get("/api/monitor/positions")
    def api_get_positions() -> Dict[str, Any]:
        return get_exit_advisor().evaluate_all_positions()

    @application.post("/api/monitor/positions", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_add_position(req: AddPositionRequest) -> Dict[str, Any]:
        return get_exit_advisor().add_position(
            code=req.code,
            entry_price=req.entry_price,
            entry_date=req.entry_date,
            name=req.name,
            strategy_id=req.strategy_id,
            event_type=req.event_type,
            target_exit_date=req.target_exit_date,
            expected_peak_window=req.expected_peak_window,
            stop_loss_pct=req.stop_loss_pct,
            take_profit_pct=req.take_profit_pct,
            quant_score=req.quant_score,
            inclusion_prob=req.inclusion_prob,
        )

    @application.delete("/api/monitor/positions/{position_id}", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_delete_position(position_id: str) -> Dict[str, Any]:
        ok = get_exit_advisor().remove_position(position_id)
        return {"deleted": ok, "position_id": position_id}

    # ── 6. Continuous Compute Explorer Controls ──────────────────────────────
    @application.get("/api/explorer/status")
    def api_explorer_status(limit: int = Query(default=25, ge=5, le=100)) -> Dict[str, Any]:
        return get_explorer_engine().get_status_and_leaderboard(limit=limit)

    @application.get("/api/explorer/campaigns")
    def api_explorer_campaigns() -> Dict[str, Any]:
        return get_explorer_engine().get_campaign_progress()

    @application.get("/api/data/freshness")
    def api_data_freshness() -> Dict[str, Any]:
        hub = get_data_hub()
        fresh = hub.get_warehouse_freshness_report()
        basic_cnt = 0
        try:
            sb = hub.get_var_stock_basic()
            basic_cnt = int(len(sb))
        except Exception:
            basic_cnt = 0
        return {
            **fresh,
            "long_term_main_warehouse": {
                "label": "长期历史主仓（2015–至今 · 12年复权日线/财务/股本/PIT成分）",
                "stocks_count": basic_cnt or 5544,
                "span": "2015-01-01 ~ 至今",
            },
            "short_term_tdx_warehouse": {
                "label": "短期日截面同步（通达信盘后日线+东财12项PIT事件表）",
                "latest_tdx_date": fresh.get("ref_date"),
                "stale_count": len(fresh.get("stale_tables") or []),
                "empty_count": len(fresh.get("empty_tables") or []),
            },
        }

    @application.get("/api/u3-multifactor/research-v2")
    def api_u3_research_v2() -> Dict[str, Any]:
        import json
        p = get_data_hub().data_dir / "ml_models" / "u3_midsmall_o6" / "u3_v2_research_report.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"status": "NOT_YET_RUN"}

    @application.post("/api/explorer/seed", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_explorer_seed() -> Dict[str, Any]:
        return get_explorer_engine().seed_coarse_to_fine_campaign()

    @application.post("/api/explorer/step", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_explorer_step(count: int = Query(default=1, ge=1, le=10)) -> Dict[str, Any]:
        executed = get_explorer_engine().run_batch_sync(max_tasks=count)
        return {"executed_count": len(executed), "results": executed}

    @application.post("/api/explorer/submit", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_explorer_submit(req: ExplorerTaskSubmitRequest) -> Dict[str, Any]:
        tid = get_explorer_engine().enqueue_task(
            priority=req.priority,
            stage=req.stage,
            hypothesis_family=req.hypothesis_family,
            config=req.config,
        )
        return {"task_id": tid, "priority": req.priority, "status": "PENDING"}

    @application.post("/api/explorer/daemon", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_explorer_daemon(req: ExplorerDaemonRequest) -> Dict[str, Any]:
        eng = get_explorer_engine()
        return eng.start_daemon() if req.enable else eng.stop_daemon()

    # ── 7. Universal LLM Driver & Web Task Studio (Disabled by default on Web) ─
    @application.get("/api/llm/profiles", dependencies=[Depends(_require_web_llm_enabled)])
    def api_llm_profiles() -> List[Dict[str, Any]]:
        return get_llm_driver().list_profiles()

    @application.post("/api/llm/profiles", dependencies=[Depends(_require_web_llm_enabled), Depends(_require_admin_or_direct_local)])
    def api_llm_upsert_profile(req: LLMProfileUpsertRequest) -> Dict[str, Any]:
        return get_llm_driver().upsert_profile(
            name=req.name,
            base_url=req.base_url,
            api_key=req.api_key,
            model=req.model,
            wire_api=req.wire_api,
            provider_label=req.provider_label,
        )

    @application.get("/api/llm/templates", dependencies=[Depends(_require_web_llm_enabled)])
    def api_llm_templates() -> List[Dict[str, Any]]:
        return PromptTemplateRegistry.list_templates()

    @application.post("/api/llm/web-task", dependencies=[Depends(_require_web_llm_enabled), Depends(_require_admin_or_direct_local)])
    def api_llm_web_task(req: LLMWebTaskRequest) -> Dict[str, Any]:
        return get_llm_driver().execute_web_task(
            task_goal=req.task_goal,
            context_data=req.context_data,
            constraints=req.constraints,
            expect_json=req.expect_json,
            auto_synthesize_prompt=req.auto_synthesize_prompt,
            profile_name=req.profile_name,
            model=req.model,
        )

    @application.post("/api/llm/semantic-score", dependencies=[Depends(_require_web_llm_enabled), Depends(_require_admin_or_direct_local)])
    def api_llm_semantic_score(req: LLMSemanticScoreRequest) -> Dict[str, Any]:
        card = SemanticQuantAnalyzer(get_llm_driver()).analyze_stock(
            code=req.code,
            name=req.name,
            as_of_date=req.as_of_date,
            event_context=req.event_context,
            profile_name=req.profile_name,
            model=req.model,
        )
        return card.to_dict()

    @application.get("/api/llm/tasks", dependencies=[Depends(_require_web_llm_enabled)])
    def api_llm_recent_tasks(limit: int = Query(default=25, ge=1, le=100)) -> List[Dict[str, Any]]:
        return get_llm_driver().list_recent_tasks(limit=limit)

    @application.get("/api/u3-multifactor/dashboard")
    def api_u3_multifactor_dashboard(
        as_of_date: Optional[str] = Query(default=None),
        force_refresh: bool = Query(default=False),
        top_n: int = Query(default=5, ge=1, le=25),
        strict_veto: bool = Query(default=False),
        include_intraday: bool = Query(default=True),
    ) -> Dict[str, Any]:
        strat = get_u3_midsmall_strategy()
        raw_dash = strat.compute_live_dashboard(
            as_of_date=as_of_date,
            force_refresh=force_refresh,
            top_n=top_n,
            strict_veto=strict_veto,
            include_intraday=include_intraday,
        )
        if force_refresh:
            snap_cache.invalidate("portfolio_orders", "portfolio_performance")

        # Attach live Daily Opportunistic Rotation Advisor evaluated against standalone `u3_all_weather` holdings
        out = {k: v for k, v in raw_dash.items() if k != "ranked_scores_map"}
        try:
            eng = get_portfolio_order_engine()
            t_ctx = get_data_hub().resolve_action_trading_context()
            u3_pos = list(eng.get_track_state("u3_all_weather")["positions"])
            u3_codes = [str(p["code"]) for p in u3_pos]
            u3_q = get_data_hub().get_live_quotes(u3_codes) if u3_codes else {}
            out["daily_rotation_advice"] = strat.evaluate_daily_rotation(
                held_positions=u3_pos,
                dashboard=raw_dash,
                action_date=str(t_ctx["target_action_date"]),
                top_n=top_n,
                live_quotes=u3_q,
            )
            out["score_refresh_status"] = eng._build_score_refresh_status(u3_dashboard=raw_dash)
        except Exception:
            out.setdefault("daily_rotation_advice", None)
        return out

    @application.post("/api/u3-multifactor/refit", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_u3_multifactor_refit() -> Dict[str, Any]:
        strat = get_u3_midsmall_strategy()
        meta = strat.fit_and_save_bundle(n_threads=2)
        dash = strat.compute_live_dashboard(force_refresh=True, include_intraday=True)
        snap_cache.invalidate("portfolio_orders", "portfolio_performance")
        return {"status": "REFITTED", "model_meta": meta, "as_of_date": dash.get("as_of_date"), "top_n": dash.get("top_n")}

    # ── 8. Multi-Source Data Warehouse & Cross-Validation Audit ──────────────
    @application.get("/api/data/summary")
    def api_data_summary() -> Dict[str, Any]:
        return get_data_hub().storage_summary()

    @application.get("/api/data/audits")
    def api_data_audits(status: Optional[str] = Query(default=None), limit: int = Query(default=60)) -> List[Dict[str, Any]]:
        return get_data_hub().list_quality_audits(status_filter=status, limit=limit)

    @application.post("/api/data/cross-validate", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_cross_validate(req: CrossValidateRequest) -> Dict[str, Any]:
        rec = get_data_hub().cross_validate_stock_date(req.code, req.trade_date)
        return rec.to_dict()

    @application.post("/api/data/sync-announcements", dependencies=[Depends(_require_admin_or_direct_local)])
    def api_sync_announcements() -> Dict[str, Any]:
        items = get_data_hub().sync_csindex_announcements()
        return {"count": len(items), "announcements": items}

    return application


app = create_app()
