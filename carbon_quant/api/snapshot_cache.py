from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from carbon_quant.config import get_settings
from carbon_quant.data import get_data_hub
from carbon_quant.explorer import get_explorer_engine
from carbon_quant.llm import get_llm_driver
from carbon_quant.monitor import get_index_weight_monitor, get_portfolio_order_engine
from carbon_quant.scoring import get_composer
from carbon_quant.strategies import (
    CSIRebalanceStrategy,
    HSTECHWeightCapStrategy,
    get_ipo_subnew_strategy,
    get_u3_midsmall_strategy,
)
from carbon_quant.strategies.hstech_weight_cap import get_hk_etf_redemption_and_drift_status
from carbon_quant.universes import get_index_registry

LIVE_SESSIONS = frozenset({"TRADING_AM", "LUNCH_BREAK", "TRADING_PM"})


def session_bucket(t_ctx: Dict[str, Any]) -> str:
    return "LIVE" if t_ctx.get("market_session") in LIVE_SESSIONS else "CLOSED"


class StaticSnapshotCache:
    """
    Multi-process-safe RAM + atomic disk JSON snapshot store with Stale-While-Revalidate (SWR).
    - Checks disk mtime so snapshots written by `quant-explorer` or cron jobs are immediately visible
      to `quant-api` without needing a restart or deleting existing warm files.
    - On stale hit, returns cached payload immediately (<5ms) while a single deduplicated background
      thread refreshes & atomically persists the updated snapshot.
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._mem: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._key_locks: Dict[str, threading.Lock] = {}
        self._revalidating: set[str] = set()

    def _get_key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            lk = self._key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[key] = lk
            return lk

    def _load_latest_entry(self, key: str) -> Optional[Dict[str, Any]]:
        fp = self.base_dir / f"{key}.json"
        if not fp.exists():
            with self._lock:
                self._mem.pop(key, None)
            return None
        try:
            disk_mtime = float(fp.stat().st_mtime)
        except Exception:
            return None
        with self._lock:
            mem_hit = self._mem.get(key)
            if mem_hit is not None and mem_hit[0] == disk_mtime:
                return mem_hit[1]
        try:
            entry = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            return None
        if isinstance(entry, dict):
            with self._lock:
                self._mem[key] = (disk_mtime, entry)
            return entry
        return None

    def _persist(self, key: str, tag: str, data: Dict[str, Any], ts: float) -> None:
        wrapped = {"_tag": tag, "_ts": ts, "data": data}
        fp = self.base_dir / f"{key}.json"
        tmp = fp.with_name(f"{key}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(wrapped, ensure_ascii=False), encoding="utf-8")
            tmp.replace(fp)
            disk_mtime = float(fp.stat().st_mtime)
            with self._lock:
                self._mem[key] = (disk_mtime, wrapped)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            with self._lock:
                self._mem[key] = (ts, wrapped)

    def get_or_build(
        self,
        key: str,
        tag: str,
        builder: Callable[[], Dict[str, Any]],
        max_age_sec: Optional[float] = None,
        force_refresh: bool = False,
        allow_stale_revalidate: bool = True,
        schema_prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        if not force_refresh:
            entry = self._load_latest_entry(key)
            if entry is not None and isinstance(entry.get("data"), dict):
                e_tag = str(entry.get("_tag") or "")
                e_ts = float(entry.get("_ts") or 0.0)
                age_ok = (max_age_sec is None) or ((now - e_ts) <= max_age_sec)
                if e_tag == tag and age_ok:
                    return entry["data"]
                if allow_stale_revalidate and (schema_prefix is None or e_tag.startswith(schema_prefix)):
                    should_spawn = False
                    with self._lock:
                        if key not in self._revalidating:
                            self._revalidating.add(key)
                            should_spawn = True
                    if should_spawn:
                        def _bg_refresh() -> None:
                            try:
                                with self._get_key_lock(key):
                                    fresh_data = builder()
                                    self._persist(key, tag, fresh_data, time.time())
                            except Exception:
                                pass
                            finally:
                                with self._lock:
                                    self._revalidating.discard(key)

                        threading.Thread(target=_bg_refresh, daemon=True, name=f"snap-swr-{key}").start()
                    return entry["data"]

        with self._get_key_lock(key):
            if not force_refresh:
                entry2 = self._load_latest_entry(key)
                if entry2 is not None and isinstance(entry2.get("data"), dict):
                    e_tag2 = str(entry2.get("_tag") or "")
                    e_ts2 = float(entry2.get("_ts") or 0.0)
                    age_ok2 = (max_age_sec is None) or ((time.time() - e_ts2) <= max_age_sec)
                    if e_tag2 == tag and age_ok2:
                        return entry2["data"]
            data = builder()
            self._persist(key, tag, data, time.time())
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


_SNAP_LOCK = threading.Lock()
_SNAP_SINGLETON: Optional[StaticSnapshotCache] = None


def get_snapshot_cache() -> StaticSnapshotCache:
    global _SNAP_SINGLETON
    target_dir = get_data_hub().db_path.parent / "static_snapshots"
    with _SNAP_LOCK:
        if _SNAP_SINGLETON is None or _SNAP_SINGLETON.base_dir != target_dir:
            _SNAP_SINGLETON = StaticSnapshotCache(target_dir)
        return _SNAP_SINGLETON


def _portfolio_snapshot_stamp(hub: Any, t_ctx: Dict[str, Any]) -> str:
    rec_meta = hub.get_recommendation_cache("active_champion", "000300,000905", True, 28)
    rec_ts = str((rec_meta or {}).get("generated_at") or "")
    try:
        u3_cp = get_u3_midsmall_strategy().cache_path
        u3_mtime = str(int(u3_cp.stat().st_mtime)) if u3_cp.exists() else "0"
    except Exception:
        u3_mtime = "0"
    return (
        f"v8|{t_ctx['target_action_date']}|{session_bucket(t_ctx)}|"
        f"{rec_ts}|{u3_mtime}|{hub.get_portfolio_revision_stamp()}"
    )


def build_overview_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    t_ctx = hub.resolve_action_trading_context()
    tag = f"v7|{t_ctx['target_action_date']}|{session_bucket(t_ctx)}|{hub.get_overview_revision_stamp()}"
    max_age = 180.0 if session_bucket(t_ctx) == "LIVE" else 1800.0

    def _build() -> Dict[str, Any]:
        reg = get_index_registry()
        comp = get_composer()
        exp = get_explorer_engine()
        driver = get_llm_driver()
        cur_ctx = hub.resolve_action_trading_context()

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
        act_cyc = reg.get_active_or_next_cycle(cur_ctx["target_action_date"])
        act_cyc["trading_days_to_announce"] = hub.count_trading_days_between(
            cur_ctx["target_action_date"], str(act_cyc.get("announce_date") or cur_ctx["target_action_date"])
        )
        act_cyc["trading_days_to_rebalance_close"] = hub.count_trading_days_between(
            cur_ctx["target_action_date"], str(act_cyc.get("rebalance_close_date") or cur_ctx["target_action_date"])
        )
        off_evs = hub.get_official_rebalance_events(str(act_cyc.get("cycle_id") or ""))
        return {
            "status": "OK",
            "as_of_date": cur_ctx["calendar_date"],
            "trading_context": cur_ctx,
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
            "llm_profiles": driver.list_profiles() if get_settings().enable_web_llm else [],
            "recent_announcements": anns,
            "registered_indices": reg.list_indices(),
        }

    data = cache.get_or_build(
        "overview",
        tag=tag,
        builder=_build,
        max_age_sec=max_age,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v7|",
    )
    out = dict(data)
    out["trading_context"] = t_ctx
    return out


def build_portfolio_orders_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    t_ctx = hub.resolve_action_trading_context()
    tag = _portfolio_snapshot_stamp(hub, t_ctx)
    max_age = 90.0 if session_bucket(t_ctx) == "LIVE" else None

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

    data = cache.get_or_build(
        "portfolio_orders",
        tag=tag,
        builder=_build,
        max_age_sec=max_age,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v8|",
    )
    out = dict(data)
    out["trading_context"] = t_ctx
    return out


def build_portfolio_performance_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    t_ctx = hub.resolve_action_trading_context()
    tag = _portfolio_snapshot_stamp(hub, t_ctx)
    max_age = 60.0 if session_bucket(t_ctx) == "LIVE" else None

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

    data = cache.get_or_build(
        "portfolio_performance",
        tag=tag,
        builder=_build,
        max_age_sec=max_age,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v8|",
    )
    out = dict(data)
    out["trading_context"] = t_ctx
    return out


def build_official_flows_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    cycle_id: Optional[str] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    t_ctx = hub.resolve_action_trading_context()
    cid = cycle_id or str(get_index_registry().get_active_or_next_cycle(t_ctx["target_action_date"])["cycle_id"])
    try:
        off_cnt = len(hub.get_official_rebalance_events(cid))
    except Exception:
        off_cnt = 0
    tag = f"v2|{cid}|{t_ctx['target_action_date']}|{session_bucket(t_ctx)}|{off_cnt}"
    max_age = 900.0 if session_bucket(t_ctx) == "LIVE" else None
    return cache.get_or_build(
        f"official_flows_{cid}",
        tag=tag,
        builder=lambda: hub.compute_official_cross_index_flow_ledger(cid, force_refresh=force_refresh),
        max_age_sec=max_age,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v2|",
    )


def build_accuracy_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    model_type: str = "ensemble",
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    reg = get_index_registry()
    t_ctx = hub.resolve_action_trading_context()
    cid = str(reg.get_active_or_next_cycle(t_ctx["target_action_date"])["cycle_id"])
    try:
        off_cnt = len(hub.get_official_rebalance_events(cid))
    except Exception:
        off_cnt = 0
    tag = f"v2|{model_type}|{cid}|{off_cnt}"

    def _build() -> Dict[str, Any]:
        strat = CSIRebalanceStrategy(hub, reg)
        acc = strat.evaluate_walk_forward_accuracy(model_type=model_type)
        return {k: v.to_dict() for k, v in acc.items()}

    return cache.get_or_build(
        f"accuracy_{model_type}",
        tag=tag,
        builder=_build,
        max_age_sec=86400.0,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v2|",
    )


def build_u3_default_dashboard_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
    recompute_u3: bool = False,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    t_ctx = hub.resolve_action_trading_context()
    strat = get_u3_midsmall_strategy()
    try:
        u3_mtime = str(int(strat.cache_path.stat().st_mtime)) if strat.cache_path.exists() else "0"
    except Exception:
        u3_mtime = "0"
    tag = (
        f"v2|{t_ctx['target_action_date']}|{session_bucket(t_ctx)}|"
        f"{u3_mtime}|{hub.get_portfolio_revision_stamp()}"
    )
    max_age = 60.0 if session_bucket(t_ctx) == "LIVE" else None

    def _build() -> Dict[str, Any]:
        raw_dash = strat.compute_live_dashboard(
            as_of_date=None,
            force_refresh=recompute_u3,
            top_n=5,
            strict_veto=False,
            include_intraday=True,
        )
        out = {k: v for k, v in raw_dash.items() if k != "ranked_scores_map"}
        try:
            eng = get_portfolio_order_engine()
            cur_ctx = hub.resolve_action_trading_context()
            u3_pos = list(eng.get_track_state("u3_all_weather")["positions"])
            u3_codes = [str(p["code"]) for p in u3_pos]
            u3_q = hub.get_live_quotes(u3_codes) if u3_codes else {}
            out["daily_rotation_advice"] = strat.evaluate_daily_rotation(
                held_positions=u3_pos,
                dashboard=raw_dash,
                action_date=str(cur_ctx["target_action_date"]),
                top_n=5,
                live_quotes=u3_q,
            )
            out["score_refresh_status"] = eng._build_score_refresh_status(u3_dashboard=raw_dash)
        except Exception:
            out.setdefault("daily_rotation_advice", None)
        return out

    return cache.get_or_build(
        "u3_dashboard_top5",
        tag=tag,
        builder=_build,
        max_age_sec=max_age,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v2|",
    )


def build_data_freshness_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    t_ctx = hub.resolve_action_trading_context()
    tag = f"v2|{t_ctx['last_completed_trading_day']}"
    max_age = 300.0 if session_bucket(t_ctx) == "LIVE" else 3600.0

    def _build() -> Dict[str, Any]:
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

    return cache.get_or_build(
        "data_freshness",
        tag=tag,
        builder=_build,
        max_age_sec=max_age,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v2|",
    )


def build_explorer_campaigns_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    exp = get_explorer_engine()
    try:
        exp_alive = exp.is_external_worker_alive()
    except Exception:
        exp_alive = False
    max_age = 30.0 if exp_alive else 300.0
    return cache.get_or_build(
        "explorer_campaigns",
        tag="v2|campaigns",
        builder=lambda: exp.get_campaign_progress(),
        max_age_sec=max_age,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v2|",
    )


def warm_all_web_snapshots(
    force_refresh: bool = False,
    include_recommendations: bool = False,
    trigger_reason: str = "background_warmup",
) -> Dict[str, Any]:
    """
    Pre-warms every static JSON snapshot required across all 4 web tabs so page opens
    and tab switches hit RAM/disk caches directly in <50ms.
    """
    t_all = time.perf_counter()
    cache = get_snapshot_cache()
    results: Dict[str, Any] = {}

    def _run_step(name: str, fn: Callable[[], Any]) -> None:
        t0 = time.perf_counter()
        try:
            fn()
            results[name] = {"status": "OK", "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        except Exception as exc:
            results[name] = {"status": "ERR", "error": str(exc), "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    _run_step("official_flows", lambda: build_official_flows_snapshot(cache, force_refresh=force_refresh, allow_swr=False))
    if include_recommendations:
        _run_step(
            "recommendations",
            lambda: get_composer().refresh_recommendation_cache_matrix(trigger_reason=trigger_reason),
        )
    else:
        _run_step(
            "recommendations_ensure",
            lambda: get_composer().get_recommendations_cached(
                selection_mode="active_champion",
                enable_companion_strategies=True,
                enable_llm_semantic_top_n=0,
                top_k=28,
                target_indices=("000300", "000905"),
                force_refresh=False,
            ),
        )

    _run_step("portfolio_orders", lambda: build_portfolio_orders_snapshot(cache, force_refresh=force_refresh, allow_swr=False))
    _run_step("portfolio_performance", lambda: build_portfolio_performance_snapshot(cache, force_refresh=force_refresh, allow_swr=False))
    _run_step("u3_dashboard_top5", lambda: build_u3_default_dashboard_snapshot(cache, force_refresh=force_refresh, allow_swr=False, recompute_u3=False))
    _run_step("overview", lambda: build_overview_snapshot(cache, force_refresh=force_refresh, allow_swr=False))
    _run_step("hk_connect_radar", lambda: build_hk_connect_radar_snapshot(cache, force_refresh=force_refresh, allow_swr=False))
    _run_step("ipo_subnew_radar", lambda: build_ipo_subnew_radar_snapshot(cache, force_refresh=force_refresh, allow_swr=False))
    _run_step("accuracy_ensemble", lambda: build_accuracy_snapshot(cache, model_type="ensemble", force_refresh=False, allow_swr=False))
    _run_step("data_freshness", lambda: build_data_freshness_snapshot(cache, force_refresh=force_refresh, allow_swr=False))
    _run_step("explorer_campaigns", lambda: build_explorer_campaigns_snapshot(cache, force_refresh=force_refresh, allow_swr=False))

    return {
        "status": "OK",
        "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
        "steps": results,
    }


def _load_curated_param_study(hub: Any) -> Dict[str, Any]:
    """Load institutional parameter grid experiment results (`EXP 1..5`) for transparent strategy cards."""
    fp = hub.data_dir / "institutional_param_experiments.json"
    if not fp.exists():
        return {"available": False, "rows": []}
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        rows = []
        e1 = raw.get("exp1_csi300_entry_exit_grid") or []
        if e1:
            best1 = e1[0]
            rows.append(
                {
                    "exp_id": "EXP1",
                    "title": "沪深300潜伏起买点×卖出时点 (18期)",
                    "best_variant": str(best1.get("label") or "Ann-8 -> E-2"),
                    "metric_summary": f"均净超额 {best1.get('mean_excess_pct', 0):+.2f}% · 占资 {best1.get('avg_hold_days', 0):.1f}日 · 占资年化 {best1.get('cap_ann_excess_pct', 0):+.1f}%",
                    "vs_baseline": "击败 Ann-15 / Ann-10 (+1.30%, NVA -0.60%)，已上线缩短潜伏起始日至 Ann-8",
                    "adopted": True,
                }
            )
        e2 = raw.get("exp2_stage1_30pct_reserve_o6_vs_idle") or []
        e2_10 = next((x for x in e2 if int(x.get("entry_offset_days") or 0) == 10), (e2[0] if e2 else None))
        if e2_10:
            rows.append(
                {
                    "exp_id": "EXP2",
                    "title": "Stage-1 30%官宣储备资金留守O6 vs 闲置现金",
                    "best_variant": "30%留守O6底仓替现金",
                    "metric_summary": f"单期组合额外增值 {e2_10.get('extra_alpha_from_o6_reserve_pct', 0):+.2f}% (年化约 +{e2_10.get('extra_o6_per_year_2cyc_pct', 0):.2f}%)",
                    "vs_baseline": "正优化显著（Ann-15达+0.53%/期），已上线 Stage-1 保留最多30% O6活水",
                    "adopted": True,
                }
            )
        e3 = raw.get("exp3_csi300_post_ann_twowave") or {}
        if isinstance(e3, dict) and e3:
            best3_lbl, best3 = max(e3.items(), key=lambda kv: float(kv[1].get("nva_o6_pct") or -99))
            tw3 = e3.get("2Wave_TP8%_Rebuy3%->E-0") or {}
            rows.append(
                {
                    "exp_id": "EXP3",
                    "title": "沪深300官宣后直持 vs 两段止盈低吸 (17期)",
                    "best_variant": str(best3_lbl),
                    "metric_summary": f"直持净赚 +{best3.get('net_pct', 0):.2f}% (NVA {best3.get('nva_o6_pct', 0):+.2f}%)"
                    + (f" vs 两段 +{tw3.get('net_pct', 0):.2f}%" if tw3 else ""),
                    "vs_baseline": "证伪早盘+6%/+8%急于止盈：沪深300大票被动买盘平滑，坚持直持至 E-2~E-0",
                    "adopted": True,
                }
            )
        e4 = raw.get("exp4_csi1000_window_grid") or {}
        if isinstance(e4, dict) and e4:
            best4_lbl = "E-3->E-0" if "E-3->E-0" in e4 else max(e4.keys(), key=lambda k: float(e4[k].get("nva_o6_pct") or -99))
            best4 = e4[best4_lbl]
            rows.append(
                {
                    "exp_id": "EXP4",
                    "title": "中证1000纯新进买点甜区实证 (17期)",
                    "best_variant": best4_lbl,
                    "metric_summary": f"仅占资 {best4.get('occ_days', 0):.1f}日赚 +{best4.get('net_pct', 0):.2f}% (NVA {best4.get('nva_o6_pct', 0):+.2f}% · 胜率 {best4.get('win_rate_pct', 0):.1f}% · t={best4.get('t_stat', 0):+.2f})",
                    "vs_baseline": "Ann+1→Ann+3仅+0.00%(败)，核心超额集中在最后 E-3→E-0 黄金3日窗",
                    "adopted": True,
                }
            )
        e5 = raw.get("exp5_star50_chinext_official_grid") or {}
        s50 = e5.get("000688") or {}
        cnx = e5.get("399006") or {}
        if isinstance(s50, dict) and isinstance(cnx, dict) and (s50 or cnx):
            s_best = s50.get("Ann+1_open->E-2") or next(iter(s50.values()), {})
            s_bad = s50.get("E-3->E-0") or {}
            c_best = cnx.get("2Wave_TP6%_Rebuy3%->E-0") or next(iter(cnx.values()), {})
            rows.append(
                {
                    "exp_id": "EXP5",
                    "title": "科创50(23期) vs 创业板指(16期) 差异化收割",
                    "best_variant": "科创50提前E-2~E-1兑现 · 创业板指两波段(+6%/-3%)",
                    "metric_summary": f"科创50 Ann+1→E-2 {s_best.get('net_pct', 0):+.2f}% (E-3→E-0反亏 {s_bad.get('net_pct', 0):+.2f}%)；创业板指两波段 +{c_best.get('net_pct', 0):.2f}% (WR {c_best.get('win_rate_pct', 0):.1f}%, t={c_best.get('t_stat', 0):+.2f})",
                    "vs_baseline": "已分指数写入硬规则：科创50最后3日禁追并提前E-2退出，创业板指开启+6%/-3%波段",
                    "adopted": True,
                }
            )
        return {"available": bool(rows), "generated_at": str(raw.get("generated_at") or ""), "rows": rows}
    except Exception:
        return {"available": False, "rows": []}


def build_hk_connect_radar_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    t_ctx = hub.resolve_action_trading_context()
    action_iso = str(t_ctx["target_action_date"])
    tag = f"v2|{action_iso}|{session_bucket(t_ctx)}"

    def _build() -> Dict[str, Any]:
        reg = get_index_registry()
        mon = get_index_weight_monitor()
        radar = mon.get_weight_adjustment_radar(
            market_scope="HK_CONNECT",
            force_refresh=force_refresh,
            allow_network=False,
        )
        csi_cyc = reg.get_active_or_next_cycle(action_iso)
        ann_str = str(csi_cyc.get("announce_date") or action_iso)[:10]
        e0_str = str(csi_cyc.get("rebalance_close_date") or action_iso)[:10]
        ambush_start_str = hub.shift_trading_days(ann_str, -8)

        hs_sched = reg.get_index_next_rebalance("HSTECH", ref_date=action_iso, hub=hub)
        hs_e0 = str(hs_sched["rebalance_close_date"])[:10]
        hs_e1_thu = hub.get_prev_trading_day(hs_e0, include_self=False)
        hs_t2_unlock = hub.shift_trading_days(hs_e0, 2)
        drift_status = get_hk_etf_redemption_and_drift_status(hub, as_of_date=action_iso, allow_network=force_refresh)

        in_csi_campaign = ambush_start_str <= action_iso <= e0_str
        hk_conflicts_with_ashare = (ambush_start_str <= hs_e0 <= e0_str) or (ambush_start_str <= hs_t2_unlock <= e0_str)

        # Competing upper-tier / hurdle strategy
        if in_csi_campaign or hk_conflicts_with_ashare:
            competing_id = "csi_index_rebalance"
            competing_label = f"沪深300/中证500调仓 {csi_cyc.get('cycle_id', '')}（同窗上位策略）"
            hurdle_score = 78.0
            try:
                cached_recs = get_composer().get_recommendations_cached(
                    selection_mode="active_champion",
                    enable_companion_strategies=True,
                    enable_llm_semantic_top_n=0,
                    top_k=28,
                    target_indices=("000300", "000905"),
                    force_refresh=False,
                )
                csi_scores = [
                    float(r.get("final_score") or 0.0)
                    for r in (cached_recs.get("recommendations") or [])
                    if r.get("strategy_id") == "csi_index_rebalance" and "BUY" in str(r.get("direction", ""))
                ]
                if csi_scores:
                    hurdle_score = round(min(csi_scores[:4]), 1)
            except Exception:
                pass
        else:
            competing_id = "u3_midsmall_multifactor"
            competing_label = "全天候中小盘多因子 (O6 · Top-5)"
            hurdle_score = 65.7
            try:
                u3_dash = get_u3_midsmall_strategy().load_cached_dashboard()
                pool = (u3_dash or {}).get("holdings") or (u3_dash or {}).get("ranked_pool_35") or []
                if pool:
                    hurdle_score = round(float(pool[min(4, len(pool) - 1)].get("score_100") or 65.7), 1)
            except Exception:
                pass

        # Active HK Connect signals scored via canonical unified formula with (hold + 2) T+2 penalty
        comp = get_composer()
        sc_meta = comp.get_strategy_scorecard().get("hstech_weight_cap") or {}
        sci_sc = float(sc_meta.get("scientific_score") or 68.5)
        cred = 0.45 + 0.55 * min(1.0, max(0.0, sci_sc / 100.0))

        sigs = HSTECHWeightCapStrategy(hub).generate_signals(as_of_date=action_iso, top_n=10)
        buy_cands = [s for s in sigs if s.direction == "BUY"]
        candidates: list[Dict[str, Any]] = []
        for s in sigs:
            ex = s.extra or {}
            hk_hold = int(ex.get("canonical_hk_hold_days") or (s.sell_plan.expected_holding_days if s.sell_plan else 7))
            occ_days = hk_hold + 2
            hold_eff = max(10.0, float(occ_days))
            ev_pct = round(float(s.expected_return_pct), 2)
            if hk_conflicts_with_ashare and s.direction == "BUY":
                ev_pct = round(ev_pct - 0.26, 2)
            ev_15d = round(ev_pct * (15.0 / hold_eff), 3)
            final_sc = round(max(12.0, min(98.0, 54.0 + ev_15d * 8.2 * cred)), 1)
            beats_o6 = (s.direction == "BUY") and (final_sc >= hurdle_score + 0.5)
            tgt_w = 12.5 if (beats_o6 and len(buy_cands) >= 2) else (20.0 if beats_o6 else 0.0)
            p_exit = str(s.sell_plan.target_exit_date if s.sell_plan else hs_e1_thu)[:10]
            lim_px = float(ex.get("suggested_buy_limit_price") or (round(s.current_price * 1.02, 2) if s.current_price > 0 else 0.0))
            candidates.append(
                {
                    "code": s.code,
                    "name": s.name,
                    "market": "HK_CONNECT",
                    "index_code": s.index_code,
                    "event_type": s.event_type,
                    "direction": s.direction,
                    "beats_hurdle": beats_o6,
                    "action_label": f"建议配置 {tgt_w:g}%" if beats_o6 else ("观察待低吸" if s.direction == "WATCH" else "让位A股上位策略"),
                    "risk_tier_code": "HIGH_BETA_AGGRESSIVE",
                    "risk_tier_badge": "⚡ 高弹性·高波动",
                    "target_weight_pct": tgt_w,
                    "ref_amount_200w_wan": round(tgt_w * 2.0, 1),
                    "final_score": final_sc,
                    "current_price": round(float(s.current_price or 0.0), 2),
                    "suggested_buy_limit_price": lim_px,
                    "est_weight_delta_pct": round(float(s.est_weight_delta_pct or 0.0), 2),
                    "net_passive_flow_yi": round(float(s.net_passive_flow_yi or 0.0), 1),
                    "entry_window": s.entry_window,
                    "planned_exit_date": p_exit,
                    "occupied_days_label": f"{hk_hold}+2={occ_days} 交易日 (含T+2)",
                    "expected_return_pct": ev_pct,
                    "return_interval_label": str(ex.get("return_interval_label") or "-5.5% ~ +12.5% (80%区间)"),
                    "win_rate_pct": round(float(ex.get("empirical_win_rate_pct") or 66.7), 1),
                    "plain_reason": s.rationale,
                    "staged_or_rebuy_guidance": str(ex.get("staged_or_rebuy_guidance") or ""),
                    "post_ann_excess_pct": ex.get("post_ann_excess_pct"),
                    "pullback_from_peak_pct": ex.get("pullback_from_peak_pct"),
                }
            )

        rec_cnt = sum(1 for c in candidates if c["beats_hurdle"])
        if rec_cnt > 0:
            ctx_lbl = f"{csi_cyc.get('cycle_id', '')} 中证调仓重叠期" if hk_conflicts_with_ashare else "非中证大调独立窗口"
            verdict_banner = (
                f"择优机制生效（{ctx_lbl} · 对比门槛 {hurdle_score:.1f} 分）：共 {rec_cnt} 只港股通标的在严格扣除 92bp 双边费、T+2 占资、恒科稀释/赎回折损后综合评分仍超越A股上位门槛，已自动推送首页订单。"
            )
        elif hk_conflicts_with_ashare:
            verdict_banner = (
                f"当前处于 {csi_cyc.get('cycle_id', '')} 中证调仓重叠期（上位策略评分门槛 {hurdle_score:.1f} 分），"
                f"已开放港股通同台择优竞价：但扣除 92bp 双边费、{hs_e0}→{hs_t2_unlock}(T+2) 重叠机会成本(-0.26%)与恒科扩编/赎回风险折损后，暂无港股通候选得分超越 A 股主仓，故全额资金优先留守更高赔率的 A 股。"
            )
        else:
            verdict_banner = (
                f"当前虽无中证调仓重叠（对比基准：{competing_label} 门槛 {hurdle_score:.1f} 分），但实证扣除约 92bp 港股通双边摩擦及卖出 T+2 锁金占资后，暂无港股通候选得分跑赢 A 股主策略，资金留在 A 股收益更高（仅做跟踪观察）。"
            )

        four_quarters = [
            {"quarter": "Q4 季检 (2月公告→3月首周五)", "overlap": False, "overlap_badge": "独立空窗·无CSI重叠", "competing": "仅对比全天候 O6 (~65.7分)", "rule_note": "同时叠加港股通半年度全面纳调；无上位策略遮挡，跑赢 O6 即推荐"},
            {"quarter": "Q1 季检 (5月中公告→6月首周五)", "overlap": True, "overlap_badge": "与中证6月大调同台择优", "competing": "对比沪深300调仓 (~78+分)", "rule_note": "开放同台竞价：扣92bp+T+2重叠成本后若跑赢沪深300仍推荐，否则资金留守A股"},
            {"quarter": "Q2 季检 (8月中公告→9月首周五)", "overlap": False, "overlap_badge": "独立空窗·无CSI重叠", "competing": "仅对比全天候 O6 (~65.7分)", "rule_note": "同时叠加港股通半年度全面纳调；无上位策略遮挡，跑赢 O6 即推荐"},
            {"quarter": "Q3 季检 (11月中公告→12月首周五)", "overlap": True, "overlap_badge": "与中证12月大调同台择优", "competing": "对比沪深300调仓 (~78+分)", "rule_note": "比中证提前约1周执行；扣T+2与赎回折损后若超越A股门槛即推荐，否则让位"},
        ]

        avoid_trims = []
        for idx_item in (radar.get("indices") or []):
            for b in ((idx_item.get("diagnostics") or {}).get("cap_breaches") or [])[:4]:
                avoid_trims.append({
                    "index_name": idx_item.get("name"),
                    "index_code": idx_item.get("index_code"),
                    **b,
                })

        # Load curated empirical comparison rows
        empirical_rows = []
        live_2026_12 = {}
        emp_meta = {}
        emp_p = hub.data_dir / "hk_timing_and_stages_empirical.json"
        if emp_p.exists():
            try:
                ed = json.loads(emp_p.read_text(encoding="utf-8"))
                emp_meta = ed.get("assumptions") or {}
                live_2026_12 = ed.get("live_2026_12_cycle") or {}
                ann_cmp = ed.get("ann20_vs_short_pre_ambush_comparison") or {}
                post_a = ed.get("pool_a_add_post_grid") or {}
                staged = ed.get("pool_a_staged_entry") or {}
                twowave = ed.get("pool_a_twowave_swing") or {}
                wup_15 = (ed.get("pool_b_weight_up_post") or {}).get("dw>=1.5%") or {}
                wup_08 = (ed.get("pool_b_weight_up_post") or {}).get("dw>=0.8%") or {}
                pit_d = ed.get("pool_b_pit_drift_pre_ambush") or {}

                def _mk_emp(label: str, pool: str, src: dict, ex_key: Optional[str] = None, note: str = "") -> Dict[str, Any]:
                    sub = src.get(ex_key) if (ex_key and isinstance(src.get(ex_key), dict)) else src
                    return {
                        "strategy_label": label,
                        "pool": pool,
                        "n": int(src.get("n") or 0),
                        "gross_pct": float(src.get("gross_mean_pct") or 0.0),
                        "net_pct": float(sub.get("net_mean_pct") or 0.0),
                        "occ_days": float(sub.get("avg_ashare_occ_days") or 0.0),
                        "opp_o6_pct": float(sub.get("opp_cost_o6_pct") or 0.0),
                        "nva_o6_pct": float(sub.get("net_value_add_vs_o6_pct") or 0.0),
                        "win_rate_pct": float(src.get("win_rate_pct") or 0.0),
                        "note": note,
                    }

                candidates_emp = [
                    ("旧基准：提前20天埋伏至公告前 (Ann-20→Ann-1·p=60%)", "恒科新纳入", ann_cmp.get("Ann-20->Ann-1"), "ex_ante_p60", "空占17个无效交易日，大幅跑输O6"),
                    ("缩短潜伏：提前5天→公告+3天兑现 (Ann-5→Ann+3·p=60%)", "恒科新纳入", ann_cmp.get("Ann-5->Ann+3"), "ex_ante_p60", "仅在港股通既存标的提前短埋伏"),
                    ("缩短潜伏：提前3天→公告+3天兑现 (Ann-3→Ann+3·p=60%)", "恒科新纳入", ann_cmp.get("Ann-3->Ann+3"), "ex_ante_p60", "胜率71.4%，占资仅7.2天"),
                    ("分段买入：50% Ann-5 + 50% Ann+1开盘确认→Ann+3 (p=60%)", "恒科新纳入", staged.get("Stage50_Ann-5+50_Ann+1_open->Ann+3"), "ex_ante_p60", "落选止错损耗减半(-0.46%)"),
                    ("零误判单波：Ann+1开盘买→Ann+3止盈 (100%确定)", "恒科新纳入", post_a.get("Ann+1_open->Ann+3"), None, "公告次日直接跟买，4天落袋"),
                    ("零误判两波段：Ann+1开盘买→+4%止盈→回踩3%买回→E-1周四", "恒科新纳入", twowave.get("2Wave_Ann+1_open_TP4.0_Rebuy3.0_HKD_T0"), None, "港币T+0买回免额外T+2，胜率71.4% t=+1.89"),
                    ("反面警示：错过首波再追买 (E-3→E-1周四)", "恒科新纳入", post_a.get("E-3->E-1_Thu"), None, "后段接盘净亏，严禁追高"),
                    ("8%上限大回补 (dw≥+1.5% · Ann+1开盘→E-1周四)", "8%调权增配", wup_15.get("Ann+1_open->E-1_Thu"), None, "大权重回补+避开周五E-0砸盘才跑赢O6"),
                    ("8%上限温和调权 (dw≥+0.8% · E-5→E-0周五)", "8%调权增配", wup_08.get("E-5->E-0_Fri_close"), None, "仅够覆盖92bp摩擦，跑输O6，仅WATCH"),
                    ("纯PIT漂移预埋伏 (0未来函数 · Ann-5→Ann+3)", "8%调权预判", pit_d.get("PIT_Drift_Ann-5->Ann+3"), None, "预测命中率86.2%，但提前埋伏反亏，禁BUY"),
                ]
                empirical_rows = [_mk_emp(*x) for x in candidates_emp if x[2]]
            except Exception:
                pass

        return {
            "status": "OK",
            "trading_context": t_ctx,
            "schedule_and_overlap": {
                "current_hstech_cycle": hs_sched,
                "current_csi_cycle": csi_cyc,
                "ashare_t2_unlock_date": hs_t2_unlock,
                "e1_thu_exit_date": hs_e1_thu,
                "is_csi_overlap": hk_conflicts_with_ashare,
                "in_csi_campaign": in_csi_campaign,
                "competing_strategy_id": competing_id,
                "competing_strategy_label": competing_label,
                "hurdle_score_100": hurdle_score,
                "recommended_count": rec_cnt,
                "verdict_banner": verdict_banner,
                "four_quarters_overview": four_quarters,
            },
            "candidates": candidates,
            "avoid_trims": avoid_trims[:10],
            "style_drift_and_etf_flow": drift_status,
            "institutional_param_study": _load_curated_param_study(hub),
            "radar": radar,
            "empirical_study": {
                "assumptions": emp_meta,
                "comparison_rows": empirical_rows,
                "live_2026_12_cycle": live_2026_12,
            },
        }

    return cache.get_or_build(
        "hk_connect_radar",
        tag=tag,
        builder=_build,
        max_age_sec=120.0,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v1|",
    )


def build_ipo_subnew_radar_snapshot(
    snap_cache: Optional[StaticSnapshotCache] = None,
    force_refresh: bool = False,
    allow_swr: bool = True,
) -> Dict[str, Any]:
    cache = snap_cache or get_snapshot_cache()
    hub = get_data_hub()
    t_ctx = hub.resolve_action_trading_context()
    action_iso = str(t_ctx["target_action_date"])
    sess_b = session_bucket(t_ctx)
    tag = f"v2|{action_iso}|{sess_b}"
    max_age = 180.0 if sess_b == "LIVE" else 1800.0

    def _build() -> Dict[str, Any]:
        return get_ipo_subnew_strategy().build_live_optional_radar(
            as_of_date=action_iso,
            allow_live_quotes=(sess_b == "LIVE" or force_refresh),
            allow_cninfo_live=False,
        )

    return cache.get_or_build(
        "ipo_subnew_radar",
        tag=tag,
        builder=_build,
        max_age_sec=max_age,
        force_refresh=force_refresh,
        allow_stale_revalidate=allow_swr,
        schema_prefix="v2|",
    )
