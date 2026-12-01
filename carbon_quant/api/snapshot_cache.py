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
from carbon_quant.monitor import get_portfolio_order_engine
from carbon_quant.scoring import get_composer
from carbon_quant.strategies import CSIRebalanceStrategy, get_u3_midsmall_strategy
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
        f"v7|{t_ctx['target_action_date']}|{session_bucket(t_ctx)}|"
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
        schema_prefix="v7|",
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
        schema_prefix="v7|",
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
    _run_step("accuracy_ensemble", lambda: build_accuracy_snapshot(cache, model_type="ensemble", force_refresh=False, allow_swr=False))
    _run_step("data_freshness", lambda: build_data_freshness_snapshot(cache, force_refresh=force_refresh, allow_swr=False))
    _run_step("explorer_campaigns", lambda: build_explorer_campaigns_snapshot(cache, force_refresh=force_refresh, allow_swr=False))

    return {
        "status": "OK",
        "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
        "steps": results,
    }
