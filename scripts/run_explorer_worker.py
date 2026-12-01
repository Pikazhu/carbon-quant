from __future__ import annotations

import multiprocessing
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# Prevent OpenMP / BLAS thread-pool deadlocks & oversubscription across parallel worker processes!
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carbon_quant.api.snapshot_cache import warm_all_web_snapshots
from carbon_quant.backtest.multi_strategy import MultiStrategyBacktester
from carbon_quant.config import get_settings
from carbon_quant.data import get_data_hub
from carbon_quant.data.hub import SHANGHAI_TZ
from carbon_quant.explorer import get_explorer_engine
from carbon_quant.monitor import get_index_weight_monitor, get_portfolio_order_engine
from carbon_quant.scoring import get_composer
from carbon_quant.scoring.composer import get_shanghai_market_session
from carbon_quant.strategies import CSIRebalanceStrategy, get_u3_midsmall_strategy
from carbon_quant.universes import get_index_registry

_STOP = False
_WORKER_BT: Optional[MultiStrategyBacktester] = None


def _handle_sig(signum: int, frame: object) -> None:
    global _STOP
    _STOP = True


def _init_worker_process() -> None:
    """
    Runs once per worker process: sets low CPU priority (`nice +15`) so foreground
    Web/API stays ultra-responsive, and instantiates a persistent in-memory
    `MultiStrategyBacktester` so daily/event parquets are cached once per worker!
    """
    global _WORKER_BT
    try:
        os.nice(5)  # Additive on top of systemd Nice=10 -> effective nice 15
    except Exception:
        pass
    _WORKER_BT = MultiStrategyBacktester()


def _warmup_cycle_feature(cycle_id: str) -> str:
    hub = get_data_hub()
    reg = get_index_registry()
    strat = CSIRebalanceStrategy(hub, reg)
    cyc = next((c for c in strat._get_available_cycles(include_upcoming=True) if c.cycle_id == cycle_id), None)
    if cyc is not None:
        strat.build_cycle_features(cyc, force_rebuild=False)
    return cycle_id


def _execute_claimed_task(item: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any], Optional[float]]:
    global _WORKER_BT
    if _WORKER_BT is None:
        _WORKER_BT = MultiStrategyBacktester()
    tid = item["task_id"]
    cfg = item["config"]
    sid = str(cfg.get("strategy_id", "csi_index_rebalance"))
    try:
        res = _WORKER_BT.run_task(sid, cfg, n_trials=int(item.get("n_trials_context", 1)))
        sci_score = float(res["scientific_score"])
        payload = {
            "strategy_id": sid,
            "metrics": res.get("metrics", {}),
            "verdict": res.get("verdict"),
            "cycle_breakdown": res.get("cycle_breakdown", []),
            "scientific_score": sci_score,
        }
        return tid, "DONE", payload, sci_score
    except Exception as exc:
        return tid, "ERROR", {"strategy_id": sid, "error": str(exc)}, None


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    settings = get_settings()
    explorer = get_explorer_engine()
    hub = get_data_hub()
    reg = get_index_registry()
    strat = CSIRebalanceStrategy(hub, reg)

    cpu_cnt = os.cpu_count() or 2
    cfg_workers = int(settings.raw.get("explorer", {}).get("max_cpu_workers", max(1, cpu_cnt - 1)))
    # Maximize server CPU while ALWAYS reserving >= 1 vCPU for foreground quant-api + nginx + OS!
    n_workers = max(1, min(cpu_cnt - 1, cfg_workers)) if cpu_cnt >= 2 else 1

    # Recover any stale RUNNING tasks left by prior restarts & pre-build v2 cycle features once before forking!
    recovered = explorer.recover_stale_running_tasks(max_age_minutes=5)
    print(
        f"[CarbonQuant Parallel Explorer] Booting with {n_workers}/{cpu_cnt} CPU workers "
        f"(1 vCPU reserved for Web/API, recovered={recovered}).",
        flush=True,
    )

    # Record initial heartbeat immediately so API/Web shows 3-worker parallel engine online during warmup
    explorer.record_worker_heartbeat(
        {"pid": os.getpid(), "workers": n_workers, "cpu_count": cpu_cnt, "tasks_done_session": 0, "tasks_per_min": 0.0}
    )
    # Pre-build missing exact v2 cycle features in parallel across n_workers so all 18 cycles cache in ~60-90s!
    seeded = explorer.seed_coarse_to_fine_campaign()
    print(f"[CarbonQuant Parallel Explorer] Seeded multi-strategy v2 campaign: {seeded}", flush=True)

    last_daily_sync_day = ""
    last_post_close_day = ""
    last_u3_slot_key = ""
    last_warmed_action_date = ""
    tasks_done_session = 0
    t_session_start = time.time()
    since_scorecard = 0
    last_cache_refresh_ts = 0.0
    last_cached_weights_vid = ""
    last_pv_champ_mtime = 0.0

    def _rewarm_static_snapshots(force_refresh: bool = True) -> None:
        try:
            w_res = warm_all_web_snapshots(
                force_refresh=force_refresh,
                include_recommendations=False,
                trigger_reason="explorer_rewarm",
            )
            print(
                f"[CarbonQuant Snapshot Warmup] Warmed all web snapshots (force={force_refresh}, {w_res.get('total_ms', 0):.0f}ms)",
                flush=True,
            )
        except Exception as exc:
            print(f"[CarbonQuant Snapshot Warmup] Warning: {exc}", flush=True)

    def _maybe_refresh_key_checkpoints() -> None:
        """
        Unified low-frequency key-checkpoint scheduler for BOTH Index Rebalance & All-Weather O6:
          - 10:30 BJ: 早盘1小时实时评分 (腾讯实时价)
          - 11:35 BJ: 午休半日定型评分 (腾讯实时价)
          - 14:30 BJ: 尾盘前30分钟调仓决策窗 (腾讯实时价)
          - 15:15 BJ: A股收盘净值自动结算3条曲线 + 次日预估指令
        Zero 10-minute polling and zero intraday Eastmoney/CNINFO requests!
        """
        nonlocal last_u3_slot_key
        t_ctx = hub.resolve_action_trading_context()
        if not t_ctx["is_today_trading_day"]:
            return
        bj_now = datetime.now(timezone.utc).astimezone(SHANGHAI_TZ)
        today_str = bj_now.strftime("%Y-%m-%d")
        hhmm = bj_now.hour * 100 + bj_now.minute
        slot = ""
        if 1030 <= hhmm < 1135:
            slot = "1030_AM_LIVE"
        elif 1135 <= hhmm < 1430:
            slot = "1135_LUNCH_LIVE"
        elif 1430 <= hhmm < 1515:
            slot = "1430_PM_DECISION"
        elif 1515 <= hhmm < 1620:
            slot = "1515_CLOSE_SETTLE"
        if not slot:
            return
        slot_key = f"{today_str}|{slot}"
        if slot_key == last_u3_slot_key:
            return
        last_u3_slot_key = slot_key
        # 1. Refresh Index Rebalance recommendation matrix at this key checkpoint
        _maybe_refresh_rec_cache(force_reason=f"checkpoint_{slot.lower()}", rewarm_snapshots=False)
        # 2. Refresh All-Weather O6 live scores (intraday Tencent quotes only; zero CNINFO/EM spam)
        try:
            u3_strat = get_u3_midsmall_strategy()
            t0 = time.time()
            dash = u3_strat.compute_live_dashboard(
                force_refresh=True,
                top_n=5,
                allow_cninfo_live=False,
                include_intraday=True,
            )
            print(
                f"[CarbonQuant Key Checkpoint] slot={slot} U3 O6 refreshed "
                f"(mode={dash.get('score_mode')}, as_of={dash.get('as_of_date')}, "
                f"{time.time()-t0:.1f}s)",
                flush=True,
            )
            if slot == "1515_CLOSE_SETTLE":
                try:
                    comp = get_composer()
                    rec_bundle = comp.get_recommendations_cached(
                        selection_mode="active_champion",
                        enable_companion_strategies=True,
                        enable_llm_semantic_top_n=0,
                        top_k=28,
                        target_indices=("000300", "000905"),
                        force_refresh=False,
                    )
                    settled = get_portfolio_order_engine().settle_completed_trading_day(
                        list(rec_bundle.get("recommendations") or [])
                    )
                    if settled:
                        print(f"[CarbonQuant Autopilot] 15:15 3-track settled: {settled}", flush=True)
                except Exception as exc:
                    print(f"[CarbonQuant Autopilot] 15:15 settlement warning: {exc}", flush=True)
        except Exception as exc:
            print(f"[CarbonQuant Key Checkpoint] slot={slot} U3 O6 warning: {exc}", flush=True)
        _rewarm_static_snapshots(force_refresh=True)

    def _maybe_refresh_rec_cache(force_reason: Optional[str] = None, rewarm_snapshots: bool = True) -> None:
        nonlocal last_cache_refresh_ts, last_cached_weights_vid, last_pv_champ_mtime
        now_ts = time.time()
        age = now_ts - last_cache_refresh_ts
        t_ctx = hub.resolve_action_trading_context()
        sess = t_ctx["market_session"]
        comp = get_composer()
        cur_vid = str((comp.get_active_weights() or {}).get("version_id", ""))
        pv_mpath = hub.data_dir / "ml_models" / "pv_rebalance_champion.json"
        cur_pv_mt = pv_mpath.stat().st_mtime if pv_mpath.exists() else 0.0
        reason = force_reason
        if reason is None:
            if last_cache_refresh_ts <= 0.0:
                reason = "startup_warmup"
            elif cur_pv_mt > last_pv_champ_mtime and age >= 60.0:
                reason = "pv_ml_champion_updated"
            elif cur_vid and cur_vid != last_cached_weights_vid and age >= 900.0:
                reason = "weights_updated"
        if reason:
            try:
                res = comp.refresh_recommendation_cache_matrix(trigger_reason=reason)
                last_cache_refresh_ts = time.time()
                last_cached_weights_vid = str((comp.get_active_weights() or {}).get("version_id", cur_vid))
                last_pv_champ_mtime = cur_pv_mt
                print(
                    f"[CarbonQuant Cache Scheduler] Refreshed {len(res['refreshed'])} views "
                    f"(reason={reason}, session={sess}, {res['total_ms']:.0f}ms, weights={last_cached_weights_vid})",
                    flush=True,
                )
                if reason in ("checkpoint_1515_close_settle", "post_close_1620_sync", "startup_warmup"):
                    try:
                        rec_bundle = comp.get_recommendations_cached(
                            selection_mode="active_champion",
                            enable_companion_strategies=True,
                            enable_llm_semantic_top_n=0,
                            top_k=28,
                            target_indices=("000300", "000905"),
                            force_refresh=False,
                        )
                        settled = get_portfolio_order_engine().settle_completed_trading_day(
                            list(rec_bundle.get("recommendations") or [])
                        )
                        if settled:
                            print(
                                f"[CarbonQuant Autopilot] Auto-settled {settled['settled_date']} -> "
                                f"NAV={settled['nav']:.4f}, trades={settled['trades_executed']}",
                                flush=True,
                            )
                    except Exception as exc:
                        print(f"[CarbonQuant Autopilot] Settlement warning: {exc}", flush=True)
                if rewarm_snapshots:
                    _rewarm_static_snapshots(force_refresh=True)
            except Exception as exc:
                print(f"[CarbonQuant Cache Scheduler] Refresh warning: {exc}", flush=True)

    # Use `spawn` so child workers never inherit parent OpenMP/LightGBM lock state!
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx, initializer=_init_worker_process) as pool:
        if hub.has_var_warehouse():
            missing_cids = [
                c.cycle_id
                for c in strat._get_available_cycles(include_upcoming=True)
                if not (hub.index_dir / f"cycle_features_v2_{c.cycle_id}.parquet").exists()
            ]
            if missing_cids:
                print(f"[CarbonQuant Parallel Explorer] Warming up {len(missing_cids)} v2 cycle features across {n_workers} workers...", flush=True)
                wfuts = [pool.submit(_warmup_cycle_feature, cid) for cid in missing_cids]
                for wf in as_completed(wfuts):
                    try:
                        done_cid = wf.result()
                        print(f"  [warmed] {done_cid}", flush=True)
                    except Exception as exc:
                        print(f"  [warmup warning] {exc}", flush=True)
            print("[CarbonQuant Parallel Explorer] All v2 exact cycle features ready.", flush=True)

        # Immediately warm multi-index ETF AUM / weight radar & recommendation cache on boot so web opens in <20ms!
        try:
            cyc_boot = reg.get_active_or_next_cycle()
            if str(cyc_boot.get("as_of_date") or "") >= str(cyc_boot.get("announce_date") or "") and not hub.get_official_rebalance_events(str(cyc_boot.get("cycle_id") or "")):
                sync_res = hub.sync_official_rebalance_lists(str(cyc_boot.get("cycle_id") or ""))
                print(f"[CarbonQuant Parallel Explorer] Official rebalance auto-sync: {sync_res}", flush=True)
        except Exception as exc:
            print(f"[CarbonQuant Parallel Explorer] Official rebalance boot sync warning: {exc}", flush=True)
        try:
            get_index_weight_monitor().get_weight_adjustment_radar(market_scope="ALL", force_refresh=False)
        except Exception as exc:
            print(f"[CarbonQuant Parallel Explorer] Weight radar warmup warning: {exc}", flush=True)
        _maybe_refresh_rec_cache(force_reason="startup_warmup", rewarm_snapshots=True)
        last_warmed_action_date = str(hub.resolve_action_trading_context().get("target_action_date") or "")

        while not _STOP:
            elapsed_min = max(0.05, (time.time() - t_session_start) / 60.0)
            explorer.record_worker_heartbeat(
                {
                    "pid": os.getpid(),
                    "workers": n_workers,
                    "cpu_count": cpu_cnt,
                    "tasks_done_session": tasks_done_session,
                    "tasks_per_min": round(tasks_done_session / elapsed_min, 1),
                }
            )

            # Daily official EOD sync at 16:20 BJ (right after HK 16:10 close & TDX 16:10:05 official pack release!)
            bj_now = datetime.now(timezone.utc).astimezone(SHANGHAI_TZ)
            today_str = bj_now.strftime("%Y-%m-%d")
            t_ctx_loop = hub.resolve_action_trading_context()
            cur_act_date = str(t_ctx_loop.get("target_action_date") or "")
            if cur_act_date and cur_act_date != last_warmed_action_date:
                _maybe_refresh_rec_cache(force_reason="action_date_rollover", rewarm_snapshots=True)
                last_warmed_action_date = cur_act_date
            if (
                t_ctx_loop["is_today_trading_day"]
                and (bj_now.hour > 16 or (bj_now.hour == 16 and bj_now.minute >= 20))
                and last_daily_sync_day != today_str
            ):
                try:
                    tdx_sync = hub.sync_var_daily_from_tdx()
                    print(f"[CarbonQuant Parallel Explorer] 16:20 TDX->var daily sync: {tdx_sync}", flush=True)
                    try:
                        em_sync = hub.sync_em_pit_tables(max_pages_per_table=5)
                        print(f"[CarbonQuant Parallel Explorer] 16:20 EM PIT sync: {em_sync}", flush=True)
                    except Exception as em_exc:
                        print(f"[CarbonQuant Parallel Explorer] 16:20 EM PIT sync warning: {em_exc}", flush=True)
                    hub.sync_csindex_announcements()
                    hub.get_index_etf_aum(force_refresh=True)
                    get_index_weight_monitor().get_weight_adjustment_radar(force_refresh=True)
                    cyc_meta = reg.get_active_or_next_cycle(today_str)
                    active_cyc = next((c for c in reg.get_csi_cycles(True) if c.cycle_id == cyc_meta["cycle_id"]), None)
                    if active_cyc and today_str >= active_cyc.announce_date and not hub.get_official_rebalance_events(active_cyc.cycle_id):
                        sync_off = hub.sync_official_rebalance_lists(active_cyc.cycle_id, force_refresh=True)
                        print(f"[CarbonQuant Parallel Explorer] 16:20 Official list sync: {sync_off}", flush=True)
                        if sync_off.get("rows", 0) > 0:
                            strat.build_cycle_features(active_cyc, force_rebuild=True)
                    elif active_cyc and not active_cyc.is_announced_official:
                        strat.build_cycle_features(active_cyc, force_rebuild=True)
                    try:
                        u3_eod = get_u3_midsmall_strategy().compute_live_dashboard(
                            force_refresh=True,
                            top_n=5,
                            allow_cninfo_live=True,
                            include_intraday=False,
                        )
                        print(
                            f"[CarbonQuant Parallel Explorer] 16:20 Official EOD U3 O6 refreshed: as_of={u3_eod.get('as_of_date')}, mode={u3_eod.get('score_mode')}",
                            flush=True,
                        )
                    except Exception as u3_exc:
                        print(f"[CarbonQuant Parallel Explorer] 16:20 Official EOD U3 O6 warning: {u3_exc}", flush=True)
                    last_daily_sync_day = today_str
                    print(f"[CarbonQuant Parallel Explorer] Completed 16:20 official daily sync for {today_str} (BJ)", flush=True)
                    _maybe_refresh_rec_cache(force_reason="post_close_1620_sync", rewarm_snapshots=True)
                    last_warmed_action_date = str(hub.resolve_action_trading_context().get("target_action_date") or last_warmed_action_date)
                except Exception as exc:
                    print(f"[CarbonQuant Parallel Explorer] Daily sync warning: {exc}", flush=True)

            # Unified key-checkpoint live refreshes (10:30, 11:35, 14:30, 15:15 BJ — zero 10m polling!)
            _maybe_refresh_key_checkpoints()

            # Event-driven cache refresh ONLY when explorer weights or PV-ML champion change
            _maybe_refresh_rec_cache()

            # Claim a parallel batch of `n_workers * 3` tasks to keep all workers saturated with minimal IPC overhead
            batch = explorer.claim_pending_batch(batch_size=n_workers * 3)
            if not batch:
                for _ in range(20):
                    if _STOP:
                        break
                    time.sleep(2.0)
                continue

            futs = [pool.submit(_execute_claimed_task, item) for item in batch]
            for fut in as_completed(futs):
                if _STOP:
                    break
                try:
                    tid, status, payload, score = fut.result()
                    explorer.save_task_outcome(tid, status, payload, score=score)
                    tasks_done_session += 1
                    since_scorecard += 1
                except Exception as exc:
                    print(f"[CarbonQuant Parallel Explorer] Future error: {exc}", flush=True)

            # Periodically recompute plateau-verified multi-strategy scorecard & live recommendation weights!
            if since_scorecard >= max(9, n_workers * 3):
                try:
                    sc_res = explorer.recompute_strategy_scorecard_and_weights()
                    brief = ", ".join(
                        f"{c['strategy_id']}:{c['scientific_score']:.1f}(w={c['recommended_weight']*100:.0f}%)"
                        for c in sc_res["strategy_scorecard"]
                    )
                    print(
                        f"[CarbonQuant Parallel Explorer] Scorecard updated (done={tasks_done_session}, "
                        f"rate={tasks_done_session/max(0.05,(time.time()-t_session_start)/60.0):.1f}/min): {brief}",
                        flush=True,
                    )
                    since_scorecard = 0
                except Exception as exc:
                    print(f"[CarbonQuant Parallel Explorer] Scorecard update warning: {exc}", flush=True)

            # Brief yield between waves so OS & API buffers breathe smoothly
            time.sleep(0.15)

    print("[CarbonQuant Parallel Explorer] Gracefully stopped.", flush=True)


if __name__ == "__main__":
    main()
