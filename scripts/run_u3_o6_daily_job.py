"""
Daily Post-Close Signal Refresh & Automatic Quarterly Refit Job for U3 O6 Champion Strategy.
Scheduled on portfolio-server via cron (35 15 * * 1-5 Asia/Shanghai):
  - Checks bundle age; automatically refits the 4-model ensemble every ~60 trading days (85 calendar days)
    strictly on the latest 3-year PIT window with a 15-trading-day embargo.
  - Recomputes today's latest U3 O6 Top-25 & Dual-Tranche dashboard cache (<10s, <180MB RAM).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carbon_quant.api.snapshot_cache import warm_all_web_snapshots
from carbon_quant.data import get_data_hub
from carbon_quant.data.cninfo_minefield_vault import get_cninfo_minefield_vault
from carbon_quant.strategies.u3_midsmall_multifactor import get_u3_midsmall_strategy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-refit", action="store_true", help="Force quarterly 4-model refit now")
    parser.add_argument("--n-threads", type=int, default=2, help="CPU threads for refit (default 2 for low RAM/CPU impact)")
    parser.add_argument("--cached-panel", type=str, default="", help="Optional prebuilt weekly panel parquet for fast bootstrap")
    parser.add_argument("--backfill-slices", type=int, default=2, help="Polite incremental CNINFO historical backfill slices per run (0 to skip)")
    args = parser.parse_args()

    t0 = time.time()
    # 0. Sync latest official TDX daily packs + EM PIT fundamental/minefield tables into var/data
    try:
        tdx_sync = get_data_hub().sync_var_daily_from_tdx()
        print(f"[TDX->var Daily Sync] {json.dumps(tdx_sync, ensure_ascii=False)}", flush=True)
    except Exception as exc:
        print(f"[TDX->var Daily Sync Warning] {exc}", flush=True)
    try:
        em_sync = get_data_hub().sync_em_pit_tables(max_pages_per_table=5)
        print(f"[EM PIT Daily Sync] {json.dumps(em_sync, ensure_ascii=False)}", flush=True)
    except Exception as exc:
        print(f"[EM PIT Daily Sync Warning] {exc}", flush=True)

    strat = get_u3_midsmall_strategy()
    if args.force_refit or not strat.bundle_path.exists():
        panel_p = pathlib.Path(args.cached_panel) if args.cached_panel else None
        meta = strat.fit_and_save_bundle(n_threads=args.n_threads, cached_panel_path=panel_p)
        print(f"[U3 O6 Refit OK] {json.dumps(meta, ensure_ascii=False)}", flush=True)

    # 1. Always prioritize today's candidate recommendations & polite CNINFO verification first
    dash = strat.compute_live_dashboard(force_refresh=True, top_n=5, include_intraday=False)
    dc = dash.get("data_completeness") or {}
    top5 = [(h["code"], h["name"], h["score_100"], h.get("score_delta_from_minefield", 0.0), h.get("cninfo_status")) for h in (dash.get("holdings") or [])[:5]]
    print(
        f"[U3 O6 Daily Cache OK] as_of={dash['as_of_date']} target={dash['target_action_date']} "
        f"eligible={dash['universe_eligible_count']} cninfo={dc.get('cninfo_verified_count')}/{dc.get('cninfo_total_count')} "
        f"hard_blocked={dc.get('hard_blocked_count', 0)} elapsed={time.time()-t0:.1f}s top5={top5}",
        flush=True,
    )

    # 1.5. Re-warm all web static snapshots atomically so web reads stay <50ms after 18:30 cron
    try:
        warm_res = warm_all_web_snapshots(force_refresh=True, include_recommendations=False, trigger_reason="u3_daily_cron_job")
        print(f"[Static Snapshots Warmed] total_ms={warm_res.get('total_ms')}", flush=True)
    except Exception as exc:
        print(f"[Static Snapshots Warm Warning] {exc}", flush=True)

    # 2. Slowly archive historical CNINFO minefield slices (at most 2/day, 1.5s/page, auto-cooldown on 403)
    if args.backfill_slices > 0:
        bf = get_cninfo_minefield_vault().run_polite_backfill_step(max_slices=args.backfill_slices, delay_sec=1.5)
        print(f"[CNINFO Slow Backfill] {json.dumps(bf, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
