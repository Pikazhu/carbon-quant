from __future__ import annotations

import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from carbon_quant.config import AppSettings, get_settings
from carbon_quant.data.adapters import (
    INDEX_TRACKING_ETFS,
    BaostockAdapter,
    CNIndexOfficialAdapter,
    CSIndexOfficialAdapter,
    ExchangeETFAdapter,
    SinaEastmoneyAdapter,
    TDXPackageAdapter,
    TencentAdapter,
    em_get,
    get_market_prefix,
    norm_ticker,
)
from carbon_quant.data.validator import DataCrossValidator, ValidationRecord

SHANGHAI_TZ = timezone(timedelta(hours=8))
CNI_INDEX_CODES = {"399006", "399673", "399001", "399330"}
# Documented global offshore passive ETF/tracker baseline (亿元 RMB equivalent) added to live onshore A-share ETFs
# for Hong Kong flagship indices tracked heavily in HK/global markets (e.g. 3033.HK, 2800.HK, 2828.HK).
HK_OFFSHORE_PASSIVE_AUM_YI: Dict[str, float] = {
    "HSTECH": 1250.0,  # Global HSTECH passive trackers ~$37.1B (~2680亿 RMB total = onshore ~1430亿 + offshore ~1250亿)
    "HSI": 1950.0,     # Tracker Fund 2800.HK (~1600亿HKD) + Hang Seng Index ETFs
    "HSCEI": 680.0,    # Hang Seng China Enterprises ETF 2828.HK + offshore trackers
}


class DataHub:
    """
    Local-First Multi-Source Data Warehouse & Cross-Validation Hub.
    - Reads local Parquet / SQLite cache first.
    - Pulls from primary/fallback adapters only on cache miss or explicit refresh.
    - Cross-validates suspicious or incomplete records across TDX, Tencent, Baostock, Sina,
      storing structured audit trails in SQLite `data_quality_audit`.
    """

    def __init__(self, settings: Optional[AppSettings] = None) -> None:
        self.settings = settings or get_settings()
        self.data_dir = self.settings.data_dir
        self.market_daily_dir = self.data_dir / "market_daily"
        self.klines_dir = self.data_dir / "klines"
        self.index_dir = self.data_dir / "index_snapshots"
        self.etf_dir = self.data_dir / "etf_aum"
        self.equity_dir = self.data_dir / "equity_structure"
        for d in (self.market_daily_dir, self.klines_dir, self.index_dir, self.etf_dir, self.equity_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Optional pre-existing raw data warehouse (/srv/quant/var/data or E:/quantroot/var/data)
        legacy_cfg = self.settings.raw.get("data", {}).get("legacy_var_data_dir")
        cand_dirs = [Path(legacy_cfg)] if legacy_cfg else []
        cand_dirs.extend([Path("/srv/quant/var/data"), Path("E:/quantroot/var/data")])
        self.legacy_var_dir = next((p for p in cand_dirs if p and p.exists()), Path(legacy_cfg) if legacy_cfg else None)
        self._legacy_shares_cache: Optional[pd.DataFrame] = None
        self._legacy_im_cache: Optional[pd.DataFrame] = None
        self._legacy_im_mode: str = ""
        self._legacy_basic_cache: Optional[pd.DataFrame] = None
        self._legacy_profit_map: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None
        self._em_top10_float_cache: Optional[pd.DataFrame] = None
        self._legacy_tcal_days: Optional[List[str]] = None
        self._legacy_tcal_all_dates: Optional[set[str]] = None
        self._local_tcal_cache: Optional[Tuple[float, set[str], set[str]]] = None
        self._cal_unavailable_months: set[Tuple[int, int]] = set()

        self.db_path = self.settings.db_path
        self._db_lock = threading.RLock()
        self._quote_mem_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._official_flow_ledger_cache: Dict[Tuple[str, str, int], Tuple[float, Dict[str, Any]]] = {}
        self._weight_fetch_fail_until: Dict[str, float] = {}
        self.validator = DataCrossValidator(
            price_tol_pct=float(self.settings.raw.get("data", {}).get("cross_validate_price_tol_pct", 0.35)),
            vol_tol_pct=float(self.settings.raw.get("data", {}).get("cross_validate_volume_tol_pct", 3.0)),
        )
        self._init_sqlite_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_sqlite_schema(self) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS data_quality_audit (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        trade_date TEXT NOT NULL,
                        check_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        primary_source TEXT,
                        secondary_sources TEXT,
                        max_price_diff_pct REAL,
                        max_vol_diff_pct REAL,
                        reconciled_close REAL,
                        reason TEXT,
                        details_json TEXT,
                        checked_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_dqa_sym_date ON data_quality_audit(symbol, trade_date);
                    CREATE INDEX IF NOT EXISTS idx_dqa_status ON data_quality_audit(status);

                    CREATE TABLE IF NOT EXISTS index_announcements (
                        notice_id TEXT PRIMARY KEY,
                        publish_date TEXT NOT NULL,
                        title TEXT NOT NULL,
                        theme TEXT,
                        content TEXT,
                        fetched_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS official_rebalance_events (
                        cycle_id TEXT NOT NULL,
                        index_code TEXT NOT NULL,
                        action TEXT NOT NULL,
                        code TEXT NOT NULL,
                        name TEXT NOT NULL,
                        rank_num INTEGER,
                        announce_date TEXT NOT NULL,
                        effective_date TEXT NOT NULL,
                        notice_id TEXT DEFAULT '',
                        source TEXT DEFAULT 'csindex_official_pdf',
                        fetched_at TEXT NOT NULL,
                        PRIMARY KEY (cycle_id, index_code, action, code)
                    );
                    CREATE INDEX IF NOT EXISTS idx_ore_cycle_idx ON official_rebalance_events(cycle_id, index_code, action);

                    CREATE TABLE IF NOT EXISTS backtest_runs (
                        run_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        strategy_id TEXT NOT NULL,
                        params_json TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        verdict_json TEXT NOT NULL,
                        equity_curve_json TEXT NOT NULL,
                        cycle_breakdown_json TEXT,
                        trades_json TEXT,
                        deep_research_json TEXT,
                        promoted_to_multifactor INTEGER DEFAULT 0
                    );

                    CREATE TABLE IF NOT EXISTS explorer_tasks (
                        task_id TEXT PRIMARY KEY,
                        priority INTEGER NOT NULL,
                        stage TEXT NOT NULL,
                        hypothesis_family TEXT NOT NULL,
                        status TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        result_json TEXT,
                        score REAL,
                        created_at TEXT NOT NULL,
                        started_at TEXT,
                        completed_at TEXT
                    );

                    CREATE TABLE IF NOT EXISTS model_weights (
                        version_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        source TEXT NOT NULL,
                        is_active INTEGER DEFAULT 1,
                        strategy_weights_json TEXT NOT NULL,
                        factor_weights_json TEXT NOT NULL,
                        oos_metrics_json TEXT
                    );

                    CREATE TABLE IF NOT EXISTS watchlist_positions (
                        position_id TEXT PRIMARY KEY,
                        code TEXT NOT NULL,
                        name TEXT,
                        strategy_id TEXT NOT NULL,
                        event_type TEXT,
                        entry_date TEXT NOT NULL,
                        entry_price REAL NOT NULL,
                        target_exit_date TEXT,
                        expected_peak_window TEXT,
                        stop_loss_pct REAL DEFAULT -0.07,
                        take_profit_pct REAL DEFAULT 0.14,
                        quant_score REAL,
                        inclusion_prob REAL,
                        status TEXT DEFAULT 'ACTIVE',
                        notes_json TEXT,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS llm_tasks (
                        task_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        profile_name TEXT NOT NULL,
                        model_used TEXT NOT NULL,
                        prompt_preview TEXT,
                        response_json TEXT,
                        latency_ms REAL,
                        status TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS autopilot_pending_orders (
                        action_date TEXT NOT NULL,
                        track_id TEXT NOT NULL DEFAULT 'master',
                        sheet_json TEXT NOT NULL,
                        frozen_at TEXT NOT NULL,
                        PRIMARY KEY (action_date, track_id)
                    );

                    CREATE TABLE IF NOT EXISTS explorer_campaigns (
                        campaign_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        current_stage INTEGER NOT NULL,
                        total_stages INTEGER NOT NULL,
                        stage_label TEXT NOT NULL,
                        status TEXT NOT NULL,
                        total_tasks INTEGER NOT NULL,
                        completed_tasks INTEGER NOT NULL,
                        started_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        summary TEXT
                    );

                    CREATE TABLE IF NOT EXISTS strategy_scores (
                        strategy_id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        scientific_score REAL NOT NULL,
                        recommended_weight REAL NOT NULL,
                        best_params_json TEXT NOT NULL,
                        oos_metrics_json TEXT NOT NULL,
                        empirical_expected_ret_pct REAL NOT NULL,
                        empirical_excess_ret_pct REAL NOT NULL,
                        empirical_win_rate_pct REAL NOT NULL,
                        empirical_worst_period_pct REAL NOT NULL,
                        empirical_hold_days REAL NOT NULL,
                        t_stat REAL NOT NULL,
                        dsr_prob REAL NOT NULL,
                        sample_size INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS recommendation_cache (
                        cache_key TEXT PRIMARY KEY,
                        selection_mode TEXT NOT NULL,
                        indices_key TEXT NOT NULL,
                        enable_companion INTEGER NOT NULL,
                        top_k INTEGER NOT NULL,
                        weights_version_id TEXT NOT NULL,
                        trigger_reason TEXT NOT NULL,
                        market_session TEXT NOT NULL,
                        compute_ms REAL NOT NULL,
                        payload_json TEXT NOT NULL,
                        generated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS fund_crowding_cache (
                        code TEXT NOT NULL,
                        report_date TEXT NOT NULL,
                        active_fund_float_pct REAL NOT NULL,
                        passive_etf_float_pct REAL NOT NULL,
                        total_fund_float_pct REAL NOT NULL,
                        active_fund_count INTEGER NOT NULL,
                        total_fund_count INTEGER NOT NULL,
                        fund_cr3_pct REAL,
                        fund_hhi REAL,
                        top1_company_name TEXT,
                        top1_company_float_pct REAL,
                        top1_company_share_pct REAL,
                        heavy_fund_count INTEGER,
                        max_netasset_ratio REAL,
                        fetched_at TEXT NOT NULL,
                        PRIMARY KEY (code, report_date)
                    );

                    CREATE TABLE IF NOT EXISTS portfolio_positions (
                        code TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        market TEXT NOT NULL,           -- 'A_SHARE' | 'HK_CONNECT'
                        weight_pct REAL NOT NULL,       -- % of total single-account capital
                        entry_date TEXT NOT NULL,
                        entry_price REAL DEFAULT 0.0,
                        strategy_id TEXT NOT NULL,
                        event_type TEXT DEFAULT '',
                        planned_exit_date TEXT DEFAULT '',
                        stage_tag TEXT DEFAULT '',
                        notes TEXT DEFAULT '',
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS portfolio_cash_locks (
                        lock_id TEXT PRIMARY KEY,
                        source_code TEXT NOT NULL,
                        source_name TEXT NOT NULL,
                        market TEXT NOT NULL,           -- 'HK_CONNECT'
                        amount_pct REAL NOT NULL,       -- % of account locked in HK T+2 settlement
                        sell_date TEXT NOT NULL,
                        ashare_unlock_date TEXT NOT NULL, -- T+2 trading day when cash can buy A-shares
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS autopilot_trades (
                        trade_id TEXT PRIMARY KEY,
                        trade_date TEXT NOT NULL,
                        action TEXT NOT NULL,           -- 'BUY' | 'SELL'
                        code TEXT NOT NULL,
                        name TEXT NOT NULL,
                        market TEXT NOT NULL,           -- 'A_SHARE' | 'HK_CONNECT'
                        weight_pct REAL NOT NULL,
                        exec_price REAL NOT NULL,
                        fee_bps REAL NOT NULL,
                        realized_pnl_pct REAL,          -- Trade PnL % on SELL (null on BUY)
                        regime_code TEXT DEFAULT '',
                        reason TEXT DEFAULT '',
                        ashare_unlock_date TEXT DEFAULT '',
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_ap_trades_date ON autopilot_trades(trade_date DESC);

                    CREATE TABLE IF NOT EXISTS autopilot_nav_daily (
                        trade_date TEXT PRIMARY KEY,
                        nav REAL NOT NULL,
                        hs300_nav REAL NOT NULL,
                        excess_nav REAL NOT NULL,
                        daily_ret_pct REAL NOT NULL,
                        hs300_ret_pct REAL NOT NULL,
                        invested_pct REAL NOT NULL,
                        ashare_cash_pct REAL NOT NULL,
                        hk_t2_locked_cash_pct REAL NOT NULL,
                        hs300_close REAL NOT NULL,
                        sh_index_nav REAL DEFAULT 1.0,
                        sh_index_ret_pct REAL DEFAULT 0.0,
                        sh_index_close REAL DEFAULT 0.0,
                        excess_sh_nav REAL DEFAULT 1.0,
                        trades_count INTEGER DEFAULT 0,
                        positions_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS strategy_track_positions (
                        track_id TEXT NOT NULL,
                        code TEXT NOT NULL,
                        name TEXT NOT NULL,
                        market TEXT NOT NULL,
                        weight_pct REAL NOT NULL,
                        entry_date TEXT NOT NULL,
                        entry_price REAL DEFAULT 0.0,
                        strategy_id TEXT NOT NULL,
                        event_type TEXT DEFAULT '',
                        planned_exit_date TEXT DEFAULT '',
                        stage_tag TEXT DEFAULT '',
                        notes TEXT DEFAULT '',
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (track_id, code)
                    );

                    CREATE TABLE IF NOT EXISTS strategy_track_trades (
                        trade_id TEXT PRIMARY KEY,
                        track_id TEXT NOT NULL,
                        trade_date TEXT NOT NULL,
                        action TEXT NOT NULL,
                        code TEXT NOT NULL,
                        name TEXT NOT NULL,
                        market TEXT NOT NULL,
                        weight_pct REAL NOT NULL,
                        exec_price REAL NOT NULL,
                        fee_bps REAL NOT NULL,
                        realized_pnl_pct REAL,
                        regime_code TEXT DEFAULT '',
                        reason TEXT DEFAULT '',
                        ashare_unlock_date TEXT DEFAULT '',
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_st_trades_track_date ON strategy_track_trades(track_id, trade_date DESC);

                    CREATE TABLE IF NOT EXISTS strategy_track_nav_daily (
                        track_id TEXT NOT NULL,
                        trade_date TEXT NOT NULL,
                        nav REAL NOT NULL,
                        hs300_nav REAL NOT NULL,
                        excess_nav REAL NOT NULL,
                        daily_ret_pct REAL NOT NULL,
                        hs300_ret_pct REAL NOT NULL,
                        invested_pct REAL NOT NULL,
                        ashare_cash_pct REAL NOT NULL,
                        hk_t2_locked_cash_pct REAL NOT NULL,
                        hs300_close REAL NOT NULL,
                        sh_index_nav REAL DEFAULT 1.0,
                        sh_index_ret_pct REAL DEFAULT 0.0,
                        sh_index_close REAL DEFAULT 0.0,
                        excess_sh_nav REAL DEFAULT 1.0,
                        csi1000_nav REAL DEFAULT 1.0,
                        csi1000_ret_pct REAL DEFAULT 0.0,
                        csi1000_close REAL DEFAULT 0.0,
                        excess_1000_nav REAL DEFAULT 1.0,
                        trades_count INTEGER DEFAULT 0,
                        positions_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (track_id, trade_date)
                    );

                    CREATE TABLE IF NOT EXISTS stock_score_history (
                        strategy_group TEXT NOT NULL,
                        code TEXT NOT NULL,
                        name TEXT NOT NULL,
                        snap_time_bj TEXT NOT NULL,
                        snap_date TEXT NOT NULL,
                        score_100 REAL NOT NULL,
                        expected_excess_pct REAL DEFAULT 0.0,
                        price REAL DEFAULT 0.0,
                        rank_pos INTEGER DEFAULT 999,
                        reason_brief TEXT DEFAULT '',
                        PRIMARY KEY (strategy_group, code, snap_time_bj)
                    );
                    CREATE INDEX IF NOT EXISTS idx_ssh_grp_code_time ON stock_score_history(strategy_group, code, snap_time_bj DESC);
                    """
                )
                # Idempotent column migration for existing SQLite databases
                existing_fc_cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(fund_crowding_cache)").fetchall()
                }
                for col_name, col_def in (
                    ("fund_cr3_pct", "REAL"),
                    ("fund_hhi", "REAL"),
                    ("top1_company_name", "TEXT"),
                    ("top1_company_float_pct", "REAL"),
                    ("top1_company_share_pct", "REAL"),
                    ("heavy_fund_count", "INTEGER"),
                    ("max_netasset_ratio", "REAL"),
                ):
                    if col_name not in existing_fc_cols:
                        conn.execute(f"ALTER TABLE fund_crowding_cache ADD COLUMN {col_name} {col_def}")
                existing_nav_cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(autopilot_nav_daily)").fetchall()
                }
                for col_name, col_def in (
                    ("sh_index_nav", "REAL DEFAULT 1.0"),
                    ("sh_index_ret_pct", "REAL DEFAULT 0.0"),
                    ("sh_index_close", "REAL DEFAULT 0.0"),
                    ("excess_sh_nav", "REAL DEFAULT 1.0"),
                ):
                    if col_name not in existing_nav_cols:
                        conn.execute(f"ALTER TABLE autopilot_nav_daily ADD COLUMN {col_name} {col_def}")
                conn.commit()
            finally:
                conn.close()

    # ── Audit Recording ──────────────────────────────────────────────────────
    def record_validation(self, rec: ValidationRecord) -> None:
        d = rec.to_dict()
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO data_quality_audit (
                        symbol, trade_date, check_type, status, primary_source,
                        secondary_sources, max_price_diff_pct, max_vol_diff_pct,
                        reconciled_close, reason, details_json, checked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d["symbol"],
                        d["trade_date"],
                        d["check_type"],
                        d["status"],
                        d["primary_source"],
                        d["secondary_sources"],
                        d["max_price_diff_pct"],
                        d["max_vol_diff_pct"],
                        d["reconciled_close"],
                        d["reason"],
                        d["details_json"],
                        d["checked_at"],
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def list_quality_audits(self, status_filter: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            if status_filter:
                rows = conn.execute(
                    "SELECT * FROM data_quality_audit WHERE status=? ORDER BY id DESC LIMIT ?",
                    (status_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM data_quality_audit ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ── 1. Trading Calendar (Local-First) ────────────────────────────────────
    def has_var_warehouse(self) -> bool:
        return bool(
            self.legacy_var_dir
            and (self.legacy_var_dir / "daily").exists()
            and (self.legacy_var_dir / "shares.parquet").exists()
            and (
                (self.legacy_var_dir / "index_members.parquet").exists()
                or (self.legacy_var_dir / "index_cons.parquet").exists()
            )
        )

    def get_var_index_members_pit(self, index_code: str, query_date: str) -> set[str]:
        """Exact point-in-time index members from `index_members.parquet` or `index_cons.parquet` (6-digit codes)."""
        if not self.has_var_warehouse() or self.legacy_var_dir is None:
            return set()
        if self._legacy_im_cache is None:
            im_p = self.legacy_var_dir / "index_members.parquet"
            ic_p = self.legacy_var_dir / "index_cons.parquet"
            if im_p.exists():
                im = pd.read_parquet(im_p)
                im["code6"] = im["code"].astype(str).str.slice(0, 6)
                im["s_str"] = pd.to_datetime(im["start"], errors="coerce").dt.strftime("%Y-%m-%d")
                im["e_str"] = pd.to_datetime(im["end"], errors="coerce").dt.strftime("%Y-%m-%d")
                self._legacy_im_cache = im
                self._legacy_im_mode = "intervals"
            elif ic_p.exists():
                ic = pd.read_parquet(ic_p)
                ic["code6"] = ic["code"].astype(str).str.slice(0, 6)
                ic["d_str"] = pd.to_datetime(ic["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                self._legacy_im_cache = ic
                self._legacy_im_mode = "snapshots"
            else:
                return set()
        im = self._legacy_im_cache
        dt = query_date[:10]
        idx_norm = norm_ticker(index_code)
        if self._legacy_im_mode == "snapshots":
            sub_idx = im[im["index"].astype(str) == idx_norm]
            sub_d = sub_idx[sub_idx["d_str"] <= dt]
            if sub_d.empty:
                return set()
            latest_snap_d = str(sub_d["d_str"].max())
            return set(sub_d[sub_d["d_str"] == latest_snap_d]["code6"].tolist())
        sub = im[(im["index"] == idx_norm) & (im["s_str"] <= dt) & (im["e_str"].isna() | (im["e_str"] > dt))]
        return set(sub["code6"].tolist())

    def get_var_stock_basic(self) -> pd.DataFrame:
        if not self.legacy_var_dir or not (self.legacy_var_dir / "stock_basic.parquet").exists():
            return pd.DataFrame()
        if self._legacy_basic_cache is None:
            df = pd.read_parquet(self.legacy_var_dir / "stock_basic.parquet")
            df["code6"] = df["code"].astype(str).str.slice(0, 6)
            df["ipo_str"] = pd.to_datetime(df["ipo_date"], errors="coerce").dt.strftime("%Y-%m-%d")
            df["out_str"] = pd.to_datetime(df["out_date"], errors="coerce").dt.strftime("%Y-%m-%d")
            self._legacy_basic_cache = df
        return self._legacy_basic_cache

    def get_var_profit_pit_map(self) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self._legacy_profit_map is not None:
            return self._legacy_profit_map
        if not self.legacy_var_dir or not (self.legacy_var_dir / "profit.parquet").exists():
            self._legacy_profit_map = {}
            return self._legacy_profit_map
        pr = pd.read_parquet(self.legacy_var_dir / "profit.parquet")
        pr["code6"] = pr["code"].astype(str).str.slice(0, 6)
        not_dt = pd.to_datetime(pr["notice_date"], errors="coerce")
        rep_dt = pd.to_datetime(pr["report_date"], errors="coerce")
        upd_dt = pd.to_datetime(pr["update_date"], errors="coerce") if "update_date" in pr.columns else pd.Series(pd.NaT, index=pr.index)
        # Only use update_date fallback when within statutory reporting lag (<=140d), never year-later restatement!
        safe_upd = upd_dt.where((upd_dt - rep_dt).dt.days <= 140)
        eff_not = not_dt.fillna(safe_upd).fillna(rep_dt + pd.Timedelta(days=120))
        pr["not_str"] = eff_not.dt.strftime("%Y-%m-%d")
        pr["rep_str"] = rep_dt.dt.strftime("%Y-%m-%d")
        pr = pr.dropna(subset=["not_str", "rep_str"]).sort_values(["code6", "not_str", "rep_str"])
        self._legacy_profit_map = {
            str(c): (g["not_str"].values, g["rep_str"].values, g["net_profit"].values.astype(float))
            for c, g in pr.groupby("code6", sort=False)
        }
        return self._legacy_profit_map

    def is_profitable_pit(self, code6: str, cutoff_date: str, require_annual: bool = True) -> bool:
        """Strictly point-in-time profitability check (`notice_date < cutoff_date` so after-hours filings don't leak)."""
        pmap = self.get_var_profit_pit_map()
        c6 = norm_ticker(code6)
        tup = pmap.get(c6)
        if tup is None:
            return c6.startswith(("688", "689"))
        nots, reps, nps = tup
        idx = int(np.searchsorted(nots, cutoff_date[:10], side="left"))
        if idx == 0:
            return c6.startswith(("688", "689"))
        sub_r, sub_np = reps[:idx], nps[:idx]
        lat_ok = bool(np.isfinite(sub_np[-1]) and sub_np[-1] > 0)
        if not require_annual:
            return lat_ok
        ann_mask = np.array([str(r).endswith("-12-31") for r in sub_r])
        ann_ok = bool(np.isfinite(sub_np[ann_mask][-1]) and sub_np[ann_mask][-1] > 0) if ann_mask.any() else lat_ok
        return lat_ok and ann_ok

    def upsert_strategy_score(self, payload: Dict[str, Any]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO strategy_scores (
                        strategy_id, display_name, scientific_score, recommended_weight,
                        best_params_json, oos_metrics_json,
                        empirical_expected_ret_pct, empirical_excess_ret_pct,
                        empirical_win_rate_pct, empirical_worst_period_pct,
                        empirical_hold_days, t_stat, dsr_prob, sample_size, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(strategy_id) DO UPDATE SET
                        display_name=excluded.display_name,
                        scientific_score=excluded.scientific_score,
                        recommended_weight=excluded.recommended_weight,
                        best_params_json=excluded.best_params_json,
                        oos_metrics_json=excluded.oos_metrics_json,
                        empirical_expected_ret_pct=excluded.empirical_expected_ret_pct,
                        empirical_excess_ret_pct=excluded.empirical_excess_ret_pct,
                        empirical_win_rate_pct=excluded.empirical_win_rate_pct,
                        empirical_worst_period_pct=excluded.empirical_worst_period_pct,
                        empirical_hold_days=excluded.empirical_hold_days,
                        t_stat=excluded.t_stat,
                        dsr_prob=excluded.dsr_prob,
                        sample_size=excluded.sample_size,
                        status=excluded.status,
                        updated_at=excluded.updated_at
                    """,
                    (
                        str(payload["strategy_id"]),
                        str(payload.get("display_name", payload["strategy_id"])),
                        float(payload.get("scientific_score", 50.0)),
                        float(payload.get("recommended_weight", 0.10)),
                        json.dumps(payload.get("best_params") or {}, ensure_ascii=False),
                        json.dumps(payload.get("oos_metrics") or {}, ensure_ascii=False),
                        float(payload.get("empirical_expected_ret_pct", 0.0)),
                        float(payload.get("empirical_excess_ret_pct", 0.0)),
                        float(payload.get("empirical_win_rate_pct", 50.0)),
                        float(payload.get("empirical_worst_period_pct", -5.0)),
                        float(payload.get("empirical_hold_days", 10.0)),
                        float(payload.get("t_stat", 0.0)),
                        float(payload.get("dsr_prob", 0.5)),
                        int(payload.get("sample_size", 0)),
                        str(payload.get("status", "VALIDATED")),
                        now_iso,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def list_strategy_scores(self) -> Dict[str, Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM strategy_scores ORDER BY scientific_score DESC").fetchall()
            out: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                d = dict(r)
                d["best_params"] = json.loads(d.pop("best_params_json") or "{}")
                d["oos_metrics"] = json.loads(d.pop("oos_metrics_json") or "{}")
                out[d["strategy_id"]] = d
            return out
        finally:
            conn.close()

    def _load_calendar_coverage(self, start_date: str, end_date: str) -> Tuple[set[str], set[str]]:
        """
        Returns (known_dates_set, open_dates_set) covering `[start_date, end_date]` from local-first
        SSE/SZSE official holiday calendars (`trade_cal.parquet` or `trading_calendar.parquet`).
        Separates known closed holidays (`in known_dates_set and not in open_dates_set`) from
        unpublished far-future dates (`not in known_dates_set`).
        """
        s_iso, e_iso = start_date[:10], end_date[:10]
        if self.legacy_var_dir and (self.legacy_var_dir / "trade_cal.parquet").exists():
            if self._legacy_tcal_days is None or self._legacy_tcal_all_dates is None:
                tc = pd.read_parquet(self.legacy_var_dir / "trade_cal.parquet")
                d_ser = pd.to_datetime(tc["date"]).dt.strftime("%Y-%m-%d")
                self._legacy_tcal_all_dates = set(d_ser.tolist())
                self._legacy_tcal_days = sorted(d_ser[tc["is_open"] == 1].tolist())
            if (
                self._legacy_tcal_days
                and self._legacy_tcal_all_dates
                and s_iso >= min(self._legacy_tcal_all_dates)
                and e_iso <= max(self._legacy_tcal_all_dates)
            ):
                return self._legacy_tcal_all_dates, set(self._legacy_tcal_days)

        cal_file = self.data_dir / "trading_calendar.parquet"
        d0 = datetime.strptime(s_iso, "%Y-%m-%d").date()
        d1 = datetime.strptime(e_iso, "%Y-%m-%d").date()
        need_months = set()
        cur = date(d0.year, d0.month, 1)
        while cur <= d1:
            need_months.add((cur.year, cur.month))
            cur = date(cur.year + 1, 1, 1) if cur.month == 12 else date(cur.year, cur.month + 1, 1)

        mtime = cal_file.stat().st_mtime if cal_file.exists() else 0.0
        if self._local_tcal_cache is not None and self._local_tcal_cache[0] == mtime:
            known_set, open_set = self._local_tcal_cache[1], self._local_tcal_cache[2]
            have_months = {(int(s[:4]), int(s[5:7])) for s in known_set} | self._cal_unavailable_months
            if need_months.issubset(have_months):
                return known_set, open_set

        cached = pd.read_parquet(cal_file) if cal_file.exists() else pd.DataFrame(columns=["date", "is_open"])
        have_months = set(self._cal_unavailable_months)
        if not cached.empty:
            for s in cached["date"].astype(str):
                have_months.add((int(s[:4]), int(s[5:7])))

        missing = sorted(need_months - have_months)
        if missing:
            new_frames = [cached] if not cached.empty else []
            fetched_any = False
            for y, m in missing:
                try:
                    fetched = ExchangeETFAdapter.fetch_trading_calendar(y, m)
                    if not fetched.empty:
                        new_frames.append(fetched)
                        fetched_any = True
                    else:
                        self._cal_unavailable_months.add((y, m))
                except Exception:
                    self._cal_unavailable_months.add((y, m))
            if fetched_any and new_frames:
                cached = pd.concat(new_frames, ignore_index=True).drop_duplicates(subset=["date"]).sort_values("date")
                cached.to_parquet(cal_file, index=False)
                mtime = cal_file.stat().st_mtime

        if cached.empty:
            return set(), set()
        known_set = set(cached["date"].astype(str).tolist())
        open_set = set(cached[cached["is_open"].astype(bool)]["date"].astype(str).tolist())
        self._local_tcal_cache = (mtime, known_set, open_set)
        return known_set, open_set

    def get_trading_days(self, start_date: str, end_date: str) -> List[str]:
        s_iso, e_iso = start_date[:10], end_date[:10]
        if s_iso > e_iso:
            return []
        known_set, open_set = self._load_calendar_coverage(s_iso, e_iso)
        if known_set:
            out = sorted(d for d in open_set if s_iso <= d <= e_iso)
            # If the tail of [s_iso, e_iso] extends past published official calendar (e.g. next year),
            # append weekday approximations ONLY for unpublished dates not in known_set.
            max_known = max(known_set)
            if e_iso > max_known:
                d_cur = max(date.fromisoformat(s_iso), date.fromisoformat(max_known) + timedelta(days=1))
                d_end = date.fromisoformat(e_iso)
                while d_cur <= d_end:
                    if d_cur.weekday() < 5:
                        out.append(d_cur.isoformat())
                    d_cur += timedelta(days=1)
                out = sorted(set(out))
            return out
        # Pure offline fallback when no calendar parquet exists at all
        out_fb: List[str] = []
        d_cur = date.fromisoformat(s_iso)
        d_end = date.fromisoformat(e_iso)
        while d_cur <= d_end:
            if d_cur.weekday() < 5:
                out_fb.append(d_cur.isoformat())
            d_cur += timedelta(days=1)
        return out_fb

    def is_trading_day(self, d_str: str) -> bool:
        iso = d_str[:10]
        known_set, open_set = self._load_calendar_coverage(iso, iso)
        if iso in known_set:
            return iso in open_set
        return date.fromisoformat(iso).weekday() < 5

    def get_next_trading_day(self, d_str: str, include_self: bool = False) -> str:
        d0 = date.fromisoformat(d_str[:10])
        start_d = d0 if include_self else (d0 + timedelta(days=1))
        end_d = start_d + timedelta(days=30)
        tdays = self.get_trading_days(start_d.isoformat(), end_d.isoformat())
        if tdays:
            return tdays[0]
        cur = start_d
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        return cur.isoformat()

    def get_prev_trading_day(self, d_str: str, include_self: bool = False) -> str:
        d0 = date.fromisoformat(d_str[:10])
        end_d = d0 if include_self else (d0 - timedelta(days=1))
        start_d = end_d - timedelta(days=30)
        tdays = self.get_trading_days(start_d.isoformat(), end_d.isoformat())
        if tdays:
            return tdays[-1]
        cur = end_d
        while cur.weekday() >= 5:
            cur -= timedelta(days=1)
        return cur.isoformat()

    def shift_trading_days(self, d_str: str, offset: int) -> str:
        """
        Shifts `d_str` by `offset` A-share trading days using the official trading calendar.
        If `d_str` itself is non-trading, anchors to prev trading day when offset <= 0,
        or next trading day when offset > 0.
        """
        iso = d_str[:10]
        if offset == 0:
            return self.get_prev_trading_day(iso, include_self=True)
        d0 = date.fromisoformat(iso)
        span = max(35, abs(offset) * 3 + 20)
        if offset > 0:
            tdays = self.get_trading_days((d0 + timedelta(days=1)).isoformat(), (d0 + timedelta(days=span)).isoformat())
            return tdays[offset - 1] if len(tdays) >= offset else (d0 + timedelta(days=offset)).isoformat()
        tdays = self.get_trading_days((d0 - timedelta(days=span)).isoformat(), (d0 - timedelta(days=1)).isoformat())
        idx = len(tdays) + offset
        return tdays[idx] if 0 <= idx < len(tdays) else (d0 + timedelta(days=offset)).isoformat()

    def count_trading_days_between(self, start_d: str, end_d: str) -> int:
        """Signed count of trading sessions from `start_d` (exclusive) to `end_d` (inclusive)."""
        s0, e0 = start_d[:10], end_d[:10]
        if s0 == e0:
            return 0
        if s0 < e0:
            nxt = (date.fromisoformat(s0) + timedelta(days=1)).isoformat()
            return len(self.get_trading_days(nxt, e0))
        nxt = (date.fromisoformat(e0) + timedelta(days=1)).isoformat()
        return -len(self.get_trading_days(nxt, s0))

    def resolve_action_trading_context(
        self,
        now_utc: Optional[datetime] = None,
        post_close_hhmm: int = 1500,
    ) -> Dict[str, Any]:
        """
        Single source of truth for Asia/Shanghai A-share market session & actionable trading day:
          - Trading day before 15:00 BJ -> Action target is TODAY (`is_next_trading_day_preview=False`).
          - Trading day at/after 15:00 BJ -> Market closed; rolls over to NEXT trading day (`POST_CLOSE_NEXT_DAY`),
            automatically skipping weekends AND China statutory holidays!
          - Weekend or China statutory holiday -> Market closed all day; rolls over to NEXT trading day
            (`WEEKEND_NEXT_DAY` or `HOLIDAY_NEXT_DAY`) with skipped-days details!
        """
        dt_bj = (now_utc or datetime.now(timezone.utc)).astimezone(SHANGHAI_TZ)
        cal_d = dt_bj.date()
        cal_iso = cal_d.isoformat()
        weekdays_cn = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
        cal_wk = weekdays_cn[cal_d.weekday()]
        hhmm = dt_bj.hour * 100 + dt_bj.minute
        is_open_today = self.is_trading_day(cal_iso)

        if not is_open_today:
            session = "WEEKEND_OFF" if cal_d.weekday() >= 5 else "HOLIDAY_OFF"
        elif hhmm < 915:
            session = "PRE_MARKET_EARLY"
        elif hhmm < 930:
            session = "PRE_OPEN"
        elif hhmm <= 1130:
            session = "TRADING_AM"
        elif hhmm < 1300:
            session = "LUNCH_BREAK"
        elif hhmm < post_close_hhmm:
            session = "TRADING_PM"
        elif hhmm <= 1830:
            session = "POST_CLOSE"
        else:
            session = "AFTER_HOURS"

        if is_open_today and hhmm < post_close_hhmm:
            target_iso = cal_iso
            is_next_preview = False
            target_mode = "TODAY_ACTIVE"
            last_done_iso = self.get_prev_trading_day(cal_iso, include_self=False)
            sess_cn_map = {
                "PRE_MARKET_EARLY": "盘前待开盘",
                "PRE_OPEN": "集合竞价中",
                "TRADING_AM": "早盘交易中",
                "LUNCH_BREAK": "午间休市",
                "TRADING_PM": "午盘交易中",
            }
            status_label = f"今日交易日 · {sess_cn_map.get(session, '交易时段')}"
            scope_label = "今日"
        else:
            target_iso = self.get_next_trading_day(cal_iso, include_self=False)
            is_next_preview = True
            if is_open_today:
                target_mode = "POST_CLOSE_NEXT_DAY"
                last_done_iso = cal_iso
                status_label = "今日已收盘 · 自动切换下个交易日"
            elif cal_d.weekday() >= 5:
                target_mode = "WEEKEND_NEXT_DAY"
                last_done_iso = self.get_prev_trading_day(cal_iso, include_self=False)
                status_label = f"周末休市 ({cal_wk}) · 提前展示下个交易日"
            else:
                target_mode = "HOLIDAY_NEXT_DAY"
                last_done_iso = self.get_prev_trading_day(cal_iso, include_self=False)
                status_label = f"法定节假日休市 ({cal_wk}) · 提前展示下个交易日"
            scope_label = "下个交易日"

        target_d = date.fromisoformat(target_iso)
        target_wk = weekdays_cn[target_d.weekday()]
        cal_days_to_open = (target_d - cal_d).days
        skipped_days: List[str] = []
        if is_next_preview and cal_days_to_open > 1:
            start_skip = cal_d if not is_open_today else (cal_d + timedelta(days=1))
            cur_skip = start_skip
            while cur_skip < target_d:
                skipped_days.append(cur_skip.isoformat())
                cur_skip += timedelta(days=1)

        if not is_next_preview:
            reopen_hint = f"当前为 {cal_iso} ({cal_wk}) {dt_bj.strftime('%H:%M')} 北京时间，收盘(15:00)后将自动切换为下个交易日操作指令"
        elif skipped_days:
            reopen_hint = (
                f"当前时间 {dt_bj.strftime('%Y-%m-%d %H:%M')} ({cal_wk})；期间休市 {len(skipped_days)} 天"
                f"（{skipped_days[0][5:]}~{skipped_days[-1][5:]}），将于 {target_iso} ({target_wk}) 09:30 开盘"
            )
        else:
            reopen_hint = (
                f"当前时间 {dt_bj.strftime('%Y-%m-%d %H:%M')} ({cal_wk})，A股已收盘；"
                f"以下指令面向下个交易日 {target_iso} ({target_wk}) 09:30 开盘执行"
            )

        return {
            "now_bj": dt_bj.strftime("%Y-%m-%d %H:%M:%S"),
            "calendar_date": cal_iso,
            "calendar_weekday_cn": cal_wk,
            "is_today_trading_day": is_open_today,
            "market_session": session,
            "target_action_date": target_iso,
            "target_weekday_cn": target_wk,
            "target_mode": target_mode,
            "is_next_trading_day_preview": is_next_preview,
            "action_scope_label": scope_label,
            "status_label": status_label,
            "reopen_hint": reopen_hint,
            "last_completed_trading_day": last_done_iso,
            "calendar_days_until_open": cal_days_to_open,
            "non_trading_days_skipped": skipped_days,
            "non_trading_days_skipped_count": len(skipped_days),
        }

    @staticmethod
    def compute_intraday_volume_scale(now_utc: Optional[datetime] = None) -> float:
        """
        Returns the A-share intraday full-day volume/turnover projection multiplier (`240 / elapsed_trading_min`):
          - 09:30 -> clamped 30m -> 8.0x (safe upper clamp 6.0x)
          - 10:30 -> 60m -> 4.0x
          - 11:30-13:00 -> 120m -> 2.0x
          - 14:30 -> 210m -> 1.14x
          - >=15:00 -> 240m -> 1.0x
        """
        dt_bj = (now_utc or datetime.now(timezone.utc)).astimezone(SHANGHAI_TZ)
        mins = dt_bj.hour * 60 + dt_bj.minute
        if mins <= 9 * 60 + 30:
            elapsed = 40.0
        elif mins <= 11 * 60 + 30:
            elapsed = max(40.0, float(mins - (9 * 60 + 30)))
        elif mins < 13 * 60:
            elapsed = 120.0
        elif mins < 15 * 60:
            elapsed = 120.0 + float(mins - 13 * 60)
        else:
            elapsed = 240.0
        return round(max(1.0, min(6.0, 240.0 / elapsed)), 3)

    def get_score_refresh_schedule(self, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Single source of truth for periodic score-update checkpoints (Beijing Time):
          - Active trading days: 10:30 (早盘消化), 11:35 (午休半日定型), 14:30 (尾盘前30分决策窗),
            15:15 (A股收盘自动结算3条策略曲线), 16:20 (港股收盘+通达信16:10盘后日线入库+官方收盘正式评分).
          - Both Index Rebalance and U3 O6 share these 5 unified checkpoints (zero 10m polling, zero rate-limit risk);
            users can trigger an immediate live recalculation anytime via the manual refresh button.
        """
        dt_bj = (now_utc or datetime.now(timezone.utc)).astimezone(SHANGHAI_TZ)
        t_ctx = self.resolve_action_trading_context(now_utc=now_utc)
        cal_iso = str(t_ctx["calendar_date"])
        is_open = bool(t_ctx["is_today_trading_day"])
        hhmm = dt_bj.hour * 100 + dt_bj.minute
        checkpoints = [
            (1030, "10:30", "早盘1小时实时评分"),
            (1135, "11:35", "午间半日实时评分"),
            (1430, "14:30", "尾盘前调仓决策窗"),
            (1515, "15:15", "A股收盘净值自动结算"),
            (1620, "16:20", "港股收盘+TDX官方日线入库正式评分"),
        ]
        current_slot_key = ""
        next_label = ""
        if is_open:
            passed = [cp for cp in checkpoints if hhmm >= cp[0]]
            upcoming = [cp for cp in checkpoints if hhmm < cp[0]]
            if passed:
                current_slot_key = f"{cal_iso}_{passed[-1][1]}"
            if upcoming:
                next_label = f"{cal_iso} {upcoming[0][1]} ({upcoming[0][2]})"
            else:
                nxt_td = self.get_next_trading_day(cal_iso, include_self=False)
                next_label = f"{nxt_td} 10:30 (早盘1小时实时评分)"
        else:
            nxt_td = str(t_ctx["target_action_date"])
            next_label = f"{nxt_td} 10:30 (开盘后首次盘中评分)"
        return {
            "now_bj": dt_bj.strftime("%Y-%m-%d %H:%M:%S"),
            "is_today_trading_day": is_open,
            "market_session": t_ctx["market_session"],
            "current_slot_key": current_slot_key,
            "next_auto_refresh_bj": next_label,
            "next_checkpoint_bj": next_label,
            "checkpoints_bj": [cp[1] for cp in checkpoints],
            "checkpoints_label": "交易日 10:30 / 11:35 / 14:30 (盘中实时) + 15:15 (A股收盘记账) + 16:20 (港股收盘+TDX官方日线入库正式评分)",
            "cadence_summary": "交易日 10:30 / 11:35 / 14:30 / 15:15 / 16:20",
            "index_rebal_cadence": "与全天候O6统一在 5 个关键节点刷新（可随时手动点「立即重算」）",
            "u3_o6_cadence": "交易日 10:30 / 11:35 / 14:30 / 15:15 / 16:20 自动刷新（可随时手动重算）",
        }

    # ── 2. Full-Market Daily Cross-Section (Local-First via TDX Pack) ────────
    def get_market_daily(self, trade_date: str, equities_only: bool = True, force_refresh: bool = False) -> pd.DataFrame:
        iso_date = f"{trade_date[:4]}-{trade_date[4:6]}-{trade_date[6:8]}" if len(trade_date) == 8 else trade_date[:10]
        ymd = iso_date.replace("-", "")
        pq_path = self.market_daily_dir / f"{ymd}.parquet"
        if pq_path.exists() and not force_refresh:
            df = pd.read_parquet(pq_path)
            return TDXPackageAdapter.filter_ashare_equities(df) if equities_only else df

        df = TDXPackageAdapter.fetch_daily_market(iso_date)
        df.to_parquet(pq_path, index=False)
        return TDXPackageAdapter.filter_ashare_equities(df) if equities_only else df

    def prefetch_market_daily_dates(self, dates: Iterable[str], max_workers: int = 6) -> Dict[str, int]:
        todo = []
        stats: Dict[str, int] = {}
        for d in dates:
            iso_d = d[:10]
            pq_path = self.market_daily_dir / f"{iso_d.replace('-', '')}.parquet"
            if pq_path.exists():
                stats[iso_d] = -1  # already cached locally
            else:
                todo.append(iso_d)

        if not todo:
            return stats

        def _worker(dt: str) -> Tuple[str, int]:
            try:
                df = self.get_market_daily(dt, equities_only=False)
                return dt, len(df)
            except Exception:
                return dt, 0

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_worker, dt) for dt in todo]
            for f in as_completed(futs):
                dt, cnt = f.result()
                stats[dt] = cnt
        return stats

    def sync_var_daily_from_tdx(
        self,
        dates: Optional[List[str]] = None,
        var_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Incrementally appends completed trading days from official TDX full-market daily packs
        into `var/data/daily/*.parquet` (both A-share equities and flagship indices) so O6,
        PV-ML, and Index Rebalance always operate on up-to-date official closing bars!
        """
        vdir = Path(var_dir) if var_dir else self.legacy_var_dir
        if vdir is None or not (vdir / "daily").exists():
            return {"status": "SKIPPED", "reason": "var_daily_dir_not_found", "dates_synced": [], "files_updated": 0}
        daily_dir = vdir / "daily"

        if dates is None:
            t_ctx = self.resolve_action_trading_context()
            end_iso = str(t_ctx["last_completed_trading_day"])[:10]
            ref_max = ""
            for ref_fn in ("000300.SH.parquet", "000852.SH.parquet", "000001.SZ.parquet"):
                rp = daily_dir / ref_fn
                if rp.exists():
                    try:
                        rdf = pd.read_parquet(rp, columns=["date"])
                        if not rdf.empty:
                            ref_max = str(pd.to_datetime(rdf["date"]).dt.strftime("%Y-%m-%d").max())
                            break
                    except Exception:
                        continue
            if not ref_max or ref_max >= end_iso:
                return {"status": "UP_TO_DATE", "latest_var_date": ref_max, "target_end_date": end_iso, "dates_synced": [], "files_updated": 0}
            next_start = (date.fromisoformat(ref_max) + timedelta(days=1)).isoformat()
            dates = self.get_trading_days(next_start, end_iso)

        clean_dates = sorted({str(d)[:10] for d in (dates or []) if len(str(d)) >= 10})
        if not clean_dates:
            return {"status": "UP_TO_DATE", "dates_synced": [], "files_updated": 0}

        # Load per-date PIT float_a_shares lookup for accurate turnover_pct across splits/unlocks
        shares_hist_by_ts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        sh_fp = vdir / "shares.parquet"
        if sh_fp.exists():
            try:
                sh_df = pd.read_parquet(sh_fp, columns=["code", "date", "float_a_shares", "total_a_shares"])
                sh_df["dstr"] = pd.to_datetime(sh_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                sh_df = sh_df[sh_df["dstr"] <= clean_dates[-1]].sort_values(["code", "dstr"])
                for c_key, grp_s in sh_df.groupby("code", sort=False):
                    flt_arr = pd.to_numeric(grp_s["float_a_shares"], errors="coerce").fillna(0.0).values
                    tot_arr = pd.to_numeric(grp_s["total_a_shares"], errors="coerce").fillna(0.0).values
                    eff_arr = np.where(flt_arr > 0, flt_arr, tot_arr)
                    shares_hist_by_ts[str(c_key)] = (grp_s["dstr"].values, eff_arr)
            except Exception:
                pass

        def _lookup_float_shares(ts_code: str, d_iso: str) -> float:
            tup_s = shares_hist_by_ts.get(ts_code)
            if tup_s is None:
                return 0.0
            ds_arr, sh_arr = tup_s
            pos = int(np.searchsorted(ds_arr, d_iso, side="right")) - 1
            if pos >= 0:
                val = float(sh_arr[pos])
                return val if val > 0 else 0.0
            return 0.0

        # Collect rows per target `{code}.{SH|SZ}` across all missing dates first -> single atomic write per stock!
        tracked_indices = {
            ("sh", "000300"): "000300.SH",
            ("sh", "000905"): "000905.SH",
            ("sh", "000852"): "000852.SH",
            ("sh", "000001"): "000001.SH",
            ("sh", "000016"): "000016.SH",
            ("sh", "000688"): "000688.SH",
            ("sh", "000985"): "000985.SH",
            ("sz", "399006"): "399006.SZ",
            ("sz", "399001"): "399001.SZ",
        }
        rows_by_ts: Dict[str, List[Dict[str, Any]]] = {}
        dates_ok: List[str] = []
        dates_failed: Dict[str, str] = {}

        for d_iso in clean_dates:
            try:
                mdf = self.get_market_daily(d_iso, equities_only=False)
                if mdf.empty:
                    continue
                dates_ok.append(d_iso)
                # 1. Equities (SH + SZ common A-shares)
                eq_df = TDXPackageAdapter.filter_ashare_equities(mdf)
                eq_df = eq_df[eq_df["market"].isin(["sh", "sz"])]
                for r in eq_df.itertuples(index=False):
                    ts_code = f"{r.code}.{'SH' if r.market == 'sh' else 'SZ'}"
                    p_close = float(r.prev_close)
                    c_val = float(r.close)
                    vol_sh = int(r.volume_shares)
                    amt_v = float(r.amount)
                    pct = ((c_val / p_close - 1.0) * 100.0) if p_close > 0 else 0.0
                    flt = _lookup_float_shares(ts_code, d_iso)
                    turn = round((vol_sh / flt) * 100.0, 4) if (flt > 0 and vol_sh > 0) else float("nan")
                    rows_by_ts.setdefault(ts_code, []).append(
                        {
                            "date": pd.Timestamp(d_iso),
                            "code": ts_code,
                            "name": str(getattr(r, "name", ts_code) or ts_code),
                            "open": float(r.open),
                            "high": float(r.high),
                            "low": float(r.low),
                            "close": c_val,
                            "preclose": p_close,
                            "volume": vol_sh,
                            "amount": amt_v,
                            "turnover_pct": turn,
                            "tradestatus": 1 if (vol_sh > 0 and amt_v > 0) else 0,
                            "pct_chg": round(pct, 4),
                            "is_st": 1 if bool(r.is_st_pit) else 0,
                            "source": "tdx_pack",
                        }
                    )
                # 2. Flagship indices
                idx_sub = mdf[mdf["code"].isin({c for _, c in tracked_indices})]
                for r in idx_sub.itertuples(index=False):
                    ts_idx = tracked_indices.get((str(r.market), str(r.code)))
                    if not ts_idx:
                        continue
                    p_close = float(r.prev_close)
                    c_val = float(r.close)
                    # TDX reports SH index volume in lots (100 shares); match Baostock historical shares scale
                    vol_sh = int(r.volume_shares) * (100 if str(r.market) == "sh" else 1)
                    pct = ((c_val / p_close - 1.0) * 100.0) if p_close > 0 else 0.0
                    rows_by_ts.setdefault(ts_idx, []).append(
                        {
                            "date": pd.Timestamp(d_iso),
                            "code": ts_idx,
                            "open": float(r.open),
                            "high": float(r.high),
                            "low": float(r.low),
                            "close": c_val,
                            "preclose": p_close,
                            "volume": vol_sh,
                            "amount": float(r.amount),
                            "turnover_pct": float("nan"),
                            "tradestatus": 1 if float(r.amount) > 0 else 0,
                            "pct_chg": round(pct, 4),
                            "is_st": 0,
                            "source": "tdx_pack",
                        }
                    )
            except Exception as exc:
                dates_failed[d_iso] = str(exc)

        files_updated = 0
        new_ipos_created: List[Tuple[str, str, str]] = []
        daily_cols = ["date", "code", "open", "high", "low", "close", "preclose", "volume", "amount", "turnover_pct", "tradestatus", "pct_chg", "is_st", "source"]
        for ts_code, new_rows in rows_by_ts.items():
            fp = daily_dir / f"{ts_code}.parquet"
            is_new_ipo = not fp.exists()
            try:
                if is_new_ipo:
                    c6 = ts_code[:6]
                    if not (c6.startswith(("00", "30", "60", "68")) and len(c6) == 6):
                        continue
                    add_df = pd.DataFrame([{k: nr[k] for k in daily_cols} for nr in new_rows])
                    add_df["date"] = pd.to_datetime(add_df["date"]).astype("datetime64[us]")
                    add_df["volume"] = add_df["volume"].astype(np.int64)
                    add_df["tradestatus"] = add_df["tradestatus"].astype(np.int64)
                    add_df["is_st"] = add_df["is_st"].astype(np.int64)
                    add_df = add_df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
                    tmp_fp = fp.with_suffix(".tmp.parquet")
                    add_df[daily_cols].to_parquet(tmp_fp, index=False)
                    tmp_fp.replace(fp)
                    files_updated += 1
                    first_d = str(add_df["date"].min())[:10]
                    nm = str(new_rows[0].get("name") or ts_code)
                    new_ipos_created.append((ts_code, nm, first_d))
                    continue

                old_df = pd.read_parquet(fp)
                if old_df.empty:
                    continue
                old_dates = set(pd.to_datetime(old_df["date"]).dt.strftime("%Y-%m-%d").tolist())
                add_rows = [{k: nr[k] for k in old_df.columns if k in nr} for nr in new_rows if nr["date"].strftime("%Y-%m-%d") not in old_dates]
                if not add_rows:
                    continue
                # Fallback implied float shares from last valid historical bar if shares.parquet lacked ticker
                need_turn = any(not (isinstance(nr.get("turnover_pct"), (int, float)) and np.isfinite(nr.get("turnover_pct"))) for nr in add_rows)
                if need_turn:
                    valid_t = old_df[(pd.to_numeric(old_df["turnover_pct"], errors="coerce") > 0.001) & (pd.to_numeric(old_df["volume"], errors="coerce") > 0)]
                    if not valid_t.empty:
                        last_v = valid_t.iloc[-1]
                        imp_flt = float(last_v["volume"]) / (float(last_v["turnover_pct"]) / 100.0)
                        if imp_flt > 0:
                            for nr in add_rows:
                                if not np.isfinite(nr.get("turnover_pct", float("nan"))) and nr.get("volume", 0) > 0:
                                    nr["turnover_pct"] = round((float(nr["volume"]) / imp_flt) * 100.0, 4)
                add_df = pd.DataFrame(add_rows)
                # Preserve exact column order & date dtype of existing parquet
                add_df["date"] = pd.to_datetime(add_df["date"]).astype(old_df["date"].dtype)
                if "volume" in old_df.columns and np.issubdtype(old_df["volume"].dtype, np.floating):
                    add_df["volume"] = add_df["volume"].astype(np.float64)
                merged = pd.concat([old_df, add_df[old_df.columns]], ignore_index=True)
                merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
                tmp_fp = fp.with_suffix(".tmp.parquet")
                merged.to_parquet(tmp_fp, index=False)
                tmp_fp.replace(fp)
                files_updated += 1
            except Exception:
                continue

        # Register newly discovered IPOs in stock_basic.parquet so universes stay current
        sb_fp = vdir / "stock_basic.parquet"
        if new_ipos_created and sb_fp.exists():
            try:
                sb_df = pd.read_parquet(sb_fp)
                existing_codes = set(sb_df["code"].astype(str).tolist())
                add_sb = [
                    {
                        "code": tc,
                        "name": nm,
                        "ipo_date": pd.Timestamp(fd),
                        "out_date": pd.NaT,
                        "type": 1,
                        "status": 1,
                    }
                    for tc, nm, fd in new_ipos_created
                    if tc not in existing_codes
                ]
                if add_sb:
                    add_sb_df = pd.DataFrame(add_sb)
                    add_sb_df["ipo_date"] = pd.to_datetime(add_sb_df["ipo_date"]).astype(sb_df["ipo_date"].dtype)
                    add_sb_df["out_date"] = pd.to_datetime(add_sb_df["out_date"]).astype(sb_df["out_date"].dtype)
                    merged_sb = pd.concat([sb_df, add_sb_df[sb_df.columns]], ignore_index=True)
                    tmp_sb = sb_fp.with_suffix(".tmp.parquet")
                    merged_sb.to_parquet(tmp_sb, index=False)
                    tmp_sb.replace(sb_fp)
                    self._legacy_basic_cache = None
            except Exception:
                pass

        return {
            "status": "OK" if dates_ok else "NO_NEW_DATA",
            "dates_synced": dates_ok,
            "dates_failed": dates_failed,
            "files_updated": files_updated,
            "new_ipos_added": len(new_ipos_created),
        }

    def sync_em_pit_tables(
        self,
        max_pages_per_table: int = 8,
        tables: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Polite incremental sync for `var/data/em/*` PIT fundamental, minefield, pledge & margin tables
        into `<legacy_var_dir>/em/<table>/2026-sync.parquet` using rate-limited `em_get`.
        Never overwrites historical shards and never writes empty frames on upstream errors.
        """
        if not self.legacy_var_dir or not self.legacy_var_dir.exists():
            return {"status": "NO_WAREHOUSE", "tables": {}}
        vdir = self.legacy_var_dir
        em_dir = vdir / "em"
        em_dir.mkdir(parents=True, exist_ok=True)
        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"

        def _mk_code(r: Dict[str, Any]) -> str:
            sc = str(r.get("SECUCODE") or "").strip().upper()
            if "." in sc and len(sc.split(".")[0]) == 6:
                return sc
            raw = str(r.get("SECURITY_CODE") or r.get("SCODE") or "").strip()
            c6 = "".join(ch for ch in raw if ch.isdigit()).zfill(6)[:6]
            if len(c6) != 6:
                return ""
            if c6.startswith(("6", "5", "9")):
                return f"{c6}.SH"
            if c6.startswith(("4", "8", "92")):
                return f"{c6}.BJ"
            return f"{c6}.SZ"

        specs: Dict[str, Dict[str, Any]] = {
            "holder_chg": {
                "report": "RPT_SHARE_HOLDER_INCREASE",
                "sort": "NOTICE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["NOTICE_DATE", "END_DATE", "START_DATE", "TRADE_DATE"],
                "dedup": ["code", "NOTICE_DATE", "HOLDER_NAME", "START_DATE", "END_DATE"],
            },
            "exec_hold": {
                "report": "RPT_EXECUTIVE_HOLD_DETAILS",
                "sort": "CHANGE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["CHANGE_DATE"],
                "dedup": ["code", "CHANGE_DATE", "PERSON_NAME", "CHANGE_SHARES"],
            },
            "lockup": {
                "report": "RPT_LIFT_STAGE",
                "sort": "FREE_DATE,SECURITY_CODE",
                "types": "1,1",
                "filter_fn": lambda: f"(FREE_DATE>='{(date.today() - timedelta(days=20)).isoformat()}')(FREE_DATE<='{(date.today() + timedelta(days=95)).isoformat()}')",
                "date_cols": ["FREE_DATE"],
                "dedup": ["code", "FREE_DATE", "FREE_SHARES_TYPE"],
            },
            "lhb_org": {
                "report": "RPT_ORGANIZATION_TRADE_DETAILS",
                "sort": "TRADE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["TRADE_DATE"],
                "alias": {"NET": "NET_BUY_AMT", "BUY": "BUY_AMT", "SELL": "SELL_AMT"},
                "dedup": ["code", "TRADE_DATE", "EXPLANATION"],
            },
            "pledge": {
                "report": "RPT_CSDC_LIST",
                "sort": "TRADE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "filter_fn": lambda: f"(TRADE_DATE>='{(date.today() - timedelta(days=30)).isoformat()}')",
                "date_cols": ["TRADE_DATE"],
                "dedup": ["code", "TRADE_DATE"],
            },
            "margin": {
                "report": "RPTA_WEB_RZRQ_GGMX",
                "sort": "DATE,SCODE",
                "types": "-1,1",
                "filter_fn": lambda: f"(DATE>='{(date.today() - timedelta(days=14)).isoformat()}')",
                "date_cols": ["DATE"],
                "alias": {"SECURITY_CODE": "SCODE", "SECURITY_NAME_ABBR": "SECNAME"},
                "dedup": ["code", "DATE"],
            },
            "forecast": {
                "report": "RPT_PUBLIC_OP_NEWPREDICT",
                "sort": "NOTICE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["NOTICE_DATE", "REPORT_DATE"],
                "dedup": ["code", "NOTICE_DATE", "REPORT_DATE"],
            },
            "goodwill": {
                "report": "RPT_GOODWILL_STOCKDETAILS",
                "sort": "NOTICE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["NOTICE_DATE", "REPORT_DATE"],
                "dedup": ["code", "NOTICE_DATE", "REPORT_DATE"],
            },
            "dividend": {
                "report": "RPT_SHAREBONUS_DET",
                "sort": "PLAN_NOTICE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["PLAN_NOTICE_DATE", "EQUITY_RECORD_DATE", "EX_DIVIDEND_DATE", "REPORT_DATE", "NOTICE_DATE"],
                "dedup": ["code", "REPORT_DATE", "PLAN_NOTICE_DATE"],
            },
            "holder_num": {
                "report": "RPT_HOLDERNUMLATEST",
                "sort": "HOLD_NOTICE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["HOLD_NOTICE_DATE", "END_DATE", "PRE_END_DATE"],
                "dedup": ["code", "HOLD_NOTICE_DATE", "END_DATE"],
            },
            "lico": {
                "report": "RPT_LICO_FN_CPD",
                "sort": "NOTICE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["NOTICE_DATE", "UPDATE_DATE", "REPORTDATE"],
                "dedup": ["code", "NOTICE_DATE", "REPORTDATE"],
            },
            "block": {
                "report": "RPT_DATA_BLOCKTRADE",
                "sort": "TRADE_DATE,SECURITY_CODE",
                "types": "-1,1",
                "date_cols": ["TRADE_DATE"],
                "alias": {"DEAL_AMT": "DEAL_AMT"},
                "dedup": ["code", "TRADE_DATE", "DEAL_PRICE", "DEAL_VOLUME", "BUYER_NAME"],
            },
        }
        target_tables = tables or list(specs.keys())
        summary: Dict[str, Any] = {}
        for tbl in target_tables:
            spec = specs.get(tbl)
            if not spec:
                continue
            rows_all: List[Dict[str, Any]] = []
            err_msg = ""
            # Margin & pledge have thousands of rows per day -> allow extra pages on initial populate
            t_dir = em_dir / tbl
            t_dir.mkdir(parents=True, exist_ok=True)
            sync_fp = t_dir / "2026-sync.parquet"
            n_pages = max_pages_per_table if tbl not in ("margin", "pledge") else max(max_pages_per_table, 12)
            for page in range(1, n_pages + 1):
                params: Dict[str, Any] = {
                    "reportName": spec["report"],
                    "columns": "ALL",
                    "pageSize": 500,
                    "pageNumber": page,
                    "sortColumns": spec["sort"],
                    "sortTypes": spec["types"],
                }
                if "filter_fn" in spec:
                    params["filter"] = spec["filter_fn"]()
                try:
                    resp = em_get(url, params=params, headers={"Referer": "https://data.eastmoney.com/"}, timeout=15)
                    j = resp.json() or {}
                    if j.get("code") not in (0, 9201, None):
                        err_msg = f"code={j.get('code')} {j.get('message', '')}"
                        break
                    res = j.get("result") or {}
                    data = res.get("data") or []
                    if not data:
                        break
                    for raw_r in data:
                        c_full = _mk_code(raw_r)
                        if not c_full:
                            continue
                        rec = dict(raw_r)
                        rec["code"] = c_full
                        for dst_k, src_k in (spec.get("alias") or {}).items():
                            if dst_k not in rec or rec[dst_k] is None:
                                rec[dst_k] = rec.get(src_k)
                        rows_all.append(rec)
                    if page >= int(res.get("pages") or 1):
                        break
                except Exception as exc:
                    err_msg = str(exc)[:100]
                    break
            if not rows_all:
                summary[tbl] = {"status": "ERROR" if err_msg else "EMPTY", "rows": 0, "error": err_msg}
                continue
            df_new = pd.DataFrame(rows_all)
            for dc in spec.get("date_cols") or []:
                if dc in df_new.columns:
                    df_new[dc] = pd.to_datetime(df_new[dc], errors="coerce")
            if sync_fp.exists():
                try:
                    df_old = pd.read_parquet(sync_fp)
                    df_merged = pd.concat([df_old, df_new], ignore_index=True)
                except Exception:
                    df_merged = df_new
            else:
                df_merged = df_new
            dedup_cols = [c for c in (spec.get("dedup") or ["code"]) if c in df_merged.columns]
            if dedup_cols:
                df_merged = df_merged.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
            tmp_p = sync_fp.with_suffix(".tmp.parquet")
            df_merged.to_parquet(tmp_p, index=False)
            tmp_p.replace(sync_fp)
            max_d = ""
            for dc in spec.get("date_cols") or []:
                if dc in df_merged.columns:
                    s_d = pd.to_datetime(df_merged[dc], errors="coerce").dropna()
                    if not s_d.empty:
                        max_d = str(s_d.max())[:10]
                        break
            summary[tbl] = {"status": "OK", "rows_added": len(df_new), "rows_total": len(df_merged), "max_date": max_d}
        return {"status": "OK", "tables": summary}

    def get_warehouse_freshness_report(self, as_of_date: Optional[str] = None) -> Dict[str, Any]:
        """Audits freshness and completeness of local OHLCV + `em/*` PIT fundamental & minefield tables."""
        ref_iso = (as_of_date or self.resolve_action_trading_context()["last_completed_trading_day"])[:10]
        ref_d = date.fromisoformat(ref_iso)
        if not self.legacy_var_dir or not self.legacy_var_dir.exists():
            return {"status": "NO_WAREHOUSE", "ref_date": ref_iso, "tables": {}, "stale_tables": [], "empty_tables": []}

        vdir = self.legacy_var_dir
        checks = {
            "holder_chg": ("NOTICE_DATE", 14, "大股东增减持"),
            "exec_hold": ("CHANGE_DATE", 14, "董监高增减持"),
            "lockup": ("FREE_DATE", 0, "限售解禁日历"),
            "lhb_org": ("TRADE_DATE", 14, "机构龙虎榜"),
            "pledge": ("TRADE_DATE", 18, "中国结算股权质押"),
            "margin": ("DATE", 10, "个股融资融券"),
            "forecast": ("NOTICE_DATE", 35, "业绩预告"),
            "goodwill": ("NOTICE_DATE", 120, "商誉净资产比"),
            "dividend": ("PLAN_NOTICE_DATE", 35, "分红送转"),
            "holder_num": ("HOLD_NOTICE_DATE", 21, "股东户数"),
            "lico": ("NOTICE_DATE", 120, "财报核心指标"),
            "block": ("TRADE_DATE", 14, "大宗交易"),
        }
        tables_out: Dict[str, Any] = {}
        stale_tables: List[str] = []
        empty_tables: List[str] = []
        for tbl, (dcol, max_age_d, label) in checks.items():
            tdir = vdir / "em" / tbl
            files = sorted(tdir.glob("*.parquet")) if tdir.exists() else []
            if not files:
                empty_tables.append(f"{tbl}({label})")
                tables_out[tbl] = {"label": label, "files": 0, "max_date": "", "age_days": None, "status": "EMPTY"}
                continue
            max_dt: Optional[date] = None
            for fp in files[-2:]:
                try:
                    df_t = pd.read_parquet(fp, columns=[dcol])
                    s_dt = pd.to_datetime(df_t[dcol], errors="coerce").dropna()
                    if not s_dt.empty:
                        cand_d = s_dt.max().date()
                        if max_dt is None or cand_d > max_dt:
                            max_dt = cand_d
                except Exception:
                    continue
            if max_dt is None:
                empty_tables.append(f"{tbl}({label})")
                tables_out[tbl] = {"label": label, "files": len(files), "max_date": "", "age_days": None, "status": "EMPTY"}
                continue
            age_d = (ref_d - max_dt).days
            is_stale = (max_age_d > 0 and age_d > max_age_d) or (tbl == "lockup" and max_dt < ref_d)
            if is_stale:
                stale_tables.append(f"{tbl}({label}:{max_dt.isoformat()})")
            tables_out[tbl] = {
                "label": label,
                "files": len(files),
                "max_date": max_dt.isoformat(),
                "age_days": age_d,
                "status": "STALE" if is_stale else "OK",
            }
        return {
            "status": "WARN" if (stale_tables or empty_tables) else "OK",
            "ref_date": ref_iso,
            "tables": tables_out,
            "stale_tables": stale_tables,
            "empty_tables": empty_tables,
        }

    # ── 3. Individual K-Lines with Local Cache + Automatic Cross-Validation ──
    def get_kline(
        self,
        code: str,
        start: str,
        end: str,
        adjust: str = "qfq",
        is_index: bool = False,
        verify_if_suspicious: bool = True,
        force_refresh: bool = False,
        exact_end: bool = False,
    ) -> pd.DataFrame:
        t = norm_ticker(code)
        prefix = get_market_prefix(code, is_index=is_index)
        adj_tag = adjust or "raw"
        tag = f"idx_{prefix}{t}_{adj_tag}" if is_index else f"stk_{prefix}{t}_{adj_tag}"
        pq_path = self.klines_dir / f"{tag}.parquet"

        df = pd.DataFrame()
        need_fetch = True
        if pq_path.exists() and not force_refresh:
            df = pd.read_parquet(pq_path)
            if not df.empty:
                min_d, max_d = str(df["date"].min())[:10], str(df["date"].max())[:10]
                d_req_s = datetime.strptime(start[:10], "%Y-%m-%d").date()
                d_req_e = datetime.strptime(end[:10], "%Y-%m-%d").date()
                d_min = datetime.strptime(min_d, "%Y-%m-%d").date()
                d_max = datetime.strptime(max_d, "%Y-%m-%d").date()
                req_last_td = datetime.strptime(
                    self.get_prev_trading_day(end[:10], include_self=True), "%Y-%m-%d"
                ).date()
                if exact_end:
                    if d_min <= d_req_s + timedelta(days=7) and d_max >= req_last_td:
                        need_fetch = False
                elif d_min <= d_req_s + timedelta(days=7) and d_max >= req_last_td:
                    need_fetch = False

        if need_fetch:
            # Primary: Tencent K-line (fast, no IP ban), Fallback: Baostock
            fetch_start = min(start[:10], str(df["date"].min())[:10] if not df.empty else start[:10])
            fetch_end = max(end[:10], str(df["date"].max())[:10] if not df.empty else end[:10])
            fetched = pd.DataFrame()
            fetch_src = "tencent"
            try:
                if prefix != "bj":
                    fetched = TencentAdapter.fetch_kline(
                        f"{prefix}{t}", start=fetch_start, end=fetch_end, adjust=adjust, is_index=is_index
                    )
            except Exception:
                fetched = pd.DataFrame()

            if fetched.empty and prefix != "bj":
                try:
                    fetch_src = "baostock"
                    fetched = BaostockAdapter.fetch_kline_and_valuation(
                        f"{prefix}{t}", start=fetch_start, end=fetch_end, adjust=adjust or "raw", is_index=is_index
                    )
                except Exception:
                    fetched = pd.DataFrame()

            if not fetched.empty:
                # For QFQ/HFQ series, full-span Tencent fetch provides a consistent unified adjustment basis;
                # never splice incompatible QFQ chunks across corporate actions!
                if adjust in ("qfq", "hfq") and fetch_src == "tencent" and len(fetched) >= len(df):
                    df = fetched.sort_values("date").reset_index(drop=True)
                elif not df.empty:
                    df = (
                        pd.concat([df, fetched], ignore_index=True)
                        .drop_duplicates(subset=["date"], keep="last")
                        .sort_values("date")
                        .reset_index(drop=True)
                    )
                else:
                    df = fetched.sort_values("date").reset_index(drop=True)
                df.to_parquet(pq_path, index=False)

        if df.empty:
            return df

        sub = df[(df["date"] >= start[:10]) & (df["date"] <= end[:10])].copy().reset_index(drop=True)

        # Automatic anomaly scan & multi-source cross-validation + reconciled price patching
        if verify_if_suspicious and not is_index and not sub.empty:
            anomalies = self.validator.scan_series_anomalies(sub, code=t)
            if anomalies:
                for anom in anomalies[-3:]:
                    ad = anom.get("date")
                    if ad:
                        rec = self.cross_validate_stock_date(t, ad)
                        if rec.status == "RECONCILED" and rec.reconciled_close and rec.reconciled_close > 0:
                            mask_d = sub["date"].astype(str).str[:10] == str(ad)[:10]
                            sub.loc[mask_d, "close"] = float(rec.reconciled_close)

        return sub

    @staticmethod
    def parse_quote_datetime_bj(quote: Optional[Dict[str, Any]]) -> Optional[Tuple[str, int]]:
        """Parses Tencent `quote_time` (`YYYYMMDDHHMMSS`) into `(YYYY-MM-DD, HHMM)` in Beijing time."""
        if not quote:
            return None
        qt = "".join(ch for ch in str(quote.get("quote_time") or "") if ch.isdigit())
        if len(qt) < 12:
            return None
        try:
            iso = f"{qt[:4]}-{qt[4:6]}-{qt[6:8]}"
            date.fromisoformat(iso)
            hhmm = int(qt[8:12])
            return iso, hhmm
        except Exception:
            return None

    def get_index_close_map(
        self,
        index_code: str,
        dates: Iterable[str],
        allow_network: bool = True,
    ) -> Dict[str, float]:
        """
        Resolves exact official daily closing levels `{YYYY-MM-DD: close}` for an A-share index
        (e.g. `000300` CSI 300, `000001` SSE Composite) without EVER confusing intraday prices
        from day T with day T-1's closing level:
          1. Local cached TDX daily full-market parquet (`market_daily/{ymd}.parquet`, 4-dec exact)
          2. Date-validated Tencent live quote (`quote_time >= 15:00` for same-day close, `last_close` for prev trading day)
          3. Authoritative index daily K-line (`get_kline(..., adjust='', is_index=True, exact_end=True)`)
        """
        t = norm_ticker(index_code)
        prefix = get_market_prefix(t, is_index=True)
        target_dates = sorted({str(d)[:10] for d in dates if len(str(d)) >= 10})
        if not target_dates:
            return {}

        out: Dict[str, float] = {}

        # 1. Local TDX daily packages (zero network latency, exact official exchange close)
        for d in target_dates:
            pq_path = self.market_daily_dir / f"{d.replace('-', '')}.parquet"
            if not pq_path.exists():
                continue
            try:
                mdf = pd.read_parquet(pq_path, columns=["market", "code", "close", "prev_close"])
                hit = mdf[(mdf["market"] == prefix) & (mdf["code"] == t)]
                if not hit.empty:
                    c_val = float(hit.iloc[0]["close"])
                    if c_val > 0:
                        out[d] = round(c_val, 4)
                    p_val = float(hit.iloc[0].get("prev_close") or 0.0)
                    if p_val > 0:
                        prev_td = self.get_prev_trading_day(d, include_self=False)
                        if prev_td in target_dates and prev_td not in out:
                            out[prev_td] = round(p_val, 4)
            except Exception:
                continue

        missing = [d for d in target_dates if d not in out]

        # 2. Strictly date-validated Tencent quote (requires valid quote_time timestamp!)
        if missing and allow_network:
            try:
                q = self.get_live_quotes([t], is_index=True).get(t) or {}
                parsed = self.parse_quote_datetime_bj(q)
                if parsed is not None:
                    q_date, q_hhmm = parsed
                    q_px = float(q.get("price") or 0.0)
                    q_prev = float(q.get("last_close") or 0.0)
                    if q_date in missing and q_hhmm >= 1500 and q_px > 0:
                        out[q_date] = round(q_px, 4)
                    prev_td = self.get_prev_trading_day(q_date, include_self=False)
                    if prev_td in missing and q_prev > 0:
                        out[prev_td] = round(q_prev, 4)
            except Exception:
                pass

        missing = [d for d in target_dates if d not in out]

        # 3. Authoritative daily index K-line (local parquet cache + Tencent/Baostock refresh)
        if missing:
            min_d = (date.fromisoformat(missing[0]) - timedelta(days=10)).isoformat()
            max_d = missing[-1]
            try:
                kdf = self.get_kline(
                    t,
                    start=min_d,
                    end=max_d,
                    adjust="",
                    is_index=True,
                    verify_if_suspicious=False,
                    exact_end=allow_network,
                )
                if not kdf.empty:
                    k_map = {str(r["date"])[:10]: float(r["close"]) for _, r in kdf.iterrows() if float(r["close"]) > 0}
                    k_dates = sorted(k_map.keys())
                    for d in missing:
                        if d in k_map:
                            out[d] = round(k_map[d], 4)
                        else:
                            # If requested date is a holiday/non-trading day, fall back to latest bar <= d
                            le_dates = [kd for kd in k_dates if kd <= d]
                            if le_dates:
                                out[d] = round(k_map[le_dates[-1]], 4)
            except Exception:
                pass

        return out

    def cross_validate_stock_date(self, code: str, trade_date: str) -> ValidationRecord:
        """
        Explicitly pull a stock's unadjusted daily bar across up to 3 independent sources:
        (1) TDX official daily pack, (2) Tencent raw K-line, (3) Baostock raw K-line,
        plus Sina corporate-action factor dates, reconcile, and persist to audit table.
        """
        t = norm_ticker(code)
        prefix = get_market_prefix(code)
        dt = trade_date[:10]
        source_bars: Dict[str, Dict[str, Any]] = {}

        # Source 1: Local or remote TDX pack
        try:
            mkt_df = self.get_market_daily(dt, equities_only=False)
            hit = mkt_df[(mkt_df["code"] == t) & (mkt_df["market"] == prefix)]
            if not hit.empty:
                r = hit.iloc[0]
                source_bars["tdx_pack"] = {
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume_shares": float(r["volume_shares"]),
                }
        except Exception:
            pass

        # Source 2: Tencent unadjusted K-line
        if prefix != "bj":
            try:
                d0 = (datetime.strptime(dt, "%Y-%m-%d").date() - timedelta(days=5)).isoformat()
                d1 = (datetime.strptime(dt, "%Y-%m-%d").date() + timedelta(days=5)).isoformat()
                tk = TencentAdapter.fetch_kline(f"{prefix}{t}", start=d0, end=d1, adjust="")
                hit_tk = tk[tk["date"] == dt] if not tk.empty else pd.DataFrame()
                if not hit_tk.empty:
                    r = hit_tk.iloc[0]
                    source_bars["tencent_kline"] = {
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "close": float(r["close"]),
                        "volume_shares": float(r["volume_shares"]),
                    }
            except Exception:
                pass

        # Source 3: Baostock unadjusted K-line
        if prefix != "bj":
            try:
                bk = BaostockAdapter.fetch_kline_and_valuation(f"{prefix}{t}", start=dt, end=dt, adjust="raw")
                if not bk.empty:
                    r = bk.iloc[0]
                    source_bars["baostock"] = {
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "close": float(r["close"]),
                        "volume_shares": float(r["volume_shares"]),
                    }
            except Exception:
                pass

        sina_fac = []
        if prefix != "bj":
            try:
                sina_fac = SinaEastmoneyAdapter.fetch_sina_adjust_factor(t, "qfq")
            except Exception:
                sina_fac = []

        rec = self.validator.reconcile_bar_across_sources(t, dt, source_bars, sina_factors=sina_fac)
        self.record_validation(rec)
        return rec

    # ── 4. Point-in-Time Equity Structure & Share Counts ─────────────────────
    def get_equity_structure(self, codes: List[str], force_refresh: bool = False) -> pd.DataFrame:
        eq_file = self.equity_dir / "shares_history.parquet"
        cached = pd.read_parquet(eq_file) if eq_file.exists() else pd.DataFrame()
        clean_codes = sorted({norm_ticker(c) for c in codes})
        have = set(cached["code"].unique()) if not cached.empty else set()
        missing = [c for c in clean_codes if c not in have] if not force_refresh else clean_codes

        if missing:
            fetched = SinaEastmoneyAdapter.fetch_equity_structure_batch(missing)
            if not fetched.empty:
                cached = (
                    pd.concat([cached, fetched], ignore_index=True)
                    .drop_duplicates(subset=["code", "end_date"], keep="last")
                    .sort_values(["code", "end_date"])
                    .reset_index(drop=True)
                )
                cached.to_parquet(eq_file, index=False)
        return cached

    def get_shares_as_of(self, codes: List[str], as_of_date: str, fallback_quotes: Optional[Dict[str, Dict[str, Any]]] = None) -> pd.DataFrame:
        """
        Point-in-time TOTAL_SHARES and UNLIMITED_SHARES as of `as_of_date` (END_DATE <= as_of_date).
        Automatically leverages server-side `/srv/quant/var/data/shares.parquet` (with `total_a_shares`,
        `float_a_shares`, and `notice_date <= cutoff`) when available, falling back to `shares_history.parquet`.
        """
        cutoff = as_of_date[:10]
        grouped: Dict[str, Any] = {}

        # 1. Check server-side pre-existing shares.parquet first if present (zero API calls, exact A-share float)
        if self.legacy_var_dir and (self.legacy_var_dir / "shares.parquet").exists():
            if self._legacy_shares_cache is None:
                try:
                    ls = pd.read_parquet(self.legacy_var_dir / "shares.parquet")
                    ls["code6"] = ls["code"].astype(str).str.slice(0, 6)
                    ls["eff_d"] = ls["date"].astype(str).str.slice(0, 10)
                    ls["not_d"] = ls["notice_date"].fillna(ls["date"]).astype(str).str.slice(0, 10)
                    self._legacy_shares_cache = ls
                except Exception:
                    self._legacy_shares_cache = pd.DataFrame()
            if self._legacy_shares_cache is not None and not self._legacy_shares_cache.empty:
                target_set = {norm_ticker(c) for c in codes}
                sub_l = self._legacy_shares_cache[
                    (self._legacy_shares_cache["code6"].isin(target_set))
                    & (self._legacy_shares_cache["eff_d"] <= cutoff)
                    & (self._legacy_shares_cache["not_d"] <= cutoff)
                ].sort_values(["code6", "eff_d"])
                if not sub_l.empty:
                    for c6, r in sub_l.groupby("code6").last().iterrows():
                        tot_a = float(r.get("total_a_shares") or r.get("total_shares") or 0.0)
                        flt_a = float(r.get("float_a_shares") or tot_a)
                        if tot_a > 0:
                            grouped[str(c6)] = {
                                "total_shares": tot_a,
                                "unlimited_shares": flt_a if flt_a > 0 else tot_a,
                                "src": "server_var_shares_pit",
                            }

        # 2. Check CarbonQuant local shares_history.parquet for any remaining codes
        missing_for_eq = [norm_ticker(c) for c in codes if norm_ticker(c) not in grouped]
        if missing_for_eq:
            eq = self.get_equity_structure(missing_for_eq)
            if not eq.empty:
                valid = eq[eq["end_date"] <= cutoff].sort_values(["code", "end_date"])
                if not valid.empty:
                    for c6, rec in valid.groupby("code").last().iterrows():
                        grouped[str(c6)] = {
                            "total_shares": float(rec["total_shares"]),
                            "unlimited_shares": float(rec["unlimited_shares"]),
                            "src": "pit_equity_history",
                        }

        rows = []
        for c in codes:
            t = norm_ticker(c)
            if t in grouped:
                rec = grouped[t]
                rows.append(
                    {
                        "code": t,
                        "as_of_date": cutoff,
                        "total_shares": float(rec["total_shares"]),
                        "unlimited_shares": float(rec["unlimited_shares"]),
                        "shares_source": rec.get("src", "pit_equity_history"),
                    }
                )
            elif fallback_quotes and t in fallback_quotes and fallback_quotes[t].get("total_shares_est", 0) > 0:
                q = fallback_quotes[t]
                rows.append(
                    {
                        "code": t,
                        "as_of_date": cutoff,
                        "total_shares": float(q["total_shares_est"]),
                        "unlimited_shares": float(q["float_shares_est"] or q["total_shares_est"]),
                        "shares_source": "quote_fallback",
                    }
                )
        return pd.DataFrame(rows)

    # ── 5. Index Constituents, Weights & Announcements (Local-First) ─────────
    def get_index_weights_current(
        self,
        index_code: str = "000300",
        force_refresh: bool = False,
        allow_network: bool = True,
    ) -> pd.DataFrame:
        idx = CSIndexOfficialAdapter._norm_csi_index_code(index_code)
        is_cni = idx in CNI_INDEX_CODES
        prefix = "cnindex" if is_cni else "csindex"
        pq_path = self.index_dir / f"{prefix}_weights_{idx}_latest.parquet"
        if pq_path.exists() and not force_refresh:
            age_hours = (time.time() - pq_path.stat().st_mtime) / 3600.0
            if age_hours < 24.0:
                return pd.read_parquet(pq_path)

        if not allow_network or (not force_refresh and time.time() < self._weight_fetch_fail_until.get(idx, 0.0)):
            return pd.read_parquet(pq_path) if pq_path.exists() else pd.DataFrame()

        try:
            df = CNIndexOfficialAdapter.fetch_close_weights(idx) if is_cni else CSIndexOfficialAdapter.fetch_close_weights(idx)
            if not df.empty:
                df.to_parquet(pq_path, index=False)
                self._weight_fetch_fail_until.pop(idx, None)
                return df
        except Exception:
            self._weight_fetch_fail_until[idx] = time.time() + 300.0
            if pq_path.exists():
                return pd.read_parquet(pq_path)
            raise
        return pd.read_parquet(pq_path) if pq_path.exists() else pd.DataFrame()

    def get_index_members_pit(self, index_code: str, query_date: str) -> pd.DataFrame:
        idx = norm_ticker(index_code)
        dt = query_date[:10]
        pq_path = self.index_dir / f"pit_{idx}_{dt.replace('-', '')}.parquet"
        if pq_path.exists():
            return pd.read_parquet(pq_path)

        df = BaostockAdapter.fetch_index_members_pit(idx, dt)
        if not df.empty:
            df.to_parquet(pq_path, index=False)
        return df

    def sync_csindex_announcements(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for kw in ("定期调整方案", "样本调整规则", "沪深300"):
            try:
                items.extend(CSIndexOfficialAdapter.fetch_announcements(search_input=kw, page_size=15))
            except Exception:
                continue

        dedup: Dict[str, Dict[str, Any]] = {}
        for x in items:
            nid = str(x.get("id") or "")
            if nid:
                dedup[nid] = x

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._db_lock:
            conn = self._connect()
            try:
                for nid, x in dedup.items():
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO index_announcements (notice_id, publish_date, title, theme, content, fetched_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (nid, str(x.get("publish_date") or ""), str(x.get("title") or ""), str(x.get("theme") or ""), "", now_iso),
                    )
                conn.commit()
                rows = conn.execute(
                    "SELECT notice_id, publish_date, title, theme FROM index_announcements ORDER BY publish_date DESC LIMIT 30"
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    # ── 5b. Official Rebalance Lists & 10-Index Cross-Flow Ledger ────────────
    def _official_seed_path(self, cycle_id: str) -> Path:
        return Path(__file__).resolve().parent.parent.parent / "config" / f"official_rebalance_{cycle_id.replace('-', '_')}.json"

    def upsert_official_rebalance_events(
        self,
        events: List[Dict[str, Any]],
        sync_var_parquet: bool = True,
    ) -> int:
        if not events:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        rows_sql: List[Tuple[Any, ...]] = []
        for ev in events:
            cid = str(ev.get("cycle_id") or "").strip()
            idx = str(ev.get("index_code") or "").strip()
            act = str(ev.get("action") or "").strip().lower()
            c6 = str(ev.get("code") or "").strip()[:6].zfill(6)
            if not (cid and idx and act in ("add", "remove", "reserve") and c6.isdigit()):
                continue
            rk = ev.get("rank_num")
            rows_sql.append(
                (
                    cid,
                    idx,
                    act,
                    c6,
                    str(ev.get("name") or c6).strip(),
                    int(rk) if rk is not None and str(rk).isdigit() else None,
                    str(ev.get("announce_date") or "")[:10],
                    str(ev.get("effective_date") or "")[:10],
                    str(ev.get("notice_id") or ""),
                    str(ev.get("source") or "csindex_official_pdf"),
                    now_iso,
                )
            )
        if not rows_sql:
            return 0

        with self._db_lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO official_rebalance_events (
                        cycle_id, index_code, action, code, name, rank_num,
                        announce_date, effective_date, notice_id, source, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_sql,
                )
                conn.commit()
            finally:
                conn.close()

        if sync_var_parquet and self.has_var_warehouse() and self.legacy_var_dir is not None:
            rev_p = self.legacy_var_dir / "rebal_events.parquet"
            if rev_p.exists():
                try:
                    rev = pd.read_parquet(rev_p)
                    add_rem = [r for r in rows_sql if r[2] in ("add", "remove")]
                    if add_rem:
                        new_rows = []
                        for r in add_rem:
                            c6 = r[3]
                            sfx = "SH" if get_market_prefix(c6) == "sh" else ("BJ" if get_market_prefix(c6) == "bj" else "SZ")
                            nid = int(r[8]) if str(r[8]).isdigit() else 0
                            new_rows.append(
                                {
                                    "ann_id": nid,
                                    "ann_date": pd.Timestamp(r[6]),
                                    "effective": pd.Timestamp(r[7]),
                                    "index": r[1],
                                    "action": r[2],
                                    "code": f"{c6}.{sfx}",
                                    "rank": None,
                                }
                            )
                        df_new = pd.DataFrame(new_rows)
                        merged = pd.concat([rev, df_new], ignore_index=True)
                        merged["eff_k"] = pd.to_datetime(merged["effective"], errors="coerce").dt.strftime("%Y-%m-%d")
                        merged["code_k"] = merged["code"].astype(str).str.slice(0, 6)
                        merged = merged.drop_duplicates(subset=["eff_k", "index", "action", "code_k"], keep="last").drop(columns=["eff_k", "code_k"])
                        tmp_p = rev_p.with_suffix(".tmp.parquet")
                        merged.to_parquet(tmp_p, index=False)
                        tmp_p.replace(rev_p)
                except Exception:
                    pass
        return len(rows_sql)

    def sync_official_rebalance_lists(
        self,
        cycle_id: Optional[str] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        from carbon_quant.universes import get_index_registry

        reg = get_index_registry()
        cycs = reg.get_csi_cycles(include_upcoming=True)
        if cycle_id:
            cyc = next((c for c in cycs if c.cycle_id == cycle_id), None)
        else:
            meta = reg.get_active_or_next_cycle()
            cyc = next((c for c in cycs if c.cycle_id == meta["cycle_id"]), cycs[-1])
        if cyc is None:
            return {"status": "SKIPPED", "reason": f"unknown cycle {cycle_id}"}

        cid = cyc.cycle_id
        if not force_refresh:
            existing = self.get_official_rebalance_events(cid)
            if existing:
                return {"status": "CACHED", "cycle_id": cid, "rows": len(existing)}

        events: List[Dict[str, Any]] = []
        source_used = "csindex_official_pdf"
        try:
            ann_min = (date.fromisoformat(cyc.announce_date) - timedelta(days=5)).isoformat()
            events = CSIndexOfficialAdapter.fetch_official_rebalance_lists(
                announce_date_min=ann_min,
                cycle_id=cid,
                effective_date_default=cyc.effective_date,
            )
        except Exception:
            events = []

        if not events:
            seed_p = self._official_seed_path(cid)
            if seed_p.exists():
                try:
                    seed_obj = json.loads(seed_p.read_text(encoding="utf-8"))
                    events = list(seed_obj.get("events") or [])
                    source_used = "official_seed_snapshot"
                except Exception:
                    events = []

        inserted = self.upsert_official_rebalance_events(events, sync_var_parquet=True)
        try:
            self.sync_csindex_announcements()
        except Exception:
            pass
        return {"status": "SYNCED" if inserted > 0 else "EMPTY", "cycle_id": cid, "rows": inserted, "source": source_used}

    def get_official_rebalance_events(
        self,
        cycle_id: str,
        index_code: Optional[str] = None,
        action: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            q = "SELECT * FROM official_rebalance_events WHERE cycle_id=?"
            params: List[Any] = [cycle_id]
            if index_code:
                q += " AND index_code=?"
                params.append(index_code)
            if action:
                q += " AND action=?"
                params.append(action.lower())
            q += " ORDER BY index_code ASC, action ASC, COALESCE(rank_num, 9999) ASC, code ASC"
            rows = [dict(r) for r in conn.execute(q, params).fetchall()]
        finally:
            conn.close()

        if not rows and not index_code and not action:
            seed_p = self._official_seed_path(cycle_id)
            if seed_p.exists():
                try:
                    seed_obj = json.loads(seed_p.read_text(encoding="utf-8"))
                    ev_list = list(seed_obj.get("events") or [])
                    if ev_list:
                        self.upsert_official_rebalance_events(ev_list, sync_var_parquet=False)
                        return self.get_official_rebalance_events(cycle_id, index_code=index_code, action=action)
                except Exception:
                    pass
        elif not rows and (index_code or action):
            all_ev = self.get_official_rebalance_events(cycle_id)
            return [
                r
                for r in all_ev
                if (not index_code or r["index_code"] == index_code)
                and (not action or r["action"] == action.lower())
            ]
        return rows

    def _get_top10_insider_pct_map(self, codes: List[str], cutoff_iso: Optional[str] = None) -> Dict[str, float]:
        """Returns {code6: non_free_float_pct} from local `var/data/em/top10_float` (holders >=5% or state/strategic)."""
        if not self.legacy_var_dir:
            return {}
        t10_dir = self.legacy_var_dir / "em" / "top10_float"
        if not t10_dir.exists():
            return {}
        target = {norm_ticker(c) for c in codes if c}
        if not target:
            return {}
        cutoff = (cutoff_iso or date.today().isoformat())[:10]
        if self._em_top10_float_cache is None:
            frames = []
            for fp in sorted(t10_dir.glob("*.parquet")):
                try:
                    frames.append(pd.read_parquet(fp))
                except Exception:
                    continue
            if frames:
                df_all = pd.concat(frames, ignore_index=True)
                if "SECURITY_CODE" in df_all.columns:
                    df_all["code6"] = df_all["SECURITY_CODE"].astype(str).str.slice(0, 6).str.zfill(6)
                elif "code" in df_all.columns:
                    df_all["code6"] = df_all["code"].astype(str).str.slice(0, 6).str.zfill(6)
                else:
                    df_all["code6"] = ""
                dt_col = "END_DATE" if "END_DATE" in df_all.columns else ("REPORT_DATE" if "REPORT_DATE" in df_all.columns else "date")
                df_all["rep_d"] = pd.to_datetime(df_all.get(dt_col), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
                self._em_top10_float_cache = df_all
            else:
                self._em_top10_float_cache = pd.DataFrame()
        df_c = self._em_top10_float_cache
        if df_c is None or df_c.empty:
            return {}
        sub = df_c[(df_c["code6"].isin(target)) & ((df_c["rep_d"] == "") | (df_c["rep_d"] <= cutoff))]
        if sub.empty:
            return {}
        ratio_col = next((c for c in ("HOLD_NUM_RATIO", "FREE_HOLDNUM_RATIO", "SHARES_RATIO", "RATIO") if c in sub.columns), None)
        if not ratio_col:
            return {}
        out: Dict[str, float] = {}
        for c6, grp in sub.groupby("code6"):
            latest_d = grp["rep_d"].max()
            g_lat = grp[grp["rep_d"] == latest_d]
            ratios = pd.to_numeric(g_lat[ratio_col], errors="coerce").fillna(0.0)
            # CSIndex excludes >=5% strategic/state/insider holders from A-share free-float
            non_ff = float(ratios[ratios >= 5.0].sum())
            if 0.0 < non_ff < 95.0:
                out[str(c6)] = non_ff
        return out

    def _estimate_local_ff_and_adv(self, codes: List[str], as_of_iso: str, insider_map: Dict[str, float]) -> Dict[str, Tuple[float, float, float]]:
        """Returns {code6: (ff_yi, adv20_yi, last_close)} from local var/data before any heuristic fallback."""
        from carbon_quant.factors.library import FactorLibrary

        out: Dict[str, Tuple[float, float, float]] = {}
        clean = sorted({norm_ticker(c) for c in codes if c})
        if not clean:
            return out
        sh_df = self.get_shares_as_of(clean, as_of_iso)
        sh_map = sh_df.set_index("code").to_dict("index") if not sh_df.empty else {}
        var_daily = (self.legacy_var_dir / "daily") if (self.has_var_warehouse() and self.legacy_var_dir is not None) else None
        for c6 in clean:
            px, adv20 = 0.0, 0.0
            if var_daily is not None:
                mkt = "SH" if c6.startswith(("6", "5", "9")) else ("BJ" if c6.startswith(("4", "8", "92")) else "SZ")
                fp = var_daily / f"{c6}.{mkt}.parquet"
                if fp.exists():
                    try:
                        d_df = pd.read_parquet(fp, columns=["date", "close", "amount"])
                        d_df["d"] = pd.to_datetime(d_df["date"]).dt.strftime("%Y-%m-%d")
                        d_df = d_df[d_df["d"] <= as_of_iso[:10]].sort_values("d").tail(20)
                        if not d_df.empty:
                            px = float(pd.to_numeric(d_df["close"], errors="coerce").dropna().iloc[-1] or 0.0)
                            adv20 = float(pd.to_numeric(d_df["amount"], errors="coerce").dropna().mean() or 0.0) / 1e8
                    except Exception:
                        pass
            sh_rec = sh_map.get(c6) or {}
            tot_sh = float(sh_rec.get("total_shares") or 0.0)
            unl_sh = float(sh_rec.get("unlimited_shares") or tot_sh)
            if px > 0 and tot_sh > 0:
                ins_pct = float(insider_map.get(c6, 0.0))
                raw_ratio = min(1.0, max(0.01, (unl_sh / tot_sh) * (1.0 - ins_pct / 100.0) if ins_pct > 0 else (unl_sh / tot_sh)))
                tiered = FactorLibrary.csindex_free_float_ratio(raw_ratio)
                ff_yi = (px * tot_sh / 1e8) * tiered
            else:
                ff_yi = 0.0
            if px > 0 or ff_yi > 0 or adv20 > 0:
                out[c6] = (ff_yi, adv20, px)
        return out

    def compute_official_cross_index_flow_ledger(
        self,
        cycle_id: str,
        as_of_date: Optional[str] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Computes comprehensive cross-index passive flow netting across all 13 major A-share
        CSIndex/SSE/CNI benchmarks (`000300`, `000688`, `399006`, `000510`, `000905`, `000852`,
        `000016`, `930050`, `000010`, `000903`, `000009`, `H30269`, `000922`), using calibrated
        true CSIndex free-float denominators and symmetric migration weighting.
        """
        from carbon_quant.factors.library import FactorLibrary
        from carbon_quant.universes import get_index_registry

        reg = get_index_registry()
        cyc = next((c for c in reg.get_csi_cycles(include_upcoming=True) if c.cycle_id == cycle_id), None)
        ref_d = (as_of_date or date.today().isoformat())[:10]
        events = self.get_official_rebalance_events(cycle_id)
        cache_key = (str(cycle_id), ref_d, len(events))
        if not force_refresh and as_of_date is None:
            try:
                sess = self.resolve_action_trading_context().get("market_session")
            except Exception:
                sess = "AFTER_HOURS"
            ttl = 120.0 if sess in ("TRADING_AM", "LUNCH_BREAK", "TRADING_PM") else 1800.0
            hit = self._official_flow_ledger_cache.get(cache_key)
            if hit and (time.time() - hit[0]) <= ttl:
                return hit[1]
        tracked_order = [
            "000300", "000688", "399006", "000510", "000905", "000852",
            "000016", "930050", "000010", "000903", "000009", "H30269", "000922",
        ]
        aum_map = self.get_total_passive_aum_by_index()

        # Load review-period features for ADV20 & local close fallback
        feat_map: Dict[str, Dict[str, Any]] = {}
        snap_p = self.index_dir / f"cycle_features_v2_{cycle_id}.parquet"
        if snap_p.exists():
            try:
                fdf = pd.read_parquet(snap_p)
                for r in fdf.to_dict("records"):
                    feat_map[str(r["code"])[:6].zfill(6)] = r
            except Exception:
                pass

        defaults_ff = {
            "000300": 215000.0, "000510": 225000.0, "000905": 62000.0, "000852": 52000.0,
            "000688": 31000.0, "399006": 65000.0, "000903": 128000.0, "930050": 88000.0,
            "000016": 105000.0, "000010": 158000.0, "000009": 34000.0, "H30269": 48000.0,
            "000922": 55000.0,
        }
        weight_maps: Dict[str, Dict[str, float]] = {}
        ff_denom_map: Dict[str, float] = {}
        # Calibrate true index free-float denominator from constituent weights * free-float mcap
        top_weight_codes: List[str] = []
        raw_weights_df: Dict[str, pd.DataFrame] = {}
        for idx_c in tracked_order:
            w_by_code: Dict[str, float] = {}
            try:
                wdf = self.get_index_weights_current(idx_c, allow_network=False)
                if wdf is not None and not wdf.empty:
                    raw_weights_df[idx_c] = wdf
                    for r in wdf.to_dict("records"):
                        c6 = str(r["code"])[:6].zfill(6)
                        w_by_code[c6] = float(r.get("weight_pct") or 0.0)
                    top_weight_codes.extend(wdf.sort_values("weight_pct", ascending=False).head(20)["code"].astype(str).str[:6].tolist())
            except Exception:
                pass
            weight_maps[idx_c] = w_by_code

        active_events = [e for e in events if e.get("action") in ("add", "remove") and e.get("index_code") in tracked_order]
        all_codes = sorted({str(e["code"])[:6].zfill(6) for e in active_events})
        insider_all = self._get_top10_insider_pct_map(list(set(all_codes + top_weight_codes)), cutoff_iso=ref_d)
        local_stats = self._estimate_local_ff_and_adv(list(set(all_codes + top_weight_codes)), ref_d, insider_all)

        for idx_c in tracked_order:
            w_map = weight_maps[idx_c]
            implied_denoms: List[float] = []
            for c6, w_pct in w_map.items():
                if w_pct < 0.25:
                    continue
                ff_c = (local_stats.get(c6) or (0.0, 0.0, 0.0))[0]
                if ff_c <= 0:
                    ff_c = float((feat_map.get(c6) or {}).get("free_float_mcap_yi") or 0.0)
                if ff_c > 10.0:
                    implied_denoms.append(ff_c / (w_pct / 100.0))
            if len(implied_denoms) >= 5:
                med_denom = float(np.median(implied_denoms))
                # Sanity guard against outlier weighting caps
                base_def = defaults_ff.get(idx_c, 60000.0)
                ff_denom_map[idx_c] = float(np.clip(med_denom, base_def * 0.45, base_def * 2.2))
            else:
                ff_denom_map[idx_c] = defaults_ff.get(idx_c, 60000.0)

        live_q: Dict[str, Dict[str, Any]] = {}
        try:
            if all_codes:
                live_q = self.get_live_quotes(all_codes)
        except Exception:
            live_q = {}

        idx_meta_map: Dict[str, Dict[str, Any]] = {}
        for idx_c in tracked_order:
            defn = reg.get(idx_c)
            aum_yi = float((aum_map.get(idx_c) or {}).get("total_passive_aum_yi") or 0.0)
            adds_c = [e for e in events if e["index_code"] == idx_c and e["action"] == "add"]
            rems_c = [e for e in events if e["index_code"] == idx_c and e["action"] == "remove"]
            res_c = [e for e in events if e["index_code"] == idx_c and e["action"] == "reserve"]
            idx_meta_map[idx_c] = {
                "index_code": idx_c,
                "name": defn.name,
                "passive_aum_yi": round(aum_yi, 1),
                "ff_denom_yi": round(ff_denom_map[idx_c], 0),
                "etf_net_flow_5d_yi": float((aum_map.get(idx_c) or {}).get("etf_net_flow_5d_yi") or 0.0),
                "add_count": len(adds_c),
                "remove_count": len(rems_c),
                "reserve_count": len(res_c),
                "single_stock_cap_pct": defn.single_stock_cap_pct,
                "benchmark_etf": defn.benchmark_etf,
            }

        by_code: Dict[str, Dict[str, Any]] = {}
        for ev in active_events:
            c6 = str(ev["code"])[:6].zfill(6)
            idx_c = str(ev["index_code"])
            act = str(ev["action"])
            defn = reg.get(idx_c)
            aum_yi = float((aum_map.get(idx_c) or {}).get("total_passive_aum_yi") or 0.0)
            f_row = feat_map.get(c6) or {}
            q_row = live_q.get(c6) or {}
            loc_ff, loc_adv, loc_px = local_stats.get(c6, (0.0, 0.0, 0.0))

            # Symmetric CSIndex free-float market cap (亿元): live quote + insider exclusion > local PIT > feature map
            q_flt_yi = float(q_row.get("float_mcap_yi") or 0.0)
            q_tot_yi = float(q_row.get("mcap_yi") or 0.0)
            ins_pct = float(insider_all.get(c6, 0.0))
            if q_flt_yi > 0 and q_tot_yi > 0:
                eff_flt_ratio = (q_flt_yi / q_tot_yi) * (1.0 - ins_pct / 100.0 if ins_pct > 0 and q_flt_yi / q_tot_yi > 0.7 else 1.0)
                tiered_ff = FactorLibrary.csindex_free_float_ratio(min(1.0, max(0.01, eff_flt_ratio)))
                ff_yi = q_tot_yi * tiered_ff
            elif loc_ff > 0:
                ff_yi = loc_ff
            else:
                ff_yi = float(f_row.get("free_float_mcap_yi") or 0.0)
            if ff_yi <= 0:
                ff_yi = 120.0

            adv_yi = float(f_row.get("adv20_yi") or 0.0)
            if adv_yi <= 0:
                adv_yi = loc_adv if loc_adv > 0 else max(0.25, float(q_row.get("amount_rmb") or 1e8) / 1e8)

            # Weight estimate: use official constituent weight for removals if present, else symmetric FF ratio
            if act == "remove" and c6 in weight_maps.get(idx_c, {}):
                est_w_pct = float(weight_maps[idx_c][c6])
            else:
                est_w_pct = ff_yi / max(ff_denom_map[idx_c], 1.0) * 100.0
                if defn.single_stock_cap_pct is not None:
                    est_w_pct = min(float(defn.single_stock_cap_pct), est_w_pct)
                est_w_pct = max(0.02, min(10.0, est_w_pct))

            flow_yi = round((est_w_pct / 100.0) * aum_yi * (1.0 if act == "add" else -1.0), 3)
            rec = by_code.setdefault(
                c6,
                {
                    "code": c6,
                    "name": str(q_row.get("name") or ev.get("name") or f_row.get("name") or c6),
                    "current_price": round(float(q_row.get("price") or q_row.get("last_close") or loc_px or f_row.get("signal_price") or f_row.get("close") or 0.0), 2),
                    "adv20_yi": round(adv_yi, 2),
                    "free_float_mcap_yi": round(ff_yi, 1),
                    "gross_inflow_yi": 0.0,
                    "gross_outflow_yi": 0.0,
                    "net_passive_flow_yi": 0.0,
                    "flow_impact_days": 0.0,
                    "inflow_indices": [],
                    "outflow_indices": [],
                    "events": [],
                },
            )
            if act == "add":
                rec["gross_inflow_yi"] = round(rec["gross_inflow_yi"] + flow_yi, 3)
                rec["inflow_indices"].append({"index_code": idx_c, "index_name": defn.name, "weight_pct": round(est_w_pct, 3), "flow_yi": flow_yi})
            else:
                rec["gross_outflow_yi"] = round(rec["gross_outflow_yi"] + abs(flow_yi), 3)
                rec["outflow_indices"].append({"index_code": idx_c, "index_name": defn.name, "weight_pct": round(est_w_pct, 3), "flow_yi": flow_yi})
            rec["events"].append({"index_code": idx_c, "index_name": defn.name, "action": act, "weight_pct": round(est_w_pct, 3), "flow_yi": flow_yi})

        for c6, rec in by_code.items():
            net_f = round(rec["gross_inflow_yi"] - rec["gross_outflow_yi"], 3)
            rec["net_passive_flow_yi"] = net_f
            rec["flow_impact_days"] = round(net_f / max(rec["adv20_yi"], 0.10), 2)
            rec["is_multi_index_overlap"] = len(rec["events"]) >= 2
            in_parts = [f"+{x['index_name']}({x['flow_yi']:+.1f}亿)" for x in sorted(rec["inflow_indices"], key=lambda z: -z["flow_yi"])]
            out_parts = [f"-{x['index_name']}({x['flow_yi']:.1f}亿)" for x in sorted(rec["outflow_indices"], key=lambda z: z["flow_yi"])]
            rec["flow_summary_text"] = " ".join(in_parts + out_parts)
            rec["inflow_indices"].sort(key=lambda z: -z["flow_yi"])
            rec["outflow_indices"].sort(key=lambda z: z["flow_yi"])

        all_recs = list(by_code.values())
        top_inflows = sorted([r for r in all_recs if r["net_passive_flow_yi"] > 0], key=lambda x: (-x["flow_impact_days"], -x["net_passive_flow_yi"]))[:40]
        top_outflows = sorted([r for r in all_recs if r["net_passive_flow_yi"] < 0], key=lambda x: (x["flow_impact_days"], x["net_passive_flow_yi"]))[:40]
        overlaps = sorted([r for r in all_recs if r["is_multi_index_overlap"]], key=lambda x: -abs(x["net_passive_flow_yi"]))

        res = {
            "status": "OK" if events else "EMPTY",
            "cycle_id": cycle_id,
            "announce_date": (cyc.announce_date if cyc else (events[0]["announce_date"] if events else "")),
            "rebalance_close_date": cyc.rebalance_close_date if cyc else "",
            "effective_date": (cyc.effective_date if cyc else (events[0]["effective_date"] if events else "")),
            "total_events": len(events),
            "unique_stocks_impacted": len(by_code),
            "multi_index_overlap_count": len(overlaps),
            "indices_summary": [idx_meta_map[i] for i in tracked_order],
            "top_inflows": top_inflows,
            "top_outflows": top_outflows,
            "by_code": by_code,
        }
        if as_of_date is None:
            self._official_flow_ledger_cache[cache_key] = (time.time(), res)
        return res

    def get_active_index_deletion_shield(self, as_of_date: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        Cross-Index Deletion Risk Shield (#33):
        Returns {code6: risk_meta} for stocks currently under confirmed or imminent passive-index deletion
        selling pressure (official remove events with net outflow <= -0.3亿 from announce through E+2,
        plus clear pre-announce buffer-break candidates).
        """
        from carbon_quant.universes import get_index_registry

        ref_d = (as_of_date or date.today().isoformat())[:10]
        reg = get_index_registry()
        out: Dict[str, Dict[str, Any]] = {}
        try:
            cyc_meta = reg.get_active_or_next_cycle(ref_d)
            cyc_id = str(cyc_meta.get("cycle_id") or "")
            eff_d = str(cyc_meta.get("effective_date") or "")
            ann_d = str(cyc_meta.get("announce_date") or "")
        except Exception:
            return out
        if not cyc_id:
            return out

        eff_plus = (date.fromisoformat(eff_d) + timedelta(days=4)).isoformat() if eff_d else ref_d
        if ref_d <= eff_plus:
            evs = self.get_official_rebalance_events(cyc_id)
            if evs and ref_d >= (ann_d or ""):
                try:
                    ledger = self.compute_official_cross_index_flow_ledger(cyc_id, as_of_date=ref_d)
                    for c6, rec in (ledger.get("by_code") or {}).items():
                        net_f = float(rec.get("net_passive_flow_yi") or 0.0)
                        imp_d = float(rec.get("flow_impact_days") or 0.0)
                        if net_f <= -0.30 and rec.get("outflow_indices"):
                            out[str(c6)[:6].zfill(6)] = {
                                "status": "CONFIRMED_DELETION",
                                "cycle_id": cyc_id,
                                "net_passive_flow_yi": round(net_f, 2),
                                "flow_impact_days": round(imp_d, 2),
                                "summary": str(rec.get("flow_summary_text") or ""),
                                "ev_penalty_pct": round(float(np.clip(abs(imp_d) * 1.4, 1.5, 4.5)), 2),
                                "hard_veto": bool(net_f <= -0.80 or imp_d <= -0.80),
                            }
                except Exception:
                    pass
            # Also check pre-announce borderline buffer break in cached features
            snap_p = self.index_dir / f"cycle_features_v2_{cyc_id}.parquet"
            if snap_p.exists() and not out:
                try:
                    fdf = pd.read_parquet(snap_p)
                    del_mask = ((fdf.get("in_300_before", 0) == 1) & (fdf.get("rank_300", 0) > 360)) | (
                        (fdf.get("in_500_before", 0) == 1) & (fdf.get("rank_500", 0) > 960)
                    )
                    for r in fdf[del_mask].to_dict("records"):
                        c6 = str(r["code"])[:6].zfill(6)
                        out[c6] = {
                            "status": "PRE_ANNOUNCE_RISK_DEL",
                            "cycle_id": cyc_id,
                            "net_passive_flow_yi": -1.0,
                            "flow_impact_days": -0.5,
                            "summary": "预判可能被沪深300/中证500剔除（跌破缓冲区）",
                            "ev_penalty_pct": 1.6,
                            "hard_veto": False,
                        }
                except Exception:
                    pass
        return out

    # ── 6. Passive ETF Tracking Scale / AUM (Local-First) ────────────────────
    def get_index_etf_aum(self, force_refresh: bool = False) -> pd.DataFrame:
        pq_path = self.etf_dir / "etf_aum_latest.parquet"
        hist_path = self.etf_dir / "etf_shares_daily.parquet"
        expected_idxs = set(INDEX_TRACKING_ETFS.keys())
        cached_df = pd.read_parquet(pq_path) if pq_path.exists() else pd.DataFrame()
        if not cached_df.empty and not force_refresh:
            age_hours = (time.time() - pq_path.stat().st_mtime) / 3600.0
            if age_hours < 12.0 and expected_idxs.issubset(set(cached_df["index_code"].astype(str).unique())):
                return cached_df

        today = datetime.now(SHANGHAI_TZ).date()
        recent_candidates = [(today - timedelta(days=i)).isoformat() for i in range(0, 8)]
        df = pd.DataFrame()
        try:
            df = ExchangeETFAdapter.fetch_index_tracking_aum(recent_candidates)
        except Exception:
            df = cached_df.copy()

        if not df.empty and not cached_df.empty:
            # Guard against transient SSE/SZSE 0-share failures overwriting valid historical AUM
            prev_map = cached_df.set_index("etf_code").to_dict("index")
            for idx_r, row_r in df.iterrows():
                if float(row_r.get("aum_yi") or 0.0) <= 0.0 and str(row_r["etf_code"]) in prev_map:
                    prev = prev_map[str(row_r["etf_code"])]
                    if float(prev.get("aum_yi") or 0.0) > 0:
                        df.at[idx_r, "shares_10k"] = float(prev.get("shares_10k") or 0.0)
                        df.at[idx_r, "price"] = float(prev.get("price") or row_r.get("price") or 0.0)
                        df.at[idx_r, "aum_yi"] = float(prev["aum_yi"])
                        df.at[idx_r, "source"] = "preserved_prev_aum"

        if not df.empty:
            df.to_parquet(pq_path, index=False)
            # Persist daily ETF share history for 5d/10d creation/redemption flow momentum (#35)
            try:
                snap_cols = ["date", "index_code", "etf_code", "shares_10k", "price", "aum_yi"]
                valid_df = df[df["aum_yi"] > 0][snap_cols].copy()
                if not valid_df.empty:
                    if hist_path.exists():
                        old_h = pd.read_parquet(hist_path)
                        merged_h = pd.concat([old_h, valid_df], ignore_index=True)
                    else:
                        merged_h = valid_df
                    merged_h = merged_h.drop_duplicates(subset=["date", "index_code", "etf_code"], keep="last").sort_values(["date", "index_code", "etf_code"]).reset_index(drop=True)
                    merged_h.to_parquet(hist_path, index=False)
            except Exception:
                pass
        return df

    def get_total_passive_aum_by_index(self, off_exchange_multiplier: float = 1.18) -> Dict[str, Dict[str, Any]]:
        """
        Returns total passive tracking fund scale (亿元 RMB) per index, including on-exchange ETFs,
        off-exchange ETF feeder & index mutual funds (~18% institutional add-on), documented offshore
        HK tracker baselines, and 5-day/10-day ETF creation/redemption net flows (`etf_shares_daily.parquet`).
        """
        df = self.get_index_etf_aum()
        flow_5d_by_idx: Dict[str, float] = {}
        hist_path = self.etf_dir / "etf_shares_daily.parquet"
        if hist_path.exists():
            try:
                hdf = pd.read_parquet(hist_path)
                if not hdf.empty:
                    hdf = hdf.sort_values(["etf_code", "date"])
                    for idx_c, grp_i in hdf.groupby("index_code"):
                        dates_u = sorted(grp_i["date"].astype(str).unique())
                        if len(dates_u) >= 2:
                            d_now = dates_u[-1]
                            d_prev = dates_u[max(0, len(dates_u) - 6)]
                            g_now = grp_i[grp_i["date"] == d_now].set_index("etf_code")
                            g_prv = grp_i[grp_i["date"] == d_prev].set_index("etf_code")
                            net_flow_yi = 0.0
                            for ec in g_now.index.intersection(g_prv.index):
                                d_sh = float(g_now.at[ec, "shares_10k"]) - float(g_prv.at[ec, "shares_10k"])
                                px_now = float(g_now.at[ec, "price"] or g_prv.at[ec, "price"] or 0.0)
                                net_flow_yi += (d_sh * px_now) / 10000.0
                            flow_5d_by_idx[str(idx_c)] = round(net_flow_yi, 2)
            except Exception:
                pass

        fallbacks: Dict[str, Dict[str, Any]] = {
            "000300": {"etf_aum_yi": 5600.0, "total_passive_aum_yi": 6608.0, "etf_count": 8, "etf_net_flow_5d_yi": 0.0},
            "000510": {"etf_aum_yi": 1850.0, "total_passive_aum_yi": 2183.0, "etf_count": 11, "etf_net_flow_5d_yi": 0.0},
            "000688": {"etf_aum_yi": 2050.0, "total_passive_aum_yi": 2419.0, "etf_count": 4, "etf_net_flow_5d_yi": 0.0},
            "399006": {"etf_aum_yi": 1400.0, "total_passive_aum_yi": 1652.0, "etf_count": 4, "etf_net_flow_5d_yi": 0.0},
            "000905": {"etf_aum_yi": 1150.0, "total_passive_aum_yi": 1357.0, "etf_count": 6, "etf_net_flow_5d_yi": 0.0},
            "000852": {"etf_aum_yi": 950.0, "total_passive_aum_yi": 1121.0, "etf_count": 4, "etf_net_flow_5d_yi": 0.0},
            "000016": {"etf_aum_yi": 550.0, "total_passive_aum_yi": 649.0, "etf_count": 3, "etf_net_flow_5d_yi": 0.0},
            "000010": {"etf_aum_yi": 320.0, "total_passive_aum_yi": 378.0, "etf_count": 4, "etf_net_flow_5d_yi": 0.0},
            "000009": {"etf_aum_yi": 55.0, "total_passive_aum_yi": 65.0, "etf_count": 1, "etf_net_flow_5d_yi": 0.0},
            "930050": {"etf_aum_yi": 380.0, "total_passive_aum_yi": 448.0, "etf_count": 5, "etf_net_flow_5d_yi": 0.0},
            "000903": {"etf_aum_yi": 135.0, "total_passive_aum_yi": 159.0, "etf_count": 2, "etf_net_flow_5d_yi": 0.0},
            "H30269": {"etf_aum_yi": 460.0, "total_passive_aum_yi": 543.0, "etf_count": 3, "etf_net_flow_5d_yi": 0.0},
            "000922": {"etf_aum_yi": 340.0, "total_passive_aum_yi": 401.0, "etf_count": 4, "etf_net_flow_5d_yi": 0.0},
            "HSTECH": {"etf_aum_yi": 1200.0, "total_passive_aum_yi": 2680.0, "etf_count": 6, "offshore_passive_yi": 1250.0, "etf_net_flow_5d_yi": 0.0},
            "931637": {"etf_aum_yi": 320.0, "total_passive_aum_yi": 378.0, "etf_count": 3, "etf_net_flow_5d_yi": 0.0},
            "931573": {"etf_aum_yi": 140.0, "total_passive_aum_yi": 165.0, "etf_count": 3, "etf_net_flow_5d_yi": 0.0},
            "HSI": {"etf_aum_yi": 120.0, "total_passive_aum_yi": 2092.0, "etf_count": 2, "offshore_passive_yi": 1950.0, "etf_net_flow_5d_yi": 0.0},
            "HSCEI": {"etf_aum_yi": 110.0, "total_passive_aum_yi": 810.0, "etf_count": 2, "offshore_passive_yi": 680.0, "etf_net_flow_5d_yi": 0.0},
        }
        if df.empty:
            return fallbacks
        summary: Dict[str, Dict[str, Any]] = {}
        for idx, grp in df.groupby("index_code"):
            idx_s = str(idx)
            etf_sum = float(grp["aum_yi"].sum())
            offshore_yi = float(HK_OFFSHORE_PASSIVE_AUM_YI.get(idx_s, 0.0))
            tot_yi = etf_sum * off_exchange_multiplier + offshore_yi
            summary[idx_s] = {
                "snapshot_date": str(grp["date"].iloc[0]),
                "etf_aum_yi": round(etf_sum, 2),
                "offshore_passive_yi": round(offshore_yi, 2),
                "total_passive_aum_yi": round(tot_yi, 2),
                "etf_net_flow_5d_yi": flow_5d_by_idx.get(idx_s, 0.0),
                "etf_count": int(len(grp)),
                "top_etfs": grp.sort_values("aum_yi", ascending=False)[["etf_code", "etf_name", "aum_yi"]].to_dict("records"),
            }
        for k, v in fallbacks.items():
            if k not in summary:
                summary[k] = v
        return summary

    # ── 6b. Quarterly Active Mutual Fund Crowding (Strict PIT + SQLite 7d Cache) ──
    @staticmethod
    def latest_published_fund_quarter(as_of_date: Optional[str] = None) -> str:
        """
        Returns the most recent Chinese mutual fund quarterly report date strictly published
        on or before `as_of_date` (zero look-ahead):
          - Q1 (03-31): published by Apr 25 -> safe from May 1
          - Q2 (06-30): published by Aug 31 -> safe from Sep 1
          - Q3 (09-30): published by Oct 28 -> safe from Nov 1
          - Q4 (12-31): published by Jan 25 -> safe from Feb 1
        """
        d = date.fromisoformat((as_of_date or date.today().isoformat())[:10])
        y, m = d.year, d.month
        if m >= 11:
            return f"{y}-09-30"
        if m >= 9:
            return f"{y}-06-30"
        if m >= 5:
            return f"{y}-03-31"
        if m >= 2:
            return f"{y - 1}-12-31"
        return f"{y - 1}-09-30"

    def get_mutual_fund_crowding_batch(
        self,
        codes: Iterable[str],
        as_of_date: Optional[str] = None,
        allow_fetch: bool = True,
        ttl_days: int = 7,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Local-first SQLite-cached lookup of quarterly Active Mutual Fund vs Passive ETF float ownership %.
        Only triggers throttled Eastmoney `em_get` batch fetch for codes absent or older than `ttl_days`.
        """
        rpt_date = self.latest_published_fund_quarter(as_of_date)
        clean_codes = sorted({str(c).strip()[:6] for c in codes if len(str(c).strip()) >= 6 and str(c).strip()[:6].isdigit()})
        if not clean_codes:
            return {}

        now_utc = datetime.now(timezone.utc)
        out: Dict[str, Dict[str, Any]] = {}
        missing: List[str] = []

        conn = self._connect()
        try:
            placeholders = ",".join("?" for _ in clean_codes)
            rows = conn.execute(
                f"SELECT * FROM fund_crowding_cache WHERE report_date=? AND code IN ({placeholders})",
                [rpt_date, *clean_codes],
            ).fetchall()
            cached_map = {str(r["code"]): dict(r) for r in rows}
        finally:
            conn.close()

        for c in clean_codes:
            rec = cached_map.get(c)
            fresh = False
            if rec and rec.get("fund_hhi") is not None:
                try:
                    dt_f = datetime.fromisoformat(str(rec["fetched_at"]).replace("Z", "+00:00"))
                    fresh = (now_utc - dt_f).total_seconds() <= ttl_days * 86400
                except Exception:
                    fresh = False
            if fresh and rec:
                out[c] = rec
            else:
                missing.append(c)

        if missing and allow_fetch:
            try:
                fetched = SinaEastmoneyAdapter.fetch_mutual_fund_crowding_batch(missing, rpt_date)
                now_iso = now_utc.isoformat()
                with self._db_lock:
                    conn = self._connect()
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        for c, rec in fetched.items():
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO fund_crowding_cache (
                                    code, report_date, active_fund_float_pct, passive_etf_float_pct,
                                    total_fund_float_pct, active_fund_count, total_fund_count,
                                    fund_cr3_pct, fund_hhi, top1_company_name, top1_company_float_pct,
                                    top1_company_share_pct, heavy_fund_count, max_netasset_ratio, fetched_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    c,
                                    rpt_date,
                                    float(rec["active_fund_float_pct"]),
                                    float(rec["passive_etf_float_pct"]),
                                    float(rec["total_fund_float_pct"]),
                                    int(rec["active_fund_count"]),
                                    int(rec["total_fund_count"]),
                                    float(rec.get("fund_cr3_pct", 0.0)),
                                    float(rec.get("fund_hhi", 0.0)),
                                    str(rec.get("top1_company_name", "")),
                                    float(rec.get("top1_company_float_pct", 0.0)),
                                    float(rec.get("top1_company_share_pct", 0.0)),
                                    int(rec.get("heavy_fund_count", 0)),
                                    float(rec.get("max_netasset_ratio", 0.0)),
                                    now_iso,
                                ),
                            )
                            out[c] = {**rec, "fetched_at": now_iso}
                        conn.commit()
                    except Exception:
                        conn.rollback()
                        raise
                    finally:
                        conn.close()
                # For any missing codes skipped by a failed batch, preserve stale cache rather than writing zeros
                for c in missing:
                    if c not in fetched and c in cached_map:
                        out[c] = cached_map[c]
            except Exception:
                # Fallback to stale cached rows if network unavailable
                for c in missing:
                    if c in cached_map:
                        out[c] = cached_map[c]

        return out

    # ── 7. Live Quotes with Short TTL Cache ──────────────────────────────────
    def get_live_quotes(self, codes: Iterable[str], is_index: bool = False) -> Dict[str, Dict[str, Any]]:
        ttl = float(self.settings.raw.get("data", {}).get("cache_ttl_quotes_sec", 30))
        try:
            sess = self.resolve_action_trading_context().get("market_session")
            if sess not in ("PRE_OPEN", "TRADING_AM", "LUNCH_BREAK", "TRADING_PM"):
                ttl = max(ttl, 900.0)
        except Exception:
            pass
        now = time.time()
        out: Dict[str, Dict[str, Any]] = {}
        missing: List[str] = []
        for c in codes:
            ck = f"{'idx:' if is_index else 'stk:'}{c}"
            hit = self._quote_mem_cache.get(ck)
            if hit and (now - hit[0]) <= ttl:
                out[c] = hit[1]
            else:
                missing.append(c)
        if missing:
            fetched = TencentAdapter.fetch_quotes(missing, is_index=is_index)
            for k, v in fetched.items():
                self._quote_mem_cache[f"{'idx:' if is_index else 'stk:'}{k}"] = (now, v)
                out[k] = v
        return out

    # ── 8. Pre-Computed Recommendation Cache (Instant Web Read) ──────────────
    @staticmethod
    def make_recommendation_cache_key(
        selection_mode: str,
        indices_key: str,
        enable_companion: bool,
        top_k: int,
    ) -> str:
        return f"{selection_mode}|{indices_key}|{1 if enable_companion else 0}|{int(top_k)}"

    def upsert_recommendation_cache(
        self,
        selection_mode: str,
        indices_key: str,
        enable_companion: bool,
        top_k: int,
        weights_version_id: str,
        trigger_reason: str,
        market_session: str,
        compute_ms: float,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        ck = self.make_recommendation_cache_key(selection_mode, indices_key, enable_companion, top_k)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._db_lock:
            conn = self._connect()
            try:
                conn.isolation_level = None
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO recommendation_cache (
                        cache_key, selection_mode, indices_key, enable_companion, top_k,
                        weights_version_id, trigger_reason, market_session, compute_ms,
                        payload_json, generated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ck,
                        selection_mode,
                        indices_key,
                        1 if enable_companion else 0,
                        int(top_k),
                        str(weights_version_id),
                        str(trigger_reason),
                        str(market_session),
                        round(float(compute_ms), 1),
                        json.dumps(payload, ensure_ascii=False),
                        now_iso,
                    ),
                )
                # Purge strictly older smaller/equal top_k rows for the same view so stale smaller keys never linger
                conn.execute(
                    """
                    DELETE FROM recommendation_cache
                    WHERE selection_mode=? AND indices_key=? AND enable_companion=?
                      AND top_k <= ? AND cache_key != ? AND generated_at < ?
                    """,
                    (
                        selection_mode,
                        indices_key,
                        1 if enable_companion else 0,
                        int(top_k),
                        ck,
                        now_iso,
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
        return {"cache_key": ck, "generated_at": now_iso, "compute_ms": round(float(compute_ms), 1)}

    def get_recommendation_cache(
        self,
        selection_mode: str,
        indices_key: str,
        enable_companion: bool,
        top_k: int,
    ) -> Optional[Dict[str, Any]]:
        ck = self.make_recommendation_cache_key(selection_mode, indices_key, enable_companion, top_k)
        conn = self._connect()
        try:
            # Always pick the freshest superset snapshot (top_k >= requested) so an older smaller-top_k row never shadows a fresher one
            row = conn.execute(
                """
                SELECT * FROM recommendation_cache
                WHERE selection_mode=? AND indices_key=? AND enable_companion=? AND top_k >= ?
                ORDER BY generated_at DESC, top_k DESC LIMIT 1
                """,
                (selection_mode, indices_key, 1 if enable_companion else 0, int(top_k)),
            ).fetchone()
            if row is None:
                row = conn.execute("SELECT * FROM recommendation_cache WHERE cache_key=?", (ck,)).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["payload"] = json.loads(d.pop("payload_json"))
            return d
        finally:
            conn.close()

    def list_recommendation_cache_meta(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT cache_key, selection_mode, indices_key, enable_companion, top_k,
                       weights_version_id, trigger_reason, market_session, compute_ms, generated_at
                FROM recommendation_cache
                ORDER BY generated_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_portfolio_revision_stamp(self) -> str:
        """Fast (<0.5ms) SQLite revision stamp covering only portfolio/track tables."""
        specs = (
            ("portfolio_positions", "updated_at"),
            ("portfolio_cash_locks", "created_at"),
            ("autopilot_trades", "created_at"),
            ("autopilot_nav_daily", "updated_at"),
            ("strategy_track_positions", "updated_at"),
            ("strategy_track_trades", "created_at"),
            ("strategy_track_nav_daily", "updated_at"),
        )
        parts: List[str] = []
        conn = self._connect()
        try:
            for tbl, col in specs:
                try:
                    row = conn.execute(f"SELECT COUNT(*), COALESCE(MAX({col}), '') FROM {tbl}").fetchone()
                    parts.append(f"{row[0]}:{row[1]}" if row else "0:")
                except Exception:
                    parts.append("err")
        finally:
            conn.close()
        return "|".join(parts)

    def get_overview_revision_stamp(self) -> str:
        """Fast (<0.5ms) SQLite revision stamp covering announcements, official events, active weights, and scorecards."""
        parts: List[str] = []
        conn = self._connect()
        try:
            queries = (
                "SELECT COUNT(*), COALESCE(MAX(publish_date), '') FROM index_announcements",
                "SELECT COUNT(*), COALESCE(MAX(fetched_at), '') FROM official_rebalance_events",
                "SELECT COUNT(*), COALESCE(MAX(version_id), '') FROM model_weights WHERE is_active=1",
                "SELECT COUNT(*), COALESCE(MAX(updated_at), '') FROM strategy_scores",
            )
            for sql in queries:
                try:
                    row = conn.execute(sql).fetchone()
                    parts.append(f"{row[0]}:{row[1]}" if row else "0:")
                except Exception:
                    parts.append("err")
        finally:
            conn.close()
        return "|".join(parts)

    # ── 9. Per-Stock Score History Ledger (Score Trajectory & Change Audit) ──
    @staticmethod
    def _normalize_score_snap_slot(snap_time_bj: Optional[str] = None) -> Tuple[str, str]:
        """Normalizes a Beijing timestamp to a clean trajectory bucket (`YYYY-MM-DD HH:MM`, aligned to checkpoints or half-hour)."""
        if snap_time_bj:
            s = str(snap_time_bj).strip()
            if len(s) == 10:
                return f"{s} 15:00", s
            if len(s) >= 16:
                return s[:16], s[:10]
        dt_bj = datetime.now(timezone.utc).astimezone(SHANGHAI_TZ)
        d_iso = dt_bj.strftime("%Y-%m-%d")
        hhmm = dt_bj.hour * 100 + dt_bj.minute
        if hhmm < 1000:
            slot_hm = "09:45"
        elif hhmm < 1100:
            slot_hm = "10:30"
        elif hhmm < 1300:
            slot_hm = "11:35"
        elif hhmm < 1410:
            slot_hm = "13:30"
        elif hhmm < 1500:
            slot_hm = "14:30"
        elif hhmm < 1615:
            slot_hm = "15:15"
        else:
            slot_hm = "16:20"
        return f"{d_iso} {slot_hm}", d_iso

    def record_score_snapshots(
        self,
        strategy_group: str,
        rows: Iterable[Dict[str, Any]],
        snap_time_bj: Optional[str] = None,
    ) -> int:
        """Persists a batch of per-stock unified scores + prices + factor drivers for trajectory UI."""
        grp = str(strategy_group).strip()
        slot_bj, d_iso = self._normalize_score_snap_slot(snap_time_bj)
        payload: List[Tuple[Any, ...]] = []
        for r in rows:
            code = str(r.get("code") or "").strip().upper()
            if not code:
                continue
            sc = float(r.get("score_100") if r.get("score_100") is not None else (r.get("final_score") or r.get("quant_score") or 0.0))
            if sc <= 0:
                continue
            payload.append(
                (
                    grp,
                    code,
                    str(r.get("name") or code),
                    slot_bj,
                    d_iso,
                    round(sc, 2),
                    round(float(r.get("expected_excess_pct") or r.get("expected_return_pct") or r.get("expected_10d_excess_pct") or 0.0), 2),
                    round(float(r.get("price") or r.get("current_price") or r.get("close") or 0.0), 3),
                    int(r.get("rank_pos") or r.get("rank") or r.get("slot") or 999),
                    str(r.get("reason_brief") or "")[:240],
                )
            )
        if not payload:
            return 0
        cutoff_prune = (date.today() - timedelta(days=45)).isoformat()
        with self._db_lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO stock_score_history (
                        strategy_group, code, name, snap_time_bj, snap_date,
                        score_100, expected_excess_pct, price, rank_pos, reason_brief
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    payload,
                )
                conn.execute("DELETE FROM stock_score_history WHERE snap_date < ?", (cutoff_prune,))
                conn.commit()
            finally:
                conn.close()
        return len(payload)

    def get_score_history_batch(
        self,
        strategy_group: str,
        codes: Iterable[str],
        limit_per_code: int = 16,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Returns compact score-change telemetry + time-series trajectory for each requested code:
          - `score_delta_prev`: change vs previous snapshot
          - `score_delta_span`: change vs earliest snapshot in window
          - `price_delta_span_pct`: price % change over the same window
          - `trend_code`: 'UP' | 'DOWN' | 'FLAT'
          - `history`: chronological list of `{t, date, score, ev, price, rank, reason}`
        """
        clean_codes = list(dict.fromkeys(str(c).strip().upper() for c in codes if str(c).strip()))
        if not clean_codes:
            return {}
        grp = str(strategy_group).strip()
        by_code: Dict[str, List[Dict[str, Any]]] = {c: [] for c in clean_codes}
        with self._db_lock:
            conn = self._connect()
            try:
                ph = ",".join("?" for _ in clean_codes)
                rows = conn.execute(
                    f"""
                    SELECT code, name, snap_time_bj, snap_date, score_100, expected_excess_pct, price, rank_pos, reason_brief
                    FROM stock_score_history
                    WHERE strategy_group=? AND code IN ({ph})
                    ORDER BY code ASC, snap_time_bj ASC
                    """,
                    [grp, *clean_codes],
                ).fetchall()
            finally:
                conn.close()

        for r in rows:
            by_code[str(r["code"])].append(
                {
                    "t": str(r["snap_time_bj"])[5:],  # '11-25 11:35'
                    "full_t": str(r["snap_time_bj"]),
                    "date": str(r["snap_date"]),
                    "score": round(float(r["score_100"]), 2),
                    "ev": round(float(r["expected_excess_pct"] or 0.0), 2),
                    "price": round(float(r["price"] or 0.0), 3),
                    "rank": int(r["rank_pos"] or 999),
                    "reason": str(r["reason_brief"] or ""),
                }
            )

        out: Dict[str, Dict[str, Any]] = {}
        for c, pts in by_code.items():
            pts = pts[-max(2, int(limit_per_code)) :]
            if not pts:
                continue
            cur = pts[-1]
            # Find previous point from an earlier date if available for daily change, plus immediate previous point
            prev = pts[-2] if len(pts) >= 2 else None
            first = pts[0]
            delta_prev = round(cur["score"] - prev["score"], 2) if prev else 0.0
            delta_span = round(cur["score"] - first["score"], 2) if len(pts) >= 2 else 0.0
            px_delta_span = (
                round((cur["price"] / first["price"] - 1.0) * 100.0, 2)
                if (len(pts) >= 2 and first["price"] > 0 and cur["price"] > 0)
                else 0.0
            )
            px_delta_prev = (
                round((cur["price"] / prev["price"] - 1.0) * 100.0, 2)
                if (prev and prev["price"] > 0 and cur["price"] > 0)
                else 0.0
            )
            # Compare against prior day's last point if multiple intraday points exist today
            prior_day_pts = [p for p in pts[:-1] if p["date"] < cur["date"]]
            ref_day = prior_day_pts[-1] if prior_day_pts else prev
            delta_1d = round(cur["score"] - ref_day["score"], 2) if ref_day else 0.0

            ref_d = delta_1d if abs(delta_1d) >= 0.05 else delta_span
            if ref_d >= 0.15:
                trend_code, trend_label = "UP", "↗ 走强"
            elif ref_d <= -0.15:
                trend_code, trend_label = "DOWN", "↘ 回落"
            else:
                trend_code, trend_label = "FLAT", "→ 持平"

            out[c] = {
                "strategy_group": grp,
                "code": c,
                "points_count": len(pts),
                "latest_score": cur["score"],
                "prev_score": prev["score"] if prev else cur["score"],
                "prev_time": prev["t"] if prev else cur["t"],
                "ref_day_score": ref_day["score"] if ref_day else cur["score"],
                "ref_day_time": ref_day["t"] if ref_day else cur["t"],
                "score_delta_prev": delta_prev,
                "score_delta_1d": delta_1d,
                "score_delta_span": delta_span,
                "span_start_time": first["t"],
                "price_delta_prev_pct": px_delta_prev,
                "price_delta_span_pct": px_delta_span,
                "trend_code": trend_code,
                "trend_label": trend_label,
                "history": pts,
            }
        return out

    def storage_summary(self) -> Dict[str, Any]:
        conn = self._connect()
        try:
            audits_by_status = dict(
                conn.execute("SELECT status, count(*) FROM data_quality_audit GROUP BY status").fetchall()
            )
            ann_cnt = conn.execute("SELECT count(*) FROM index_announcements").fetchone()[0]
            bt_cnt = conn.execute("SELECT count(*) FROM backtest_runs").fetchone()[0]
            exp_cnt = conn.execute("SELECT count(*) FROM explorer_tasks").fetchone()[0]
        finally:
            conn.close()

        eq_file = self.equity_dir / "shares_history.parquet"
        eq_stocks = int(pd.read_parquet(eq_file)["code"].nunique()) if eq_file.exists() else 0
        legacy_daily_cnt = 0
        if self.legacy_var_dir and (self.legacy_var_dir / "daily").exists():
            legacy_daily_cnt = len(list((self.legacy_var_dir / "daily").glob("*.parquet")))
            if (self.legacy_var_dir / "shares.parquet").exists():
                eq_stocks = max(eq_stocks, 5300)
        return {
            "data_dir": str(self.data_dir),
            "cached_market_daily_days": len(list(self.market_daily_dir.glob("*.parquet"))),
            "cached_kline_series": len(list(self.klines_dir.glob("*.parquet"))) + legacy_daily_cnt,
            "server_var_daily_parquet_files": legacy_daily_cnt,
            "cached_index_snapshots": len(list(self.index_dir.glob("*.parquet"))),
            "cached_equity_structure_stocks": eq_stocks,
            "quality_audits_by_status": audits_by_status,
            "csindex_announcements_cached": ann_cnt,
            "backtest_runs_stored": bt_cnt,
            "explorer_tasks_stored": exp_cnt,
        }


_HUB_SINGLETON: Optional[DataHub] = None


def get_data_hub() -> DataHub:
    global _HUB_SINGLETON
    if _HUB_SINGLETON is None:
        _HUB_SINGLETON = DataHub()
    return _HUB_SINGLETON
