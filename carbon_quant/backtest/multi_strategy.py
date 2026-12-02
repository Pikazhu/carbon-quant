from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from carbon_quant.backtest.engine import IndexRebalanceBacktestEngine
from carbon_quant.backtest.metrics import compute_deflated_sharpe_ratio
from carbon_quant.config import AppSettings, get_settings
from carbon_quant.data.hub import DataHub, get_data_hub


def compute_unified_strategy_score(
    period_excess_rets: List[float],
    period_net_rets: List[float],
    hold_days: float,
    sample_size: int,
    recent_excess_mean: Optional[float] = None,
    n_trials: int = 1,
    plateau_bonus: float = 0.0,
) -> Dict[str, Any]:
    """
    Universal, apples-to-apples institutional strategy scoring across heterogeneous strategies
    (semi-annual index rebalance, semi-annual weight tier-up, event-driven PEAD/Chip, monthly factors).
    Uses period-clustered (monthly / quarterly / cycle) returns to avoid correlated-event t-stat inflation!
    """
    ex_arr = np.array([float(x) for x in period_excess_rets if math.isfinite(x)], dtype=float)
    net_arr = np.array([float(x) for x in period_net_rets if math.isfinite(x)], dtype=float)
    n_per = len(ex_arr)
    if n_per < 3 or sample_size < 10:
        return {
            "scientific_score": 15.0,
            "excess_per_period_pct": 0.0,
            "net_per_period_pct": 0.0,
            "excess_capital_annualized_pct": 0.0,
            "active_capital_annualized_pct": 0.0,
            "t_stat": 0.0,
            "information_ratio": 0.0,
            "deflated_sharpe_prob": 0.50,
            "oos_win_rate_pct": 0.0,
            "worst_period_pct": 0.0,
            "max_excess_drawdown_pct": 0.0,
            "periods_count": n_per,
            "sample_size": sample_size,
            "hold_days": hold_days,
        }

    mean_ex = float(np.mean(ex_arr))
    std_ex = float(np.std(ex_arr, ddof=1))
    mean_net = float(np.mean(net_arr)) if len(net_arr) else mean_ex
    t_stat = (mean_ex / (std_ex / math.sqrt(n_per))) if std_ex > 1e-8 else 0.0
    sr_per = (mean_ex / std_ex) if std_ex > 1e-8 else 0.0
    # Annualize conservatively by active capital periods/year (capped at 252/hold_days)
    periods_per_yr = min(252.0 / max(hold_days, 2.0), max(2.0, float(n_per) / 9.5))
    ir = sr_per * math.sqrt(periods_per_yr)
    dsr = compute_deflated_sharpe_ratio(ex_arr, sr_per, n_trials=n_trials)

    win_rate = float(np.mean(ex_arr > 0)) * 100.0
    worst_per = float(np.min(net_arr)) * 100.0 if len(net_arr) else float(np.min(ex_arr)) * 100.0
    eq_ex = np.cumprod(1.0 + np.clip(ex_arr, -0.5, 1.0))
    ex_dd = (eq_ex - np.maximum.accumulate(eq_ex)) / np.maximum.accumulate(eq_ex)
    max_ex_dd = float(np.min(ex_dd)) * 100.0

    # Active capital annualized return over actual deployed holding days
    ex_cap_ann = ((1.0 + max(-0.5, mean_ex)) ** (252.0 / max(hold_days, 2.0)) - 1.0) * 100.0
    net_cap_ann = ((1.0 + max(-0.5, mean_net)) ** (252.0 / max(hold_days, 2.0)) - 1.0) * 100.0

    # Composite 0-100 Scientific Score:
    #   - Statistical significance (clustered t-stat, max 30 pts)
    #   - Capital efficiency (log-dampened excess ROCE, max 24 pts)
    #   - Consistency (period win rate, max 20 pts)
    #   - Multiple-testing survival (DSR prob, max 16 pts)
    #   - Recent regime health (2023-2026 still positive?, +/- 8 pts)
    #   - Tail risk penalty (worst period & excess max drawdown)
    t_term = 30.0 * (1.0 / (1.0 + math.exp(-0.75 * (t_stat - 1.2))))
    roce_term = 11.0 * math.copysign(math.log1p(abs(ex_cap_ann) / 12.0), ex_cap_ann)
    roce_term = max(-18.0, min(24.0, roce_term))
    win_term = 20.0 * (win_rate / 100.0)
    dsr_term = 16.0 * dsr
    rec_term = 0.0
    if recent_excess_mean is not None and math.isfinite(recent_excess_mean):
        rec_term = 6.0 if recent_excess_mean > 0.002 else (-8.0 if recent_excess_mean < -0.002 else 0.0)
    # Calibrated tail-risk penalty (capped so 10-year 120-month series aren't unfairly crushed vs 17-cycle series)
    dd_pen = min(
        18.0,
        0.45 * max(0.0, abs(max_ex_dd) - 8.0) + 0.40 * max(0.0, abs(min(0.0, worst_per)) - 5.0),
    )
    sample_pen = 0.0 if sample_size >= 40 else (40 - sample_size) * 0.25

    sci_score = max(5.0, min(98.0, t_term + roce_term + win_term + dsr_term + rec_term - dd_pen - sample_pen + plateau_bonus))

    return {
        "scientific_score": round(sci_score, 2),
        "excess_per_period_pct": round(mean_ex * 100.0, 3),
        "net_per_period_pct": round(mean_net * 100.0, 3),
        "excess_capital_annualized_pct": round(max(-95.0, min(500.0, ex_cap_ann)), 2),
        "active_capital_annualized_pct": round(max(-95.0, min(500.0, net_cap_ann)), 2),
        "t_stat": round(t_stat, 2),
        "information_ratio": round(ir, 3),
        "deflated_sharpe_prob": dsr,
        "oos_win_rate_pct": round(win_rate, 1),
        "oos_cycle_win_rate": round(win_rate, 1),
        "worst_period_pct": round(worst_per, 2),
        "max_excess_drawdown_pct": round(max_ex_dd, 2),
        "recent_2023_2026_excess_pct": round(recent_excess_mean * 100.0, 3) if recent_excess_mean is not None else None,
        "periods_count": n_per,
        "sample_size": int(sample_size),
        "hold_days": round(float(hold_days), 1),
    }


class MultiStrategyBacktester:
    """
    Fast In-Memory Multi-Strategy Scientific Backtest & Parameter-Sweep Engine.
    Caches compact daily panels & event tables per process so 3 parallel worker processes
    can systematically test hundreds/thousands of parameter configurations across ALL 5 strategies
    without redundant disk I/O.
    """

    ROUNDTRIP_COST = 0.0024  # 24 bps realistic A-share RT cost (5bps stamp + 3bps comm + 16bps slippage)

    def __init__(self, settings: Optional[AppSettings] = None, hub: Optional[DataHub] = None) -> None:
        self.settings = settings or get_settings()
        self.hub = hub or get_data_hub()
        self.csi_bt = IndexRebalanceBacktestEngine(self.settings, self.hub)

        # Lazy in-memory caches per worker process
        self._open_days: Optional[List[str]] = None
        self._day_to_idx: Optional[Dict[str, int]] = None
        self._bench_bars: Dict[str, Dict[str, Dict[str, float]]] = {}
        self._stk_bars: Dict[str, Optional[pd.DataFrame]] = {}
        self._lockup_df: Optional[pd.DataFrame] = None
        self._holder_df: Optional[pd.DataFrame] = None
        self._pead_base_df: Optional[pd.DataFrame] = None
        self._cs_panel: Optional[Dict[str, Any]] = None
        self._csi1000_events: Optional[pd.DataFrame] = None
        self._div_fcf_snaps: Optional[Dict[str, Any]] = None
        self._hstech_cache: Optional[Dict[str, Any]] = None
        self._futures_cache: Optional[Dict[str, Any]] = None

    def _ensure_calendar_and_bench(self) -> Tuple[List[str], Dict[str, int]]:
        if self._open_days is None:
            self._open_days = self.hub.get_trading_days("2015-01-01", "2026-12-31")
            self._day_to_idx = {d: i for i, d in enumerate(self._open_days)}
        if not self._bench_bars and self.hub.has_var_warehouse():
            assert self.hub.legacy_var_dir is not None
            for idx_c in ("000300", "000905", "000852"):
                p = self.hub.legacy_var_dir / "daily" / f"{idx_c}.SH.parquet"
                if p.exists():
                    df = pd.read_parquet(p, columns=["date", "open", "close", "preclose"])
                    df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                    self._bench_bars[idx_c] = df.set_index("dstr")[["open", "close", "preclose"]].to_dict("index")
        return self._open_days, self._day_to_idx or {}

    def _get_stk_df(self, code_full: str) -> Optional[pd.DataFrame]:
        if code_full not in self._stk_bars:
            if not self.hub.has_var_warehouse():
                self._stk_bars[code_full] = None
                return None
            assert self.hub.legacy_var_dir is not None
            p = self.hub.legacy_var_dir / "daily" / f"{code_full}.parquet"
            if not p.exists():
                self._stk_bars[code_full] = None
            else:
                df = pd.read_parquet(p, columns=["date", "open", "low", "close", "preclose", "amount", "is_st"])
                df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                self._stk_bars[code_full] = df.set_index("dstr")
        return self._stk_bars[code_full]

    @staticmethod
    def _chain_close_ret(df_s: Optional[pd.DataFrame], days: List[str]) -> Optional[float]:
        if df_s is None or not days:
            return None
        cum = 1.0
        hits = 0
        for d in days:
            if d in df_s.index:
                r = df_s.loc[d]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                pc = float(r["preclose"])
                cl = float(r["close"])
                if pc > 0 and cl > 0:
                    cum *= max(0.75, min(1.25, cl / pc))
                    hits += 1
        return (cum - 1.0) if hits > 0 else None

    @staticmethod
    def _chain_bench_ret(bench_map: Dict[str, Dict[str, float]], days: List[str]) -> float:
        cum = 1.0
        for d in days:
            r = bench_map.get(d)
            if r and r["preclose"] > 0 and r["close"] > 0:
                cum *= r["close"] / r["preclose"]
        return cum - 1.0

    # ── 1. CSI Index Rebalance ───────────────────────────────────────────────
    def backtest_csi_rebalance(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        bt_res = self.csi_bt.run_backtest(
            window_mode=cfg.get("window_mode", "pre_announce_ambush"),
            selection_mode=cfg.get("selection_mode", "balanced"),
            model_type=cfg.get("model_type", "ensemble"),
            target_indices=tuple(cfg.get("target_indices", ["000300"])),
            top_n_per_index=int(cfg.get("top_n_per_index", 12)),
            prob_min=float(cfg.get("prob_min", 0.55)),
            prob_max=float(cfg.get("prob_max", 0.99)),
            entry_offset_days=int(cfg.get("entry_offset_days", 6)),
            early_exit_days=int(cfg.get("early_exit_days", 0)),
            stop_loss_pct=float(cfg.get("stop_loss_pct", -7.5)),
            portfolio_capital_yi=float(cfg.get("portfolio_capital_yi", 0.02)),
            custom_factor_weights=cfg.get("custom_factor_weights"),
            n_trials_context=n_trials,
            persist=False,
        )
        cycs = bt_res.get("cycle_breakdown") or []
        per_ex = [float(c["cycle_excess_pct"]) / 100.0 for c in cycs]
        per_net = [float(c["cycle_return_pct"]) / 100.0 for c in cycs]
        rec_ex = [float(c["cycle_excess_pct"]) / 100.0 for c in cycs if str(c["cycle_id"]) >= "2023-06"]
        hold_d = float(bt_res["metrics"].get("avg_holding_days") or 12.0)
        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=hold_d,
            sample_size=int(bt_res["metrics"].get("total_trades") or 0),
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "csi_index_rebalance",
            "metrics": {**bt_res["metrics"], **uni},
            "verdict": bt_res["verdict"],
            "cycle_breakdown": cycs,
            "scientific_score": uni["scientific_score"],
        }

    # ── 2. Index Free-Float Weight Tier-Up (2017-2026, 19 Semi-Annual Cycles) ─
    def backtest_index_weight_adjust(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse():
            return {"strategy_id": "index_weight_adjust", "metrics": {}, "scientific_score": 20.0}
        open_days, day_to_idx = self._ensure_calendar_and_bench()
        assert self.hub.legacy_var_dir is not None

        if self._lockup_df is None:
            lu_dir = self.hub.legacy_var_dir / "em" / "lockup"
            files = sorted(lu_dir.glob("*.parquet"))
            frames = [
                pd.read_parquet(f, columns=["code", "FREE_DATE", "BATCH_HOLDER_NUM", "TOTALSHARES_RATIO", "FREE_SHARES_TYPE"])
                for f in files
            ]
            lu = pd.concat(frames, ignore_index=True)
            lu["fd"] = pd.to_datetime(lu["FREE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
            lu["holders"] = pd.to_numeric(lu["BATCH_HOLDER_NUM"], errors="coerce").fillna(1.0).clip(lower=1.0)
            lu["ratio"] = pd.to_numeric(lu["TOTALSHARES_RATIO"], errors="coerce").fillna(0.0)
            lu["avg_per_holder"] = lu["ratio"] / lu["holders"]
            lu["is_inst_type"] = lu["FREE_SHARES_TYPE"].astype(str).str.contains("机构|配售|激励", na=False)
            self._lockup_df = lu.dropna(subset=["fd"]).copy()

        lu = self._lockup_df
        im = pd.read_parquet(self.hub.legacy_var_dir / "index_members.parquet")
        im["s_str"] = pd.to_datetime(im["start"], errors="coerce").dt.strftime("%Y-%m-%d")
        im["e_str"] = pd.to_datetime(im["end"], errors="coerce").dt.strftime("%Y-%m-%d")
        semi_effs = sorted(
            [d for d, cnt in im[im["index"] == "000300"].groupby("s_str").size().items() if cnt >= 8 and d >= "2016-12-01"]
        )

        target_indices = tuple(cfg.get("target_indices", ["000300", "000905"]))
        entry_before_e0 = int(cfg.get("entry_before_e0", 5))
        exit_before_e0 = int(cfg.get("exit_before_e0", 0))
        min_unlock_ratio = float(cfg.get("min_unlock_ratio", 0.06))
        max_avg_holder_pct = float(cfg.get("max_avg_holder_pct", 0.05))
        dispersed_only = bool(cfg.get("dispersed_only", True))
        min_digest_days = int(cfg.get("min_digest_days", 10))
        min_holders = int(cfg.get("min_holders", 2))

        if entry_before_e0 <= exit_before_e0:
            return {"strategy_id": "index_weight_adjust", "metrics": {}, "scientific_score": 10.0}

        hold_days = entry_before_e0 - exit_before_e0
        per_ex: List[float] = []
        per_net: List[float] = []
        rec_ex: List[float] = []
        cycle_breakdown: List[Dict[str, Any]] = []
        total_events = 0

        for i_eff in range(1, len(semi_effs)):
            eff = semi_effs[i_eff]
            prev_eff = semi_effs[i_eff - 1]
            e_i = day_to_idx.get(eff)
            p_i = day_to_idx.get(prev_eff)
            if e_i is None or p_i is None:
                continue
            reb0 = e_i - 1
            d_pre = open_days[e_i - 2]
            win_s = open_days[max(0, p_i - 15)]
            win_e = open_days[max(0, reb0 - max(min_digest_days, entry_before_e0 + 2))]
            sub_lu = lu[(lu["fd"] >= win_s) & (lu["fd"] <= win_e) & (lu["ratio"] >= 0.02)]
            if sub_lu.empty:
                continue

            if dispersed_only:
                disp_mask = ((sub_lu["avg_per_holder"] < max_avg_holder_pct) & (sub_lu["holders"] >= min_holders)) | (
                    (sub_lu["holders"] >= 5) & sub_lu["is_inst_type"]
                )
                sub_lu = sub_lu[disp_mask]
            if sub_lu.empty:
                continue

            trade_days = open_days[reb0 - entry_before_e0 + 1 : reb0 - exit_before_e0 + 1]
            cyc_nets, cyc_exs = [], []

            for idx_c in target_indices:
                m_pre = set(im[(im["index"] == idx_c) & (im["s_str"] <= d_pre) & (im["e_str"].isna() | (im["e_str"] > d_pre))]["code"])
                m_post = set(im[(im["index"] == idx_c) & (im["s_str"] <= eff) & (im["e_str"].isna() | (im["e_str"] > eff))]["code"])
                staying = m_pre & m_post
                s_idx = sub_lu[sub_lu["code"].isin(staying)]
                if s_idx.empty:
                    continue
                b_ret = self._chain_bench_ret(self._bench_bars.get(idx_c, {}), trade_days)
                for code, grp in s_idx.groupby("code"):
                    if float(grp["ratio"].sum()) < min_unlock_ratio:
                        continue
                    r_s = self._chain_close_ret(self._get_stk_df(str(code)), trade_days)
                    if r_s is None:
                        continue
                    net_r = r_s - self.ROUNDTRIP_COST
                    cyc_nets.append(net_r)
                    cyc_exs.append(net_r - b_ret)

            if cyc_nets:
                total_events += len(cyc_nets)
                mn = float(np.mean(cyc_nets))
                me = float(np.mean(cyc_exs))
                per_net.append(mn)
                per_ex.append(me)
                if eff >= "2023-06-01":
                    rec_ex.append(me)
                cycle_breakdown.append(
                    {
                        "cycle_id": eff[:7],
                        "trades_count": len(cyc_nets),
                        "cycle_return_pct": round(mn * 100.0, 2),
                        "cycle_excess_pct": round(me * 100.0, 2),
                    }
                )

        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=hold_days,
            sample_size=total_events,
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "index_weight_adjust",
            "metrics": uni,
            "cycle_breakdown": cycle_breakdown,
            "scientific_score": uni["scientific_score"],
        }

    # ── 3. Chip Concentration (Shareholder Count Drop, 2016-2026 Strict PIT) ─
    def backtest_chip_concentration(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse():
            return {"strategy_id": "chip_concentration", "metrics": {}, "scientific_score": 20.0}
        open_days, _ = self._ensure_calendar_and_bench()
        assert self.hub.legacy_var_dir is not None

        if self._holder_df is None:
            hn_dir = self.hub.legacy_var_dir / "em" / "holder_num"
            files = sorted(hn_dir.glob("*.parquet"))
            frames = [
                pd.read_parquet(
                    f,
                    columns=["code", "HOLD_NOTICE_DATE", "HOLDER_NUM_RATIO", "INTERVAL_CHRATE", "TOTAL_MARKET_CAP"],
                )
                for f in files
            ]
            hn = pd.concat(frames, ignore_index=True)
            hn["not_str"] = pd.to_datetime(hn["HOLD_NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
            hn["ratio"] = pd.to_numeric(hn["HOLDER_NUM_RATIO"], errors="coerce")
            hn["ichg"] = pd.to_numeric(hn["INTERVAL_CHRATE"], errors="coerce")
            hn["mcap_yi"] = pd.to_numeric(hn["TOTAL_MARKET_CAP"], errors="coerce") / 1e8
            hn = hn[
                (hn["not_str"] >= "2016-01-01")
                & (hn["not_str"] <= "2026-10-01")
                & (hn["ratio"] <= -8.0)
                & (hn["mcap_yi"] >= 30.0)
            ].drop_duplicates(subset=["code", "not_str"])
            self._holder_df = hn.reset_index(drop=True)

        max_ratio = float(cfg.get("max_holder_ratio", -15.0))
        max_ichg = float(cfg.get("max_interval_chg", 10.0))
        min_mcap_yi = float(cfg.get("min_mcap_yi", 50.0))
        hold_days = int(cfg.get("holding_days", 10))
        entry_lag = int(cfg.get("entry_lag", 1))
        min_adv_yi = float(cfg.get("min_adv_yi", 0.50))

        sub = self._holder_df[
            (self._holder_df["ratio"] <= max_ratio)
            & (self._holder_df["ichg"] <= max_ichg)
            & (self._holder_df["mcap_yi"] >= min_mcap_yi)
        ]
        if len(sub) > 5500:
            sub = sub.iloc[:: max(1, len(sub) // 5500)]

        b500 = self._bench_bars.get("000905", {})
        by_month: Dict[str, List[Tuple[float, float]]] = {}
        total_events = 0

        for r in sub.itertuples(index=False):
            e_idx = int(np.searchsorted(open_days, r.not_str, side="right")) - 1 + entry_lag
            if e_idx < 0 or e_idx >= len(open_days) - hold_days - 2:
                continue
            e_day = open_days[e_idx]
            df_s = self._get_stk_df(str(r.code))
            if df_s is None or e_day not in df_s.index:
                continue
            row0 = df_s.loc[e_day]
            if isinstance(row0, pd.DataFrame):
                row0 = row0.iloc[0]
            if int(row0["is_st"]) == 1 or float(row0["open"]) <= 0 or float(row0["amount"]) < min_adv_yi * 1e8:
                continue
            lim = 0.195 if str(r.code)[:3] in ("300", "301", "688", "689") else 0.097
            if float(row0["preclose"]) > 0 and (float(row0["open"]) / float(row0["preclose"]) - 1.0 >= lim) and abs(float(row0["open"]) - float(row0["low"])) < 1e-4:
                continue
            vw0 = 0.5 * (float(row0["open"]) + float(row0["close"]))
            rb0 = b500.get(e_day)
            if not rb0 or rb0["open"] <= 0:
                continue
            intra_s = float(row0["close"]) / vw0 - 1.0
            intra_b = rb0["close"] / (0.5 * (rb0["open"] + rb0["close"])) - 1.0
            rem_days = open_days[e_idx + 1 : e_idx + hold_days]
            rem_s = self._chain_close_ret(df_s, rem_days)
            if rem_s is None:
                continue
            rem_b = self._chain_bench_ret(b500, rem_days)
            net_s = ((1.0 + intra_s) * (1.0 + rem_s) - 1.0) - self.ROUNDTRIP_COST
            ret_b = (1.0 + intra_b) * (1.0 + rem_b) - 1.0
            ym = e_day[:7]
            by_month.setdefault(ym, []).append((net_s, net_s - ret_b))
            total_events += 1

        # Cluster by calendar month (independent monthly portfolio periods -> honest t-stat!)
        months = sorted(by_month.keys())
        per_net = [float(np.mean([x[0] for x in by_month[m]])) for m in months]
        per_ex = [float(np.mean([x[1] for x in by_month[m]])) for m in months]
        rec_ex = [float(np.mean([x[1] for x in by_month[m]])) for m in months if m >= "2023-01"]

        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=hold_days,
            sample_size=total_events,
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "chip_concentration",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── 4. PEAD Earnings Surprise Drift (2016-2026 Strict PIT on CSI 800) ────
    def backtest_pead_earnings(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse():
            return {"strategy_id": "pead_earnings_drift", "metrics": {}, "scientific_score": 20.0}
        open_days, _ = self._ensure_calendar_and_bench()
        assert self.hub.legacy_var_dir is not None

        if self._pead_base_df is None:
            im = pd.read_parquet(self.hub.legacy_var_dir / "index_members.parquet")
            csi800 = set(im[im["index"].isin(["000300", "000905"])]["code"].unique().tolist())
            pr = pd.read_parquet(self.hub.legacy_var_dir / "profit.parquet")
            pr = pr[pr["code"].isin(csi800)].copy()
            pr["rep_dt"] = pd.to_datetime(pr["report_date"], errors="coerce")
            pr["not_str"] = pd.to_datetime(pr["notice_date"].fillna(pr["update_date"]), errors="coerce").dt.strftime("%Y-%m-%d")
            pr["yr"] = pr["rep_dt"].dt.year
            pr["qtr"] = pr["rep_dt"].dt.month
            pr = pr.dropna(subset=["not_str", "yr", "qtr"]).sort_values(["code", "rep_dt", "not_str"])
            pr = pr.drop_duplicates(subset=["code", "rep_dt"], keep="first")
            pr_prev = pr[["code", "yr", "qtr", "net_profit", "revenue"]].copy()
            pr_prev["yr"] = pr_prev["yr"] + 1
            pr_prev = pr_prev.rename(columns={"net_profit": "np_prev", "revenue": "rev_prev"})
            pr = pr.merge(pr_prev, on=["code", "yr", "qtr"], how="left")
            pr = pr[
                (pr["not_str"] >= "2016-01-01")
                & (pr["not_str"] <= "2026-09-30")
                & (pr["net_profit"] > 1e7)
                & (pr["np_prev"].abs() > 1e7)
            ].copy()
            pr["np_yoy"] = (pr["net_profit"] - pr["np_prev"]) / pr["np_prev"].abs()
            pr["rev_yoy"] = (pr["revenue"] - pr["rev_prev"]) / pr["rev_prev"].abs().clip(lower=1e7)
            self._pead_base_df = pr[pr["np_yoy"] >= 0.25].reset_index(drop=True)

        min_np_yoy = float(cfg.get("min_np_yoy", 0.40))
        min_rev_yoy = float(cfg.get("min_rev_yoy", 0.15))
        gap_min = float(cfg.get("gap_min", 0.015))
        gap_max = float(cfg.get("gap_max", 0.085))
        hold_days = int(cfg.get("holding_days", 10))

        sub = self._pead_base_df[
            (self._pead_base_df["np_yoy"] >= min_np_yoy) & (self._pead_base_df["rev_yoy"] >= min_rev_yoy)
        ]
        b300 = self._bench_bars.get("000300", {})
        by_qtr: Dict[str, List[Tuple[float, float]]] = {}
        total_events = 0

        for r in sub.itertuples(index=False):
            e_idx = int(np.searchsorted(open_days, r.not_str, side="right"))
            if e_idx >= len(open_days) - hold_days - 2:
                continue
            e_day = open_days[e_idx]
            df_s = self._get_stk_df(str(r.code))
            if df_s is None or e_day not in df_s.index:
                continue
            row0 = df_s.loc[e_day]
            if isinstance(row0, pd.DataFrame):
                row0 = row0.iloc[0]
            if int(row0["is_st"]) == 1 or float(row0["open"]) <= 0 or float(row0["preclose"]) <= 0:
                continue
            gap = float(row0["open"]) / float(row0["preclose"]) - 1.0
            lim = 0.195 if str(r.code)[:3] in ("300", "301", "688", "689") else 0.097
            if gap >= lim and abs(float(row0["open"]) - float(row0["low"])) < 1e-4:
                continue
            if gap < gap_min or gap > gap_max:
                continue
            vw0 = 0.5 * (float(row0["open"]) + float(row0["close"]))
            rb0 = b300.get(e_day)
            if not rb0 or rb0["open"] <= 0:
                continue
            intra_s = float(row0["close"]) / vw0 - 1.0
            intra_b = rb0["close"] / (0.5 * (rb0["open"] + rb0["close"])) - 1.0
            rem_days = open_days[e_idx + 1 : e_idx + hold_days]
            rem_s = self._chain_close_ret(df_s, rem_days)
            if rem_s is None:
                continue
            rem_b = self._chain_bench_ret(b300, rem_days)
            net_s = ((1.0 + intra_s) * (1.0 + rem_s) - 1.0) - self.ROUNDTRIP_COST
            ret_b = (1.0 + intra_b) * (1.0 + rem_b) - 1.0
            # Cluster by year-quarter reporting season
            q_key = f"{e_day[:4]}-Q{(int(e_day[5:7]) - 1) // 3 + 1}"
            by_qtr.setdefault(q_key, []).append((net_s, net_s - ret_b))
            total_events += 1

        qtrs = sorted(by_qtr.keys())
        per_net = [float(np.mean([x[0] for x in by_qtr[q]])) for q in qtrs]
        per_ex = [float(np.mean([x[1] for x in by_qtr[q]])) for q in qtrs]
        rec_ex = [float(np.mean([x[1] for x in by_qtr[q]])) for q in qtrs if q >= "2023-Q1"]

        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=hold_days,
            sample_size=total_events,
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "pead_earnings_drift",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── 5. Cross-Sectional Low-Turnover + Low-Vol + Quality-Trend (CSI 800) ──
    def _ensure_cs_panel(self) -> Dict[str, Any]:
        if self._cs_panel is not None:
            return self._cs_panel
        open_days, day_to_idx = self._ensure_calendar_and_bench()
        assert self.hub.legacy_var_dir is not None
        im = pd.read_parquet(self.hub.legacy_var_dir / "index_members.parquet")
        im["s_str"] = pd.to_datetime(im["start"], errors="coerce").dt.strftime("%Y-%m-%d")
        im["e_str"] = pd.to_datetime(im["end"], errors="coerce").dt.strftime("%Y-%m-%d")
        im800 = im[im["index"].isin(["000300", "000905"])].copy()
        codes_list = sorted(im800["code"].unique().tolist())

        s_i = day_to_idx.get("2016-06-01", 250)
        e_i = day_to_idx.get("2026-10-15", len(open_days) - 25)
        all_d = open_days[max(0, s_i - 80) : min(len(open_days), e_i + 25)]
        d_pos = {d: i for i, d in enumerate(all_d)}
        n_d, n_c = len(all_d), len(codes_list)
        ret_mat = np.full((n_d, n_c), np.nan, dtype=np.float32)
        turn_mat = np.full((n_d, n_c), np.nan, dtype=np.float32)
        st_mat = np.zeros((n_d, n_c), dtype=np.int8)

        daily_dir = self.hub.legacy_var_dir / "daily"
        for j, c in enumerate(codes_list):
            p = daily_dir / f"{c}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p, columns=["date", "close", "preclose", "turnover_pct", "is_st"])
            if df.empty:
                continue
            dstrs = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").values
            pos = [d_pos[d] for d in dstrs if d in d_pos]
            if not pos:
                continue
            mask = np.array([d in d_pos for d in dstrs], dtype=bool)
            cl = df["close"].values[mask].astype(float)
            pc = df["preclose"].values[mask].astype(float)
            r_v = np.where(pc > 0, cl / pc - 1.0, np.nan)
            ret_mat[pos, j] = np.clip(r_v, -0.22, 0.22)
            turn_mat[pos, j] = df["turnover_pct"].values[mask].astype(np.float32)
            st_mat[pos, j] = df["is_st"].values[mask].astype(np.int8)

        b300 = self._bench_bars.get("000300", {})
        b_ret = np.array(
            [(b300[d]["close"] / b300[d]["preclose"] - 1.0) if (d in b300 and b300[d]["preclose"] > 0) else 0.0 for d in all_d],
            dtype=np.float32,
        )
        self._cs_panel = {
            "all_d": all_d,
            "d_pos": d_pos,
            "codes": codes_list,
            "im800": im800,
            "ret_mat": ret_mat,
            "turn_mat": turn_mat,
            "st_mat": st_mat,
            "b_ret": b_ret,
            "start_i": s_i,
            "end_i": e_i,
        }
        return self._cs_panel

    def backtest_cross_sectional_factor(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse():
            return {"strategy_id": "cross_sectional_momentum", "metrics": {}, "scientific_score": 20.0}
        open_days, _ = self._ensure_calendar_and_bench()
        panel = self._ensure_cs_panel()
        ret_mat, turn_mat, st_mat = panel["ret_mat"], panel["turn_mat"], panel["st_mat"]
        b_ret, im800, codes_list = panel["b_ret"], panel["im800"], panel["codes"]
        d_pos = panel["d_pos"]
        n_d = len(panel["all_d"])

        w_turn = float(cfg.get("w_low_turn", 0.45))
        w_vol = float(cfg.get("w_low_vol", 0.25))
        w_trend = float(cfg.get("w_trend", 0.30))
        rebal_days = int(cfg.get("rebal_days", 20))
        top_n = int(cfg.get("top_n", 20))
        lookback_trend = int(cfg.get("lookback_trend", 60))

        reb_indices = list(range(panel["start_i"], panel["end_i"], rebal_days))
        per_net: List[float] = []
        per_ex: List[float] = []
        rec_ex: List[float] = []
        total_trades = 0

        for r_gi in reb_indices:
            r_d = open_days[r_gi]
            ri = d_pos.get(r_d)
            if ri is None or ri < max(65, lookback_trend + 5) or ri + rebal_days >= n_d:
                continue
            m_set = set(im800[(im800["s_str"] <= r_d) & (im800["e_str"].isna() | (im800["e_str"] > r_d))]["code"])
            in_uni = np.array([c in m_set for c in codes_list]) & (st_mat[ri] == 0) & np.isfinite(ret_mat[ri])
            if in_uni.sum() < 100:
                continue

            sub_r = np.where(np.isfinite(ret_mat[ri - lookback_trend : ri + 1]), ret_mat[ri - lookback_trend : ri + 1], 0.0)
            r_tr = np.prod(1.0 + sub_r, axis=0) - 1.0
            r5 = np.prod(1.0 + np.where(np.isfinite(ret_mat[ri - 5 : ri + 1]), ret_mat[ri - 5 : ri + 1], 0.0), axis=0) - 1.0
            vol60 = np.nanstd(ret_mat[ri - 60 : ri + 1], axis=0)
            turn20 = np.nanmean(turn_mat[ri - 20 : ri + 1], axis=0)
            # Exclude flat/suspended stocks (vol60 <= 0.005)
            valid_f = in_uni & np.isfinite(vol60) & (vol60 > 0.005) & np.isfinite(turn20) & (turn20 > 0.05)
            if valid_f.sum() < top_n * 2:
                continue

            def _pct_rank(arr: np.ndarray, higher: bool) -> np.ndarray:
                s = pd.Series(arr)
                s[~valid_f] = np.nan
                rk = s.rank(pct=True).values
                return rk if higher else (1.0 - rk)

            sc = (
                w_turn * _pct_rank(turn20, False)
                + w_vol * _pct_rank(vol60, False)
                + w_trend * _pct_rank(r_tr - 0.5 * np.maximum(0.0, r5), True)
            )
            fwd = np.prod(1.0 + np.where(np.isfinite(ret_mat[ri + 1 : ri + rebal_days + 1]), ret_mat[ri + 1 : ri + rebal_days + 1], 0.0), axis=0) - 1.0
            fwd_b = float(np.prod(1.0 + b_ret[ri + 1 : ri + rebal_days + 1]) - 1.0)
            v_idx = np.where(valid_f & np.isfinite(sc) & np.isfinite(fwd))[0]
            if len(v_idx) < top_n:
                continue
            pick = v_idx[np.argsort(sc[v_idx])[-top_n:]]
            p_net = float(np.mean(fwd[pick])) - self.ROUNDTRIP_COST
            per_net.append(p_net)
            per_ex.append(p_net - fwd_b)
            if r_d >= "2023-01-01":
                rec_ex.append(p_net - fwd_b)
            total_trades += len(pick)

        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=rebal_days,
            sample_size=total_trades,
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "cross_sectional_momentum",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── 6. CSI 1000 (000852) Pure-Fresh Rebalance Passive Flow (22 Cycles) ───
    def backtest_csi1000_rebalance_flow(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse():
            return {"strategy_id": "csi1000_rebalance_flow", "metrics": {}, "scientific_score": 20.0}
        open_days, _ = self._ensure_calendar_and_bench()
        assert self.hub.legacy_var_dir is not None

        if self._csi1000_events is None:
            rev_p = self.hub.legacy_var_dir / "rebal_events.parquet"
            if not rev_p.exists():
                return {"strategy_id": "csi1000_rebalance_flow", "metrics": {}, "scientific_score": 20.0}
            rev = pd.read_parquet(rev_p, columns=["ann_date", "effective", "index", "action", "code"])
            rev["eff_str"] = pd.to_datetime(rev["effective"], errors="coerce").dt.strftime("%Y-%m-%d")
            rev["ann_str"] = pd.to_datetime(rev["ann_date"], errors="coerce").dt.strftime("%Y-%m-%d")
            rev = rev[rev["eff_str"] >= "2016-01-01"].copy()
            d500 = set(zip(rev[(rev["index"].astype(str) == "000905") & (rev["action"] == "remove")]["eff_str"].str.slice(0, 7),
                           rev[(rev["index"].astype(str) == "000905") & (rev["action"] == "remove")]["code"]))
            sub = rev[(rev["index"].astype(str) == "000852") & (rev["action"] == "add")].copy()
            sub["ym"] = sub["eff_str"].str.slice(0, 7)
            sub["is_demote500"] = [((ym, c) in d500) for ym, c in zip(sub["ym"], sub["code"])]
            self._csi1000_events = sub.reset_index(drop=True)

        ev = self._csi1000_events
        exclude_demote = bool(cfg.get("exclude_500_demotion", True))
        entry_mode = str(cfg.get("entry_mode", "ANN+1"))  # ANN+1 | ANN+2 | E-5 | E-3
        exit_before_e0 = int(cfg.get("exit_before_e0", 0))
        max_pre_runup = float(cfg.get("max_pre_runup", 0.99))  # e.g. 0.15 or 0.99 (no cap)
        top_n = int(cfg.get("top_n", 0))  # 0 = full equal-weight pure-fresh basket

        sub = ev[~ev["is_demote500"]] if exclude_demote else ev
        b852 = self._bench_bars.get("000852", {})
        per_net: List[float] = []
        per_ex: List[float] = []
        rec_ex: List[float] = []
        cycle_breakdown: List[Dict[str, Any]] = []
        total_events = 0
        hold_days_list: List[int] = []

        for ym, grp in sub.groupby("ym", sort=True):
            eff_str = str(grp["eff_str"].iloc[0])
            ann_str = str(grp["ann_str"].iloc[0]) if pd.notna(grp["ann_str"].iloc[0]) else ""
            eff_i = int(np.searchsorted(open_days, eff_str, side="left"))
            e0 = eff_i - 1
            ann_i = int(np.searchsorted(open_days, ann_str, side="right")) if ann_str and ann_str != "NaT" else (e0 - 9)
            if e0 < 25 or ann_i < 1:
                continue
            if entry_mode == "ANN+1":
                ei = ann_i
            elif entry_mode == "ANN+2":
                ei = ann_i + 1
            elif entry_mode == "E-5":
                ei = max(ann_i, e0 - 5)
            else:
                ei = max(ann_i, e0 - 3)
            xi = e0 - exit_before_e0
            if xi <= ei or xi >= len(open_days):
                continue

            trade_days = open_days[ei + 1 : xi + 1]
            if not trade_days:
                continue
            b_ret = self._chain_bench_ret(b852, trade_days)
            e_day = open_days[ei]
            pre_days = open_days[max(0, ei - 20) : ei + 1]

            cands: List[Tuple[float, float, float]] = []
            for code in grp["code"].unique():
                df_s = self._get_stk_df(str(code))
                if df_s is None or e_day not in df_s.index:
                    continue
                row0 = df_s.loc[e_day]
                if isinstance(row0, pd.DataFrame):
                    row0 = row0.iloc[0]
                if int(row0["is_st"]) == 1 or float(row0["close"]) <= 0 or float(row0["preclose"]) <= 0:
                    continue
                if float(row0["close"]) / float(row0["preclose"]) - 1.0 >= 0.095:
                    continue
                if max_pre_runup < 0.90:
                    r_pre = self._chain_close_ret(df_s, pre_days)
                    if r_pre is not None and r_pre > max_pre_runup:
                        continue
                r_s = self._chain_close_ret(df_s, trade_days)
                if r_s is None:
                    continue
                net_r = r_s - self.ROUNDTRIP_COST
                adv_est = float(row0["amount"]) if float(row0["amount"]) > 0 else 5e7
                cands.append((net_r, net_r - b_ret, adv_est))

            if not cands:
                continue
            if top_n > 0 and len(cands) > top_n:
                # Prefer liquid high-flow-impact candidates (>1500万/day sorted by smallest ADV)
                liq = [x for x in cands if x[2] >= 1.5e7]
                cands = sorted(liq if len(liq) >= top_n else cands, key=lambda x: x[2])[:top_n]

            mn = float(np.mean([x[0] for x in cands]))
            me = float(np.mean([x[1] for x in cands]))
            per_net.append(mn)
            per_ex.append(me)
            hold_days_list.append(len(trade_days))
            total_events += len(cands)
            if str(ym) >= "2023-01":
                rec_ex.append(me)
            cycle_breakdown.append(
                {
                    "cycle_id": str(ym),
                    "trades_count": len(cands),
                    "cycle_return_pct": round(mn * 100.0, 2),
                    "cycle_excess_pct": round(me * 100.0, 2),
                }
            )

        avg_h = float(np.mean(hold_days_list)) if hold_days_list else 8.0
        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=avg_h,
            sample_size=total_events,
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "csi1000_rebalance_flow",
            "metrics": uni,
            "cycle_breakdown": cycle_breakdown,
            "scientific_score": uni["scientific_score"],
        }

    # ── 7. Statutory Disclosure Calendar ETF Style Rotation (2016-2026) ──────
    def backtest_calendar_style_rotation(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse():
            return {"strategy_id": "calendar_style_rotation", "metrics": {}, "scientific_score": 20.0}
        open_days, _ = self._ensure_calendar_and_bench()
        b300 = self._bench_bars.get("000300", {})
        small_idx = str(cfg.get("small_index", "000852"))
        b_sml = self._bench_bars.get(small_idx, self._bench_bars.get("000905", {}))
        if not b300 or not b_sml:
            return {"strategy_id": "calendar_style_rotation", "metrics": {}, "scientific_score": 20.0}

        large_m = set(int(x) for x in cfg.get("large_months", [1, 4, 12]))
        small_m = set(int(x) for x in cfg.get("small_months", [2]))
        tilt_w = float(cfg.get("tilt_weight", 1.0))  # 1.0 = full tilt, 0.85 = 85/15 tilt
        etf_cost = float(cfg.get("etf_switch_cost", 0.0010))  # 10bps ETF switch cost

        days_by_ym: Dict[str, List[str]] = {}
        for d in open_days:
            if "2016-01-01" <= d <= "2026-11-18":
                days_by_ym.setdefault(d[:7], []).append(d)

        prev_w = 0.5
        per_net: List[float] = []
        per_ex: List[float] = []
        rec_ex: List[float] = []
        cycle_breakdown: List[Dict[str, Any]] = []
        active_months = 0

        for ym in sorted(days_by_ym.keys()):
            d_list = days_by_ym[ym]
            if len(d_list) < 5:
                continue
            m = int(ym[5:7])
            r_big = self._chain_bench_ret(b300, d_list)
            r_sml = self._chain_bench_ret(b_sml, d_list)
            bench = 0.5 * r_big + 0.5 * r_sml
            if m in large_m:
                w_big = tilt_w
            elif m in small_m:
                w_big = 1.0 - tilt_w
            else:
                w_big = 0.5
            cost = abs(w_big - prev_w) * etf_cost
            prev_w = w_big
            strat = w_big * r_big + (1.0 - w_big) * r_sml - cost
            ex = strat - bench
            # Evaluate strictly on active signal months (when strategy takes a directional tilt!)
            if m in large_m or m in small_m:
                per_net.append(strat)
                per_ex.append(ex)
                active_months += 1
                if ym >= "2023-01":
                    rec_ex.append(ex)
                cycle_breakdown.append(
                    {
                        "cycle_id": ym,
                        "trades_count": 1,
                        "cycle_return_pct": round(strat * 100.0, 2),
                        "cycle_excess_pct": round(ex * 100.0, 2),
                    }
                )

        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=20.0,
            sample_size=active_months * 2,  # 2 ETF legs per active month
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "calendar_style_rotation",
            "metrics": uni,
            "cycle_breakdown": cycle_breakdown[-16:],
            "scientific_score": uni["scientific_score"],
        }

    # ── 8. Dividend + Free Cash Flow + Value + Low-Vol Clean Quality (CSI 800) ─
    def _ensure_div_fcf_snaps(self) -> Dict[str, Any]:
        if self._div_fcf_snaps is not None:
            return self._div_fcf_snaps
        open_days, day_to_idx = self._ensure_calendar_and_bench()
        assert self.hub.legacy_var_dir is not None
        var_dir = self.hub.legacy_var_dir

        im = pd.read_parquet(var_dir / "index_members.parquet")
        im["s_str"] = pd.to_datetime(im["start"], errors="coerce").dt.strftime("%Y-%m-%d")
        im["e_str"] = pd.to_datetime(im["end"], errors="coerce").dt.strftime("%Y-%m-%d")
        im800 = im[im["index"].isin(["000300", "000905"])].copy()

        lico_files = sorted((var_dir / "em" / "lico").glob("*.parquet"))
        lico = pd.concat(
            [pd.read_parquet(f, columns=["code", "UPDATE_DATE", "REPORTDATE", "WEIGHTAVG_ROE", "BASIC_EPS", "BPS", "MGJYXJJE"]) for f in lico_files],
            ignore_index=True,
        )
        lico["nd"] = pd.to_datetime(lico["UPDATE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
        for col in ("WEIGHTAVG_ROE", "BASIC_EPS", "BPS", "MGJYXJJE"):
            lico[col] = pd.to_numeric(lico[col], errors="coerce")
        lico = lico.dropna(subset=["code", "nd"]).sort_values(["code", "nd"])
        lico_by = {
            str(k): (
                g["nd"].values,
                g["REPORTDATE"].astype(str).str.slice(5, 7).values,
                g["WEIGHTAVG_ROE"].values,
                g["BASIC_EPS"].values,
                g["BPS"].values,
                g["MGJYXJJE"].values,
            )
            for k, g in lico.groupby("code", sort=False)
        }

        div_files = sorted((var_dir / "em" / "dividend").glob("*.parquet"))
        ddf = pd.concat(
            [pd.read_parquet(f, columns=["code", "PLAN_NOTICE_DATE", "NOTICE_DATE", "PRETAX_BONUS_RMB"]) for f in div_files],
            ignore_index=True,
        )
        ddf["nd"] = pd.to_datetime(ddf["PLAN_NOTICE_DATE"].fillna(ddf["NOTICE_DATE"]), errors="coerce").dt.strftime("%Y-%m-%d")
        ddf["bonus"] = pd.to_numeric(ddf["PRETAX_BONUS_RMB"], errors="coerce")
        ddf = ddf[ddf["bonus"] > 0].dropna(subset=["code", "nd"]).sort_values(["code", "nd"])
        div_by = {str(k): (g["nd"].values, g["bonus"].values) for k, g in ddf.groupby("code", sort=False)}

        pl_files = sorted((var_dir / "em" / "pledge").glob("*.parquet"))
        pl_by: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if pl_files:
            pl = pd.concat([pd.read_parquet(f, columns=["code", "TRADE_DATE", "PLEDGE_RATIO"]) for f in pl_files], ignore_index=True)
            pl["td"] = pd.to_datetime(pl["TRADE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
            pl["pr"] = pd.to_numeric(pl["PLEDGE_RATIO"], errors="coerce").fillna(0.0)
            pl = pl.dropna(subset=["code", "td"]).sort_values(["code", "td"])
            pl_by = {str(k): (g["td"].values, g["pr"].values) for k, g in pl.groupby("code", sort=False)}

        # Precompute exact total return arrays for CSI 800 codes
        codes_all = sorted(im800["code"].unique().tolist())
        n_d = len(open_days)
        stk_tr: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        daily_dir = var_dir / "daily"
        for c in codes_all:
            p = daily_dir / f"{c}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p, columns=["date", "close", "preclose", "amount", "turnover_pct", "is_st"])
            if df.empty:
                continue
            dstrs = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").values
            pos = [day_to_idx[d] for d in dstrs if d in day_to_idx]
            if not pos:
                continue
            msk = np.array([d in day_to_idx for d in dstrs], dtype=bool)
            cl = df["close"].values[msk].astype(float)
            pc = df["preclose"].values[msk].astype(float)
            dr = np.where((pc > 0) & (cl > 0), np.clip(cl / pc - 1.0, -0.22, 0.22), 0.0)
            tr_arr = np.full(n_d, np.nan, dtype=np.float64)
            raw_arr = np.full(n_d, np.nan, dtype=np.float32)
            dr_arr = np.full(n_d, np.nan, dtype=np.float32)
            amt_arr = np.full(n_d, np.nan, dtype=np.float32)
            turn_arr = np.full(n_d, np.nan, dtype=np.float32)
            st_arr = np.zeros(n_d, dtype=np.int8)
            tr_arr[pos] = np.cumprod(1.0 + dr)
            raw_arr[pos] = cl
            dr_arr[pos] = dr
            amt_arr[pos] = df["amount"].values[msk].astype(np.float32)
            turn_arr[pos] = df["turnover_pct"].values[msk].astype(np.float32)
            st_arr[pos] = df["is_st"].values[msk].astype(np.int8)
            stk_tr[c] = (tr_arr, raw_arr, dr_arr, amt_arr, turn_arr, st_arr)

        b300 = self._bench_bars.get("000300", {})
        b500 = self._bench_bars.get("000905", {})
        s_i = day_to_idx.get("2016-04-01", 300)
        e_i = day_to_idx.get("2026-08-15", n_d - 65)
        grid_ris = list(range(s_i, e_i, 20))
        am_map = {"03": 4.0, "06": 2.0, "09": 4.0 / 3.0, "12": 1.0}
        snaps: Dict[int, pd.DataFrame] = {}
        bench_fwd: Dict[int, Dict[int, float]] = {}

        for ri in grid_ris:
            r_d = open_days[ri]
            d_prev = open_days[ri - 1]
            # 380 calendar days back approx 1 year
            y_p = int(d_prev[:4]) - 1
            d_prev_1y = f"{y_p}{d_prev[4:]}"
            m_set = set(im800[(im800["s_str"] <= r_d) & (im800["e_str"].isna() | (im800["e_str"] > r_d))]["code"])
            rows = []
            for c in m_set:
                tup = stk_tr.get(c)
                if tup is None:
                    continue
                tr_a, raw_a, dr_a, amt_a, turn_a, st_a = tup
                if st_a[ri] == 1 or not (np.isfinite(raw_a[ri]) and np.isfinite(tr_a[ri]) and tr_a[ri] > 0):
                    continue
                if np.isfinite(dr_a[ri]) and dr_a[ri] >= 0.095:
                    continue
                avg_amt = float(np.nanmean(amt_a[max(0, ri - 20) : ri + 1]))
                if not np.isfinite(avg_amt) or avg_amt < 1.5e7:
                    continue
                v60 = float(np.nanstd(dr_a[max(0, ri - 59) : ri + 1]))
                t20 = float(np.nanmean(turn_a[max(0, ri - 19) : ri + 1]))
                if not (np.isfinite(v60) and v60 > 0.005 and np.isfinite(t20)):
                    continue
                raw0 = float(raw_a[ri])
                roe = ep = bp = cfp = np.nan
                lg = lico_by.get(c)
                if lg is not None:
                    pos = int(np.searchsorted(lg[0], d_prev, side="right")) - 1
                    if pos >= 0:
                        am = am_map.get(str(lg[1][pos]), 1.0)
                        if np.isfinite(lg[2][pos]):
                            roe = float(lg[2][pos]) * am
                        if np.isfinite(lg[3][pos]) and raw0 > 0:
                            ep = float(lg[3][pos]) * am / raw0
                        if np.isfinite(lg[4][pos]) and raw0 > 0:
                            bp = float(lg[4][pos]) / raw0
                        if np.isfinite(lg[5][pos]) and raw0 > 0:
                            cfp = float(lg[5][pos]) * am / raw0
                if not (np.isfinite(ep) and ep > 0):
                    continue
                dy = 0.0
                dg = div_by.get(c)
                if dg is not None:
                    lo = int(np.searchsorted(dg[0], d_prev_1y, side="left"))
                    hi = int(np.searchsorted(dg[0], d_prev, side="right"))
                    if hi > lo:
                        dy = min(0.25, float(dg[1][lo:hi].sum()) / 10.0 / raw0)
                pr = 0.0
                pg = pl_by.get(c)
                if pg is not None:
                    pos = int(np.searchsorted(pg[0], d_prev, side="right")) - 1
                    if pos >= 0 and np.isfinite(pg[1][pos]):
                        pr = float(pg[1][pos])
                f20 = float(tr_a[ri + 20] / tr_a[ri] - 1.0) if (ri + 20 < n_d and np.isfinite(tr_a[ri + 20])) else np.nan
                f40 = float(tr_a[ri + 40] / tr_a[ri] - 1.0) if (ri + 40 < n_d and np.isfinite(tr_a[ri + 40])) else np.nan
                f60 = float(tr_a[ri + 60] / tr_a[ri] - 1.0) if (ri + 60 < n_d and np.isfinite(tr_a[ri + 60])) else np.nan
                rows.append((c, f20, f40, f60, dy, ep, cfp, bp, roe, v60, t20, pr))
            if len(rows) >= 35:
                snaps[ri] = pd.DataFrame(rows, columns=["c", "f20", "f40", "f60", "dy", "ep", "cfp", "bp", "roe", "v60", "t20", "pr"])
                bench_fwd[ri] = {}
                for h in (20, 40, 60):
                    if ri + h < n_d:
                        ds = open_days[ri + 1 : ri + h + 1]
                        bench_fwd[ri][h] = 0.5 * self._chain_bench_ret(b300, ds) + 0.5 * self._chain_bench_ret(b500, ds)

        self._div_fcf_snaps = {"grid_ris": grid_ris, "snaps": snaps, "bench_fwd": bench_fwd, "open_days": open_days}
        return self._div_fcf_snaps

    def backtest_dividend_fcf_quality(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse():
            return {"strategy_id": "dividend_fcf_quality", "metrics": {}, "scientific_score": 20.0}
        cache = self._ensure_div_fcf_snaps()
        grid_ris, snaps, bench_fwd, open_days = cache["grid_ris"], cache["snaps"], cache["bench_fwd"], cache["open_days"]

        reb_days = int(cfg.get("rebal_days", 40))
        step_mult = 1 if reb_days <= 25 else (2 if reb_days <= 45 else 3)
        h_key = 20 * step_mult
        fcol = f"f{h_key}"
        top_n = int(cfg.get("top_n", 25))
        min_dy = float(cfg.get("min_dy", 0.0))
        max_pledge = float(cfg.get("max_pledge_pct", 20.0))
        w_dy = float(cfg.get("w_dy", 0.25))
        w_ep = float(cfg.get("w_ep", 0.20))
        w_cfp = float(cfg.get("w_cfp", 0.20))
        w_bp = float(cfg.get("w_bp", 0.0))
        w_roe = float(cfg.get("w_roe", 0.0))
        w_lt = float(cfg.get("w_low_turn", 0.20))
        w_lv = float(cfg.get("w_low_vol", 0.15))

        prev_hold: set[str] = set()
        per_net: List[float] = []
        per_ex: List[float] = []
        rec_ex: List[float] = []
        total_trades = 0

        for ri in grid_ris[::step_mult]:
            df_c = snaps.get(ri)
            if df_c is None or h_key not in bench_fwd.get(ri, {}):
                continue
            sub = df_c[(df_c["pr"] < max_pledge) & (df_c["dy"] >= min_dy)].dropna(subset=[fcol])
            if len(sub) < top_n:
                continue
            sc = (
                w_dy * sub["dy"].rank(pct=True)
                + w_ep * sub["ep"].rank(pct=True)
                + w_cfp * sub["cfp"].fillna(sub["cfp"].median()).rank(pct=True)
                + w_bp * sub["bp"].fillna(sub["bp"].median()).rank(pct=True)
                + w_roe * sub["roe"].fillna(sub["roe"].median()).rank(pct=True)
                + w_lt * sub["t20"].rank(pct=True, ascending=False)
                + w_lv * sub["v60"].rank(pct=True, ascending=False)
            )
            pick = sub.assign(_s=sc).sort_values("_s", ascending=False).head(top_n)
            cur_hold = set(pick["c"].tolist())
            # Exact realistic incremental turnover cost!
            to_frac = 1.0 if not prev_hold else len(cur_hold - prev_hold) / float(len(cur_hold))
            prev_hold = cur_hold
            p_net = float(pick[fcol].mean()) - self.ROUNDTRIP_COST * to_frac
            b_r = float(bench_fwd[ri][h_key])
            per_net.append(p_net)
            per_ex.append(p_net - b_r)
            total_trades += len(pick)
            if open_days[ri] >= "2023-01-01":
                rec_ex.append(p_net - b_r)

        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=float(h_key),
            sample_size=total_trades,
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "dividend_fcf_quality",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── 9. HSTECH Quarterly 8% Weight-Cap Reset (2020-2026 Strict PIT) ───────
    def backtest_hstech_weight_cap(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return {"strategy_id": "hstech_weight_cap", "metrics": {}, "scientific_score": 20.0}
        var_dir = self.hub.legacy_var_dir
        ev_p = var_dir / "hstech" / "events.parquet"
        bm_p = var_dir / "hstech" / "benchmark.parquet"
        if not ev_p.exists() or not bm_p.exists():
            return {"strategy_id": "hstech_weight_cap", "metrics": {}, "scientific_score": 20.0}

        if self._hstech_cache is None:
            hev = pd.read_parquet(ev_p)
            hev["announced_at"] = pd.to_datetime(hev["announced_at"])
            hev["effective"] = pd.to_datetime(hev["effective"])
            hbm = pd.read_parquet(bm_p)
            hbm["date"] = pd.to_datetime(hbm["date"])
            hbm = hbm.drop_duplicates(subset=["date"]).sort_values("date").set_index("date")
            hk_dates = pd.DatetimeIndex(hbm.index)
            hbm_c = hbm["close"].values.astype(np.float64)
            hk_px: Dict[str, Optional[np.ndarray]] = {}
            for code in hev["code"].astype(str).unique():
                fp = var_dir / "daily" / f"{code}.parquet"
                if not fp.exists():
                    hk_px[code] = None
                    continue
                dfh = pd.read_parquet(fp, columns=["date", "close"])
                dfh["date"] = pd.to_datetime(dfh["date"])
                dfh = dfh.drop_duplicates(subset=["date"]).sort_values("date").set_index("date")
                hk_px[code] = dfh["close"].reindex(hk_dates).ffill().values.astype(np.float64)
            self._hstech_cache = {"hev": hev, "hk_dates": hk_dates, "hbm_c": hbm_c, "hk_px": hk_px}

        hev = self._hstech_cache["hev"]
        hk_dates = self._hstech_cache["hk_dates"]
        hbm_c = self._hstech_cache["hbm_c"]
        hk_px = self._hstech_cache["hk_px"]

        action_mode = str(cfg.get("action_mode", "weight_up"))  # weight_up | weight_down_rebound
        entry_mode = str(cfg.get("entry_mode", "E-5"))  # ANN+1 | E-5 | E-3 | POST_10D
        min_dw = float(cfg.get("min_delta_weight", 0.010))
        hk_cost = 0.0028  # 28bps HK stamp + fees + slippage

        if action_mode == "weight_down_rebound":
            sub = hev[(hev["action"] == "weight_down") & (hev["delta_weight"] <= -abs(min_dw))]
        else:
            sub = hev[(hev["action"] == "weight_up") & (hev["delta_weight"] >= abs(min_dw))]

        by_c: Dict[str, List[Tuple[float, float]]] = {}
        hold_list: List[int] = []
        total_events = 0

        for _, r in sub.iterrows():
            eff_pos = int(hk_dates.searchsorted(r["effective"].normalize(), side="left"))
            ann_pos = int(hk_dates.searchsorted(r["announced_at"].normalize(), side="right"))
            e0 = eff_pos - 1
            if e0 < 6 or e0 + 11 >= len(hk_dates):
                continue
            if action_mode == "weight_down_rebound" or entry_mode == "POST_10D":
                ei, xi = e0, e0 + 10
            elif entry_mode == "ANN+1":
                ei, xi = ann_pos, e0
            elif entry_mode == "E-5":
                ei, xi = max(ann_pos, e0 - 5), e0
            else:
                ei, xi = max(ann_pos, e0 - 3), e0
            if xi <= ei:
                continue
            tr = hk_px.get(str(r["code"]))
            if tr is None or not (np.isfinite(tr[ei]) and np.isfinite(tr[xi]) and tr[ei] > 0):
                continue
            net_r = float(tr[xi] / tr[ei] - 1.0) - hk_cost
            b_r = float(hbm_c[xi] / hbm_c[ei] - 1.0)
            ym = str(r["effective"])[:7]
            by_c.setdefault(ym, []).append((net_r, net_r - b_r))
            hold_list.append(xi - ei)
            total_events += 1

        cycs = sorted(by_c.keys())
        per_net = [float(np.mean([x[0] for x in by_c[c]])) for c in cycs]
        per_ex = [float(np.mean([x[1] for x in by_c[c]])) for c in cycs]
        rec_ex = [float(np.mean([x[1] for x in by_c[c]])) for c in cycs if c >= "2023-01"]
        avg_h = float(np.mean(hold_list)) if hold_list else 5.0

        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=avg_h,
            sample_size=max(total_events, len(cycs) * 2),
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "hstech_weight_cap",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── 10. CFFEX Stock Index Futures Basis Carry + Calendar Rotation (IF/IC/IM) ─
    def _ensure_futures_data(self) -> Dict[str, Any]:
        if self._futures_cache is not None:
            return self._futures_cache
        assert self.hub.legacy_var_dir is not None
        fdir = self.hub.legacy_var_dir / "futures"
        deliv_p = fdir / "delivery.parquet"
        if not deliv_p.exists():
            self._futures_cache = {}
            return self._futures_cache
        deliv = pd.read_parquet(deliv_p)
        deliv["ltd"] = pd.to_datetime(deliv["rule_day"]).dt.strftime("%Y-%m-%d")
        ltd_map = dict(zip(deliv["contract"], deliv["ltd"]))
        spot_map = {"IF": "000300.SH", "IH": "000016.SH", "IC": "000905.SH", "IM": "000852.SH"}
        prods: Dict[str, Any] = {}
        for prod, sp_code in spot_map.items():
            fp = fdir / f"{prod}.parquet"
            sp_p = self.hub.legacy_var_dir / "daily" / f"{sp_code}.parquet"
            if not fp.exists() or not sp_p.exists():
                continue
            df = pd.read_parquet(fp, columns=["date", "contract", "close"]).copy()
            df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["ltd"] = df["contract"].map(ltd_map)
            df = df.dropna(subset=["close", "ltd"]).sort_values(["dstr", "ltd"])
            sp = pd.read_parquet(sp_p, columns=["date", "close"]).copy()
            sp["dstr"] = pd.to_datetime(sp["date"]).dt.strftime("%Y-%m-%d")
            sp_close = dict(zip(sp["dstr"], sp["close"].astype(float)))
            by_d: Dict[str, List[Tuple[str, str, float]]] = {}
            px_d: Dict[str, Dict[str, float]] = {}
            for dstr, c, ltd, cl in zip(df["dstr"], df["contract"], df["ltd"], df["close"].astype(float)):
                by_d.setdefault(dstr, []).append((c, ltd, cl))
                px_d.setdefault(dstr, {})[c] = cl
            dates = sorted(set(by_d.keys()) & set(sp_close.keys()))
            prods[prod] = {"by_d": by_d, "px_d": px_d, "sp_close": sp_close, "dates": dates}
        self._futures_cache = prods
        return self._futures_cache

    def _build_stitched_futures(self, prod: str, tenor_rank: int, roll_days_before: int, rt_cost: float) -> Dict[str, Tuple[float, float]]:
        data = self._ensure_futures_data().get(prod)
        if not data:
            return {}
        by_d, px_d, sp_close, dates = data["by_d"], data["px_d"], data["sp_close"], data["dates"]
        out: Dict[str, Tuple[float, float]] = {}
        cur_c: Optional[str] = None
        for i in range(len(dates) - 1):
            d0, d1 = dates[i], dates[i + 1]
            d_cut = dates[min(len(dates) - 1, i + roll_days_before)]
            lst0 = by_d[d0]
            elig = [x for x in lst0 if x[1] > d_cut] or [x for x in lst0 if x[1] > d1]
            if not elig:
                continue
            tgt_c, _, c0 = elig[min(tenor_rank, len(elig) - 1)]
            c1 = px_d[d1].get(tgt_c)
            s0, s1 = sp_close[d0], sp_close[d1]
            if not c1 or c0 <= 0 or c1 <= 0 or s0 <= 0 or s1 <= 0:
                continue
            cost = rt_cost if (cur_c is not None and tgt_c != cur_c) else 0.0
            cur_c = tgt_c
            out[d1] = ((c1 / c0 - 1.0) - cost, s1 / s0 - 1.0)
        return out

    def backtest_futures_basis_calendar(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return {"strategy_id": "futures_basis_calendar", "metrics": {}, "scientific_score": 20.0}
        if not (self.hub.legacy_var_dir / "futures" / "delivery.parquet").exists():
            return {"strategy_id": "futures_basis_calendar", "metrics": {}, "scientific_score": 20.0}

        mode = str(cfg.get("mode", "long_rotation"))  # long_rotation | carry_only | market_neutral
        small_prod = str(cfg.get("small_product", "IC"))
        tenor_rank = int(cfg.get("tenor_rank", 0))
        roll_days = int(cfg.get("roll_days_before", 2))
        large_months = set(int(m) for m in cfg.get("large_months", [1, 4, 12]))
        small_months = set(int(m) for m in cfg.get("small_months", [2, 3, 6, 8]))
        rt_cost = float(cfg.get("rt_cost", 0.0003))  # 3bps CFFEX roll/switch cost

        f_large = self._build_stitched_futures("IF", tenor_rank, roll_days, rt_cost)
        f_small = self._build_stitched_futures(small_prod, tenor_rank, roll_days, rt_cost)
        if not f_large or not f_small:
            return {"strategy_id": "futures_basis_calendar", "metrics": {}, "scientific_score": 20.0}

        start_d = "2022-08-01" if small_prod == "IM" else "2016-01-01"
        dates = sorted(d for d in (set(f_large.keys()) & set(f_small.keys())) if d >= start_d)
        if len(dates) < 120:
            return {"strategy_id": "futures_basis_calendar", "metrics": {}, "scientific_score": 20.0}

        by_ym_net: Dict[str, float] = {}
        by_ym_ex: Dict[str, float] = {}
        prev_w = 0.5
        for d in dates:
            m = int(d[5:7])
            ym = d[:7]
            rl, sl = f_large[d]
            rs, ss = f_small[d]
            if mode == "carry_only":
                r_net = rs
                r_ex = rs - ss
            elif mode == "market_neutral":
                if m in large_months:
                    w = 1.0
                    sw = abs(w - prev_w) * rt_cost
                    r_net = 0.5 * (rl - rs) - sw
                elif m in small_months:
                    w = -1.0
                    sw = abs(w - prev_w) * rt_cost
                    r_net = 0.5 * (rs - rl) - sw
                else:
                    w = 0.0
                    sw = abs(w - prev_w) * rt_cost
                    r_net = -sw
                prev_w = w
                r_ex = r_net
            else:  # long_rotation (1x fully collateralized IF <-> IC/IM vs 50/50 spot benchmark)
                w = 1.0 if m in large_months else (0.0 if m in small_months else 0.5)
                sw = abs(w - prev_w) * rt_cost
                prev_w = w
                r_net = w * rl + (1.0 - w) * rs - sw
                r_ex = r_net - (0.5 * sl + 0.5 * ss)
            by_ym_net[ym] = (1.0 + by_ym_net.get(ym, 0.0)) * (1.0 + r_net) - 1.0
            by_ym_ex[ym] = (1.0 + by_ym_ex.get(ym, 0.0)) * (1.0 + r_ex) - 1.0

        yms = sorted(by_ym_ex.keys())
        per_ex = [by_ym_ex[y] for y in yms]
        per_net = [by_ym_net[y] for y in yms]
        rec_ex = [by_ym_ex[y] for y in yms if y >= "2023-01"]
        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=20.0,
            sample_size=len(yms) * 2,
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        return {
            "strategy_id": "futures_basis_calendar",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── 11. Optional Satellite: Registration IPO & Sub-New Contrarian ────────
    def backtest_ipo_subnew_contrarian(self, cfg: Dict[str, Any], n_trials: int = 30) -> Dict[str, Any]:
        """PIT walk-forward backtest for `ipo_subnew_contrarian` (2019-2026 registration IPOs)."""
        if not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return {"strategy_id": "ipo_subnew_contrarian", "metrics": {}, "scientific_score": 20.0}
        from scripts.research_ipo_subnew_empirical import (
            _eval_combined_portfolio,
            _load_registration_ipo_universe,
            _load_traded_rebal_windows,
        )

        var_dir = self.hub.legacy_var_dir
        stk_data, tcal, d2i, bo_arr, bc_arr = _load_registration_ipo_universe(var_dir)
        lk_files = sorted((var_dir / "em" / "lockup").glob("*.parquet"))
        if not lk_files:
            return {"strategy_id": "ipo_subnew_contrarian", "metrics": {}, "scientific_score": 20.0}
        lk = pd.concat([pd.read_parquet(f) for f in lk_files], ignore_index=True)
        lk_sub = lk[lk["code"].isin(stk_data)].dropna(subset=["FREE_DATE"]).copy()
        lk_sub["fd"] = pd.to_datetime(lk_sub["FREE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
        lk_inst = lk_sub[lk_sub["FREE_SHARES_TYPE"].astype(str).str.contains("首发机构配售", na=False)].drop_duplicates(["code", "fd"])
        lk_all_map = lk_sub.groupby("code")["fd"].apply(list).to_dict()
        rev_map = _load_traded_rebal_windows(var_dir, tcal)

        prof = pd.read_parquet(var_dir / "profit.parquet")
        prof["nd"] = pd.to_datetime(prof["notice_date"].fillna(prof["update_date"]), errors="coerce").dt.strftime("%Y-%m-%d")
        prof["np_val"] = pd.to_numeric(prof["net_profit"], errors="coerce")
        prof = prof.dropna(subset=["code", "nd", "np_val"]).sort_values("nd")
        prof_map = {str(c): (g["nd"].tolist(), g["np_val"].values) for c, g in prof.groupby("code")}

        tp_raw = cfg.get("take_profit_pct", 0.18)
        uni, _ = _eval_combined_portfolio(
            stk_data,
            tcal,
            d2i,
            bo_arr,
            bc_arr,
            lk_inst,
            lk_all_map,
            prof_map,
            lk_pre20_ex_max=float(cfg.get("lk_pre20_ex_max", -0.07)),
            lk_rel_iss_max=float(cfg.get("lk_rel_iss_max", 0.90)),
            lk_turn_max=float(cfg.get("lk_turn_max", 8.0)),
            wash_rel_iss_max=float(cfg.get("wash_rel_iss_max", 0.25)),
            wash_ex5_max=float(cfg.get("wash_ex5_max", -0.10)),
            wash_turn_max=float(cfg.get("wash_turn_max", 5.5)),
            hold_days=int(cfg.get("hold_days", 15)),
            lk_entry_mode=str(cfg.get("lk_entry_mode", "F0_open")),
            take_profit_pct=float(tp_raw) if tp_raw else None,
            orthogonalize_u3=bool(cfg.get("orthogonalize_u3", True)),
            orthogonalize_rebal=bool(cfg.get("orthogonalize_rebal", True)),
            rev_map=rev_map,
        )
        return {
            "strategy_id": "ipo_subnew_contrarian",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── Dispatcher ───────────────────────────────────────────────────────────
    def run_task(self, strategy_id: str, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        if strategy_id == "ipo_subnew_contrarian":
            return self.backtest_ipo_subnew_contrarian(cfg, n_trials=n_trials)
        if strategy_id == "futures_basis_calendar":
            return self.backtest_futures_basis_calendar(cfg, n_trials=n_trials)
        if strategy_id == "pv_rebalance_ml":
            from carbon_quant.ml import get_pv_ml_researcher

            return get_pv_ml_researcher().evaluate_rebalance_pv_model(cfg, n_trials=n_trials)
        if strategy_id == "pv_market_ml":
            from carbon_quant.ml import get_pv_ml_researcher

            return get_pv_ml_researcher().evaluate_market_pv_model(cfg, n_trials=n_trials)
        if strategy_id == "index_weight_adjust":
            return self.backtest_index_weight_adjust(cfg, n_trials=n_trials)
        if strategy_id == "csi1000_rebalance_flow":
            return self.backtest_csi1000_rebalance_flow(cfg, n_trials=n_trials)
        if strategy_id == "calendar_style_rotation":
            return self.backtest_calendar_style_rotation(cfg, n_trials=n_trials)
        if strategy_id == "dividend_fcf_quality":
            return self.backtest_dividend_fcf_quality(cfg, n_trials=n_trials)
        if strategy_id == "hstech_weight_cap":
            return self.backtest_hstech_weight_cap(cfg, n_trials=n_trials)
        if strategy_id == "chip_concentration":
            return self.backtest_chip_concentration(cfg, n_trials=n_trials)
        if strategy_id == "pead_earnings_drift":
            return self.backtest_pead_earnings(cfg, n_trials=n_trials)
        if strategy_id == "cross_sectional_momentum":
            return self.backtest_cross_sectional_factor(cfg, n_trials=n_trials)
        return self.backtest_csi_rebalance(cfg, n_trials=n_trials)
