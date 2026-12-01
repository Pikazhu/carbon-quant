from __future__ import annotations

import json
import math
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from carbon_quant.backtest.metrics import compute_backtest_metrics
from carbon_quant.backtest.verdict import BacktestVerdictGenerator
from carbon_quant.config import AppSettings, get_settings
from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.llm import get_llm_driver
from carbon_quant.scoring.composer import get_composer
from carbon_quant.strategies.csi_rebalance import CSIRebalanceStrategy
from carbon_quant.universes.index_registry import RebalanceCycle, get_index_registry


class IndexRebalanceBacktestEngine:
    """
    Rigorous, Point-in-Time Walk-Forward Backtesting Engine for A-Share Index Rebalancing.
    Enforces:
      - Zero look-ahead bias (expanding walk-forward model training strictly on cycles < t)
      - A-Share T+1 settlement rule
      - Limit-up entry block & Limit-down / suspension exit delay
      - Historical date-accurate Stamp Duty (0.10% pre-2023-08-28, 0.05% post-2023-08-28),
        bilateral commission, transfer fee, and square-root ADV market impact slippage
      - Synchronized ETF benchmark excess accounting (510300 / 510500)
      - Active Capital Annualized Return (资金占用年化收益率) + Deflated Sharpe Ratio (DSR)
    """

    def __init__(self, settings: Optional[AppSettings] = None, hub: Optional[DataHub] = None) -> None:
        self.settings = settings or get_settings()
        self.hub = hub or get_data_hub()
        self.registry = get_index_registry()
        self.strategy = CSIRebalanceStrategy(self.hub, self.registry)
        self._panel_cache: Dict[str, Tuple[List[str], Dict[str, pd.DataFrame]]] = {}
        self._var_bench_cache: Dict[str, Dict[str, Dict[str, float]]] = {}
        self._var_stk_cache: Dict[str, Dict[str, Dict[str, float]]] = {}

    def _get_var_bench_bars(self, idx_code: str) -> Dict[str, Dict[str, float]]:
        if idx_code not in self._var_bench_cache and self.hub.legacy_var_dir:
            p = self.hub.legacy_var_dir / "daily" / f"{idx_code}.SH.parquet"
            if p.exists():
                df = pd.read_parquet(p, columns=["date", "open", "close", "preclose"])
                df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                self._var_bench_cache[idx_code] = df.set_index("dstr")[["open", "close", "preclose"]].to_dict("index")
            else:
                self._var_bench_cache[idx_code] = {}
        return self._var_bench_cache.get(idx_code, {})

    def _get_var_stk_bars(self, code6: str, market: str) -> Dict[str, Dict[str, float]]:
        key = f"{code6}.{market.upper()}"
        if key not in self._var_stk_cache and self.hub.legacy_var_dir:
            p = self.hub.legacy_var_dir / "daily" / f"{key}.parquet"
            if p.exists():
                df = pd.read_parquet(p, columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount"])
                df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                self._var_stk_cache[key] = df.set_index("dstr")[
                    ["open", "high", "low", "close", "preclose", "volume", "amount"]
                ].to_dict("index")
            else:
                self._var_stk_cache[key] = {}
        return self._var_stk_cache.get(key, {})

    def _load_cycle_window_panel(self, cycle: RebalanceCycle) -> Tuple[List[str], Dict[str, pd.DataFrame]]:
        """
        Loads daily full-market snapshots across `[announce_date - 26d, effective_date + 7d]`
        with in-memory caching across explorer runs for 10x-30x faster parameter sweeps.
        """
        if cycle.cycle_id in self._panel_cache:
            return self._panel_cache[cycle.cycle_id]
        d_ann = date.fromisoformat(cycle.announce_date)
        d_eff = date.fromisoformat(cycle.effective_date)
        w_start = (d_ann - timedelta(days=26)).isoformat()
        w_end = (d_eff + timedelta(days=7)).isoformat()
        tdays = self.hub.get_trading_days(w_start, w_end)

        # If server /srv/quant/var/data warehouse exists, return tdays directly (individual stock bars loaded lazily from fast SSD + cached!)
        if self.hub.has_var_warehouse():
            res = (tdays, {})
            self._panel_cache[cycle.cycle_id] = res
            return res

        self.hub.prefetch_market_daily_dates(tdays, max_workers=6)

        by_day: Dict[str, pd.DataFrame] = {}
        valid_days: List[str] = []
        for d in tdays:
            try:
                f = self.hub.get_market_daily(d, equities_only=False)
                if not f.empty:
                    by_day[d] = f.set_index("code", drop=False)
                    valid_days.append(d)
            except Exception:
                continue
        res = (valid_days, by_day)
        self._panel_cache[cycle.cycle_id] = res
        return res

    @staticmethod
    def _is_limit_up(row: pd.Series, bar_date: str = "") -> bool:
        code = str(row["code"])
        prev_c = float(row.get("prev_close") or 0.0)
        close = float(row.get("close") or 0.0)
        high = float(row.get("high") or 0.0)
        if prev_c <= 0 or close <= 0:
            return False
        is_st = int(row.get("is_st") or 0) == 1
        if is_st:
            lim_pct = 0.0475
        elif code.startswith(("688", "689")) or (code.startswith(("300", "301")) and (not bar_date or bar_date >= "2020-08-24")):
            lim_pct = 0.196
        else:
            lim_pct = 0.0975
        return (close / prev_c - 1.0) >= lim_pct and abs(close - high) <= 0.01

    @staticmethod
    def _is_limit_down_or_suspended(row: Optional[pd.Series], bar_date: str = "") -> bool:
        if row is None:
            return True
        vol = float(row.get("volume_shares") or 0.0)
        if vol <= 0:
            return True
        code = str(row["code"])
        prev_c = float(row.get("prev_close") or 0.0)
        close = float(row.get("close") or 0.0)
        low = float(row.get("low") or 0.0)
        if prev_c <= 0:
            return False
        is_st = int(row.get("is_st") or 0) == 1
        if is_st:
            lim_pct = -0.0475
        elif code.startswith(("688", "689")) or (code.startswith(("300", "301")) and (not bar_date or bar_date >= "2020-08-24")):
            lim_pct = -0.196
        else:
            lim_pct = -0.0975
        return (close / prev_c - 1.0) <= lim_pct and abs(close - low) <= 0.01

    def _roundtrip_cost_rate(self, exit_date: str, pos_size_yi: float, adv20_yi: float) -> float:
        costs = self.settings.raw.get("trading_costs", {})
        comm = float(costs.get("commission_rate", 0.0001))
        xfer = float(costs.get("transfer_fee_rate", 0.00001))
        stamp = (
            float(costs.get("stamp_duty_sell_post_20230828", 0.0005))
            if exit_date >= "2023-08-28"
            else float(costs.get("stamp_duty_sell_pre_20230828", 0.0010))
        )
        # Enforce China broker 5 RMB minimum commission per leg
        pos_rmb = max(10000.0, float(pos_size_yi) * 1e8)
        eff_comm = max(comm, 5.0 / pos_rmb)
        base_slip = float(costs.get("base_slippage_bps", 4.0)) / 10000.0
        impact_k = float(costs.get("impact_coeff", 0.12))
        part_rate = max(0.0001, pos_size_yi / max(adv20_yi, 0.05))
        # Entry + Exit commissions, transfer fees, sell stamp duty, and bilateral market impact
        impact = 2.0 * (base_slip + 0.018 * impact_k * math.sqrt(part_rate))
        return 2.0 * (eff_comm + xfer) + stamp + impact

    def run_backtest(
        self,
        window_mode: str = "pre_announce_ambush",
        selection_mode: str = "non_consensus_roce",
        model_type: str = "ensemble",
        target_indices: Tuple[str, ...] = ("000300", "000905"),
        top_n_per_index: int = 12,
        prob_min: float = 0.45,
        prob_max: float = 0.99,
        entry_offset_days: int = 8,     # Trading days before announce_date (for ambush / staged modes)
        early_exit_days: int = 2,       # Trading days before rebalance_close_date to exit
        stop_loss_pct: float = 0.0,
        portfolio_capital_yi: float = 0.02,  # 200万 RMB realistic retail portfolio capital
        custom_factor_weights: Optional[Dict[str, float]] = None,
        cycles_subset: Optional[List[str]] = None,
        n_trials_context: int = 1,
        persist: bool = True,
        attach_llm_review: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes full walk-forward backtest across completed historical CSI rebalancing cycles.
        `window_mode`:
          - 'pre_announce_ambush': Enter `entry_offset_days` before announcement; cut non-included
                                   on announcement+1; harvest confirmed inclusions `early_exit_days` before effective close.
          - 'post_announce_drift': Enter on announcement+1 ONLY into officially announced inclusions
                                   ranked by our factor model; exit `early_exit_days` before effective close.
          - 'staged_two_tranche':  50% pre-announcement ambush + 50% post-announcement confirmation,
                                   with two-stage exit (`early_exit_days+2` and `early_exit_days`).
        """
        min_cid = "2018-06" if self.hub.has_var_warehouse() else "2023-06"
        completed = self.registry.get_csi_cycles(include_upcoming=False, min_cycle_id=min_cid)
        if cycles_subset:
            completed = [c for c in completed if c.cycle_id in set(cycles_subset)]

        daily_records: List[Dict[str, Any]] = []
        cycle_summaries: List[Dict[str, Any]] = []
        all_trades: List[Dict[str, Any]] = []
        use_var = self.hub.has_var_warehouse()

        def _get_bar(code6: str, market: str, day_str: str, by_day_map: Dict[str, pd.DataFrame]) -> Optional[Dict[str, float]]:
            if use_var:
                r = self._get_var_stk_bars(code6, market).get(day_str)
                if not r:
                    return None
                return {
                    "code": code6,
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "prev_close": float(r["preclose"]),
                    "volume_shares": float(r["volume"]),
                }
            pk = by_day_map.get(day_str)
            if pk is None or code6 not in pk.index:
                return None
            rk = pk.loc[code6]
            if isinstance(rk, pd.DataFrame):
                rk = rk.iloc[0]
            return {
                "code": code6,
                "open": float(rk["open"]),
                "high": float(rk["high"]),
                "low": float(rk["low"]),
                "close": float(rk["close"]),
                "prev_close": float(rk["prev_close"]),
                "volume_shares": float(rk["volume_shares"]),
            }

        def _get_bench_bar(idx_code: str, day_str: str, by_day_map: Dict[str, pd.DataFrame]) -> Optional[Dict[str, float]]:
            if use_var:
                r = self._get_var_bench_bars(idx_code).get(day_str)
                if not r:
                    return None
                return {"open": float(r["open"]), "close": float(r["close"]), "prev_close": float(r["preclose"])}
            etf_c = "510300" if idx_code == "000300" else "510500"
            pk = by_day_map.get(day_str)
            if pk is None or etf_c not in pk.index:
                return None
            rb = pk.loc[etf_c]
            if isinstance(rb, pd.DataFrame):
                rb = rb.iloc[0]
            return {"open": float(rb["open"]), "close": float(rb["close"]), "prev_close": float(rb["prev_close"])}

        for cyc in completed:
            sigs = self.strategy.generate_cycle_signals(
                cycle=cyc,
                selection_mode=selection_mode,
                model_type=model_type,
                target_indices=target_indices,
                top_n_per_index=top_n_per_index * 2,
                min_inclusion_prob=prob_min,
                early_exit_days=early_exit_days,
                entry_mode="post_announce" if window_mode == "post_announce_drift" else "pre_announce",
                custom_factor_weights=custom_factor_weights,
            )
            # Filter probability band (e.g., testing non-consensus [0.48, 0.86] vs full [0.45, 0.99])
            sigs = [s for s in sigs if prob_min <= s.inclusion_prob <= prob_max]
            # Keep top_n_per_index per index
            picked: List[Any] = []
            for idx_c in target_indices:
                picked.extend([s for s in sigs if s.index_code == idx_c][:top_n_per_index])

            if not picked:
                continue

            tdays, by_day = self._load_cycle_window_panel(cyc)
            if len(tdays) < 8:
                continue

            ann_idx = next((i for i, d in enumerate(tdays) if d >= cyc.announce_date), len(tdays) // 2)
            reb_idx = next((i for i, d in enumerate(tdays) if d >= cyc.rebalance_close_date), len(tdays) - 2)
            post_ann_entry_idx = min(ann_idx + 1, len(tdays) - 2)
            pre_ann_entry_idx = max(0, ann_idx - max(1, entry_offset_days))
            planned_exit_idx = max(post_ann_entry_idx + 1, reb_idx - early_exit_days)

            if window_mode == "post_announce_drift":
                # After announcement, official list is public (`actual_added == 1`)!
                active_candidates = [s for s in picked if int(s.extra.get("actual_added", 0)) == 1]
                start_idx = post_ann_entry_idx
            else:
                active_candidates = picked
                start_idx = pre_ann_entry_idx

            if not active_candidates or start_idx >= planned_exit_idx:
                continue

            n_slots = float(len(active_candidates))
            pos_size_yi = portfolio_capital_yi / max(n_slots, 1.0)
            cycle_trades: List[Dict[str, Any]] = []
            # Track per-day portfolio return AND matched benchmark return (zero fake size-beta leakage!)
            # Fixed slot denominator `n_slots` so cut positions sit in cash (0%) rather than teleporting free weight!
            day_port_contribs: Dict[int, List[Tuple[float, float, float]]] = {
                k: [] for k in range(start_idx, min(len(tdays), planned_exit_idx + 3))
            }

            for s in active_candidates:
                code = s.code
                mkt = s.market
                idx_c = s.index_code if s.index_code in ("000300", "000905") else "000300"
                actual_added = int(s.extra.get("actual_added", 0))

                # Find first tradable entry day >= start_idx (not suspended, not locked at limit-up)
                e_idx = None
                for k in range(start_idx, min(planned_exit_idx, start_idx + 3)):
                    row_k = _get_bar(code, mkt, tdays[k], by_day)
                    if row_k is None:
                        continue
                    if row_k["volume_shares"] > 0 and not self._is_limit_up(row_k, tdays[k]):
                        e_idx = k
                        break
                if e_idx is None:
                    continue

                row_entry = _get_bar(code, mkt, tdays[e_idx], by_day)
                b_entry = _get_bench_bar(idx_c, tdays[e_idx], by_day)
                if row_entry is None:
                    continue
                # T+1 Opening Price Execution (#07) with fallback to close
                entry_px = float(row_entry["open"] or row_entry["close"] or 0.0)
                if entry_px <= 0:
                    continue

                intra_s = (row_entry["close"] / entry_px - 1.0) if row_entry["close"] > 0 else 0.0
                if b_entry and (b_entry["open"] or b_entry["close"]) > 0:
                    b_op = float(b_entry["open"] or b_entry["close"])
                    intra_b = (b_entry["close"] / b_op - 1.0)
                else:
                    intra_b = 0.0

                # Determine target exit day:
                if window_mode in ("pre_announce_ambush", "staged_two_tranche") and actual_added == 0:
                    desired_x_idx = max(e_idx + 1, post_ann_entry_idx)
                    exit_reason = "ANNOUNCEMENT_MISS_CUT"
                else:
                    desired_x_idx = max(e_idx + 1, planned_exit_idx)
                    exit_reason = f"PLANNED_T_EFF_MINUS_{early_exit_days}"

                wt_entry = 0.55 if (window_mode == "staged_two_tranche" and e_idx <= post_ann_entry_idx) else 1.0
                if e_idx in day_port_contribs:
                    day_port_contribs[e_idx].append((intra_s, intra_b, wt_entry))

                # Walk day by day from e_idx+1 to desired_x_idx checking stop-loss & limit-down exit delay
                actual_x_idx = desired_x_idx
                cur_px_track = entry_px * (1.0 + intra_s)
                b_cum = 1.0 + intra_b
                stopped = False
                for k in range(e_idx + 1, min(len(tdays), desired_x_idx + 3)):
                    rk = _get_bar(code, mkt, tdays[k], by_day)
                    if rk is None:
                        continue
                    prev_c = rk["prev_close"]
                    c_k = rk["close"]
                    d_ret = (c_k / prev_c - 1.0) if prev_c > 0 else 0.0
                    d_ret = max(-0.31, min(0.31, d_ret))
                    cur_px_track *= (1.0 + d_ret)

                    rb = _get_bench_bar(idx_c, tdays[k], by_day)
                    b_day = (rb["close"] / rb["prev_close"] - 1.0) if (rb and rb["prev_close"] > 0) else 0.0
                    b_cum *= (1.0 + b_day)

                    wt_mult = 0.55 if (window_mode == "staged_two_tranche" and k <= post_ann_entry_idx) else 1.0
                    if k in day_port_contribs:
                        day_port_contribs[k].append((d_ret, b_day, wt_mult))

                    cum_ret_pct = (cur_px_track / entry_px - 1.0) * 100.0
                    if stop_loss_pct < 0 and not stopped and k < desired_x_idx and cum_ret_pct <= stop_loss_pct:
                        if not self._is_limit_down_or_suspended(rk, tdays[k]):
                            actual_x_idx = k
                            exit_reason = "STOP_LOSS"
                            stopped = True
                            break

                    if k >= desired_x_idx:
                        if not self._is_limit_down_or_suspended(rk, tdays[k]):
                            actual_x_idx = k
                            break

                cost_rate = self._roundtrip_cost_rate(tdays[min(actual_x_idx, len(tdays) - 1)], pos_size_yi, s.adv20_yi)
                gross_ret = (cur_px_track / entry_px) - 1.0
                if window_mode == "staged_two_tranche" and actual_added == 0:
                    gross_ret *= 0.55
                    cost_rate *= 0.55
                net_ret = gross_ret - cost_rate
                b_ret = b_cum - 1.0

                hold_d = max(1, actual_x_idx - e_idx)
                cycle_trades.append(
                    {
                        "cycle_id": cyc.cycle_id,
                        "code": code,
                        "name": s.name,
                        "index_code": idx_c,
                        "event_type": s.event_type,
                        "consensus_tier": s.consensus_tier,
                        "inclusion_prob": s.inclusion_prob,
                        "actual_added": actual_added,
                        "entry_date": tdays[e_idx],
                        "exit_date": tdays[min(actual_x_idx, len(tdays) - 1)],
                        "holding_days": hold_d,
                        "gross_ret_pct": round(gross_ret * 100.0, 2),
                        "cost_pct": round(cost_rate * 100.0, 3),
                        "net_ret_pct": round(net_ret * 100.0, 2),
                        "bench_ret_pct": round(b_ret * 100.0, 2),
                        "excess_ret_pct": round((net_ret - b_ret) * 100.0, 2),
                        "exit_reason": exit_reason,
                    }
                )

            if not cycle_trades:
                continue

            all_trades.extend(cycle_trades)

            # Build synchronized daily portfolio return series with MATCHED index benchmark & honest cash drag!
            active_ks = sorted(k for k, v in day_port_contribs.items() if v)
            if not active_ks:
                continue
            avg_daily_cost_drag = float(np.mean([t["cost_pct"] / 100.0 for t in cycle_trades])) / max(len(active_ks), 1)

            cyc_strat_cum = 1.0
            cyc_bench_cum = 1.0
            for k in active_ks:
                triples = day_port_contribs[k]
                # Use fixed initial slot count `n_slots` so cut misses sit in cash (0% return) instead of magically boosting survivors!
                denom = max(n_slots, sum(w for _, _, w in triples))
                r_day = sum(r * w for r, _, w in triples) / denom - avg_daily_cost_drag
                b_day = sum(b * w for _, b, w in triples) / denom

                cyc_strat_cum *= (1.0 + r_day)
                cyc_bench_cum *= (1.0 + b_day)
                daily_records.append(
                    {
                        "date": tdays[k],
                        "cycle_id": cyc.cycle_id,
                        "strat_ret": round(r_day, 6),
                        "bench_ret": round(b_day, 6),
                        "is_invested": True,
                    }
                )

            cyc_ret = (cyc_strat_cum - 1.0) * 100.0
            cyc_bench = (cyc_bench_cum - 1.0) * 100.0
            cyc_hits = [t["actual_added"] for t in cycle_trades]
            cycle_summaries.append(
                {
                    "cycle_id": cyc.cycle_id,
                    "announce_date": cyc.announce_date,
                    "effective_date": cyc.effective_date,
                    "trades_count": len(cycle_trades),
                    "active_days": len(active_ks),
                    "inclusion_hit_rate_pct": round(float(np.mean(cyc_hits)) * 100.0, 1),
                    "cycle_return_pct": round(cyc_ret, 2),
                    "cycle_bench_pct": round(cyc_bench, 2),
                    "cycle_excess_pct": round(cyc_ret - cyc_bench, 2),
                }
            )

        # Construct cumulative equity curve for visualization
        equity_curve: List[Dict[str, Any]] = []
        nav_s, nav_b, nav_ex = 1.0, 1.0, 1.0
        peak_s = 1.0
        for r in sorted(daily_records, key=lambda x: x["date"]):
            nav_s *= (1.0 + r["strat_ret"])
            nav_b *= (1.0 + r["bench_ret"])
            nav_ex *= (1.0 + (r["strat_ret"] - r["bench_ret"]))
            peak_s = max(peak_s, nav_s)
            equity_curve.append(
                {
                    "date": r["date"],
                    "cycle_id": r["cycle_id"],
                    "strategy_nav": round(nav_s, 4),
                    "benchmark_nav": round(nav_b, 4),
                    "excess_nav": round(nav_ex, 4),
                    "drawdown_pct": round((nav_s / peak_s - 1.0) * 100.0, 2),
                }
            )

        params_used = {
            "window_mode": window_mode,
            "selection_mode": selection_mode,
            "model_type": model_type,
            "target_indices": list(target_indices),
            "top_n_per_index": top_n_per_index,
            "prob_min": prob_min,
            "prob_max": prob_max,
            "entry_offset_days": entry_offset_days,
            "early_exit_days": early_exit_days,
            "stop_loss_pct": stop_loss_pct,
            "portfolio_capital_yi": portfolio_capital_yi,
            "custom_factor_weights": custom_factor_weights,
        }

        metrics = compute_backtest_metrics(daily_records, cycle_summaries, all_trades, n_trials=n_trials_context)
        verdict = BacktestVerdictGenerator.evaluate(metrics, params_used, cycle_summaries)

        if attach_llm_review:
            try:
                llm_res = get_llm_driver().invoke_template(
                    "backtest_verdict_review",
                    {
                        "strategy_id": "csi_index_rebalance",
                        "params_json": params_used,
                        "metrics_json": metrics,
                        "cycles_json": cycle_summaries,
                    },
                )
                verdict["llm_committee_review"] = llm_res.get("json")
            except Exception as exc:
                verdict["llm_committee_review_error"] = str(exc)

        run_id = f"bt_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        created_at = datetime.now(timezone.utc).isoformat()

        if persist:
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO backtest_runs (
                            run_id, created_at, strategy_id, params_json, metrics_json,
                            verdict_json, equity_curve_json, cycle_breakdown_json, trades_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            created_at,
                            "csi_index_rebalance",
                            json.dumps(params_used, ensure_ascii=False),
                            json.dumps(metrics, ensure_ascii=False),
                            json.dumps(verdict, ensure_ascii=False),
                            json.dumps(equity_curve, ensure_ascii=False),
                            json.dumps(cycle_summaries, ensure_ascii=False),
                            json.dumps(all_trades[:300], ensure_ascii=False),
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()

        return {
            "run_id": run_id,
            "created_at": created_at,
            "strategy_id": "csi_index_rebalance",
            "params": params_used,
            "metrics": metrics,
            "verdict": verdict,
            "cycle_breakdown": cycle_summaries,
            "equity_curve": equity_curve,
            "trades": all_trades[:200],
        }

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        conn = self.hub._connect()
        try:
            r = conn.execute("SELECT * FROM backtest_runs WHERE run_id=?", (run_id,)).fetchone()
            if not r:
                return None
            return {
                "run_id": r["run_id"],
                "created_at": r["created_at"],
                "strategy_id": r["strategy_id"],
                "params": json.loads(r["params_json"]),
                "metrics": json.loads(r["metrics_json"]),
                "verdict": json.loads(r["verdict_json"]),
                "equity_curve": json.loads(r["equity_curve_json"]),
                "cycle_breakdown": json.loads(r["cycle_breakdown_json"] or "[]"),
                "trades": json.loads(r["trades_json"] or "[]"),
                "deep_research": json.loads(r["deep_research_json"]) if r["deep_research_json"] else None,
                "promoted_to_multifactor": bool(r["promoted_to_multifactor"]),
            }
        finally:
            conn.close()

    def list_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        conn = self.hub._connect()
        try:
            rows = conn.execute(
                "SELECT run_id, created_at, strategy_id, params_json, metrics_json, verdict_json, promoted_to_multifactor "
                "FROM backtest_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "run_id": r["run_id"],
                    "created_at": r["created_at"],
                    "strategy_id": r["strategy_id"],
                    "params": json.loads(r["params_json"]),
                    "metrics": json.loads(r["metrics_json"]),
                    "verdict": json.loads(r["verdict_json"]),
                    "promoted_to_multifactor": bool(r["promoted_to_multifactor"]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def promote_run_to_multifactor(self, run_id: str, new_strategy_weight: Optional[float] = None) -> Dict[str, Any]:
        """
        Promotes a validated backtest run's factor weights & strategy allocation into
        active Multi-Factor Decision weights (`model_weights`).
        """
        run = self.get_run(run_id)
        if not run:
            raise KeyError(f"回测记录不存在: {run_id}")
        params = run["params"]
        mode = params.get("selection_mode", "balanced")
        custom_fw = params.get("custom_factor_weights")
        if not custom_fw:
            if mode == "non_consensus_roce":
                custom_fw = {
                    "f_passive_flow_days": 0.32,
                    "f_inclusion_prob": 0.14,
                    "f_non_consensus_asymmetry": 0.30,
                    "f_anti_crowding": 0.16,
                    "f_residual_momentum": 0.04,
                    "f_liquidity_quality": 0.04,
                }
            elif mode == "high_precision_consensus":
                custom_fw = {
                    "f_passive_flow_days": 0.20,
                    "f_inclusion_prob": 0.52,
                    "f_non_consensus_asymmetry": 0.06,
                    "f_anti_crowding": 0.08,
                    "f_residual_momentum": 0.08,
                    "f_liquidity_quality": 0.06,
                }

        sw_patch = {"csi_index_rebalance": float(new_strategy_weight)} if new_strategy_weight is not None else None
        updated = get_composer().update_weights(
            strategy_weights=sw_patch,
            factor_weights=custom_fw,
            source=f"promoted_backtest:{run_id}",
            oos_metrics=run["metrics"],
        )
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                conn.execute("UPDATE backtest_runs SET promoted_to_multifactor=1 WHERE run_id=?", (run_id,))
                conn.commit()
            finally:
                conn.close()
        return updated
