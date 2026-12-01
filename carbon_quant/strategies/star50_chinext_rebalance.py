from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from carbon_quant.data.adapters import get_market_prefix, norm_ticker
from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.factors.library import CrossSectionalFactorProcessor, FactorLibrary
from carbon_quant.strategies.base import BaseQuantStrategy, SellPlan, StrategySignal
from carbon_quant.universes.index_registry import get_index_registry


class STAR50ChiNextRebalanceStrategy(BaseQuantStrategy):
    """
    #34 Quarterly STAR 50 (000688, Mar/Jun/Sep/Dec) + Semi-Annual ChiNext (399006, Jun/Dec) Rebalance Strategy.
    Captures:
      - March & September exclusive quarterly STAR 50 (~2,400亿+ passive tracking AUM!) rebalance alpha
        where 688xxx stocks face zero CSI300/500 distraction;
      - June & December dual STAR 50 + ChiNext (~1,650亿+ passive AUM) official & pre-announce candidates,
        applying strict STAR (>=6m / mega-cap >=3m) & ChiNext (>=3m) IPO eligibility + #39 differentiated harvest.
    """

    strategy_id = "star50_chinext_rebal"
    display_name = "科创50(季调)·创业板指(半年调)成长被动资金流策略"
    supported_markets = ["CN_ASHARE"]
    horizon_days_default = 10

    def __init__(self, hub: Optional[DataHub] = None) -> None:
        self.hub = hub or get_data_hub()
        self.registry = get_index_registry()
        self._emp_cache: Optional[Dict[str, Any]] = None

    def _load_empirical_priors(self) -> Dict[str, Any]:
        if self._emp_cache is not None:
            return self._emp_cache
        fp = self.hub.data_dir / "star50_chinext_empirical.json"
        if fp.exists():
            try:
                self._emp_cache = json.loads(fp.read_text(encoding="utf-8"))
                return self._emp_cache
            except Exception:
                pass
        return {}

    def _pre_announce_candidates(
        self,
        index_code: str,
        cutoff: str,
        top_n: int = 8,
    ) -> List[Dict[str, Any]]:
        if not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return []
        daily_dir = self.hub.legacy_var_dir / "daily"
        if not daily_dir.exists():
            return []

        d_cut = date.fromisoformat(cutoff[:10])
        sb = self.hub.get_var_stock_basic()
        if sb.empty:
            return []

        if index_code == "000688":
            pool = sb[sb["code6"].str.startswith(("688", "689"))].copy()
            min_ipo_days = 183
            top_k_rank = 50
            in_buf, keep_buf = 40, 60
        else:
            pool = sb[sb["code6"].str.startswith(("300", "301"))].copy()
            min_ipo_days = 92
            top_k_rank = 100
            in_buf, keep_buf = 70, 130

        # Active listed filter & official IPO age rule
        pool["ipo_str"] = pool["ipo_date"].astype(str).str.slice(0, 10)
        pool["out_str"] = pool["out_date"].astype(str).str.slice(0, 10)
        pool = pool[(pool["ipo_str"] <= cutoff) & ((pool["out_str"] == "") | (pool["out_str"] == "NaT") | (pool["out_str"] > cutoff))].copy()
        cur_members = self.hub.get_var_index_members_pit(index_code, cutoff) or self.hub.get_index_members_pit(index_code, cutoff)
        if not cur_members:
            try:
                wdf = self.hub.get_index_weights_current(index_code, allow_network=False)
                if wdf is not None and not wdf.empty:
                    cur_members = {str(c)[:6].zfill(6) for c in wdf["code"]}
            except Exception:
                cur_members = set()
        if not cur_members:
            ml_mem_fp = self.hub.data_dir / "ml_cache" / "index_members.parquet"
            if ml_mem_fp.exists():
                try:
                    mdf = pd.read_parquet(ml_mem_fp)
                    idx_col = next((c for c in mdf.columns if "index" in c.lower()), mdf.columns[0])
                    code_col = next((c for c in mdf.columns if c.lower() in ("code", "con_code", "stock_code", "ticker")), None)
                    if code_col:
                        sub_m = mdf[mdf[idx_col].astype(str).str.contains(index_code, na=False)]
                        if "in_date" in sub_m.columns:
                            sub_m = sub_m[sub_m["in_date"].astype(str).str.slice(0, 10) <= cutoff]
                        if "out_date" in sub_m.columns:
                            od = sub_m["out_date"].astype(str).str.slice(0, 10)
                            sub_m = sub_m[(od == "") | (od == "NaT") | (od > cutoff)]
                        cur_members = {str(c)[:6].zfill(6) for c in sub_m[code_col]}
                except Exception:
                    pass
        if len(cur_members) < 20:
            return []

        # Estimate review-window ADV20 & market cap using local daily bars + PIT shares
        codes = pool["code6"].tolist()
        sh_df = self.hub.get_shares_as_of(codes, cutoff)
        sh_map = sh_df.set_index("code").to_dict("index") if not sh_df.empty else {}
        tdays = self.hub.get_trading_days((d_cut - timedelta(days=40)).isoformat(), cutoff)
        if len(tdays) < 10:
            return []
        d_win_start = tdays[max(0, len(tdays) - 20)]

        rows: List[Dict[str, Any]] = []
        for r in pool.to_dict("records"):
            c6 = str(r["code6"])
            nm = str(r.get("name") or c6)
            if "ST" in nm or "退" in nm:
                continue
            try:
                age_d = (d_cut - date.fromisoformat(str(r["ipo_str"])[:10])).days
            except Exception:
                age_d = 0
            # STAR 50 also allows post-IPO mega-caps >= 1 month if top-5 market cap
            req_age = min_ipo_days if c6 not in cur_members else 30
            if index_code == "000688" and age_d < min_ipo_days and age_d < 30:
                continue
            elif index_code != "000688" and age_d < req_age:
                continue

            mkt = "SH" if c6.startswith(("6", "5")) else "SZ"
            fp = daily_dir / f"{c6}.{mkt}.parquet"
            if not fp.exists():
                continue
            try:
                df_k = pd.read_parquet(fp, columns=["date", "close", "preclose", "amount", "is_st"])
                df_k["d"] = pd.to_datetime(df_k["date"]).dt.strftime("%Y-%m-%d")
                sub = df_k[(df_k["d"] >= d_win_start) & (df_k["d"] <= cutoff)]
                if len(sub) < 8 or int(sub["is_st"].iloc[-1]) == 1:
                    continue
                px = float(sub["close"].iloc[-1] or 0.0)
                if px <= 0:
                    continue
                adv20_yi = float(pd.to_numeric(sub["amount"], errors="coerce").mean() or 0.0) / 1e8
                sh = sh_map.get(c6) or {}
                tot_sh = float(sh.get("total_shares") or 0.0)
                unl_sh = float(sh.get("unlimited_shares") or tot_sh)
                if tot_sh <= 0:
                    continue
                mcap_yi = (px * tot_sh) / 1e8
                if age_d < min_ipo_days and index_code == "000688" and mcap_yi < 400.0:
                    continue
                pc = pd.to_numeric(sub["preclose"], errors="coerce").fillna(0.0).values
                cl = pd.to_numeric(sub["close"], errors="coerce").fillna(0.0).values
                dr = np.where((pc > 0) & (cl > 0), cl / pc - 1.0, 0.0)
                runup_20d = float(np.prod(1.0 + np.clip(dr, -0.35, 0.35)) - 1.0)
                raw_ff = min(1.0, max(0.01, unl_sh / tot_sh))
                ff_yi = mcap_yi * FactorLibrary.csindex_free_float_ratio(raw_ff)
                rows.append(
                    {
                        "code": c6,
                        "name": nm,
                        "px": px,
                        "mcap_yi": mcap_yi,
                        "ff_yi": ff_yi,
                        "adv20_yi": max(0.15, adv20_yi),
                        "runup_20d": runup_20d,
                        "in_before": 1 if c6 in cur_members else 0,
                    }
                )
            except Exception:
                continue

        if len(rows) < 20:
            return []
        df = pd.DataFrame(rows)
        # Liquidity screen (STAR50 keeps top-80% ADV, ChiNext keeps top-90% ADV)
        liq_floor = float(df["adv20_yi"].quantile(0.20 if index_code == "000688" else 0.10))
        elig = df[df["adv20_yi"] >= liq_floor].sort_values("mcap_yi", ascending=False).reset_index(drop=True)
        elig["rank"] = np.arange(1, len(elig) + 1)
        cands = elig[(elig["in_before"] == 0) & (elig["rank"] <= keep_buf + 8)].copy()
        if cands.empty:
            return []
        # Logistic inclusion probability around keep_buf / in_buf boundary
        cands["prob"] = 1.0 / (1.0 + np.exp((cands["rank"] - (top_k_rank + 2)) / 3.5))
        cands["prob"] = np.where(cands["rank"] <= in_buf, np.maximum(0.82, cands["prob"]), cands["prob"]).clip(0.25, 0.94)
        return cands[cands["prob"] >= 0.45].head(top_n).to_dict("records")

    def generate_signals(
        self,
        as_of_date: Optional[str] = None,
        top_n: int = 8,
        **kwargs: Any,
    ) -> List[StrategySignal]:
        cutoff = (as_of_date or date.today().isoformat())[:10]
        d_cut = date.fromisoformat(cutoff)
        aum_map = self.hub.get_total_passive_aum_by_index()
        stored_score = self.hub.list_strategy_scores().get(self.strategy_id) or {}
        emp_priors = self._load_empirical_priors()
        sci_sc = float(stored_score.get("scientific_score") or emp_priors.get("scientific_score") or 76.0)

        all_signals: List[StrategySignal] = []
        for idx_code in ("000688", "399006"):
            sched = self.registry.get_index_next_rebalance(idx_code, ref_date=cutoff, hub=self.hub)
            ann_d = str(sched["announce_date"])
            reb_d = str(sched["rebalance_close_date"])
            cyc_id = str(sched["cycle_id"])
            days_to_reb = int(sched.get("calendar_days_to_rebalance_close") or 999)
            days_to_ann = int(sched.get("calendar_days_to_announce") or 999)
            # Active only when rebalance window is within 32 calendar days ahead and not yet past E-0
            if cutoff > reb_d or days_to_ann > 28:
                continue

            aum_yi = float((aum_map.get(idx_code) or {}).get("total_passive_aum_yi") or (2400.0 if idx_code == "000688" else 1650.0))
            ff_denom = 31000.0 if idx_code == "000688" else 65000.0
            single_cap = 10.0 if idx_code == "000688" else 15.0

            off_evs = self.hub.get_official_rebalance_events(cyc_id)
            off_adds = [e for e in off_evs if e.get("index_code") == idx_code and e.get("action") == "add"]
            is_official = bool(off_adds) and cutoff >= ann_d
            if cutoff >= ann_d and not is_official:
                continue

            cross_by_code: Dict[str, Any] = {}
            if is_official:
                try:
                    cross_by_code = (self.hub.compute_official_cross_index_flow_ledger(cyc_id, as_of_date=cutoff) or {}).get("by_code") or {}
                except Exception:
                    cross_by_code = {}

            cand_rows: List[Dict[str, Any]] = []
            if is_official:
                codes = [str(e["code"])[:6].zfill(6) for e in off_adds]
                quotes = self.hub.get_live_quotes(codes)
                for e in off_adds:
                    c6 = str(e["code"])[:6].zfill(6)
                    q = quotes.get(c6) or {}
                    px = float(q.get("price") or q.get("last_close") or 0.0)
                    nm = str(q.get("name") or e.get("name") or c6)
                    if px <= 0 or "ST" in nm or "退" in nm:
                        continue
                    adv_yi = max(0.20, float(q.get("amount_rmb") or 1.5e8) / 1e8)
                    mcap_yi = float(q.get("mcap_yi") or 350.0)
                    flt_yi = float(q.get("float_mcap_yi") or mcap_yi * 0.5)
                    cx = cross_by_code.get(c6)
                    if cx:
                        flow_yi = float(cx["net_passive_flow_yi"])
                        fid = float(cx["flow_impact_days"])
                        est_w = sum(x["weight_pct"] for x in cx.get("inflow_indices") or [] if x["index_code"] == idx_code) or 1.0
                    else:
                        est_w = min(single_cap, max(0.15, flt_yi / ff_denom * 100.0))
                        flow_yi = (est_w / 100.0) * aum_yi
                        fid = flow_yi / adv_yi
                    cand_rows.append(
                        {
                            "code": c6,
                            "name": nm,
                            "px": px,
                            "mcap_yi": mcap_yi,
                            "adv20_yi": adv_yi,
                            "est_w": est_w,
                            "flow_yi": flow_yi,
                            "fid": fid,
                            "prob": 1.0,
                            "runup_20d": float(q.get("change_pct") or 0.0) / 100.0,
                            "cx_summary": str((cx or {}).get("flow_summary_text") or ""),
                        }
                    )
            else:
                pre_cands = self._pre_announce_candidates(idx_code, cutoff, top_n=top_n)
                quotes = self.hub.get_live_quotes([r["code"] for r in pre_cands]) if pre_cands else {}
                for r in pre_cands:
                    c6 = str(r["code"])
                    q = quotes.get(c6) or {}
                    px = float(q.get("price") or q.get("last_close") or r["px"])
                    est_w = min(single_cap, max(0.15, float(r["ff_yi"]) / ff_denom * 100.0))
                    flow_yi = (est_w / 100.0) * aum_yi
                    fid = flow_yi / max(0.20, float(r["adv20_yi"]))
                    cand_rows.append(
                        {
                            "code": c6,
                            "name": str(q.get("name") or r["name"]),
                            "px": px,
                            "mcap_yi": float(r["mcap_yi"]),
                            "adv20_yi": float(r["adv20_yi"]),
                            "est_w": est_w,
                            "flow_yi": flow_yi,
                            "fid": fid,
                            "prob": float(r["prob"]),
                            "runup_20d": float(r["runup_20d"]),
                            "cx_summary": "",
                        }
                    )

            if not cand_rows:
                continue

            emp_idx = (emp_priors.get("by_index") or {}).get(idx_code) or {}
            base_post_ev = float(emp_idx.get("post_ann_mean_excess_pct") or (2.15 if idx_code == "000688" else 1.85))
            wr_est = float(emp_idx.get("win_rate_pct") or 64.0)
            worst_est = float(emp_idx.get("worst_cycle_pct") or -4.8)
            t_est = float(emp_idx.get("t_stat") or 2.1)
            hold_d = max(5, int(self.hub.count_trading_days_between(cutoff, reb_d) or 10))
            td_to_reb = max(0, int(self.hub.count_trading_days_between(cutoff, reb_d)))
            e1_date = self.hub.shift_trading_days(reb_d, -1)
            e2_date = self.hub.shift_trading_days(reb_d, -2)

            df_c = pd.DataFrame(cand_rows)
            for r in df_c.to_dict("records"):
                p_inc = float(r["prob"])
                fid = float(r["fid"])
                runup = float(r["runup_20d"])
                if float(r["flow_yi"]) <= 0:
                    continue
                # Calibrate expected excess by inclusion prob + flow impact sweet spot - overheat chase penalty
                fid_mult = 0.72 if fid < 0.30 else (1.15 if fid <= 1.40 else 0.98)
                crowd_pen = max(0.0, (runup - 0.22) * 10.0)
                exp_ret = round((base_post_ev * fid_mult * (0.45 + 0.55 * p_inc)) - crowd_pen, 2)
                if is_official and cutoff > ann_d:
                    # Remaining time decay after official announcement
                    exp_ret = round(exp_ret * min(1.0, max(0.45, hold_d / 10.0)), 2)

                ev_15d = exp_ret
                cred = 0.45 + 0.55 * (sci_sc / 100.0)
                q_score = round(float(np.clip(54.0 + ev_15d * 8.2 * cred, 12.0, 96.0)), 2)
                cap_ann = round(((1.0 + max(-0.25, exp_ret / 100.0)) ** (252.0 / max(hold_d, 4)) - 1.0) * 100.0, 2)

                # Empirically calibrated harvest (EXP 5: STAR50 peaks E-2~E-1 & reverses E-3->E-0 -0.76%; ChiNext benefits from +6%/-3% Two-Wave WR 81.2%)
                twowave_note = ""
                if idx_code == "000688":
                    harvest_mode = "E2_E1_FRONT_HARVEST"
                    exit_d = e2_date if cutoff < e2_date else e1_date
                    peak_win = f"{exit_d[5:]} 提前E-2~E-1兑现（23期实证科创50于E-3→E-0反亏-0.76%，严禁留至{reb_d[5:]}之后）"
                    dir_flag = "BUY" if (is_official and q_score >= 66.0 and exp_ret >= 0.8 and td_to_reb > 3) else "WATCH"
                    ent_win = (
                        f"⚠️ 【科创50已近E-0 (剩{td_to_reb}日)】23期实证最后3日平均-0.76%(胜率仅34.8%)，勿再追买"
                        if (is_official and td_to_reb <= 3)
                        else (
                            f"🟢 【官宣确认·科创50季度调仓】公告后次日开盘建仓，提前于 {exit_d[5:]} (E-2~E-1) 兑现"
                            if is_official
                            else f"🟡 【科创50季度调仓预测候选】{ann_d} 公告后若入选再加大仓位"
                        )
                    )
                else:
                    twowave_note = "创业板指两波段优解(16期实证WR 81.2%, t=+3.73, NVA_O6=+1.46%)：冲高超额≥+6%可先止盈，E-3前回踩≥3%接回持至E-0"
                    if is_official and fid >= 0.85 and runup <= 0.08:
                        harvest_mode = "E0_CLOSING_AUCTION_SNIPE"
                        exit_d = reb_d
                        peak_win = f"{reb_d[5:]} 14:57收盘集合竞价承接被动买盘卖出（{twowave_note}）"
                    else:
                        harvest_mode = "E2_E1_FRONT_HARVEST"
                        exit_d = e1_date if cutoff < e1_date else reb_d
                        peak_win = f"{exit_d[5:]} 提前E-2~E-1或两波段兑现（{twowave_note}）"
                    dir_flag = "BUY" if (is_official and q_score >= 66.0 and exp_ret >= 0.8) else "WATCH"
                    ent_win = (
                        f"🟢 【官宣确认·创业板指半年调仓】公告后次日开盘起逢低建仓至 {reb_d[5:]}"
                        if is_official
                        else f"🟡 【创业板指半年调仓预测候选】{ann_d} 公告后若入选再加大仓位"
                    )

                idx_label = "科创50季度调仓" if idx_code == "000688" else "创业板指半年调仓"
                ev_type = "STAR50_QUARTERLY_ADD" if idx_code == "000688" else "CHINEXT_INDEX_ADD"
                all_signals.append(
                    StrategySignal(
                        code=str(r["code"]),
                        name=str(r["name"]),
                        market=get_market_prefix(str(r["code"])).upper(),
                        strategy_id=self.strategy_id,
                        index_code=idx_code,
                        event_type=ev_type,
                        direction=dir_flag,
                        consensus_tier="DEEP_CONSENSUS" if p_inc >= 0.85 else "NON_CONSENSUS_SWEET_SPOT",
                        quant_score=q_score,
                        inclusion_prob=round(p_inc, 3),
                        confidence=0.92 if is_official else round(0.50 + 0.35 * p_inc, 2),
                        current_price=round(float(r["px"]), 2),
                        admc_yi=round(float(r["mcap_yi"]), 2),
                        adv20_yi=round(float(r["adv20_yi"]), 2),
                        est_weight_delta_pct=round(float(r["est_w"]), 3),
                        net_passive_flow_yi=round(float(r["flow_yi"]), 3),
                        flow_impact_days=round(fid, 2),
                        expected_return_pct=exp_ret,
                        capital_annualized_return_pct=cap_ann,
                        as_of_date=cutoff,
                        entry_window=ent_win,
                        sell_plan=SellPlan(
                            expected_peak_window=peak_win,
                            target_exit_date=exit_d,
                            expected_holding_days=hold_d,
                            take_profit_pct=6.0 if idx_code == "399006" else 12.0,
                            stop_loss_pct=0.0,
                            time_stop_rule=f"最迟于 {exit_d} 收盘前清仓，不做机械价格止损；若 {ann_d} 未入选次日开盘无条件调出。",
                            crowding_exit_rule=(twowave_note or "科创50务必于E-2~E-1提前兑现，严禁在E-3至E-0滞留。") + " E-0 14:57 收盘集合竞价一次了结。",
                        ),
                        factor_scores={"flow_impact_days": round(fid, 2), "inclusion_prob": round(p_inc * 100, 1)},
                        rationale=(
                            f"[{idx_label}·{cyc_id}期] {'已官方确认纳入' if is_official else f'预计纳入概率 {p_inc*100:.0f}%'}；"
                            f"预估净被动买盘 {r['flow_yi']:+.2f}亿元 ({fid:.2f}天均量)，"
                            f"期望超额 {exp_ret:+.2f}%（胜率 {wr_est:.0f}%）。"
                        ),
                        extra={
                            "cycle_id": cyc_id,
                            "announce_date": ann_d,
                            "rebalance_close_date": reb_d,
                            "effective_date": str(sched["effective_date"]),
                            "is_official_announced": is_official,
                            "harvest_mode": harvest_mode,
                            "twowave_guidance": twowave_note,
                            "cross_index_flow_summary": str(r.get("cx_summary") or ""),
                            "empirical_win_rate_pct": wr_est,
                            "empirical_worst_period_pct": worst_est,
                            "empirical_t_stat": t_est,
                        },
                    )
                )

        all_signals.sort(key=lambda s: s.quant_score, reverse=True)
        return all_signals
