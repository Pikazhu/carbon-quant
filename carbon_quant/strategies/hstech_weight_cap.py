from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.strategies.base import BaseQuantStrategy, SellPlan, StrategySignal


class HSTECHWeightCapStrategy(BaseQuantStrategy):
    """
    Causally Verified Cross-Market Strategy: Hang Seng TECH Index (HSTECH, ~$37.1B USD / ~2,680亿 RMB Passive AUM)
    Quarterly Rebalance & 8% Weight-Cap Reset Strategy (Mar / Jun / Sep / Dec — 4x/yr, Hong Kong Stock Connect tradable).

    Empirically Calibrated to True Mainland HK Connect Costs (~92bp round-trip) + +2d T+2 Settlement Lock
    & Benchmarked Against A-Share O6 Opportunity Cost (+0.12%/td) across 23 Quarters (2021-03..2026-09):
      - HSTECH Official Additions (`action == "add"`):
        * Two-Wave Sell-Pop & Dip-Rebuy (`Ann+1_open`, TP +4% -> Rebuy >=3% pullback before E-3 -> E-1_Thu):
          net +2.90% (+1.77% Net Value-Add vs O6, WR 71.4%, t=+1.89)
        * Short Pre-Ambush (`Ann-5 -> Ann+3`, p=60% ex-ante): net +3.96% (+2.86% NVA vs O6) vs wasteful Ann-20->Ann-1 (-2.20% NVA)
        * Late non-pullback entry (`E-3 -> E-1_Thu`): net -0.13% (WATCH only, do NOT chase!)
      - HSTECH 8% Weight-Cap Resets (`action == "weight_up"`):
        * Large official reset `dw >= +1.50%` (`Ann+1_open -> E-1_Thu`, n=17): net +2.16% (+0.84% NVA vs O6, WR 64.7%, t=+1.22)
        * Moderate reset `dw < +1.50%`: net +0.31%~+0.75% (fails to beat O6 + T+2 -> WATCH only)
        * Pre-announcement PIT drift predictor: 86.2% precision (n=29), net <= +1.21% (-0.47% NVA vs O6 -> WATCH only)
    """

    strategy_id = "hstech_weight_cap"
    display_name = "港股通恒生科技季检新进与8%调权策略 (一年4期·含T+2)"
    supported_markets = ["HK_EQUITY", "CN_ASHARE"]
    horizon_days_default = 7

    def __init__(self, hub: Optional[DataHub] = None) -> None:
        self.hub = hub or get_data_hub()

    def _resolve_hstech_dir(self) -> Optional[Path]:
        for cand in (
            self.hub.data_dir / "hstech",
            (self.hub.legacy_var_dir / "hstech") if self.hub.legacy_var_dir is not None else None,
        ):
            if cand is not None and cand.exists():
                return cand
        return None

    def _find_bar_dirs(self, hdir: Path) -> List[Path]:
        return [
            d
            for d in (
                hdir / "adjusted",
                hdir / "daily",
                (self.hub.legacy_var_dir / "daily") if self.hub.legacy_var_dir is not None else None,
            )
            if d is not None and d.exists()
        ]

    @staticmethod
    def _load_hk_bars(bar_dirs: List[Path], code_hk: str) -> pd.DataFrame:
        fp = next((bd / f"{code_hk}.parquet" for bd in bar_dirs if (bd / f"{code_hk}.parquet").exists()), None)
        if fp is None:
            return pd.DataFrame()
        try:
            df = pd.read_parquet(fp, columns=["date", "open", "close"])
            df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            return df.sort_values("dstr").drop_duplicates("dstr").set_index("dstr")
        except Exception:
            return pd.DataFrame()

    def _compute_post_ann_stats(
        self,
        code_hk: str,
        ann_str: str,
        cutoff: str,
        live_px: float,
        bar_dirs: List[Path],
        bm_df: pd.DataFrame,
    ) -> Tuple[float, float, float]:
        """Returns (latest_price, post_ann_excess_pct, drawdown_from_post_ann_peak_excess_pct)."""
        kdf = self._load_hk_bars(bar_dirs, code_hk)
        cur_px = float(live_px or 0.0)
        if kdf.empty:
            return cur_px, 0.0, 0.0
        sub_cut = kdf[kdf.index <= cutoff]
        if cur_px <= 0 and not sub_cut.empty:
            cur_px = float(sub_cut["close"].iloc[-1] or 0.0)
        if bm_df.empty:
            return cur_px, 0.0, 0.0
        after_ann = [d for d in sub_cut.index if d > ann_str and d in bm_df.index]
        if not after_ann:
            return cur_px, 0.0, 0.0
        d0 = after_ann[0]
        p0 = float(sub_cut.at[d0, "open"] or sub_cut.at[d0, "close"] or 0.0)
        b0 = float(bm_df.at[d0, "open"] or bm_df.at[d0, "close"] or 0.0)
        if p0 <= 0 or b0 <= 0:
            return cur_px, 0.0, 0.0

        rel_series: List[float] = []
        for d in after_ann:
            pd_c = float(sub_cut.at[d, "close"] or 0.0)
            bd_c = float(bm_df.at[d, "close"] or 0.0)
            if pd_c > 0 and bd_c > 0:
                rel_series.append(((pd_c / p0 - 1.0) - (bd_c / b0 - 1.0)) * 100.0)
        if not rel_series:
            return cur_px, 0.0, 0.0
        cur_ex = rel_series[-1]
        # Blend latest live quote relative to latest benchmark close if available
        if live_px > 0 and after_ann:
            b_last = float(bm_df.at[after_ann[-1], "close"] or b0)
            if b_last > 0:
                cur_ex = ((live_px / p0 - 1.0) - (b_last / b0 - 1.0)) * 100.0
        peak_ex = max(rel_series)
        dd_from_peak = cur_ex - peak_ex
        return cur_px, round(cur_ex, 2), round(min(0.0, dd_from_peak), 2)

    def generate_signals(
        self,
        as_of_date: Optional[str] = None,
        min_delta_weight: float = 0.005,
        top_n: int = 8,
        **kwargs: Any,
    ) -> List[StrategySignal]:
        cutoff = (as_of_date or date.today().isoformat())[:10]
        hdir = self._resolve_hstech_dir()
        if hdir is None:
            return []
        ev_p = hdir / "events.parquet"
        w_p = (hdir / "weights.parquet") if (hdir / "weights.parquet").exists() else (hdir / "constituents.parquet")
        if not ev_p.exists() and not w_p.exists():
            return []

        d_cut = date.fromisoformat(cutoff)
        bar_dirs = self._find_bar_dirs(hdir)
        bm_df = pd.DataFrame()
        bm_p = hdir / "benchmark.parquet"
        if bm_p.exists():
            try:
                bm_df = pd.read_parquet(bm_p, columns=["date", "open", "close"])
                bm_df["dstr"] = pd.to_datetime(bm_df["date"]).dt.strftime("%Y-%m-%d")
                bm_df = bm_df.sort_values("dstr").drop_duplicates("dstr").set_index("dstr")
            except Exception:
                bm_df = pd.DataFrame()

        stored_score = self.hub.list_strategy_scores().get(self.strategy_id) or {}
        sci_est = float(stored_score.get("scientific_score") or 68.5)
        cred = 0.45 + 0.55 * min(1.0, max(0.0, sci_est / 100.0))

        # 1. Active officially announced quarterly rebalance window (ann_str <= cutoff < eff_str)
        if ev_p.exists():
            ev = pd.read_parquet(ev_p)
            ev["ann_str"] = pd.to_datetime(ev["announced_at"], errors="coerce").dt.strftime("%Y-%m-%d")
            ev["eff_str"] = pd.to_datetime(ev["effective"], errors="coerce").dt.strftime("%Y-%m-%d")
            act = ev[(ev["ann_str"] <= cutoff) & (ev["eff_str"] > cutoff)].copy()

            if not act.empty:
                act_adds = act[(act["action"] == "add") & (act["new_weight"] >= min_delta_weight)].sort_values("new_weight", ascending=False)
                act_wups = act[(act["action"] == "weight_up") & (act["delta_weight"] >= min_delta_weight)].sort_values("delta_weight", ascending=False)
                cand_rows = list(act_adds.head(top_n).to_dict("records")) + list(act_wups.head(top_n).to_dict("records"))

                hk_px_map: Dict[str, float] = {}
                try:
                    hk_q = self.hub.get_live_quotes([f"{str(r['code'])[:5].zfill(5)}.HK" for r in cand_rows])
                    for k_q, v_q in hk_q.items():
                        px_v = float(v_q.get("price") or v_q.get("last_close") or 0.0)
                        if px_v > 0:
                            hk_px_map[k_q[:5].zfill(5)] = px_v
                except Exception:
                    pass

                out: List[StrategySignal] = []
                for r in cand_rows:
                    code_hk = str(r["code"])
                    c5 = code_hk[:5].zfill(5)
                    act_type = str(r.get("action") or "weight_up")
                    ann_s = str(r["ann_str"])
                    eff_d = date.fromisoformat(str(r["eff_str"]))
                    e0_fri_str = (eff_d - timedelta(days=3 if eff_d.weekday() == 0 else 1)).isoformat()
                    e1_thu_str = self.hub.get_prev_trading_day(e0_fri_str, include_self=False)
                    td_since_ann = max(0, self.hub.count_trading_days_between(ann_s, cutoff))

                    cur_hk_px, post_ex_pct, dd_peak_pct = self._compute_post_ann_stats(
                        code_hk, ann_s, cutoff, hk_px_map.get(c5, 0.0), bar_dirs, bm_df
                    )
                    dw_pct = float(r["delta_weight"]) * 100.0
                    flow_yi = (dw_pct / 100.0) * 2680.0
                    lim_px = round(cur_hk_px * 1.02, 2) if cur_hk_px > 0 else 0.0

                    if act_type == "add":
                        ev_type = "HSTECH_ADD"
                        wr_est = 71.4
                        worst_est = -6.5
                        t_est = 1.89
                        rng_lbl = "-6.5% ~ +12.5% (80%区间)"
                        if td_since_ann <= 2 and post_ex_pct <= 6.0:
                            direction = "BUY"
                            exp_r = 2.35
                            canon_hold = 7
                            entry_win = f"官宣后首波窗口（两波段法：超额≥+4%先止盈，回踩≥3%港币T+0买回持至周四 {e1_thu_str}）"
                            stage_guide = "首波两日内建仓；若次日冲高超额≥+4%可先行止盈，之后在E-3前利用港币T+0资金监测回踩≥3%买回（免额外T+2）"
                        elif td_since_ann > 2 and cutoff < e1_thu_str and dd_peak_pct <= -3.0 and post_ex_pct <= 8.0:
                            direction = "BUY"
                            exp_r = 1.85
                            canon_hold = max(3, self.hub.count_trading_days_between(cutoff, e1_thu_str))
                            entry_win = f"官宣冲高后已回踩 {dd_peak_pct:.1f}%（第二波低吸窗，持至周四 {e1_thu_str} 兑现）"
                            stage_guide = f"触发第二波回踩买回信号（较公告后高点回撤 {dd_peak_pct:.1f}%），可低吸持至E-1周四 {e1_thu_str}"
                        else:
                            direction = "WATCH"
                            exp_r = 0.25
                            canon_hold = 5
                            entry_win = f"已过官宣首波窗（公告后超额 {post_ex_pct:+.1f}%）· 严禁追高，仅回踩≥3%再低吸"
                            stage_guide = "23期实证显示公告后中后段直接追高净收益仅-0.13%~+0.25%（不敌O6+T+2），仅作为观察等待回踩≥3%"
                        rationale = (
                            f"[恒生科技官方新纳入·约2680亿被动追踪] 正式公布纳入并赋予 {float(r['new_weight'])*100:.2f}% 权重"
                            f"（约 {flow_yi:.1f}亿等值人民币被动买盘）；已扣约92bp港股通双边摩擦，"
                            f"公告以来超额 {post_ex_pct:+.1f}%（高点回撤 {dd_peak_pct:.1f}%）。"
                        )
                    else:
                        ev_type = "HSTECH_WEIGHT_CAP_UP"
                        wr_est = 64.7 if dw_pct >= 1.50 else 58.3
                        worst_est = -5.5
                        t_est = 1.22 if dw_pct >= 1.50 else 0.60
                        rng_lbl = "-5.5% ~ +10.5% (80%区间)"
                        canon_hold = 8
                        if dw_pct >= 1.50 and td_since_ann <= 3:
                            direction = "BUY"
                            exp_r = 2.16
                            entry_win = f"公告大幅重置窗口（建议 {ann_s} 次日起限价建仓，持至周四 {e1_thu_str} 收盘兑现）"
                            stage_guide = "8%上限大幅回补（dw≥+1.5%）：23期实证Ann+1→E-1周四净赚+2.16%（胜率64.7%），避开E-0周五尾盘砸盘"
                        else:
                            direction = "WATCH"
                            exp_r = round(max(0.20, min(0.85, 0.75 * (dw_pct / 0.8))), 2)
                            entry_win = f"权重上调 +{dw_pct:.2f}% 幅度温和（扣92bp与T+2占资后未跑赢A股上位策略，仅作观察）"
                            stage_guide = "实证表明 dw<+1.5% 的温和调权扣92bp+T+2后净增值跑输全天候O6（仅+0.3%~+0.8%），仅作跟踪对比"
                        rationale = (
                            f"[恒生科技8%上限季度调权·约2680亿被动AUM] 官方权重 {float(r['old_weight'])*100:.2f}%→{float(r['new_weight'])*100:.2f}% "
                            f"(+{dw_pct:.2f}%，约 {flow_yi:.1f}亿被动增配)；已扣约92bp双边成本及T+2占资影响。"
                        )

                    occ_days = canon_hold + 2
                    hold_eff = max(10.0, float(occ_days))
                    q_sc = round(max(12.0, min(92.0, 54.0 + (exp_r * (15.0 / hold_eff)) * 8.2 * cred)), 2)
                    cap_ann = round(((1.0 + exp_r / 100.0) ** (252.0 / float(occ_days)) - 1.0) * 100.0, 2)
                    out.append(
                        StrategySignal(
                            code=code_hk,
                            name=str(r["name"]),
                            market="HK",
                            strategy_id=self.strategy_id,
                            index_code="HSTECH",
                            event_type=ev_type,
                            direction=direction,
                            consensus_tier="NON_CONSENSUS_SWEET_SPOT",
                            quant_score=q_sc,
                            inclusion_prob=1.0,
                            confidence=0.82 if direction == "BUY" else 0.65,
                            current_price=round(cur_hk_px, 2),
                            admc_yi=0.0,
                            adv20_yi=0.0,
                            est_weight_delta_pct=round(dw_pct, 2),
                            net_passive_flow_yi=round(flow_yi, 2),
                            flow_impact_days=0.0,
                            expected_return_pct=exp_r,
                            capital_annualized_return_pct=cap_ann,
                            as_of_date=cutoff,
                            entry_window=entry_win,
                            sell_plan=SellPlan(
                                expected_peak_window=f"执行前周四 {e1_thu_str} 收盘（实证优于 E-0 周五 {e0_fri_str} 兑现潮）",
                                target_exit_date=e1_thu_str,
                                expected_holding_days=canon_hold,
                                take_profit_pct=4.5,
                                stop_loss_pct=0.0,
                                time_stop_rule=f"最迟于 {e1_thu_str}（或 E-0 {e0_fri_str}）收盘前清仓；卖出后资金 T+2 才解锁买 A 股，期间可 T+0 复投港股通",
                                crowding_exit_rule="同步规避权重超8%被压仓或剔除的标的（实证显著跑输，E-0前勿碰）",
                            ),
                            factor_scores={"hstech_rebalance_net": q_sc},
                            rationale=rationale,
                            extra={
                                "is_official_announced": True,
                                "official_confirmed_mode": True,
                                "old_weight_pct": round(float(r["old_weight"]) * 100.0, 2),
                                "new_weight_pct": round(float(r["new_weight"]) * 100.0, 2),
                                "effective_date": str(r["eff_str"]),
                                "rebalance_close_date": e0_fri_str,
                                "canonical_hk_hold_days": canon_hold,
                                "ashare_occupied_days_incl_t2": occ_days,
                                "hk_connect_rt_fee_bps": 92.0,
                                "suggested_buy_limit_price": lim_px,
                                "post_ann_excess_pct": post_ex_pct,
                                "pullback_from_peak_pct": dd_peak_pct,
                                "staged_or_rebuy_guidance": stage_guide,
                                "return_interval_label": rng_lbl,
                                "empirical_win_rate_pct": wr_est,
                                "empirical_worst_period_pct": worst_est,
                                "empirical_t_stat": t_est,
                            },
                        )
                    )
                out.sort(key=lambda s: (0 if s.direction == "BUY" else 1, -float(s.expected_return_pct), -float(s.est_weight_delta_pct)))
                return out[: max(top_n, 8)]

        # 2. Pre-announcement monitoring in Feb/May/Aug/Nov (WATCH only — zero hindsight!)
        if d_cut.month not in (2, 5, 8, 11) or not w_p.exists():
            return []
        wdf = pd.read_parquet(w_p)
        if "side" in wdf.columns:
            wdf = wdf[wdf["side"] == "after"].copy()
        wdf["eff_str"] = pd.to_datetime(wdf["effective"], errors="coerce").dt.strftime("%Y-%m-%d")
        latest_eff = wdf[wdf["eff_str"] <= cutoff]["eff_str"].max()
        if not latest_eff or pd.isna(latest_eff):
            return []
        last_w = wdf[wdf["eff_str"] == latest_eff].copy()
        drifts: List[Dict[str, Any]] = []
        for r in last_w.to_dict("records"):
            c_hk = str(r["code"])
            w0 = float(r.get("weight") if r.get("weight") is not None else (r.get("new_weight") or 0.0))
            if w0 <= 0:
                continue
            df_h = self._load_hk_bars(bar_dirs, c_hk)
            if df_h.empty:
                continue
            s0 = df_h[df_h.index >= str(latest_eff)].head(1)
            s1 = df_h[df_h.index <= cutoff].tail(1)
            if s0.empty or s1.empty:
                continue
            p0, p1 = float(s0["close"].iloc[0]), float(s1["close"].iloc[0])
            if p0 > 0 and p1 > 0:
                drifts.append({"code": c_hk, "name": str(r["name"]), "w0": w0, "ret_since": p1 / p0 - 1.0, "px": p1})
        if not drifts:
            return []
        ddf = pd.DataFrame(drifts)
        port_mult = float((ddf["w0"] * (1.0 + ddf["ret_since"])).sum() / max(float(ddf["w0"].sum()), 1e-6))
        ddf["est_cur_w"] = ddf["w0"] * (1.0 + ddf["ret_since"]) / max(port_mult, 1e-6)
        cands = ddf[(ddf["w0"] >= 0.070) & (ddf["est_cur_w"] <= 0.073)].copy()
        cands["est_dw_pct"] = (0.08 - cands["est_cur_w"]) * 100.0
        cands = cands.sort_values("est_dw_pct", ascending=False).head(4)

        hs_sched = self.hub.get_index_next_rebalance_schedule("HSTECH", ref_date=cutoff) if hasattr(self.hub, "get_index_next_rebalance_schedule") else None
        out_w: List[StrategySignal] = []
        for r in cands.to_dict("records"):
            dw_pct = float(r["est_dw_pct"])
            flow_yi = (dw_pct / 100.0) * 2680.0
            cur_px = float(r["px"])
            canon_hold = 8
            exp_r = 0.50
            q_sc = round(max(12.0, min(62.0, 54.0 + (exp_r * (15.0 / 10.0)) * 8.2 * cred)), 2)
            out_w.append(
                StrategySignal(
                    code=str(r["code"]),
                    name=str(r["name"]),
                    market="HK",
                    strategy_id=self.strategy_id,
                    index_code="HSTECH",
                    event_type="HSTECH_WEIGHT_CAP_WATCH",
                    direction="WATCH",
                    consensus_tier="NON_CONSENSUS_SWEET_SPOT",
                    quant_score=q_sc,
                    inclusion_prob=0.86,
                    confidence=0.68,
                    current_price=round(cur_px, 2),
                    admc_yi=0.0,
                    adv20_yi=0.0,
                    est_weight_delta_pct=round(dw_pct, 2),
                    net_passive_flow_yi=round(flow_yi, 2),
                    flow_impact_days=0.0,
                    expected_return_pct=exp_r,
                    capital_annualized_return_pct=round(((1.0 + exp_r / 100.0) ** (252.0 / 10.0) - 1.0) * 100.0, 2),
                    as_of_date=cutoff,
                    entry_window="PIT漂移预监测（23期实证显示提前埋伏8%回补净收益跑输O6，等待官方季检公告确认再决定）",
                    sell_plan=SellPlan(
                        expected_peak_window="季度调权执行前周四收盘 (3/6/9/12月首个周五前一日)",
                        target_exit_date=str((hs_sched or {}).get("rebalance_close_date") or (d_cut + timedelta(days=18)).isoformat()),
                        expected_holding_days=canon_hold,
                        take_profit_pct=4.5,
                        stop_loss_pct=0.0,
                        time_stop_rule="待官方公告确认增配>=+1.5%或新纳入后再入场",
                        crowding_exit_rule="提前埋伏权重回补股扣92bp+T+2后不敌A股O6，仅保留监测",
                    ),
                    factor_scores={"hstech_weight_watch": q_sc},
                    rationale=(
                        f"[恒生科技8%上限回补预监测·PIT命中率86.2%] 上期权重 {r['w0']*100:.1f}% 漂移至约 {r['est_cur_w']*100:.2f}%，"
                        f"有望回补至8.0%（约 {flow_yi:.1f}亿被动增配）；实证扣92bp与T+2后须等官宣确认且幅度≥+1.5%才值得切换资金。"
                    ),
                    extra={
                        "est_cur_weight_pct": round(float(r["est_cur_w"]) * 100.0, 2),
                        "canonical_hk_hold_days": canon_hold,
                        "ashare_occupied_days_incl_t2": canon_hold + 2,
                        "hk_connect_rt_fee_bps": 92.0,
                        "suggested_buy_limit_price": round(cur_px * 1.02, 2) if cur_px > 0 else 0.0,
                        "staged_or_rebuy_guidance": "预监测观察标的：暂不提前锁死A股O6弹药，待恒生盘后季检正式公告后再决策",
                        "return_interval_label": "-5.5% ~ +10.5% (80%区间)",
                        "empirical_win_rate_pct": 55.0,
                        "empirical_worst_period_pct": -5.5,
                        "empirical_t_stat": 0.54,
                    },
                )
            )
        return out_w
