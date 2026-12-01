from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any, Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

from carbon_quant.data.hub import DataHub, get_data_hub


class EmpiricalRiskPenaltyEngine:
    """
    Scientifically Calibrated, Regime-Aware Bidirectional Risk & Crowding Penalty Overlay (Strict PIT).

    Calibrated on TWO separate out-of-sample empirical benchmarks so we NEVER over-penalize ("绝不矫枉过正")
    strong forced-ETF index rebalance opportunities:
      A. Event-Driven Forced-Flow Regime (`csi_index_rebalance`, `index_weight_adjust`, `csi1000_rebalance_flow`):
         Calibrated on 17 cycles / N=940 actual CSI 300+500 additions (2018-2026) + N=89 real PIT mutual-fund
         holdings (2023-2026):
           - High Equity Pledge (>=12%/-1.60% t=-2.23, >=20%/-2.06% t=-2.17): -2.0 / -3.5
           - Extreme Active Mutual Fund Crowding (>=15% float):
               * 5%~12% active fund ownership is empirically BULLISH (+4.1%~+5.1%, wr 76%~83%) -> 0 penalty!
               * >=15% triggers sharp POST-announce selling (-5.48% median) as active funds sell into passive ETFs:
                 PRE-announce caution -1.5/-2.5; POST-announce crowding drag -3.5/-5.0.
           - Imminent Lock-Up Overhang ([-5d, +35d], >=3%): light -1.0 / -2.0 / -3.0 (POST med -1.10%)
           - Short-Term Margin Surge (20d >= +25%): light -1.5 (PRE med -0.96%; static RZYEZB is neutral -> 0)
           - Block-Trade Distribution (25d >=20M, prem>=-2%): light -1.0 / -2.0 (PRE wr -4.9%)
           - Chip Dispersion & High Turn/Vol: empirically neutral/positive on 10-14d forced-flow events -> 0!
           - Deep 120d Drawdown: empirically +5.56% (t=+3.74) POSITIVE on rebalance adds -> REMOVED completely!
           - Hard cap: MAX_EVENT_PENALTY = 8.5 pts.
      B. General / Non-Event Multi-Factor Regime (`dividend_fcf_quality`, `chip_concentration`, `pead`, `momentum`, etc.):
         Calibrated on 10-year all-A-share 20-day holding OOS audits (`t = -2.04 ~ -5.55`), capped at 12.0 pts.
    """

    EVENT_FLOW_STRATEGIES: Set[str] = {
        "csi_index_rebalance",
        "index_weight_adjust",
        "csi1000_rebalance_flow",
        "hstech_weight_cap",
    }
    MAX_EVENT_PENALTY = 8.5
    MAX_GENERAL_PENALTY = 12.0
    MAX_TOTAL_PENALTY = 12.0  # Backward-compatible upper bound

    def __init__(self, hub: Optional[DataHub] = None) -> None:
        self.hub = hub or get_data_hub()

    @staticmethod
    def _is_a_share_equity(code: str) -> bool:
        c = str(code).strip()
        return len(c) == 6 and c.isdigit() and c.startswith(
            ("000", "001", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689")
        )

    def evaluate_batch(
        self,
        codes: Iterable[str],
        as_of_date: Optional[str] = None,
        strategy_regime_map: Optional[Dict[str, str]] = None,
        post_announce_codes: Optional[Iterable[str]] = None,
        allow_live_fund_fetch: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Evaluates all calibrated strict-PIT empirical risk & crowding overlays across `codes`.
        Returns `{code6: {"regime": str, "total_penalty": float, "penalties": [...], "fund_crowding": {...}}}`.
        """
        cutoff = (as_of_date or date.today().isoformat())[:10]
        eq_codes = sorted({str(c)[:6] for c in codes if self._is_a_share_equity(str(c))})
        reg_map = {str(k)[:6]: str(v) for k, v in (strategy_regime_map or {}).items()}
        post_set = {str(c)[:6] for c in (post_announce_codes or [])}

        out: Dict[str, Dict[str, Any]] = {}
        for c in eq_codes:
            is_ev = reg_map.get(c, "") in self.EVENT_FLOW_STRATEGIES
            out[c] = {
                "regime": "event_rebalance" if is_ev else "general_multifactor",
                "total_penalty": 0.0,
                "penalties": [],
                "fund_crowding": None,
            }
        if not eq_codes:
            return out

        # ── 1. Active Mutual Fund Crowding (Strict PIT Published Quarter, SQLite 7-day Cache) ──
        try:
            crowd_map = self.hub.get_mutual_fund_crowding_batch(
                eq_codes,
                as_of_date=cutoff,
                allow_fetch=allow_live_fund_fetch,
                ttl_days=7,
            )
        except Exception:
            crowd_map = {}

        for c6 in eq_codes:
            fc = crowd_map.get(c6)
            if not fc:
                continue
            af_pct = float(fc.get("active_fund_float_pct") or 0.0)
            pf_pct = float(fc.get("passive_etf_float_pct") or 0.0)
            tf_pct = float(fc.get("total_fund_float_pct") or 0.0)
            af_cnt = int(fc.get("active_fund_count") or 0)
            cr3 = float(fc.get("fund_cr3_pct") or 0.0)
            hhi = float(fc.get("fund_hhi") or 0.0)
            top1_co = str(fc.get("top1_company_name") or "")
            top1_co_pct = float(fc.get("top1_company_float_pct") or 0.0)
            top1_co_sh = float(fc.get("top1_company_share_pct") or 0.0)
            heavy_cnt = int(fc.get("heavy_fund_count") or 0)
            max_nar = float(fc.get("max_netasset_ratio") or 0.0)
            rpt_d = str(fc.get("report_date") or "")
            out[c6]["fund_crowding"] = {
                "report_date": rpt_d,
                "active_fund_float_pct": round(af_pct, 2),
                "passive_etf_float_pct": round(pf_pct, 2),
                "total_fund_float_pct": round(tf_pct, 2),
                "active_fund_count": af_cnt,
                "fund_cr3_pct": round(cr3, 1),
                "fund_hhi": round(hhi, 0),
                "top1_company_name": top1_co,
                "top1_company_float_pct": round(top1_co_pct, 2),
                "top1_company_share_pct": round(top1_co_sh, 1),
                "heavy_fund_count": heavy_cnt,
                "max_netasset_ratio": round(max_nar, 2),
            }
            is_ev = out[c6]["regime"] == "event_rebalance"
            is_post = c6 in post_set
            if is_ev:
                # 2023-26 real PIT audit: 5%~12% active fund is positive (+4~5%), >=15% dumps -5.48% POST-announce!
                if af_pct >= 15.0:
                    if is_post:
                        ded = 5.0 if af_pct >= 20.0 else 3.5
                        phase_txt = "公告后派发高危期(实证中位数-5.48%)"
                    else:
                        ded = 2.5 if af_pct >= 20.0 else 1.5
                        phase_txt = "公告前预警(建议公告日附近提前锁利防派发)"
                    out[c6]["penalties"].append(
                        {
                            "rule": "ACTIVE_FUND_OVERCROWDED",
                            "deduct": ded,
                            "short": f"公募极度拥挤{af_pct:.1f}%",
                            "detail": f"{rpt_d}主动公募占流通盘{af_pct:.1f}%({af_cnt}只/重仓>=5%达{heavy_cnt}只，ETF另占{pf_pct:.1f}%)，{phase_txt}",
                        }
                    )
                elif tf_pct >= 24.0 and is_post:
                    out[c6]["penalties"].append(
                        {
                            "rule": "TOTAL_FUND_OVERCROWDED",
                            "deduct": 2.0,
                            "short": f"基金总持仓高{tf_pct:.1f}%",
                            "detail": f"{rpt_d}公募+ETF合计占流通盘{tf_pct:.1f}%，公告后获利盘兑现压力偏高",
                        }
                    )
                # Single fund-house concentration watch (only mild -1.0 when 1 house holds >=5% float AND >=50% of active funds)
                if top1_co and top1_co_pct >= 5.0 and top1_co_sh >= 50.0:
                    out[c6]["penalties"].append(
                        {
                            "rule": "SINGLE_FUND_HOUSE_CONCENTRATION",
                            "deduct": 1.0,
                            "short": f"单家控盘({top1_co}{top1_co_pct:.1f}%)",
                            "detail": f"{rpt_d}{top1_co}单家基金公司独持{top1_co_pct:.2f}%流通盘(占全部主动公募{top1_co_sh:.0f}%，HHI={hhi:.0f})，留意单一机构调仓波动",
                        }
                    )
            else:
                if af_pct >= 18.0:
                    ded = 3.5 if af_pct >= 25.0 else 2.0
                    out[c6]["penalties"].append(
                        {
                            "rule": "ACTIVE_FUND_OVERCROWDED",
                            "deduct": ded,
                            "short": f"公募拥挤{af_pct:.1f}%",
                            "detail": f"{rpt_d}主动公募重仓占流通盘{af_pct:.1f}%({af_cnt}只)，筹码结构偏拥挤",
                        }
                    )

        # Remaining rules require local institutional warehouse (`/srv/quant/var/data`)
        if not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            for c6, info in out.items():
                cap = self.MAX_EVENT_PENALTY if info["regime"] == "event_rebalance" else self.MAX_GENERAL_PENALTY
                raw_tot = sum(float(p["deduct"]) for p in info["penalties"])
                info["total_penalty"] = round(min(cap, raw_tot), 2)
            return out

        var_dir = self.hub.legacy_var_dir
        code_set = set(eq_codes)
        d_cut = date.fromisoformat(cutoff)
        d_m25 = (d_cut - timedelta(days=25)).isoformat()
        d_m65 = (d_cut - timedelta(days=65)).isoformat()
        d_m5 = (d_cut - timedelta(days=5)).isoformat()
        d_p35 = (d_cut + timedelta(days=35)).isoformat()

        # ── 2. High Equity Pledge (`em/pledge`, strict TRADE_DATE <= cutoff) ──
        # Verified across BOTH 940 CSI300+500 adds (t=-2.23/-2.17) AND 10yr all-market!
        pl_dir = var_dir / "em" / "pledge"
        if pl_dir.exists():
            p_files = sorted(pl_dir.glob("*.parquet"))[-2:]
            p_frames = []
            for f in p_files:
                try:
                    p_frames.append(pd.read_parquet(f, columns=["code", "TRADE_DATE", "PLEDGE_RATIO"]))
                except Exception:
                    continue
            if p_frames:
                pdf = pd.concat(p_frames, ignore_index=True)
                pdf["c6"] = pdf["code"].astype(str).str.slice(0, 6)
                pdf["td"] = pd.to_datetime(pdf["TRADE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
                pdf["pr"] = pd.to_numeric(pdf["PLEDGE_RATIO"], errors="coerce").fillna(0.0)
                sub = pdf[(pdf["c6"].isin(code_set)) & (pdf["td"] <= cutoff)].sort_values(["c6", "td"])
                for c6, g in sub.groupby("c6"):
                    c6s = str(c6)
                    pr = float(g["pr"].iloc[-1])
                    is_ev = out[c6s]["regime"] == "event_rebalance"
                    if pr >= 20.0:
                        ded = 3.5 if is_ev else (5.0 if pr >= 35.0 else 3.5)
                        out[c6s]["penalties"].append(
                            {
                                "rule": "HIGH_PLEDGE_LANDMINE",
                                "deduct": ded,
                                "short": f"高质押{pr:.0f}%",
                                "detail": f"股权质押率{pr:.1f}%(940笔调仓实证>=20%拖累-2.06%, t=-2.17)",
                            }
                        )
                    elif pr >= 12.0:
                        ded = 2.0 if is_ev else 1.5
                        out[c6s]["penalties"].append(
                            {
                                "rule": "MODERATE_PLEDGE_WATCH",
                                "deduct": ded,
                                "short": f"质押{pr:.0f}%",
                                "detail": f"股权质押率{pr:.1f}%(940笔调仓实证>=12%拖累-1.60%, t=-2.23)",
                            }
                        )

        # ── 3. Imminent Lock-Up Overhang (`em/lockup`, FREE_DATE in [cutoff-5d, cutoff+35d]) ──
        lu_dir = var_dir / "em" / "lockup"
        if lu_dir.exists():
            l_files = sorted(lu_dir.glob("*.parquet"))[-2:]
            l_frames = []
            for f in l_files:
                try:
                    tmp = pd.read_parquet(f)
                    r_col = "TOTALSHARES_RATIO" if "TOTALSHARES_RATIO" in tmp.columns else "TOTAL_RATIO"
                    if r_col in tmp.columns and "FREE_DATE" in tmp.columns and "code" in tmp.columns:
                        l_frames.append(tmp[["code", "FREE_DATE", r_col]].rename(columns={r_col: "TOTAL_RATIO"}))
                except Exception:
                    continue
            if l_frames:
                ldf = pd.concat(l_frames, ignore_index=True)
                ldf["c6"] = ldf["code"].astype(str).str.slice(0, 6)
                ldf["fd"] = pd.to_datetime(ldf["FREE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
                ldf["ratio"] = pd.to_numeric(ldf["TOTAL_RATIO"], errors="coerce").fillna(0.0)
                sub = ldf[(ldf["c6"].isin(code_set)) & (ldf["fd"] >= d_m5) & (ldf["fd"] <= d_p35) & (ldf["ratio"] >= 0.03)]
                for c6, g in sub.groupby("c6"):
                    c6s = str(c6)
                    tot_r = float(g["ratio"].sum()) * 100.0
                    fd_min = str(g["fd"].min())
                    is_ev = out[c6s]["regime"] == "event_rebalance"
                    if is_ev:
                        ded = 3.0 if tot_r >= 10.0 else (2.0 if tot_r >= 5.0 else 1.0)
                    else:
                        ded = 4.5 if tot_r >= 10.0 else (3.0 if tot_r >= 5.0 else 2.0)
                    out[c6s]["penalties"].append(
                        {
                            "rule": "IMMINENT_LOCKUP_OVERHANG",
                            "deduct": ded,
                            "short": f"临近解禁{tot_r:.1f}%({fd_min[5:]})",
                            "detail": f"{fd_min}临近解禁占总股本{tot_r:.1f}%(公告后段中位数-1.10%，全市场10年t=-2.04)",
                        }
                    )

        # ── 4. Block-Trade Distribution (`em/block`: >=20M, prem >= -2% in last 25 days, strict <= cutoff) ──
        blk_dir = var_dir / "em" / "block"
        if blk_dir.exists():
            b_files = sorted(blk_dir.glob("*.parquet"))[-2:]
            b_frames = []
            for f in b_files:
                try:
                    b_frames.append(pd.read_parquet(f, columns=["code", "TRADE_DATE", "DEAL_AMT", "PREMIUM_RATIO"]))
                except Exception:
                    continue
            if b_frames:
                bdf = pd.concat(b_frames, ignore_index=True)
                bdf["c6"] = bdf["code"].astype(str).str.slice(0, 6)
                bdf["td"] = pd.to_datetime(bdf["TRADE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
                bdf["amt"] = pd.to_numeric(bdf["DEAL_AMT"], errors="coerce").fillna(0.0)
                bdf["prem"] = pd.to_numeric(bdf["PREMIUM_RATIO"], errors="coerce").fillna(-1.0)
                sub = bdf[(bdf["c6"].isin(code_set)) & (bdf["td"] >= d_m25) & (bdf["td"] <= cutoff) & (bdf["amt"] >= 2e7) & (bdf["prem"] >= -0.02)]
                for c6, grp in sub.groupby("c6"):
                    c6s = str(c6)
                    tot_yi = float(grp["amt"].sum()) / 1e8
                    is_ev = out[c6s]["regime"] == "event_rebalance"
                    ded = (2.0 if tot_yi >= 1.0 else 1.0) if is_ev else (4.5 if tot_yi >= 1.0 else 3.0)
                    out[c6s]["penalties"].append(
                        {
                            "rule": "BLOCK_TRADE_DIST",
                            "deduct": ded,
                            "short": f"大宗出货{tot_yi:.1f}亿",
                            "detail": f"近25日平/溢价大宗成交{tot_yi:.2f}亿(全市场10年t=-3.80~-5.55，调仓期胜率降4.9%)",
                        }
                    )

        # ── 5. Margin Leverage Surge (`em/margin`, strict DATE <= cutoff) ──
        mg_dir = var_dir / "em" / "margin"
        if mg_dir.exists():
            m_files = sorted(mg_dir.glob("*.parquet"))[-3:]
            m_frames = []
            for f in m_files:
                try:
                    m_frames.append(pd.read_parquet(f, columns=["code", "DATE", "RZYE", "RZYEZB"]))
                except Exception:
                    continue
            if m_frames:
                mdf = pd.concat(m_frames, ignore_index=True)
                mdf["c6"] = mdf["code"].astype(str).str.slice(0, 6)
                mdf["dt"] = pd.to_datetime(mdf["DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
                mdf["RZYE"] = pd.to_numeric(mdf["RZYE"], errors="coerce")
                mdf["RZYEZB"] = pd.to_numeric(mdf["RZYEZB"], errors="coerce")
                sub = mdf[(mdf["c6"].isin(code_set)) & (mdf["dt"] <= cutoff)].sort_values(["c6", "dt"])
                for c6, g in sub.groupby("c6"):
                    c6s = str(c6)
                    if g.empty:
                        continue
                    is_ev = out[c6s]["regime"] == "event_rebalance"
                    zb = float(g["RZYEZB"].iloc[-1]) if pd.notna(g["RZYEZB"].iloc[-1]) else 0.0
                    chg20 = 0.0
                    if len(g) >= 20 and pd.notna(g["RZYE"].iloc[-1]) and pd.notna(g["RZYE"].iloc[-20]) and float(g["RZYE"].iloc[-20]) > 1e7:
                        chg20 = (float(g["RZYE"].iloc[-1]) / float(g["RZYE"].iloc[-20]) - 1.0) * 100.0
                    if is_ev:
                        # Static RZYEZB is empirically neutral/positive on rebalance events; only lightly penalize rapid 20d surge!
                        if chg20 >= 25.0:
                            out[c6s]["penalties"].append(
                                {
                                    "rule": "MARGIN_LEVERAGE_SURGE",
                                    "deduct": 1.5,
                                    "short": f"融资急增+{chg20:.0f}%",
                                    "detail": f"20日融资余额激增+{chg20:.1f}%(调仓组中位数-0.96%，全市场10年t=-3.62)",
                                }
                            )
                    else:
                        if chg20 >= 20.0:
                            ded = 4.0 if chg20 >= 35.0 else 2.5
                            out[c6s]["penalties"].append(
                                {
                                    "rule": "MARGIN_LEVERAGE_SURGE",
                                    "deduct": ded,
                                    "short": f"融资激增+{chg20:.0f}%",
                                    "detail": f"20日融资余额暴增+{chg20:.1f}%(10年实证t=-3.62反向过热)",
                                }
                            )
                        elif zb >= 10.0:
                            out[c6s]["penalties"].append(
                                {
                                    "rule": "MARGIN_CROWDING_HIGH",
                                    "deduct": 2.5,
                                    "short": f"融资占比{zb:.1f}%",
                                    "detail": f"融资余额占流通市值{zb:.2f}%(非事件策略杠杆筹码拥挤)",
                                }
                            )

        # ── 6 & 7. Non-Event-Only Factors: Chip Dispersion & High-Turn/High-Vol ──
        # Empirically neutral/positive on 10-14d forced-ETF rebalance adds (t=+0.09 / +1.71),
        # so ONLY applied to `general_multifactor` strategies to prevent over-penalizing rebalance alpha!
        gen_codes = {c for c, info in out.items() if info["regime"] != "event_rebalance"}
        if gen_codes:
            hn_dir = var_dir / "em" / "holder_num"
            if hn_dir.exists():
                h_files = sorted(hn_dir.glob("*.parquet"))[-2:]
                h_frames = []
                for f in h_files:
                    try:
                        h_frames.append(pd.read_parquet(f, columns=["code", "HOLD_NOTICE_DATE", "HOLDER_NUM_RATIO"]))
                    except Exception:
                        continue
                if h_frames:
                    hdf = pd.concat(h_frames, ignore_index=True)
                    hdf["c6"] = hdf["code"].astype(str).str.slice(0, 6)
                    hdf["nd"] = pd.to_datetime(hdf["HOLD_NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
                    hdf["ratio"] = pd.to_numeric(hdf["HOLDER_NUM_RATIO"], errors="coerce")
                    sub = hdf[(hdf["c6"].isin(gen_codes)) & (hdf["nd"] >= d_m65) & (hdf["nd"] <= cutoff)].sort_values(["c6", "nd"])
                    for c6, g in sub.groupby("c6"):
                        c6s = str(c6)
                        r_val = float(g["ratio"].iloc[-1]) if pd.notna(g["ratio"].iloc[-1]) else 0.0
                        if r_val >= 15.0:
                            ded = 4.0 if r_val >= 30.0 else 2.5
                            out[c6s]["penalties"].append(
                                {
                                    "rule": "CHIP_DISPERSION_SURGE",
                                    "deduct": ded,
                                    "short": f"户数暴增+{r_val:.0f}%",
                                    "detail": f"股东户数环比激增+{r_val:.1f}%(筹码集中策略反向：非事件期向散户派发)",
                                }
                            )

            daily_dir = var_dir / "daily"
            for c6 in gen_codes:
                mkt = "SH" if c6.startswith(("6", "5")) else "SZ"
                fp = daily_dir / f"{c6}.{mkt}.parquet"
                if not fp.exists():
                    continue
                try:
                    df = pd.read_parquet(fp, columns=["date", "close", "preclose", "turnover_pct"])
                    if df.empty:
                        continue
                    df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                    sub = df[df["dstr"] <= cutoff].tail(70)
                    if len(sub) < 25:
                        continue
                    turn20 = float(sub["turnover_pct"].tail(20).mean())
                    rets = (sub["close"].values / sub["preclose"].replace(0, np.nan).values) - 1.0
                    rets = rets[np.isfinite(rets)]
                    vol60 = float(np.std(rets[-60:])) * 100.0 if len(rets) >= 20 else 0.0
                    if math.isfinite(turn20) and math.isfinite(vol60) and turn20 >= 5.0 and vol60 >= 4.0:
                        ded = 3.5 if (turn20 >= 7.5 or vol60 >= 5.5) else 2.5
                        out[c6]["penalties"].append(
                            {
                                "rule": "HIGH_TURN_HIGH_VOL",
                                "deduct": ded,
                                "short": f"高换手高波({turn20:.1f}%/{vol60:.1f}%)",
                                "detail": f"20日均换手{turn20:.1f}%、60日日波{vol60:.1f}%(低波低换手策略反向警示)",
                            }
                        )
                except Exception:
                    continue

        # 8. Active Cross-Index Deletion Risk Shield (#33) & Short-Term Dividend Tax (#15)
        try:
            del_shield = self.hub.get_active_index_deletion_shield(cutoff)
            for c6, d_info in del_shield.items():
                if c6 in out:
                    ev_pen = float(d_info.get("ev_penalty_pct") or 2.0)
                    out[c6]["deletion_shield"] = d_info
                    out[c6]["penalties"].append(
                        {
                            "rule": "INDEX_DELETION_PASSIVE_SELL",
                            "deduct": round(ev_pen * 1.5, 2),
                            "short": f"被动指数剔除({d_info.get('net_passive_flow_yi', 0):+.1f}亿)",
                            "detail": f"{d_info.get('summary') or '被动指数调出期'}，调仓日面临刚性被动抛压",
                        }
                    )
        except Exception:
            pass

        try:
            from carbon_quant.scoring.dividend_tax import DividendTaxEvaluator

            div_tax_map = DividendTaxEvaluator(self.hub).evaluate_batch(eq_codes, as_of_date=cutoff, hold_calendar_days=20)
            for c6, dt_info in div_tax_map.items():
                if c6 in out:
                    out[c6]["dividend_tax"] = dt_info
                    out[c6]["penalties"].append(
                        {
                            "rule": "SHORT_TERM_DIVIDEND_TAX_20PCT",
                            "deduct": round(min(4.0, float(dt_info["tax_drag_pct"]) * 1.8), 2),
                            "short": str(dt_info["warning_badge"]),
                            "detail": str(dt_info["detail"]),
                        }
                    )
        except Exception:
            pass

        # Aggregate regime-capped total penalty per stock
        for c6, info in out.items():
            cap = self.MAX_EVENT_PENALTY if info["regime"] == "event_rebalance" else self.MAX_GENERAL_PENALTY
            raw_tot = sum(float(p["deduct"]) for p in info["penalties"])
            info["total_penalty"] = round(min(cap, raw_tot), 2)
        return out
