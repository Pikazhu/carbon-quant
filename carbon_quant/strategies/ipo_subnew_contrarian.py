from __future__ import annotations

import bisect
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from carbon_quant.data.adapters import get_market_prefix, norm_ticker
from carbon_quant.data.cninfo_minefield_vault import CninfoMinefieldVault, get_cninfo_minefield_vault
from carbon_quant.data.hub import SHANGHAI_TZ, DataHub, get_data_hub
from carbon_quant.strategies.base import BaseQuantStrategy, SellPlan, StrategySignal
from carbon_quant.universes.index_registry import get_index_registry

TRADED_REBAL_INDICES = frozenset({"000300", "000905", "000852", "000688", "399006"})

IPO_SUBNEW_VERIFIED_SUMMARY: Dict[str, Any] = {
    "strategy_id": "ipo_subnew_contrarian",
    "universe_size_registration_ipos": 1359,
    "benchmark": "000852.SH (中证1000)",
    "roundtrip_cost_bps": 28,
    "champion_metrics": {
        "scientific_score": 73.19,
        "excess_per_period_pct": 2.96,
        "net_per_period_pct": 3.17,
        "excess_capital_annualized_pct": 63.38,
        "active_capital_annualized_pct": 69.01,
        "t_stat": 3.42,
        "information_ratio": 1.11,
        "deflated_sharpe_prob": 0.9896,
        "oos_win_rate_pct": 66.7,
        "worst_period_pct": -17.7,
        "max_excess_drawdown_pct": -13.21,
        "recent_2023_2026_excess_pct": 3.72,
        "periods_count": 60,
        "sample_size": 347,
        "hold_days": 15.0,
    },
    "yearly_breakdown": [
        {"year": 2019, "n_trades": 3, "mean_excess_pct": -4.05, "mean_net_pct": -4.38, "trade_win_rate_pct": 33.3},
        {"year": 2020, "n_trades": 15, "mean_excess_pct": 2.86, "mean_net_pct": 3.75, "trade_win_rate_pct": 60.0},
        {"year": 2021, "n_trades": 80, "mean_excess_pct": 0.71, "mean_net_pct": 1.53, "trade_win_rate_pct": 43.8},
        {"year": 2022, "n_trades": 104, "mean_excess_pct": 1.09, "mean_net_pct": 1.56, "trade_win_rate_pct": 50.0},
        {"year": 2023, "n_trades": 68, "mean_excess_pct": 3.87, "mean_net_pct": 2.71, "trade_win_rate_pct": 63.2},
        {"year": 2024, "n_trades": 60, "mean_excess_pct": 1.99, "mean_net_pct": 5.66, "trade_win_rate_pct": 58.3},
        {"year": 2025, "n_trades": 3, "mean_excess_pct": 6.72, "mean_net_pct": 8.5, "trade_win_rate_pct": 100.0},
        {"year": 2026, "n_trades": 14, "mean_excess_pct": 1.1, "mean_net_pct": -5.42, "trade_win_rate_pct": 50.0},
    ],
    "trade_quantiles_pct": {
        "p5": -12.2,
        "p10": -8.9,
        "p50": 0.4,
        "p90": 16.5,
        "p95": 20.4,
        "interval_80_label": "-8.9% ~ +16.5% (80%实证区间)",
        "interval_90_label": "-12.2% ~ +20.4% (90%实证区间)",
    },
    "hypotheses_comparison": [
        {
            "hypothesis": "首周盲目接力 (D2开盘买→D6卖)",
            "verdict": "FALSIFIED_TRAP",
            "n_trades": 1359,
            "months": 89,
            "monthly_excess_pct": -6.57,
            "raw_excess_pct": -5.03,
            "t_stat": -6.59,
            "monthly_win_rate_pct": 18.0,
            "recent_23_26_excess_pct": -8.92,
            "hold_days": 4,
        },
        {
            "hypothesis": "首日暴跌接飞刀 (首日阴线<-18%抄底5日)",
            "verdict": "FALSIFIED_TRAP",
            "n_trades": 82,
            "months": 40,
            "monthly_excess_pct": -10.0,
            "raw_excess_pct": -8.8,
            "t_stat": -4.82,
            "monthly_win_rate_pct": 22.5,
            "recent_23_26_excess_pct": -14.17,
            "hold_days": 5,
        },
        {
            "hypothesis": "跟风次新龙虎榜机构净买 (>=3000万)",
            "verdict": "FALSIFIED_TRAP",
            "n_trades": 750,
            "months": 84,
            "monthly_excess_pct": -0.99,
            "raw_excess_pct": -2.05,
            "t_stat": -0.76,
            "monthly_win_rate_pct": 38.1,
            "recent_23_26_excess_pct": -0.68,
            "hold_days": 10,
        },
        {
            "hypothesis": "次新突破历史新高追涨 (零套牢盘伪命题)",
            "verdict": "FALSIFIED_TRAP",
            "n_trades": 1162,
            "months": 79,
            "monthly_excess_pct": -1.14,
            "raw_excess_pct": -0.78,
            "t_stat": -0.99,
            "monthly_win_rate_pct": 39.2,
            "recent_23_26_excess_pct": -2.14,
            "hold_days": 10,
        },
        {
            "hypothesis": "次新密集机构调研追买 (>=20家)",
            "verdict": "FALSIFIED_TRAP",
            "n_trades": 87,
            "months": 13,
            "monthly_excess_pct": -1.61,
            "raw_excess_pct": -1.1,
            "t_stat": -1.22,
            "monthly_win_rate_pct": 30.8,
            "recent_23_26_excess_pct": -1.61,
            "hold_days": 10,
        },
        {
            "hypothesis": "6个月网下配售解禁前恐慌期 ([F-11,F-1])",
            "verdict": "FALSIFIED_PRE_LOCKUP_PANIC",
            "n_trades": 1186,
            "months": 83,
            "monthly_excess_pct": -1.6,
            "raw_excess_pct": -0.99,
            "t_stat": -3.12,
            "monthly_win_rate_pct": 37.3,
            "recent_23_26_excess_pct": -1.34,
            "hold_days": 10,
        },
        {
            "hypothesis": "安慰剂对照：12个月原始股东超跌解禁后买入",
            "verdict": "PLACEBO_NULL",
            "n_trades": 493,
            "months": 71,
            "monthly_excess_pct": 0.34,
            "raw_excess_pct": 0.54,
            "t_stat": 0.55,
            "monthly_win_rate_pct": 54.9,
            "recent_23_26_excess_pct": 1.06,
            "hold_days": 15,
        },
        {
            "hypothesis": "有效机制A：首发6个月机构配售解禁·散户恐慌出清 (F+0早盘主买点+18%止盈·已正交去噪)",
            "verdict": "VALIDATED_POSITIVE",
            "n_trades": 141,
            "months": 48,
            "monthly_excess_pct": 3.48,
            "raw_excess_pct": 1.91,
            "t_stat": 3.25,
            "monthly_win_rate_pct": 70.8,
            "recent_23_26_excess_pct": 3.33,
            "hold_days": 15,
        },
        {
            "hypothesis": "有效机制B：破发/近发行价缩量恐慌洗盘 (O6盲区+无解禁+盈利+18%止盈)",
            "verdict": "VALIDATED_POSITIVE",
            "n_trades": 214,
            "months": 53,
            "monthly_excess_pct": 2.69,
            "raw_excess_pct": 1.76,
            "t_stat": 3.02,
            "monthly_win_rate_pct": 69.8,
            "recent_23_26_excess_pct": 4.17,
            "hold_days": 15,
        },
    ],
}


def _unified_score_15d(expected_excess_pct: float, hold_days: float = 15.0, sci_score: float = 72.39) -> float:
    hold_eff = max(10.0, float(hold_days))
    ev_15d = float(expected_excess_pct) * (15.0 / hold_eff)
    cred = 0.45 + 0.55 * min(1.0, max(0.0, float(sci_score) / 100.0))
    return round(max(12.0, min(98.0, 54.0 + ev_15d * 8.2 * cred)), 1)


def _is_registration_ipo(code6: str, ipo_date: str) -> bool:
    d = str(ipo_date)[:10]
    if code6.startswith(("688", "689")):
        return d >= "2019-07-22"
    if code6.startswith(("300", "301")):
        return d >= "2020-08-24"
    return d >= "2023-04-10"


class IPOSubNewContrarianStrategy(BaseQuantStrategy):
    """
    Optional Satellite Strategy: Registration-Era IPO & Sub-New Retail-Exhaustion Contrarian Alpha
    (Orthogonalized vs U3 O6 & 5 Traded Index Strategies).

    Empirically verified across 1,359 registration-system A-share IPOs (2019-2026, 28bp RT cost,
    N=347 pure orthogonalized trades across 60 months, m_ex=+2.96%, t=+3.42, DSR=0.9896,
    WR=66.7%, 7/7 positive calendar years 2020-2026):
      1. Sleeve A (`IPO_6M_INST_LOCKUP_CLEARING`): 6-month offline institutional allotment unlock
         (`首发机构配售股份`, cost basis = 1.0x issue price). Retail investors panic-sell before unlock
         ([F-11, F-1] excess -1.60%, t=-3.12). Tightened entry strictly to F+0 open (primary,
         WR=70.9%, +2.98% / blind-spot +3.45%) or F+1 open conditional on F+0 not surging >+4.0%
         (stronger +3.60%/+8.01% recent when F+0 drops <= -1.5%), exiting at +18% next-open TP or 15d.
      2. Sleeve B (`IPO_NEAR_ISSUE_WASHOUT`): Sub-new stocks in U3 O6's blind spot (`tau < 60` or
         `float_mcap < 20亿` or `ADV20 < 5000万`) that are strictly PIT profitable, have zero lockup
         in next 15d, trade near/below issue price (`rel_issue <= +25%`), `turn5 <= 5.5%`, `ex5 <= -10%`.

    Explicitly rejects Day 1-10 IPO ML/intraday chasing (high Rank-IC +0.23..+0.43 but negative base drift
    -1.9%..-4.2%), F+2/F+3 stale unlock tail, 12m original shareholder unlocks, and U3/Index overlap.
    """

    strategy_id = "ipo_subnew_contrarian"
    display_name = "注册制新股次新·散户退潮错杀反转策略 (可选卫星)"
    supported_markets = ["CN_ASHARE"]
    horizon_days_default = 15

    def __init__(self, hub: Optional[DataHub] = None) -> None:
        self.hub = hub or get_data_hub()
        self._emp_cache: Optional[Dict[str, Any]] = None

    def load_empirical_report(self) -> Dict[str, Any]:
        if self._emp_cache is not None:
            return self._emp_cache
        fp = self.hub.data_dir / "ipo_subnew_empirical.json"
        if fp.exists():
            try:
                self._emp_cache = json.loads(fp.read_text(encoding="utf-8"))
                return self._emp_cache
            except Exception:
                pass
        return dict(IPO_SUBNEW_VERIFIED_SUMMARY)

    def _get_scientific_score(self) -> float:
        rep = self.load_empirical_report()
        champ = rep.get("champion_metrics") or {}
        return float(champ.get("scientific_score") or 73.19)

    def _collect_active_index_exclusions(
        self,
        var_dir: Path,
        cutoff: str,
        tdays_all: List[str],
    ) -> Dict[str, str]:
        """
        Collects 6-digit codes inside active 5-index rebalance ambush/execution windows
        (`000300`, `000905`, `000852`, `000688`, `399006` or `index_weight_adjust`) strictly PIT <= cutoff,
        plus active cached CSI/companion rebalance BUY candidates so ipo_subnew_contrarian never overlaps.
        """
        excl: Dict[str, str] = {}
        try:
            rev_p = var_dir / "rebal_events.parquet"
            if rev_p.exists():
                rev = pd.read_parquet(rev_p, columns=["index", "code", "ann_date", "effective"])
                rev = rev[rev["index"].astype(str).isin(TRADED_REBAL_INDICES)].copy()
                rev["c6"] = rev["code"].astype(str).str.slice(0, 6)
                rev["ann_s"] = pd.to_datetime(rev["ann_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
                rev["eff_s"] = pd.to_datetime(rev["effective"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
                for r in rev.to_dict("records"):
                    a_s, e_s = str(r["ann_s"]), str(r["eff_s"])
                    if not a_s or not e_s or cutoff > e_s:
                        continue
                    amb_s = (
                        self.hub.shift_trading_days(a_s, -8)
                        if tdays_all
                        else (date.fromisoformat(a_s) - timedelta(days=12)).isoformat()
                    )
                    if amb_s <= cutoff <= e_s:
                        excl[str(r["c6"])] = f"指数 {r['index']} 调仓窗口 ({amb_s}~{e_s})"
        except Exception:
            pass

        try:
            with self.hub._db_lock:
                conn = self.hub._connect()
                try:
                    rows = conn.execute(
                        "SELECT index_code, code, announce_date, effective_date FROM official_rebalance_events"
                    ).fetchall()
                finally:
                    conn.close()
            for r in rows:
                ic = str(r["index_code"] or "")
                if ic not in TRADED_REBAL_INDICES:
                    continue
                c6 = str(r["code"] or "")[:6].zfill(6)
                a_s = str(r["announce_date"] or "")[:10]
                e_s = str(r["effective_date"] or "")[:10]
                if not a_s or not e_s or cutoff > e_s:
                    continue
                amb_s = self.hub.shift_trading_days(a_s, -8) if tdays_all else a_s
                if amb_s <= cutoff <= e_s:
                    excl[c6] = f"官宣指数 {ic} 调仓 ({a_s}~{e_s})"
        except Exception:
            pass

        try:
            cached = self.hub.get_recommendation_cache("active_champion", "000300,000905", True, 40)
            recs = ((cached or {}).get("payload") or {}).get("recommendations") or []
            for r in recs:
                sid = str(r.get("strategy_id") or "")
                if sid in ("csi_index_rebalance", "csi1000_rebalance_flow", "star50_chinext_rebal", "index_weight_adjust"):
                    if "BUY" in str(r.get("direction") or ""):
                        c6 = str(r.get("code") or "")[:6].zfill(6)
                        excl.setdefault(c6, f"已由主力指数策略 {sid} 覆盖")
        except Exception:
            pass
        return excl

    @staticmethod
    def _read_em_recent(var_dir: Path, subdir: str, columns: List[str], n_files: int = 3) -> pd.DataFrame:
        d = var_dir / "em" / subdir
        if not d.exists():
            return pd.DataFrame()
        files = sorted(d.glob("*.parquet"))[-n_files:]
        frames: List[pd.DataFrame] = []
        for f in files:
            try:
                frames.append(pd.read_parquet(f, columns=columns))
            except Exception:
                try:
                    frames.append(pd.read_parquet(f))
                except Exception:
                    continue
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def _build_lockup_tables(
        self,
        var_dir: Path,
        codes_set: set[str],
        cutoff: str,
        d_plus_30_cal: str,
    ) -> Tuple[pd.DataFrame, Dict[str, List[str]], Dict[str, str]]:
        """Returns (6m_inst_lockups_df, all_lockup_dates_by_code6, orig_avoid_by_code6) from `em/lockup`."""
        lk = self._read_em_recent(
            var_dir,
            "lockup",
            ["code", "SECURITY_NAME_ABBR", "FREE_DATE", "FREE_SHARES_TYPE", "LIFT_MARKET_CAP", "FREE_SHARES"],
            n_files=3,
        )
        if lk.empty:
            return pd.DataFrame(), {}, {}
        lk["c6"] = lk["code"].astype(str).str.slice(0, 6)
        lk = lk[lk["c6"].isin(codes_set)].copy()
        lk["fd"] = pd.to_datetime(lk["FREE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
        lk = lk.dropna(subset=["fd"]).copy()
        lk["ftype"] = lk["FREE_SHARES_TYPE"].astype(str)
        all_map = lk.groupby("c6")["fd"].apply(lambda s: sorted(set(s.tolist()))).to_dict()
        inst = (
            lk[lk["ftype"].str.contains("首发机构配售", na=False)]
            .sort_values("fd")
            .drop_duplicates(["c6", "fd"])
            .copy()
        )
        sub_orig = lk[
            lk["ftype"].str.contains("原股东", na=False)
            & (lk["fd"] >= cutoff)
            & (lk["fd"] <= d_plus_30_cal)
        ]
        orig_avoid = {str(r["c6"]): str(r["fd"]) for r in sub_orig.to_dict("records")}
        return inst, all_map, orig_avoid

    def _check_gate4_minefields(
        self,
        var_dir: Path,
        codes6: List[str],
        cutoff: str,
        allow_cninfo_live: bool = False,
    ) -> Dict[str, List[str]]:
        """Gate_4 + CSRC hard minefield checks strictly PIT <= cutoff."""
        reasons: Dict[str, List[str]] = {c: [] for c in codes6}
        if not codes6:
            return reasons
        cset = set(codes6)
        dt_cut = date.fromisoformat(cutoff[:10])
        d_30_ago = (dt_cut - timedelta(days=30)).isoformat()

        # 1. Major shareholder reductions in past 30d
        hc = self._read_em_recent(var_dir, "holder_chg", ["code", "NOTICE_DATE", "DIRECTION", "CHANGE_FREE_RATIO"], n_files=2)
        if not hc.empty:
            hc["c6"] = hc["code"].astype(str).str.slice(0, 6)
            hc["nd"] = pd.to_datetime(hc["NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
            hc["rr"] = pd.to_numeric(hc.get("CHANGE_FREE_RATIO"), errors="coerce").fillna(0.5).abs()
            sub_hc = hc[
                hc["c6"].isin(cset)
                & (hc["DIRECTION"].astype(str) == "减持")
                & (hc["nd"] > d_30_ago)
                & (hc["nd"] < cutoff)
                & (hc["rr"] >= 0.5)
            ]
            for c6 in sub_hc["c6"].unique():
                reasons[c6].append("近30日大股东实质减持")

        # 2. Executive net selling >= 1,000万 in past 30d
        eh = self._read_em_recent(var_dir, "exec_hold", ["code", "CHANGE_DATE", "CHANGE_SHARES", "CHANGE_AMOUNT"], n_files=2)
        if not eh.empty:
            eh["c6"] = eh["code"].astype(str).str.slice(0, 6)
            eh["cd"] = pd.to_datetime(eh["CHANGE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
            eh["sh"] = pd.to_numeric(eh["CHANGE_SHARES"], errors="coerce").fillna(0.0)
            eh["amt"] = pd.to_numeric(eh["CHANGE_AMOUNT"], errors="coerce").fillna(0.0).abs()
            sub_eh = eh[eh["c6"].isin(cset) & (eh["sh"] < 0) & (eh["cd"] > d_30_ago) & (eh["cd"] < cutoff)]
            for c6, g in sub_eh.groupby("c6"):
                wan = float(g["amt"].sum()) / 1e4
                if wan >= 1000.0:
                    reasons[c6].append(f"近30日董监高减持 {wan:.0f}万≥1000万")

        # 3. High goodwill >= 35%
        gw = self._read_em_recent(var_dir, "goodwill", ["code", "NOTICE_DATE", "REPORT_DATE", "SUMSHEQUITY_RATIO"], n_files=2)
        if not gw.empty:
            gw["c6"] = gw["code"].astype(str).str.slice(0, 6)
            gw["nd"] = pd.to_datetime(gw["NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
            sub_gw = gw[gw["c6"].isin(cset) & (gw["nd"] < cutoff)].sort_values(["c6", "nd"]).drop_duplicates("c6", keep="last")
            for r in sub_gw.to_dict("records"):
                ratio = pd.to_numeric(r.get("SUMSHEQUITY_RATIO"), errors="coerce")
                if np.isfinite(ratio) and (ratio < 0 or ratio >= 0.35):
                    reasons[str(r["c6"])].append("高商誉(≥35%)或净资产为负")

        # 4. Active index deletion shield
        try:
            del_map = self.hub.get_active_index_deletion_shield(cutoff)
            for c6 in codes6:
                sh_info = del_map.get(c6)
                if sh_info and sh_info.get("hard_veto"):
                    reasons[c6].append("被动指数剔除负向冲击")
        except Exception:
            pass

        # 5. CNINFO Vault (disk-cache first, polite optional live check)
        try:
            vault = get_cninfo_minefield_vault()
            scans = vault.scan_candidates(
                codes6,
                as_of_date=cutoff,
                allow_live_fetch=allow_cninfo_live,
                max_live_fetch=min(12, len(codes6)) if allow_cninfo_live else 0,
                delay_sec=0.45,
            )
            for c6 in codes6:
                ov = CninfoMinefieldVault.evaluate_bidirectional_overlay(scans.get(c6))
                if ov.get("hard_legal_veto"):
                    for hr in ov.get("hard_reasons") or ["监管立案/退市警示"]:
                        reasons[c6].append(str(hr))
        except Exception:
            pass

        return reasons

    def _scan_universe_features(
        self,
        cutoff: str,
        lookback_calendar_days: int = 430,
        allow_live_quotes: bool = False,
        allow_cninfo_live: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """
        Scans registration-era A-share IPOs & sub-new stocks up to `cutoff`.
        Returns (scored_candidates, upcoming_6m_unlocks, retail_frenzy_avoid, diag_meta).
        """
        if not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return [], [], [], {"available": False, "reason": "local_warehouse_missing"}
        var_dir = self.hub.legacy_var_dir
        daily_dir = var_dir / "daily"
        adj_dir = var_dir / "adj_factor"
        sb = self.hub.get_var_stock_basic()
        if sb.empty:
            return [], [], [], {"available": False, "reason": "stock_basic_empty"}

        stk = sb[sb["type"].astype(str) == "1"].copy()
        stk["c6"] = stk["code"].astype(str).str[:6]
        stk = stk[~((stk["code"].astype(str).str.endswith(".SH")) & (stk["c6"].str.startswith("000")))].copy()
        stk = stk[~((stk["code"].astype(str).str.endswith(".SZ")) & (stk["c6"].str.startswith("399")))].copy()
        stk = stk[~stk["c6"].str.startswith(("4", "8", "92"))].copy()
        stk = stk[stk["ipo_str"].notna() & (stk["ipo_str"] <= cutoff)].copy()
        stk = stk[(stk["out_str"].isna()) | (stk["out_str"] == "NaT") | (stk["out_str"] > cutoff)].copy()

        d_cut = date.fromisoformat(cutoff[:10])
        min_ipo_str = (d_cut - timedelta(days=lookback_calendar_days)).isoformat()
        sub_ipo = stk[stk["ipo_str"] >= min_ipo_str].copy()
        sub_ipo = sub_ipo[sub_ipo.apply(lambda r: _is_registration_ipo(str(r["c6"]), str(r["ipo_str"])), axis=1)].copy()
        if sub_ipo.empty:
            return [], [], [], {"available": True, "scanned_ipos": 0}

        # Benchmark CSI 1000 daily series up to cutoff
        bm_fp = daily_dir / "000852.SH.parquet"
        if not bm_fp.exists():
            return [], [], [], {"available": False, "reason": "csi1000_missing"}
        bm_df = pd.read_parquet(bm_fp, columns=["date", "close"])
        bm_df["dstr"] = pd.to_datetime(bm_df["date"]).dt.strftime("%Y-%m-%d")
        bm_df = bm_df[bm_df["dstr"] <= cutoff].sort_values("dstr").drop_duplicates("dstr")
        if len(bm_df) < 25:
            return [], [], [], {"available": False, "reason": "csi1000_too_short"}
        bm_dstrs = bm_df["dstr"].tolist()
        bm_c = bm_df["close"].astype(float).values
        bm_d2i = {d: i for i, d in enumerate(bm_dstrs)}

        tdays_all = self.hub.get_trading_days((d_cut - timedelta(days=450)).isoformat(), (d_cut + timedelta(days=90)).isoformat())
        c6_list = sub_ipo["c6"].tolist()
        sh_df = self.hub.get_shares_as_of(c6_list, cutoff)
        sh_map = sh_df.set_index("code").to_dict("index") if not sh_df.empty else {}

        live_q: Dict[str, Dict[str, Any]] = {}
        if allow_live_quotes:
            try:
                live_q = self.hub.get_live_quotes(c6_list)
            except Exception:
                live_q = {}

        # Also pull recent 15d lockups + next 65d lockups
        all_codes_set = set(c6_list)
        d_plus_15_td = self.hub.shift_trading_days(cutoff, 15) if tdays_all else (d_cut + timedelta(days=22)).isoformat()
        d_plus_60_cal = (d_cut + timedelta(days=65)).isoformat()
        d_minus_12_cal = (d_cut - timedelta(days=12)).isoformat()
        d_plus_30_cal = (d_cut + timedelta(days=32)).isoformat()

        lk_inst_df, lk_all_map, lk_orig_avoid = self._build_lockup_tables(var_dir, all_codes_set, cutoff, d_plus_30_cal)
        inst_lk_by_c6: Dict[str, List[Dict[str, Any]]] = {}
        for row in lk_inst_df.to_dict("records"):
            inst_lk_by_c6.setdefault(str(row["c6"]), []).append(row)

        minefield_map = self._check_gate4_minefields(var_dir, c6_list, cutoff, allow_cninfo_live=allow_cninfo_live)
        idx_excl_map = self._collect_active_index_exclusions(var_dir, cutoff, tdays_all)
        sci_score = self._get_scientific_score()

        candidates: List[Dict[str, Any]] = []
        upcoming_6m: List[Dict[str, Any]] = []
        avoid_list: List[Dict[str, Any]] = []
        orth_u3_count = 0
        orth_idx_count = 0
        orth_samples: List[Dict[str, str]] = []

        for r in sub_ipo.to_dict("records"):
            full_code = str(r["code"])
            c6 = str(r["c6"])
            nm = str(r.get("name") or c6)
            if "ST" in nm or "退" in nm:
                continue
            fp = daily_dir / f"{full_code}.parquet"
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(
                    fp,
                    columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount", "turnover_pct", "tradestatus", "is_st"],
                )
            except Exception:
                continue
            df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df[df["dstr"] <= cutoff].sort_values("dstr").drop_duplicates("dstr").reset_index(drop=True)
            if df.empty:
                continue
            if int(df["is_st"].iloc[-1] or 0) == 1:
                continue

            dstrs = df["dstr"].tolist()
            tau = len(df)
            af_p = adj_dir / f"{full_code}.parquet"
            if af_p.exists():
                try:
                    af = pd.read_parquet(af_p)
                    af["dstr"] = pd.to_datetime(af["date"]).dt.strftime("%Y-%m-%d")
                    af_col = next((c for c in af.columns if "adj" in c.lower() or "factor" in c.lower()), None)
                    if af_col:
                        af_map = dict(zip(af["dstr"], af[af_col].astype(float)))
                        adj = pd.Series([af_map.get(d, np.nan) for d in dstrs], dtype=float).ffill().bfill().fillna(1.0).values
                    else:
                        adj = np.ones(tau, dtype=float)
                except Exception:
                    adj = np.ones(tau, dtype=float)
            else:
                adj = np.ones(tau, dtype=float)

            raw_o = df["open"].astype(float).values
            raw_c = df["close"].astype(float).values
            raw_pre = df["preclose"].astype(float).values
            vol = df["volume"].astype(float).values
            amt = df["amount"].astype(float).values
            turn = df["turnover_pct"].astype(float).values
            c_adj = raw_c * adj
            h_adj = df["high"].astype(float).values * adj

            # Fill missing turnover_pct via strictly PIT unlimited_shares / float_a_shares
            sh_info = sh_map.get(c6) or {}
            float_sh = float(sh_info.get("unlimited_shares") or sh_info.get("float_a_shares") or 0.0)
            if float_sh > 0:
                calc_turn = (vol / float_sh) * 100.0
                turn = np.where(np.isfinite(turn) & (turn > 0), turn, calc_turn)

            q = live_q.get(c6) or {}
            cur_px = float(q.get("price") or q.get("last_close") or raw_c[-1] or 0.0)
            prev_c = float(q.get("last_close") or raw_c[-1] or cur_px)
            if q.get("turnover_pct") and not np.isfinite(turn[-1]):
                turn[-1] = float(q["turnover_pct"])
            live_nm = str(q.get("name") or nm)
            if "ST" in live_nm or "退" in live_nm:
                continue

            issue_px_raw = float(raw_pre[0] if raw_pre[0] > 0 else raw_o[0])
            issue_px_adj = issue_px_raw * float(adj[0])
            if issue_px_adj <= 0 or cur_px <= 0:
                continue

            cur_adj = c_adj[-1] * (cur_px / raw_c[-1]) if raw_c[-1] > 0 else c_adj[-1]
            rel_issue = cur_adj / issue_px_adj - 1.0
            peak_adj = max(float(np.max(h_adj)), cur_adj)
            dd_high = cur_adj / peak_adj - 1.0 if peak_adj > 0 else 0.0

            turn_fin = turn[np.isfinite(turn)]
            turn_5d = float(np.mean(turn_fin[-min(5, len(turn_fin)) :])) if len(turn_fin) else 25.0
            adv20_yi = float(np.nanmean(amt[-min(20, tau) :])) / 1e8

            last_d = dstrs[-1]
            bi = bm_d2i.get(last_d)
            if bi is None:
                bi = bisect.bisect_right(bm_dstrs, last_d) - 1
            ex5 = np.nan
            if tau >= 6 and bi >= 5:
                ex5 = (cur_adj / c_adj[-6] - 1.0) - (bm_c[bi] / bm_c[bi - 5] - 1.0)
            ex20 = np.nan
            if tau >= 21 and bi >= 20:
                ex20 = (cur_adj / c_adj[-21] - 1.0) - (bm_c[bi] / bm_c[bi - 20] - 1.0)

            d1_ret = (raw_c[0] / issue_px_raw - 1.0) if issue_px_raw > 0 else 0.0
            mcap_yi = round((float(sh_info.get("total_shares") or 0.0) * cur_px) / 1e8, 1)
            float_mcap_yi = round((float_sh * cur_px) / 1e8, 2) if float_sh > 0 else 0.0
            if float_mcap_yi <= 0:
                lo_fc = max(0, tau - 5)
                tv_fc = turn[lo_fc:tau]
                av_fc = amt[lo_fc:tau]
                v_fc = np.isfinite(tv_fc) & (tv_fc > 0.05) & np.isfinite(av_fc) & (av_fc > 0)
                if v_fc.any():
                    float_mcap_yi = round(float(np.median(av_fc[v_fc] / (tv_fc[v_fc] / 100.0))) / 1e8, 2)
                else:
                    float_mcap_yi = 15.0
            if mcap_yi <= 0:
                mcap_yi = round(float_mcap_yi, 1)

            # Determine exact execution trading date before Sleeve A timing match!
            exec_date = cutoff if cutoff > last_d else (self.hub.get_next_trading_day(cutoff, include_self=False) if tdays_all else cutoff)
            is_u3_covered = bool(tau >= 60 and (20.0 <= float_mcap_yi <= 250.0) and adv20_yi >= 0.50)
            idx_excl_reason = idx_excl_map.get(c6)

            # Retail Frenzy (incl. verified Day 0-10 ML non-tradable drift) & 12m Original Owner Lockup Avoid List
            if tau <= 15:
                avoid_list.append(
                    {
                        "code": c6,
                        "name": live_nm,
                        "tau": tau,
                        "current_price": round(cur_px, 2),
                        "rel_issue_pct": round(rel_issue * 100.0, 1),
                        "d1_ret_pct": round(d1_ret * 100.0, 1),
                        "turn_5d_pct": round(turn_5d, 1),
                        "avoid_reason": f"上市仅第 {tau} 交易日 (0–10日分时与日频ML均值-2.2%~-4.2%，扣费后Top5%仍无正超额，禁止做多)",
                    }
                )
            elif c6 in lk_orig_avoid:
                avoid_list.append(
                    {
                        "code": c6,
                        "name": live_nm,
                        "tau": tau,
                        "current_price": round(cur_px, 2),
                        "rel_issue_pct": round(rel_issue * 100.0, 1),
                        "d1_ret_pct": round(d1_ret * 100.0, 1),
                        "turn_5d_pct": round(turn_5d, 1),
                        "avoid_reason": f"将于 {lk_orig_avoid[c6]} 迎来12个月原始股东解禁 (安慰剂实证超跌买入无显著超额)",
                    }
                )

            # Track 6m Institutional Lockup Radar & tightened F+0 / F+1-conditional window
            stock_inst_lks = inst_lk_by_c6.get(c6, [])
            active_6m_lk: Optional[Dict[str, Any]] = None
            active_lk_mode = ""
            active_ret_f0 = 0.0
            active_pre_metrics: Tuple[float, float, float, float] = (
                float(ex20) if np.isfinite(ex20) else np.nan,
                float(dd_high),
                float(turn_5d),
                float(rel_issue),
            )

            for lk_r in stock_inst_lks:
                fd_raw = str(lk_r["fd"])
                fd_td = self.hub.get_next_trading_day(fd_raw, include_self=True) if tdays_all else fd_raw
                f_plus_1 = self.hub.get_next_trading_day(fd_td, include_self=False) if tdays_all else fd_td
                if d_minus_12_cal <= fd_td <= d_plus_60_cal:
                    # Pre-unlock metrics measured cleanly at F-1 bar
                    pre_ex20 = float(ex20) if np.isfinite(ex20) else np.nan
                    pre_dd = float(dd_high)
                    pre_t5 = float(turn_5d)
                    pre_rel = float(rel_issue)
                    ret_f0 = 0.0
                    if last_d == fd_td and tau >= 22 and bi >= 21:
                        pre_ex20 = (c_adj[-2] / c_adj[-22] - 1.0) - (bm_c[bi - 1] / bm_c[bi - 21] - 1.0)
                        pre_rel = c_adj[-2] / issue_px_adj - 1.0
                        pre_dd = c_adj[-2] / float(np.max(h_adj[:-1])) - 1.0 if len(h_adj) > 1 else pre_dd
                        if len(turn_fin) > 1:
                            t_slice = turn_fin[-min(6, len(turn_fin)) : -1]
                            if len(t_slice):
                                pre_t5 = float(np.mean(t_slice))
                        ret_f0 = (raw_c[-1] / raw_pre[-1] - 1.0) if raw_pre[-1] > 0 else (c_adj[-1] / c_adj[-2] - 1.0)

                    oversold_ok = bool(
                        80 <= tau <= 170
                        and np.isfinite(pre_ex20)
                        and pre_ex20 <= -0.07
                        and pre_rel <= 0.90
                        and pre_t5 <= 8.0
                        and pre_dd <= -0.20
                    )

                    lk_mode_cand = ""
                    if exec_date < fd_td:
                        stage_lbl = "解禁前散户恐慌观察期 (实证[F-11,F-1]平均跑输-1.60%，静待F+0解禁日早盘)"
                    elif exec_date == fd_td:
                        stage_lbl = "F+0 解禁当日早盘黄金买点 (8年胜率70.9% · 超额+2.98%)"
                        lk_mode_cand = "F0_OPEN"
                    elif exec_date == f_plus_1:
                        if ret_f0 > 0.04:
                            stage_lbl = f"F+0 当日已大涨 {ret_f0*100:+.1f}% (>+4%) · 放弃F+1追高"
                        elif ret_f0 <= -0.015:
                            stage_lbl = f"F+0 恐慌深洗 ({ret_f0*100:+.1f}%) · F+1 早盘高赔率出清买点"
                            lk_mode_cand = "F1_SHAKEOUT"
                        else:
                            stage_lbl = "F+1 解禁次日早盘条件买点 (F+0未抢跑)"
                            lk_mode_cand = "F1_OPEN"
                    else:
                        stage_lbl = "解禁黄金窗(F+0/F+1)已过 · F+2起α衰减不追"

                    if idx_excl_reason:
                        stage_lbl += f"（已剥离：{idx_excl_reason}）"
                    elif is_u3_covered:
                        stage_lbl += "（已交由全天候 O6 定价 · 避免重叠加分）"

                    lk_entry = {
                        "code": c6,
                        "name": live_nm,
                        "free_date": fd_raw,
                        "free_trade_date": fd_td,
                        "f_plus_1_date": f_plus_1,
                        "tau": tau,
                        "current_price": round(cur_px, 2),
                        "rel_issue_pct": round(pre_rel * 100.0, 1),
                        "ex20_pct": round(float(pre_ex20) * 100.0, 1) if np.isfinite(pre_ex20) else None,
                        "dd_high_pct": round(pre_dd * 100.0, 1),
                        "turn_5d_pct": round(pre_t5, 1),
                        "lift_cap_yi": round(float(lk_r.get("LIFT_MARKET_CAP") or 0.0) / 1e4, 2),
                        "stage_label": stage_lbl,
                        "qualifies_oversold": oversold_ok,
                    }
                    upcoming_6m.append(lk_entry)
                    if lk_mode_cand:
                        active_6m_lk = lk_entry
                        active_lk_mode = lk_mode_cand
                        active_ret_f0 = ret_f0
                        active_pre_metrics = (pre_ex20, pre_dd, pre_t5, pre_rel)

            mine_reasons = minefield_map.get(c6) or []
            if tau < 20 or tau > 230 or amt[-1] < 15_000_000:
                continue

            is_prof = self.hub.is_profitable_pit(c6, cutoff, require_annual=False)
            lks_all_dates = lk_all_map.get(c6, [])
            has_upcoming_lk_15d = any(cutoff < fd <= d_plus_15_td for fd in lks_all_dates)

            # Hard Cross-Strategy Orthogonalization: NEVER overlap U3 O6 or 5 traded index strategies!
            if idx_excl_reason:
                orth_idx_count += 1
                if len(orth_samples) < 8:
                    orth_samples.append({"code": c6, "name": live_nm, "reason": idx_excl_reason})
                continue
            if is_u3_covered:
                orth_u3_count += 1
                if len(orth_samples) < 8:
                    orth_samples.append(
                        {"code": c6, "name": live_nm, "reason": f"落入全天候 O6 池(tau={tau}·流通{float_mcap_yi:.0f}亿·ADV{adv20_yi:.2f}亿)"}
                    )
                continue

            # Evaluate Sleeve A (6m Institutional Lockup Clearing at F+0/F+1) & Sleeve B (O6 Blind-Spot Washout)
            buy_sleeve: Optional[str] = None
            exp_ev = 0.0
            rationale = ""
            p_ex20, p_dd, p_t5, p_rel = active_pre_metrics

            if active_6m_lk is not None and not mine_reasons and active_6m_lk["qualifies_oversold"]:
                buy_sleeve = "IPO_6M_INST_LOCKUP_CLEARING"
                f0_bonus = 0.25 if active_lk_mode == "F1_SHAKEOUT" else (0.15 if active_lk_mode == "F0_OPEN" else 0.0)
                exp_ev = round(min(2.60, 2.05 + max(0.0, (-float(p_ex20) - 0.07) * 3.5) + (0.15 if p_rel <= 0 else 0.0) + f0_bonus), 2)
                win_tag = (
                    f"F+0 解禁当日 {exec_date} 早盘黄金买点（8年正交纯盲区胜率70.8%·均值+3.48%）"
                    if active_lk_mode == "F0_OPEN"
                    else (
                        f"F+0 恐慌深洗 {active_ret_f0*100:+.1f}% → F+1 次日 {exec_date} 高赔率买点（实证23-26均值+8.01%）"
                        if active_lk_mode == "F1_SHAKEOUT"
                        else f"F+1 次日 {exec_date} 条件买点（F+0未大涨抢跑）"
                    )
                )
                rationale = (
                    f"[6个月网下机构解禁出清·{win_tag}] 解禁日 {active_6m_lk['free_trade_date']}，"
                    f"解禁前20日跑输中证1000 {p_ex20*100:+.1f}%、回撤 {p_dd*100:.1f}%、"
                    f"5日换手 {p_t5:.1f}%、距发行价 {p_rel*100:+.1f}%；已剔除O6及指数重合，达+18%次日止盈或满15日轮出。"
                )
            elif (
                not mine_reasons
                and is_prof
                and not has_upcoming_lk_15d
                and 21 <= tau <= 220
                and rel_issue <= 0.25
                and turn_5d <= 5.5
                and np.isfinite(ex5)
                and ex5 <= -0.10
            ):
                buy_sleeve = "IPO_NEAR_ISSUE_WASHOUT"
                exp_ev = round(min(2.35, 1.85 + max(0.0, (-float(ex5) - 0.10) * 2.5) + (0.15 if rel_issue < 0 else 0.0)), 2)
                rationale = (
                    f"[破发/近发行价缩量恐慌洗盘·O6盲区低吸] 上市第 {tau} 天且最新财报盈利（流通 {float_mcap_yi:.1f}亿，与O6零重叠），"
                    f"当前较发行价 {rel_issue*100:+.1f}%、5日换手降至 {turn_5d:.1f}%、"
                    f"近5日超额急跌 {ex5*100:+.1f}% 且未来15日无限售解禁；8年实证月度超额 +2.69% (t=+3.02)，达+18%次日止盈或15日轮出。"
                )

            if buy_sleeve is None:
                if mine_reasons or not is_prof:
                    continue
                is_near_wash = (21 <= tau <= 225) and (rel_issue <= 0.10) and (turn_5d <= 6.5) and (not has_upcoming_lk_15d)
                is_near_6m = any(cutoff < u["free_trade_date"] <= d_plus_15_td and u["rel_issue_pct"] <= 90.0 for u in upcoming_6m if u["code"] == c6)
                if not (is_near_wash or is_near_6m):
                    continue
                if is_near_6m:
                    u0 = next(u for u in upcoming_6m if u["code"] == c6 and cutoff < u["free_trade_date"] <= d_plus_15_td)
                    watch_ev = 0.75 if u0["qualifies_oversold"] else 0.35
                    rationale = (
                        f"[观察哨·静待6m解禁出清] 将于 {u0['free_trade_date']} 首发机构配售解禁，"
                        f"当前距发行价 {rel_issue*100:+.1f}%、20日超额 {ex20*100:+.1f}%、换手 {turn_5d:.1f}%；"
                        f"切勿在解禁前抢跑（[F-11,F-1]平均跑输-1.60%），耐心等待解禁当日 {u0['free_trade_date']} 早盘触发。"
                    )
                    ev_type = "IPO_6M_LOCKUP_WATCH"
                else:
                    ex5_val = float(ex5) if np.isfinite(ex5) else 0.0
                    watch_ev = round(max(0.25, 0.75 - max(0.0, ex5_val + 0.10) * 3.0), 2)
                    rationale = (
                        f"[观察哨·破发缩量潜伏池] 破发/近发行价 {rel_issue*100:+.1f}%、5日换手 {turn_5d:.1f}%、"
                        f"盈利且近期无解禁；当前5日超额 {ex5_val*100:+.1f}%（尚未触发 ≤-10.0% 恐慌洗盘买点），建议继续等待急跌错杀。"
                    )
                    ev_type = "IPO_NEAR_ISSUE_WATCH"
                direction = "WATCH"
                exp_ev = watch_ev
            else:
                direction = "BUY"
                ev_type = buy_sleeve

            q_score = _unified_score_15d(exp_ev, hold_days=15.0, sci_score=sci_score)
            planned_exit = self.hub.shift_trading_days(exec_date, 15) if tdays_all else (d_cut + timedelta(days=22)).isoformat()
            max_chase_pct = round(min(2.0, max(1.2, exp_ev * 0.65)), 1)
            buy_limit_px = round(prev_c * (1.0 + max_chase_pct / 100.0), 2)

            candidates.append(
                {
                    "code": c6,
                    "full_code": full_code,
                    "name": live_nm,
                    "market": get_market_prefix(c6).upper(),
                    "strategy_id": self.strategy_id,
                    "event_type": ev_type,
                    "direction": direction,
                    "quant_score": q_score,
                    "expected_return_pct": exp_ev,
                    "current_price": round(cur_px, 2),
                    "prev_close": round(prev_c, 2),
                    "suggested_buy_limit_price": buy_limit_px,
                    "max_chase_pct": max_chase_pct,
                    "admc_yi": mcap_yi,
                    "float_mcap_yi": float_mcap_yi,
                    "adv20_yi": round(adv20_yi, 2),
                    "tau": tau,
                    "ipo_date": str(r["ipo_str"])[:10],
                    "issue_price": round(issue_px_raw, 2),
                    "rel_issue_pct": round(rel_issue * 100.0, 1),
                    "dd_high_pct": round(dd_high * 100.0, 1),
                    "turn_5d_pct": round(turn_5d, 1),
                    "ex5_pct": round(float(ex5) * 100.0, 1) if np.isfinite(ex5) else None,
                    "ex20_pct": round(float(ex20) * 100.0, 1) if np.isfinite(ex20) else None,
                    "planned_exit_date": planned_exit,
                    "entry_window": (
                        f"建议 {exec_date} 09:30~09:40 限价 ≤¥{buy_limit_px:.2f} 逢低买入（期间+18%次日早盘止盈）"
                        if direction == "BUY"
                        else "暂不买入 · 等待触发条件达标"
                    ),
                    "rationale": rationale,
                    "minefield_reasons": mine_reasons,
                }
            )

        candidates.sort(key=lambda x: (0 if x["direction"] == "BUY" else 1, -float(x["quant_score"]), -float(x["expected_return_pct"])))
        upcoming_6m.sort(key=lambda x: x["free_trade_date"])
        avoid_list.sort(key=lambda x: (x["tau"], -x["turn_5d_pct"]))
        return candidates, upcoming_6m, avoid_list, {
            "available": True,
            "scanned_ipos": len(sub_ipo),
            "buy_count": sum(1 for c in candidates if c["direction"] == "BUY"),
            "watch_count": sum(1 for c in candidates if c["direction"] == "WATCH"),
            "orthogonal_excluded_u3_count": orth_u3_count,
            "orthogonal_excluded_index_count": orth_idx_count,
            "orthogonal_excluded_samples": orth_samples,
        }

    def generate_signals(
        self,
        as_of_date: Optional[str] = None,
        include_watch: bool = False,
        top_n: int = 8,
        allow_live_quotes: bool = False,
        allow_cninfo_live: bool = False,
        **kwargs: Any,
    ) -> List[StrategySignal]:
        cutoff = (as_of_date or date.today().isoformat())[:10]
        cands, _, _, _ = self._scan_universe_features(
            cutoff=cutoff,
            allow_live_quotes=allow_live_quotes,
            allow_cninfo_live=allow_cninfo_live,
        )
        filtered = [c for c in cands if include_watch or c["direction"] == "BUY"][:top_n]
        out: List[StrategySignal] = []
        for c in filtered:
            exp_ret = float(c["expected_return_pct"])
            cap_ann = round(((1.0 + exp_ret / 100.0) ** (252.0 / 15.0) - 1.0) * 100.0, 2)
            out.append(
                StrategySignal(
                    code=str(c["code"]),
                    name=str(c["name"]),
                    market=str(c["market"]),
                    strategy_id=self.strategy_id,
                    index_code="000852",
                    event_type=str(c["event_type"]),
                    direction=str(c["direction"]),
                    consensus_tier="NON_CONSENSUS_SWEET_SPOT" if c["direction"] == "BUY" else "CROWDED_WATCH",
                    quant_score=float(c["quant_score"]),
                    inclusion_prob=1.0 if c["direction"] == "BUY" else 0.35,
                    confidence=0.74 if c["direction"] == "BUY" else 0.45,
                    current_price=float(c["current_price"]),
                    admc_yi=float(c["admc_yi"]),
                    adv20_yi=float(c["adv20_yi"]),
                    est_weight_delta_pct=0.0,
                    net_passive_flow_yi=0.0,
                    flow_impact_days=0.0,
                    expected_return_pct=exp_ret,
                    capital_annualized_return_pct=cap_ann,
                    as_of_date=cutoff,
                    entry_window=str(c["entry_window"]),
                    sell_plan=SellPlan(
                        expected_peak_window=f"持有 15 个交易日至 {c['planned_exit_date']} 退潮修复完成",
                        target_exit_date=str(c["planned_exit_date"]),
                        expected_holding_days=15,
                        take_profit_pct=18.0,
                        stop_loss_pct=0.0,
                        time_stop_rule="满 15 个交易日（约3周）纪律轮出，避免长期沦为僵尸次新",
                        crowding_exit_rule="持有期内若收盘较买入价累计上涨 ≥+18%（实证高原+16%~+18%，t=+3.42），次日早盘纪律止盈兑现；否则满15交易日轮出",
                    ),
                    factor_scores={
                        "rel_issue_pct": float(c["rel_issue_pct"]),
                        "turn_5d_pct": float(c["turn_5d_pct"]),
                        "dd_high_pct": float(c["dd_high_pct"]),
                    },
                    rationale=str(c["rationale"]),
                    extra={
                        "tau": c["tau"],
                        "ipo_date": c["ipo_date"],
                        "issue_price": c["issue_price"],
                        "rel_issue_pct": c["rel_issue_pct"],
                        "turn_5d_pct": c["turn_5d_pct"],
                        "dd_high_pct": c["dd_high_pct"],
                        "ex5_pct": c["ex5_pct"],
                        "ex20_pct": c["ex20_pct"],
                        "suggested_buy_limit_price": c["suggested_buy_limit_price"],
                        "max_chase_pct": c["max_chase_pct"],
                        "empirical_win_rate_pct": 66.7,
                        "empirical_worst_period_pct": -17.7,
                        "return_interval_label": "-8.9% ~ +16.5% (80%实证区间)",
                    },
                )
            )
        return out

    def build_live_optional_radar(
        self,
        as_of_date: Optional[str] = None,
        allow_live_quotes: bool = True,
        allow_cninfo_live: bool = False,
    ) -> Dict[str, Any]:
        """Builds full optional satellite dashboard payload for `/api/ipo-subnew/radar` & UI tab."""
        t_ctx = self.hub.resolve_action_trading_context()
        cutoff = (as_of_date or str(t_ctx["target_action_date"]))[:10]
        cands, upcoming_6m, avoid_list, diag = self._scan_universe_features(
            cutoff=cutoff,
            allow_live_quotes=allow_live_quotes,
            allow_cninfo_live=allow_cninfo_live,
        )

        # Determine current upper-tier hurdle score (CSI Rebalance during semi-annual window, else O6 #5)
        reg = get_index_registry()
        csi_cyc = reg.get_active_or_next_cycle(cutoff)
        ann_str = str(csi_cyc.get("announce_date") or cutoff)[:10]
        e0_str = str(csi_cyc.get("rebalance_close_date") or cutoff)[:10]
        amb_str = self.hub.shift_trading_days(ann_str, -8)
        in_csi_window = bool(amb_str <= cutoff <= e0_str)

        hurdle_score = 65.7
        competing_id = "u3_midsmall_multifactor"
        competing_label = "全天候中小盘多因子 (O6 · Top-5 第5名门槛)"
        if in_csi_window:
            competing_id = "csi_index_rebalance"
            competing_label = f"沪深300/中证500调仓 {csi_cyc.get('cycle_id', '')}（黄金窗上位策略）"
            hurdle_score = 78.0
            try:
                cached_entry = (
                    self.hub.get_recommendation_cache("active_champion", "000300,000905", True, 40)
                    or self.hub.get_recommendation_cache("active_champion", "000300,000905", True, 28)
                    or self.hub.get_recommendation_cache("active_champion", "000300,000905", True, 1)
                )
                recs_cached = ((cached_entry or {}).get("payload") or {}).get("recommendations") or []
                csi_scs = [
                    float(r.get("final_score") or 0.0)
                    for r in recs_cached
                    if r.get("strategy_id") == "csi_index_rebalance" and "BUY" in str(r.get("direction", ""))
                ]
                if csi_scs:
                    hurdle_score = round(min(csi_scs[:4]), 1)
            except Exception:
                pass
        else:
            try:
                from carbon_quant.strategies.u3_midsmall_multifactor import get_u3_midsmall_strategy

                u3_dash = get_u3_midsmall_strategy().load_cached_dashboard()
                pool = (u3_dash or {}).get("holdings") or (u3_dash or {}).get("ranked_pool_35") or []
                if pool:
                    hurdle_score = round(float(pool[min(4, len(pool) - 1)].get("score_100") or 65.7), 1)
            except Exception:
                pass

        buy_cands = [c for c in cands if c["direction"] == "BUY"]
        enriched_cands: List[Dict[str, Any]] = []
        for c in cands[:16]:
            sc = float(c["quant_score"])
            is_buy = c["direction"] == "BUY"
            beats = is_buy and (sc >= hurdle_score)
            tgt_w = 15.0 if (beats and len(buy_cands) >= 2) else (20.0 if beats else (10.0 if is_buy else 0.0))
            lim_px = float(c["suggested_buy_limit_price"])
            enriched_cands.append(
                {
                    "code": c["code"],
                    "name": c["name"],
                    "market": c["market"],
                    "strategy_id": self.strategy_id,
                    "event_type": c["event_type"],
                    "direction": c["direction"],
                    "beats_hurdle": beats,
                    "action_label": (
                        f"可选配置 {tgt_w:g}% (过门槛)"
                        if beats
                        else (f"备选轻仓 {tgt_w:g}% (低于上位门槛)" if is_buy else "观察待触发")
                    ),
                    "risk_tier_code": "HIGH_BETA_AGGRESSIVE",
                    "risk_tier_badge": "⚡ 高弹性·高波动",
                    "target_weight_pct": tgt_w,
                    "ref_amount_200w_wan": round(tgt_w * 2.0, 1),
                    "final_score": sc,
                    "quant_score": sc,
                    "current_price": c["current_price"],
                    "suggested_buy_limit_price": lim_px,
                    "gap_up_score_rule": f"建议最高买入限价 ¥{lim_px:.2f}（较昨收最多高开 +{c['max_chase_pct']:.1f}%）；高开超限切勿追高",
                    "entry_window": c["entry_window"],
                    "expected_holding_days": 15,
                    "planned_exit_date": c["planned_exit_date"],
                    "occupied_days_label": "15 交易日",
                    "expected_return_pct": c["expected_return_pct"],
                    "return_interval_label": "-8.9% ~ +16.5% (80%区间)",
                    "win_rate_pct": 66.7,
                    "tau": c["tau"],
                    "ipo_date": c["ipo_date"],
                    "issue_price": c["issue_price"],
                    "rel_issue_pct": c["rel_issue_pct"],
                    "dd_high_pct": c["dd_high_pct"],
                    "turn_5d_pct": c["turn_5d_pct"],
                    "ex5_pct": c["ex5_pct"],
                    "ex20_pct": c["ex20_pct"],
                    "plain_reason": c["rationale"],
                }
            )

        emp_rep = self.load_empirical_report()
        champ = emp_rep.get("champion_metrics") or IPO_SUBNEW_VERIFIED_SUMMARY["champion_metrics"]
        return {
            "status": "OK",
            "strategy_id": self.strategy_id,
            "display_name": self.display_name,
            "as_of_date": cutoff,
            "generated_at_bj": datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
            "trading_context": t_ctx,
            "hurdle_comparison": {
                "competing_strategy_id": competing_id,
                "competing_strategy_label": competing_label,
                "hurdle_score": hurdle_score,
                "in_csi_golden_window": in_csi_window,
                "active_buy_count": len(buy_cands),
                "beats_hurdle_count": sum(1 for x in enriched_cands if x["beats_hurdle"]),
                "rule_note": (
                    "当前处于6/12月中证大调仓黄金窗，新股策略严格作为可选低仓位卫星对比（已剔除指数/O6重合，零共振加分）；"
                    if in_csi_window
                    else "当前非指数大调仓窗，新股深度错杀信号已硬性剥离 O6 与 5 大指数覆盖池，仅在盲区与全天候 O6 第5名按全站统一15日口径同台竞价（单股上限≤20%）。"
                ),
            },
            "strategy_meta": {
                "scientific_score": float(champ.get("scientific_score") or 73.19),
                "excess_per_period_pct": float(champ.get("excess_per_period_pct") or 2.96),
                "t_stat": float(champ.get("t_stat") or 3.42),
                "dsr_prob": float(champ.get("deflated_sharpe_prob") or 0.9896),
                "win_rate_pct": float(champ.get("oos_win_rate_pct") or 66.7),
                "sample_size": int(champ.get("sample_size") or 347),
                "hold_days": 15,
                "take_profit_pct": 18.0,
                "single_stock_cap_pct": 20.0,
                "total_satellite_cap_pct": 25.0,
            },
            "candidates": enriched_cands,
            "upcoming_6m_unlocks": upcoming_6m[:20],
            "retail_frenzy_avoid": avoid_list[:16],
            "empirical_report": emp_rep,
            "diagnostics": diag,
        }


_IPO_STRAT_SINGLETON: Optional[IPOSubNewContrarianStrategy] = None


def get_ipo_subnew_strategy() -> IPOSubNewContrarianStrategy:
    global _IPO_STRAT_SINGLETON
    if _IPO_STRAT_SINGLETON is None:
        _IPO_STRAT_SINGLETON = IPOSubNewContrarianStrategy()
    return _IPO_STRAT_SINGLETON
