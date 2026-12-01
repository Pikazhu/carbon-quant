from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.universes.index_registry import IndexDefinition, IndexRegistry, get_index_registry

MARKET_SCOPE_LABELS: Dict[str, str] = {
    "CN_ASHARE": "A股",
    "HK_CONNECT": "港股通",
    "CN_HK_CROSS": "A股+港股通",
}

FREQ_LABELS: Dict[str, str] = {
    "QUARTERLY": "季度 (一年4期)",
    "SEMI_ANNUAL": "半年度 (一年2期)",
    "ANNUAL": "年度 (一年1期)",
}

RULE_LABELS: Dict[str, str] = {
    "FIRST_FRIDAY": "首个周五收盘",
    "SECOND_FRIDAY": "第2个周五收盘",
    "THIRD_FRIDAY": "第3个周五收盘",
    "LAST_TRADING_DAY": "月末最后交易日收盘",
}


class IndexWeightMonitor:
    """
    Scientific Multi-Index Weight-Adjustment & Cap-Breach Monitor for A-Share & Hong Kong Stock Connect.
    - Tracks ALL high-AUM passive benchmarks across A-Share and Stock Connect (CSIndex, CNI, HSI, MSCI, FTSE).
    - Aligns schedules to exact A-share trading days & post-close next-trading-day rollover.
    - Runs real-data official weight diagnostics (single-stock cap breaches, Top-5 concentration breaches,
      HSTECH 8% cap drift-up/down, CNI 399006 gradual cap step-down) without fabricating unverified alpha scores.
    """

    def __init__(self, hub: Optional[DataHub] = None, registry: Optional[IndexRegistry] = None) -> None:
        self.hub = hub or get_data_hub()
        self.registry = registry or get_index_registry()
        self._mem_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._ttl_sec = 600.0  # 10-minute in-memory TTL; underlying official weight parquets cached 24h on disk

    def _resolve_hstech_dir(self) -> Optional[Any]:
        for cand in (
            self.hub.data_dir / "hstech",
            (self.hub.legacy_var_dir / "hstech") if self.hub.legacy_var_dir is not None else None,
        ):
            if cand is not None and cand.exists():
                return cand
        return None

    def _analyze_hstech_live_weights(self, ref_date: str, passive_aum_yi: float) -> Dict[str, Any]:
        """Analyzes HSTECH 8%-cap drift & official review changes (inclusions, weight-ups, and over-cap trims)."""
        diag: Dict[str, Any] = {
            "data_mode": "CALENDAR_ONLY",
            "weight_as_of": "",
            "top5_weight_pct": None,
            "cap_breaches": [],
            "cap_reset_ups": [],
            "near_cap_alerts": [],
            "summary": "监控 8% 单票上限季度重置（待同步本地恒科权重快照）",
        }
        hdir = self._resolve_hstech_dir()
        if hdir is None:
            return diag
        ev_p = hdir / "events.parquet"
        w_p = (hdir / "weights.parquet") if (hdir / "weights.parquet").exists() else (hdir / "constituents.parquet")
        if not w_p.exists() and not ev_p.exists():
            return diag
        try:
            # 1. Check if an official announcement is already published in events.parquet for upcoming effective date
            if ev_p.exists():
                ev = pd.read_parquet(ev_p)
                ev["ann_str"] = pd.to_datetime(ev["announced_at"], errors="coerce").dt.strftime("%Y-%m-%d")
                ev["eff_str"] = pd.to_datetime(ev["effective"], errors="coerce").dt.strftime("%Y-%m-%d")
                act = ev[(ev["ann_str"] <= ref_date) & (ev["eff_str"] > ref_date)]
                if not act.empty:
                    downs = act[(act["action"] == "remove") | (act["delta_weight"] <= -0.005)].sort_values("delta_weight").head(6)
                    ups_add = act[(act["action"] == "add") | ((act["action"] == "weight_up") & (act["delta_weight"] >= 0.005))]
                    ups = ups_add.sort_values("delta_weight", ascending=False).head(8)
                    breaches = [
                        {
                            "code": str(r["code"]),
                            "name": str(r["name"]),
                            "current_weight_pct": round(float(r["old_weight"]) * 100.0, 2),
                            "cap_pct": round(float(r["new_weight"]) * 100.0, 2),
                            "delta_pct": round(float(r["delta_weight"]) * 100.0, 2),
                            "est_passive_flow_yi": round(float(r["delta_weight"]) * passive_aum_yi, 1),
                            "tag": "官方公告剔除" if str(r.get("action")) == "remove" else "官方公告压仓减配",
                        }
                        for r in downs.to_dict("records")
                    ]
                    reset_ups = [
                        {
                            "code": str(r["code"]),
                            "name": str(r["name"]),
                            "action": str(r.get("action") or "weight_up"),
                            "current_weight_pct": round(float(r["old_weight"]) * 100.0, 2),
                            "target_cap_pct": round(float(r["new_weight"]) * 100.0, 2),
                            "delta_pct": round(float(r["delta_weight"]) * 100.0, 2),
                            "est_passive_flow_yi": round(float(r["delta_weight"]) * passive_aum_yi, 1),
                            "tag": "官方公告新纳入" if str(r.get("action")) == "add" else "官方公告8%回补增配",
                        }
                        for r in ups.to_dict("records")
                    ]
                    n_add = int((act["action"] == "add").sum())
                    n_wup = int(((act["action"] == "weight_up") & (act["delta_weight"] >= 0.005)).sum())
                    diag.update(
                        {
                            "data_mode": "OFFICIAL_ANNOUNCED",
                            "weight_as_of": str(act["ann_str"].max()),
                            "cap_breaches": breaches,
                            "cap_reset_ups": reset_ups,
                            "summary": f"恒生官方季检已公告：新纳入 {n_add} 只 / 显著增配 {n_wup} 只 / 压仓减配 {len(breaches)} 只",
                        }
                    )
                    return diag

            if not w_p.exists():
                return diag
            # 2. Pre-announcement live weight drift estimation from last effective weights + HK daily bars & live quotes
            wdf = pd.read_parquet(w_p)
            if "side" in wdf.columns:
                wdf = wdf[wdf["side"] == "after"].copy()
            wdf["eff_str"] = pd.to_datetime(wdf["effective"], errors="coerce").dt.strftime("%Y-%m-%d")
            lat_eff = wdf[wdf["eff_str"] <= ref_date]["eff_str"].max()
            if not lat_eff or pd.isna(lat_eff):
                return diag
            last_w = wdf[wdf["eff_str"] == lat_eff].copy()
            bar_dirs = [
                d
                for d in (
                    hdir / "daily",
                    hdir / "adjusted",
                    (self.hub.legacy_var_dir / "daily") if self.hub.legacy_var_dir is not None else None,
                )
                if d is not None and d.exists()
            ]
            hk_live: Dict[str, float] = {}
            try:
                qmap = self.hub.get_live_quotes([f"{str(r['code'])[:5].zfill(5)}.HK" for r in last_w.to_dict("records")])
                for kq, vq in qmap.items():
                    pv = float(vq.get("price") or vq.get("last_close") or 0.0)
                    if pv > 0:
                        hk_live[kq[:5].zfill(5)] = pv
            except Exception:
                pass
            rows = []
            for r in last_w.to_dict("records"):
                c_hk = str(r["code"])
                w0 = float(r.get("weight") if r.get("weight") is not None else (r.get("new_weight") or 0.0))
                if w0 <= 0:
                    continue
                fp = next((bd / f"{c_hk}.parquet" for bd in bar_dirs if (bd / f"{c_hk}.parquet").exists()), None)
                if fp is None:
                    continue
                df_h = pd.read_parquet(fp, columns=["date", "close"])
                df_h["dstr"] = pd.to_datetime(df_h["date"]).dt.strftime("%Y-%m-%d")
                s0 = df_h[df_h["dstr"] >= str(lat_eff)].head(1)
                s1 = df_h[df_h["dstr"] <= ref_date].tail(1)
                if s0.empty or s1.empty:
                    continue
                p0 = float(s0["close"].iloc[0])
                p1 = float(hk_live.get(c_hk[:5].zfill(5)) or s1["close"].iloc[0] or 0.0)
                if p0 > 0 and p1 > 0:
                    rows.append({"code": c_hk, "name": str(r["name"]), "w0": w0, "ret": p1 / p0 - 1.0, "last_d": str(s1["dstr"].iloc[0])})
            if not rows:
                return diag
            ddf = pd.DataFrame(rows)
            # True portfolio-weighted return denominator for exact drifted weight normalization
            port_mult = float((ddf["w0"] * (1.0 + ddf["ret"])).sum() / max(float(ddf["w0"].sum()), 1e-6))
            ddf["est_w_pct"] = (ddf["w0"] * (1.0 + ddf["ret"]) / max(port_mult, 1e-6)) * 100.0

            breaches = []
            for r in ddf[ddf["est_w_pct"] > 8.30].sort_values("est_w_pct", ascending=False).head(4).to_dict("records"):
                dw = 8.0 - float(r["est_w_pct"])
                breaches.append(
                    {
                        "code": r["code"],
                        "name": r["name"],
                        "current_weight_pct": round(float(r["est_w_pct"]), 2),
                        "cap_pct": 8.0,
                        "delta_pct": round(dw, 2),
                        "est_passive_flow_yi": round((dw / 100.0) * passive_aum_yi, 1),
                        "tag": "估超8%上限·防压仓",
                    }
                )
            reset_ups = []
            for r in ddf[(ddf["w0"] >= 0.075) & (ddf["est_w_pct"] <= 7.45)].sort_values("est_w_pct").head(4).to_dict("records"):
                dw = 8.0 - float(r["est_w_pct"])
                reset_ups.append(
                    {
                        "code": r["code"],
                        "name": r["name"],
                        "current_weight_pct": round(float(r["est_w_pct"]), 2),
                        "target_cap_pct": 8.0,
                        "delta_pct": round(dw, 2),
                        "est_passive_flow_yi": round((dw / 100.0) * passive_aum_yi, 1),
                        "tag": "8%上限回补增配",
                    }
                )
            top5 = round(float(ddf["est_w_pct"].nlargest(5).sum()), 2)
            parts = []
            if breaches:
                parts.append(
                    "估超8%压仓风险: "
                    + "、".join(f"{b['name']}({b['current_weight_pct']:.1f}%, 估卖{abs(b['est_passive_flow_yi']):.0f}亿)" for b in breaches[:2])
                )
            if reset_ups:
                parts.append(
                    "8%回补增配候选: "
                    + "、".join(f"{u['name']}({u['current_weight_pct']:.1f}%→8%, +{u['est_passive_flow_yi']:.0f}亿)" for u in reset_ups[:2])
                )
            diag.update(
                {
                    "data_mode": "LIVE_DRIFT_DIAGNOSTIC",
                    "weight_as_of": str(ddf["last_d"].max()),
                    "top5_weight_pct": top5,
                    "cap_breaches": breaches,
                    "cap_reset_ups": reset_ups,
                    "summary": "；".join(parts) if parts else f"基于 {lat_eff} 权重漂移测算，前五大合计约 {top5:.1f}%，暂无剧烈偏离",
                }
            )
        except Exception:
            pass
        return diag

    def _analyze_official_weights(
        self,
        defn: IndexDefinition,
        passive_aum_yi: float,
        force_refresh: bool = False,
        allow_network: bool = True,
    ) -> Dict[str, Any]:
        """Runs exact rule-based cap-breach & concentration diagnostics on CSIndex / CNIndex official weights."""
        diag: Dict[str, Any] = {
            "data_mode": "CALENDAR_ONLY",
            "weight_as_of": "",
            "top5_weight_pct": None,
            "top_holdings": [],
            "cap_breaches": [],
            "cap_reset_ups": [],
            "near_cap_alerts": [],
            "top5_breach": False,
            "summary": defn.notes,
        }
        if defn.weight_data_source not in ("csindex", "cnindex"):
            return diag
        try:
            wdf = self.hub.get_index_weights_current(
                defn.index_code,
                force_refresh=force_refresh,
                allow_network=allow_network,
            )
        except Exception:
            return diag
        if wdf is None or wdf.empty or "weight_pct" not in wdf.columns:
            return diag

        wdf = wdf.copy()
        wdf["weight_pct"] = pd.to_numeric(wdf["weight_pct"], errors="coerce").fillna(0.0)
        wdf = wdf.sort_values("weight_pct", ascending=False).reset_index(drop=True)
        w_date = str(wdf["date"].iloc[0])[:10] if "date" in wdf.columns else ""
        top5_sum = round(float(wdf["weight_pct"].head(5).sum()), 2)
        top_holdings = [
            {"code": str(r["code"]), "name": str(r["name"]), "weight_pct": round(float(r["weight_pct"]), 2)}
            for r in wdf.head(5).to_dict("records")
        ]

        cap = defn.single_stock_cap_pct
        top5_cap = defn.top5_cap_pct
        breaches: List[Dict[str, Any]] = []
        near_alerts: List[Dict[str, Any]] = []

        # Special institutional rule handling for ChiNext 399006 (2026-11-06 SZSE progressive step-down to 15% starting 2026-12-14)
        if defn.index_code == "399006" and not wdf.empty:
            top1 = wdf.iloc[0]
            w1 = float(top1["weight_pct"])
            if w1 >= 14.5:
                breaches.append(
                    {
                        "code": str(top1["code"]),
                        "name": str(top1["name"]),
                        "current_weight_pct": round(w1, 2),
                        "cap_pct": 15.0,
                        "delta_pct": round(min(0.0, 15.0 - w1), 2),
                        "est_passive_flow_yi": round((min(0.0, 15.0 - w1) / 100.0) * passive_aum_yi, 1),
                        "tag": "12-14新规渐进压降区(只降不升)",
                    }
                )
        elif cap is not None:
            for r in wdf.head(10).to_dict("records"):
                wp = float(r["weight_pct"])
                if wp > cap + 0.05:
                    dw = cap - wp
                    breaches.append(
                        {
                            "code": str(r["code"]),
                            "name": str(r["name"]),
                            "current_weight_pct": round(wp, 2),
                            "cap_pct": cap,
                            "delta_pct": round(dw, 2),
                            "est_passive_flow_yi": round((dw / 100.0) * passive_aum_yi, 1),
                            "tag": f"超{cap:g}%硬上限·防压仓",
                        }
                    )
                elif wp >= cap - 0.50:
                    near_alerts.append(
                        {
                            "code": str(r["code"]),
                            "name": str(r["name"]),
                            "current_weight_pct": round(wp, 2),
                            "cap_pct": cap,
                            "tag": f"贴近{cap:g}%上限线",
                        }
                    )

        top5_breach = bool(top5_cap is not None and top5_sum > top5_cap + 0.05)
        top5_near = bool(top5_cap is not None and not top5_breach and top5_sum >= top5_cap - 2.5)

        parts: List[str] = []
        if defn.index_code == "399006" and breaches:
            b0 = breaches[0]
            parts.append(
                f"第一大重仓 {b0['name']}({b0['current_weight_pct']:.2f}%) 处于2026-12-14新规渐进压降区间（目标逐步降至15%，只降不升）"
            )
        elif breaches:
            b_str = "、".join(
                f"{b['name']}({b['current_weight_pct']:.2f}%>{b['cap_pct']:g}%, 估卖{abs(b['est_passive_flow_yi']):.1f}亿)"
                for b in breaches[:3]
            )
            parts.append(f"⚠️ 单票超限触发压仓: {b_str}")
        if top5_breach and top5_cap is not None:
            parts.append(f"⚠️ 前五大合计 {top5_sum:.1f}% 已突破 {top5_cap:g}% 上限，调权日将联动压降头部权重")
        elif top5_near and top5_cap is not None:
            parts.append(f"前五大合计 {top5_sum:.1f}% 逼近 {top5_cap:g}% 上限警戒线")
        if near_alerts and not breaches:
            n_str = "、".join(f"{n['name']}({n['current_weight_pct']:.2f}%)" for n in near_alerts[:2])
            parts.append(f"贴近单票上限警戒: {n_str}")
        if not parts:
            if defn.weight_scheme == "DIVIDEND_YIELD_CAPPED":
                parts.append(f"年度股息率重算调权（前五大 {top5_sum:.1f}%），重点盯 12 月换血与中小市值高股息冲击")
            elif defn.weight_scheme == "FREE_FLOAT_TIERED":
                parts.append(f"自由流通分级靠档加权（前五大 {top5_sum:.1f}%），与 300/500 同步在调权日吸收分散解禁靠档买盘")
            else:
                parts.append(f"当前权重分布平稳（前五大 {top5_sum:.1f}%，未触及单票上限）")

        diag.update(
            {
                "data_mode": "OFFICIAL_WEIGHT_DIAGNOSTIC",
                "weight_as_of": w_date,
                "top5_weight_pct": top5_sum,
                "top_holdings": top_holdings,
                "cap_breaches": breaches,
                "near_cap_alerts": near_alerts,
                "top5_breach": top5_breach,
                "summary": "；".join(parts),
            }
        )
        return diag

    def get_weight_adjustment_radar(
        self,
        market_scope: str = "ALL",
        force_refresh: bool = False,
        now_utc: Optional[datetime] = None,
        allow_network: bool = True,
    ) -> Dict[str, Any]:
        """
        Returns the unified, scientifically calibrated A-share & Hong Kong Stock Connect
        multi-index weight-adjustment & cap-breach monitor payload.
        """
        t_ctx = self.hub.resolve_action_trading_context(now_utc=now_utc)
        ref_iso = t_ctx["target_action_date"]
        scope_u = str(market_scope or "ALL").upper()
        cache_key = f"{ref_iso}|{scope_u}"
        if not force_refresh and cache_key in self._mem_cache:
            ts, cached_val = self._mem_cache[cache_key]
            if (time.time() - ts) < self._ttl_sec:
                out = dict(cached_val)
                out["trading_context"] = t_ctx
                return out

        aum_map = self.hub.get_total_passive_aum_by_index()
        allowed_scopes: Tuple[str, ...]
        if scope_u == "CN_ASHARE":
            allowed_scopes = ("CN_ASHARE", "CN_HK_CROSS")
        elif scope_u in ("HK_CONNECT", "HK"):
            allowed_scopes = ("HK_CONNECT", "CN_HK_CROSS")
        else:
            allowed_scopes = ("CN_ASHARE", "HK_CONNECT", "CN_HK_CROSS")

        items: List[Dict[str, Any]] = []
        for idx_dict in self.registry.list_indices(enabled_only=True, market_scopes=allowed_scopes):
            idx_code = str(idx_dict["index_code"])
            defn = self.registry.get(idx_code)
            sched = self.registry.get_index_next_rebalance(idx_code, ref_date=ref_iso, hub=self.hub)
            aum_rec = aum_map.get(idx_code) or {}
            tot_aum_yi = float(aum_rec.get("total_passive_aum_yi") or 0.0)
            if defn.weight_data_source == "hsi_local":
                diag = self._analyze_hstech_live_weights(ref_iso, passive_aum_yi=tot_aum_yi or 2680.0)
            elif defn.weight_data_source in ("csindex", "cnindex"):
                diag = self._analyze_official_weights(
                    defn,
                    passive_aum_yi=tot_aum_yi,
                    force_refresh=force_refresh,
                    allow_network=allow_network,
                )
            else:
                diag = {
                    "data_mode": "CALENDAR_AND_RULES_MONITORED",
                    "weight_as_of": "",
                    "top5_weight_pct": None,
                    "top_holdings": [],
                    "cap_breaches": [],
                    "cap_reset_ups": [],
                    "near_cap_alerts": [],
                    "top5_breach": False,
                    "summary": defn.notes,
                }

            cap_desc_parts = []
            if defn.single_stock_cap_pct is not None:
                cap_desc_parts.append(f"单票≤{defn.single_stock_cap_pct:g}%")
            if defn.top5_cap_pct is not None:
                cap_desc_parts.append(f"前5大≤{defn.top5_cap_pct:g}%")
            if not cap_desc_parts:
                if defn.weight_scheme == "FREE_FLOAT_TIERED":
                    cap_desc_parts.append("自由流通分级靠档")
                elif defn.weight_scheme == "CONNECT_ELIGIBILITY":
                    cap_desc_parts.append("港股通标的范围纳调")
                elif defn.weight_scheme == "MSCI_FIF_MCAP":
                    cap_desc_parts.append("自由流通市值·尾盘集中调仓")
                else:
                    cap_desc_parts.append("自由流通市值加权")

            # Actionable institutional guidance tied to schedule & real cap diagnostics
            has_alert = bool(diag.get("cap_breaches") or diag.get("top5_breach") or diag.get("cap_reset_ups"))
            items.append(
                {
                    "index_code": idx_code,
                    "name": defn.name,
                    "market_scope": defn.market_scope,
                    "market_scope_label": MARKET_SCOPE_LABELS.get(defn.market_scope, defn.market_scope),
                    "provider": defn.provider.upper(),
                    "benchmark_etf": defn.benchmark_etf,
                    "monitoring_tier": defn.monitoring_tier,
                    "monitoring_tier_label": "实证参与打分荐股" if defn.monitoring_tier == "ACTIVE_SCORED" else "规则+实盘权重监控",
                    "rebalance_frequency": defn.rebalance_frequency,
                    "rebalance_frequency_label": FREQ_LABELS.get(defn.rebalance_frequency, defn.rebalance_frequency),
                    "rebalance_months": defn.rebalance_months,
                    "rebalance_rule_label": RULE_LABELS.get(defn.rebalance_rule, defn.rebalance_rule),
                    "cap_rule_label": " / ".join(cap_desc_parts),
                    "single_stock_cap_pct": defn.single_stock_cap_pct,
                    "top5_cap_pct": defn.top5_cap_pct,
                    "passive_aum_yi": round(tot_aum_yi, 1),
                    "onshore_etf_aum_yi": round(float(aum_rec.get("etf_aum_yi") or 0.0), 1),
                    "offshore_passive_yi": round(float(aum_rec.get("offshore_passive_yi") or 0.0), 1),
                    "schedule": sched,
                    "diagnostics": diag,
                    "has_live_weight_alert": has_alert,
                }
            )

        # Sort by nearest upcoming rebalance close (positive first), then by passive AUM descending
        def _sort_key(x: Dict[str, Any]) -> Tuple[int, int, float]:
            td = int(x["schedule"]["trading_days_to_rebalance_close"])
            bucket = 0 if td >= 0 else 1
            return (bucket, abs(td), -float(x["passive_aum_yi"]))

        items.sort(key=_sort_key)

        # Build grouped upcoming event calendar milestones (deduplicated by date for clean timeline display)
        milestones: List[Dict[str, Any]] = []
        by_date: Dict[Tuple[str, str], List[str]] = {}
        for it in items:
            sc = it["schedule"]
            td_ann = int(sc["trading_days_to_announce"])
            td_reb = int(sc["trading_days_to_rebalance_close"])
            if 0 <= td_ann <= 25:
                by_date.setdefault((sc["announce_date"], "ANNOUNCE"), []).append(f"{it['name']}({it['index_code']})")
            if 0 <= td_reb <= 30:
                by_date.setdefault((sc["rebalance_close_date"], "REBALANCE_CLOSE"), []).append(f"{it['name']}({it['index_code']})")
        for (dt_s, kind), names in sorted(by_date.items()):
            td = self.hub.count_trading_days_between(ref_iso, dt_s)
            milestones.append(
                {
                    "date": dt_s,
                    "event_kind": kind,
                    "event_label": "官方公告日 (盘后)" if kind == "ANNOUNCE" else "被动调权收盘执行日 (E-0)",
                    "trading_days_away": td,
                    "indices": names,
                    "indices_count": len(names),
                }
            )

        payload = {
            "status": "OK",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "trading_context": t_ctx,
            "market_scope_filter": scope_u,
            "total_monitored_indices": len(items),
            "live_alert_indices_count": sum(1 for x in items if x["has_live_weight_alert"]),
            "upcoming_milestones": milestones,
            "indices": items,
        }
        self._mem_cache[cache_key] = (time.time(), payload)
        return payload

    def get_imminent_playbook_alerts(
        self,
        now_utc: Optional[datetime] = None,
        max_tdays: int = 12,
    ) -> List[str]:
        """
        Returns concise 1-line cross-index weight-adjustment alerts (excluding core 300/500/1000
        which already drive the main playbook) for display inside the Daily Action Playbook card!
        Uses local-first cached weight files (`allow_network=False`) so hot-path reads never block!
        """
        radar = self.get_weight_adjustment_radar(
            market_scope="ALL",
            force_refresh=False,
            now_utc=now_utc,
            allow_network=False,
        )
        alerts: List[str] = []
        seen_groups: set[str] = set()
        for it in radar.get("indices") or []:
            code = it["index_code"]
            if code in ("000300", "000905", "000852"):
                continue
            sc = it["schedule"]
            diag = it["diagnostics"]
            td_ann = int(sc["trading_days_to_announce"])
            td_reb = int(sc["trading_days_to_rebalance_close"])
            if td_reb < 0 or (td_reb > max_tdays and td_ann > 5):
                continue

            if code in ("HSTECH", "HSI", "HSCEI"):
                if "HSI_FAMILY" in seen_groups:
                    continue
                seen_groups.add("HSI_FAMILY")
                when_txt = (
                    f"公告日 {sc['announce_date']} ({'当日盘后' if td_ann == 0 else f'剩{td_ann}交易日'})、"
                    if td_ann >= 0
                    else "已公告、"
                )
                extra = ""
                if code == "HSTECH" and (diag.get("cap_breaches") or diag.get("cap_reset_ups")):
                    extra = f" | {diag['summary']}"
                alerts.append(
                    f"🇭🇰【港股通·恒生系季度调权】恒生科技/恒指/国指：{when_txt}调权收盘 {sc['rebalance_close_date']} (剩{td_reb}交易日，单票8%上限重置){extra}"
                )
            elif code == "MSCI_CHINA":
                alerts.append(
                    f"🌏【A+港股通·MSCI调仓】{sc['schedule_note']} — 收盘执行日 {sc['rebalance_close_date']} (剩{td_reb}交易日)，留意14:57(A股)/16:00(港股)尾盘集合竞价放量脉冲"
                )
            elif code in ("000688", "399006", "931573", "931637", "000016") and (
                diag.get("cap_breaches") or diag.get("top5_breach")
            ):
                alerts.append(
                    f"⚖️【{it['market_scope_label']}·{it['name']}({code}) 调权预警】E-0={sc['rebalance_close_date']} (剩{td_reb}交易日)：{diag['summary']}"
                )
            elif code == "FTSE_A50" and td_reb <= 10:
                alerts.append(
                    f"🏛️【A股·富时中国A50季检】公告 {sc['announce_date']} → 执行收盘 {sc['rebalance_close_date']} (剩{td_reb}交易日，错峰中证调仓一周)"
                )
        return alerts[:5]


_WEIGHT_MONITOR_SINGLETON: Optional[IndexWeightMonitor] = None


def get_index_weight_monitor() -> IndexWeightMonitor:
    global _WEIGHT_MONITOR_SINGLETON
    if _WEIGHT_MONITOR_SINGLETON is None:
        _WEIGHT_MONITOR_SINGLETON = IndexWeightMonitor()
    return _WEIGHT_MONITOR_SINGLETON
