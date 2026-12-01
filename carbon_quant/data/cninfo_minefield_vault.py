"""
Polite, Persistent, Anti-403 CNINFO Announcement Minefield Vault
================================================================
Provides two low-impact capabilities without ever triggering aggressive scraping bans:
  1. Recommendation-Time Candidate Scan (`scan_candidates`):
     - Single-threaded, gently paced (default 0.8s/req) scan of top candidate stocks (~25-35/day)
       with 24h disk caching.
     - Automatically backs off into a 6h cooldown upon consecutive HTTP 403/429 responses instead
       of hammering CNINFO; NEVER blocks recommendations, and explicitly reports every unverified
       ticker + failure reason so the UI can display a clean floating popover reminder.
     - Computes bidirectional 10-day expected-excess adjustments (`ev_adj_10d_pct`):
         * Hard Legal Veto (180d CSRC investigation / delisting risk warning) -> auto-blocked
         * Credit/Regulatory Negatives (judicial auction, share freeze, exchange inquiry, frequent
           pledge rollover, CFO/auditor churn while loss-making) -> negative excess deduction
         * Verified Clean (0 negative CNINFO flags + healthy liquidity) -> modest positive confidence
           uplift (+0.10%/10d ≈ +1.2 unified score pts)
  2. Slow Incremental Historical Backfill (`run_polite_backfill_step`):
     - During daily cron or model refits, slowly archives at most 2 uncompleted (keyword, half-year)
       slices per run at 1.5s/page spacing (single-threaded) into `historical_events.parquet`,
       respecting cooldowns cleanly so the 8-year archive fills organically without 403s.
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from carbon_quant.config import get_settings

SHANGHAI_TZ = timezone(timedelta(hours=8))
CNINFO_QUERY_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_ORGMAP_URL = "https://www.cninfo.com.cn/new/data/szse_stock.json"

BACKFILL_KEYWORDS: List[Tuple[str, str]] = [
    ("csrc_probe", "立案"),
    ("delist_warn", "退市风险警示"),
    ("judicial_auc", "司法拍卖"),
    ("share_freeze", "轮候冻结"),
    ("reg_inquiry", "监管问询函"),
    ("reg_work", "监管工作函"),
    ("sz_concern", "关注函"),
    ("pledge_ext", "质押展期"),
]


def _build_half_year_slices(start_year: int = 2019, end_date: Optional[date] = None) -> List[Tuple[str, str]]:
    ed = end_date or date.today()
    slices: List[Tuple[str, str]] = []
    for y in range(start_year, ed.year + 1):
        h1_s, h1_e = f"{y}-01-01", f"{y}-06-30"
        h2_s, h2_e = f"{y}-07-01", f"{y}-12-31"
        if h1_s <= ed.isoformat():
            slices.append((h1_s, min(h1_e, ed.isoformat())))
        if h2_s <= ed.isoformat():
            slices.append((h2_s, min(h2_e, ed.isoformat())))
    # Newest slices first so recent history fills fastest!
    slices.reverse()
    return slices


def _classify_announcement_title(title: str) -> List[str]:
    """Classifies an official CNINFO title into standardized minefield event tags."""
    t = str(title or "").strip()
    if not t:
        return []
    tags: List[str] = []

    # 1. CSRC investigation / probe (hard legal veto)
    if any(k in t for k in ("立案告知", "立案调查", "收到中国证监会立案", "收到证监会立案", "被立案")):
        if not any(ok in t for ok in ("不予立案", "结案", "撤销立案", "终止立案")):
            tags.append("csrc_probe")

    # 2. Delisting risk warning (hard legal veto)
    if "退市风险警示" in t and not any(ok in t for ok in ("撤销退市风险警示", "申请撤销", "不触及")):
        tags.append("delist_warn")

    # 3. Forced judicial auction
    if "司法拍卖" in t and "流拍" not in t and "撤回" not in t:
        tags.append("judicial_auc")

    # 4. Share judicial freeze / queue freeze
    if ("轮候冻结" in t or "司法冻结" in t or "司法标记" in t) and "解除冻结" not in t and "解除司法冻结" not in t:
        tags.append("share_freeze")

    # 5. Exchange regulatory inquiry / work letter / concern letter
    if any(k in t for k in ("监管问询函", "监管工作函", "年报问询函", "半年报问询函", "三季报问询函", "关注函")):
        tags.append("reg_inquiry")

    # 6. Pledge rollover / extension
    if "质押展期" in t or ("展期" in t and "质押" in t):
        tags.append("pledge_ext")

    # 7. CFO / Auditor churn
    if any(k in t for k in ("变更财务总监", "财务总监辞职", "财务负责人辞职", "更换会计师事务所", "变更会计师事务所")):
        tags.append("cfo_audit_change")

    return tags


class CninfoMinefieldVault:
    """Disk-backed, rate-limit-respecting CNINFO announcement vault."""

    def __init__(self, vault_dir: Optional[pathlib.Path] = None) -> None:
        settings = get_settings()
        self.vault_dir = vault_dir or (settings.data_dir / "cninfo_minefield_vault")
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.org_map_path = self.vault_dir / "org_map.json"
        self.stock_scans_path = self.vault_dir / "stock_scans.json"
        self.hist_events_path = self.vault_dir / "historical_events.parquet"
        self.state_path = self.vault_dir / "backfill_state.json"

        # Auto-seed historical parquet if research cache exists
        seed_p = settings.data_dir / "ml_cache" / "cninfo_minefield_announcements_2018_2026.parquet"
        if not self.hist_events_path.exists() and seed_p.exists():
            try:
                df_seed = pd.read_parquet(seed_p)
                if len(df_seed) > 0:
                    df_seed.to_parquet(self.hist_events_path, index=False)
            except Exception:
                pass

    def _load_json(self, path: pathlib.Path, default: Any) -> Any:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return default
        return default

    def _save_json(self, path: pathlib.Path, obj: Any) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _get_state(self) -> Dict[str, Any]:
        st = self._load_json(self.state_path, {})
        st.setdefault("completed_slices", [])
        st.setdefault("cooldown_until_utc", "")
        st.setdefault("last_backfill_utc", "")
        st.setdefault("last_error", "")
        return st

    def _is_in_cooldown(self, st: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        st = st or self._get_state()
        cu = str(st.get("cooldown_until_utc") or "")
        if not cu:
            return False, ""
        try:
            dt_cu = datetime.fromisoformat(cu)
            if dt_cu.tzinfo is None:
                dt_cu = dt_cu.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            if now < dt_cu:
                rem_min = int((dt_cu - now).total_seconds() // 60) + 1
                return True, f"巨潮限流保护冷却中(余约{rem_min}分钟)"
        except Exception:
            pass
        return False, ""

    def _set_cooldown(self, hours: float = 6.0, reason: str = "HTTP 403/429") -> None:
        st = self._get_state()
        until = datetime.now(timezone.utc) + timedelta(hours=hours)
        st["cooldown_until_utc"] = until.isoformat()
        st["last_error"] = reason
        self._save_json(self.state_path, st)

    def get_org_map(self, allow_live_fetch: bool = True) -> Dict[str, str]:
        cached = self._load_json(self.org_map_path, {})
        fetched_at = str(cached.get("fetched_at") or "")
        mapping = cached.get("map") or {}
        if mapping and fetched_at:
            try:
                age_days = (date.today() - date.fromisoformat(fetched_at[:10])).days
                if age_days <= 7:
                    return mapping
            except Exception:
                return mapping

        if not allow_live_fetch:
            return mapping

        try:
            req = urllib.request.Request(CNINFO_ORGMAP_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as r:
                d = json.loads(r.read().decode("utf-8"))
            new_map = {str(x.get("code")): str(x.get("orgId")) for x in (d.get("stockList") or []) if x.get("code") and x.get("orgId")}
            if new_map:
                self._save_json(self.org_map_path, {"fetched_at": date.today().isoformat(), "map": new_map})
                return new_map
        except Exception:
            pass
        return mapping

    def _load_historical_events_df(self) -> pd.DataFrame:
        if self.hist_events_path.exists():
            try:
                return pd.read_parquet(self.hist_events_path)
            except Exception:
                pass
        return pd.DataFrame(columns=["c6", "ann_date", "cat", "title"])

    def _query_cninfo_single_stock(
        self,
        c6: str,
        org_id: str,
        start_iso: str,
        end_iso: str,
    ) -> Tuple[str, List[Dict[str, Any]], str]:
        """
        Paginated polite HTTP scan for one stock's 180d announcements (pageSize=100, up to 4 pages).
        Only returns 'VERIFIED' if all pages within the window are fetched without truncation!
        """
        col = "sse" if c6.startswith("6") else ("bj" if c6.startswith(("4", "8", "92")) else "szse")
        out: List[Dict[str, Any]] = []
        max_pages = 4
        try:
            for page in range(1, max_pages + 1):
                if page > 1:
                    time.sleep(0.35)
                post_data = urllib.parse.urlencode({
                    "stock": f"{c6},{org_id}",
                    "tabName": "fulltext",
                    "pageSize": 100,
                    "pageNum": page,
                    "column": col,
                    "seDate": f"{start_iso}~{end_iso}",
                    "isHLtitle": "false",
                }).encode("utf-8")
                req = urllib.request.Request(
                    CNINFO_QUERY_URL,
                    data=post_data,
                    headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/x-www-form-urlencoded"},
                )
                with urllib.request.urlopen(req, timeout=12) as r:
                    d = json.loads(r.read().decode("utf-8"))
                raw_anns = d.get("announcements") or []
                for a in raw_anns:
                    ts = a.get("announcementTime")
                    if not ts:
                        continue
                    dt_str = datetime.fromtimestamp(float(ts) / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")
                    title = str(a.get("announcementTitle") or "").replace("<em>", "").replace("</em>", "").strip()
                    out.append({"date": dt_str, "title": title[:140]})
                tot = int(d.get("totalAnnouncement") or len(raw_anns))
                has_more = bool(d.get("hasMore", False))
                if not raw_anns or (not has_more and page * 100 >= tot):
                    return "VERIFIED", out, ""
                if page == max_pages:
                    return "TRUNCATED", out, f"180日公告超过{max_pages * 100}条未拉全({tot}条)"
            return "VERIFIED", out, ""
        except urllib.error.HTTPError as he:
            if he.code in (403, 429):
                return "RATE_LIMITED", out, f"HTTP {he.code} 频控限制"
            return "ERROR", out, f"HTTP {he.code}"
        except Exception as e:
            return "ERROR", out, str(e)[:80]

    def _summarize_announcements(
        self,
        c6: str,
        anns: List[Dict[str, Any]],
        as_of_date: str,
    ) -> Dict[str, Any]:
        """Evaluates strict PIT (date <= as_of_date) announcement tags within 180d / 90d / 60d windows."""
        ref_d = date.fromisoformat(as_of_date[:10])
        cut_180 = (ref_d - timedelta(days=180)).isoformat()
        cut_90 = (ref_d - timedelta(days=90)).isoformat()
        cut_60 = (ref_d - timedelta(days=60)).isoformat()

        flags: Dict[str, List[Dict[str, str]]] = {
            "csrc_probe": [],
            "delist_warn": [],
            "judicial_auc": [],
            "share_freeze": [],
            "reg_inquiry": [],
            "pledge_ext": [],
            "cfo_audit_change": [],
        }

        for a in anns:
            dt = str(a.get("date") or "")[:10]
            title = str(a.get("title") or "")
            if not dt or dt > as_of_date[:10] or dt < cut_180:
                continue
            tags = _classify_announcement_title(title)
            for tg in tags:
                if tg in ("csrc_probe", "delist_warn"):
                    flags[tg].append({"date": dt, "title": title})
                elif tg == "pledge_ext" and dt >= cut_60:
                    flags[tg].append({"date": dt, "title": title})
                elif tg in ("judicial_auc", "share_freeze", "reg_inquiry", "cfo_audit_change") and dt >= cut_90:
                    flags[tg].append({"date": dt, "title": title})

        hard_reasons: List[str] = []
        if flags["csrc_probe"]:
            hard_reasons.append(f"近180日证监会立案({flags['csrc_probe'][0]['date']})")
        if flags["delist_warn"]:
            hard_reasons.append(f"近180日退市风险警示({flags['delist_warn'][0]['date']})")

        return {
            "hard_legal_veto": len(hard_reasons) > 0,
            "hard_reasons": hard_reasons,
            "flags": {k: v[:3] for k, v in flags.items() if v},
            "flag_counts": {k: len(v) for k, v in flags.items() if v},
            "total_recent_anns": len(anns),
        }

    def scan_candidates(
        self,
        codes_6: List[str],
        as_of_date: str,
        allow_live_fetch: bool = True,
        max_live_fetch: int = 35,
        delay_sec: float = 0.8,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Best-effort, rate-limit-safe scan of candidate 6-digit stock codes.
        Never raises or blocks recommendations; returns per-code scan record with explicit `status`.
        """
        scans: Dict[str, Any] = self._load_json(self.stock_scans_path, {})
        hist_df = self._load_historical_events_df()
        ref_d = date.fromisoformat(as_of_date[:10])
        start_180 = (ref_d - timedelta(days=180)).isoformat()

        in_cd, cd_msg = self._is_in_cooldown()
        org_map = self.get_org_map(allow_live_fetch=(allow_live_fetch and not in_cd))

        results: Dict[str, Dict[str, Any]] = {}
        live_calls = 0
        consec_403 = 0
        dirty_cache = False

        for raw_c in codes_6:
            c6 = str(raw_c)[:6].zfill(6)
            rec = scans.get(c6)
            # Reuse same-day verified scan ONLY (avoid missing overnight CSRC probes)
            if rec and rec.get("status") == "VERIFIED" and str(rec.get("scanned_as_of") or "") >= ref_d.isoformat():
                results[c6] = rec
                continue

            # Attempt polite live fetch if permitted and not in cooldown
            fetched_rec: Optional[Dict[str, Any]] = None
            if allow_live_fetch and not in_cd and live_calls < max_live_fetch and consec_403 < 2:
                oid = org_map.get(c6, "")
                if not oid:
                    fetched_rec = {
                        "c6": c6,
                        "status": "UNVERIFIED",
                        "error": "巨潮代码映射表暂未命中orgId",
                        "scanned_as_of": as_of_date[:10],
                        "hard_legal_veto": False,
                        "hard_reasons": [],
                        "flags": {},
                        "flag_counts": {},
                    }
                else:
                    if live_calls > 0 and delay_sec > 0:
                        time.sleep(delay_sec)
                    live_calls += 1
                    st_code, anns, err_msg = self._query_cninfo_single_stock(c6, oid, start_180, as_of_date[:10])
                    if st_code == "VERIFIED":
                        consec_403 = 0
                        summ = self._summarize_announcements(c6, anns, as_of_date[:10])
                        fetched_rec = {
                            "c6": c6,
                            "status": "VERIFIED",
                            "error": "",
                            "scanned_as_of": as_of_date[:10],
                            "scanned_at_utc": datetime.now(timezone.utc).isoformat(),
                            **summ,
                        }
                        scans[c6] = fetched_rec
                        dirty_cache = True
                    elif st_code == "TRUNCATED":
                        summ_t = self._summarize_announcements(c6, anns, as_of_date[:10])
                        fetched_rec = {
                            "c6": c6,
                            "status": "UNVERIFIED",
                            "error": err_msg,
                            "scanned_as_of": as_of_date[:10],
                            **summ_t,
                        }
                    elif st_code == "RATE_LIMITED":
                        consec_403 += 1
                        if consec_403 >= 2:
                            self._set_cooldown(hours=6.0, reason=err_msg)
                            in_cd, cd_msg = True, "巨潮接口限流(403)，已自动进入礼貌退避"
                        fetched_rec = {
                            "c6": c6,
                            "status": "UNVERIFIED",
                            "error": f"巨潮频控({err_msg})，暂未拉取",
                            "scanned_as_of": as_of_date[:10],
                            "hard_legal_veto": False,
                            "hard_reasons": [],
                            "flags": {},
                            "flag_counts": {},
                        }
                    else:
                        fetched_rec = {
                            "c6": c6,
                            "status": "UNVERIFIED",
                            "error": f"拉取异常({err_msg})",
                            "scanned_as_of": as_of_date[:10],
                            "hard_legal_veto": False,
                            "hard_reasons": [],
                            "flags": {},
                            "flag_counts": {},
                        }
            else:
                reason = cd_msg if in_cd else ("未启用实时拉取(仅读缓存)" if not allow_live_fetch else "超出单次礼貌配额")
                fetched_rec = {
                    "c6": c6,
                    "status": "UNVERIFIED",
                    "error": reason,
                    "scanned_as_of": as_of_date[:10],
                    "hard_legal_veto": False,
                    "hard_reasons": [],
                    "flags": {},
                    "flag_counts": {},
                }

            # Fallback cross-check against local historical archive (for CSRC probe / delisting warnings)
            if fetched_rec["status"] != "VERIFIED" and not hist_df.empty:
                sub_h = hist_df[
                    (hist_df["c6"].astype(str) == c6)
                    & (hist_df["ann_date"].astype(str) >= start_180)
                    & (hist_df["ann_date"].astype(str) <= as_of_date[:10])
                ]
                if not sub_h.empty:
                    anns_h = [{"date": str(r["ann_date"]), "title": str(r["title"])} for _, r in sub_h.iterrows()]
                    summ_h = self._summarize_announcements(c6, anns_h, as_of_date[:10])
                    fetched_rec["hard_legal_veto"] = summ_h["hard_legal_veto"]
                    fetched_rec["hard_reasons"] = summ_h["hard_reasons"]
                    if summ_h["flags"]:
                        fetched_rec["flags"] = summ_h["flags"]
                        fetched_rec["flag_counts"] = summ_h["flag_counts"]

            results[c6] = fetched_rec

        if dirty_cache:
            # Keep cache compact (latest 1500 stocks)
            if len(scans) > 1500:
                items = sorted(scans.items(), key=lambda kv: str(kv[1].get("scanned_as_of") or ""), reverse=True)[:1500]
                scans = dict(items)
            self._save_json(self.stock_scans_path, scans)

        return results

    @staticmethod
    def evaluate_bidirectional_overlay(
        scan_rec: Optional[Dict[str, Any]],
        pit_is_loss: int = 0,
        pit_debt_ratio: Optional[float] = None,
        pit_cash_yi: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Computes transparent bidirectional 10-day excess return adjustment (`ev_adj_10d_pct`)
        and human-readable badges/headlines, strictly feeding into the unified global score formula:
          - Verified clean (no CNINFO negatives & no cash crunch): +0.10%/10d (+1.2 pts) if profitable,
            or +0.04%/10d (+0.5 pts) if mild loss.
          - Negative CNINFO flags: judicial auction (-0.30%), share freeze (-0.25%, capped -0.40% combined),
            exchange inquiry (-0.18%), frequent pledge rollover >=2x (-0.10%), CFO/auditor change w/ loss (-0.10%).
          - Local balance-sheet cash crunch (debt>=65% & cash<0.50亿): -0.15%.
          - Unverified CNINFO: 0.0% CNINFO adjustment (no false clean bonus!) + explicit unverified flag.
        """
        rec = scan_rec or {}
        cn_status = str(rec.get("status") or "UNVERIFIED")
        flags = rec.get("flags") or {}
        counts = rec.get("flag_counts") or {}
        hard_veto = bool(rec.get("hard_legal_veto", False))
        hard_reasons = list(rec.get("hard_reasons") or [])

        ev_adj = 0.0
        badges: List[str] = []
        headlines: List[str] = []

        # Local balance-sheet cash crunch check (always available even if CNINFO unverified)
        cash_crunch = False
        if pit_debt_ratio is not None and pit_cash_yi is not None:
            if float(pit_debt_ratio) >= 65.0 and float(pit_cash_yi) < 0.50:
                cash_crunch = True
                ev_adj -= 0.15
                badges.append(f"🟠 高负债低现金(负债{float(pit_debt_ratio):.0f}%/现金{float(pit_cash_yi):.2f}亿)")

        cn_neg = False
        if flags.get("judicial_auc") or flags.get("share_freeze"):
            cn_neg = True
            jf_pen = 0.0
            if flags.get("judicial_auc"):
                jf_pen += 0.30
                badges.append("🔴 巨潮:大股东司法拍卖")
                headlines.append(f"[{flags['judicial_auc'][0]['date']}] {flags['judicial_auc'][0]['title']}")
            if flags.get("share_freeze"):
                jf_pen += 0.25
                badges.append("🔴 巨潮:股份轮候/司法冻结")
                headlines.append(f"[{flags['share_freeze'][0]['date']}] {flags['share_freeze'][0]['title']}")
            ev_adj -= min(0.40, jf_pen)

        if flags.get("reg_inquiry"):
            cn_neg = True
            ev_adj -= 0.18
            badges.append("🟠 巨潮:交易所监管问询/关注函")
            headlines.append(f"[{flags['reg_inquiry'][0]['date']}] {flags['reg_inquiry'][0]['title']}")

        if int(counts.get("pledge_ext", 0)) >= 2:
            cn_neg = True
            ev_adj -= 0.10
            badges.append(f"🟡 巨潮:近60日质押展期{int(counts['pledge_ext'])}次")
            headlines.append(f"[{flags['pledge_ext'][0]['date']}] {flags['pledge_ext'][0]['title']}")

        if flags.get("cfo_audit_change") and int(pit_is_loss) == 1:
            cn_neg = True
            ev_adj -= 0.10
            badges.append("🟡 巨潮:亏损期变更财总/审计")
            headlines.append(f"[{flags['cfo_audit_change'][0]['date']}] {flags['cfo_audit_change'][0]['title']}")

        # Positive uplift when CNINFO is genuinely verified AND zero negative flags!
        clean_bonus = False
        if cn_status == "VERIFIED" and not cn_neg and not cash_crunch and not hard_veto:
            clean_bonus = True
            if int(pit_is_loss) == 0:
                ev_adj += 0.10
                badges.append("✅ 巨潮公告已验无负面(+分)")
            else:
                ev_adj += 0.04
                badges.append("✅ 巨潮公告无信用/监管雷(+微调)")

        ev_adj = round(max(-0.55, min(0.12, ev_adj)), 3)
        # Approximate unified score delta (`ev_adj * 1.5 * 8.2 * 0.9516 ≈ ev_adj * 11.7`)
        est_score_delta = round(ev_adj * 1.5 * 8.2 * (0.45 + 0.55 * 0.912), 1)
        return {
            "cninfo_status": cn_status,
            "cninfo_error": str(rec.get("error") or ""),
            "hard_legal_veto": hard_veto,
            "hard_reasons": hard_reasons,
            "has_cninfo_negative": cn_neg,
            "has_cash_crunch": cash_crunch,
            "clean_verified_bonus": clean_bonus,
            "ev_adj_10d_pct": ev_adj,
            "est_score_delta": est_score_delta,
            "overlay_badges": badges,
            "cninfo_headlines": headlines[:4],
        }

    def run_polite_backfill_step(self, max_slices: int = 2, delay_sec: float = 1.5, max_pages_per_slice: int = 25) -> Dict[str, Any]:
        """
        Slowly archives historical CNINFO landmine announcements (at most `max_slices` per cron/refit)
        with single-threaded polite pacing (1.5s/page) to avoid 403 bans permanently.
        """
        st = self._get_state()
        in_cd, cd_msg = self._is_in_cooldown(st)
        all_slices = _build_half_year_slices(start_year=2019)
        total_keys = [f"{cat}|{s}|{e}" for cat, _ in BACKFILL_KEYWORDS for s, e in all_slices]
        done_set = set(st.get("completed_slices") or [])
        pending = [(cat, kw, s, e, f"{cat}|{s}|{e}") for cat, kw in BACKFILL_KEYWORDS for s, e in all_slices if f"{cat}|{s}|{e}" not in done_set]

        if in_cd:
            return {
                "status": "COOLDOWN",
                "message": cd_msg,
                "done_slices": len(done_set),
                "total_slices": len(total_keys),
                "added_rows": 0,
            }
        if not pending:
            return {
                "status": "COMPLETE",
                "message": "全历史公告归档已完成",
                "done_slices": len(done_set),
                "total_slices": len(total_keys),
                "added_rows": 0,
            }

        new_rows: List[Dict[str, Any]] = []
        slices_done_now = 0
        hit_403 = False

        for cat, kw, s, e, key in pending[:max_slices]:
            slice_ok = True
            for ex_col in ("szse", "sse"):
                page = 1
                while page <= max_pages_per_slice:
                    if page > 1 or slices_done_now > 0 or ex_col == "sse":
                        time.sleep(delay_sec)
                    post_data = urllib.parse.urlencode({
                        "tabName": "fulltext",
                        "pageSize": 30,
                        "pageNum": page,
                        "column": ex_col,
                        "seDate": f"{s}~{e}",
                        "searchkey": kw,
                        "isHLtitle": "false",
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        CNINFO_QUERY_URL,
                        data=post_data,
                        headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/x-www-form-urlencoded"},
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=15) as r:
                            d = json.loads(r.read().decode("utf-8"))
                    except urllib.error.HTTPError as he:
                        if he.code in (403, 429):
                            self._set_cooldown(hours=6.0, reason=f"backfill HTTP {he.code}")
                            hit_403 = True
                        slice_ok = False
                        break
                    except Exception:
                        slice_ok = False
                        break

                    anns = d.get("announcements") or []
                    if not anns:
                        break
                    for a in anns:
                        sc = str(a.get("secCode") or "").strip()
                        ts = a.get("announcementTime")
                        if len(sc) != 6 or not sc.isdigit() or not ts:
                            continue
                        title = str(a.get("announcementTitle") or "").replace("<em>", "").replace("</em>", "").strip()
                        if kw not in title:
                            continue
                        dt_str = datetime.fromtimestamp(float(ts) / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")
                        new_rows.append({"c6": sc, "ann_date": dt_str, "cat": cat, "title": title[:140]})

                    tot = int(d.get("totalAnnouncement") or 0)
                    if page * 30 >= tot or not d.get("hasMore", False):
                        break
                    page += 1
                if hit_403 or not slice_ok:
                    break

            if hit_403:
                break
            if slice_ok:
                done_set.add(key)
                slices_done_now += 1

        if new_rows:
            old_df = self._load_historical_events_df()
            merged = pd.concat([old_df, pd.DataFrame(new_rows)], ignore_index=True)
            merged = merged.drop_duplicates(subset=["c6", "ann_date", "cat", "title"]).sort_values(["ann_date", "c6"]).reset_index(drop=True)
            merged.to_parquet(self.hist_events_path, index=False)

        st["completed_slices"] = sorted(done_set)
        st["last_backfill_utc"] = datetime.now(timezone.utc).isoformat()
        self._save_json(self.state_path, st)

        return {
            "status": "COOLDOWN_TRIGGERED" if hit_403 else "OK",
            "slices_done_now": slices_done_now,
            "done_slices": len(done_set),
            "total_slices": len(total_keys),
            "added_rows": len(new_rows),
        }

    def get_backfill_summary(self) -> Dict[str, Any]:
        st = self._get_state()
        in_cd, cd_msg = self._is_in_cooldown(st)
        total_slices = len(BACKFILL_KEYWORDS) * len(_build_half_year_slices(start_year=2019))
        hist_df = self._load_historical_events_df()
        return {
            "done_slices": len(st.get("completed_slices") or []),
            "total_slices": total_slices,
            "archived_events_count": int(len(hist_df)),
            "cooldown_active": in_cd,
            "cooldown_message": cd_msg,
            "last_backfill_utc": str(st.get("last_backfill_utc") or ""),
        }


_VAULT_SINGLETON: Optional[CninfoMinefieldVault] = None


def get_cninfo_minefield_vault() -> CninfoMinefieldVault:
    global _VAULT_SINGLETON
    if _VAULT_SINGLETON is None:
        _VAULT_SINGLETON = CninfoMinefieldVault()
    return _VAULT_SINGLETON
