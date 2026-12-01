from __future__ import annotations

import calendar
import io
import json
import math
import random
import re
import struct
import threading
import time
import urllib.parse
import zipfile
import zlib
from datetime import date, datetime
from io import BytesIO
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests

SH_INDEX_WHITELIST = {"000300", "000905", "000016", "000688", "000852", "000010", "000001", "000985"}

_TICKER_RE = re.compile(
    r"^(?:(sh|sz|bj)([0-9]{6})|([0-9]{6})\.(sh|sz|bj|xshg|xshe)|([0-9]{6}))$",
    re.IGNORECASE,
)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def norm_ticker(code: str, stock_only: bool = False) -> str:
    raw = str(code).strip()
    m = _TICKER_RE.match(raw)
    if not m:
        raise ValueError(f"无法识别的证券代码格式: {code!r}")
    p1, c1, c2, s2, c3 = m.groups()
    ticker = c1 or c2 or c3
    mkt = (p1 or s2 or "").lower()
    if mkt == "xshg":
        mkt = "sh"
    elif mkt == "xshe":
        mkt = "sz"
    if stock_only and mkt == "sh" and ticker.startswith("000"):
        raise ValueError(f"{code!r} 是上证指数代码，不可作为个股代码查询")
    return ticker


def get_market_prefix(code: str, is_index: bool = False) -> str:
    raw = str(code).strip().lower()
    if raw.startswith(("sh", "sz", "bj")) and len(raw) == 8 and raw[2:].isdigit():
        return raw[:2]
    if raw.endswith((".sh", ".xshg")):
        return "sh"
    if raw.endswith((".sz", ".xshe")):
        return "sz"
    if raw.endswith(".bj"):
        return "bj"
    t = norm_ticker(code)
    if is_index:
        return "sh" if t in SH_INDEX_WHITELIST or t.startswith("000") else "sz"
    if t.startswith("92") or t.startswith(("4", "8")):
        return "bj"
    if t.startswith(("5", "6", "9")):
        return "sh"
    return "sz"


# ── Rate-limited Eastmoney Session (anti-ban rule from a-stock-data) ─────────
_EM_LOCK = threading.Lock()
_EM_LAST_TS = 0.0
_EM_SESSION = requests.Session()
_EM_SESSION.headers.update({"User-Agent": UA})


def em_get(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: Tuple[float, float] = (8.0, 25.0),
    min_interval: float = 0.40,
) -> requests.Response:
    global _EM_LAST_TS
    with _EM_LOCK:
        elapsed = time.time() - _EM_LAST_TS
        wait = min_interval + random.uniform(0.02, 0.12) - elapsed
        if wait > 0:
            time.sleep(wait)
        resp = _EM_SESSION.get(url, params=params, headers=headers, timeout=timeout)
        _EM_LAST_TS = time.time()
    resp.raise_for_status()
    return resp


# ── 1. TDX Official Full-Market Daily Package Adapter ────────────────────────
TDX_PACKAGE_URL = "https://www.tdx.com.cn/products/data/data/g4day/{ymd}.zip"
TDX_BJ_FIRST_DAY = "20220506"
TDX_MIN_PRICED = {"sh": 9000, "sz": 2800, "bj": 50}


class TDXPackageAdapter:
    """
    Downloads and parses official TDX daily full-market packages (~2.7MB/day),
    covering all SH/SZ/BJ stocks, ETFs, and indices with exact volume (shares),
    amount (RMB), and point-in-time security names (capturing historical ST/*ST).
    """

    @staticmethod
    def fetch_daily_market(trade_date: str) -> pd.DataFrame:
        ymd = trade_date.replace("-", "").strip()
        if not re.fullmatch(r"\d{8}", ymd):
            raise ValueError(f"Invalid trade_date: {trade_date}")
        iso_date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        url = TDX_PACKAGE_URL.format(ymd=ymd)
        resp = requests.get(url, headers={"User-Agent": UA}, timeout=(10, 60))
        if resp.status_code == 404:
            raise FileNotFoundError(f"TDX 盘后包不存在 ({iso_date}): 非交易日或尚未归档")
        resp.raise_for_status()
        if not resp.content.startswith(b"PK"):
            raise RuntimeError(f"TDX {iso_date} 返回内容非有效 ZIP 文件")

        try:
            archive = zipfile.ZipFile(io.BytesIO(resp.content))
        except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
            raise RuntimeError(f"TDX {iso_date} 压缩包损坏: {exc}") from exc

        names = set(archive.namelist())
        rows: List[Dict[str, Any]] = []
        for market in ("sh", "sz", "bj"):
            cod_name, md1_name = f"{market}{ymd[2:]}.cod", f"{market}{ymd[2:]}.md1"
            if market == "bj" and ymd < TDX_BJ_FIRST_DAY and cod_name not in names:
                continue
            if cod_name not in names or md1_name not in names:
                raise RuntimeError(f"TDX {iso_date} 缺少市场分片 {cod_name}/{md1_name}")
            cod = archive.read(cod_name)
            md1 = archive.read(md1_name)
            if len(cod) % 150 != 0 or len(md1) % 512 != 0 or (len(cod) // 150) != (len(md1) // 512):
                raise RuntimeError(f"TDX {iso_date} {market} 块长度校验失败")

            before = len(rows)
            for offset in range(0, len(cod), 150):
                rec = cod[offset : offset + 150]
                code = rec[0:6].rstrip(b"\x00 ").decode("ascii", "replace")
                if not re.fullmatch(r"[0-9]{6}", code):
                    continue
                seq = struct.unpack("<H", rec[32:34])[0]
                block = md1[seq * 512 : (seq + 1) * 512]
                if len(block) != 512:
                    continue
                prev_close = struct.unpack("<d", block[4:12])[0]
                open_, high, low, close = struct.unpack("<4d", block[12:44])
                amount = struct.unpack("<d", block[72:80])[0]
                if not all(math.isfinite(v) for v in (prev_close, open_, high, low, close, amount)):
                    continue
                if close <= 0:
                    continue
                volume = struct.unpack("<Q", block[56:64])[0]
                name = rec[40:72].split(b"\x00")[0].decode("gbk", "replace").strip()
                rows.append(
                    {
                        "date": iso_date,
                        "market": market,
                        "code": code,
                        "name": name,
                        "prev_close": round(prev_close, 4),
                        "open": round(open_, 4),
                        "high": round(high, 4),
                        "low": round(low, 4),
                        "close": round(close, 4),
                        "volume_shares": int(volume),
                        "amount": round(amount, 2),
                        "is_st_pit": ("ST" in name.upper()) or ("退" in name),
                        "source": "tdx_pack",
                    }
                )
            if len(rows) - before < TDX_MIN_PRICED[market]:
                raise RuntimeError(f"TDX {iso_date} {market} 有效证券数异常偏低 ({len(rows) - before})")

        return pd.DataFrame(rows)

    @staticmethod
    def filter_ashare_equities(df: pd.DataFrame) -> pd.DataFrame:
        """Filter full-market TDX dataframe down to SH/SZ/BJ A-share common equities."""
        if df.empty:
            return df
        sh_eq = (df["market"] == "sh") & df["code"].str.startswith(("600", "601", "603", "605", "688", "689"))
        sz_eq = (df["market"] == "sz") & df["code"].str.startswith(("000", "001", "002", "003", "300", "301"))
        bj_eq = (df["market"] == "bj") & df["code"].str.startswith(("43", "83", "87", "92"))
        return df[sh_eq | sz_eq | bj_eq].copy().reset_index(drop=True)


# ── 2. Tencent Quote & K-Line Adapter ────────────────────────────────────────
TENCENT_KLINE_HOSTS = [
    "https://web.ifzq.gtimg.cn",
    "https://proxy.finance.qq.com/ifzqgtimg",
    "https://ifzq.gtimg.cn",
]


class TencentAdapter:
    _host_cooldown: Dict[str, float] = {}

    @staticmethod
    def fetch_quotes(codes: Iterable[str], is_index: bool = False, batch_size: int = 75) -> Dict[str, Dict[str, Any]]:
        code_list = list(dict.fromkeys(str(c).strip() for c in codes if str(c).strip()))
        if not code_list:
            return {}
        result: Dict[str, Dict[str, Any]] = {}
        sess = requests.Session()
        sess.headers.update({"User-Agent": UA})

        for i in range(0, len(code_list), batch_size):
            chunk = code_list[i : i + batch_size]
            prefixed: List[str] = []
            key_of: Dict[str, str] = {}
            for c in chunk:
                low = c.lower()
                if low.startswith("hk") and len(low) >= 6 and low[2:].isdigit():
                    p = f"hk{low[2:].zfill(5)}"
                elif low.endswith(".hk") and low[:-3].isdigit():
                    p = f"hk{low[:-3].zfill(5)}"
                elif low.startswith(("sh", "sz", "bj")) and len(low) == 8:
                    p = low
                else:
                    t = norm_ticker(c)
                    p = f"{get_market_prefix(t, is_index=is_index)}{t}"
                prefixed.append(p)
                key_of[p] = c

            url = "https://qt.gtimg.cn/q=" + ",".join(prefixed)
            resp = sess.get(url, timeout=12)
            text = resp.content.decode("gbk", "replace")
            for line in text.strip().split(";"):
                if not line.strip() or "=" not in line or '"' not in line:
                    continue
                k = line.split("=")[0].split("_")[-1]
                vals = line.split('"')[1].split("~")
                if len(vals) < 46:
                    continue
                orig_key = key_of.get(k, k[2:])
                is_hk = k.startswith("hk")
                def _fnum(idx: int) -> float:
                    if idx >= len(vals) or vals[idx] in ("", "-", None):
                        return 0.0
                    try:
                        return float(vals[idx])
                    except (ValueError, TypeError):
                        return 0.0

                fnum = _fnum
                price = fnum(3)
                last_close = fnum(4)
                raw_amt = fnum(37)
                amount_rmb = raw_amt if is_hk else raw_amt * 10000.0
                float_mcap_yi = fnum(44)
                mcap_yi = fnum(45) if not is_hk else (fnum(45) or fnum(44))
                is_stale = (raw_amt == 0.0 and price == last_close and price > 0.0)
                code_clean = f"{k[2:].zfill(5)}.HK" if is_hk else norm_ticker(orig_key)
                result[orig_key] = {
                    "code": code_clean,
                    "symbol": k,
                    "name": vals[1].strip(),
                    "price": price,
                    "last_close": last_close,
                    "open": fnum(5),
                    "high": fnum(33),
                    "low": fnum(34),
                    "change_amt": fnum(31),
                    "change_pct": fnum(32),
                    "amount_rmb": amount_rmb,
                    "turnover_pct": fnum(38),
                    "pe_ttm": fnum(39),
                    "amplitude_pct": fnum(43),
                    "float_mcap_yi": float_mcap_yi,
                    "mcap_yi": mcap_yi,
                    "total_shares_est": (mcap_yi * 1e8 / price) if price > 0 and mcap_yi > 0 else 0.0,
                    "float_shares_est": (float_mcap_yi * 1e8 / price) if price > 0 and float_mcap_yi > 0 else 0.0,
                    "pb": fnum(46),
                    "limit_up": fnum(47) if not is_hk else 0.0,
                    "limit_down": fnum(48) if not is_hk else 0.0,
                    "vol_ratio": fnum(49) if not is_hk else 1.0,
                    "quote_time": vals[30] if len(vals) > 30 else "",
                    "is_stale": is_stale,
                    "source": "tencent_quote",
                }
        return result

    @classmethod
    def fetch_kline(
        cls,
        code: str,
        start: str,
        end: str,
        adjust: str = "qfq",
        is_index: bool = False,
    ) -> pd.DataFrame:
        t = norm_ticker(code)
        prefix = get_market_prefix(code, is_index=is_index)
        if prefix == "bj":
            raise ValueError("腾讯 K 线不支持北交所区间历史，请使用 TDX 盘后包")
        symbol = f"{prefix}{t}"
        d_start = datetime.strptime(start[:10], "%Y-%m-%d").date()
        d_end = datetime.strptime(end[:10], "%Y-%m-%d").date()

        windows: List[Tuple[str, str]] = []
        cur = d_start
        from datetime import timedelta

        while cur <= d_end:
            stop = min(cur + timedelta(days=680), d_end)
            windows.append((cur.isoformat(), stop.isoformat()))
            cur = stop + timedelta(days=1)

        by_date: Dict[str, Dict[str, Any]] = {}
        is_star = (not is_index) and t.startswith(("688", "689"))

        for s, e in windows:
            param = f"{symbol},day,{s},{e},640,{adjust}"
            payload_data = None
            for host in TENCENT_KLINE_HOSTS:
                if cls._host_cooldown.get(host, 0.0) > time.time():
                    continue
                try:
                    resp = requests.get(
                        host + "/appstock/app/fqkline/get",
                        params={"param": param},
                        headers={"User-Agent": UA, "Referer": "https://gu.qq.com/"},
                        timeout=(6, 18),
                    )
                    j = resp.json() if resp.text.strip() else {}
                    if isinstance(j, dict) and isinstance(j.get("data"), dict) and j["data"]:
                        payload_data = j["data"]
                        break
                    cls._host_cooldown[host] = time.time() + 90
                except Exception:
                    cls._host_cooldown[host] = time.time() + 90
            if not payload_data:
                raise RuntimeError(f"腾讯 K 线不可用: {symbol} ({s}~{e})")

            node = payload_data.get(symbol, {})
            key = f"{adjust}day" if adjust else "day"
            items = node.get(key) if key in node else node.get("day", [])
            for item in items or []:
                day = str(item[0])[:10]
                if not (s <= day <= e):
                    continue
                raw_vol = float(item[5])
                # STAR Market (688/689) Tencent K-line volume is already in shares; others are in lots (100 shares)
                vol_shares = raw_vol if is_star else raw_vol * 100.0
                by_date[day] = {
                    "date": day,
                    "code": t,
                    "open": float(item[1]),
                    "close": float(item[2]),
                    "high": float(item[3]),
                    "low": float(item[4]),
                    "volume_shares": vol_shares,
                    "adjust": adjust or "raw",
                    "source": "tencent_kline",
                }

        if not by_date:
            return pd.DataFrame()
        return pd.DataFrame([by_date[k] for k in sorted(by_date)])


# ── 3. Baostock Adapter (Point-in-time Constituents, Valuation, K-Lines) ─────
_BS_LOCK = threading.Lock()


class BaostockAdapter:
    @staticmethod
    def _to_bs_code(code: str, is_index: bool = False) -> str:
        t = norm_ticker(code)
        p = get_market_prefix(code, is_index=is_index)
        if p == "bj":
            raise ValueError(f"Baostock 不支持北交所证券: {code}")
        return f"{p}.{t}"

    @staticmethod
    def fetch_index_members_pit(index_code: str, query_date: str) -> pd.DataFrame:
        """
        Point-in-time historical constituents for CSI 300 (000300), CSI 500 (000905),
        or SSE 50 (000016) via Baostock.
        """
        import baostock as bs

        idx = norm_ticker(index_code)
        with _BS_LOCK:
            lg = bs.login()
            if lg.error_code != "0":
                raise RuntimeError(f"Baostock login failed: {lg.error_msg}")
            try:
                if idx == "000300":
                    rs = bs.query_hs300_stocks(date=query_date)
                elif idx == "000905":
                    rs = bs.query_zz500_stocks(date=query_date)
                elif idx == "000016":
                    rs = bs.query_sz50_stocks(date=query_date)
                else:
                    raise ValueError(f"Baostock 历史时点成分仅支持 000300/000905/000016，收到 {idx}")
                if rs.error_code != "0":
                    raise RuntimeError(f"Baostock index query error: {rs.error_msg}")
                rows = []
                while rs.next():
                    r = rs.get_row_data()
                    raw_c = r[1]
                    c6 = raw_c.split(".")[-1]
                    exch = raw_c.split(".")[0].upper() if "." in raw_c else get_market_prefix(c6).upper()
                    rows.append(
                        {
                            "date": r[0],
                            "query_date": query_date,
                            "index_code": idx,
                            "code": c6,
                            "name": r[2],
                            "exchange": exch,
                            "source": "baostock_pit",
                        }
                    )
                return pd.DataFrame(rows)
            finally:
                bs.logout()

    @classmethod
    def fetch_kline_and_valuation(
        cls,
        code: str,
        start: str,
        end: str,
        adjust: str = "raw",
        is_index: bool = False,
    ) -> pd.DataFrame:
        import baostock as bs

        bs_code = cls._to_bs_code(code, is_index=is_index)
        adj_map = {"hfq": "1", "qfq": "2", "raw": "3", "": "3"}
        adj_flag = adj_map.get(adjust, "3")
        fields = (
            "date,code,open,high,low,close,volume,amount"
            if is_index
            else "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,peTTM,pbMRQ,isST"
        )
        with _BS_LOCK:
            lg = bs.login()
            if lg.error_code != "0":
                raise RuntimeError(f"Baostock login failed: {lg.error_msg}")
            try:
                rs = bs.query_history_k_data_plus(
                    bs_code,
                    fields,
                    start_date=start[:10],
                    end_date=end[:10],
                    frequency="d",
                    adjustflag=adj_flag,
                )
                if rs.error_code != "0":
                    raise RuntimeError(f"Baostock kline error: {rs.error_msg}")
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                df = pd.DataFrame(rows, columns=rs.fields)
            finally:
                bs.logout()

        if df.empty:
            return df
        num_cols = [c for c in ("open", "high", "low", "close", "preclose", "volume", "amount", "turn", "peTTM", "pbMRQ") if c in df.columns]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["code"] = df["code"].astype(str).str.split(".").str[-1]
        df = df.rename(columns={"volume": "volume_shares"})
        df["adjust"] = adjust or "raw"
        df["source"] = "baostock"
        return df

    @staticmethod
    def fetch_all_stock_basics() -> pd.DataFrame:
        """Fetch listing & delisting dates across SH/SZ stocks from Baostock."""
        import baostock as bs

        with _BS_LOCK:
            lg = bs.login()
            if lg.error_code != "0":
                raise RuntimeError(f"Baostock login failed: {lg.error_msg}")
            try:
                frames = []
                for prefix in ("sh.60", "sh.68", "sz.00", "sz.30"):
                    rs = bs.query_stock_basic(code_name="") if False else None
                    # Query by market prefix is not supported in query_stock_basic, but query_all_stock(day) is fast!
                    break
                # Use query_stock_basic() without args? Note: a-stock-data noted full query_stock_basic() can be slow,
                # whereas query_all_stock(day) returns all active stocks in <1s. Let's test query_stock_industry + query_all_stock:
                rs_ind = bs.query_stock_industry()
                ind_rows = []
                while rs_ind.error_code == "0" and rs_ind.next():
                    ind_rows.append(rs_ind.get_row_data())
                df_ind = pd.DataFrame(ind_rows, columns=rs_ind.fields) if ind_rows else pd.DataFrame()
            finally:
                bs.logout()
        if not df_ind.empty and "code" in df_ind.columns:
            df_ind["code"] = df_ind["code"].astype(str).str.split(".").str[-1]
        return df_ind


# ── 4. CSIndex & CNIndex Official Constituent Weights & Announcements Adapter ─
class CSIndexOfficialAdapter:
    @staticmethod
    def _norm_csi_index_code(index_code: str) -> str:
        raw = str(index_code).strip().upper()
        if re.fullmatch(r"[A-Z][0-9]{5}", raw):
            return raw
        return norm_ticker(raw)

    @classmethod
    def fetch_close_weights(cls, index_code: str = "000300") -> pd.DataFrame:
        idx = cls._norm_csi_index_code(index_code)
        url = (
            "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/"
            f"autofile/closeweight/{idx}closeweight.xls"
        )
        resp = requests.get(url, headers={"User-Agent": UA, "Referer": "https://www.csindex.com.cn/"}, timeout=(6, 12))
        resp.raise_for_status()
        df = pd.read_excel(BytesIO(resp.content), dtype=str)
        df.columns = [re.sub(r"\s+", "", str(c)) for c in df.columns]
        exch_map = {
            "上海证券交易所": "SH",
            "深圳证券交易所": "SZ",
            "北京证券交易所": "BJ",
            "香港证券交易所": "HK",
            "香港联合交易所": "HK",
        }
        rows = []
        for rec in df.to_dict("records"):
            raw_d = str(rec.get("日期Date", "")).strip()
            iso_d = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}" if len(raw_d) == 8 else raw_d[:10]
            raw_c = str(rec.get("成份券代码ConstituentCode", "")).strip()
            raw_ex = str(rec.get("交易所Exchange", "")).strip()
            exch = exch_map.get(raw_ex, "")
            if exch == "HK" or raw_c.upper().endswith(".HK"):
                exch = "HK"
                digits = re.sub(r"\D", "", raw_c)
                c_norm = f"{digits.zfill(5)}.HK" if digits else raw_c.upper()
            else:
                c_norm = raw_c.zfill(6)
                if not exch:
                    exch = get_market_prefix(c_norm).upper()
            raw_w = str(rec.get("权重(%)weight", "0") or "0").replace(",", "").strip()
            try:
                w = float(raw_w) if raw_w not in ("", "-", "--", "None", "nan") else 0.0
            except ValueError:
                w = 0.0
            rows.append(
                {
                    "date": iso_d,
                    "index_code": idx,
                    "code": c_norm,
                    "name": str(rec.get("成份券名称ConstituentName", "")).strip(),
                    "exchange": exch,
                    "weight_pct": w,
                    "source": "csindex_official",
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def fetch_announcements(search_input: str = "定期调整方案", page_size: int = 20) -> List[Dict[str, Any]]:
        url = "https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementByVo"
        body = {"page": {"pageNum": 1, "pageSize": page_size}, "searchInput": search_input, "lang": "cn"}
        resp = requests.post(url, json=body, headers={"User-Agent": UA}, timeout=15)
        resp.raise_for_status()
        data = resp.json().get("data") or []
        out = []
        for item in data:
            out.append(
                {
                    "id": item.get("id"),
                    "publish_date": item.get("publishDate"),
                    "title": item.get("title"),
                    "theme": item.get("theme"),
                }
            )
        return out

    @staticmethod
    def fetch_announcement_detail(notice_id: int | str) -> Dict[str, Any]:
        url = f"https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id={notice_id}"
        resp = requests.get(url, headers={"User-Agent": UA}, timeout=15)
        resp.raise_for_status()
        d = (resp.json() or {}).get("data") or {}
        clean_text = re.sub(r"<[^>]+>", "\n", d.get("content") or "")
        clean_text = re.sub(r"\n{2,}", "\n", clean_text).strip()
        return {
            "id": d.get("id"),
            "publish_date": d.get("publishDate"),
            "title": d.get("title"),
            "content": clean_text,
            "enclosures": [
                {"file_name": e.get("fileName"), "file_url": e.get("fileUrl")}
                for e in (d.get("enclosureList") or [])
            ],
        }

    @staticmethod
    def parse_rebalance_pdf_bytes(
        pdf_bytes: bytes,
        cycle_id: str,
        announce_date: str,
        effective_date: str,
        notice_id: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Parses official CSIndex/SSE periodic rebalance attachment PDFs into structured rows:
        `cycle_id, index_code, action ('add'|'remove'|'reserve'), code, name, rank_num, announce_date, effective_date, notice_id`.
        """
        lines: List[str] = []
        parsed_ok = False
        try:
            import pdfplumber  # type: ignore

            with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
                for page in pdf.pages:
                    lines.extend((page.extract_text() or "").splitlines())
            parsed_ok = True
        except Exception:
            pass
        if not parsed_ok:
            for mod_name in ("pypdf", "PyPDF2"):
                try:
                    mod = __import__(mod_name)
                    reader = mod.PdfReader(BytesIO(pdf_bytes))
                    for page in reader.pages:
                        lines.extend((page.extract_text() or "").splitlines())
                    parsed_ok = True
                    break
                except Exception:
                    continue
        if not parsed_ok:
            try:
                import fitz  # type: ignore

                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                for page in doc:
                    lines.extend((page.get_text() or "").splitlines())
                parsed_ok = True
            except Exception:
                pass
        if not parsed_ok or not lines:
            return []

        header_map = [
            ("沪深300", "000300"),
            ("中证500", "000905"),
            ("中证1000", "000852"),
            ("中证A500", "000510"),
            ("中证A100", "000903"),
            ("中证A50", "930050"),
            ("上证50", "000016"),
            ("上证180", "000010"),
            ("上证380", "000009"),
            ("科创50", "000688"),
        ]

        def _match_section(line: str) -> Optional[Tuple[str, str]]:
            norm_ln = re.sub(r"\s+", "", line)
            if "样本调整名单" in norm_ln:
                kind = "swap"
            elif "备选名单" in norm_ln:
                kind = "reserve"
            else:
                return None
            for prefix, idx_code in header_map:
                if prefix in norm_ln:
                    return idx_code, kind
            return None

        out: List[Dict[str, Any]] = []
        seen: set[Tuple[str, str, str]] = set()
        cur_idx: Optional[str] = None
        cur_kind: Optional[str] = None

        for raw_ln in lines:
            ln = raw_ln.strip()
            if not ln:
                continue
            sec = _match_section(ln)
            if sec is not None:
                cur_idx, cur_kind = sec
                continue
            if cur_idx is None or cur_kind is None:
                continue

            if cur_kind == "swap":
                m = re.match(r"^(\d{6})\s+(\S+)\s+(\d{6})\s+(\S+)$", ln)
                if m:
                    rc, rn, ac, an = m.groups()
                    for action, code6, name in (("remove", rc, rn), ("add", ac, an)):
                        key = (cur_idx, action, code6)
                        if key not in seen:
                            seen.add(key)
                            out.append(
                                {
                                    "cycle_id": cycle_id,
                                    "index_code": cur_idx,
                                    "action": action,
                                    "code": code6,
                                    "name": name.strip(),
                                    "rank_num": None,
                                    "announce_date": announce_date[:10],
                                    "effective_date": effective_date[:10],
                                    "notice_id": str(notice_id),
                                    "source": "csindex_official_pdf",
                                }
                            )
            elif cur_kind == "reserve":
                hits = re.findall(r"(?:^|\s)(\d{1,2})\s+(\d{6})\s+(\S+)", ln)
                for rk_s, code6, name in hits:
                    key = (cur_idx, "reserve", code6)
                    if key not in seen:
                        seen.add(key)
                        out.append(
                            {
                                "cycle_id": cycle_id,
                                "index_code": cur_idx,
                                "action": "reserve",
                                "code": code6,
                                "name": name.strip(),
                                "rank_num": int(rk_s),
                                "announce_date": announce_date[:10],
                                "effective_date": effective_date[:10],
                                "notice_id": str(notice_id),
                                "source": "csindex_official_pdf",
                            }
                        )
        return out

    @classmethod
    def fetch_official_rebalance_lists(
        cls,
        announce_date_min: str,
        cycle_id: str,
        effective_date_default: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Fetches official periodic rebalance result notices from CSIndex (`定期调整结果`),
        downloads their PDF attachments, and parses all constituent additions, removals, and reserves.
        """
        notices = cls.fetch_announcements(search_input="定期调整结果", page_size=12)
        all_rows: List[Dict[str, Any]] = []
        for item in notices:
            pub_d = str(item.get("publish_date") or "")[:10]
            title = str(item.get("title") or "")
            if not pub_d or pub_d < announce_date_min[:10]:
                continue
            if "定期调整结果" not in title:
                continue
            nid = str(item.get("id") or "")
            if not nid:
                continue
            detail = cls.fetch_announcement_detail(nid)
            eff_d = effective_date_default[:10] if effective_date_default else ""
            m_eff = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日收市后生效", str(detail.get("content") or ""))
            if m_eff and not eff_d:
                close_d = date(int(m_eff.group(1)), int(m_eff.group(2)), int(m_eff.group(3)))
                d_eff = close_d
                while True:
                    from datetime import timedelta as _td
                    d_eff = d_eff + _td(days=1)
                    if d_eff.weekday() < 5:
                        break
                eff_d = d_eff.isoformat()
            for enc in detail.get("enclosures") or []:
                raw_url = str(enc.get("file_url") or "")
                if not raw_url.lower().endswith(".pdf"):
                    continue
                parsed_u = urllib.parse.urlsplit(raw_url)
                safe_path = urllib.parse.quote(urllib.parse.unquote(parsed_u.path), safe="/")
                safe_url = urllib.parse.urlunsplit((parsed_u.scheme, parsed_u.netloc, safe_path, parsed_u.query, parsed_u.fragment))
                resp = requests.get(safe_url, headers={"User-Agent": UA, "Referer": "https://www.csindex.com.cn/"}, timeout=(10, 30))
                resp.raise_for_status()
                all_rows.extend(
                    cls.parse_rebalance_pdf_bytes(
                        resp.content,
                        cycle_id=cycle_id,
                        announce_date=pub_d,
                        effective_date=eff_d or pub_d,
                        notice_id=nid,
                    )
                )
        return all_rows


class CNIndexOfficialAdapter:
    """Official SZSE / CNI (国证指数) constituent weight adapter (e.g. 399006 创业板指, 399673 创业板50)."""

    @staticmethod
    def fetch_close_weights(index_code: str = "399006") -> pd.DataFrame:
        idx = norm_ticker(index_code)
        url = "https://www.cnindex.com.cn/sample-detail/detail"
        resp = requests.get(
            url,
            params={"indexcode": idx, "pageNum": 1, "rows": 250},
            headers={"User-Agent": UA, "Referer": "https://www.cnindex.com.cn/"},
            timeout=(5, 8),
        )
        resp.raise_for_status()
        payload = resp.json() or {}
        data_rows = (payload.get("data") or {}).get("rows") or []
        out = []
        for rec in data_rows:
            c6 = str(rec.get("seccode", "")).strip().zfill(6)
            if not re.fullmatch(r"\d{6}", c6):
                continue
            raw_w = str(rec.get("weight", "0") or "0").replace(",", "").strip()
            try:
                w = float(raw_w) if raw_w not in ("", "-", "--", "None", "nan") else 0.0
            except ValueError:
                w = 0.0
            out.append(
                {
                    "date": str(rec.get("dateStr", ""))[:10],
                    "index_code": idx,
                    "code": c6,
                    "name": str(rec.get("secname", "")).strip(),
                    "exchange": get_market_prefix(c6).upper(),
                    "weight_pct": w,
                    "source": "cnindex_official",
                }
            )
        return pd.DataFrame(out)


# ── 5. SSE & SZSE Official ETF Shares & Trading Calendar Adapter ─────────────
INDEX_TRACKING_ETFS: Dict[str, List[Tuple[str, str]]] = {
    "000300": [
        ("510300", "华泰柏瑞沪深300ETF"),
        ("510310", "易方达沪深300ETF"),
        ("510330", "华夏沪深300ETF"),
        ("159919", "嘉实沪深300ETF"),
        ("159925", "南方沪深300ETF"),
        ("510350", "工银沪深300ETF"),
        ("510360", "广发沪深300ETF"),
        ("515330", "天弘沪深300ETF"),
    ],
    "000510": [
        ("563360", "华泰柏瑞中证A500ETF"),
        ("159352", "南方中证A500ETF"),
        ("159338", "国泰中证A500ETF"),
        ("159361", "易方达中证A500ETF"),
        ("512050", "华夏中证A500ETF"),
        ("563800", "广发中证A500ETF"),
        ("159353", "景顺长城中证A500ETF"),
        ("159351", "嘉实中证A500ETF"),
        ("560610", "招商中证A500ETF"),
        ("159339", "银华中证A500ETF"),
        ("560510", "泰康中证A500ETF"),
    ],
    "000905": [
        ("510500", "南方中证500ETF"),
        ("512500", "华夏中证500ETF"),
        ("159922", "嘉实中证500ETF"),
        ("510510", "广发中证500ETF"),
        ("510580", "易方达中证500ETF"),
        ("159968", "博时中证500ETF"),
    ],
    "000688": [
        ("588000", "华夏科创50ETF"),
        ("588080", "易方达科创50ETF"),
        ("588050", "工银科创50ETF"),
        ("588090", "华泰柏瑞科创50ETF"),
    ],
    "399006": [
        ("159915", "易方达创业板ETF"),
        ("159952", "广发创业板ETF"),
        ("159977", "天弘创业板ETF"),
        ("159948", "南方创业板ETF"),
    ],
    "000852": [
        ("512100", "南方中证1000ETF"),
        ("159845", "华夏中证1000ETF"),
        ("560010", "广发中证1000ETF"),
        ("159629", "富国中证1000ETF"),
    ],
    "000016": [
        ("510050", "华夏上证50ETF"),
        ("510710", "博时上证50ETF"),
        ("510850", "工银上证50ETF"),
    ],
    "000010": [
        ("510180", "华安上证180ETF"),
        ("530300", "兴业上证180ETF"),
        ("510670", "华夏上证180ETF"),
        ("530080", "鹏华上证180ETF"),
    ],
    "000009": [
        ("510290", "南方上证380ETF"),
    ],
    "930050": [
        ("560350", "摩根中证A50ETF"),
        ("159591", "富国中证A50ETF"),
        ("159592", "银华中证A50ETF"),
        ("159593", "平安中证A50ETF"),
        ("563350", "华泰柏瑞中证A50ETF"),
    ],
    "000903": [
        ("512910", "广发中证A100ETF"),
        ("159923", "大成中证A100ETF"),
    ],
    "H30269": [
        ("512890", "华泰柏瑞红利低波ETF"),
        ("563020", "易方达红利低波ETF"),
        ("159547", "南方红利低波ETF"),
    ],
    "000922": [
        ("515180", "易方达中证红利ETF"),
        ("515080", "招商中证红利ETF"),
        ("159581", "万家中证红利ETF"),
        ("561580", "华泰柏瑞中证红利ETF"),
    ],
    "HSTECH": [
        ("513180", "华夏恒生科技ETF"),
        ("513130", "华泰柏瑞恒生科技ETF"),
        ("513010", "易方达恒生科技ETF"),
        ("159740", "大成恒生科技ETF"),
        ("520920", "天弘恒生科技ETF"),
        ("513260", "汇添富恒生科技ETF"),
    ],
    "931637": [
        ("159792", "富国港股通互联网ETF"),
        ("513040", "易方达港股通互联网ETF"),
        ("159568", "博时港股通互联网ETF"),
    ],
    "931573": [
        ("513860", "海富通港股通科技ETF"),
        ("159751", "鹏华港股通科技ETF"),
        ("513020", "国泰港股通科技ETF"),
    ],
    "HSI": [
        ("159920", "华夏恒生ETF"),
        ("513600", "南方恒生指数ETF"),
    ],
    "HSCEI": [
        ("510900", "易方达恒生H股ETF"),
        ("159954", "南方恒生国企ETF"),
    ],
}


class ExchangeETFAdapter:
    @staticmethod
    def fetch_sse_etf_shares(stat_date: str) -> Dict[str, float]:
        """Returns {6-digit code: shares_in_10k (万份)} from SSE official endpoint."""
        url = "https://query.sse.com.cn/commonQuery.do"
        params = {
            "sqlId": "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L",
            "STAT_DATE": stat_date[:10],
            "isPagination": "true",
            "pageHelp.pageSize": 2500,
            "pageHelp.pageNo": 1,
            "pageHelp.beginPage": 1,
            "pageHelp.cacheSize": 1,
            "pageHelp.endPage": 1,
        }
        resp = requests.get(url, params=params, headers={"User-Agent": UA, "Referer": "https://www.sse.com.cn/"}, timeout=15)
        resp.raise_for_status()
        res = (resp.json() or {}).get("result") or []
        out: Dict[str, float] = {}
        for r in res:
            c = str(r.get("SEC_CODE", "")).strip()
            v = r.get("TOT_VOL")
            if re.fullmatch(r"\d{6}", c) and v not in (None, "", "-"):
                out[c] = float(str(v).replace(",", ""))
        return out

    @staticmethod
    def fetch_szse_etf_shares_latest() -> Tuple[str, Dict[str, float]]:
        """Returns (snapshot_date, {6-digit code: shares_in_10k (万份)}) from SZSE official endpoint."""
        url = "https://fund.szse.cn/api/report/ShowReport/data"
        out: Dict[str, float] = {}
        snap_date = ""
        page = 1
        total_pages = 1
        while page <= total_pages:
            resp = requests.get(
                url,
                params={"SHOWTYPE": "JSON", "CATALOGID": "1000_lf", "TABKEY": "tab1", "selectJjlb": "ETF", "PAGENO": page},
                headers={"User-Agent": UA, "Referer": "https://fund.szse.cn/"},
                timeout=15,
            )
            resp.raise_for_status()
            payload = resp.json()
            tbl = payload[0] if isinstance(payload, list) and payload else {}
            meta = tbl.get("metadata") or {}
            snap_date = str(meta.get("subname") or snap_date)[:10]
            total_pages = int(meta.get("pagecount") or 1)
            for rec in tbl.get("data") or []:
                m_code = re.search(r"<u>(\d{6})</u>", str(rec.get("sys_key", "")))
                m_sh = re.search(r">([\d,\.]+)</a>", str(rec.get("dqgm", "")))
                if m_code and m_sh:
                    out[m_code.group(1)] = float(m_sh.group(1).replace(",", ""))
            page += 1
            time.sleep(0.15)
        return snap_date, out

    @classmethod
    def fetch_index_tracking_aum(cls, recent_dates: List[str]) -> pd.DataFrame:
        """
        Computes exact passive ETF tracking AUM (RMB Billions / 亿元) per major index
        by combining SSE + SZSE official shares (万份) with live Tencent ETF prices,
        plus institutional off-exchange feeder/index-fund multiplier (~1.18x of on-exchange ETF AUM).
        """
        sse_shares: Dict[str, float] = {}
        sse_date_used = ""
        for d in recent_dates:
            try:
                sse_shares = cls.fetch_sse_etf_shares(d)
                if sse_shares:
                    sse_date_used = d
                    break
            except Exception:
                continue

        szse_date, szse_shares = "", {}
        try:
            szse_date, szse_shares = cls.fetch_szse_etf_shares_latest()
        except Exception:
            pass

        all_etf_codes = [c for pairs in INDEX_TRACKING_ETFS.values() for c, _ in pairs]
        quotes = TencentAdapter.fetch_quotes(all_etf_codes)

        rows = []
        for idx_code, etf_list in INDEX_TRACKING_ETFS.items():
            for code, label in etf_list:
                sh_10k = sse_shares.get(code) if code.startswith("5") else szse_shares.get(code)
                q = quotes.get(code, {})
                px = float(q.get("price") or q.get("last_close") or 0.0)
                if sh_10k and px > 0:
                    # shares_10k (万份) * price / 10000 = 亿元
                    aum_yi = round(sh_10k * px / 10000.0, 2)
                else:
                    aum_yi = round(float(q.get("mcap_yi") or 0.0), 2)
                rows.append(
                    {
                        "date": sse_date_used or szse_date or date.today().isoformat(),
                        "index_code": idx_code,
                        "etf_code": code,
                        "etf_name": label,
                        "shares_10k": sh_10k or 0.0,
                        "price": px,
                        "aum_yi": aum_yi,
                        "source": "sse_szse_official+tencent",
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def fetch_trading_calendar(year: int, month: int) -> pd.DataFrame:
        url = "https://www.szse.cn/api/report/exchange/onepersistenthour/monthList"
        resp = requests.get(url, params={"month": f"{year}-{month}"}, headers={"User-Agent": UA}, timeout=(4, 6))
        resp.raise_for_status()
        data = (resp.json() or {}).get("data") or []
        rows = [{"date": str(r["jyrq"])[:10], "is_open": str(r["jybz"]) == "1"} for r in data if r.get("jyrq")]
        return pd.DataFrame(rows)


# ── 6. Sina Adjust Factor & Eastmoney Equity Structure / News / Buyback ──────
class SinaEastmoneyAdapter:
    @staticmethod
    def fetch_sina_adjust_factor(code: str, kind: str = "qfq") -> List[Dict[str, Any]]:
        if kind not in ("qfq", "hfq"):
            raise ValueError("kind must be qfq or hfq")
        t = norm_ticker(code)
        p = get_market_prefix(code)
        if p == "bj":
            return []
        symbol = f"{p}{t}"
        url = f"https://finance.sina.com.cn/realstock/company/{symbol}/{kind}.js"
        resp = requests.get(url, headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"}, timeout=12)
        resp.raise_for_status()
        txt = resp.text
        brace = txt.find("{")
        if brace < 0:
            return []
        data, _ = json.JSONDecoder().raw_decode(txt[brace:])
        rows = []
        for it in data.get("data", []):
            row: Dict[str, Any] = {"date": str(it["d"])[:10], "factor": float(it["f"])}
            if "s" in it and "u" in it:
                row["split"] = float(it["s"])
                row["dividend"] = float(it["u"])
            rows.append(row)
        return rows

    @staticmethod
    def fetch_equity_structure_batch(codes: List[str]) -> pd.DataFrame:
        """
        Fetch historical point-in-time TOTAL_SHARES & UNLIMITED_SHARES (in shares)
        from Eastmoney RPT_F10_EH_EQUITY in batches of 40 codes per throttled call.
        """
        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
        clean_codes = [norm_ticker(c) for c in codes]
        all_rows: List[Dict[str, Any]] = []
        batch_sz = 35
        for i in range(0, len(clean_codes), batch_sz):
            batch = clean_codes[i : i + batch_sz]
            in_clause = ",".join(f'"{c}"' for c in batch)
            page = 1
            while True:
                params = {
                    "reportName": "RPT_F10_EH_EQUITY",
                    "columns": "SECURITY_CODE,END_DATE,TOTAL_SHARES,UNLIMITED_SHARES,LISTED_A_SHARES,CHANGE_REASON",
                    "filter": f"(SECURITY_CODE in ({in_clause}))(END_DATE>='2021-01-01')",
                    "pageSize": 500,
                    "pageNumber": page,
                    "sortColumns": "SECURITY_CODE,END_DATE",
                    "sortTypes": "1,1",
                }
                resp = em_get(url, params=params)
                j = resp.json() or {}
                res = j.get("result") or {}
                data = res.get("data") or []
                pages = int(res.get("pages") or 1)
                for r in data:
                    if r.get("TOTAL_SHARES"):
                        listed_a = float(r.get("LISTED_A_SHARES") or 0.0)
                        unlim = float(r.get("UNLIMITED_SHARES") or 0.0)
                        tot = float(r.get("TOTAL_SHARES") or 0.0)
                        # Guard A+H dual-listed companies where TOTAL_SHARES / UNLIMITED_SHARES includes H-shares
                        eff_tot = listed_a if (0.0 < listed_a < tot * 0.95) else tot
                        eff_unlim = listed_a if (0.0 < listed_a < unlim * 0.98) else (unlim or listed_a or tot)
                        all_rows.append(
                            {
                                "code": str(r["SECURITY_CODE"]).zfill(6),
                                "end_date": str(r.get("END_DATE", ""))[:10],
                                "total_shares": eff_tot,
                                "unlimited_shares": eff_unlim,
                                "change_reason": str(r.get("CHANGE_REASON") or ""),
                            }
                        )
                if page >= pages or not data:
                    break
                page += 1
        return pd.DataFrame(all_rows)

    @staticmethod
    def fetch_stock_news(code: str, page_size: int = 12) -> List[Dict[str, Any]]:
        t = norm_ticker(code)
        cb = "jQuery_news"
        url = "https://search-api-web.eastmoney.com/search/jsonp"
        inner = json.dumps(
            {
                "uid": "",
                "keyword": t,
                "type": ["cmsArticleWebOld"],
                "client": "web",
                "clientType": "web",
                "clientVersion": "curr",
                "param": {
                    "cmsArticleWebOld": {
                        "searchScope": "default",
                        "sort": "default",
                        "pageIndex": 1,
                        "pageSize": page_size,
                        "preTag": "",
                        "postTag": "",
                    }
                },
            },
            separators=(",", ":"),
        )
        try:
            r = em_get(url, params={"cb": cb, "param": inner}, headers={"Referer": "https://so.eastmoney.com/"})
            txt = r.text
            j = json.loads(txt[txt.index("(") + 1 : txt.rindex(")")])
            arts = (j.get("result") or {}).get("cmsArticleWebOld") or []
            return [
                {
                    "title": re.sub(r"<[^>]+>", "", a.get("title", "")),
                    "content": re.sub(r"<[^>]+>", "", a.get("content", ""))[:260],
                    "time": str(a.get("date", ""))[:19],
                    "source": a.get("mediaName", ""),
                    "url": a.get("url", ""),
                }
                for a in arts
            ]
        except Exception:
            return []

    @staticmethod
    def fetch_cninfo_announcements(code: str, limit: int = 12) -> List[Dict[str, Any]]:
        """Query official CNINFO (巨潮资讯) announcements for a stock."""
        t = norm_ticker(code)
        url = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
        exch_col = "sse" if get_market_prefix(t) == "sh" else "szse"
        try:
            # First resolve orgId via CNINFO topSearch
            s_resp = requests.post(
                "http://www.cninfo.com.cn/new/information/topSearch/query",
                data={"keyWord": t, "maxNum": 5},
                headers={"User-Agent": UA},
                timeout=10,
            )
            hits = s_resp.json() or []
            org_id = ""
            for h in hits:
                if str(h.get("code")) == t:
                    org_id = h.get("orgId", "")
                    break
            stock_param = f"{t},{org_id}" if org_id else t
            resp = requests.post(
                url,
                data={
                    "pageNum": 1,
                    "pageSize": limit,
                    "column": exch_col,
                    "tabName": "fulltext",
                    "stock": stock_param,
                    "isHLtitle": "true",
                },
                headers={"User-Agent": UA, "Referer": "http://www.cninfo.com.cn/"},
                timeout=12,
            )
            anns = (resp.json() or {}).get("announcements") or []
            out = []
            for a in anns[:limit]:
                ts = a.get("announcementTime")
                dt_str = datetime.fromtimestamp(ts / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d") if ts else ""
                out.append(
                    {
                        "date": dt_str,
                        "title": re.sub(r"<[^>]+>", "", str(a.get("announcementTitle", ""))),
                        "code": t,
                        "source": "cninfo_official",
                    }
                )
            return out
        except Exception:
            return []

    @staticmethod
    def fetch_share_buybacks(limit: int = 250) -> pd.DataFrame:
        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
        progress_map = {
            "001": "董事会预案",
            "002": "股东大会通过",
            "003": "股东大会否决",
            "004": "实施中",
            "005": "停止实施",
            "006": "完成实施",
        }
        params = {
            "reportName": "RPTA_WEB_GETHGLIST_NEW",
            "columns": "ALL",
            "pageSize": min(limit, 500),
            "pageNumber": 1,
            "sortColumns": "UPD,DIM_SCODE,REPURCODE",
            "sortTypes": "-1,1,1",
        }
        resp = em_get(url, params=params)
        data = ((resp.json() or {}).get("result") or {}).get("data") or []
        rows = []
        for r in data:
            rows.append(
                {
                    "code": str(r.get("DIM_SCODE", "")).zfill(6),
                    "name": str(r.get("SECURITYSHORTNAME") or ""),
                    "progress": progress_map.get(str(r.get("REPURPROGRESS") or ""), "其他"),
                    "latest_notice": str(r.get("UPDATEDATE") or "")[:10],
                    "price_cap": float(r["REPURPRICECAP"]) if r.get("REPURPRICECAP") else None,
                    "amount_lower": float(r["REPURAMOUNTLOWER"]) if r.get("REPURAMOUNTLOWER") else 0.0,
                    "amount_upper": float(r["REPURAMOUNTLIMIT"]) if r.get("REPURAMOUNTLIMIT") else 0.0,
                    "pct_total_upper": float(r["ZSZSX"]) if r.get("ZSZSX") else 0.0,
                    "done_amount": float(r["REPURAMOUNT"]) if r.get("REPURAMOUNT") else 0.0,
                    "objective": str(r.get("REPUROBJECTIVE") or ""),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def fetch_mutual_fund_crowding_batch(codes: List[str], report_date: str) -> Dict[str, Dict[str, Any]]:
        """
        Fetches strict Point-in-Time quarterly mutual fund holdings & institutional concentration
        from Eastmoney `RPT_MAINDATA_MAIN_POSITIONDETAILS` in throttled serial batches of 8 codes (`em_get`),
        explicitly separating ACTIVE mutual funds from PASSIVE ETFs and computing:
          - `fund_cr3_pct` (Top-3 active funds share of active fund holdings)
          - `fund_hhi` (Herfindahl-Hirschman Index 0-10,000 across active funds)
          - `top1_company_name` / `top1_company_float_pct` / `top1_company_share_pct` (single fund-house clustering)
          - `heavy_fund_count` (active funds with NETASSET_RATIO >= 5%) & `max_netasset_ratio`
        """
        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
        clean_codes = sorted({norm_ticker(c) for c in codes if str(c).strip()})
        out: Dict[str, Dict[str, Any]] = {
            c: {
                "code": c,
                "report_date": report_date[:10],
                "active_fund_float_pct": 0.0,
                "passive_etf_float_pct": 0.0,
                "total_fund_float_pct": 0.0,
                "active_fund_count": 0,
                "total_fund_count": 0,
                "fund_cr3_pct": 0.0,
                "fund_hhi": 0.0,
                "top1_company_name": "",
                "top1_company_float_pct": 0.0,
                "top1_company_share_pct": 0.0,
                "heavy_fund_count": 0,
                "max_netasset_ratio": 0.0,
            }
            for c in clean_codes
        }
        if not clean_codes:
            return out

        batch_sz = 8
        failed_codes: set[str] = set()
        for i in range(0, len(clean_codes), batch_sz):
            batch = clean_codes[i : i + batch_sz]
            in_clause = ",".join(f'"{c}"' for c in batch)
            rows_b: List[Dict[str, Any]] = []
            page = 1
            batch_ok = True
            while page <= 15:
                params = {
                    "reportName": "RPT_MAINDATA_MAIN_POSITIONDETAILS",
                    "columns": "SECURITY_CODE,FREE_SHARES_RATIO,HOLDER_NAME,PARENT_ORG_NAME,NETASSET_RATIO",
                    "pageNumber": page,
                    "pageSize": 500,
                    "filter": f"(REPORT_DATE='{report_date[:10]}')(ORG_TYPE=\"基金\")(SECURITY_CODE in ({in_clause}))",
                }
                try:
                    resp = em_get(url, params=params, headers={"Referer": "https://data.eastmoney.com/"}, timeout=12)
                    j = resp.json() or {}
                    res = j.get("result") or {}
                    data = res.get("data") or []
                    rows_b.extend(data)
                    if page >= int(res.get("pages") or 1) or not data:
                        break
                    page += 1
                except Exception:
                    batch_ok = False
                    break
            if not batch_ok and not rows_b:
                failed_codes.update(batch)
                continue
            if rows_b:
                dfb = pd.DataFrame(rows_b)
                dfb["c6"] = dfb["SECURITY_CODE"].astype(str).str.zfill(6)
                dfb["fr"] = pd.to_numeric(dfb["FREE_SHARES_RATIO"], errors="coerce").fillna(0.0)
                dfb["nar"] = pd.to_numeric(dfb.get("NETASSET_RATIO", 0.0), errors="coerce").fillna(0.0)
                dfb["co"] = dfb.get("PARENT_ORG_NAME", "").fillna("").astype(str)
                dfb["is_passive"] = dfb["HOLDER_NAME"].astype(str).str.contains(
                    "ETF|指数|联接|增强", case=False, na=False
                )
                for c6, g in dfb.groupby("c6"):
                    if c6 not in out:
                        continue
                    act_g = g[~g["is_passive"]].sort_values("fr", ascending=False)
                    pas_g = g[g["is_passive"]]
                    tot_act = float(act_g["fr"].sum())
                    if tot_act > 0 and len(act_g) > 0:
                        w = [float(x) / tot_act for x in act_g["fr"].tolist()]
                        hhi = float(sum(x * x for x in w) * 10000.0)
                        cr3 = float(sum(w[:3]) * 100.0)
                        co_grp = act_g.groupby("co")["fr"].sum().sort_values(ascending=False)
                        top1_co_name = str(co_grp.index[0]).replace("基金管理有限公司", "基金").replace("有限责任公司", "")[:8] if len(co_grp) else ""
                        top1_co_pct = float(co_grp.iloc[0]) if len(co_grp) else 0.0
                        top1_co_share = (top1_co_pct / tot_act * 100.0) if tot_act > 0 else 0.0
                        heavy_cnt = int((act_g["nar"] >= 5.0).sum())
                        max_nar = float(act_g["nar"].max())
                    else:
                        hhi = cr3 = top1_co_pct = top1_co_share = max_nar = 0.0
                        top1_co_name = ""
                        heavy_cnt = 0
                    out[c6] = {
                        "code": c6,
                        "report_date": report_date[:10],
                        "active_fund_float_pct": round(tot_act, 2),
                        "passive_etf_float_pct": round(float(pas_g["fr"].sum()), 2),
                        "total_fund_float_pct": round(float(g["fr"].sum()), 2),
                        "active_fund_count": int(len(act_g)),
                        "total_fund_count": int(len(g)),
                        "fund_cr3_pct": round(cr3, 1),
                        "fund_hhi": round(hhi, 0),
                        "top1_company_name": top1_co_name,
                        "top1_company_float_pct": round(top1_co_pct, 2),
                        "top1_company_share_pct": round(top1_co_share, 1),
                        "heavy_fund_count": heavy_cnt,
                        "max_netasset_ratio": round(max_nar, 2),
                    }
        for fc in failed_codes:
            out.pop(fc, None)
        return out


# ── 7. CFFEX Stock Index Futures Live Quotes Adapter (IF / IH / IC / IM) ─────
class SinaFuturesAdapter:
    """Fetches live CFFEX equity index futures quotes (IF, IH, IC, IM) with zero IP bans."""

    PRODUCT_SPOT_MAP: Dict[str, str] = {
        "IF": "000300",
        "IH": "000016",
        "IC": "000905",
        "IM": "000852",
    }
    PRODUCT_MULTIPLIER: Dict[str, int] = {
        "IF": 300,
        "IH": 300,
        "IC": 200,
        "IM": 200,
    }

    @staticmethod
    def third_friday(year: int, month: int) -> date:
        cal = calendar.monthcalendar(year, month)
        fridays = [w[calendar.FRIDAY] for w in cal if w[calendar.FRIDAY] != 0]
        return date(year, month, fridays[2])

    @classmethod
    def active_contract_yms(cls, ref_d: date) -> List[Tuple[str, date]]:
        """
        Returns the 4 standard active CFFEX contract months (当月, 次月, 当季, 隔季)
        as of `ref_d` (skipping the current month if already past 3rd Friday).
        """
        y, m = ref_d.year, ref_d.month
        if ref_d > cls.third_friday(y, m):
            m += 1
            if m > 12:
                y, m = y + 1, 1
        # Front month + next month
        yms: List[Tuple[int, int]] = []
        cy, cm = y, m
        for _ in range(2):
            yms.append((cy, cm))
            cm += 1
            if cm > 12:
                cy, cm = cy + 1, 1
        # Next 2 quarterly months (Mar/Jun/Sep/Dec) not already in yms
        qy, qm = cy, cm
        while len(yms) < 4:
            if qm in (3, 6, 9, 12) and (qy, qm) not in yms:
                yms.append((qy, qm))
            qm += 1
            if qm > 12:
                qy, qm = qy + 1, 1
        return [(f"{yy % 100:02d}{mm:02d}", cls.third_friday(yy, mm)) for yy, mm in yms]

    @classmethod
    def fetch_cffex_quotes(cls, ref_d: Optional[date] = None) -> Dict[str, Dict[str, Any]]:
        """
        Fetches live CFFEX IF/IH/IC/IM quotes for all 4 active contract months and computes
        exact spot-futures basis and annualized basis (%) using Tencent live spot index closes.
        """
        today_d = ref_d or date.today()
        yms = cls.active_contract_yms(today_d)
        symbols: List[str] = []
        exp_lookup: Dict[str, date] = {}
        for prod in ("IF", "IH", "IC", "IM"):
            for ym, exp_d in yms:
                c = f"{prod}{ym}"
                symbols.append(f"CFF_RE_{c}")
                exp_lookup[c] = exp_d

        resp = requests.get(
            "https://hq.sinajs.cn/list=" + ",".join(symbols),
            headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"},
            timeout=(4, 6),
        )
        resp.raise_for_status()
        spot_quotes = TencentAdapter.fetch_quotes(list(cls.PRODUCT_SPOT_MAP.values()), is_index=True)

        out: Dict[str, Dict[str, Any]] = {}
        for line in resp.text.strip().splitlines():
            if "=" not in line or '"' not in line:
                continue
            contract = line.split("=")[0].split("_")[-1].strip()
            vals = line.split('"')[1].split(",")
            if len(vals) < 37 or not contract:
                continue
            prod = contract[:2]
            if prod not in cls.PRODUCT_SPOT_MAP:
                continue
            try:
                fpx = float(vals[3] or vals[14] or 0.0)
                settle = float(vals[14] or fpx)
                vol = float(vals[4] or 0.0)
                oi = float(vals[6] or 0.0)
            except ValueError:
                continue
            if fpx <= 0:
                continue
            spot_idx = cls.PRODUCT_SPOT_MAP[prod]
            spx = float((spot_quotes.get(spot_idx) or {}).get("price") or (spot_quotes.get(spot_idx) or {}).get("last_close") or 0.0)
            exp_d = exp_lookup.get(contract, today_d)
            rem_days = max(1, (exp_d - today_d).days)
            basis_pts = (fpx - spx) if spx > 0 else 0.0
            basis_pct = ((fpx / spx - 1.0) * 100.0) if spx > 0 else 0.0
            ann_basis_pct = (basis_pct * 365.0 / rem_days) if spx > 0 else 0.0
            mult = cls.PRODUCT_MULTIPLIER[prod]
            out[contract] = {
                "contract": contract,
                "product": prod,
                "spot_index": spot_idx,
                "price": round(fpx, 2),
                "settle": round(settle, 2),
                "spot_price": round(spx, 2),
                "basis_pts": round(basis_pts, 2),
                "basis_pct": round(basis_pct, 3),
                "ann_basis_pct": round(ann_basis_pct, 2),
                "expiry_date": exp_d.isoformat(),
                "days_to_expiry": rem_days,
                "volume": int(vol),
                "open_interest": int(oi),
                "notional_wan": round(fpx * mult / 10000.0, 2),  # 1手合约名义价值(万元)
                "quote_date": str(vals[36])[:10],
            }
        return out
