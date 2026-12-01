from __future__ import annotations

import json
import math
import time
from datetime import date, timedelta
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests

from carbon_quant.data.adapters import UA, em_get
from carbon_quant.data.hub import get_data_hub


STOCK_CONNECT_REVIEWS: List[Tuple[str, str, str]] = [
    ("2024-03", "2024-02-28", "2024-03-04"),
    ("2024-09", "2024-09-02", "2024-09-10"),
    ("2025-03", "2025-03-03", "2025-03-10"),
    ("2025-09", "2025-09-01", "2025-09-08"),
    ("2026-03", "2026-03-02", "2026-03-09"),
    ("2026-09", "2026-08-31", "2026-09-07"),
]


def _detect_southbound_filter() -> str:
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    for flt in ['(MUTUAL_TYPE="006")', '(MUTUAL_TYPE="002")', '(MUTUAL_TYPE="004")', '(SECUCODE="00700.HK")']:
        try:
            r = em_get(
                url,
                params={
                    "reportName": "RPT_MUTUAL_STOCK_HOLDRANKS",
                    "columns": "SECUCODE,SECURITY_CODE,TRADE_DATE,MUTUAL_TYPE",
                    "pageSize": 5,
                    "sortColumns": "TRADE_DATE",
                    "sortTypes": "-1",
                    "source": "WEB",
                    "client": "WEB",
                    "filter": flt,
                },
                timeout=10,
            )
            data = ((r.json() or {}).get("result") or {}).get("data") or []
            if data:
                print(f"Matched {flt}: sample={data[0]}", flush=True)
                if "MUTUAL_TYPE" in str(data[0]):
                    return f'(MUTUAL_TYPE="{data[0]["MUTUAL_TYPE"]}")'
        except Exception as e:
            print(f"Probe {flt} err: {e}", flush=True)
    return '(MUTUAL_TYPE="002")'


def _fetch_southbound_snapshot(target_date: str, mt_flt: str) -> Tuple[str, Set[str], Dict[str, str]]:
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    d0 = (date.fromisoformat(target_date) - timedelta(days=10)).isoformat()
    r0 = em_get(
        url,
        params={
            "reportName": "RPT_MUTUAL_STOCK_HOLDRANKS",
            "columns": "TRADE_DATE",
            "pageSize": 5,
            "sortColumns": "TRADE_DATE",
            "sortTypes": "-1",
            "source": "WEB",
            "client": "WEB",
            "filter": f"{mt_flt}(TRADE_DATE>='{d0}')(TRADE_DATE<='{target_date}')",
        },
        timeout=12,
    )
    j0 = r0.json() or {}
    d0_rows = ((j0.get("result") or {}).get("data")) or []
    if not d0_rows:
        return "", set(), {}
    snap_d = str(d0_rows[0]["TRADE_DATE"])[:10]

    codes: Set[str] = set()
    names: Dict[str, str] = {}
    page = 1
    while page <= 5:
        r = em_get(
            url,
            params={
                "reportName": "RPT_MUTUAL_STOCK_HOLDRANKS",
                "columns": "SECURITY_CODE,SECURITY_NAME,TRADE_DATE",
                "pageSize": 500,
                "pageNumber": page,
                "sortColumns": "SECURITY_CODE",
                "sortTypes": "1",
                "source": "WEB",
                "client": "WEB",
                "filter": f"{mt_flt}(TRADE_DATE='{snap_d}')",
            },
            timeout=12,
        )
        res = (r.json() or {}).get("result") or {}
        data = res.get("data") or []
        for row in data:
            c = str(row.get("SECURITY_CODE") or "").strip().zfill(5)
            if c.isdigit():
                codes.add(c)
                names[c] = str(row.get("SECURITY_NAME") or c)
        if page >= int(res.get("pages") or 1):
            break
        page += 1
    return snap_d, codes, names


def _fetch_hk_kline(code5: str, start_iso: str, end_iso: str, sess: requests.Session) -> pd.DataFrame:
    sym = f"hk{code5}"
    r = sess.get(
        "https://web.ifzq.gtimg.cn/appstock/app/hkfqkline/get",
        params={"param": f"{sym},day,{start_iso},{end_iso},120,qfq"},
        headers={"User-Agent": UA},
        timeout=10,
    )
    j = r.json() or {}
    raw = ((j.get("data") or {}).get(sym) or {}).get("qfqday") or ((j.get("data") or {}).get(sym) or {}).get("day") or []
    rows = []
    for item in raw:
        if len(item) >= 5:
            rows.append(
                {
                    "date": str(item[0])[:10],
                    "open": float(item[1]),
                    "close": float(item[2]),
                    "high": float(item[3]),
                    "low": float(item[4]),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("date").drop_duplicates("date").set_index("date")


def main() -> None:
    hub = get_data_hub()
    sess = requests.Session()
    sess.trust_env = False
    hk_cost = 0.0028

    mt_flt = _detect_southbound_filter()
    bm_df = _fetch_hk_kline("HSI", "2023-01-01", date.today().isoformat(), sess)
    if bm_df.empty:
        bm_df = _fetch_hk_kline("02800", "2023-01-01", date.today().isoformat(), sess)

    cyc_rows: List[Dict[str, Any]] = []
    add_trades_5d: List[float] = []
    add_trades_10d: List[float] = []
    add_trades_20d: List[float] = []
    del_trades_10d: List[float] = []

    for cid, pre_d, eff_d in STOCK_CONNECT_REVIEWS:
        post_d = (date.fromisoformat(eff_d) + timedelta(days=5)).isoformat()
        d_pre, set_pre, _ = _fetch_southbound_snapshot(pre_d, mt_flt)
        d_post, set_post, _ = _fetch_southbound_snapshot(post_d, mt_flt)
        print(f"[{cid}] pre={d_pre}({len(set_pre)}) post={d_post}({len(set_post)})", flush=True)
        if not set_pre or not set_post:
            continue
        adds = sorted(set_post - set_pre)
        dels = sorted(set_pre - set_post)
        if len(adds) > 90 or len(dels) > 90:
            continue

        w_start = (date.fromisoformat(pre_d) - timedelta(days=5)).isoformat()
        w_end = (date.fromisoformat(eff_d) + timedelta(days=38)).isoformat()

        cyc_a5, cyc_a10, cyc_a20, cyc_del10 = [], [], [], []
        for c5 in adds[:30]:
            try:
                kdf = _fetch_hk_kline(c5, w_start, w_end, sess)
                if kdf.empty or bm_df.empty:
                    continue
                after_eff = kdf[kdf.index >= eff_d]
                if len(after_eff) < 12:
                    continue
                d0 = after_eff.index[0]
                op0 = float(after_eff.iloc[0]["open"] or after_eff.iloc[0]["close"])
                if op0 <= 0 or d0 not in bm_df.index:
                    continue
                b_op0 = float(bm_df.at[d0, "open"] or bm_df.at[d0, "close"])
                for h_d, lst, g_lst in [(5, cyc_a5, add_trades_5d), (10, cyc_a10, add_trades_10d), (20, cyc_a20, add_trades_20d)]:
                    if len(after_eff) > h_d:
                        dx = after_eff.index[h_d]
                        cx = float(after_eff.iloc[h_d]["close"])
                        if cx > 0 and dx in bm_df.index:
                            bx = float(bm_df.at[dx, "close"])
                            ex = ((cx / op0 - 1.0) - hk_cost) - (bx / b_op0 - 1.0)
                            lst.append(ex)
                            g_lst.append(ex)
                time.sleep(0.03)
            except Exception:
                continue

        for c5 in dels[:25]:
            try:
                kdf = _fetch_hk_kline(c5, w_start, w_end, sess)
                if kdf.empty or bm_df.empty:
                    continue
                after_eff = kdf[kdf.index >= eff_d]
                if len(after_eff) < 11:
                    continue
                d0 = after_eff.index[0]
                op0 = float(after_eff.iloc[0]["open"] or after_eff.iloc[0]["close"])
                if op0 <= 0 or d0 not in bm_df.index:
                    continue
                b_op0 = float(bm_df.at[d0, "open"] or bm_df.at[d0, "close"])
                dx = after_eff.index[10]
                cx = float(after_eff.iloc[10]["close"])
                if cx > 0 and dx in bm_df.index:
                    bx = float(bm_df.at[dx, "close"])
                    ex = (cx / op0 - 1.0) - (bx / b_op0 - 1.0)
                    cyc_del10.append(ex)
                    del_trades_10d.append(ex)
                time.sleep(0.03)
            except Exception:
                continue

        cyc_rows.append(
            {
                "cycle_id": cid,
                "adds_count": len(adds),
                "dels_count": len(dels),
                "n_tested_adds": len(cyc_a10),
                "e1_5d_net_ex_pct": round(float(np.mean(cyc_a5)) * 100.0, 2) if cyc_a5 else None,
                "e1_10d_net_ex_pct": round(float(np.mean(cyc_a10)) * 100.0, 2) if cyc_a10 else None,
                "e1_20d_net_ex_pct": round(float(np.mean(cyc_a20)) * 100.0, 2) if cyc_a20 else None,
                "del_10d_ex_pct": round(float(np.mean(cyc_del10)) * 100.0, 2) if cyc_del10 else None,
            }
        )

    def _stats(vals: List[float]) -> Dict[str, Any]:
        if len(vals) < 3:
            return {"n": len(vals), "mean_net_ex_pct": 0.0, "win_rate_pct": 0.0, "t_stat": 0.0}
        arr = np.array(vals, dtype=float)
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        t_v = mu / (sd / math.sqrt(len(arr))) if sd > 1e-8 else 0.0
        return {
            "n": len(arr),
            "mean_net_ex_pct": round(mu * 100.0, 2),
            "median_net_ex_pct": round(float(np.median(arr)) * 100.0, 2),
            "win_rate_pct": round(float(np.mean(arr > 0)) * 100.0, 1),
            "t_stat": round(t_v, 2),
        }

    s10 = _stats(add_trades_10d)
    adopt_buy = bool(s10["mean_net_ex_pct"] > 1.0 and s10["t_stat"] >= 1.8)
    report = {
        "study": "HK_STOCK_CONNECT_SEMI_ANNUAL_REVIEW",
        "cost_assumption": "28bps roundtrip (HK stamp 0.10% x 2 + comm + slippage)",
        "entry_constraint": "Southbound investors can only buy AFTER formal effective open (E-day / E+1)",
        "add_horizon_stats": {
            "5d": _stats(add_trades_5d),
            "10d": s10,
            "20d": _stats(add_trades_20d),
        },
        "exclusion_10d_post_eff_stats": _stats(del_trades_10d),
        "recommendation": "ADOPT_ADD_STRATEGY" if adopt_buy else "AVOID_EXCLUSIONS_ONLY_REJECT_POST_EFF_BUY",
        "cycles": cyc_rows,
    }
    out_p = hub.data_dir / "hk_connect_empirical.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cycles"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
