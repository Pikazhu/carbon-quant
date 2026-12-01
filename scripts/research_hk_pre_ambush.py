from __future__ import annotations

import json
import math
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

from carbon_quant.data.adapters import UA, em_get
from carbon_quant.data.hub import get_data_hub
from scripts.research_hk_connect_empirical import _detect_southbound_filter, _fetch_southbound_snapshot


# Real HSIL Semi-Annual Review Dates (Announce Date -> Effective Date)
CONNECT_CYCLES_WITH_ANN: List[Tuple[str, str, str]] = [
    ("2024-03", "2024-02-16", "2024-03-04"),
    ("2024-09", "2024-08-16", "2024-09-10"),
    ("2025-03", "2025-02-21", "2025-03-10"),
    ("2025-09", "2025-08-22", "2025-09-08"),
    ("2026-03", "2026-02-13", "2026-03-09"),
    ("2026-09", "2026-08-21", "2026-09-07"),
]


def _fetch_hk_kline_long(code5: str, start_iso: str, end_iso: str, sess: requests.Session) -> pd.DataFrame:
    sym = f"hk{code5}" if code5.isdigit() else code5
    r = sess.get(
        "https://web.ifzq.gtimg.cn/appstock/app/hkfqkline/get",
        params={"param": f"{sym},day,{start_iso},{end_iso},220,qfq"},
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


def _stats(vals: List[float]) -> Dict[str, Any]:
    if len(vals) < 3:
        return {"n": len(vals), "mean_pct": 0.0, "median_pct": 0.0, "win_rate_pct": 0.0, "t_stat": 0.0}
    arr = np.array(vals, dtype=float)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    t_v = mu / (sd / math.sqrt(len(arr))) if sd > 1e-8 else 0.0
    return {
        "n": int(len(arr)),
        "mean_pct": round(mu * 100.0, 2),
        "median_pct": round(float(np.median(arr)) * 100.0, 2),
        "win_rate_pct": round(float(np.mean(arr > 0)) * 100.0, 1),
        "t_stat": round(t_v, 2),
    }


def _hk_connect_roundtrip_cost(trade_date: str, costs_df: Optional[pd.DataFrame]) -> float:
    """
    Exact statutory HK Exchange/Stamp/SFC/AFRC/HKSCC two-way cost + realistic CSDC FX spread (38bp RT)
    + HK Connect broker comm & bid-ask/impact slippage (30bp RT) -> total ~90.5bp .. 96.5bp RT!
    """
    stat_two_way = 0.00225  # 20bp stamp + 2.5bp levies/settlement fallback
    if costs_df is not None and not costs_df.empty:
        dt = pd.Timestamp(trade_date)
        sub = costs_df[(costs_df["effective_from"] <= dt) & (costs_df["effective_to"].isna() | (costs_df["effective_to"] >= dt))]
        if not sub.empty:
            row = sub.iloc[-1]
            one_side = (
                float(row.get("stamp_rate") or 0.001)
                + float(row.get("sfc_rate") or 2.7e-5)
                + float(row.get("afrc_rate") or 1.5e-6)
                + float(row.get("trading_rate") or 5.65e-5)
                + float(row.get("settlement_rate") or 4.2e-5)
            )
            stat_two_way = 2.0 * one_side
    csdc_fx_rt = 0.0038  # 38bps two-way CSDC settlement FX spread vs mid-rate
    comm_slip_rt = 0.0030  # 30bps broker commission + HK spread/slippage
    return round(stat_two_way + csdc_fx_rt + comm_slip_rt, 6)


def _run_study_a_hsci_connect_pre_ambush(sess: requests.Session) -> Dict[str, Any]:
    """
    Measures pre-announcement vs post-announcement behavior of Stock Connect additions.
    NOTE: Mainland Stock Connect accounts are exchange-blocked from buying non-Connect HK stocks
    BEFORE effective open (E-0); this measures offshore-executable alpha & explains post-E0 mean reversion.
    """
    mt_flt = _detect_southbound_filter()
    bm_df = _fetch_hk_kline_long("02800", "2023-11-01", date.today().isoformat(), sess)
    windows = ["Ann-20->Ann-1", "Ann-20->Ann+1_open", "Ann-20->E-1", "Ann+1_open->E-1"]
    gross_map: Dict[str, List[float]] = {w: [] for w in windows}
    per_cyc: List[Dict[str, Any]] = []

    for cid, ann_d, eff_d in CONNECT_CYCLES_WITH_ANN:
        pre_d = (date.fromisoformat(eff_d) - timedelta(days=7)).isoformat()
        post_d = (date.fromisoformat(eff_d) + timedelta(days=5)).isoformat()
        _, set_pre, _ = _fetch_southbound_snapshot(pre_d, mt_flt)
        _, set_post, _ = _fetch_southbound_snapshot(post_d, mt_flt)
        if not set_pre or not set_post:
            per_cyc.append({"cycle_id": cid, "tested": 0, "note": "snapshot unavailable (EM retains ~1yr daily)"})
            continue
        adds = sorted(set_post - set_pre)
        if not adds or len(adds) > 90:
            per_cyc.append({"cycle_id": cid, "tested": 0})
            continue

        w_start = (date.fromisoformat(ann_d) - timedelta(days=45)).isoformat()
        w_end = (date.fromisoformat(eff_d) + timedelta(days=5)).isoformat()
        c_vals: Dict[str, List[float]] = {w: [] for w in windows}

        for c5 in adds[:35]:
            kdf = _fetch_hk_kline_long(c5, w_start, w_end, sess)
            if kdf.empty or bm_df.empty:
                continue
            dates = kdf.index.tolist()
            # First date >= ann_d -> Ann+1 trading day open is the first post-ann tradable bar
            ann_after = [i for i, d in enumerate(dates) if d > ann_d]
            eff_idx_list = [i for i, d in enumerate(dates) if d >= eff_d]
            if not ann_after or not eff_idx_list:
                continue
            i_ann1 = ann_after[0]
            i_ann_m1 = i_ann1 - 1
            i_e_m1 = eff_idx_list[0] - 1
            i_ent20 = max(0, i_ann1 - 21)
            if i_ann_m1 <= i_ent20 or i_e_m1 <= i_ann1:
                continue

            pairs = [
                ("Ann-20->Ann-1", dates[i_ent20], "close", dates[i_ann_m1], "close"),
                ("Ann-20->Ann+1_open", dates[i_ent20], "close", dates[i_ann1], "open"),
                ("Ann-20->E-1", dates[i_ent20], "close", dates[i_e_m1], "close"),
                ("Ann+1_open->E-1", dates[i_ann1], "open", dates[i_e_m1], "close"),
            ]
            for w_name, d0, f0, d1, f1 in pairs:
                if d0 not in bm_df.index or d1 not in bm_df.index:
                    continue
                p0 = float(kdf.at[d0, f0] or kdf.at[d0, "close"])
                p1 = float(kdf.at[d1, f1] or kdf.at[d1, "close"])
                b0 = float(bm_df.at[d0, f0] or bm_df.at[d0, "close"])
                b1 = float(bm_df.at[d1, f1] or bm_df.at[d1, "close"])
                if p0 > 0 and b0 > 0:
                    ex = (p1 / p0 - 1.0) - (b1 / b0 - 1.0)
                    gross_map[w_name].append(ex)
                    c_vals[w_name].append(ex)
            time.sleep(0.02)

        per_cyc.append({
            "cycle_id": cid,
            "tested": len(c_vals["Ann-20->Ann-1"]),
            "means_gross_pct": {w: round(float(np.mean(v)) * 100.0, 2) if v else None for w, v in c_vals.items()},
        })

    summary = {}
    for w_name, vals in gross_map.items():
        summary[w_name] = {
            "gross": _stats(vals),
            "net_offshore_38bp": _stats([v - 0.0038 for v in vals]),
            "net_hypothetical_connect_95bp": _stats([v - 0.0095 for v in vals]),
        }
    return {
        "tradable_via_mainland_hk_connect_account": False,
        "institutional_rule": "大陆港股通账户在生效日(E-0)开盘前禁止买入非港股通标的，因此仅限海外港股账户实操或用于解释E+1回吐原因。",
        "cycles": per_cyc,
        "windows": summary,
    }


def _run_study_b_hstech_pre_ambush(hub, sess: requests.Session) -> Dict[str, Any]:
    """
    100% Tradeable via Mainland HK Stock Connect Account!
    Existing Stock Connect HK shares predicted/added to Hang Seng TECH Index (HSTECH, 2021-2026)
    evaluated across Ann-20 -> Ann±X and Ann+1 open -> E-1/E-0 windows with exact 90~96bp Connect friction.
    """
    hst_dir = hub.data_dir / "hstech"
    ev = pd.read_parquet(hst_dir / "events.parquet")
    costs_df = pd.read_parquet(hst_dir / "costs.parquet")
    bm_df = pd.read_parquet(hst_dir / "benchmark.parquet")
    bm_df["d"] = pd.to_datetime(bm_df["date"]).dt.strftime("%Y-%m-%d")
    bm_df = bm_df.sort_values("d").drop_duplicates("d").set_index("d")

    adds = ev[(ev["action"] == "add") | ((~ev["before_member"]) & (ev["after_member"]))].copy()
    adds["ann_d"] = pd.to_datetime(adds["announced_at"]).dt.strftime("%Y-%m-%d")
    adds["eff_d"] = pd.to_datetime(adds["effective"]).dt.strftime("%Y-%m-%d")
    adds = adds.sort_values(["ann_d", "code"])

    adj_dir = hst_dir / "adjusted"
    windows = [
        "Ann-20->Ann-3",
        "Ann-20->Ann-1",
        "Ann-20->Ann+1_open",
        "Ann-20->Ann+1_close",
        "Ann-20->Ann+3",
        "Ann-20->Ann+5",
        "Ann-20->E-1",
        "Ann+1_open->Ann+3",
        "Ann+1_open->E-1",
        "Ann+1_open->E-0_close",
    ]
    gross_by_win: Dict[str, List[float]] = {w: [] for w in windows}
    net_by_win: Dict[str, List[float]] = {w: [] for w in windows}
    sample_costs_bps: List[float] = []
    events_detail: List[Dict[str, Any]] = []

    px_cache: Dict[str, pd.DataFrame] = {}
    for r in adds.to_dict("records"):
        code_hk = str(r["code"])
        ann_d = str(r["ann_d"])
        eff_d = str(r["eff_d"])
        if code_hk not in px_cache:
            fp = adj_dir / f"{code_hk}.parquet"
            if fp.exists():
                k = pd.read_parquet(fp, columns=["date", "open", "close", "high", "low"])
                k["d"] = pd.to_datetime(k["date"]).dt.strftime("%Y-%m-%d")
                px_cache[code_hk] = k.sort_values("d").drop_duplicates("d").set_index("d")
            else:
                w0 = (date.fromisoformat(ann_d) - timedelta(days=50)).isoformat()
                w1 = (date.fromisoformat(eff_d) + timedelta(days=10)).isoformat()
                px_cache[code_hk] = _fetch_hk_kline_long(code_hk[:5], w0, w1, sess)

        kdf = px_cache[code_hk]
        if kdf.empty:
            continue
        dates = kdf.index.tolist()
        # Because `announced_at` is conservative post-close (23:59:59), first post-ann trading bar is d > ann_d
        after_ann = [i for i, d in enumerate(dates) if d > ann_d]
        eff_bars = [i for i, d in enumerate(dates) if d >= eff_d]
        if not after_ann or not eff_bars:
            continue
        i_ann1 = after_ann[0]
        i_eff0 = eff_bars[0]
        if i_ann1 < 21 or i_eff0 <= i_ann1:
            continue

        idx_map = {
            "Ann-20": (i_ann1 - 21, "close"),
            "Ann-3": (i_ann1 - 3, "close"),
            "Ann-1": (i_ann1 - 1, "close"),
            "Ann+1_open": (i_ann1, "open"),
            "Ann+1_close": (i_ann1, "close"),
            "Ann+3": (min(i_eff0 - 1, i_ann1 + 2), "close"),
            "Ann+5": (min(i_eff0 - 1, i_ann1 + 4), "close"),
            "E-1": (max(i_ann1, i_eff0 - 2), "close"),
            "E-0_close": (i_eff0 - 1, "close"),
        }

        rt_cost = _hk_connect_roundtrip_cost(dates[i_ann1], costs_df)
        sample_costs_bps.append(rt_cost * 10000.0)
        ev_rec = {"code": code_hk, "name": str(r["name"]), "ann_d": ann_d, "eff_d": eff_d, "rt_cost_bps": round(rt_cost * 10000.0, 1)}

        for w_name in windows:
            k_ent, k_ext = w_name.split("->")
            i0, f0 = idx_map[k_ent]
            i1, f1 = idx_map[k_ext]
            if i1 <= i0 and not (k_ent == "Ann+1_open" and k_ext == "E-1" and i1 == i0):
                continue
            d0, d1 = dates[i0], dates[i1]
            if d0 not in bm_df.index or d1 not in bm_df.index:
                continue
            p0 = float(kdf.at[d0, f0] or kdf.at[d0, "close"])
            p1 = float(kdf.at[d1, f1] or kdf.at[d1, "close"])
            b0 = float(bm_df.at[d0, f0] or bm_df.at[d0, "close"])
            b1 = float(bm_df.at[d1, f1] or bm_df.at[d1, "close"])
            if p0 <= 0 or b0 <= 0:
                continue
            ex_gross = (p1 / p0 - 1.0) - (b1 / b0 - 1.0)
            ex_net = ex_gross - rt_cost
            gross_by_win[w_name].append(ex_gross)
            net_by_win[w_name].append(ex_net)
            ev_rec[w_name] = round(ex_net * 100.0, 2)
        events_detail.append(ev_rec)

    avg_cost_bps = round(float(np.mean(sample_costs_bps)) if sample_costs_bps else 92.0, 1)
    avg_cost_pct = avg_cost_bps / 100.0

    windows_summary: Dict[str, Any] = {}
    for w_name in windows:
        g_st = _stats(gross_by_win[w_name])
        n_st = _stats(net_by_win[w_name])
        is_pre = w_name.startswith("Ann-20")
        row: Dict[str, Any] = {
            "gross": g_st,
            "net_hk_connect": n_st,
        }
        if is_pre:
            # Ex-ante haircut: misses earn ~0% excess minus full round-trip Connect friction!
            ex60 = round(0.60 * n_st["mean_pct"] + 0.40 * (-avg_cost_pct), 2)
            ex75 = round(0.75 * n_st["mean_pct"] + 0.25 * (-avg_cost_pct), 2)
            row["ex_ante_p60_net_pct"] = ex60
            row["ex_ante_p75_net_pct"] = ex75
        windows_summary[w_name] = row

    return {
        "tradable_via_mainland_hk_connect_account": True,
        "sample_events_count": len(events_detail),
        "avg_roundtrip_cost_bps": avg_cost_bps,
        "cost_breakdown_note": "含港股双边印花税(20~26bp) + SFC/AFRC/联交所/中登规费(2.5bp) + 中登结算换汇点差(38bp) + 港股盘口/佣金滑点(30bp)",
        "windows": windows_summary,
        "events_sample": events_detail[:10],
    }


def main() -> None:
    hub = get_data_hub()
    sess = requests.Session()
    sess.trust_env = False

    study_b = _run_study_b_hstech_pre_ambush(hub, sess)
    study_a = _run_study_a_hsci_connect_pre_ambush(sess)

    # Determine practical verdict
    best_pre_w, best_pre_p60 = max(
        ((w, d.get("ex_ante_p60_net_pct", -99.0)) for w, d in study_b["windows"].items() if w.startswith("Ann-20")),
        key=lambda x: x[1],
    )
    best_post_w, best_post_net = max(
        ((w, d["net_hk_connect"]["mean_pct"]) for w, d in study_b["windows"].items() if w.startswith("Ann+1")),
        key=lambda x: x[1],
    )

    report = {
        "generated_at": date.today().isoformat(),
        "study_a_connect_new_addition": study_a,
        "study_b_hstech_quarter_addition": study_b,
        "verdict": {
            "best_hstech_pre_ambush_window": best_pre_w,
            "best_hstech_pre_ambush_p60_net_pct": best_pre_p60,
            "best_hstech_post_ann_window": best_post_w,
            "best_hstech_post_ann_net_pct": best_post_net,
        },
    }
    out_p = hub.data_dir / "hk_pre_ambush_empirical.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "study_b_windows": study_b["windows"], "study_a_windows": study_a["windows"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
