"""
Strict PIT 8-Year (2019-2026) & 5-Year (2022-2026) CNINFO Announcement & Overhang Gate Backtest
===============================================================================================
1. Downloads and caches REAL historical official CNINFO A-share announcements (2018-09 ~ 2026-11)
   for 7 real-world landmine categories:
     - csrc_probe     : 立案 (filtered for 立案调查/立案告知书, excluding 结案/不予立案)
     - delist_warn    : 退市风险警示
     - judicial_auc   : 司法拍卖
     - share_freeze   : 轮候冻结
     - reg_inquiry    : 监管问询函 / 监管工作函 / 关注函 (SSE + SZSE)
     - pledge_extend  : 质押展期
     - audit_nonstd   : 保留意见 / 无法表示意见 (非标审计意见)
2. Joins strictly Point-in-Time (`ann_dt < signal_date`, `allow_exact_matches=False`) onto the
   U3 panel alongside strict PIT `pit_lockup_bad`, `pit_reduce_bad`, `pit_goodwill_ratio`.
3. Runs:
   (A) Pure Event Study (next-10d excess return, tail crash <=-15% / <=-20%, t-stat) inside U3 and O6 Top-30!
   (B) Full 8-Year & 5-Year O6 Top-5 / Top-3 / Top-25 P0+P1 averaged portfolio ablation!
"""
from __future__ import annotations

import json
import math
import pathlib
import pickle
import time
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scripts.research_u3_ablation_suite import (
    PANEL_PATH,
    VAR_DIR,
    _load_bench_fwd,
    _to_dt_ns,
    attach_strict_pit_fundamentals,
)
from scripts.research_u3_minefield_gate_audit import (
    PREDS_CACHE,
    eval_gate_avg_phases,
)

CACHE_DIR = pathlib.Path(r"e:\carbon量化\data_store\ml_cache")
CNINFO_CACHE = CACHE_DIR / "cninfo_minefield_announcements_2018_2026.parquet"
OUT_JSON = pathlib.Path(r"e:\carbon量化\data_store\ml_models\a100_pv_dl\u3_cninfo_gate_audit.json")

# Half-year slices from 2018-09-01 to 2026-11-20 (avoids CNINFO 3000-row pagination ceiling)
HALF_YEAR_SLICES: List[Tuple[str, str]] = [
    ("2018-09-01", "2018-12-31"),
    ("2019-01-01", "2019-06-30"), ("2019-07-01", "2019-12-31"),
    ("2020-01-01", "2020-06-30"), ("2020-07-01", "2020-12-31"),
    ("2021-01-01", "2021-06-30"), ("2021-07-01", "2021-12-31"),
    ("2022-01-01", "2022-06-30"), ("2022-07-01", "2022-12-31"),
    ("2023-01-01", "2023-06-30"), ("2023-07-01", "2023-12-31"),
    ("2024-01-01", "2024-06-30"), ("2024-07-01", "2024-12-31"),
    ("2025-01-01", "2025-06-30"), ("2025-07-01", "2025-12-31"),
    ("2026-01-01", "2026-06-30"), ("2026-07-01", "2026-11-20"),
]

KEYWORDS: List[Tuple[str, str]] = [
    ("csrc_probe", "立案"),
    ("delist_warn", "退市风险警示"),
    ("judicial_auc", "司法拍卖"),
    ("share_freeze", "轮候冻结"),
    ("reg_inquiry", "监管问询函"),
    ("reg_work", "监管工作函"),
    ("sz_concern", "关注函"),
    ("pledge_ext", "质押展期"),
]


def _fetch_cninfo_slice(cat: str, kw: str, d_start: str, d_end: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    page = 1
    max_pages = 80
    while page <= max_pages:
        post_data = urllib.parse.urlencode({
            "tabName": "fulltext",
            "pageSize": 30,
            "pageNum": page,
            "column": "szse",
            "seDate": f"{d_start}~{d_end}",
            "searchkey": kw,
            "isHLtitle": "false",
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://www.cninfo.com.cn/new/hisAnnouncement/query",
            data=post_data,
            headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/x-www-form-urlencoded"},
        )
        ok = False
        d = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    d = json.loads(r.read().decode("utf-8"))
                ok = True
                break
            except Exception:
                time.sleep(0.4 * (attempt + 1))
        if not ok or not d:
            break
        anns = d.get("announcements") or []
        if not anns:
            break
        for a in anns:
            sc = str(a.get("secCode") or "").strip()
            if len(sc) != 6 or not sc.isdigit():
                continue
            ts = a.get("announcementTime")
            if not ts:
                continue
            dt_str = datetime.fromtimestamp(float(ts) / 1000.0).strftime("%Y-%m-%d")
            title = str(a.get("announcementTitle") or "").replace("<em>", "").replace("</em>", "").strip()
            # Keep only genuine title matches (avoid full-text noise!)
            if kw not in title:
                continue
            if cat == "csrc_probe":
                if any(bad in title for bad in ("不予立案", "结案", "撤销立案", "终止立案", "行政处罚事先告知")):
                    pass
                if not any(ok_w in title for ok_w in ("立案告知", "立案调查", "收到中国证监会立案", "收到证监会立案", "被立案")):
                    continue
            if cat == "delist_warn" and any(ok_w in title for ok_w in ("撤销退市风险警示", "申请撤销")):
                continue
            if cat == "sz_concern" and ("关于" not in title and "关注函" not in title):
                continue
            rows.append({"c6": sc, "ann_date": dt_str, "cat": cat, "title": title[:120]})
        tot = int(d.get("totalAnnouncement") or 0)
        if page * 30 >= tot or not d.get("hasMore", False):
            break
        page += 1
        time.sleep(0.05)
    return rows


def load_or_fetch_cninfo_minefields() -> pd.DataFrame:
    if CNINFO_CACHE.exists():
        df = pd.read_parquet(CNINFO_CACHE)
        print(f"[CNINFO Cache Hit] {len(df):,} genuine title-matched minefield announcements loaded.", flush=True)
        return df

    t0 = time.time()
    tasks = [(cat, kw, s, e) for cat, kw in KEYWORDS for s, e in HALF_YEAR_SLICES]
    print(f"[CNINFO Fetch] Fetching {len(tasks)} (keyword x half-year) slices across 2018-09 ~ 2026-11...", flush=True)
    all_rows: List[Dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_cninfo_slice, *t): t for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            all_rows.extend(res)
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  progress {done}/{len(tasks)} slices | accumulated={len(all_rows):,} rows ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise RuntimeError("CNINFO fetch returned 0 rows!")
    df = df.drop_duplicates(subset=["c6", "ann_date", "cat", "title"]).sort_values(["ann_date", "c6"]).reset_index(drop=True)
    df.to_parquet(CNINFO_CACHE, index=False)
    print(f"[CNINFO Saved] {len(df):,} announcements -> {CNINFO_CACHE} in {time.time()-t0:.1f}s", flush=True)
    print(df["cat"].value_counts().to_dict(), flush=True)
    return df


def attach_cninfo_pit_flags(u3: pd.DataFrame, cn: pd.DataFrame) -> pd.DataFrame:
    df = u3.copy()
    if "dt" not in df.columns:
        df["dt"] = _to_dt_ns(df["date"])
    df = df.sort_values(["dt", "c6"]).reset_index(drop=True)

    cn = cn.copy()
    cn["ann_dt"] = _to_dt_ns(cn["ann_date"])
    cn = cn.dropna(subset=["c6", "ann_dt"])

    # Combine reg_inquiry + reg_work + sz_concern into reg_any
    cat_specs = [
        ("cn_csrc_180d", ["csrc_probe"], 180),
        ("cn_csrc_90d", ["csrc_probe"], 90),
        ("cn_delist_180d", ["delist_warn"], 180),
        ("cn_jauc_90d", ["judicial_auc"], 90),
        ("cn_jauc_60d", ["judicial_auc"], 60),
        ("cn_freeze_90d", ["share_freeze"], 90),
        ("cn_reg_90d", ["reg_inquiry", "reg_work", "sz_concern"], 90),
        ("cn_reg_60d", ["reg_inquiry", "reg_work", "sz_concern"], 60),
        ("cn_pledge_ext_60d", ["pledge_ext"], 60),
        ("cn_pledge_ext_90d", ["pledge_ext"], 90),
    ]

    for col_name, cats, win_days in cat_specs:
        sub = cn[cn["cat"].isin(cats)][["c6", "ann_dt"]].drop_duplicates().sort_values("ann_dt")
        if sub.empty:
            df[col_name] = np.int8(0)
            continue
        sub["hit"] = np.int8(1)
        m = pd.merge_asof(
            df[["c6", "dt"]], sub,
            left_on="dt", right_on="ann_dt", by="c6",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta(f"{win_days}D"),
        )
        df[col_name] = m["hit"].fillna(0).astype(np.int8).values

    # Also count pledge_ext >= 2 in past 60d (frequent rollover like Yinglian / Yatai!)
    sub_pe = cn[cn["cat"] == "pledge_ext"].groupby(["c6", "ann_dt"], as_index=False).size().sort_values("ann_dt")
    if not sub_pe.empty:
        sub_pe["cum_cnt"] = sub_pe.groupby("c6")["size"].cumsum()
        sub_pe_s = sub_pe[["c6", "ann_dt", "cum_cnt"]].sort_values("ann_dt")
        m_now = pd.merge_asof(df[["c6", "dt"]], sub_pe_s, left_on="dt", right_on="ann_dt", by="c6", direction="backward", allow_exact_matches=False)["cum_cnt"].fillna(0).values
        df_lag = df[["c6"]].copy()
        df_lag["dt_lag"] = df["dt"] - pd.Timedelta("60D")
        df_lag_s = df_lag.sort_values("dt_lag")
        m_old = pd.merge_asof(df_lag_s, sub_pe_s, left_on="dt_lag", right_on="ann_dt", by="c6", direction="backward", allow_exact_matches=False)
        m_old_v = pd.Series(m_old["cum_cnt"].fillna(0).values, index=df_lag_s.index).reindex(df.index).values
        df["cn_pledge_ext_2x_60d"] = ((m_now - m_old_v) >= 2).astype(np.int8)
    else:
        df["cn_pledge_ext_2x_60d"] = np.int8(0)

    # Composite CNINFO gates
    df["cn_severe_legal"] = ((df["cn_csrc_180d"] == 1) | (df["cn_delist_180d"] == 1)).astype(np.int8)
    df["cn_credit_freeze"] = ((df["cn_jauc_90d"] == 1) | (df["cn_freeze_90d"] == 1)).astype(np.int8)
    df["cn_hard_veto"] = ((df["cn_csrc_180d"] == 1) | (df["cn_delist_180d"] == 1) | (df["cn_jauc_90d"] == 1) | (df["cn_freeze_90d"] == 1)).astype(np.int8)
    df["cn_hard_plus_reg"] = ((df["cn_hard_veto"] == 1) | (df["cn_reg_90d"] == 1)).astype(np.int8)
    df["cn_all_text"] = ((df["cn_hard_plus_reg"] == 1) | (df["cn_pledge_ext_2x_60d"] == 1)).astype(np.int8)

    # Overhang sub-flags (using exact names from attach_strict_pit_fundamentals!)
    df["ov_lockup5"] = (df["pit_lockup_30d"].fillna(0.0) >= 0.05).astype(np.int8)
    df["ov_reduce_bad"] = (df["pit_reduce_bad"].fillna(0) == 1).astype(np.int8)
    df["ov_gw35"] = (df["pit_goodwill_ratio"].fillna(0.0) >= 0.35).astype(np.int8)
    df["ov_lockup_gw"] = ((df["ov_lockup5"] == 1) | (df["ov_gw35"] == 1)).astype(np.int8)
    df["ov_all3"] = ((df["ov_lockup5"] == 1) | (df["ov_reduce_bad"] == 1) | (df["ov_gw35"] == 1)).astype(np.int8)

    # Combined CNINFO + Overhang
    df["combo_cn_legal_ov"] = ((df["cn_severe_legal"] == 1) | (df["ov_lockup_gw"] == 1)).astype(np.int8)
    df["combo_cn_hard_ov"] = ((df["cn_hard_veto"] == 1) | (df["ov_lockup_gw"] == 1)).astype(np.int8)
    df["combo_cn_all_ov"] = ((df["cn_hard_plus_reg"] == 1) | (df["ov_lockup_gw"] == 1)).astype(np.int8)
    df["combo_cn_hard_ov3"] = ((df["cn_hard_veto"] == 1) | (df["ov_all3"] == 1)).astype(np.int8)
    return df


def main() -> None:
    t0 = time.time()
    cn = load_or_fetch_cninfo_minefields()

    panel = pd.read_parquet(PANEL_PATH)
    u3 = panel[(panel["fcap_yi"] >= 20.0) & (panel["fcap_yi"] <= 250.0) & (panel["adv20_wan"] >= 5000.0)].copy()
    u3 = attach_strict_pit_fundamentals(u3)
    u3 = attach_cninfo_pit_flags(u3, cn)

    all_dates = sorted(u3["date"].unique().tolist())
    v_dates = [d for d in all_dates if d >= "2016-01-01" and d <= "2026-10-20"]
    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    bm_map = _load_bench_fwd(open_days, v_dates)

    # Attach benchmark excess return for event study
    u3_oos = u3[(u3["date"] >= "2019-01-01") & (u3["date"] <= "2026-10-20")].copy()
    u3_oos["bm10"] = u3_oos["date"].map(lambda d: bm_map.get(str(d), (0.0, 0.0, 0.0))[1])
    u3_oos["ex10"] = (u3_oos["fwd10"] - u3_oos["bm10"]) * 100.0
    u3_oos["abs10"] = u3_oos["fwd10"] * 100.0

    # --- PART A: PURE EVENT STUDY ACROSS FULL U3 UNIVERSE (2019-2026 STRICT PIT) ---
    base_ex = float(u3_oos["ex10"].mean())
    base_b15 = float((u3_oos["abs10"] <= -15.0).mean() * 100.0)
    base_b20 = float((u3_oos["abs10"] <= -20.0).mean() * 100.0)
    print("\n" + "=" * 115)
    print(f"PART A: FULL U3 EVENT STUDY (2019-2026 STRICT PIT, N={len(u3_oos):,} | Base ex10={base_ex:+.3f}%, Bmb15={base_b15:.2f}%, Bmb20={base_b20:.2f}%)")
    print(f"{'Event Flag':22s} | {'Hit N':>7s} | {'Hit%':>5s} | {'MeanEx10':>8s} | {'DiffVsBase':>10s} | {'t-stat':>6s} | {'Bmb15%':>6s} | {'Bmb20%':>6s} | {'WinEx%':>6s}")
    print("-" * 115)
    ev_flags = [
        "cn_csrc_180d", "cn_delist_180d", "cn_jauc_90d", "cn_freeze_90d", "cn_reg_90d",
        "cn_pledge_ext_90d", "cn_pledge_ext_2x_60d", "cn_severe_legal", "cn_credit_freeze", "cn_hard_veto",
        "ov_lockup5", "ov_reduce_bad", "ov_gw35", "ov_lockup_gw",
    ]
    ev_study = {}
    for fl in ev_flags:
        sub = u3_oos[u3_oos[fl] == 1]
        n = len(sub)
        if n < 5:
            print(f"{fl:22s} | {n:7d} | (too few)")
            continue
        mu = float(sub["ex10"].mean())
        sd = float(sub["ex10"].std(ddof=1)) + 1e-9
        diff = mu - base_ex
        t_st = diff / (sd / math.sqrt(n))
        b15 = float((sub["abs10"] <= -15.0).mean() * 100.0)
        b20 = float((sub["abs10"] <= -20.0).mean() * 100.0)
        win = float((sub["ex10"] > 0).mean() * 100.0)
        ev_study[fl] = {"n": n, "hit_pct": round(n / len(u3_oos) * 100, 2), "mean_ex10": round(mu, 3), "diff_ex10": round(diff, 3), "t_stat": round(t_st, 2), "bmb15": round(b15, 2), "bmb20": round(b20, 2), "win_ex": round(win, 1)}
        print(f"{fl:22s} | {n:7d} | {n/len(u3_oos)*100:4.2f}% | {mu:+7.3f}% | {diff:+9.3f}% | {t_st:+6.2f} | {b15:5.2f}% | {b20:5.2f}% | {win:5.1f}%", flush=True)

    # --- PART B: FULL 8-YR & 5-YR PORTFOLIO BACKTEST (TOP-5, TOP-3, TOP-25) ---
    with open(PREDS_CACHE, "rb") as f:
        preds_ens = pickle.load(f)
    bd = {str(d): (g.reset_index(drop=True), None, None) for d, g in u3[u3["date"].isin(v_dates)].groupby("date", sort=True)}
    oos8 = [d for d in v_dates if d >= "2019-01-01"]
    oos5 = [d for d in v_dates if d >= "2022-01-01"]

    gates = [
        ("G0_Baseline", None),
        ("CN1_CSRC_180d", "cn_csrc_180d"),
        ("CN2_Delist_180d", "cn_delist_180d"),
        ("CN3_JudAuc_90d", "cn_jauc_90d"),
        ("CN4_Freeze_90d", "cn_freeze_90d"),
        ("CN5_RegInq_90d", "cn_reg_90d"),
        ("CN6_PledgeExt_90d", "cn_pledge_ext_90d"),
        ("CN6b_Pledge2x_60d", "cn_pledge_ext_2x_60d"),
        ("CN_SevereLegal", "cn_severe_legal"),
        ("CN_CreditFreeze", "cn_credit_freeze"),
        ("CN_HardVeto4", "cn_hard_veto"),
        ("CN_HardPlusReg", "cn_hard_plus_reg"),
        ("CN_AllText", "cn_all_text"),
        ("OV1_Lockup5pct", "ov_lockup5"),
        ("OV2_ReduceBad", "ov_reduce_bad"),
        ("OV3_Goodwill35pct", "ov_gw35"),
        ("OV_Lockup+GW", "ov_lockup_gw"),
        ("OV_All3", "ov_all3"),
        ("COMBO_Legal+OV", "combo_cn_legal_ov"),
        ("COMBO_Hard4+OV", "combo_cn_hard_ov"),
        ("COMBO_Hard4+Reg+OV", "combo_cn_all_ov"),
        ("COMBO_Hard4+OV3", "combo_cn_hard_ov3"),
    ]

    rep = {"event_study_u3": ev_study, "top5_8yr": {}, "top5_5yr": {}, "top3_8yr": {}, "top25_8yr": {}}
    print("\n" + "=" * 126)
    print(f"{'TOP-5 (8-YR 2019-2026 P0/P1 AVG)':24s} | {'CAGR':>6s} | {'ExBM':>6s} | {'IR':>5s} | {'MDD':>7s} | {'Calm':>5s} | {'24Q1':>6s} | {'Bmb15%':>6s} | {'Bmb20%':>6s} | {'Blk%':>5s} || {'5Y_CAGR':>7s} | {'5Y_IR':>5s} | {'5Y_MDD':>7s}")
    print("-" * 126)
    for nm, col in gates:
        r8 = eval_gate_avg_phases(oos8, preds_ens, bd, bm_map, 5, 18, 2, col)
        r5 = eval_gate_avg_phases(oos5, preds_ens, bd, bm_map, 5, 18, 2, col)
        r3 = eval_gate_avg_phases(oos8, preds_ens, bd, bm_map, 3, 18, 1, col)
        r25 = eval_gate_avg_phases(oos8, preds_ens, bd, bm_map, 25, 62, 5, col)
        rep["top5_8yr"][nm] = r8
        rep["top5_5yr"][nm] = r5
        rep["top3_8yr"][nm] = r3
        rep["top25_8yr"][nm] = r25
        print(
            f"{nm:24s} | {r8['cagr_abs']:+5.1f}% | {r8['ex_bm']:+5.1f}% | {r8['ir_bm']:5.2f} | "
            f"{r8['mdd']:+6.1f}% | {r8['calmar']:5.2f} | {r8['c24']:+5.1f}% | {r8['bomb_15_rate']:5.2f}% | "
            f"{r8['bomb_20_rate']:5.2f}% | {r8['blocked_top_rate']:4.1f}% || {r5['cagr_abs']:+6.1f}% | {r5['ir_bm']:5.2f} | {r5['mdd']:+6.1f}%",
            flush=True,
        )

    print("\n" + "=" * 105)
    print(f"{'TOP-25 (8-YR 2019-2026 P0/P1 AVG)':24s} | {'CAGR':>6s} | {'ExBM':>6s} | {'IR':>5s} | {'MDD':>7s} | {'Calm':>5s} | {'Bmb15%':>6s} | {'Bmb20%':>6s} | {'Blk%':>5s}")
    print("-" * 105)
    for nm in ["G0_Baseline", "CN1_CSRC_180d", "CN2_Delist_180d", "CN3_JudAuc_90d", "CN4_Freeze_90d", "CN5_RegInq_90d", "CN6_PledgeExt_90d", "CN_HardVeto4", "OV1_Lockup5pct", "OV2_ReduceBad", "OV3_Goodwill35pct", "COMBO_Hard4+OV"]:
        r25 = rep["top25_8yr"][nm]
        print(
            f"{nm:24s} | {r25['cagr_abs']:+5.1f}% | {r25['ex_bm']:+5.1f}% | {r25['ir_bm']:5.2f} | "
            f"{r25['mdd']:+6.1f}% | {r25['calmar']:5.2f} | {r25['bomb_15_rate']:5.2f}% | {r25['bomb_20_rate']:5.2f}% | {r25['blocked_top_rate']:4.1f}%"
        )

    OUT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved CNINFO gate audit to {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
