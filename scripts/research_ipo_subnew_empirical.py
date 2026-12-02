from __future__ import annotations

import bisect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from carbon_quant.backtest.multi_strategy import compute_unified_strategy_score
from carbon_quant.data.hub import get_data_hub

ROUNDTRIP_COST = 0.0028  # 28 bps conservative A-share cost + slippage


def _is_registration_ipo(c6: str, ipo_date: str) -> bool:
    d = str(ipo_date)[:10]
    if c6.startswith(("688", "689")):
        return d >= "2019-07-22"
    if c6.startswith(("300", "301")):
        return d >= "2020-08-24"
    return d >= "2023-04-10"


def _load_registration_ipo_universe(var_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], List[str], Dict[str, int], np.ndarray, np.ndarray]:
    sb = pd.read_parquet(var_dir / "stock_basic.parquet")
    stk = sb[sb["type"].astype(str) == "1"].copy()
    stk["c6"] = stk["code"].astype(str).str[:6]
    stk = stk[~((stk["code"].astype(str).str.endswith(".SH")) & (stk["c6"].str.startswith("000")))].copy()
    stk = stk[~((stk["code"].astype(str).str.endswith(".SZ")) & (stk["c6"].str.startswith("399")))].copy()
    stk = stk[~stk["c6"].str.startswith(("4", "8", "92"))].copy()
    stk["ipo_str"] = pd.to_datetime(stk["ipo_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    ipos = stk[stk["ipo_str"] >= "2019-01-01"].copy()

    b1000 = pd.read_parquet(var_dir / "daily" / "000852.SH.parquet")[["date", "open", "close"]].copy()
    b1000["dstr"] = pd.to_datetime(b1000["date"]).dt.strftime("%Y-%m-%d")
    b1000 = b1000[b1000["dstr"] >= "2019-01-01"].sort_values("dstr").drop_duplicates("dstr")
    tcal = b1000["dstr"].tolist()
    d2i = {d: i for i, d in enumerate(tcal)}
    bo_arr = b1000["open"].astype(float).values
    bc_arr = b1000["close"].astype(float).values

    stk_data: Dict[str, Dict[str, Any]] = {}
    daily_dir = var_dir / "daily"
    adj_dir = var_dir / "adj_factor"
    for row in ipos.to_dict("records"):
        code = str(row["code"])
        c6 = str(row["c6"])
        if not _is_registration_ipo(c6, str(row["ipo_str"])):
            continue
        fp = daily_dir / f"{code}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(
            fp,
            columns=["date", "open", "high", "low", "close", "preclose", "amount", "turnover_pct", "tradestatus", "is_st"],
        )
        if len(df) < 12:
            continue
        df = df.sort_values("date").iloc[:300].reset_index(drop=True)
        dstrs = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
        af_p = adj_dir / f"{code}.parquet"
        if af_p.exists():
            af = pd.read_parquet(af_p)
            af["dstr"] = pd.to_datetime(af["date"]).dt.strftime("%Y-%m-%d")
            af_col = next((c for c in af.columns if "adj" in c.lower() or "factor" in c.lower()), None)
            if af_col:
                af_map = dict(zip(af["dstr"], af[af_col].astype(float)))
                adj = pd.Series([af_map.get(d, np.nan) for d in dstrs], dtype=float).ffill().bfill().fillna(1.0).values
            else:
                adj = np.ones(len(df), dtype=float)
        else:
            adj = np.ones(len(df), dtype=float)

        raw_o = df["open"].astype(float).values
        raw_pre = df["preclose"].astype(float).values
        issue_px = (raw_pre[0] if raw_pre[0] > 0 else raw_o[0]) * adj[0]
        stk_data[code] = {
            "dstrs": dstrs,
            "d2tau": {d: i for i, d in enumerate(dstrs)},
            "o": raw_o * adj,
            "c": df["close"].astype(float).values * adj,
            "h": df["high"].astype(float).values * adj,
            "l": df["low"].astype(float).values * adj,
            "raw_o": raw_o,
            "raw_c": df["close"].astype(float).values,
            "raw_pre": raw_pre,
            "amt": df["amount"].astype(float).values,
            "turn": df["turnover_pct"].astype(float).values,
            "tstat": df["tradestatus"].astype(float).values,
            "isst": df["is_st"].astype(float).values,
            "issue_px": float(issue_px),
            "is_20pct": c6.startswith(("688", "689", "300", "301")),
        }
    return stk_data, tcal, d2i, bo_arr, bc_arr


def _summarize_monthly_cluster(name: str, verdict: str, recs: List[Dict[str, Any]], hold_days: int) -> Dict[str, Any]:
    if not recs:
        return {
            "hypothesis": name,
            "verdict": verdict,
            "n_trades": 0,
            "months": 0,
            "monthly_excess_pct": 0.0,
            "t_stat": 0.0,
            "monthly_win_rate_pct": 0.0,
            "recent_23_26_excess_pct": 0.0,
            "hold_days": hold_days,
        }
    df = pd.DataFrame(recs).drop_duplicates(["code", "d_in"])
    m = df.groupby("ym")["ex"].mean()
    m23 = m[m.index >= "2023-01"]
    t_cl = float(m.mean() / (m.std() / np.sqrt(len(m)))) if len(m) > 3 and float(m.std()) > 0 else 0.0
    return {
        "hypothesis": name,
        "verdict": verdict,
        "n_trades": int(len(df)),
        "months": int(len(m)),
        "monthly_excess_pct": round(float(m.mean()) * 100.0, 2),
        "raw_excess_pct": round(float(df["ex"].mean()) * 100.0, 2),
        "t_stat": round(t_cl, 2),
        "monthly_win_rate_pct": round(float((m > 0).mean()) * 100.0, 1),
        "recent_23_26_excess_pct": round(float(m23.mean()) * 100.0, 2) if len(m23) else 0.0,
        "hold_days": hold_days,
    }


def _load_harmonized_lhb(var_dir: Path) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for f in sorted((var_dir / "em" / "lhb_org").glob("*.parquet")):
        df = pd.read_parquet(f)
        if "NET_BUY_AMT" in df.columns:
            frames.append(
                pd.DataFrame(
                    {
                        "code": df["code"],
                        "TRADE_DATE": df["TRADE_DATE"],
                        "net": pd.to_numeric(df["NET_BUY_AMT"], errors="coerce").fillna(0.0),
                    }
                )
            )
        else:
            dept = df["OPERATEDEPT_NAME"].astype(str)
            df = df[dept.str.contains("机构专用", na=False)].copy()
            if df.empty:
                continue
            df["b"] = pd.to_numeric(df.get("BUY", 0), errors="coerce").fillna(0.0)
            df["s"] = pd.to_numeric(df.get("SELL", 0), errors="coerce").fillna(0.0)
            g = df.groupby(["code", "TRADE_DATE"], as_index=False).agg(b=("b", "sum"), s=("s", "sum"))
            g["net"] = g["b"] - g["s"]
            frames.append(g[["code", "TRADE_DATE", "net"]])
    if not frames:
        return pd.DataFrame(columns=["code", "dstr", "net"])
    out = pd.concat(frames, ignore_index=True)
    out["dstr"] = pd.to_datetime(out["TRADE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    return out.groupby(["code", "dstr"], as_index=False)["net"].sum()


def _eval_combined_portfolio(
    stk_data: Dict[str, Dict[str, Any]],
    tcal: List[str],
    d2i: Dict[str, int],
    bo_arr: np.ndarray,
    bc_arr: np.ndarray,
    lk_inst: pd.DataFrame,
    lk_all_map: Dict[str, List[str]],
    prof_map: Dict[str, Tuple[List[str], np.ndarray]],
    lk_pre20_ex_max: float = -0.07,
    lk_rel_iss_max: float = 0.90,
    lk_turn_max: float = 8.0,
    wash_rel_iss_max: float = 0.25,
    wash_ex5_max: float = -0.10,
    wash_turn_max: float = 5.5,
    hold_days: int = 15,
    enable_lk: bool = True,
    enable_wash: bool = True,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    def _pit_prof(code: str, d: str) -> bool:
        arr = prof_map.get(code)
        if not arr:
            return True
        pos = bisect.bisect_left(arr[0], d) - 1
        return True if pos < 0 else bool(arr[1][pos] > 0)

    raw_events: List[Tuple[int, str, str, float]] = []
    if enable_lk:
        for row in lk_inst.to_dict("records"):
            code = str(row["code"])
            sd = stk_data.get(code)
            if sd is None:
                continue
            idx_in = bisect.bisect_left(tcal, str(row["fd"])) + 1
            if idx_in < 22 or idx_in >= len(tcal) - hold_days - 1:
                continue
            d_in = tcal[idx_in]
            tau_in = sd["d2tau"].get(d_in)
            if tau_in is None or not (80 <= tau_in <= 165) or sd["tstat"][tau_in] != 1 or sd["isst"][tau_in] != 0:
                continue
            lim = 1.195 if sd["is_20pct"] else 1.095
            if sd["raw_pre"][tau_in] > 0 and sd["raw_o"][tau_in] >= sd["raw_pre"][tau_in] * lim:
                continue
            t_sig = tau_in - 1
            ti_sig = d2i.get(sd["dstrs"][t_sig])
            if ti_sig is None or ti_sig < 20 or sd["amt"][t_sig] < 15_000_000:
                continue
            p20_ex = (sd["c"][t_sig] / sd["c"][max(0, t_sig - 20)] - 1.0) - (bc_arr[ti_sig] / bc_arr[ti_sig - 20] - 1.0)
            r_iss = sd["c"][t_sig] / sd["issue_px"] - 1.0 if sd["issue_px"] > 0 else 0.0
            t5 = float(np.nanmean(sd["turn"][max(0, t_sig - 4) : tau_in]))
            dd = sd["c"][t_sig] / float(np.max(sd["h"][:tau_in])) - 1.0
            if p20_ex <= lk_pre20_ex_max and r_iss <= lk_rel_iss_max and t5 <= lk_turn_max and dd <= -0.20:
                raw_events.append((idx_in, code, "IPO_6M_INST_LOCKUP_CLEARING", float(-p20_ex - t5 * 0.01)))

    if enable_wash:
        for code, sd in stk_data.items():
            lks = lk_all_map.get(code, [])
            for tau in range(20, min(220, len(sd["dstrs"]) - hold_days - 2)):
                d_sig = sd["dstrs"][tau]
                ti_sig = d2i.get(d_sig)
                if ti_sig is None or ti_sig < 10 or ti_sig + hold_days + 1 >= len(tcal):
                    continue
                if sd["tstat"][tau] != 1 or sd["isst"][tau] != 0 or sd["amt"][tau] < 15_000_000:
                    continue
                if sd["dstrs"][tau + 1] != tcal[ti_sig + 1] or sd["tstat"][tau + 1] != 1:
                    continue
                lim = 1.195 if sd["is_20pct"] else 1.095
                if sd["raw_pre"][tau + 1] > 0 and sd["raw_o"][tau + 1] >= sd["raw_pre"][tau + 1] * lim:
                    continue
                r_iss = sd["c"][tau] / sd["issue_px"] - 1.0 if sd["issue_px"] > 0 else 0.0
                if r_iss > wash_rel_iss_max:
                    continue
                t5 = float(np.nanmean(sd["turn"][tau - 4 : tau + 1]))
                if t5 > wash_turn_max:
                    continue
                ex5 = (sd["c"][tau] / sd["c"][tau - 5] - 1.0) - (bc_arr[ti_sig] / bc_arr[ti_sig - 5] - 1.0)
                if ex5 > wash_ex5_max:
                    continue
                if any(d_sig < fd <= tcal[min(len(tcal) - 1, ti_sig + 15)] for fd in lks):
                    continue
                if not _pit_prof(code, d_sig):
                    continue
                raw_events.append((ti_sig + 1, code, "IPO_NEAR_ISSUE_WASHOUT", float(-ex5 - r_iss * 0.2)))

    raw_events.sort(key=lambda x: (x[0], -x[3]))
    last_exit_idx: Dict[str, int] = {}
    daily_cnt: Dict[int, int] = {}
    trades: List[Dict[str, Any]] = []
    for idx_in, code, etype, _ in raw_events:
        if idx_in <= last_exit_idx.get(code, -999) or daily_cnt.get(idx_in, 0) >= 3:
            continue
        sd = stk_data[code]
        tau_in = sd["d2tau"][tcal[idx_in]]
        out_tau = next(
            (k for k in range(tau_in + 1, len(sd["dstrs"])) if sd["dstrs"][k] >= tcal[idx_in + hold_days] and sd["tstat"][k] == 1 and sd["o"][k] > 0),
            None,
        )
        if out_tau is None:
            continue
        idx_out = d2i.get(sd["dstrs"][out_tau])
        if idx_out is None:
            continue
        s_ret = float(sd["o"][out_tau] / sd["o"][tau_in] - 1.0 - ROUNDTRIP_COST)
        b_ret = float(bo_arr[idx_out] / bo_arr[idx_in] - 1.0)
        last_exit_idx[code] = idx_out + 3
        daily_cnt[idx_in] = daily_cnt.get(idx_in, 0) + 1
        trades.append(
            {
                "code": code,
                "d_in": tcal[idx_in],
                "ym": tcal[idx_in][:7],
                "yr": int(tcal[idx_in][:4]),
                "etype": etype,
                "ex": s_ret - b_ret,
                "net": s_ret,
            }
        )

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return compute_unified_strategy_score([], [], float(hold_days), 0, None, 30), tdf
    m_ex = tdf.groupby("ym")["ex"].mean()
    m_net = tdf.groupby("ym")["net"].mean()
    rec_ex = float(m_ex[m_ex.index >= "2023-01"].mean()) if (m_ex.index >= "2023-01").any() else None
    sc = compute_unified_strategy_score(
        m_ex.tolist(),
        m_net.tolist(),
        hold_days=float(hold_days),
        sample_size=len(tdf),
        recent_excess_mean=rec_ex,
        n_trials=30,
    )
    return sc, tdf


def main() -> Dict[str, Any]:
    hub = get_data_hub()
    var_dir = hub.legacy_var_dir
    if var_dir is None or not var_dir.exists():
        raise RuntimeError("Local 12-year warehouse (var/data) not found")

    stk_data, tcal, d2i, bo_arr, bc_arr = _load_registration_ipo_universe(var_dir)

    lk = pd.concat([pd.read_parquet(f) for f in sorted((var_dir / "em" / "lockup").glob("*.parquet"))], ignore_index=True)
    lk_sub = lk[lk["code"].isin(stk_data)].dropna(subset=["FREE_DATE"]).copy()
    lk_sub["fd"] = pd.to_datetime(lk_sub["FREE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    lk_inst = lk_sub[lk_sub["FREE_SHARES_TYPE"].astype(str).str.contains("首发机构配售", na=False)].drop_duplicates(["code", "fd"])
    lk_orig = lk_sub[lk_sub["FREE_SHARES_TYPE"].astype(str).str.contains("原股东", na=False)].drop_duplicates(["code", "fd"])
    lk_all_map = lk_sub.groupby("code")["fd"].apply(list).to_dict()

    prof = pd.read_parquet(var_dir / "profit.parquet")
    prof["nd"] = pd.to_datetime(prof["notice_date"].fillna(prof["update_date"]), errors="coerce").dt.strftime("%Y-%m-%d")
    prof["np_val"] = pd.to_numeric(prof["net_profit"], errors="coerce")
    prof = prof.dropna(subset=["code", "nd", "np_val"]).sort_values("nd")
    prof_map = {str(c): (g["nd"].tolist(), g["np_val"].values) for c, g in prof.groupby("code")}

    def _eval_simple_event(code: str, sig_d: str, hd: int) -> Optional[Dict[str, Any]]:
        sd = stk_data.get(code)
        if sd is None:
            return None
        idx_in = bisect.bisect_right(tcal, sig_d[:10])
        if idx_in < 1 or idx_in >= len(tcal) - hd - 1:
            return None
        d_in = tcal[idx_in]
        tau_in = sd["d2tau"].get(d_in)
        if tau_in is None or tau_in < 1 or tau_in >= 290 or sd["tstat"][tau_in] != 1 or sd["isst"][tau_in] != 0:
            return None
        if tau_in >= 5 and sd["raw_pre"][tau_in] > 0:
            lim = 1.195 if sd["is_20pct"] else 1.095
            if sd["raw_o"][tau_in] >= sd["raw_pre"][tau_in] * lim:
                return None
        out_tau = next(
            (k for k in range(tau_in + 1, len(sd["dstrs"])) if sd["dstrs"][k] >= tcal[idx_in + hd] and sd["tstat"][k] == 1 and sd["o"][k] > 0),
            None,
        )
        if out_tau is None or d2i.get(sd["dstrs"][out_tau]) is None:
            return None
        ex = float((sd["o"][out_tau] / sd["o"][tau_in] - 1.0 - ROUNDTRIP_COST) - (bo_arr[d2i[sd["dstrs"][out_tau]]] / bo_arr[idx_in] - 1.0))
        return {"code": code, "d_in": d_in, "ym": d_in[:7], "tau": tau_in + 1, "ex": ex}

    # 1. Falsified retail traps + Placebo control
    hypotheses: List[Dict[str, Any]] = []

    # Trap 1: Day-2 open chase -> Day-6 open
    r_d2 = []
    for code, sd in stk_data.items():
        if len(sd["dstrs"]) > 6 and sd["tstat"][1] == 1 and sd["tstat"][5] == 1:
            i1, i5 = d2i.get(sd["dstrs"][1]), d2i.get(sd["dstrs"][5])
            if i1 is not None and i5 is not None and sd["o"][1] > 0:
                ex = float((sd["o"][5] / sd["o"][1] - 1.0 - ROUNDTRIP_COST) - (bo_arr[i5] / bo_arr[i1] - 1.0))
                r_d2.append({"code": code, "d_in": sd["dstrs"][1], "ym": sd["dstrs"][1][:7], "ex": ex})
    hypotheses.append(_summarize_monthly_cluster("首周盲目接力 (D2开盘买→D6卖)", "FALSIFIED_TRAP", r_d2, 4))

    # Trap 2: Day-1 intraday crash bottom-fishing
    r_d1crash = []
    for code, sd in stk_data.items():
        if len(sd["dstrs"]) > 8 and sd["raw_o"][0] > 0 and (sd["raw_c"][0] / sd["raw_o"][0] - 1.0) < -0.18:
            tr = _eval_simple_event(code, sd["dstrs"][0], 5)
            if tr:
                r_d1crash.append(tr)
    hypotheses.append(_summarize_monthly_cluster("首日暴跌接飞刀 (首日阴线<-18%抄底5日)", "FALSIFIED_TRAP", r_d1crash, 5))

    # Trap 3: LHB institutional seat chasing
    lhb_all = _load_harmonized_lhb(var_dir)
    lhb_sub = lhb_all[lhb_all["code"].isin(stk_data)]
    r_lhb = []
    for row in lhb_sub[lhb_sub["net"] >= 3e7].to_dict("records"):
        tr = _eval_simple_event(str(row["code"]), str(row["dstr"]), 10)
        if tr and 12 <= tr["tau"] <= 240:
            r_lhb.append(tr)
    hypotheses.append(_summarize_monthly_cluster("跟风次新龙虎榜机构净买 (>=3000万)", "FALSIFIED_TRAP", r_lhb, 10))

    # Trap 4: Zero-overhead ATH breakout
    r_ath = []
    for code, sd in stk_data.items():
        for tau in range(20, min(200, len(sd["dstrs"]) - 12)):
            if sd["amt"][tau] >= 2e7 and sd["c"][tau] > float(np.max(sd["h"][:tau])) and sd["c"][tau - 1] <= float(np.max(sd["h"][: tau - 1])):
                tr = _eval_simple_event(code, sd["dstrs"][tau], 10)
                if tr:
                    r_ath.append(tr)
    hypotheses.append(_summarize_monthly_cluster("次新突破历史新高追涨 (零套牢盘伪命题)", "FALSIFIED_TRAP", r_ath, 10))

    # Trap 5: High-count institutional surveys & earnings forecast chasing
    sv = pd.concat([pd.read_parquet(f, columns=["code", "NOTICE_DATE", "SUM"]) for f in sorted((var_dir / "em" / "survey").glob("*.parquet"))], ignore_index=True)
    sv = sv[sv["code"].isin(stk_data)].dropna(subset=["NOTICE_DATE"]).copy()
    sv["nd"] = pd.to_datetime(sv["NOTICE_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    sv["n_org"] = pd.to_numeric(sv["SUM"], errors="coerce").fillna(0)
    r_sv = []
    for row in sv[sv["n_org"] >= 20].drop_duplicates(["code", "nd"]).to_dict("records"):
        tr = _eval_simple_event(str(row["code"]), str(row["nd"]), 10)
        if tr:
            r_sv.append(tr)
    hypotheses.append(_summarize_monthly_cluster("次新密集机构调研追买 (>=20家)", "FALSIFIED_TRAP", r_sv, 10))

    # Trap 6: Pre-lockup panic window [F-11, F-1]
    r_pre_lk = []
    for row in lk_inst.to_dict("records"):
        idx_f = bisect.bisect_left(tcal, str(row["fd"]))
        if 15 <= idx_f < len(tcal):
            tr = _eval_simple_event(str(row["code"]), tcal[idx_f - 12], 10)
            if tr and 75 <= tr["tau"] <= 160:
                r_pre_lk.append(tr)
    hypotheses.append(_summarize_monthly_cluster("6个月网下配售解禁前恐慌期 ([F-11,F-1])", "FALSIFIED_PRE_LOCKUP_PANIC", r_pre_lk, 10))

    # Placebo Control: 12-month original pre-IPO shareholder lockup under same oversold condition
    r_orig_ctrl = []
    for row in lk_orig.to_dict("records"):
        code = str(row["code"])
        sd = stk_data.get(code)
        if sd is None:
            continue
        idx_in = bisect.bisect_left(tcal, str(row["fd"])) + 1
        if idx_in < 22 or idx_in >= len(tcal) - 16:
            continue
        tau_in = sd["d2tau"].get(tcal[idx_in])
        if tau_in is None or not (200 <= tau_in <= 290):
            continue
        t_sig = tau_in - 1
        ti_sig = d2i.get(sd["dstrs"][t_sig])
        if ti_sig is None or ti_sig < 20:
            continue
        p20_ex = (sd["c"][t_sig] / sd["c"][max(0, t_sig - 20)] - 1.0) - (bc_arr[ti_sig] / bc_arr[ti_sig - 20] - 1.0)
        if p20_ex <= -0.07:
            tr = _eval_simple_event(code, sd["dstrs"][t_sig], 15)
            if tr:
                r_orig_ctrl.append(tr)
    hypotheses.append(_summarize_monthly_cluster("安慰剂对照：12个月原始股东超跌解禁后买入", "PLACEBO_NULL", r_orig_ctrl, 15))

    # 2. Validated Sleeves & Combined Portfolio Grid
    sc_lk, tdf_lk = _eval_combined_portfolio(stk_data, tcal, d2i, bo_arr, bc_arr, lk_inst, lk_all_map, prof_map, hold_days=15, enable_lk=True, enable_wash=False)
    sc_wash, tdf_wash = _eval_combined_portfolio(stk_data, tcal, d2i, bo_arr, bc_arr, lk_inst, lk_all_map, prof_map, hold_days=15, enable_lk=False, enable_wash=True)
    sc_comb10, _ = _eval_combined_portfolio(stk_data, tcal, d2i, bo_arr, bc_arr, lk_inst, lk_all_map, prof_map, hold_days=10)
    sc_comb12, _ = _eval_combined_portfolio(stk_data, tcal, d2i, bo_arr, bc_arr, lk_inst, lk_all_map, prof_map, hold_days=12)
    sc_comb15, tdf_comb15 = _eval_combined_portfolio(stk_data, tcal, d2i, bo_arr, bc_arr, lk_inst, lk_all_map, prof_map, hold_days=15)

    hypotheses.append(
        {
            "hypothesis": "有效机制A：首发6个月机构配售解禁·散户恐慌出清 (F+1买持15日)",
            "verdict": "VALIDATED_POSITIVE",
            "n_trades": int(sc_lk["sample_size"]),
            "months": int(sc_lk["periods_count"]),
            "monthly_excess_pct": round(float(sc_lk["excess_per_period_pct"]), 2),
            "raw_excess_pct": round(float(tdf_lk["ex"].mean()) * 100.0, 2) if not tdf_lk.empty else 0.0,
            "t_stat": round(float(sc_lk["t_stat"]), 2),
            "monthly_win_rate_pct": round(float(sc_lk["oos_win_rate_pct"]), 1),
            "recent_23_26_excess_pct": round(float(sc_lk.get("recent_2023_2026_excess_pct") or 0.0), 2),
            "hold_days": 15,
        }
    )
    hypotheses.append(
        {
            "hypothesis": "有效机制B：破发/近发行价缩量恐慌洗盘 (无解禁+盈利·持15日)",
            "verdict": "VALIDATED_POSITIVE",
            "n_trades": int(sc_wash["sample_size"]),
            "months": int(sc_wash["periods_count"]),
            "monthly_excess_pct": round(float(sc_wash["excess_per_period_pct"]), 2),
            "raw_excess_pct": round(float(tdf_wash["ex"].mean()) * 100.0, 2) if not tdf_wash.empty else 0.0,
            "t_stat": round(float(sc_wash["t_stat"]), 2),
            "monthly_win_rate_pct": round(float(sc_wash["oos_win_rate_pct"]), 1),
            "recent_23_26_excess_pct": round(float(sc_wash.get("recent_2023_2026_excess_pct") or 0.0), 2),
            "hold_days": 15,
        }
    )

    yearly_rows: List[Dict[str, Any]] = []
    if not tdf_comb15.empty:
        for yr, g in tdf_comb15.groupby("yr"):
            yearly_rows.append(
                {
                    "year": int(yr),
                    "n_trades": int(len(g)),
                    "mean_excess_pct": round(float(g["ex"].mean()) * 100.0, 2),
                    "mean_net_pct": round(float(g["net"].mean()) * 100.0, 2),
                    "trade_win_rate_pct": round(float((g["ex"] > 0).mean()) * 100.0, 1),
                }
            )
        qs = np.percentile(tdf_comb15["ex"].values * 100.0, [5, 10, 25, 50, 75, 90, 95])
        quantiles = {
            "p5": round(float(qs[0]), 1),
            "p10": round(float(qs[1]), 1),
            "p25": round(float(qs[2]), 1),
            "p50": round(float(qs[3]), 1),
            "p75": round(float(qs[4]), 1),
            "p90": round(float(qs[5]), 1),
            "p95": round(float(qs[6]), 1),
            "interval_80_label": f"{qs[1]:+.1f}% ~ {qs[5]:+.1f}% (80%区间)",
            "interval_90_label": f"{qs[0]:+.1f}% ~ {qs[6]:+.1f}% (90%区间)",
        }
    else:
        quantiles = {}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "universe_size_registration_ipos": len(stk_data),
        "benchmark": "000852.SH (中证1000)",
        "roundtrip_cost_bps": 28,
        "champion_metrics": sc_comb15,
        "plateau_grid": {
            "H10": sc_comb10,
            "H12": sc_comb12,
            "H15": sc_comb15,
        },
        "yearly_breakdown": yearly_rows,
        "trade_quantiles_pct": quantiles,
        "hypotheses_comparison": hypotheses,
    }

    out_path = hub.data_dir / "ipo_subnew_empirical.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved empirical IPO report -> {out_path}")
    print(
        f"Champion H15: Sci={sc_comb15['scientific_score']}, N={sc_comb15['sample_size']}, "
        f"m_ex={sc_comb15['excess_per_period_pct']:+.2f}%, t={sc_comb15['t_stat']:+.2f}, "
        f"DSR={sc_comb15['deflated_sharpe_prob']:.4f}, WR={sc_comb15['oos_win_rate_pct']:.1f}%"
    )
    return report


if __name__ == "__main__":
    main()
