"""
Empirical Study: Small-Cap Earnings Season Avoidance & Pre-Earnings PV Leakage Alpha
====================================================================================
Tests two sharp hypotheses on 8 years (2019-2026) of U3_MIDSMALL_LIQ strict PIT data:
  Part 1: Calendar / Earnings-Season Breakdown of O6 Champion (Jan, Apr, Aug, Oct vs non-earnings months)
          & exact OOS effect of switching to CSI300 ETF (510300) or Cash in April / Jan+Apr!
  Part 2: Exact Pre-Earnings Exposure Audit (holding a stock whose earnings NOTICE_DATE falls inside
          the next 14 calendar days vs non-earnings holdings).
  Part 3: Can Pre-Earnings Price-Volume features (strictly BEFORE NOTICE_DATE) predict:
          (a) Upcoming Earnings Surprise (profit YoY SJLTZ & forecast beat/miss)?
          (b) Actual tradable 10-day return across the announcement (distinguishing "quiet informed buying"
              vs "already priced-in buy-the-rumor-sell-the-news" vs "informed pre-dumping")?
"""
from __future__ import annotations

import math
import pathlib
import time
import warnings
from typing import Dict, List

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.research_u3_ablation_suite import (
    FUND_11,
    PANEL_PATH,
    PV_34_PURE,
    VAR_DIR,
    _concat_em,
    _cs_rank_z,
    _load_bench_fwd,
    _to_dt_ns,
    _zscore,
    attach_strict_pit_fundamentals,
    fit_quarterly_preds,
    sim_single,
)


def main() -> None:
    t0 = time.time()
    print("[1/3] Loading U3 panel + strict PIT fundamentals + future scheduled NOTICE_DATE...", flush=True)
    df = pd.read_parquet(PANEL_PATH)
    u3 = df[(df["fcap_yi"] >= 20.0) & (df["fcap_yi"] <= 250.0) & (df["adv20_wan"] >= 5000.0)].copy()
    del df
    u3 = attach_strict_pit_fundamentals(u3)

    # Load all lico (official quarterly/annual reports) & forecast notice dates for earnings-leakage study
    lico = _concat_em("lico", ["code", "NOTICE_DATE", "REPORTDATE", "SJLTZ", "YSTZ", "PARENT_NETPROFIT", "WEIGHTAVG_ROE"])
    lico["notice_dt"] = _to_dt_ns(lico["NOTICE_DATE"])
    lico["sjltz_next"] = pd.to_numeric(lico["SJLTZ"], errors="coerce")
    lico["np_next"] = pd.to_numeric(lico["PARENT_NETPROFIT"], errors="coerce")
    lico = lico.dropna(subset=["code", "notice_dt"]).sort_values("notice_dt").drop_duplicates(subset=["code", "notice_dt"], keep="last")

    fc = _concat_em("forecast", ["code", "NOTICE_DATE", "PREDICT_TYPE", "ADD_AMP_LOWER"])
    fc["notice_dt"] = _to_dt_ns(fc["NOTICE_DATE"])
    score_map = {"预增": 1.0, "扭亏": 1.0, "略增": 0.5, "续盈": 0.4, "减亏": 0.1, "不确定": 0.0, "略减": -0.4, "预减": -0.8, "续亏": -1.0, "首亏": -1.0, "增亏": -1.0}
    fc["fc_next_score"] = fc["PREDICT_TYPE"].astype(str).map(score_map)
    fc = fc.dropna(subset=["code", "notice_dt", "fc_next_score"]).sort_values("notice_dt").drop_duplicates(subset=["code", "notice_dt"], keep="last")

    # Forward merge_asof strictly within +14 calendar days (represents scheduled upcoming report window!)
    u3_s = u3.sort_values(["dt", "code"]).reset_index(drop=True)
    m_lico = pd.merge_asof(
        u3_s[["code", "dt"]], lico[["code", "notice_dt", "sjltz_next", "np_next"]],
        left_on="dt", right_on="notice_dt", by="code", direction="forward", allow_exact_matches=False, tolerance=pd.Timedelta("14D"),
    )
    m_fc = pd.merge_asof(
        u3_s[["code", "dt"]], fc[["code", "notice_dt", "fc_next_score"]],
        left_on="dt", right_on="notice_dt", by="code", direction="forward", allow_exact_matches=False, tolerance=pd.Timedelta("14D"),
    )
    u3_s["has_upcoming_report_14d"] = m_lico["notice_dt"].notna().astype(np.int8)
    u3_s["has_upcoming_fc_14d"] = m_fc["notice_dt"].notna().astype(np.int8)
    u3_s["has_upcoming_any_14d"] = ((u3_s["has_upcoming_report_14d"] == 1) | (u3_s["has_upcoming_fc_14d"] == 1)).astype(np.int8)
    u3_s["next_sjltz"] = m_lico["sjltz_next"].values
    u3_s["next_np_neg"] = (m_lico["np_next"] < 0).astype(float).values
    u3_s["next_fc_score"] = m_fc["fc_next_score"].values

    # ── PART 3 FIRST: Can pre-earnings PV predict upcoming earnings surprise?! ──
    print("\n" + "=" * 112)
    print("PART 3: CAN PRE-EARNINGS PRICE-VOLUME PREDICT UPCOMING EARNINGS SURPRISE? (Strictly < NOTICE_DATE, U3 2019-2026)")
    print("=" * 112)
    sub_rep = u3_s[(u3_s["date"] >= "2019-01-01") & (u3_s["has_upcoming_report_14d"] == 1) & u3_s["next_sjltz"].notna()].copy()
    sub_fc = u3_s[(u3_s["date"] >= "2019-01-01") & (u3_s["has_upcoming_fc_14d"] == 1) & u3_s["next_fc_score"].notna()].copy()
    print(f"Sample size: {len(sub_rep):,} pre-report observations | {len(sub_fc):,} pre-forecast observations")

    probe_feats = [
        ("ret_20d", "公告前20日涨幅"),
        ("ret_10d", "公告前10日涨幅"),
        ("ret_5d", "公告前5日涨幅"),
        ("ind_rel_ret_20d", "公告前20日相对行业超额"),
        ("up_down_vol_ratio_20d", "公告前20日涨跌日量比"),
        ("close_loc_10d", "公告前10日收盘K线位置"),
        ("vwap_bias_20d", "公告前20日收盘偏离均价"),
        ("pv_corr_20d", "公告前20日量价相关性"),
        ("turn_ratio_5_20", "公告前5日/20日换手放量比"),
        ("vol_20d", "公告前20日波动率"),
        ("pit_holder_num_chg", "此前公告股东户数变化"),
        ("pit_lhb_org_net", "此前20日机构龙虎榜净买"),
    ]
    print(f"  {'Feature':26s} | {'预测下期净利同比(Rank-IC)':22s} | {'预测业绩预告好坏(Rank-IC)':22s} | {'公告期实际10日收益(Rank-IC)':24s}")
    for col, cn in probe_feats:
        m1 = sub_rep[[col, "next_sjltz", "fwd10"]].dropna()
        m2 = sub_fc[[col, "next_fc_score", "fwd10"]].dropna()
        ic_sj = spearmanr(m1[col], m1["next_sjltz"]).statistic if len(m1) > 100 else 0.0
        ic_fc = spearmanr(m2[col], m2["next_fc_score"]).statistic if len(m2) > 100 else 0.0
        ic_ret = spearmanr(m1[col], m1["fwd10"]).statistic if len(m1) > 100 else 0.0
        print(f"  {cn:16s} ({col:18s}) | {ic_sj:+8.4f}               | {ic_fc:+8.4f}               | {ic_ret:+8.4f}")

    # Bucketing pre-earnings 20d return: Does "insider run-up" beat earnings AND does it earn money or "sell the news"?
    print("\n  [关键拆解：公告前20日涨幅分组 → 实际业绩好坏 vs 公告窗口10日真实收益（验证“买预期卖事实”）]")
    sub_rep["ret20_bin"] = pd.qcut(sub_rep["ret_20d"], 5, labels=["Q1_大跌(<-10%)", "Q2_小跌", "Q3_横盘", "Q4_温和上涨", "Q5_大涨抢跑"])
    for b, g in sub_rep.groupby("ret20_bin", observed=False):
        beat_rate = (g["next_sjltz"] > 20.0).mean() * 100.0
        loss_rate = (g["next_np_neg"] == 1.0).mean() * 100.0
        med_sj = g["next_sjltz"].median()
        avg_f10 = g["fwd10"].mean() * 100.0
        p5_f10 = g["fwd10"].quantile(0.05) * 100.0
        print(f"    {str(b):15s} (n={len(g):5d}) | 净利同比中位数={med_sj:+6.1f}% | 高增(>20%)率={beat_rate:4.1f}% | 亏损率={loss_rate:4.1f}% | 公告期10日实得收益={avg_f10:+5.2f}% (5%尾险={p5_f10:+5.1f}%)")

    # Compare holding across earnings vs NOT holding across earnings in full U3 pool
    print("\n" + "=" * 112)
    print("PART 2: FULL U3 UNIVERSE — CROSSING EARNINGS ANNOUNCEMENT vs NON-EARNINGS PERIODS (2019-2026)")
    print("=" * 112)
    u3_19 = u3_s[u3_s["date"] >= "2019-01-01"]
    for flag, lbl in [(0, "非财报窗口个股"), (1, "未来14天内披露财报/预告个股")]:
        g = u3_19[u3_19["has_upcoming_any_14d"] == flag]["fwd10"]
        print(f"  {lbl:26s} (n={len(g):6d}) | 10日均收益={g.mean()*100:+5.2f}% | 波动率={g.std()*100:5.2f}% | 5%尾险={g.quantile(0.05)*100:+5.1f}% | 跌超15%概率={(g<-0.15).mean()*100:4.2f}%")

    # ── PART 1: Monthly Breakdown of O6 Champion & April/Earnings Avoidance Test ──
    print("\n[2/3] Running O6 (LGBM+CatBoost+XGB+Ridge 45-feat) Monthly & Avoidance Test (2019-2026)...", flush=True)
    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    all_dates = sorted(u3_s["date"].unique().tolist())
    bm1000 = _load_bench_fwd(open_days, all_dates)

    # Also load CSI 300 forward 10d return for April rotation test (switching U3 -> 510300 in April!)
    d2i = {d: i for i, d in enumerate(open_days)}
    df300 = pd.read_parquet(VAR_DIR / "daily" / "000300.SH.parquet", columns=["date", "open", "close", "preclose"])
    df300["dstr"] = pd.to_datetime(df300["date"]).dt.strftime("%Y-%m-%d")
    df300 = df300.sort_values("dstr").set_index("dstr").reindex(open_days)
    c3, o3, p3 = df300["close"].values.astype(float), df300["open"].values.astype(float), df300["preclose"].values.astype(float)
    tri3 = np.cumprod(1.0 + np.where((p3 > 0) & np.isfinite(c3), c3 / p3 - 1.0, 0.0))
    bm300_10 = {}
    for gd in all_dates:
        ri = d2i[gd]; ent = ri + 1; xi = ent + 10
        bm300_10[gd] = float((c3[ent] / o3[ent]) * (tri3[xi - 1] / tri3[ent]) * (o3[xi] / p3[xi]) - 1.0) if (xi < len(open_days) and o3[ent] > 0 and p3[xi] > 0) else 0.0

    feat_45 = PV_34_PURE + FUND_11
    groups = {d: g.dropna(subset=["fwd10"]).reset_index(drop=True) for d, g in u3_s.groupby("date")}
    v_dates = [d for d in all_dates if d in groups and len(groups[d]) >= 100]
    bd = {d: (groups[d], _cs_rank_z(groups[d][feat_45].values), (pd.Series(groups[d]["fwd10"].values).rank(pct=True).values - 0.5).astype(np.float32)) for d in v_dates}

    p_lgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "lgb")
    p_cat = fit_quarterly_preds(bd, v_dates, "2019-01-01", "cat")
    p_xgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "xgb")
    p_rdg = fit_quarterly_preds(bd, v_dates, "2019-01-01", "ridge")
    p_o6 = {d: _zscore(0.40 * p_lgb[d] + 0.30 * p_cat[d] + 0.20 * p_xgb[d] + 0.10 * p_rdg[d]) for d in p_lgb}

    oos8 = [d for d in v_dates if d >= "2019-01-01"]
    r0 = sim_single(oos8[0::2], p_o6, bd, bm1000, 2, 25, 2.5, 0.60, 0.0015, 0.20, None)
    r1 = sim_single(oos8[1::2], p_o6, bd, bm1000, 2, 25, 2.5, 0.60, 0.0015, 0.20, None)

    # Monthly performance table of O6 Champion (combining P0 & P1 biweekly returns by signal month)
    print("\n" + "=" * 112)
    print("PART 1A: O6 CHAMPION MONTHLY BREAKDOWN (8-Year 2019-2026) — DOES IT BLEED IN EARNINGS MONTHS (JAN / APR / AUG / OCT)?")
    print("=" * 112)
    m_rows = []
    for ser in (r0["series"], r1["series"]):
        pdates, pa, ba, ea = ser
        for d, pr, br, er in zip(pdates, pa, ba, ea):
            m_rows.append({"month": int(d[5:7]), "p": pr, "bm": br, "ew": er, "ex_bm": pr - br, "ex_ew": pr - er, "r300": bm300_10[d]})
    mdf = pd.DataFrame(m_rows)
    for m in range(1, 13):
        g = mdf[mdf["month"] == m]
        tag = " [财报大月!]" if m in (1, 4, 8, 10) else ""
        print(
            f"  {m:2d}月{tag:10s} (n={len(g):2d}) | O6均收益={g['p'].mean()*100:+5.2f}% | 中证1000={g['bm'].mean()*100:+5.2f}% | "
            f"沪深300={g['r300'].mean()*100:+5.2f}% | O6超中证1000={g['ex_bm'].mean()*100:+5.2f}% (胜率={(g['ex_bm']>0).mean()*100:4.0f}%) | 超同池等权={g['ex_ew'].mean()*100:+5.2f}%"
        )

    # Test Earnings Avoidance Overlays on O6 Champion (8-Year 2019-2026 & 5-Year 2022-2026)
    print("\n" + "=" * 112)
    print("PART 1B: EARNINGS AVOIDANCE OVERLAY TESTS ON O6 CHAMPION (Dual-Tranche 2019-2026 & 2022-2026)")
    print("=" * 112)
    # Stock-level avoidance: filter out stocks with has_upcoming_any_14d == 1
    for win_lbl, oos_d in [("8-YEAR (2019-2026)", oos8), ("5-YEAR (2022-2026)", [d for d in oos8 if d >= "2022-01-01"])]:
        print(f"--- {win_lbl} ---")
        def _run_dual(flt_col=None, skip_months=(), switch_to_300=False):
            outs = []
            for ph in (0, 1):
                res = sim_single(oos_d[ph::2], p_o6, bd, bm1000, 2, 25, 2.5, 0.60, 0.0015, 0.20, flt_col)
                pdates, pa, ba, ea = res["series"]
                pa2 = pa.copy()
                for i, d in enumerate(pdates):
                    if int(d[5:7]) in skip_months:
                        pa2[i] = (bm300_10[d] - 0.0005) if switch_to_300 else 0.0
                yrs = len(pa2) / 24.2
                cagr_p = (float(np.prod(1.0 + pa2)) ** (1.0 / yrs) - 1.0) * 100.0
                cagr_b = (float(np.prod(1.0 + ba)) ** (1.0 / yrs) - 1.0) * 100.0
                ex = pa2 - ba
                ir = float((np.mean(ex) / (np.std(ex, ddof=1) + 1e-9)) * np.sqrt(24.2))
                nav = np.cumprod(1.0 + pa2)
                mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0)) * 100.0
                outs.append((cagr_p, cagr_p - cagr_b, ir, mdd))
            return tuple(round(0.5 * (outs[0][k] + outs[1][k]), 2 if k == 2 else 1) for k in range(4))

        for lbl, flt, sm, sw300 in [
            ("0_O6基准 (全年运行·不避财报)", None, (), False),
            ("1_个股级避雷 (剔除未来14天要发财报/预告个股)", "has_upcoming_any_14d", (), False),
            ("2_4月切沪深300ETF (避开4月小盘业绩大雷月)", None, (4,), True),
            ("3_1月+4月切沪深300ETF (避开1月预告+4月年报)", None, (1, 4), True),
            ("4_4月空仓现金 (避开4月)", None, (4,), False),
        ]:
            ca, ex, ir, mdd = _run_dual(flt, sm, sw300)
            print(f"  {lbl:44s} | 绝对年化={ca:+5.1f}% | 超中证1000={ex:+5.1f}% (IR={ir:4.2f}) | MDD={mdd:+5.1f}%")

    print(f"\n[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
