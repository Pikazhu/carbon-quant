"""
Fine-Grained Concentration Plateau Audit: Top-2 / Top-3 / Top-4 / Top-5 / Top-6
==============================================================================
Compares K = 2, 3, 4, 5, 6 (both max_per_ind=1 and max_per_ind=2) on the exact
O6 4-Model Ensemble (40% LGBM + 30% CatBoost + 20% XGBoost + 10% Ridge, 45 PIT features)
across 8-year (2019-2026) and 5-year (2022-2026) Dual-Tranche OOS, 0.15% & 0.22% costs,
Calmar ratio, IR, Phase-0 vs Phase-1 gap, worst 10-day period, and yearly stability.
"""
from __future__ import annotations

import json
import pathlib
import time
import warnings
from typing import Any, Dict

warnings.filterwarnings("ignore")

import pandas as pd

from scripts.research_u3_ablation_suite import (
    FUND_11,
    PANEL_PATH,
    PV_34_PURE,
    VAR_DIR,
    _cs_rank_z,
    _load_bench_fwd,
    _zscore,
    attach_strict_pit_fundamentals,
    fit_quarterly_preds,
)
from scripts.research_u3_concentration_audit import _sim_conc

OUT_JSON = pathlib.Path(r"e:\carbon量化\data_store\ml_models\a100_pv_dl\u3_top2to6_audit.json")


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(PANEL_PATH)
    u3 = df[(df["fcap_yi"] >= 20.0) & (df["fcap_yi"] <= 250.0) & (df["adv20_wan"] >= 5000.0)].copy()
    del df
    u3 = attach_strict_pit_fundamentals(u3)

    cal = pd.read_parquet(VAR_DIR / "trade_cal.parquet")
    cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2015-01-01") & (cal["dstr"] <= "2026-11-18")]["dstr"].tolist())
    all_dates = sorted(u3["date"].unique().tolist())
    bm_map = _load_bench_fwd(open_days, all_dates)

    feat_45 = PV_34_PURE + FUND_11
    groups = {d: g.dropna(subset=["fwd10"]).reset_index(drop=True) for d, g in u3.groupby("date")}
    v_dates = [d for d in all_dates if d in groups and len(groups[d]) >= 100]
    bd = {d: (groups[d], _cs_rank_z(groups[d][feat_45].values), (pd.Series(groups[d]["fwd10"].values).rank(pct=True).values - 0.5).astype("float32")) for d in v_dates}

    p_lgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "lgb")
    p_cat = fit_quarterly_preds(bd, v_dates, "2019-01-01", "cat")
    p_xgb = fit_quarterly_preds(bd, v_dates, "2019-01-01", "xgb")
    p_rdg = fit_quarterly_preds(bd, v_dates, "2019-01-01", "ridge")
    p_o6 = {d: _zscore(0.40 * p_lgb[d] + 0.30 * p_cat[d] + 0.20 * p_xgb[d] + 0.10 * p_rdg[d]) for d in p_lgb}

    oos8 = [d for d in v_dates if d >= "2019-01-01"]
    oos5 = [d for d in v_dates if d >= "2022-01-01"]

    # Consistent buffer keep-rank (~18) & EMA=0.60 across K=2..6 so K is the ONLY variable changing!
    specs = []
    for k in (2, 3, 4, 5, 6):
        bm_m = round(18.0 / float(k), 2)  # exact same Top-18 keep zone for fair comparison!
        specs.append((f"Top-{k} (每行业≤1)", k, bm_m, 0.60, 1))
        specs.append((f"Top-{k} (每行业≤2)", k, bm_m, 0.60, 2))

    out: Dict[str, Any] = {"oos_8yr": {}, "oos_5yr": {}}
    print("\n" + "=" * 140)
    print("FINE-GRAINED PLATEAU AUDIT: Top-2 / Top-3 / Top-4 / Top-5 / Top-6 (Exact O6 4-Model Ensemble, Keep-Zone=Top18, EMA=0.60)")
    print("=" * 140)
    for wlbl, oos_d, rkey in [("8-YEAR (2019-2026)", oos8, "oos_8yr"), ("5-YEAR (2022-2026)", oos5, "oos_5yr")]:
        print(f"\n--- {wlbl} ---")
        for name, k, bm_m, ema, icap in specs:
            r0 = _sim_conc(oos_d[0::2], p_o6, bd, bm_map, k, bm_m, ema, icap, 0.0015)
            r1 = _sim_conc(oos_d[1::2], p_o6, bd, bm_map, k, bm_m, ema, icap, 0.0015)
            r0_22 = _sim_conc(oos_d[0::2], p_o6, bd, bm_map, k, bm_m, ema, icap, 0.0022)
            r1_22 = _sim_conc(oos_d[1::2], p_o6, bd, bm_map, k, bm_m, ema, icap, 0.0022)
            avg = {}
            for key in r0:
                if key == "yr_ex":
                    avg[key] = {yr: round(0.5 * (r0["yr_ex"].get(yr, 0.0) + r1["yr_ex"].get(yr, 0.0)), 1) for yr in r0["yr_ex"]}
                else:
                    avg[key] = round(0.5 * (r0[key] + r1[key]), 2 if ("ir" in key or "mean" in key) else 1)
            avg["ex_bm_022"] = round(0.5 * (r0_22["ex_bm"] + r1_22["ex_bm"]), 1)
            avg["calmar"] = round(avg["cagr_abs"] / max(1.0, abs(avg["mdd"])), 2)
            avg["p0_ex"] = r0["ex_bm"]
            avg["p1_ex"] = r1["ex_bm"]
            avg["phase_gap"] = round(abs(r0["ex_bm"] - r1["ex_bm"]), 1)
            avg["pos_yrs"] = f"{sum(1 for v in avg['yr_ex'].values() if v > 0)}/{len(avg['yr_ex'])}"
            out[rkey][name] = avg
            print(
                f"  {name:18s} | 绝对={avg['cagr_abs']:+5.1f}% 超基准={avg['ex_bm']:+5.1f}%(IR={avg['ir_bm']:4.2f}) "
                f"超等权={avg['ex_ew']:+5.1f}% MDD={avg['mdd']:+5.1f}% Calmar={avg['calmar']:4.2f} "
                f"24Q1={avg['c24']:+5.1f}% 最差半月={avg['worst_10d_port_pct']:+5.1f}% 胜率={avg['per_win_ex_pct']:4.1f}% "
                f"@0.22%={avg['ex_bm_022']:+5.1f}% 换{avg['avg_trades_per_rebal']:3.1f}股 胜年={avg['pos_yrs']} [P0:{avg['p0_ex']:+.1f}/P1:{avg['p1_ex']:+.1f}]"
            )
            print(f"    ↳ 分年超基准={avg['yr_ex']}")

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
