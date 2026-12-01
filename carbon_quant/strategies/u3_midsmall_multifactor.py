from __future__ import annotations

import json
import math
import os
import pathlib
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

from carbon_quant.config import get_settings
from carbon_quant.data.cninfo_minefield_vault import CninfoMinefieldVault, get_cninfo_minefield_vault
from carbon_quant.data.hub import SHANGHAI_TZ, DataHub, get_data_hub
from carbon_quant.strategies.base import BaseQuantStrategy, SellPlan, StrategySignal
from carbon_quant.universes.index_registry import IndexRegistry, get_index_registry

# Exact verified O6 Champion feature list (34 pure PIT PV + 11 strict PIT Fundamental/Chip/LHB = 45)
PV_34_PURE: List[str] = [
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d",
    "dd20", "dd60", "dd120", "pos_120d", "rebound_low20",
    "log_turn_5d", "log_turn_20d", "turn_ratio_5_20", "turn_std_20d", "turn_cv_20d",
    "amihud_20d", "amihud_ratio_5_20",
    "overnight_gap_5d", "overnight_gap_10d", "intraday_body_10d", "close_loc_10d",
    "vwap_bias_5d", "vwap_bias_20d",
    "pv_corr_10d", "pv_corr_20d", "up_down_vol_ratio_20d",
    "vol_20d", "vol_comp_20_60", "hl_range_20d", "max_ret_20d", "ret_skew_20d",
    "log_float_mcap",
]

FUND_11_PIT: List[str] = [
    "pit_roe_ann", "pit_profit_yoy", "pit_rev_yoy", "pit_gross_margin",
    "pit_ocf_quality", "pit_ep_float", "pit_profit_margin",
    "pit_forecast_score", "pit_holder_num_chg", "pit_lhb_org_net", "pit_goodwill_ratio",
]

ALL_45_FEATURES: List[str] = PV_34_PURE + FUND_11_PIT

# Verified 8-Year (2019-2026) & 5-Year (2022-2026) Strict OOS Audit Metrics (u3_concentration_audit.json & u3_cninfo_gate_audit.json)
O6_VERIFIED_BACKTEST_SUMMARY: Dict[str, Any] = {
    "strategy_version": "O6_Stack_45_4ModEns_Top5_IndCap2_Gate4CSRC",
    "universe_rule": "全A流动性中小盘 (非ST / 上市≥60交易日 / 流通市值 20~250亿 / 20日均成交 ≥5,000万)",
    "minefield_gate_rule": "实证硬门禁自动剔除：未来30日解禁≥5% / 近30日大股东或高管(≥1000万)减持 / 高商誉≥35% / 近180日证监会立案或退市警示；另对候选股礼貌拉取巨潮公告做双向分值修正（确认无负面小幅加分，司法拍卖/轮候冻结/监管问询/低现金扣分）",
    "cadence_rule": "每 10 个交易日（约2周）调仓，每次仅换 2~3 只（也可拆成双切片每周仅调 1~2 只），1~3 分钟手动完成",
    "portfolio_rule": "默认精选 Top-5（每只约20%，100万≈20万/只，同行业≤2只），EMA平滑(0.60)+前18名续持缓冲带；支持切换极致 Top-3（每行业≤1只）",
    "execution_assumption": "严格PIT零前视 (公告日<信号日)，T+1开盘成交，涨停买不进顺延递补，跌停顺延卖，扣0.15%双边实盘费率",
    "oos_8yr": {
        "period": "2019-01 ~ 2026-10 (8年完整牛熊 · Top-5精选+实证排雷门禁版)",
        "ic": 0.1173,
        "cagr_abs_pct": 29.4,
        "excess_vs_csi1000_pct": 24.6,
        "ir_vs_csi1000": 1.04,
        "pure_alpha_vs_ew_pct": 21.5,
        "ir_vs_ew": 0.91,
        "mdd_abs_pct": -23.6,
        "crash_2024q1_pct": 2.3,
        "avg_turnover_pct": 54.0,
        "avg_trades_per_rebal": 2.7,
        "port_10d_mean_pct": 1.21,
        "port_10d_range_80": "-4.8% ~ +6.8%",
        "stock_10d_range_80": "-7.0% ~ +9.5%",
        "worst_10d_port_pct": -16.4,
        "per_win_ex_pct": 57.5,
        "positive_years": "7/8 (双相位均值; 2020-2026 连续7年全胜基线)",
        "yearly_excess_vs_csi1000": {
            "2019": 30.5, "2020": -6.5, "2021": 43.9, "2022": 26.7,
            "2023": 27.9, "2024": 16.6, "2025": 40.5, "2026": 23.9,
        },
    },
    "oos_5yr": {
        "period": "2022-01 ~ 2026-10 (近5年 · Top-5精选+实证排雷门禁版，同期中证1000 -3.1%/年)",
        "ic": 0.1143,
        "cagr_abs_pct": 24.7,
        "excess_vs_csi1000_pct": 27.8,
        "ir_vs_csi1000": 1.22,
        "pure_alpha_vs_ew_pct": 22.8,
        "ir_vs_ew": 1.02,
        "mdd_abs_pct": -22.4,
        "crash_2024q1_pct": 2.3,
        "avg_turnover_pct": 58.0,
        "avg_trades_per_rebal": 2.9,
        "positive_years": "5/5",
    },
    "concentration_comparison_8yr": {
        "top3": {"cagr_abs": 27.8, "ex_bm": 23.0, "ir_bm": 0.88, "mdd": -28.3, "trades": 1.7, "port_range": "-5.6% ~ +7.4%", "stock_range": "-7.0% ~ +9.6%", "win_ex": 55.2, "max_per_ind": 1},
        "top5": {"cagr_abs": 29.4, "ex_bm": 24.6, "ir_bm": 1.04, "mdd": -23.6, "trades": 2.7, "port_range": "-4.8% ~ +6.8%", "stock_range": "-7.0% ~ +9.5%", "win_ex": 57.5, "max_per_ind": 2},
        "top10": {"cagr_abs": 21.4, "ex_bm": 16.6, "ir_bm": 0.83, "mdd": -25.0, "trades": 5.2, "port_range": "-5.0% ~ +6.2%", "stock_range": "-6.9% ~ +8.8%", "win_ex": 55.8, "max_per_ind": 2},
        "top25": {"cagr_abs": 20.1, "ex_bm": 15.3, "ir_bm": 0.79, "mdd": -26.2, "trades": 11.4, "port_range": "-4.5% ~ +5.8%", "stock_range": "-6.8% ~ +8.5%", "win_ex": 58.0, "max_per_ind": 5},
    },
    "daily_rotation_audit_5yr": {
        "period": "2022-01 ~ 2026-11 (5年逐日T+1开盘严格样本外 · Top-5等权 · 单行业≤2 · Gate_4硬门禁)",
        "baseline_sched10d": {"cagr_abs": 14.7, "ex_csi1000": 18.6, "ir": 0.98, "mdd": -29.1, "swaps_per_week": 1.63},
        "sched10d_tp20_reinvest": {"cagr_abs": 18.6, "ex_csi1000": 22.6, "ir": 1.17, "mdd": -29.1, "swaps_per_week": 1.65},
        "daily_opportunistic_swap": {
            "rule": "盘中/每日刷新评分，持有满≥3交易日后若排名跌出前80名、或与候补#1分差≥0.80σ且跌出前35名、或累计暴涨≥+20%且跌出前15名、或触发排雷硬门禁，则次日开盘(或尾盘决策窗)换入当前最高期望未持仓标的；否则拿稳不动",
            "cagr_abs_015": 28.6,
            "ex_csi1000_015": 32.5,
            "ir_015": 1.65,
            "ex_csi1000_022": 30.8,
            "ir_022": 1.57,
            "mdd": -29.2,
            "swaps_per_week": 2.06,
            "avg_hold_trading_days": 12.1,
            "yearly_excess": {"2022": 46.0, "2023": 16.0, "2024": 25.0, "2025": 45.0, "2026": 32.0},
        },
    },
}


def _to_dt_ns(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").astype("datetime64[ns]")


def _corr_1d(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 5:
        return 0.0
    xs, ys = x[m], y[m]
    sx, sy = float(np.std(xs)), float(np.std(ys))
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    return float(np.corrcoef(xs, ys)[0, 1])


def _cs_rank_z(arr: np.ndarray) -> np.ndarray:
    """Cross-sectional tie-safe rank-to-std [-1.732, +1.732] strictly inside U3 universe."""
    from scipy.stats import rankdata

    n, d = arr.shape
    out = np.zeros((n, d), dtype=np.float32)
    if n == 0:
        return out
    for j in range(d):
        col = arr[:, j].astype(np.float64)
        fin = np.isfinite(col)
        m = int(fin.sum())
        if m < 5:
            continue
        r_valid = (rankdata(col[fin], method="average") - 0.5) / float(m)
        z_valid = (r_valid - 0.5) * 3.4641016
        out[fin, j] = z_valid.astype(np.float32)
        out[~fin, j] = 0.0  # Explicit neutral center for missing values
    return out


def _zscore(a: np.ndarray) -> np.ndarray:
    s = float(np.std(a))
    return (a - float(np.mean(a))) / (s if s > 1e-8 else 1.0)


def _concat_em_files(var_dir: pathlib.Path, subdir: str, cols: List[str], recent_files_only: Optional[int] = None) -> pd.DataFrame:
    folder = var_dir / "em" / subdir
    if not folder.exists():
        return pd.DataFrame(columns=cols)
    files = sorted(folder.glob("*.parquet"))
    if recent_files_only is not None and len(files) > recent_files_only:
        files = files[-recent_files_only:]
    frames: List[pd.DataFrame] = []
    for p in files:
        try:
            d = pd.read_parquet(p)
            keep = [c for c in cols if c in d.columns]
            if keep and len(d) > 0:
                frames.append(d[keep])
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def attach_pit_fundamentals_to_frame(
    df_in: pd.DataFrame,
    var_dir: pathlib.Path,
    recent_files_only: Optional[int] = None,
) -> pd.DataFrame:
    """
    Attaches the exact 11 strict-PIT fundamental/chip/LHB features PLUS informational risk badges.
    Strictly enforces `notice_date < signal_date` (`allow_exact_matches=False`) for zero look-ahead.
    """
    df = df_in.copy()
    df["dt"] = _to_dt_ns(df["date"])
    df = df.sort_values(["dt", "code"]).reset_index(drop=True)

    # 1. em/lico financial indicators
    lico = _concat_em_files(
        var_dir, "lico",
        ["code", "NOTICE_DATE", "REPORTDATE", "BASIC_EPS", "TOTAL_OPERATE_INCOME",
         "PARENT_NETPROFIT", "WEIGHTAVG_ROE", "YSTZ", "SJLTZ", "MGJYXJJE", "XSMLL"],
        recent_files_only=(recent_files_only * 4 if recent_files_only else None),
    )
    if not lico.empty:
        lico["notice_dt"] = _to_dt_ns(lico["NOTICE_DATE"])
        lico["rep_dt"] = _to_dt_ns(lico["REPORTDATE"])
        lico = lico.dropna(subset=["code", "notice_dt"]).sort_values(["notice_dt", "rep_dt"])
        lico = lico.drop_duplicates(subset=["code", "notice_dt"], keep="last")
        rmon = lico["rep_dt"].dt.month.fillna(12)
        ann_mult = np.where(rmon == 3, 4.0, np.where(rmon == 6, 2.0, np.where(rmon == 9, 4.0 / 3.0, 1.0)))
        lico["pit_roe_ann"] = pd.to_numeric(lico["WEIGHTAVG_ROE"], errors="coerce") * ann_mult
        lico["pit_profit_ann"] = pd.to_numeric(lico["PARENT_NETPROFIT"], errors="coerce") * ann_mult
        lico["pit_rev_ann"] = pd.to_numeric(lico["TOTAL_OPERATE_INCOME"], errors="coerce") * ann_mult
        lico["pit_profit_yoy"] = pd.to_numeric(lico["SJLTZ"], errors="coerce").clip(-200, 500)
        lico["pit_rev_yoy"] = pd.to_numeric(lico["YSTZ"], errors="coerce").clip(-100, 300)
        lico["pit_gross_margin"] = pd.to_numeric(lico["XSMLL"], errors="coerce").clip(-50, 100)
        eps = pd.to_numeric(lico["BASIC_EPS"], errors="coerce")
        ocf = pd.to_numeric(lico["MGJYXJJE"], errors="coerce")
        lico["pit_ocf_quality"] = (ocf / (np.abs(eps) + 0.10)).clip(-10, 10)
        lico["pit_profit_margin"] = (lico["pit_profit_ann"] / (np.abs(lico["pit_rev_ann"]) + 1e7)).clip(-1.0, 1.0)
        lico["pit_is_loss"] = (pd.to_numeric(lico["PARENT_NETPROFIT"], errors="coerce") < 0).astype(np.int8)
        l_keep = [
            "code", "notice_dt", "pit_roe_ann", "pit_profit_ann", "pit_profit_yoy",
            "pit_rev_yoy", "pit_gross_margin", "pit_ocf_quality", "pit_profit_margin", "pit_is_loss",
        ]
        df = pd.merge_asof(
            df, lico[l_keep].sort_values("notice_dt"),
            left_on="dt", right_on="notice_dt", by="code",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("420D"),
        ).drop(columns=["notice_dt"])
        df["pit_ep_float"] = (df["pit_profit_ann"] / (df["fcap_yi"].clip(lower=1.0) * 1e8)).clip(-0.5, 0.5)
    else:
        for c in ("pit_roe_ann", "pit_profit_yoy", "pit_rev_yoy", "pit_gross_margin", "pit_ocf_quality", "pit_ep_float", "pit_profit_margin"):
            df[c] = np.nan
        df["pit_is_loss"] = 0

    # 2. em/forecast
    fc = _concat_em_files(var_dir, "forecast", ["code", "NOTICE_DATE", "PREDICT_TYPE", "ADD_AMP_LOWER"], recent_files_only=recent_files_only)
    if not fc.empty:
        fc["notice_dt"] = _to_dt_ns(fc["NOTICE_DATE"])
        fc = fc.dropna(subset=["code", "notice_dt"]).sort_values("notice_dt")
        score_map = {
            "预增": 1.0, "扭亏": 1.0, "略增": 0.5, "续盈": 0.4, "减亏": 0.1,
            "不确定": 0.0, "略减": -0.4, "预减": -0.8, "续亏": -1.0, "首亏": -1.0, "增亏": -1.0,
        }
        fc["pit_forecast_score"] = fc["PREDICT_TYPE"].astype(str).map(score_map).fillna(0.0)
        fc["pit_fc_label"] = fc["PREDICT_TYPE"].astype(str)
        amp_lo = pd.to_numeric(fc["ADD_AMP_LOWER"], errors="coerce").fillna(0.0)
        fc["pit_fc_bad"] = (
            fc["pit_fc_label"].isin(["首亏", "续亏", "增亏"])
            | ((fc["pit_fc_label"] == "预减") & (amp_lo <= -50.0))
        ).astype(np.int8)
        fc = fc.drop_duplicates(subset=["code", "notice_dt"], keep="last")
        df = pd.merge_asof(
            df, fc[["code", "notice_dt", "pit_forecast_score", "pit_fc_bad", "pit_fc_label"]].sort_values("notice_dt"),
            left_on="dt", right_on="notice_dt", by="code",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("120D"),
        ).drop(columns=["notice_dt"])
    else:
        df["pit_forecast_score"] = 0.0
        df["pit_fc_bad"] = 0
        df["pit_fc_label"] = ""
    df["pit_forecast_score"] = df["pit_forecast_score"].fillna(0.0)
    df["pit_fc_bad"] = df["pit_fc_bad"].fillna(0).astype(np.int8)

    # 3. em/holder_num (chip concentration)
    hn = _concat_em_files(var_dir, "holder_num", ["code", "HOLD_NOTICE_DATE", "HOLDER_NUM_RATIO"], recent_files_only=(recent_files_only * 4 if recent_files_only else None))
    if not hn.empty:
        hn["notice_dt"] = _to_dt_ns(hn["HOLD_NOTICE_DATE"])
        hn["pit_holder_num_chg"] = pd.to_numeric(hn["HOLDER_NUM_RATIO"], errors="coerce").clip(-60, 100)
        hn = hn.dropna(subset=["code", "notice_dt"]).sort_values("notice_dt").drop_duplicates(subset=["code", "notice_dt"], keep="last")
        df = pd.merge_asof(
            df, hn[["code", "notice_dt", "pit_holder_num_chg"]],
            left_on="dt", right_on="notice_dt", by="code",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("180D"),
        ).drop(columns=["notice_dt"])
    else:
        df["pit_holder_num_chg"] = np.nan

    # 4. em/goodwill (strict NOTICE_DATE < dt, sorted by notice_dt + rep_dt; negative equity maps to 9.99 hard veto!)
    gw = _concat_em_files(var_dir, "goodwill", ["code", "NOTICE_DATE", "REPORT_DATE", "SUMSHEQUITY_RATIO"], recent_files_only=recent_files_only)
    if not gw.empty:
        gw["notice_dt"] = _to_dt_ns(gw["NOTICE_DATE"])
        gw["rep_dt"] = _to_dt_ns(gw["REPORT_DATE"]) if "REPORT_DATE" in gw.columns else gw["notice_dt"]
        raw_gw_r = pd.to_numeric(gw["SUMSHEQUITY_RATIO"], errors="coerce")
        gw["pit_goodwill_ratio"] = np.where(raw_gw_r < 0, 9.99, raw_gw_r.clip(0, 2.0))
        gw = gw.dropna(subset=["code", "notice_dt"]).sort_values(["notice_dt", "rep_dt"]).drop_duplicates(subset=["code", "notice_dt"], keep="last")
        df = pd.merge_asof(
            df, gw[["code", "notice_dt", "pit_goodwill_ratio"]],
            left_on="dt", right_on="notice_dt", by="code",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("420D"),
        ).drop(columns=["notice_dt"])
    else:
        df["pit_goodwill_ratio"] = 0.0
    df["pit_goodwill_ratio"] = df["pit_goodwill_ratio"].fillna(0.0)

    # 5. em/lhb_org (institutional net buy in past 28 calendar days)
    lhb = _concat_em_files(var_dir, "lhb_org", ["code", "TRADE_DATE", "NET"], recent_files_only=recent_files_only)
    if not lhb.empty:
        lhb["t_dt"] = _to_dt_ns(lhb["TRADE_DATE"])
        lhb["net_val"] = pd.to_numeric(lhb["NET"], errors="coerce").fillna(0.0)
        lhb = lhb.dropna(subset=["code", "t_dt"]).groupby(["code", "t_dt"], as_index=False)["net_val"].sum().sort_values("t_dt")
        lhb["cum_net"] = lhb.groupby("code")["net_val"].cumsum()
        lhb_s = lhb[["code", "t_dt", "cum_net"]].sort_values("t_dt")
        m_now = pd.merge_asof(df[["code", "dt"]], lhb_s, left_on="dt", right_on="t_dt", by="code", direction="backward", allow_exact_matches=False)["cum_net"].fillna(0.0).values
        df_lag = df[["code"]].copy()
        df_lag["dt_lag"] = df["dt"] - pd.Timedelta("28D")
        df_lag_s = df_lag.sort_values("dt_lag")
        m_old = pd.merge_asof(df_lag_s, lhb_s, left_on="dt_lag", right_on="t_dt", by="code", direction="backward", allow_exact_matches=False)
        m_old_v = pd.Series(m_old["cum_net"].fillna(0.0).values, index=df_lag_s.index).reindex(df.index).values
        df["pit_lhb_org_net"] = ((m_now - m_old_v) / (df["fcap_yi"].clip(lower=1.0) * 1e8)).clip(-0.1, 0.1)
    else:
        df["pit_lhb_org_net"] = 0.0

    # 6. Informational risk badges (lockup >=5% summing multi-tranches on FREE_DATE in next 30d & holder reduction in past 30d)
    lk = _concat_em_files(var_dir, "lockup", ["code", "FREE_DATE", "FREE_RATIO", "TOTAL_RATIO", "TOTALSHARES_RATIO"], recent_files_only=recent_files_only)
    if not lk.empty:
        lk["free_dt"] = _to_dt_ns(lk["FREE_DATE"])
        r_tot = pd.to_numeric(lk.get("TOTALSHARES_RATIO"), errors="coerce") if "TOTALSHARES_RATIO" in lk.columns else pd.Series(np.nan, index=lk.index)
        r_old = pd.to_numeric(lk.get("TOTAL_RATIO"), errors="coerce") if "TOTAL_RATIO" in lk.columns else pd.Series(np.nan, index=lk.index)
        r_free = pd.to_numeric(lk.get("FREE_RATIO"), errors="coerce") if "FREE_RATIO" in lk.columns else pd.Series(np.nan, index=lk.index)
        lk["ratio"] = r_tot.fillna(r_old).fillna(r_free).fillna(0.0)
        lk = lk[lk["free_dt"].notna() & (lk["ratio"] > 0)].groupby(["code", "free_dt"], as_index=False)["ratio"].sum()
        lk = lk[lk["ratio"] >= 0.05][["code", "free_dt", "ratio"]].sort_values("free_dt")
        if not lk.empty:
            df = pd.merge_asof(
                df, lk.rename(columns={"ratio": "pit_lockup_30d"}),
                left_on="dt", right_on="free_dt", by="code",
                direction="forward", allow_exact_matches=True, tolerance=pd.Timedelta("30D"),
            ).drop(columns=["free_dt"])
        else:
            df["pit_lockup_30d"] = 0.0
    else:
        df["pit_lockup_30d"] = 0.0
    df["pit_lockup_30d"] = df["pit_lockup_30d"].fillna(0.0)

    hc = _concat_em_files(var_dir, "holder_chg", ["code", "NOTICE_DATE", "DIRECTION", "CHANGE_FREE_RATIO"], recent_files_only=recent_files_only)
    if not hc.empty:
        hc["notice_dt"] = _to_dt_ns(hc["NOTICE_DATE"])
        hc = hc[(hc["DIRECTION"].astype(str) == "减持") & hc["notice_dt"].notna()].copy()
        hc["red_ratio"] = pd.to_numeric(hc["CHANGE_FREE_RATIO"], errors="coerce").fillna(0.5).abs()
        hc = hc[hc["red_ratio"] >= 0.5].sort_values("notice_dt").drop_duplicates(subset=["code", "notice_dt"], keep="last")
        if not hc.empty:
            df = pd.merge_asof(
                df, hc[["code", "notice_dt", "red_ratio"]],
                left_on="dt", right_on="notice_dt", by="code",
                direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("30D"),
            ).drop(columns=["notice_dt"])
        else:
            df["red_ratio"] = np.nan
    else:
        df["red_ratio"] = np.nan
    df["pit_reduce_recent"] = df["red_ratio"].notna().astype(np.int8)
    df["pit_is_loss"] = df["pit_is_loss"].fillna(0).astype(np.int8)

    # 7. em/exec_hold (insider/executive net selling in past 30d, strict CHANGE_DATE < dt; empirically proven Gate_4!)
    eh = _concat_em_files(var_dir, "exec_hold", ["code", "CHANGE_DATE", "CHANGE_SHARES", "CHANGE_AMOUNT"], recent_files_only=recent_files_only)
    if not eh.empty:
        eh["c_dt"] = _to_dt_ns(eh["CHANGE_DATE"])
        eh["sh"] = pd.to_numeric(eh["CHANGE_SHARES"], errors="coerce").fillna(0.0)
        eh["amt"] = pd.to_numeric(eh["CHANGE_AMOUNT"], errors="coerce").fillna(0.0)
        eh_sell = eh[(eh["sh"] < 0) & eh["c_dt"].notna()].groupby(["code", "c_dt"], as_index=False)["amt"].sum().sort_values("c_dt")
        if not eh_sell.empty:
            eh_sell["cum_sell"] = eh_sell.groupby("code")["amt"].cumsum()
            eh_s = eh_sell[["code", "c_dt", "cum_sell"]].sort_values("c_dt")
            m_now_e = pd.merge_asof(df[["code", "dt"]], eh_s, left_on="dt", right_on="c_dt", by="code", direction="backward", allow_exact_matches=False)["cum_sell"].fillna(0.0).values
            df_lag_e = df[["code"]].copy()
            df_lag_e["dt_lag"] = df["dt"] - pd.Timedelta("30D")
            df_lag_es = df_lag_e.sort_values("dt_lag")
            m_old_e = pd.merge_asof(df_lag_es, eh_s, left_on="dt_lag", right_on="c_dt", by="code", direction="backward", allow_exact_matches=False)
            m_old_ev = pd.Series(m_old_e["cum_sell"].fillna(0.0).values, index=df_lag_es.index).reindex(df.index).values
            df["pit_exec_sell_30d_wan"] = np.abs(m_now_e - m_old_ev) / 1e4
        else:
            df["pit_exec_sell_30d_wan"] = 0.0
    else:
        df["pit_exec_sell_30d_wan"] = 0.0
    df["pit_exec_sell_30d_wan"] = df["pit_exec_sell_30d_wan"].fillna(0.0)

    # 8. em/balance (strict NOTICE_DATE < dt): cash & debt_ratio for cash-crunch overlay
    bal = _concat_em_files(
        var_dir, "balance",
        ["code", "NOTICE_DATE", "REPORT_DATE", "TOTAL_ASSETS", "TOTAL_LIABILITIES", "MONETARYFUNDS", "DEBT_ASSET_RATIO"],
        recent_files_only=(recent_files_only * 4 if recent_files_only else None),
    )
    if not bal.empty:
        bal["notice_dt"] = _to_dt_ns(bal["NOTICE_DATE"])
        bal["rep_dt"] = _to_dt_ns(bal["REPORT_DATE"]) if "REPORT_DATE" in bal.columns else bal["notice_dt"]
        bal = bal.dropna(subset=["code", "notice_dt"]).sort_values(["notice_dt", "rep_dt"]).drop_duplicates(subset=["code", "notice_dt"], keep="last")
        ta = pd.to_numeric(bal["TOTAL_ASSETS"], errors="coerce") / 1e8
        tl = pd.to_numeric(bal["TOTAL_LIABILITIES"], errors="coerce") / 1e8
        bal["pit_cash_yi"] = pd.to_numeric(bal["MONETARYFUNDS"], errors="coerce") / 1e8
        dr_raw = pd.to_numeric(bal["DEBT_ASSET_RATIO"], errors="coerce")
        bal["pit_debt_ratio"] = dr_raw.fillna((tl / ta.clip(lower=1e-4)) * 100.0)
        df = pd.merge_asof(
            df, bal[["code", "notice_dt", "pit_cash_yi", "pit_debt_ratio"]].sort_values("notice_dt"),
            left_on="dt", right_on="notice_dt", by="code",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta("420D"),
        ).drop(columns=["notice_dt"])
    else:
        df["pit_cash_yi"] = np.nan
        df["pit_debt_ratio"] = np.nan
    return df


def _extract_single_stock_features_from_df(
    df: pd.DataFrame,
    code_full: str,
    live_quote: Optional[Dict[str, Any]] = None,
    live_quote_date: Optional[str] = None,
    intraday_vol_scale: float = 1.0,
    force_include: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Computes the exact 34 PV features on the tail ~160 rows of `df`, optionally appending
    today's live intraday Tencent quote bar (with full-day volume/turnover scaling) when
    `live_quote_date > last_parquet_date`.
    When `force_include=True` (used for active held positions), computes real scores even if
    20d turnover or float mcap drifted slightly outside the new-buy liquidity gate.
    """
    c6 = code_full[:6]
    try:
        n = len(df)
        if n < 126:
            return None
        dstrs = df["dstr"].values
        ts_a = np.nan_to_num(df["tradestatus"].values, nan=0).astype(np.int8)
        st_a = np.nan_to_num(df["is_st"].values, nan=0).astype(np.int8)
        amt_a = np.nan_to_num(df["amount"].values.astype(np.float64), nan=0.0)
        c_a = df["close"].values.astype(np.float64)
        o_a = df["open"].values.astype(np.float64)
        h_a = df["high"].values.astype(np.float64)
        l_a = df["low"].values.astype(np.float64)
        p_a = df["preclose"].values.astype(np.float64)
        v_a = np.nan_to_num(df["volume"].values.astype(np.float64), nan=0.0)
        t_a = df["turnover_pct"].values.astype(np.float64)
        last_bar_date = str(dstrs[-1])
        used_live = False

        if (
            live_quote
            and live_quote_date
            and str(live_quote_date)[:10] > last_bar_date
            and not live_quote.get("is_stale")
            and float(live_quote.get("price") or 0.0) > 0
            and float(live_quote.get("last_close") or 0.0) > 0
            and float(live_quote.get("amount_rmb") or 0.0) > 0
        ):
            q_px = float(live_quote["price"])
            q_pre = float(live_quote["last_close"])
            q_open = float(live_quote.get("open") or q_px)
            q_hi = max(float(live_quote.get("high") or q_px), q_px, q_open)
            q_lo = min(float(live_quote.get("low") or q_px), q_px, q_open)
            q_amt = float(live_quote["amount_rmb"]) * max(1.0, float(intraday_vol_scale))
            q_turn = float(live_quote.get("turnover_pct") or 0.0) * max(1.0, float(intraday_vol_scale))
            q_vol = q_amt / max(q_px, 1e-4)
            q_name = str(live_quote.get("name") or "")
            q_st = 1 if ("ST" in q_name.upper() or "退" in q_name) else int(st_a[-1])
            ts_a = np.append(ts_a, np.int8(1))
            st_a = np.append(st_a, np.int8(q_st))
            amt_a = np.append(amt_a, q_amt)
            c_a = np.append(c_a, q_px)
            o_a = np.append(o_a, q_open)
            h_a = np.append(h_a, q_hi)
            l_a = np.append(l_a, q_lo)
            p_a = np.append(p_a, q_pre)
            v_a = np.append(v_a, q_vol)
            t_a = np.append(t_a, q_turn if q_turn > 0 else np.nan)
            last_bar_date = str(live_quote_date)[:10]
            used_live = True

        ri = len(c_a) - 1
        if ri < 125:
            return None
        if st_a[ri] == 1 or ts_a[ri] != 1 or amt_a[ri] <= 0 or not np.isfinite(c_a[ri]) or p_a[ri] <= 0:
            return None

        # Use last 20 COMPLETED daily bars during intraday overlay so half-day morning turnover
        # never flickers borderline stocks (e.g. ~5,000万) in and out of the universe!
        w20_amt = amt_a[ri - 20 : ri] if (used_live and ri >= 20) else amt_a[ri - 19 : ri + 1]
        adv20_wan = float(np.mean(w20_amt)) / 1e4

        with np.errstate(divide="ignore", invalid="ignore"):
            fcap_yi_arr = np.where((t_a > 0.01) & (amt_a > 0), (amt_a / (t_a / 100.0)) / 1e8, np.nan)
        fc_slice = fcap_yi_arr[ri - 9 : ri + 1]
        fc_valid = fc_slice[np.isfinite(fc_slice)]
        if len(fc_valid) == 0 and not (used_live and float((live_quote or {}).get("float_mcap_yi") or 0.0) > 1.0):
            if not force_include:
                return None
            fcap_val = 50.0
        else:
            fcap_val = float(np.median(fc_valid)) if len(fc_valid) > 0 else 50.0
        if used_live and float((live_quote or {}).get("float_mcap_yi") or 0.0) > 1.0:
            fcap_val = float(live_quote["float_mcap_yi"])

        eligible_new_buy = bool(adv20_wan >= 5000.0 and 20.0 <= fcap_val <= 250.0)
        if not eligible_new_buy and not force_include:
            return None

        with np.errstate(divide="ignore", invalid="ignore"):
            dr = np.where((p_a > 0) & np.isfinite(c_a), c_a / p_a - 1.0, np.nan)
            dr_clean = np.where(np.isfinite(dr), np.clip(dr, -0.90, 3.0), 0.0)
            tri = np.cumprod(1.0 + dr_clean)
            vwap = np.where((v_a > 0) & (amt_a > 0), amt_a / v_a, c_a)
            ogap = np.where((p_a > 0) & np.isfinite(o_a), o_a / p_a - 1.0, np.nan)
            ibody = np.where((o_a > 0) & np.isfinite(c_a), c_a / o_a - 1.0, np.nan)
            hlr = np.where((c_a > 0) & np.isfinite(h_a) & np.isfinite(l_a), (h_a - l_a) / c_a, np.nan)
            cloc = np.where((h_a > l_a + 1e-6), (c_a - l_a) / (h_a - l_a), 0.5)
            vbias = np.where((vwap > 0) & np.isfinite(c_a), c_a / vwap - 1.0, 0.0)
            amihud = np.where(amt_a > 1e5, np.abs(dr_clean) / (amt_a / 1e8), np.nan)

        t_ri = tri[ri]
        tri_20 = tri[ri - 19 : ri + 1]
        tri_60 = tri[ri - 59 : ri + 1]
        tri_120 = tri[ri - 119 : ri + 1]
        mn120, mx120 = float(np.min(tri_120)), float(np.max(tri_120))
        pos_120d = (t_ri - mn120) / (mx120 - mn120) if mx120 > mn120 + 1e-9 else 0.5

        tu20 = t_a[ri - 19 : ri + 1]
        tu5 = t_a[ri - 4 : ri + 1]
        tu20_v = tu20[np.isfinite(tu20)]
        tu5_v = tu5[np.isfinite(tu5)]
        if (len(tu20_v) < 10 or len(tu5_v) < 3) and not force_include:
            return None
        t5_m = float(np.mean(tu5_v)) if len(tu5_v) > 0 else 1.0
        t20_m = float(np.mean(tu20_v)) if len(tu20_v) > 0 else t5_m
        t20_sd = float(np.std(tu20_v)) if len(tu20_v) > 0 else 0.1

        am20 = amihud[ri - 19 : ri + 1]
        am5 = amihud[ri - 4 : ri + 1]
        am20_m = float(np.nanmean(am20)) if np.any(np.isfinite(am20)) else 0.0
        am5_m = float(np.nanmean(am5)) if np.any(np.isfinite(am5)) else am20_m

        dr20 = dr_clean[ri - 19 : ri + 1]
        dr60 = dr_clean[ri - 59 : ri + 1]
        up_m = dr20 > 0
        dn_m = dr20 < 0
        up_v = float(np.mean(w20_amt[up_m])) if up_m.any() else 1.0
        dn_v = float(np.mean(w20_amt[dn_m])) if dn_m.any() else 1.0
        vol_20d = float(np.std(dr20))
        vol_60d = float(np.std(dr60))
        ret_skew = float(np.mean(((dr20 - np.mean(dr20)) / (vol_20d + 1e-6)) ** 3)) if vol_20d > 1e-6 else 0.0

        return {
            "date": last_bar_date,
            "code": code_full,
            "c6": c6,
            "used_live_quote": used_live,
            "close": round(float(c_a[ri]), 2),
            "pct_chg_1d": round(float(dr_clean[ri]) * 100.0, 2),
            "adv20_wan": round(adv20_wan, 1),
            "fcap_yi": round(fcap_val, 2),
            "eligible_new_buy": eligible_new_buy,
            "below_liq_gate": bool(adv20_wan < 5000.0),
            "ret_1d": float(dr_clean[ri]),
            "ret_3d": float(t_ri / tri[ri - 3] - 1.0),
            "ret_5d": float(t_ri / tri[ri - 5] - 1.0),
            "ret_10d": float(t_ri / tri[ri - 10] - 1.0),
            "ret_20d": float(t_ri / tri[ri - 20] - 1.0),
            "ret_60d": float(t_ri / tri[ri - 60] - 1.0),
            "ret_120d": float(t_ri / tri[ri - 120] - 1.0),
            "dd20": float(t_ri / np.max(tri_20) - 1.0),
            "dd60": float(t_ri / np.max(tri_60) - 1.0),
            "dd120": float(t_ri / np.max(tri_120) - 1.0),
            "pos_120d": float(pos_120d),
            "rebound_low20": float(t_ri / np.min(tri_20) - 1.0),
            "log_turn_5d": math.log1p(max(0.0, t5_m)),
            "log_turn_20d": math.log1p(max(0.0, t20_m)),
            "turn_ratio_5_20": t5_m / (t20_m + 1e-4),
            "turn_std_20d": math.log1p(max(0.0, t20_sd)),
            "turn_cv_20d": t20_sd / (t20_m + 1e-4),
            "amihud_20d": math.log1p(max(0.0, am20_m * 100.0)),
            "amihud_ratio_5_20": am5_m / (am20_m + 1e-6),
            "overnight_gap_5d": float(np.nanmean(ogap[ri - 4 : ri + 1])) if np.any(np.isfinite(ogap[ri - 4 : ri + 1])) else 0.0,
            "overnight_gap_10d": float(np.nanmean(ogap[ri - 9 : ri + 1])) if np.any(np.isfinite(ogap[ri - 9 : ri + 1])) else 0.0,
            "intraday_body_10d": float(np.nanmean(ibody[ri - 9 : ri + 1])) if np.any(np.isfinite(ibody[ri - 9 : ri + 1])) else 0.0,
            "close_loc_10d": float(np.nanmean(cloc[ri - 9 : ri + 1])) if np.any(np.isfinite(cloc[ri - 9 : ri + 1])) else 0.5,
            "vwap_bias_5d": float(np.nanmean(vbias[ri - 4 : ri + 1])) if np.any(np.isfinite(vbias[ri - 4 : ri + 1])) else 0.0,
            "vwap_bias_20d": float(np.nanmean(vbias[ri - 19 : ri + 1])) if np.any(np.isfinite(vbias[ri - 19 : ri + 1])) else 0.0,
            "pv_corr_10d": _corr_1d(dr_clean[ri - 9 : ri + 1], t_a[ri - 9 : ri + 1]),
            "pv_corr_20d": _corr_1d(dr20, tu20),
            "up_down_vol_ratio_20d": math.log((up_v + 1.0) / (dn_v + 1.0)),
            "vol_20d": vol_20d,
            "vol_comp_20_60": vol_20d / (vol_60d + 1e-6),
            "hl_range_20d": float(np.nanmean(hlr[ri - 19 : ri + 1])) if np.any(np.isfinite(hlr[ri - 19 : ri + 1])) else 0.03,
            "max_ret_20d": float(np.max(dr20)),
            "ret_skew_20d": ret_skew,
            "log_float_mcap": math.log(max(1.0, fcap_val)),
        }
    except Exception:
        return None


def _load_tail_parquet_if_u3_candidate(
    fp: pathlib.Path,
    code_full: str,
    as_of_cutoff: Optional[str] = None,
    force_include: bool = False,
) -> Optional[pd.DataFrame]:
    """Single-pass parquet loader returning the tail ~160 rows for stocks near U3 liquidity/size band."""
    c6 = code_full[:6]
    if code_full.startswith(("000300", "000905", "000852", "000016", "399006", "000688", "000985")) or code_full.endswith(".BJ"):
        return None
    if not c6.startswith(("000", "001", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689")):
        return None
    try:
        df = pd.read_parquet(
            fp,
            columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount", "turnover_pct", "tradestatus", "is_st"],
        )
        if len(df) < 130:
            return None
        df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        if as_of_cutoff:
            df = df[df["dstr"] <= as_of_cutoff]
            if len(df) < 130:
                return None
        df = df.sort_values("dstr").iloc[-160:].reset_index(drop=True)
        if force_include:
            return df
        # Wide pre-filter (adv20 >= 3000万, fcap 12..320亿) so intraday movers stay included while skipping 70% micro/mega caps
        amt_tail = np.nan_to_num(df["amount"].values[-20:].astype(np.float64), nan=0.0)
        if float(np.mean(amt_tail)) / 1e4 < 3000.0:
            return None
        t_tail = df["turnover_pct"].values[-10:].astype(np.float64)
        a_tail = np.nan_to_num(df["amount"].values[-10:].astype(np.float64), nan=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fc = np.where((t_tail > 0.01) & (a_tail > 0), (a_tail / (t_tail / 100.0)) / 1e8, np.nan)
        fcv = fc[np.isfinite(fc)]
        if len(fcv) == 0:
            return None
        fc_med = float(np.median(fcv))
        if fc_med < 12.0 or fc_med > 320.0:
            return None
        return df
    except Exception:
        return None


def _extract_single_stock_latest_features(
    fp: pathlib.Path,
    code_full: str,
    as_of_cutoff: Optional[str] = None,
    live_quote: Optional[Dict[str, Any]] = None,
    live_quote_date: Optional[str] = None,
    intraday_vol_scale: float = 1.0,
    force_include: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Lightweight, memory-safe single-stock latest-bar feature extractor (reads only tail ~160 rows).
    Enforces exact U3_MIDSMALL_LIQ eligibility: non-ST, listed>=60d, float mcap 20~250亿, ADV20>=5000万.
    """
    df = _load_tail_parquet_if_u3_candidate(fp, code_full, as_of_cutoff=as_of_cutoff, force_include=force_include)
    if df is None:
        return None
    return _extract_single_stock_features_from_df(
        df,
        code_full,
        live_quote=live_quote,
        live_quote_date=live_quote_date,
        intraday_vol_scale=intraday_vol_scale,
        force_include=force_include,
    )


class U3MidSmallMultiFactorStrategy(BaseQuantStrategy):
    """
    Production implementation of the verified O6 Champion Year-Round Mid/Small-Cap Multi-Factor Strategy:
      - Universe: U3_MIDSMALL_LIQ (All-A non-ST, listed>=60d, float mcap 20~250亿, ADV20>=5000万)
      - Features: 34 Pure PIT Price-Volume + 11 Strict PIT Fundamental/Chip/Institutional-LHB = 45 features
      - Models:   4-Model Quarterly Rolling CPU Ensemble (40% LightGBM + 30% CatBoost + 20% XGBoost + 10% Ridge)
      - Execution: Weekly Dual-Tranche Staggered (Slice A/B 50% each, 10-trading-day hold), Top-25,
                   EMA(0.60) + Top-62 hysteresis buffer, strict single-industry cap <=20% (max 5/25).
    """

    strategy_id: str = "u3_midsmall_multifactor"
    display_name: str = "全天候中小盘多因子冠军策略 (U3·O6四模型集成)"
    supported_markets: List[str] = ["CN_ASHARE"]
    horizon_days_default: int = 10

    def __init__(
        self,
        hub: Optional[DataHub] = None,
        registry: Optional[IndexRegistry] = None,
        var_dir: Optional[pathlib.Path] = None,
        model_dir: Optional[pathlib.Path] = None,
    ) -> None:
        self.hub = hub or get_data_hub()
        self.registry = registry or get_index_registry()
        settings = get_settings()
        self.var_dir = pathlib.Path(var_dir) if var_dir else self._resolve_var_dir(settings)
        self.model_dir = pathlib.Path(model_dir) if model_dir else (pathlib.Path(settings.data_dir) / "ml_models" / "u3_midsmall_o6")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.bundle_path = self.model_dir / "bundle.joblib"
        self.state_path = self.model_dir / "tranche_state.json"
        self.cache_path = self.model_dir / "latest_dashboard.json"

    @staticmethod
    def _resolve_var_dir(settings: Any) -> pathlib.Path:
        env_var = os.environ.get("CARBON_VAR_DIR", "").strip()
        cfg_var = str(getattr(settings, "raw", {}).get("data", {}).get("local_warehouse_dir", "") or "").strip()
        candidates = [
            pathlib.Path(env_var) if env_var else None,
            pathlib.Path(cfg_var) if cfg_var else None,
            pathlib.Path("/srv/quant/var/data"),
            pathlib.Path(r"E:\quantroot\var\data"),
        ]
        for c in candidates:
            if c is not None and (c / "daily").exists():
                return c
        return pathlib.Path("/srv/quant/var/data")

    def _load_meta_maps(self) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Loads stock name map & primary Eastmoney industry label map."""
        name_map: Dict[str, str] = {}
        ind_map: Dict[str, str] = {}
        sb_fp = self.var_dir / "stock_basic.parquet"
        if sb_fp.exists():
            try:
                sb = pd.read_parquet(sb_fp, columns=["code", "name"])
                for c, nm in zip(sb["code"].fillna("").astype(str), sb["name"].fillna("").astype(str)):
                    name_map[c] = nm
                    name_map[c[:6]] = nm
            except Exception:
                pass
        ind_fp = self.var_dir / "em" / "industry" / "all.parquet"
        if ind_fp.exists():
            try:
                idf = pd.read_parquet(ind_fp, columns=["code", "EM2016"])
                for c, em in zip(idf["code"].fillna("").astype(str), idf["EM2016"].fillna("其他").astype(str)):
                    ind_map[c[:6]] = em.split("-")[0] if "-" in em else (em or "其他")
            except Exception:
                pass
        return name_map, ind_map

    def _build_training_panel_recent(self, as_of_cutoff: Optional[str] = None, years_back: int = 3) -> pd.DataFrame:
        """
        Builds a compact memory-safe weekly U3 training panel strictly <= as_of_cutoff - 15 trading days
        (strict embargo so all 10-day forward labels are 100% settled before cutoff!).
        """
        cal_fp = self.var_dir / "trade_cal.parquet"
        cal = pd.read_parquet(cal_fp)
        cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
        today_lim = as_of_cutoff or date.today().isoformat()
        open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2019-01-01") & (cal["dstr"] <= today_lim)]["dstr"].tolist())
        # Verify latest actual trading date available in 000852 or 000300
        for idx_code in ("000852.SH", "000300.SH"):
            idx_fp = self.var_dir / "daily" / f"{idx_code}.parquet"
            if idx_fp.exists():
                max_d = pd.to_datetime(pd.read_parquet(idx_fp, columns=["date"])["date"]).dt.strftime("%Y-%m-%d").max()
                open_days = [d for d in open_days if d <= str(max_d)]
                break

        d2i = {d: i for i, d in enumerate(open_days)}
        n_d = len(open_days)
        # Strict 15-trading-day embargo before latest day so fwd10 labels are 100% settled
        end_ri = n_d - 16
        start_ri = max(130, end_ri - int(years_back * 245))
        grid_ris = list(range(start_ri, end_ri, 5))

        rows: List[Dict[str, Any]] = []
        daily_dir = self.var_dir / "daily"
        for fp in sorted(daily_dir.glob("*.parquet")):
            code_full = fp.stem
            c6 = code_full[:6]
            if code_full.startswith(("000300", "000905", "000852", "000016", "399006", "000688", "000985")) or code_full.endswith(".BJ"):
                continue
            if not c6.startswith(("000", "001", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689")):
                continue
            try:
                df = pd.read_parquet(
                    fp,
                    columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount", "turnover_pct", "tradestatus", "is_st"],
                )
                if len(df) < 135:
                    continue
                df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                idx_pos = df["dstr"].map(d2i).dropna()
                if len(idx_pos) < 135:
                    continue
                pos = idx_pos.values.astype(int)
                sub = df.loc[idx_pos.index]
                first_pos = int(pos.min())

                o_a = np.full(n_d, np.nan); h_a = np.full(n_d, np.nan); l_a = np.full(n_d, np.nan)
                c_a = np.full(n_d, np.nan); p_a = np.full(n_d, np.nan)
                v_a = np.full(n_d, 0.0); amt_a = np.full(n_d, 0.0); t_a = np.full(n_d, np.nan)
                st_a = np.full(n_d, 0, dtype=np.int8); ts_a = np.full(n_d, 0, dtype=np.int8)
                o_a[pos] = sub["open"].values.astype(np.float64)
                h_a[pos] = sub["high"].values.astype(np.float64)
                l_a[pos] = sub["low"].values.astype(np.float64)
                c_a[pos] = sub["close"].values.astype(np.float64)
                p_a[pos] = sub["preclose"].values.astype(np.float64)
                v_a[pos] = np.nan_to_num(sub["volume"].values.astype(np.float64), nan=0.0)
                amt_a[pos] = np.nan_to_num(sub["amount"].values.astype(np.float64), nan=0.0)
                t_a[pos] = sub["turnover_pct"].values.astype(np.float64)
                st_a[pos] = np.nan_to_num(sub["is_st"].values, nan=0).astype(np.int8)
                ts_a[pos] = np.nan_to_num(sub["tradestatus"].values, nan=0).astype(np.int8)

                with np.errstate(divide="ignore", invalid="ignore"):
                    dr = np.where((p_a > 0) & np.isfinite(c_a), c_a / p_a - 1.0, np.nan)
                    dr_clean = np.where(np.isfinite(dr), np.clip(dr, -0.90, 3.0), 0.0)
                    tri = np.cumprod(1.0 + dr_clean)
                    fcap_yi = np.where((t_a > 0.01) & (amt_a > 0), (amt_a / (t_a / 100.0)) / 1e8, np.nan)
                    vwap = np.where((v_a > 0) & (amt_a > 0), amt_a / v_a, c_a)
                    ogap = np.where((p_a > 0) & np.isfinite(o_a), o_a / p_a - 1.0, np.nan)
                    ibody = np.where((o_a > 0) & np.isfinite(c_a), c_a / o_a - 1.0, np.nan)
                    hlr = np.where((c_a > 0) & np.isfinite(h_a) & np.isfinite(l_a), (h_a - l_a) / c_a, np.nan)
                    cloc = np.where((h_a > l_a + 1e-6), (c_a - l_a) / (h_a - l_a), 0.5)
                    vbias = np.where((vwap > 0) & np.isfinite(c_a), c_a / vwap - 1.0, 0.0)
                    amihud = np.where(amt_a > 1e5, np.abs(dr_clean) / (amt_a / 1e8), np.nan)

                lim_th = 0.190 if c6.startswith(("300", "301", "688", "689")) else 0.094
                for ri in grid_ris:
                    if ri - first_pos < 60 or ri < 125 or ri + 16 >= n_d:
                        continue
                    ent_i = ri + 1
                    if st_a[ri] == 1 or ts_a[ri] != 1 or amt_a[ri] <= 0 or not np.isfinite(c_a[ri]):
                        continue
                    if st_a[ent_i] == 1 or ts_a[ent_i] != 1 or amt_a[ent_i] <= 0 or not np.isfinite(o_a[ent_i]) or p_a[ent_i] <= 0:
                        continue
                    if (o_a[ent_i] / p_a[ent_i] - 1.0) >= lim_th:
                        continue
                    w20_amt = amt_a[ri - 19 : ri + 1]
                    adv20_wan = float(np.mean(w20_amt)) / 1e4
                    if adv20_wan < 5000.0:
                        continue
                    fc_slice = fcap_yi[ri - 9 : ri + 1]
                    fc_valid = fc_slice[np.isfinite(fc_slice)]
                    if len(fc_valid) == 0:
                        continue
                    fcap_val = float(np.median(fc_valid))
                    if fcap_val < 20.0 or fcap_val > 250.0:
                        continue
                    # Executable T+1 open -> T+11 open forward return (preserve left-tail plunges & long suspensions!)
                    x_i = ent_i + 10
                    found = False
                    max_wait = min(120, (n_d - 1) - x_i)
                    for sh in range(max_wait + 1):
                        xi = x_i + sh
                        if xi >= n_d:
                            break
                        if ts_a[xi] == 1 and amt_a[xi] > 0 and np.isfinite(o_a[xi]) and p_a[xi] > 0:
                            if (o_a[xi] / p_a[xi] - 1.0) > -lim_th:
                                x_i = xi
                                found = True
                                break
                    if found and o_a[ent_i] > 0 and p_a[x_i] > 0:
                        fwd10 = (c_a[ent_i] / o_a[ent_i]) * (tri[x_i - 1] / tri[ent_i]) * (o_a[x_i] / p_a[x_i]) - 1.0
                    elif o_a[ent_i] > 0:
                        # Permanently suspended / delisted without reopening within 120d -> honest -55% haircut
                        fwd10 = -0.55
                    else:
                        continue
                    if not np.isfinite(fwd10):
                        continue
                    fwd10 = float(np.clip(fwd10, -0.95, 2.5))

                    tu20 = t_a[ri - 19 : ri + 1]; tu5 = t_a[ri - 4 : ri + 1]
                    tu20_v = tu20[np.isfinite(tu20)]; tu5_v = tu5[np.isfinite(tu5)]
                    if len(tu20_v) < 10 or len(tu5_v) < 3:
                        continue
                    t5_m = float(np.mean(tu5_v)); t20_m = float(np.mean(tu20_v)); t20_sd = float(np.std(tu20_v))
                    t_ri = tri[ri]
                    tri_20 = tri[ri - 19 : ri + 1]; tri_60 = tri[ri - 59 : ri + 1]; tri_120 = tri[ri - 119 : ri + 1]
                    mn120, mx120 = float(np.min(tri_120)), float(np.max(tri_120))
                    am20 = amihud[ri - 19 : ri + 1]; am5 = amihud[ri - 4 : ri + 1]
                    am20_m = float(np.nanmean(am20)) if np.any(np.isfinite(am20)) else 0.0
                    am5_m = float(np.nanmean(am5)) if np.any(np.isfinite(am5)) else am20_m
                    dr20 = dr_clean[ri - 19 : ri + 1]; dr60 = dr_clean[ri - 59 : ri + 1]
                    up_m = dr20 > 0; dn_m = dr20 < 0
                    up_v = float(np.mean(w20_amt[up_m])) if up_m.any() else 1.0
                    dn_v = float(np.mean(w20_amt[dn_m])) if dn_m.any() else 1.0
                    vol_20d = float(np.std(dr20)); vol_60d = float(np.std(dr60))
                    ret_skew = float(np.mean(((dr20 - np.mean(dr20)) / (vol_20d + 1e-6)) ** 3)) if vol_20d > 1e-6 else 0.0

                    rows.append({
                        "date": open_days[ri], "code": code_full, "fcap_yi": fcap_val, "fwd10": float(fwd10),
                        "ret_1d": float(dr_clean[ri]), "ret_3d": float(t_ri / tri[ri - 3] - 1.0),
                        "ret_5d": float(t_ri / tri[ri - 5] - 1.0), "ret_10d": float(t_ri / tri[ri - 10] - 1.0),
                        "ret_20d": float(t_ri / tri[ri - 20] - 1.0), "ret_60d": float(t_ri / tri[ri - 60] - 1.0),
                        "ret_120d": float(t_ri / tri[ri - 120] - 1.0),
                        "dd20": float(t_ri / np.max(tri_20) - 1.0), "dd60": float(t_ri / np.max(tri_60) - 1.0),
                        "dd120": float(t_ri / np.max(tri_120) - 1.0),
                        "pos_120d": (t_ri - mn120) / (mx120 - mn120) if mx120 > mn120 + 1e-9 else 0.5,
                        "rebound_low20": float(t_ri / np.min(tri_20) - 1.0),
                        "log_turn_5d": math.log1p(max(0.0, t5_m)), "log_turn_20d": math.log1p(max(0.0, t20_m)),
                        "turn_ratio_5_20": t5_m / (t20_m + 1e-4), "turn_std_20d": math.log1p(max(0.0, t20_sd)),
                        "turn_cv_20d": t20_sd / (t20_m + 1e-4),
                        "amihud_20d": math.log1p(max(0.0, am20_m * 100.0)), "amihud_ratio_5_20": am5_m / (am20_m + 1e-6),
                        "overnight_gap_5d": float(np.nanmean(ogap[ri - 4 : ri + 1])) if np.any(np.isfinite(ogap[ri - 4 : ri + 1])) else 0.0,
                        "overnight_gap_10d": float(np.nanmean(ogap[ri - 9 : ri + 1])) if np.any(np.isfinite(ogap[ri - 9 : ri + 1])) else 0.0,
                        "intraday_body_10d": float(np.nanmean(ibody[ri - 9 : ri + 1])) if np.any(np.isfinite(ibody[ri - 9 : ri + 1])) else 0.0,
                        "close_loc_10d": float(np.nanmean(cloc[ri - 9 : ri + 1])) if np.any(np.isfinite(cloc[ri - 9 : ri + 1])) else 0.5,
                        "vwap_bias_5d": float(np.nanmean(vbias[ri - 4 : ri + 1])) if np.any(np.isfinite(vbias[ri - 4 : ri + 1])) else 0.0,
                        "vwap_bias_20d": float(np.nanmean(vbias[ri - 19 : ri + 1])) if np.any(np.isfinite(vbias[ri - 19 : ri + 1])) else 0.0,
                        "pv_corr_10d": _corr_1d(dr_clean[ri - 9 : ri + 1], t_a[ri - 9 : ri + 1]),
                        "pv_corr_20d": _corr_1d(dr20, tu20),
                        "up_down_vol_ratio_20d": math.log((up_v + 1.0) / (dn_v + 1.0)),
                        "vol_20d": vol_20d, "vol_comp_20_60": vol_20d / (vol_60d + 1e-6),
                        "hl_range_20d": float(np.nanmean(hlr[ri - 19 : ri + 1])) if np.any(np.isfinite(hlr[ri - 19 : ri + 1])) else 0.03,
                        "max_ret_20d": float(np.max(dr20)), "ret_skew_20d": ret_skew,
                        "log_float_mcap": math.log(max(1.0, fcap_val)),
                    })
            except Exception:
                continue
        df_panel = pd.DataFrame(rows)
        if df_panel.empty:
            raise RuntimeError("Empty U3 training panel — check var/data/daily path")
        return attach_pit_fundamentals_to_frame(df_panel, self.var_dir, recent_files_only=5)

    def fit_and_save_bundle(
        self,
        as_of_cutoff: Optional[str] = None,
        n_threads: int = 2,
        cached_panel_path: Optional[pathlib.Path] = None,
    ) -> Dict[str, Any]:
        """
        Fits the exact O6 4-Model Quarterly Ensemble (40% LGBM + 30% CatBoost + 20% XGBoost + 10% Ridge)
        strictly on the latest 3 years of U3 weekly cross-sections with a 15-trading-day embargo.
        """
        t0 = time.time()
        if cached_panel_path and cached_panel_path.exists():
            raw = pd.read_parquet(cached_panel_path)
            u3 = raw[(raw["fcap_yi"] >= 20.0) & (raw["fcap_yi"] <= 250.0) & (raw["adv20_wan"] >= 5000.0)].copy()
            if as_of_cutoff:
                u3 = u3[u3["date"] <= as_of_cutoff]
            all_d = sorted(u3["date"].unique().tolist())
            # Strictly keep latest 150 weekly cross-sections before embargo
            use_d = all_d[-153:-3] if len(all_d) > 155 else all_d[:-3]
            u3 = u3[u3["date"].isin(use_d)].dropna(subset=["fwd10"]).copy()
            u3 = attach_pit_fundamentals_to_frame(u3, self.var_dir, recent_files_only=None)
        else:
            u3 = self._build_training_panel_recent(as_of_cutoff=as_of_cutoff, years_back=3)

        X_blocks, y_blocks = [], []
        dates_used = sorted(u3["date"].unique().tolist())
        for d in dates_used:
            g = u3[u3["date"] == d]
            if len(g) < 80:
                continue
            X_blocks.append(_cs_rank_z(g[ALL_45_FEATURES].values))
            y_blocks.append((pd.Series(g["fwd10"].values).rank(pct=True).values - 0.5).astype(np.float32))
        X_tr = np.vstack(X_blocks)
        y_tr = np.concatenate(y_blocks)
        del X_blocks, y_blocks

        models: Dict[str, Any] = {}
        weights: Dict[str, float] = {}
        if HAS_LGBM:
            models["lgb"] = lgb.LGBMRegressor(
                n_estimators=140, max_depth=4, num_leaves=15, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.75, min_child_samples=120, reg_lambda=15.0,
                n_jobs=n_threads, force_col_wise=True, verbose=-1, random_state=42,
            ).fit(X_tr, y_tr)
            weights["lgb"] = 0.40
        if HAS_CATBOOST:
            models["cat"] = CatBoostRegressor(
                iterations=220, depth=4, learning_rate=0.05, l2_leaf_reg=18.0,
                subsample=0.8, random_seed=42, thread_count=n_threads, verbose=0,
            ).fit(X_tr, y_tr)
            weights["cat"] = 0.30
        if HAS_XGBOOST:
            models["xgb"] = xgb.XGBRegressor(
                n_estimators=140, max_depth=4, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.75, min_child_weight=120, reg_lambda=18.0,
                tree_method="hist", n_jobs=n_threads, random_state=42, verbosity=0,
            ).fit(X_tr, y_tr)
            weights["xgb"] = 0.20
        models["ridge"] = Ridge(alpha=800.0).fit(X_tr, y_tr)
        weights["ridge"] = 0.10

        w_sum = sum(weights.values())
        weights = {k: round(v / w_sum, 4) for k, v in weights.items()}

        trained_max_date = dates_used[-1]
        today_iso = (as_of_cutoff or datetime.now(SHANGHAI_TZ).date().isoformat())[:10]
        next_refit_dt = (date.fromisoformat(today_iso) + timedelta(days=90)).isoformat()

        bundle = {
            "version": "O6_Stack_45_4ModEns_IndCap20",
            "feature_cols": ALL_45_FEATURES,
            "models": models,
            "weights": weights,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "trained_as_of_date": today_iso,
            "train_data_start": dates_used[0],
            "train_data_end": trained_max_date,
            "train_dates_count": len(dates_used),
            "train_rows_count": int(len(X_tr)),
            "next_auto_refit_date": next_refit_dt,
            "fit_elapsed_sec": round(time.time() - t0, 1),
        }
        tmp_p = self.bundle_path.with_suffix(".tmp")
        joblib.dump(bundle, tmp_p, compress=3)
        tmp_p.replace(self.bundle_path)
        return {k: v for k, v in bundle.items() if k != "models"}

    def _load_or_fit_bundle(self, auto_refit_days: int = 85) -> Dict[str, Any]:
        if self.bundle_path.exists():
            bundle = joblib.load(self.bundle_path)
            trained_d = str(bundle.get("trained_as_of_date") or "2020-01-01")[:10]
            try:
                age_days = (datetime.now(SHANGHAI_TZ).date() - date.fromisoformat(trained_d)).days
            except Exception:
                age_days = 0
            if age_days < auto_refit_days:
                return bundle
        self.fit_and_save_bundle(n_threads=2)
        return joblib.load(self.bundle_path)

    def _load_tranche_state(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"last_signal_date": "", "ema_scores": {}, "slice_a_codes": [], "slice_b_codes": [], "last_rebal_week": 0}

    def _save_tranche_state(self, st: Dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _select_top_with_caps(
        self,
        df: pd.DataFrame,
        scores: np.ndarray,
        prev_hold: set,
        top_n: int = 5,
        buf_mult: float = 3.5,
        max_ind_frac: float = 0.20,
        max_per_ind_override: Optional[int] = None,
    ) -> List[int]:
        codes = df["code"].values
        inds = df["ind"].values
        order = np.argsort(scores)[::-1]
        if max_per_ind_override is not None:
            max_per_ind = max(1, int(max_per_ind_override))
        elif top_n <= 3:
            max_per_ind = 1
        elif top_n <= 10:
            max_per_ind = 2
        else:
            max_per_ind = max(1, int(math.floor(top_n * max_ind_frac + 1e-9)))
        buf_lim = min(len(order), max(top_n * 2, int(round(top_n * buf_mult))))
        buf_codes = set(codes[order[:buf_lim]].tolist())

        picked: List[int] = []
        ind_cnt: Dict[str, int] = {}
        if prev_hold:
            for i in order:
                if len(picked) >= top_n:
                    break
                if codes[i] in prev_hold and codes[i] in buf_codes:
                    ind = str(inds[i])
                    if ind_cnt.get(ind, 0) < max_per_ind:
                        picked.append(int(i))
                        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        picked_set = set(picked)
        for i in order:
            if len(picked) >= top_n:
                break
            if int(i) in picked_set:
                continue
            ind = str(inds[i])
            if ind_cnt.get(ind, 0) < max_per_ind:
                picked.append(int(i))
                picked_set.add(int(i))
                ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        return picked

    def _compute_relay_banner(self, target_action_date: str) -> Dict[str, Any]:
        """Determines whether we are currently in a June/Dec CSI Rebalance window or Year-Round U3 Mode."""
        try:
            cyc = self.registry.get_active_or_next_cycle(target_action_date)
            td_ann = self.hub.count_trading_days_between(target_action_date, str(cyc.get("announce_date") or target_action_date))
            td_e0 = self.hub.count_trading_days_between(target_action_date, str(cyc.get("rebalance_close_date") or target_action_date))
            eff_date = str(cyc.get("effective_date") or "")
            cyc_id = str(cyc.get("cycle_id") or "")
            in_rebal_window = (td_ann <= 10) and (td_e0 >= 0)
            if in_rebal_window:
                return {
                    "mode": "CSI_REBALANCE_PRIORITY_WINDOW",
                    "badge": f"⏳ 指数调仓黄金窗口优先 ({cyc_id}期)",
                    "color": "#fbbf24",
                    "headline": f"当前距 {cyc_id} 指数调仓收盘日({cyc.get('rebalance_close_date')}) 仅剩 {td_e0} 个交易日：建议主力仓位优先吃满 6/12 月指数调仓策略，{eff_date} 起无缝全仓接力本全天候中小盘策略！",
                    "sub_hint": "如需提前体验：此刻也可用 20~30 万小仓位按下方每周双切片清单试跑，验证实盘滑点与手感。",
                    "handover_date": eff_date,
                }
            return {
                "mode": "YEAR_ROUND_U3_PRIMARY",
                "badge": "🚀 全天候中小盘主运行窗口",
                "color": "#34d399",
                "headline": f"当前处于非指数调仓空窗期（距下期 {cyc_id} 调仓公告还有 {td_ann} 交易日）：本策略为全年主力引擎，每周固定一天手点调半仓 5~6 只即可！",
                "sub_hint": f"下一次时间差切换提示：临近 {cyc.get('announce_date')} 前约 8 个交易日再分批腾出主仓迎接指数调仓。",
                "handover_date": str(cyc.get("announce_date") or ""),
            }
        except Exception:
            return {
                "mode": "YEAR_ROUND_U3_PRIMARY",
                "badge": "🚀 全天候中小盘主运行窗口",
                "color": "#34d399",
                "headline": "全天候中小盘多因子冠军策略（周维度双切片，每周调半仓约 5~6 只，每笔持有 10 交易日）。",
                "sub_hint": "单股等权约 4%，单行业严格上限 ≤20%（最多 5 只）。",
                "handover_date": "",
            }

    def _collect_held_force_codes(self) -> set[str]:
        """Collects 6-digit codes for all active O6 holdings/watchlist across DB tables safely."""
        held_force_codes: set[str] = set()
        queries = (
            ("strategy_track_positions", "SELECT code FROM strategy_track_positions WHERE track_id='u3_all_weather' AND weight_pct > 0.1"),
            ("portfolio_positions", "SELECT code FROM portfolio_positions WHERE strategy_id='u3_midsmall_multifactor' AND weight_pct > 0.1"),
            ("watchlist_positions", "SELECT code FROM watchlist_positions WHERE strategy_id='u3_midsmall_multifactor' AND status='OPEN'"),
        )
        with self.hub._db_lock:
            conn = self.hub._connect()
            try:
                for _, sql in queries:
                    try:
                        for row in conn.execute(sql).fetchall():
                            c_raw = str(row["code"] or "").strip()[:6]
                            if c_raw.isdigit():
                                held_force_codes.add(c_raw.zfill(6))
                    except Exception:
                        continue
            finally:
                conn.close()
        return held_force_codes

    def compute_live_dashboard(
        self,
        as_of_date: Optional[str] = None,
        force_refresh: bool = False,
        top_n: int = 5,
        strict_veto: bool = False,
        allow_cninfo_live: bool = True,
        include_intraday: bool = True,
        write_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Computes or loads the cached U3 O6 live dashboard payload.
        Applies:
          - Optional Live Intraday Bar Overlay (during active A-share trading sessions or pre-TDX close)
            without ever corrupting the settled daily EMA state (`tranche_state.json`)!
          - Layer-1 Empirically Verified Hard Minefield Gate (Gate_4+CSRC: 8yr CAGR +29.4%, IR 1.04)
          - Layer-2 Polite Non-Blocking CNINFO Vault Scan & Bidirectional Score Adjustment
            (negative flags deduct expected excess & unified score; verified-clean adds modest uplift;
             unverified tickers never block recommendations and trigger a clean UI floating reminder)
        """
        t_ctx = self.hub.resolve_action_trading_context()
        target_action_date = str(t_ctx.get("target_action_date") or date.today().isoformat())[:10]
        last_completed = str(as_of_date or t_ctx.get("last_completed_trading_day") or target_action_date)[:10]
        if as_of_date is not None:
            # Explicit historical PIT cutoff: compute target_action_date = next trading day after as_of_date
            target_action_date = self.hub.get_next_trading_day(str(as_of_date)[:10], include_self=False)
            include_intraday = False
        req_top_n = max(1, min(25, int(top_n)))
        vault = get_cninfo_minefield_vault()

        def _project_for_top_n(base_dash: Dict[str, Any], k: int, req_strict: bool = False) -> Dict[str, Any]:
            """Projects cached Top-35 ranked pool cleanly to requested concentration k with unified score & completeness report."""
            raw_pool = list(base_dash.get("ranked_pool_35") or base_dash.get("holdings_top25") or [])
            dash_asof = str(base_dash.get("as_of_date") or last_completed)[:10]

            # If cached rows predate CNINFO enrichment, read pure disk cache (0ms, zero network!)
            need_disk_enrich = any("cninfo_status" not in r for r in raw_pool)
            disk_scans: Dict[str, Dict[str, Any]] = {}
            if need_disk_enrich and raw_pool:
                disk_scans = vault.scan_candidates([str(r.get("code") or "") for r in raw_pool], dash_asof, allow_live_fetch=False)

            enriched_pool: List[Dict[str, Any]] = []
            for row in raw_pool:
                r_copy = dict(row)
                if "cninfo_status" not in r_copy:
                    c6 = str(r_copy.get("code") or "")[:6].zfill(6)
                    ov = CninfoMinefieldVault.evaluate_bidirectional_overlay(
                        disk_scans.get(c6),
                        pit_is_loss=1 if any("财报亏损" in str(b) for b in (r_copy.get("risk_badges") or [])) else 0,
                        pit_debt_ratio=r_copy.get("pit_debt_ratio"),
                        pit_cash_yi=r_copy.get("pit_cash_yi"),
                    )
                    r_copy["cninfo_status"] = ov["cninfo_status"]
                    r_copy["cninfo_error"] = ov["cninfo_error"]
                    r_copy["has_cninfo_negative"] = ov["has_cninfo_negative"]
                    r_copy["has_cash_crunch"] = ov["has_cash_crunch"]
                    r_copy["clean_verified_bonus"] = ov["clean_verified_bonus"]
                    r_copy["ev_adj_10d_pct"] = ov["ev_adj_10d_pct"]
                    r_copy["cninfo_headlines"] = ov["cninfo_headlines"]
                    if ov["overlay_badges"]:
                        old_b = [b for b in (r_copy.get("risk_badges") or []) if not str(b).startswith("✅ 无显著")]
                        r_copy["risk_badges"] = ov["overlay_badges"] + old_b
                enriched_pool.append(r_copy)

            # Optional strict-veto mode: also skip Layer-2 red-flagged credit/regulatory/cash-crunch stocks
            strict_skipped: List[Dict[str, Any]] = []
            pool: List[Dict[str, Any]] = []
            for r_item in enriched_pool:
                if req_strict and (r_item.get("has_cninfo_negative") or r_item.get("has_cash_crunch")):
                    strict_skipped.append({
                        "code": r_item.get("code"),
                        "name": r_item.get("name"),
                        "reasons": [b for b in (r_item.get("risk_badges") or []) if any(x in str(b) for x in ("🔴", "🟠", "🟡"))],
                    })
                    continue
                pool.append(r_item)

            max_per_ind = 1 if k <= 3 else (2 if k <= 10 else 5)
            buf_rank_cut = max(k * 3, 18) if k <= 5 else (k * 3 if k <= 10 else 62)

            picked_rows: List[Dict[str, Any]] = []
            reserve_rows: List[Dict[str, Any]] = []
            ind_cnt: Dict[str, int] = {}
            for row in pool:
                ind = str(row.get("industry") or "其他")
                if len(picked_rows) < k and ind_cnt.get(ind, 0) < max_per_ind:
                    picked_rows.append(dict(row))
                    ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
                elif len(reserve_rows) < 6:
                    reserve_rows.append(dict(row))

            cc_map = O6_VERIFIED_BACKTEST_SUMMARY.get("concentration_comparison_8yr", {})
            c_key = "top3" if k <= 3 else ("top5" if k <= 5 else ("top10" if k <= 10 else "top25"))
            c_stat = cc_map.get(c_key, cc_map["top5"])
            base_10d_ex = round(float(c_stat["ex_bm"]) / 24.2, 2)
            base_10d_abs = round(float(c_stat["cagr_abs"]) / 24.2, 2)
            w_each = round(100.0 / max(1, len(picked_rows)), 1)
            exit_dt = str(base_dash.get("planned_exit_date_10d") or "")
            act_dt = str(base_dash.get("target_action_date") or "")

            iso_w = int(base_dash.get("iso_week") or 1)
            act_sl = "A" if (iso_w % 2 == 0) else "B"

            # Unified cross-strategy score aligned 1:1 with MultiStrategyComposer (`54 + ev_15d_equiv * 8.2 * cred_factor`)
            u3_cred_factor = 0.45 + 0.55 * 0.912  # O6 scientific_score = 91.2

            def _score_holding(h: Dict[str, Any]) -> None:
                z = float(h.get("composite_z", 1.5))
                ev_ov = float(h.get("ev_adj_10d_pct", 0.0) or 0.0)
                adj = max(-0.20, min(0.25, (z - 1.55) * 0.45))
                base_exp_ex = round(max(0.30, base_10d_ex + adj), 2)
                exp_ex = round(max(0.20, base_exp_ex + ev_ov), 2)
                exp_abs = round(max(0.30, base_10d_abs + adj + ev_ov), 2)
                ev_15d_base = base_exp_ex * (15.0 / 10.0)
                ev_15d_equiv = exp_ex * (15.0 / 10.0)
                base_score = round(max(12.0, min(98.0, 54.0 + ev_15d_base * 8.2 * u3_cred_factor)), 1)
                unified_score = round(max(12.0, min(98.0, 54.0 + ev_15d_equiv * 8.2 * u3_cred_factor)), 1)
                sc_delta = round(unified_score - base_score, 1)
                ann_ex = round(((1.0 + exp_ex / 100.0) ** 24.2 - 1.0) * 100.0, 1)
                h["base_score_100"] = base_score
                h["score_100"] = unified_score
                h["score_delta_from_minefield"] = sc_delta
                h["unified_score_note"] = f"全站统一口径 (折15日超额 {ev_15d_equiv:+.2f}%)"
                h["expected_10d_abs_pct"] = exp_abs
                h["expected_10d_excess_pct"] = exp_ex
                h["expected_ann_excess_pct"] = ann_ex

            for h in picked_rows:
                _score_holding(h)
            # Enforce strict monotonic order (highest score & expected return first — zero inversions!)
            picked_rows.sort(key=lambda x: (float(x["score_100"]), float(x["expected_10d_excess_pct"]), float(x.get("adj_composite_z", x.get("composite_z", 0.0)))), reverse=True)
            for idx_p, h in enumerate(picked_rows):
                slot_no = idx_p + 1
                sl_code = "A" if (idx_p % 2 == 0) else "B"
                h["slot"] = slot_no
                h["slice"] = sl_code
                h["slice_label"] = "切片A (偶数周)" if sl_code == "A" else "切片B (奇数周)"
                h["is_active_slice_this_week"] = (sl_code == act_sl)
                h["target_weight_pct"] = w_each
                h["action_label"] = "🟢 建议买入 (首选核心)" if slot_no <= min(3, k) else "🟢 建议买入 (分散核心)"
                h["buy_window_text"] = f"{act_dt} 09:31–09:45 限价买入"
                h["hold_window_text"] = f"预计持有 10 个交易日（至 {exit_dt} 到期检验）"
                h["early_rule_text"] = f"中途暴涨 ≥+20% 次日早盘止盈；下跌不设硬止损；到期跌出前{buf_rank_cut}名才换出"
                h["expected_return_range_80"] = str(c_stat["stock_range"])
                h["portfolio_return_range_80"] = str(c_stat["port_range"])
                h["empirical_win_rate_pct"] = float(c_stat["win_ex"])

            for idx_r, h in enumerate(reserve_rows):
                ev_ov = float(h.get("ev_adj_10d_pct", 0.0) or 0.0)
                r_base = round(max(0.30, base_10d_ex - 0.15 - idx_r * 0.03), 2)
                r_ex = round(max(0.20, r_base + ev_ov), 2)
                r_ev15_b = r_base * (15.0 / 10.0)
                r_ev15 = r_ex * (15.0 / 10.0)
                r_b_sc = round(max(12.0, min(98.0, 54.0 + r_ev15_b * 8.2 * u3_cred_factor)), 1)
                r_sc = round(max(12.0, min(98.0, 54.0 + r_ev15 * 8.2 * u3_cred_factor)), 1)
                h["base_score_100"] = r_b_sc
                h["score_100"] = r_sc
                h["score_delta_from_minefield"] = round(r_sc - r_b_sc, 1)
                h["expected_10d_excess_pct"] = r_ex
                h["expected_return_range_80"] = str(c_stat["stock_range"])
            # Sort reserves strictly descending by score & expected excess so verified-clean reserves always lead flagged ones!
            reserve_rows.sort(key=lambda x: (float(x["score_100"]), float(x["expected_10d_excess_pct"])), reverse=True)
            for idx_r, h in enumerate(reserve_rows):
                h["slot"] = len(picked_rows) + idx_r + 1
                h["action_label"] = "🛟 递补候选（前排涨停买不进时顺延）"

            # Build honest, non-intrusive data completeness & minefield summary for the floating popover UI!
            shown_all = picked_rows + reserve_rows
            ver_cnt = sum(1 for x in shown_all if x.get("cninfo_status") == "VERIFIED")
            tot_cnt = len(shown_all)
            unver_items = [
                {
                    "code": x.get("code"),
                    "name": x.get("name"),
                    "slot": x.get("slot"),
                    "is_holding": (int(x.get("slot") or 99) <= len(picked_rows)),
                    "reason": str(x.get("cninfo_error") or "暂未拉取巨潮公告"),
                }
                for x in shown_all
                if x.get("cninfo_status") != "VERIFIED"
            ]
            mf_audit = dict(base_dash.get("minefield_audit") or {})
            missing_local = list(mf_audit.get("missing_local_tables") or [])
            hard_blocked = list(mf_audit.get("hard_blocked") or [])
            adjusted_items = [
                {
                    "code": x.get("code"),
                    "name": x.get("name"),
                    "slot": x.get("slot"),
                    "score_delta": x.get("score_delta_from_minefield", 0.0),
                    "ev_adj_10d_pct": x.get("ev_adj_10d_pct", 0.0),
                    "clean_bonus": bool(x.get("clean_verified_bonus")),
                    "badges": [b for b in (x.get("risk_badges") or []) if any(m in str(b) for m in ("🔴", "🟠", "🟡", "✅ 巨潮"))],
                    "headlines": list(x.get("cninfo_headlines") or []),
                }
                for x in shown_all
                if abs(float(x.get("score_delta_from_minefield") or 0.0)) >= 0.1
            ]
            backfill_info = vault.get_backfill_summary()
            all_complete = (ver_cnt == tot_cnt) and (len(missing_local) == 0) and (tot_cnt > 0)
            if all_complete:
                status_level = "OK"
                pill_text = f"🛡️ 公告排雷已核验 ({ver_cnt}/{tot_cnt})" + (f" · 已拦{len(hard_blocked)}只" if hard_blocked else "")
                reminder = "所有推荐及递补标的均已完成巨潮官方公告与本地财务排雷核验，并已按正/负结果双向修正分值。"
            elif ver_cnt > 0:
                status_level = "PARTIAL"
                pill_text = f"⚠️ 公告未拉全 ({ver_cnt}/{tot_cnt}) · 查看明细"
                reminder = f"有 {len(unver_items)} 只标的未能拉到最新巨潮公告（已礼貌避开403限流，未对未核验股加减公告分），下单前建议人工速览其公告。"
            else:
                status_level = "DEGRADED"
                pill_text = f"⚠️ 排雷公告待拉取 (0/{tot_cnt}) · 查看提醒"
                reminder = "当前推荐池尚未拉取到最新巨潮公告（可能处于403冷却或缓存尚未刷新），本地解禁/减持/商誉硬门禁已生效，但公告分值暂未修正，下单前建议核查。"
            if missing_local:
                reminder += f" 另检测到本地缺表：{', '.join(missing_local)}。"

            out = dict(base_dash)
            out["top_n"] = len(picked_rows)
            out["requested_top_n"] = k
            out["strict_veto_enabled"] = bool(req_strict)
            out["strict_veto_skipped"] = strict_skipped
            out["selected_mode_stats"] = {
                "top_n": k,
                "weight_per_stock_pct": w_each,
                "max_per_industry": max_per_ind,
                "buffer_keep_rank": buf_rank_cut,
                "oos_8yr_cagr_abs_pct": c_stat["cagr_abs"],
                "oos_8yr_excess_pct": c_stat["ex_bm"],
                "oos_8yr_ir": c_stat["ir_bm"],
                "oos_8yr_mdd_pct": c_stat["mdd"],
                "avg_trades_per_rebal": c_stat["trades"],
                "port_10d_range_80": c_stat["port_range"],
                "stock_10d_range_80": c_stat["stock_range"],
                "port_10d_mean_excess_pct": base_10d_ex,
                "port_10d_mean_abs_pct": base_10d_abs,
                "per_win_ex_pct": c_stat["win_ex"],
            }
            out["industry_cap_check"] = {
                "max_allowed_per_industry": max_per_ind,
                "actual_max_per_industry": max(ind_cnt.values()) if ind_cnt else 0,
                "industry_breakdown": dict(sorted(ind_cnt.items(), key=lambda kv: -kv[1])),
            }
            out["data_completeness"] = {
                "all_complete": all_complete,
                "status_level": status_level,
                "pill_text": pill_text,
                "user_reminder": reminder,
                "cninfo_verified_count": ver_cnt,
                "cninfo_total_count": tot_cnt,
                "unverified_stocks": unver_items,
                "missing_local_tables": missing_local,
                "hard_blocked_count": len(hard_blocked),
                "hard_blocked_items": hard_blocked[:12],
                "adjusted_items": adjusted_items,
                "backfill_progress": backfill_info,
            }
            out["holdings_top25"] = picked_rows
            out["holdings"] = picked_rows
            out["reserve_candidates_26_35"] = reserve_rows
            out["reserve_candidates"] = reserve_rows
            try:
                all_c = [str(x["code"]) for x in picked_rows + reserve_rows if x.get("code")]
                tr_map = self.hub.get_score_history_batch("u3_o6", all_c)
                for x in picked_rows:
                    x["score_trend"] = tr_map.get(str(x["code"]).upper())
                for x in reserve_rows:
                    x["score_trend"] = tr_map.get(str(x["code"]).upper())
            except Exception:
                pass
            out["execution_playbook"] = [
                f"【当前集中度：{len(picked_rows)} 只精选】每只等权约 {w_each:.0f}%（100 万 ≈ {w_each:.0f} 万元/只），同行业严格 ≤{max_per_ind} 只，平均持仓约 10~12 个交易日（两周维度），周均仅换 ~2 只！",
                "【每日实时评分 + 宽缓冲换弱留强（5年OOS实证最优）】交易日 10:30 / 11:35 / 14:30 及盘后自动刷新评分；持有满≥3日若评分跌出前80名、或与候补#1分差≥0.80σ且跌出前35名、或暴涨≥+20%且跌出前15名、或触发排雷硬门禁，立即提示换入更高期望标的（5年实证超中证1000 +32.5%/年、IR 1.65，远胜固定10日调仓 +18.6%/IR 0.98）。",
                f"【实证排雷门禁+双向修正】自动硬剔除「30日解禁≥5%、大股东/高管大额减持、商誉≥35%、证监会立案/退市警示」；另礼貌扫巨潮公告做双向分值修正（确认无负面小幅加分，司法拍卖/冻结/问询/低现金扣分）。",
                "【盘中铁律与涨停顺延】禁止机械价格止损（实证 -8%/-10% 止损反亏 -4.7%~-5.8%/年，仅突发立案/退市警示无条件清仓）；若目标股次日一字涨停买不进，按下方递补候选顺延。",
            ]
            out["relay_status"] = self._compute_relay_banner(target_action_date)
            out["refresh_schedule"] = self.hub.get_score_refresh_schedule()
            gen_utc_s = str(out.get("generated_at_utc") or "")
            if gen_utc_s and not out.get("score_updated_at_bj"):
                try:
                    out["score_updated_at_bj"] = datetime.fromisoformat(gen_utc_s.replace("Z", "+00:00")).astimezone(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    out["score_updated_at_bj"] = gen_utc_s[:16]
            return out

        if not force_refresh and as_of_date is None and self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if cached.get("as_of_date") and cached.get("target_action_date") == target_action_date and (cached.get("ranked_pool_35") or cached.get("holdings_top25")):
                    cached["cache_hit"] = True
                    return _project_for_top_n(cached, req_top_n, req_strict=strict_veto)
            except Exception:
                pass

        t0 = time.time()
        bundle = self._load_or_fit_bundle(auto_refit_days=85)
        name_map, ind_map = self._load_meta_maps()

        daily_dir = self.var_dir / "daily"
        # Single-pass parquet load: keep wide-band U3 candidates (~1,500 stocks) so optional live intraday quotes
        # can be batch-fetched in ~2s without reading disk twice!
        use_live_overlay = bool(
            include_intraday
            and as_of_date is None
            and t_ctx.get("is_today_trading_day")
            and t_ctx.get("market_session") in ("TRADING_AM", "LUNCH_BREAK", "TRADING_PM", "POST_CLOSE", "AFTER_HOURS")
        )
        cal_today_iso = str(t_ctx.get("calendar_date") or date.today().isoformat())[:10]
        vol_scale = self.hub.compute_intraday_volume_scale() if use_live_overlay else 1.0

        # Always score active held O6 positions even if 20d turnover drifted slightly below 5,000万
        held_force_codes = self._collect_held_force_codes()

        cand_dfs: List[Tuple[str, pd.DataFrame]] = []
        for fp in sorted(daily_dir.glob("*.parquet")):
            is_held_c = fp.stem[:6] in held_force_codes
            sub_df = _load_tail_parquet_if_u3_candidate(
                fp, fp.stem,
                as_of_cutoff=last_completed if not use_live_overlay else cal_today_iso,
                force_include=is_held_c,
            )
            if sub_df is not None:
                cand_dfs.append((fp.stem, sub_df))

        live_quotes_map: Dict[str, Dict[str, Any]] = {}
        live_quote_date = cal_today_iso
        if use_live_overlay and cand_dfs:
            # Only fetch live quotes if local parquet does not yet contain `cal_today_iso`
            sample_max_d = max(str(d["dstr"].iloc[-1]) for _, d in cand_dfs[:20])
            if sample_max_d < cal_today_iso:
                try:
                    c6_list = [cf[:6] for cf, _ in cand_dfs]
                    live_quotes_map = self.hub.get_live_quotes(c6_list)
                    # Confirm live quote date from any fresh quote
                    for qv in live_quotes_map.values():
                        parsed = self.hub.parse_quote_datetime_bj(qv)
                        if parsed and parsed[0] > sample_max_d:
                            live_quote_date = parsed[0]
                            break
                except Exception:
                    live_quotes_map = {}

        rows: List[Dict[str, Any]] = []
        for code_full, sub_df in cand_dfs:
            c6 = code_full[:6]
            q_rec = live_quotes_map.get(c6) if live_quotes_map else None
            rec = _extract_single_stock_features_from_df(
                sub_df,
                code_full,
                live_quote=q_rec,
                live_quote_date=live_quote_date if q_rec else None,
                intraday_vol_scale=vol_scale,
                force_include=(c6 in held_force_codes),
            )
            if rec is not None:
                rows.append(rec)

        if not rows:
            raise RuntimeError(f"No eligible U3 stocks found in {daily_dir} as of {last_completed}")

        df = pd.DataFrame(rows)
        latest_data_date = str(df["date"].max())
        df = df[df["date"] == latest_data_date].reset_index(drop=True)
        is_intraday_overlay = bool(df["used_live_quote"].any()) if "used_live_quote" in df.columns else False
        score_mode = (
            "INTRADAY_LIVE"
            if (is_intraday_overlay and t_ctx.get("market_session") in ("TRADING_AM", "LUNCH_BREAK", "TRADING_PM"))
            else ("LIVE_CLOSE_PREVIEW" if is_intraday_overlay else "EOD_SETTLED")
        )
        df["ind"] = df["c6"].map(lambda x: ind_map.get(str(x), "其他"))
        df["name"] = df["code"].map(lambda x: name_map.get(str(x), name_map.get(str(x)[:6], str(x))))
        df = attach_pit_fundamentals_to_frame(df, self.var_dir, recent_files_only=2)

        # Track local warehouse completeness & freshness honestly
        missing_local_tables: List[str] = []
        if df["pit_roe_ann"].notna().mean() < 0.3:
            missing_local_tables.append("em/lico(财报)")
        if df["pit_cash_yi"].notna().mean() < 0.3:
            missing_local_tables.append("em/balance(资产负债表)")
        if not (self.var_dir / "em" / "lockup").exists() or not any((self.var_dir / "em" / "lockup").glob("*.parquet")):
            missing_local_tables.append("em/lockup(解禁)")
        if not (self.var_dir / "em" / "exec_hold").exists() or not any((self.var_dir / "em" / "exec_hold").glob("*.parquet")):
            missing_local_tables.append("em/exec_hold(高管减持)")
        try:
            fresh_rep = self.hub.get_warehouse_freshness_report(latest_data_date)
            for st_item in (fresh_rep.get("stale_tables") or []) + (fresh_rep.get("empty_tables") or []):
                if st_item not in missing_local_tables:
                    missing_local_tables.append(st_item)
        except Exception:
            pass

        X_live = _cs_rank_z(df[ALL_45_FEATURES].values)
        models = bundle["models"]
        weights = bundle["weights"]
        comp_score = np.zeros(len(df), dtype=np.float64)
        per_model_z: Dict[str, np.ndarray] = {}
        for mk, mdl in models.items():
            pz = _zscore(np.asarray(mdl.predict(X_live), dtype=np.float64))
            per_model_z[mk] = pz
            comp_score += float(weights.get(mk, 0.0)) * pz
        raw_z = _zscore(comp_score)

        # Apply daily EMA smoothing (alpha=0.12) guarded so same-day refreshes NEVER re-decay scores
        st = self._load_tranche_state()
        prev_ema: Dict[str, float] = st.get("ema_scores") or {}
        ema_alpha = 0.12
        if prev_ema and st.get("last_signal_date") != latest_data_date and as_of_date is None:
            eff_z = np.array(
                [ema_alpha * float(raw_z[i]) + (1.0 - ema_alpha) * float(prev_ema.get(str(df["code"].iloc[i]), float(raw_z[i]))) for i in range(len(df))],
                dtype=np.float64,
            )
            eff_z = _zscore(eff_z)
        else:
            eff_z = raw_z

        # Active Cross-Index Deletion Shield (#33)
        try:
            del_shield_map = self.hub.get_active_index_deletion_shield(latest_data_date)
        except Exception:
            del_shield_map = {}

        # ── Layer-1 Hard Minefield Gate (Gate_4 + CSRC + Index Deletion Shield) + Layer-2 CNINFO Bidirectional Overlay ──
        raw_rank_order = np.argsort(eff_z)[::-1]
        hard_blocked_idx: set = set()
        hard_blocked_reasons: Dict[int, List[str]] = {}
        hard_blocked_items: List[Dict[str, Any]] = []
        top_scan_indices: List[int] = []

        # Apply Gate_4 hard minefield check across the ENTIRE universe so any held stock triggering a minefield is immediately flagged!
        for raw_pos, i_val in enumerate(raw_rank_order, 1):
            idx = int(i_val)
            r = df.iloc[idx]
            c6_i = str(r["c6"])
            l_reasons: List[str] = []
            if float(r.get("pit_lockup_30d", 0.0) or 0.0) >= 0.05:
                l_reasons.append(f"未来30日大额解禁 {float(r['pit_lockup_30d'])*100:.1f}%≥5%")
            if int(r.get("pit_reduce_recent", 0) or 0) == 1:
                l_reasons.append("近30日大股东实质减持")
            if float(r.get("pit_exec_sell_30d_wan", 0.0) or 0.0) >= 1000.0:
                l_reasons.append(f"近30日董监高减持 {float(r['pit_exec_sell_30d_wan']):.0f}万≥1000万")
            gw_v = float(r.get("pit_goodwill_ratio", 0.0) or 0.0)
            if gw_v >= 9.0:
                l_reasons.append("净资产为负/资不抵债伴随商誉地雷")
            elif gw_v >= 0.35:
                l_reasons.append(f"高商誉 {gw_v*100:.1f}%≥35%")
            d_sh = del_shield_map.get(c6_i)
            if d_sh and d_sh.get("hard_veto"):
                l_reasons.append(f"被动指数剔除抛压({d_sh.get('net_passive_flow_yi', 0):+.1f}亿)")
            if l_reasons:
                hard_blocked_idx.add(idx)
                hard_blocked_reasons[idx] = l_reasons
                if raw_pos <= 80 or (c6_i in held_force_codes):
                    hard_blocked_items.append({
                        "code": c6_i,
                        "name": str(r["name"]),
                        "raw_rank": raw_pos,
                        "reasons": l_reasons,
                    })
            elif (raw_pos <= 80 and len(top_scan_indices) < 40) or (c6_i in held_force_codes):
                top_scan_indices.append(idx)

        # Politely scan ALL active holdings PLUS top-35 non-blocked candidates via CNINFO Vault (single-threaded, anti-403!)
        held_scan_idxs = [i for i in top_scan_indices if str(df["c6"].iloc[i]) in held_force_codes]
        top35_scan_idxs = [i for i in top_scan_indices if i not in set(held_scan_idxs)][:35]
        scan_indices_ordered = held_scan_idxs + top35_scan_idxs
        scan_codes = [str(df["c6"].iloc[idx]) for idx in scan_indices_ordered]
        cninfo_scans = vault.scan_candidates(
            scan_codes,
            as_of_date=latest_data_date,
            allow_live_fetch=allow_cninfo_live,
            max_live_fetch=max(35, len(scan_codes)),
            delay_sec=0.45,
        )

        # Short-term 20% Dividend Tax evaluation for top scan candidates (#15)
        try:
            from carbon_quant.scoring.dividend_tax import DividendTaxEvaluator

            px_scan_map = {str(df["c6"].iloc[idx]): float(df["close"].iloc[idx] or 0.0) for idx in top_scan_indices}
            div_tax_scan = DividendTaxEvaluator(self.hub).evaluate_batch(
                scan_codes, as_of_date=latest_data_date, hold_calendar_days=14, prices=px_scan_map
            )
        except Exception:
            div_tax_scan = {}

        adj_eff_z = eff_z.copy()
        overlay_by_idx: Dict[int, Dict[str, Any]] = {}
        for pos_s, idx in enumerate(top_scan_indices):
            r = df.iloc[idx]
            c6 = str(r["c6"])
            cash_v = float(r["pit_cash_yi"]) if ("pit_cash_yi" in r and np.isfinite(r["pit_cash_yi"])) else None
            dr_v = float(r["pit_debt_ratio"]) if ("pit_debt_ratio" in r and np.isfinite(r["pit_debt_ratio"])) else None
            ov = CninfoMinefieldVault.evaluate_bidirectional_overlay(
                cninfo_scans.get(c6),
                pit_is_loss=int(r.get("pit_is_loss", 0) or 0),
                pit_debt_ratio=dr_v,
                pit_cash_yi=cash_v,
            )
            overlay_by_idx[idx] = ov
            if ov["hard_legal_veto"]:
                hard_blocked_idx.add(idx)
                hard_blocked_reasons[idx] = list(ov["hard_reasons"])
                hard_blocked_items.append({
                    "code": c6,
                    "name": str(r["name"]),
                    "raw_rank": int(np.where(raw_rank_order == idx)[0][0]) + 1,
                    "reasons": list(ov["hard_reasons"]),
                })
            else:
                z_delta = float(ov["ev_adj_10d_pct"]) * 0.40
                # Soft deletion watch penalty (#33) & 20% short-term dividend tax drag (#15)
                if c6 in del_shield_map and not del_shield_map[c6].get("hard_veto"):
                    z_delta -= float(del_shield_map[c6].get("ev_penalty_pct") or 1.5) * 0.35
                if c6 in div_tax_scan:
                    z_delta -= float(div_tax_scan[c6].get("tax_drag_pct") or 0.0) * 0.45
                # Smooth trend-aware run-up overextension penalty (#11): penalize exhaustion, preserve breakouts!
                r10_v = float(r.get("ret_10d") or 0.0)
                cloc_v = float(r.get("close_loc_10d") or 0.5)
                tr_v = float(r.get("turn_ratio_5_20") or 1.0)
                if r10_v > 0.18 and (cloc_v < 0.55 or tr_v < 0.90 or float(raw_z[idx]) < 0.80):
                    z_delta -= min(0.65, (r10_v - 0.18) * 2.2)
                adj_eff_z[idx] = float(eff_z[idx]) + z_delta

        # Hard-exclude Layer-1 blocked stocks from candidate selection
        for b_idx in hard_blocked_idx:
            adj_eff_z[b_idx] = -1e9

        ineligible_new_idx = (
            {int(i) for i in range(len(df)) if not bool(df["eligible_new_buy"].iloc[i])}
            if "eligible_new_buy" in df.columns
            else set()
        )
        pick_z = adj_eff_z.copy()
        for ex_idx in ineligible_new_idx:
            pick_z[ex_idx] = -1e9

        prev_all_hold = set((st.get("slice_a_codes") or []) + (st.get("slice_b_codes") or [])) if as_of_date is None else set()
        pick_indices = self._select_top_with_caps(df, pick_z, prev_all_hold, top_n=25, buf_mult=2.5, max_ind_frac=0.20)
        rank_order = [int(i) for i in np.argsort(adj_eff_z)[::-1] if int(i) not in hard_blocked_idx]
        rank_map = {int(idx): r + 1 for r, idx in enumerate(rank_order)}

        iso_week = date.fromisoformat(target_action_date).isocalendar().week
        active_slice = "A" if (iso_week % 2 == 0) else "B"
        slice_a_idx = pick_indices[0::2]
        slice_b_idx = pick_indices[1::2]
        slice_a_set = set(slice_a_idx)

        # Persist settled daily EMA ONLY on official EOD runs (never on intraday overlays or historical replay!)
        if write_cache and (not is_intraday_overlay) and (as_of_date is None):
            new_ema = {str(df["code"].iloc[int(i)]): round(float(eff_z[int(i)]), 4) for i in raw_rank_order[:250]}
            st["last_signal_date"] = latest_data_date
            st["ema_scores"] = new_ema
            if not st.get("slice_a_codes"):
                st["slice_a_codes"] = [str(df["code"].iloc[i]) for i in slice_a_idx]
                st["slice_b_codes"] = [str(df["code"].iloc[i]) for i in slice_b_idx]
                st["last_rebal_week"] = int(iso_week)
            self._save_tranche_state(st)

        try:
            exit_date_10d = self.hub.shift_trading_days(target_action_date, 10)
        except Exception:
            exit_date_10d = (date.fromisoformat(target_action_date) + timedelta(days=14)).isoformat()

        _u3_cred_g = 0.45 + 0.55 * 0.912
        _base10_ex_g = round(float(O6_VERIFIED_BACKTEST_SUMMARY["concentration_comparison_8yr"]["top5"]["ex_bm"]) / 24.2, 2)

        def _fmt_row(idx: int, slot_no: int) -> Dict[str, Any]:
            r = df.iloc[idx]
            code_full = str(r["code"])
            c6 = str(r["c6"])
            sl_label = "切片A (偶数周)" if idx in slice_a_set else "切片B (奇数周)"
            sl_code = "A" if idx in slice_a_set else "B"
            ov = overlay_by_idx.get(idx) or CninfoMinefieldVault.evaluate_bidirectional_overlay(
                cninfo_scans.get(c6),
                pit_is_loss=int(r.get("pit_is_loss", 0) or 0),
                pit_debt_ratio=float(r["pit_debt_ratio"]) if ("pit_debt_ratio" in r and np.isfinite(r["pit_debt_ratio"])) else None,
                pit_cash_yi=float(r["pit_cash_yi"]) if ("pit_cash_yi" in r and np.isfinite(r["pit_cash_yi"])) else None,
            )

            badges: List[str] = list(ov["overlay_badges"])
            if int(r.get("pit_is_loss", 0)) == 1:
                badges.append("财报亏损(软打分已计入)")
            if int(r.get("pit_fc_bad", 0)) == 1:
                badges.append(f"预告:{r.get('pit_fc_label', '预减/亏')}")
            if float(r.get("pit_goodwill_ratio", 0.0)) >= 0.25:
                badges.append(f"商誉{float(r['pit_goodwill_ratio'])*100:.0f}%(未达35%红线)")
            if not badges:
                badges.append("⏳ 公告待核验(无本地硬雷)")

            roe_v = float(r["pit_roe_ann"]) if np.isfinite(r["pit_roe_ann"]) else None
            pyoy_v = float(r["pit_profit_yoy"]) if np.isfinite(r["pit_profit_yoy"]) else None
            hn_v = float(r["pit_holder_num_chg"]) if np.isfinite(r["pit_holder_num_chg"]) else None
            lhb_v = float(r["pit_lhb_org_net"]) * 100.0 if np.isfinite(r["pit_lhb_org_net"]) else 0.0
            cash_v = float(r["pit_cash_yi"]) if ("pit_cash_yi" in r and np.isfinite(r["pit_cash_yi"])) else None
            dr_v = float(r["pit_debt_ratio"]) if ("pit_debt_ratio" in r and np.isfinite(r["pit_debt_ratio"])) else None

            _est_ex = max(0.20, _base10_ex_g + max(-0.20, min(0.25, (float(eff_z[idx]) - 1.55) * 0.45)) + float(ov["ev_adj_10d_pct"]))
            score_100 = round(float(np.clip(54.0 + (_est_ex * 1.5) * 8.2 * _u3_cred_g, 12.0, 98.0)), 1)

            r20_pct = round(float(r["ret_20d"]) * 100.0, 1)
            reason_parts: List[str] = []
            if r20_pct <= -3.0:
                reason_parts.append(f"近20日回踩 {r20_pct:+.1f}%（未过热·具修复空间）")
            elif r20_pct <= 8.0:
                reason_parts.append(f"近20日温和运行 {r20_pct:+.1f}%（筹码沉淀稳健）")
            else:
                reason_parts.append(f"近20日偏强 {r20_pct:+.1f}%（量价动量支撑）")
            if roe_v is not None and roe_v >= 8.0:
                reason_parts.append(f"年化ROE {roe_v:.1f}%")
            if pyoy_v is not None and pyoy_v >= 15.0:
                reason_parts.append(f"净利同比 +{pyoy_v:.0f}%")
            if hn_v is not None and hn_v <= -3.0:
                reason_parts.append(f"股东户数减少 {abs(hn_v):.1f}%（筹码趋集中）")
            if lhb_v > 0.05:
                reason_parts.append("近月有机构席位净买")
            plain_reason = "；".join(reason_parts)

            return {
                "slot": slot_no,
                "rank": int(rank_map.get(idx, slot_no)),
                "code": c6,
                "ts_code": code_full,
                "name": str(r["name"]),
                "industry": str(r["ind"]),
                "slice": sl_code,
                "slice_label": sl_label,
                "is_active_slice_this_week": (sl_code == active_slice),
                "target_weight_pct": round(100.0 / float(len(pick_indices)), 2),
                "close": round(float(r["close"]), 2),
                "pct_chg_1d": round(float(r["pct_chg_1d"]), 2),
                "ret_20d_pct": r20_pct,
                "fcap_yi": round(float(r["fcap_yi"]), 1),
                "adv20_yi": round(float(r["adv20_wan"]) / 1e4, 2),
                "composite_z": round(float(eff_z[idx]), 3),
                "adj_composite_z": round(float(adj_eff_z[idx]), 3),
                "raw_z": round(float(raw_z[idx]), 3),
                "score_100": score_100,
                "model_votes": {mk: round(float(per_model_z[mk][idx]), 2) for mk in per_model_z},
                "pit_roe_ann_pct": round(roe_v, 1) if roe_v is not None else None,
                "pit_profit_yoy_pct": round(pyoy_v, 1) if pyoy_v is not None else None,
                "pit_holder_num_chg_pct": round(hn_v, 1) if hn_v is not None else None,
                "pit_lhb_org_net_pct": round(lhb_v, 3),
                "pit_cash_yi": round(cash_v, 2) if cash_v is not None else None,
                "pit_debt_ratio": round(dr_v, 1) if dr_v is not None else None,
                "cninfo_status": ov["cninfo_status"],
                "cninfo_error": ov["cninfo_error"],
                "has_cninfo_negative": ov["has_cninfo_negative"],
                "has_cash_crunch": ov["has_cash_crunch"],
                "clean_verified_bonus": ov["clean_verified_bonus"],
                "ev_adj_10d_pct": ov["ev_adj_10d_pct"],
                "cninfo_headlines": ov["cninfo_headlines"],
                "plain_reason": plain_reason,
                "risk_badges": badges,
                "planned_exit_date": exit_date_10d,
                "is_continuing_hold": (code_full in prev_all_hold),
            }

        # Build compact full-universe ranked lookup map so Daily Rotation can instantly audit ANY held stock!
        ranked_scores_map: Dict[str, Dict[str, Any]] = {}
        for rk_pos, idx in enumerate(rank_order, 1):
            r = df.iloc[idx]
            c6 = str(r["c6"])
            ov_ev = float((overlay_by_idx.get(idx) or {}).get("ev_adj_10d_pct", 0.0))
            z_v = float(eff_z[idx])
            est_ex = round(max(0.05, _base10_ex_g + max(-0.85, min(0.25, (z_v - 1.55) * 0.45)) + ov_ev), 2)
            sc_v = round(float(np.clip(54.0 + (est_ex * 1.5) * 8.2 * _u3_cred_g, 12.0, 98.0)), 1)
            ranked_scores_map[c6] = {
                "rank": rk_pos,
                "score_100": sc_v,
                "composite_z": round(z_v, 3),
                "adj_z": round(float(adj_eff_z[idx]), 3),
                "expected_10d_excess_pct": est_ex,
                "industry": str(r["ind"]),
                "close": round(float(r["close"]), 2),
                "name": str(r["name"]),
                "hard_blocked": False,
                "eligible_new_buy": bool(r.get("eligible_new_buy", True)),
                "below_liq_gate": bool(r.get("below_liq_gate", False)),
                "adv20_wan": round(float(r.get("adv20_wan") or 0.0), 1),
            }
        for b_idx in hard_blocked_idx:
            r = df.iloc[b_idx]
            c6 = str(r["c6"])
            ranked_scores_map[c6] = {
                "rank": 9999,
                "score_100": 20.0,
                "composite_z": round(float(eff_z[b_idx]), 3),
                "adj_z": -9.0,
                "expected_10d_excess_pct": -1.5,
                "industry": str(r["ind"]),
                "close": round(float(r["close"]), 2),
                "name": str(r["name"]),
                "hard_blocked": True,
                "hard_reasons": hard_blocked_reasons.get(b_idx, ["触发实证排雷硬门禁"]),
                "eligible_new_buy": False,
                "below_liq_gate": bool(r.get("below_liq_gate", False)),
                "adv20_wan": round(float(r.get("adv20_wan") or 0.0), 1),
            }

        eligible_rank_order = [i for i in rank_order if i not in ineligible_new_idx]
        ranked_pool_35 = [_fmt_row(int(i), pos + 1) for pos, i in enumerate(eligible_rank_order[:35])]
        holdings = [_fmt_row(idx, pos + 1) for pos, idx in enumerate(pick_indices)]
        ind_dist: Dict[str, int] = {}
        for h in holdings:
            ind_dist[h["industry"]] = ind_dist.get(h["industry"], 0) + 1
        max_ind_cnt = max(ind_dist.values()) if ind_dist else 0

        now_utc_dt = datetime.now(timezone.utc)
        now_bj_str = now_utc_dt.astimezone(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M")

        payload: Dict[str, Any] = {
            "status": "OK",
            "strategy_id": self.strategy_id,
            "display_name": self.display_name,
            "as_of_date": latest_data_date,
            "target_action_date": target_action_date,
            "target_weekday_cn": t_ctx.get("target_weekday_cn", ""),
            "planned_exit_date_10d": exit_date_10d,
            "score_mode": score_mode,
            "is_intraday_overlay": is_intraday_overlay,
            "score_updated_at_bj": now_bj_str,
            "iso_week": int(iso_week),
            "active_slice_this_week": active_slice,
            "active_slice_label": f"本周对应：切片{active_slice}（{'偶数周' if active_slice == 'A' else '奇数周'}）",
            "universe_eligible_count": int(len(df)),
            "top_n": len(holdings),
            "industry_cap_check": {
                "max_allowed_per_industry": 5,
                "actual_max_per_industry": max_ind_cnt,
                "industry_breakdown": dict(sorted(ind_dist.items(), key=lambda kv: -kv[1])),
            },
            "minefield_audit": {
                "gate_version": "Gate_4_CSRC_Plus_Bidirectional_CNINFO",
                "hard_blocked": hard_blocked_items,
                "missing_local_tables": missing_local_tables,
                "cninfo_scanned_count": len(scan_codes),
            },
            "model_meta": {
                "version": bundle.get("version"),
                "active_models": list(bundle.get("weights", {}).keys()),
                "model_weights": bundle.get("weights"),
                "feature_count": len(ALL_45_FEATURES),
                "trained_as_of_date": bundle.get("trained_as_of_date"),
                "train_data_range": f"{bundle.get('train_data_start')} ~ {bundle.get('train_data_end')}",
                "train_rows_count": bundle.get("train_rows_count"),
                "next_auto_refit_date": bundle.get("next_auto_refit_date"),
                "auto_maintenance_schedule": "交易日 10:30 / 11:35 / 14:30 盘中实时刷新评分与换仓体检 + 15:15 A股收盘净值自动结算 + 16:20 港股收盘与TDX官方日线入库正式评分（18:30 晚间公告补采；每季度自动滚动重训）",
            },
            "relay_status": self._compute_relay_banner(target_action_date),
            "execution_playbook": [],
            "backtest_audit": O6_VERIFIED_BACKTEST_SUMMARY,
            "ranked_pool_35": ranked_pool_35,
            "ranked_scores_map": ranked_scores_map,
            "holdings_top25": holdings,
            "reserve_candidates_26_35": [_fmt_row(int(i), 26 + k) for k, i in enumerate([x for x in rank_order if int(x) not in set(pick_indices)][:10])],
            "generated_at_utc": now_utc_dt.isoformat(),
            "compute_elapsed_sec": round(time.time() - t0, 2),
            "cache_hit": False,
        }
        if write_cache and as_of_date is None:
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.cache_path)
            try:
                snap_rows = []
                seen_c: set[str] = set()
                for pos_s, h in enumerate(ranked_pool_35, 1):
                    c6 = str(h.get("code") or "")[:6].zfill(6)
                    if not c6 or c6 in seen_c:
                        continue
                    seen_c.add(c6)
                    snap_rows.append(
                        {
                            "code": c6,
                            "name": h.get("name", c6),
                            "score_100": h.get("score_100", 65.0),
                            "expected_excess_pct": h.get("expected_10d_excess_pct", 1.0),
                            "price": h.get("close", 0.0),
                            "rank_pos": pos_s,
                            "reason_brief": f"O6全市场排#{pos_s} ({h.get('industry','')}) | {str(h.get('plain_reason') or '')[:45]}",
                        }
                    )
                # Also record any currently held O6 stocks even if they slipped outside Top-35 or below 5000万!
                for c6 in sorted(held_force_codes):
                    if c6 in seen_c:
                        continue
                    sm = ranked_scores_map.get(c6)
                    if sm:
                        snap_rows.append(
                            {
                                "code": c6,
                                "name": str(sm.get("name") or c6),
                                "score_100": sm.get("score_100", 52.0),
                                "expected_excess_pct": sm.get("expected_10d_excess_pct", 0.0),
                                "price": sm.get("close", 0.0),
                                "rank_pos": int(sm.get("rank") or 999),
                                "reason_brief": f"O6在持追踪(全市场排#{sm.get('rank','--')} · {sm.get('industry','')})",
                            }
                        )
                self.hub.record_score_snapshots("u3_o6", snap_rows)
            except Exception:
                pass
        return _project_for_top_n(payload, req_top_n, req_strict=strict_veto)

    def evaluate_daily_rotation(
        self,
        held_positions: List[Dict[str, Any]],
        dashboard: Dict[str, Any],
        action_date: str,
        top_n: int = 5,
        live_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        5-Year (2022-2026) OOS Verified Daily Opportunistic Rotation Advisor for U3 O6 Top-5:
          - Evaluated after every intraday/daily score refresh.
          - Strictly respects A-share T+1 (`held_trading_days >= 1`) and single-industry cap (<= 2 for Top-5).
          - Triggers swap (sell weakest -> buy highest-scoring unheld candidate) ONLY when:
              1. `HARD_VETO_SWAP`: Held stock hits Gate_4+CSRC hard minefield veto (immediate T+1 exit).
              2. `TAKE_PROFIT_ROTATE`: Cumulative gain >= +20% AND fresh rank drops outside Top-15 (immediate T+1 rotate to #1).
              3. `RANK_DECAY_SWAP`: Held >= 3 trading days AND fresh O6 rank drops outside Top-80.
              4. `SCORE_GAP_SWAP`: Held >= 3 trading days AND fresh O6 rank > 35 AND `(cand_z - held_z) >= 0.80`.
          - Otherwise holds steady to avoid hitting the daily turnover cost wall!
        """
        act_iso = action_date[:10]
        k = max(1, min(10, int(top_n)))
        max_per_ind = 1 if k <= 3 else 2
        w_each = round(100.0 / float(k), 1)

        scores_map: Dict[str, Dict[str, Any]] = dict(dashboard.get("ranked_scores_map") or {})
        pool_35: List[Dict[str, Any]] = list(dashboard.get("ranked_pool_35") or dashboard.get("holdings") or [])
        # Ensure pool_35 items also exist in scores_map (for legacy cached dashboards before ranked_scores_map existed)
        for pos_p, item in enumerate(pool_35, 1):
            c6 = str(item.get("code") or "")[:6].zfill(6)
            if c6 not in scores_map:
                scores_map[c6] = {
                    "rank": int(item.get("rank") or pos_p),
                    "score_100": float(item.get("score_100") or 65.0),
                    "composite_z": float(item.get("composite_z") or 1.4),
                    "adj_z": float(item.get("adj_composite_z") or item.get("composite_z") or 1.4),
                    "expected_10d_excess_pct": float(item.get("expected_10d_excess_pct") or 1.0),
                    "industry": str(item.get("industry") or "其他"),
                    "close": float(item.get("close") or 0.0),
                    "name": str(item.get("name") or c6),
                    "hard_blocked": False,
                }

        held_codes = {str(p["code"])[:6].zfill(6) for p in held_positions}
        q_map = live_quotes if live_quotes is not None else (self.hub.get_live_quotes(list(held_codes)) if held_codes else {})

        # Unheld ranked candidates sorted strictly by score/rank
        unheld_pool: List[Dict[str, Any]] = []
        for item in pool_35:
            c6 = str(item.get("code") or "")[:6].zfill(6)
            if c6 not in held_codes and not (scores_map.get(c6) or {}).get("hard_blocked"):
                unheld_pool.append(dict(item))
        unheld_pool.sort(key=lambda x: (float(x.get("adj_composite_z", x.get("composite_z", 0.0))), float(x.get("score_100", 0.0))), reverse=True)

        # Evaluate each currently held stock (weakest first so worst slot gets matched with #1 unheld candidate)
        eval_rows: List[Dict[str, Any]] = []
        for p in held_positions:
            c6 = str(p["code"])[:6].zfill(6)
            sm = scores_map.get(c6) or {}
            is_missing = c6 not in scores_map
            ed = str(p.get("entry_date") or act_iso)[:10]
            held_td = max(0, self.hub.count_trading_days_between(ed, act_iso))
            epx = float(p.get("entry_price") or 0.0)
            q_rec = q_map.get(c6) or {}
            live_px = float(q_rec.get("price") or q_rec.get("last_close") or sm.get("close") or epx or 0.0)
            cum_ret_pct = round(((live_px / epx - 1.0) * 100.0), 2) if (epx > 0 and live_px > 0) else 0.0
            if is_missing:
                cur_rk = 9999
                cur_sc: Optional[float] = None
                cur_z: Optional[float] = None
            else:
                cur_rk = int(sm.get("rank") or 9999)
                cur_sc = round(float(sm.get("score_100") if sm.get("score_100") is not None else 52.0), 1)
                raw_z = sm.get("composite_z") if sm.get("composite_z") is not None else sm.get("ema_z")
                cur_z = round(float(raw_z if raw_z is not None else 0.0), 3)
            hard_blk = bool(sm.get("hard_blocked", False))
            hard_rsn = list(sm.get("hard_reasons") or [])
            ind = str(p.get("industry") or sm.get("industry") or "其他")
            eval_rows.append(
                {
                    "code": c6,
                    "name": str(p.get("name") or sm.get("name") or c6),
                    "industry": ind,
                    "weight_pct": round(float(p.get("weight_pct") or w_each), 2),
                    "entry_date": ed,
                    "held_trading_days": held_td,
                    "hold_days": held_td,
                    "entry_price": round(epx, 3),
                    "live_price": round(live_px, 3),
                    "cum_ret_pct": cum_ret_pct,
                    "current_rank": cur_rk,
                    "cur_rank": cur_rk,
                    "current_score_100": cur_sc,
                    "cur_score_100": cur_sc,
                    "current_z": cur_z,
                    "data_unavailable": is_missing,
                    "hard_blocked": hard_blk,
                    "hard_reasons": hard_rsn,
                    "below_liq_gate": bool(sm.get("below_liq_gate", False)),
                    "adv20_wan": float(sm.get("adv20_wan") or 0.0),
                }
            )

        eval_rows.sort(
            key=lambda r: (
                0 if r["hard_blocked"] else 1,
                0 if r.get("data_unavailable") else 1,
                -r["current_rank"],
                float(r["current_z"] if r["current_z"] is not None else 0.0),
            )
        )

        # Precompute industry counts among held positions for swap-target pre-check (#11 / industry cap)
        pre_ind_cnt: Dict[str, int] = {}
        for r_h in eval_rows:
            pre_ind_cnt[r_h["industry"]] = pre_ind_cnt.get(r_h["industry"], 0) + 1
        used_cand_codes: set[str] = set()

        def _next_industry_safe_cand(drop_ind: str) -> Optional[Dict[str, Any]]:
            for cand in unheld_pool:
                cc = str(cand.get("code") or "")[:6].zfill(6)
                if cc in used_cand_codes:
                    continue
                c_ind = str(cand.get("industry") or "其他")
                eff_cnt = pre_ind_cnt.get(c_ind, 0) - (1 if c_ind == drop_ind else 0)
                if eff_cnt < max_per_ind:
                    return cand
            return unheld_pool[0] if unheld_pool else None

        sell_swaps: List[Dict[str, Any]] = []
        retained_rows: List[Dict[str, Any]] = []

        for row in eval_rows:
            held_td = int(row["held_trading_days"])
            cur_rk = int(row["current_rank"])
            cur_z = row["current_z"]
            cur_sc = row["current_score_100"]
            cum_ret = float(row["cum_ret_pct"])
            is_missing = bool(row.get("data_unavailable"))
            ref_cand = _next_industry_safe_cand(str(row.get("industry") or "其他"))
            ref_z_raw = ref_cand.get("composite_z", ref_cand.get("ema_z", 1.5)) if ref_cand else 0.0
            ref_z = float(ref_z_raw if ref_z_raw is not None else 1.5)
            ref_sc = float(ref_cand.get("score_100", 67.0)) if ref_cand else (cur_sc if cur_sc is not None else 65.0)

            if is_missing or cur_sc is None or cur_z is None:
                z_gap: Optional[float] = None
                sc_gap: Optional[float] = None
                row["top_candidate_z_gap"] = None
                row["z_gap_to_best"] = None
                row["top_candidate_score_gap"] = None
                row["gap_plain"] = "暂缺今日数据"
            else:
                z_gap = round(ref_z - float(cur_z), 3)
                sc_gap = round(ref_sc - float(cur_sc), 1)
                row["top_candidate_z_gap"] = z_gap
                row["z_gap_to_best"] = z_gap
                row["top_candidate_score_gap"] = sc_gap
                if sc_gap < -0.05:
                    row["gap_plain"] = f"比门外最强股高 {abs(sc_gap):.1f} 分"
                elif sc_gap <= 0.15:
                    row["gap_plain"] = "与门外最强股基本持平"
                else:
                    row["gap_plain"] = f"落后门外最强股 {sc_gap:.1f} 分"

            if is_missing and held_td >= 1:
                row["action"] = "HOLD"
                row["status_code"] = "DATA_UNAVAILABLE"
                row["status_badge"] = "⚠️ 暂缺实时评分（可能停牌/缺数据）"
                row["advice"] = "该股今日可能停牌或暂缺日线数据，暂不凭空触发换弱卖出，复牌或补齐数据后自动恢复评分"
                retained_rows.append(row)
                continue

            trigger_code = ""
            trigger_reason = ""
            rk_txt = f"#{cur_rk}" if cur_rk < 9999 else "暂未评分"
            if held_td < 1:
                row["action"] = "HOLD"
                row["status_code"] = "HOLD_T1_LOCK"
                row["status_badge"] = "🔒 T+1 锁仓中"
                row["advice"] = f"今日刚建仓(T+1限制)，次日开盘起进入每日评分体检（当前排名 {rk_txt}）"
                retained_rows.append(row)
                continue

            if row["hard_blocked"]:
                trigger_code = "HARD_VETO_SWAP"
                trigger_reason = f"触发排雷硬门禁（{'；'.join(row['hard_reasons'][:2])}），无条件卖出换入干净高分标的"
            elif (cum_ret >= 20.0 and cur_rk > 30) or (cum_ret >= 35.0 and cur_rk > 18):
                trigger_code = "TAKE_PROFIT_ROTATE"
                trigger_reason = f"累计已大涨 {cum_ret:+.1f}% 且多因子趋势强度回落 (现排{rk_txt})，锁定收益并换入更高性价比新#1"
            elif held_td >= 3 and cur_rk > 80:
                trigger_code = "RANK_DECAY_SWAP"
                trigger_reason = f"持有满 {held_td} 交易日，最新 O6 排名跌出前80名 (现排{rk_txt})，换弱留强"
            elif held_td >= 3 and cur_rk > 35 and z_gap is not None and z_gap >= 0.80 and ref_cand is not None:
                trigger_code = "SCORE_GAP_SWAP"
                trigger_reason = f"持有满 {held_td} 交易日，现排 {rk_txt} 且明显落后门外候补 {ref_cand['code']} {ref_cand['name']}（+{sc_gap:.1f}分），换入更优标的"

            if trigger_code:
                row["action"] = "SWAP_SELL"
                row["status_code"] = trigger_code
                row["status_badge"] = "🔴 排雷清仓换股" if trigger_code == "HARD_VETO_SWAP" else ("🎯 趋势衰减止盈" if trigger_code == "TAKE_PROFIT_ROTATE" else "🔄 建议调仓换入更优股")
                row["advice"] = trigger_reason
                sell_swaps.append(row)
                if ref_cand:
                    rc6 = str(ref_cand.get("code") or "")[:6].zfill(6)
                    r_ind = str(ref_cand.get("industry") or "其他")
                    d_ind = str(row.get("industry") or "其他")
                    used_cand_codes.add(rc6)
                    pre_ind_cnt[d_ind] = max(0, pre_ind_cnt.get(d_ind, 0) - 1)
                    pre_ind_cnt[r_ind] = pre_ind_cnt.get(r_ind, 0) + 1
            else:
                row["action"] = "HOLD"
                row["status_code"] = "HOLD_STEADY"
                row["status_badge"] = "🟢 拿稳不动"
                liq_note = (
                    f"（近20日均额 {row['adv20_wan']:.0f}万略低于5000万新买门槛，仅暂停新买、老仓按真实评分继续追踪）"
                    if row.get("below_liq_gate") and row.get("adv20_wan", 0) > 0
                    else ""
                )
                sc_txt = f"{float(cur_sc):.1f}分" if cur_sc is not None else "暂缺"
                if held_td < 3:
                    row["advice"] = (
                        f"刚买第 {held_td} 天（防频繁换手磨成本，满3天再做常规换弱；遇排雷或高位衰减即换仓）"
                        f" · 当前真实排 {rk_txt} / {sc_txt}{liq_note}"
                    )
                else:
                    row["advice"] = f"当前排 {rk_txt}（稳居前80强且趋势未衰，拿稳享趋势溢价）{liq_note}"
                retained_rows.append(row)

        # Pick exact replacement BUY candidates respecting single-industry cap <= max_per_ind!
        slots_needed = max(0, k - len(retained_rows))
        ind_cnt: Dict[str, int] = {}
        for r in retained_rows:
            ind_cnt[r["industry"]] = ind_cnt.get(r["industry"], 0) + 1

        sold_code_set = {s["code"] for s in sell_swaps}
        retained_code_set = {r["code"] for r in retained_rows}
        buy_fills: List[Dict[str, Any]] = []
        for cand in unheld_pool:
            if len(buy_fills) >= slots_needed:
                break
            c6 = str(cand.get("code") or "")[:6].zfill(6)
            if c6 in retained_code_set or c6 in sold_code_set:
                continue
            ind = str(cand.get("industry") or "其他")
            if ind_cnt.get(ind, 0) >= max_per_ind:
                continue
            buy_fills.append(
                {
                    "code": c6,
                    "name": str(cand.get("name") or c6),
                    "industry": ind,
                    "rank": int(cand.get("rank") or 1),
                    "score_100": float(cand.get("score_100") or 66.0),
                    "composite_z": float(cand.get("composite_z") or 1.5),
                    "expected_10d_excess_pct": float(cand.get("expected_10d_excess_pct") or 1.0),
                    "expected_return_range_80": str(cand.get("expected_return_range_80") or "-7.0% ~ +9.5%"),
                    "empirical_win_rate_pct": float(cand.get("empirical_win_rate_pct") or 57.5),
                    "close": float(cand.get("close") or 0.0),
                    "target_weight_pct": w_each,
                    "plain_reason": str(cand.get("plain_reason") or "O6全天候多因子最高期望递补"),
                    "risk_badges": list(cand.get("risk_badges") or []),
                }
            )
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

        # Pair each sell swap with its replacement for dead-simple UI presentation
        for i, sw in enumerate(sell_swaps):
            if i < len(buy_fills):
                rep = buy_fills[i]
                sw["replacement_code"] = rep["code"]
                sw["replacement_name"] = rep["name"]
                sw["replacement_score_100"] = rep["score_100"]
                sw["replacement_rank"] = rep["rank"]

        has_advice = bool(sell_swaps or (slots_needed > 0 and buy_fills))
        if not held_positions:
            headline = f"🟢 初始建仓建议：全天候 O6 精选 {len(buy_fills)} 只（每只等权 {w_each:g}%）"
        elif sell_swaps:
            swap_names = "、".join(f"卖 {s['code']}{s['name']} → 买 {s.get('replacement_code','')}{s.get('replacement_name','')}" for s in sell_swaps)
            headline = f"🔄 今日触发 {len(sell_swaps)} 笔高期望换仓建议：{swap_names}"
        elif buy_fills:
            headline = f"🟢 今日有 {len(buy_fills)} 个空缺仓位可补买（每只 {w_each:g}%）"
        else:
            headline = f"✅ 最新实时评分已核对：当前 {len(retained_rows)} 只持仓全部稳居宽缓冲带内，暂无换仓必要（拿稳省手续费）"

        try:
            rot_codes = [r["code"] for r in eval_rows] + [b["code"] for b in buy_fills]
            tr_map = self.hub.get_score_history_batch("u3_o6", rot_codes)
            for r in eval_rows:
                r["score_trend"] = tr_map.get(str(r["code"]).upper())
            for b in buy_fills:
                b["score_trend"] = tr_map.get(str(b["code"]).upper())
        except Exception:
            pass

        immediate_exits = [
            {
                "code": s["code"],
                "name": s["name"],
                "severity": "EXIT",
                "badge": s.get("status_badge") or "🔄 建议退出换仓",
                "reason": s.get("advice") or "",
                "timing": "09:31–09:45 早盘限价卖出",
                "replacement_text": (
                    f"建议同步换入 {s['replacement_code']} {s['replacement_name']}"
                    if s.get("replacement_code")
                    else "释放现金留待补充更优标的"
                ),
                "current_score_100": s.get("current_score_100"),
                "current_rank": s.get("current_rank"),
                "cum_ret_pct": s.get("cum_ret_pct"),
            }
            for s in sell_swaps
        ]
        warning_watch: List[Dict[str, Any]] = []
        for row in retained_rows:
            cur_rk = int(row.get("current_rank") or 9999)
            cur_sc = row.get("current_score_100")
            z_gap = row.get("z_gap_to_best")
            cum_ret = float(row.get("cum_ret_pct") or 0.0)
            held_td = int(row.get("held_trading_days") or 0)
            warns: List[Tuple[str, str]] = []
            if row.get("data_unavailable"):
                warns.append(("⚠️ 暂缺评分", "今日可能停牌或暂缺日线数据，系统暂停换弱判定（绝不凭空给低分卖出），复牌补齐数据后自动恢复评分"))
            if not row.get("data_unavailable") and cur_rk > 35:
                warns.append((
                    f"🟡 排名滑入观察区 (#{cur_rk})",
                    f"已跌出前35名（持满3天且跌出#80、或落后门外最强股≥0.80σ将触发换出；当前已持 {held_td} 天，{row.get('gap_plain', '')}）",
                ))
            if z_gap is not None and float(z_gap) >= 0.55:
                warns.append((
                    "🟡 落后门外最强股扩大",
                    f"{row.get('gap_plain', '')}（标准化分差 +{float(z_gap):.2f}σ；持满3天后若扩至 ≥+0.80σ 且排出前35将自动提示换出）",
                ))
            if cum_ret >= 15.0:
                warns.append((
                    "🎯 临近 +20% 止盈线",
                    f"当前已累计上涨 {cum_ret:+.1f}%：若触及 ≥+20% 且最新评分跌出前15，次日开盘无视3天期直接止盈换出",
                ))
            if row.get("below_liq_gate") and float(row.get("adv20_wan") or 0.0) > 0:
                sc_lbl = f"{float(cur_sc):.1f}分" if cur_sc is not None else "暂缺"
                rk_lbl = f"#{cur_rk}" if cur_rk < 9999 else "暂未评分"
                warns.append((
                    "💧 成交额暂低于新买门槛",
                    f"近20日日均成交 {float(row['adv20_wan']):.0f}万 < 5000万，因此不再出现在新买精选表；但老仓仍按真实因子分（{rk_lbl} / {sc_lbl}）继续追踪，未触发卖出",
                ))
            for badge_w, note_w in warns:
                warning_watch.append(
                    {
                        "code": row["code"],
                        "name": row["name"],
                        "badge": badge_w,
                        "note": note_w,
                        "current_rank": cur_rk,
                        "current_score_100": cur_sc,
                        "cum_ret_pct": cum_ret,
                    }
                )

        exit_rules_summary = [
            "① 排雷红牌（解禁≥5% / 大股东减持 / 立案 / 退市警示）：无视3天观察期，次日开盘无条件清仓",
            "② 暴涨止盈（累计涨幅 ≥+20% 且评分跌出前15）：无视3天观察期，次日开盘止盈换入新#1",
            "③ 常规换弱（持满3交易日后，排名跌出前80 或 跌出前35且落后门外最强 ≥0.80σ）：次日换弱留强",
        ]
        if immediate_exits:
            eg_status = "ACTION_EXIT"
            eg_headline = f"🔴 触发 {len(immediate_exits)} 笔退出/换仓条件，按早盘限价指令执行"
        elif warning_watch:
            eg_status = "CAUTION_WATCH"
            eg_headline = f"🟡 当前无强制退出标的；有 {len(warning_watch)} 项不利变化/门槛提示，请重点关注以下持仓边界"
        else:
            eg_status = "ALL_CLEAR"
            eg_headline = "✅ 全部在持标的数据健康且稳居强势区，暂无触发任何退出或降级预警（按下方红线持续盯盘）"
        exit_guidance = {
            "status_code": eg_status,
            "headline": eg_headline,
            "immediate_exits": immediate_exits,
            "warning_watch": warning_watch,
            "exit_rules_summary": exit_rules_summary,
        }

        rule_txt = "5年严格实证：宽缓冲日检超中证1000 +32.5%/年，排雷或暴涨≥20%次日即卖，常规换弱满3天检验以避开高频税费磨损。"
        return {
            "action_date": act_iso,
            "score_mode": dashboard.get("score_mode", "EOD_SETTLED"),
            "score_updated_at_bj": dashboard.get("score_updated_at_bj", ""),
            "has_rebalance_advice": has_advice,
            "has_action": has_advice,
            "headline": headline,
            "sell_swaps": sell_swaps,
            "keep_holdings": retained_rows,
            "buy_fills": buy_fills,
            "holdings_audit": eval_rows,
            "holding_evaluations": eval_rows,
            "exit_guidance": exit_guidance,
            "empirical_rule_note": rule_txt,
            "rule_summary": rule_txt,
        }

    def generate_signals(self, as_of_date: Optional[str] = None, **kwargs: Any) -> List[StrategySignal]:
        """Standard BaseQuantStrategy interface outputting StrategySignal + SellPlan objects."""
        top_n = int(kwargs.get("top_n", 5))
        force = bool(kwargs.get("force_refresh", False))
        dash = self.compute_live_dashboard(as_of_date=as_of_date, force_refresh=force, top_n=top_n)
        out: List[StrategySignal] = []
        buf_cut = int((dash.get("selected_mode_stats") or {}).get("buffer_keep_rank") or 18)
        max_ind = int((dash.get("selected_mode_stats") or {}).get("max_per_industry") or 2)
        for h in dash.get("holdings_top25") or []:
            ts_code = str(h["ts_code"])
            mkt = "SH" if ts_code.endswith(".SH") else "SZ"
            sell_plan = SellPlan(
                expected_peak_window=f"{dash['planned_exit_date_10d']} (持有10交易日到期检验；暴涨≥+20%次日开盘提前止盈)",
                target_exit_date=str(dash["planned_exit_date_10d"]),
                expected_holding_days=10,
                take_profit_pct=20.0,
                stop_loss_pct=0.0,
                time_stop_rule=f"双周到期若跌出全池Top-{buf_cut}缓冲带则换出，仍在Top-{buf_cut}内自然续持；禁止价格止损(-8%/-10%实证均严重负优化)",
                crowding_exit_rule=f"同行业硬上限≤{max_ind}只；持有期若暴涨≥+20%次日开盘止盈，若遇证监会立案/退市警示立即人工清仓",
            )
            sig = StrategySignal(
                code=str(h["code"]),
                name=str(h["name"]),
                market=mkt,
                strategy_id=self.strategy_id,
                index_code="000852",
                event_type=f"U3_O6_SLICE_{h['slice']}",
                direction="BUY",
                consensus_tier="U3_MIDSMALL_O6_CHAMPION",
                quant_score=float(h["score_100"]),
                inclusion_prob=1.0,
                confidence=0.85,
                current_price=float(h["close"]),
                admc_yi=float(h["fcap_yi"]),
                adv20_yi=float(h["adv20_yi"]),
                est_weight_delta_pct=float(h["target_weight_pct"]),
                net_passive_flow_yi=0.0,
                flow_impact_days=0.0,
                expected_return_pct=float(h.get("expected_10d_excess_pct") or 0.96),
                capital_annualized_return_pct=float(h.get("expected_ann_excess_pct") or 23.2),
                as_of_date=str(dash["as_of_date"]),
                entry_window=f"{dash['target_action_date']} 09:31~09:45 限价买入 ({h['slice_label']})",
                sell_plan=sell_plan,
                factor_scores={
                    "composite_z": float(h["composite_z"]),
                    "pit_roe_ann_pct": float(h["pit_roe_ann_pct"] or 0.0),
                    "pit_profit_yoy_pct": float(h["pit_profit_yoy_pct"] or 0.0),
                    "pit_holder_num_chg_pct": float(h["pit_holder_num_chg_pct"] or 0.0),
                },
                rationale=(
                    f"U3流动性中小盘O6四模型集成第{h['slot']}名(行业:{h['industry']}, 流通{h['fcap_yi']}亿, "
                    f"20日均成交{h['adv20_yi']}亿, 综合Z={h['composite_z']:+.2f})"
                ),
                extra={
                    "slice": h["slice"],
                    "industry": h["industry"],
                    "risk_badges": h["risk_badges"],
                    "model_votes": h["model_votes"],
                },
            )
            out.append(sig)
        return out


_U3_SINGLETON: Optional[U3MidSmallMultiFactorStrategy] = None


def get_u3_midsmall_strategy() -> U3MidSmallMultiFactorStrategy:
    global _U3_SINGLETON
    if _U3_SINGLETON is None:
        _U3_SINGLETON = U3MidSmallMultiFactorStrategy()
    return _U3_SINGLETON
