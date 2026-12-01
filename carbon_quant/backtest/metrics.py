from __future__ import annotations

import math
from datetime import date
from typing import Any, Dict, List

import numpy as np
from scipy.stats import norm, skew, kurtosis


def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    sharpe_obs_non_ann: float,
    n_trials: int = 1,
) -> float:
    """
    Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR) probability in [0, 1].
    Accounts for non-normality (skewness, kurtosis), sample length T, and multiple testing N_trials.
    """
    T = len(returns)
    if T < 4 or not math.isfinite(sharpe_obs_non_ann):
        return 0.50
    # Effective independent trials N_eff = ceil(sqrt(N_trials)) for correlated parameter grids
    # (per López de Prado correlated-strategy clustering adjustment)
    n_t = max(1, int(math.ceil(math.sqrt(max(1, int(n_trials))))))
    if n_t <= 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = norm.ppf(1.0 - 1.0 / n_t)
        z2 = norm.ppf(1.0 - 1.0 / (n_t * math.e))
        sr_star = (((1.0 - euler_gamma) * z1 + euler_gamma * z2)) / math.sqrt(max(T - 1, 1))

    g3 = float(skew(returns, bias=False)) if T >= 5 else 0.0
    g4 = float(kurtosis(returns, fisher=False, bias=False)) if T >= 5 else 3.0
    denom_sq = max(1e-6, 1.0 - g3 * sharpe_obs_non_ann + ((g4 - 1.0) / 4.0) * (sharpe_obs_non_ann ** 2))
    z_stat = ((sharpe_obs_non_ann - sr_star) * math.sqrt(T - 1)) / math.sqrt(denom_sq)
    return round(float(norm.cdf(z_stat)), 4)


def compute_backtest_metrics(
    daily_records: List[Dict[str, Any]],
    cycle_summaries: List[Dict[str, Any]],
    trades: List[Dict[str, Any]],
    n_trials: int = 1,
) -> Dict[str, Any]:
    if not daily_records:
        return {
            "total_return_pct": 0.0,
            "benchmark_return_pct": 0.0,
            "excess_return_pct": 0.0,
            "active_capital_annualized_pct": 0.0,
            "excess_capital_annualized_pct": 0.0,
            "sharpe_ratio": 0.0,
            "information_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "deflated_sharpe_prob": 0.0,
            "oos_cycle_win_rate": 0.0,
            "trade_win_rate": 0.0,
            "inclusion_hit_rate": 0.0,
            "active_trading_days": 0,
        }

    strat_rets = np.array([float(r["strat_ret"]) for r in daily_records], dtype=float)
    bench_rets = np.array([float(r["bench_ret"]) for r in daily_records], dtype=float)
    excess_rets = strat_rets - bench_rets
    active_mask = np.array([bool(r.get("is_invested", True)) for r in daily_records], dtype=bool)

    eq_strat = np.cumprod(1.0 + strat_rets)
    eq_bench = np.cumprod(1.0 + bench_rets)
    eq_excess = np.cumprod(1.0 + excess_rets)

    tot_ret = float(eq_strat[-1] - 1.0)
    tot_bench = float(eq_bench[-1] - 1.0)
    tot_excess = float(eq_excess[-1] - 1.0)

    # Peak-to-trough Max Drawdown on strategy equity and excess equity
    peaks = np.maximum.accumulate(eq_strat)
    dd = (eq_strat - peaks) / peaks
    max_dd = float(np.min(dd)) if len(dd) else 0.0

    ex_peaks = np.maximum.accumulate(eq_excess)
    ex_dd = (eq_excess - ex_peaks) / ex_peaks
    max_excess_dd = float(np.min(ex_dd)) if len(ex_dd) else 0.0

    active_days = int(np.sum(active_mask))
    act_rets = strat_rets[active_mask] if active_days > 0 else strat_rets
    act_ex_rets = excess_rets[active_mask] if active_days > 0 else excess_rets

    # Active Capital Annualized Return (资金占用年化收益率): annualized strictly over active capital-deployed days!
    if active_days > 0:
        cum_act = float(np.prod(1.0 + act_rets))
        cum_act_ex = float(np.prod(1.0 + act_ex_rets))
        cap_ann = (cum_act ** (252.0 / active_days) - 1.0) if cum_act > 0 else -1.0
        ex_cap_ann = (cum_act_ex ** (252.0 / active_days) - 1.0) if cum_act_ex > 0 else -1.0
    else:
        cap_ann, ex_cap_ann = 0.0, 0.0

    # True calendar CAGR across span of backtest dates (falling back to 252 trading-day count)
    total_days = max(len(strat_rets), 1)
    cal_years = total_days / 252.0
    try:
        d0_str = str(daily_records[0].get("date") or "")[:10]
        d1_str = str(daily_records[-1].get("date") or "")[:10]
        if len(d0_str) == 10 and len(d1_str) == 10 and d1_str > d0_str:
            cal_span = max(1, (date.fromisoformat(d1_str) - date.fromisoformat(d0_str)).days)
            cal_years = cal_span / 365.25
    except Exception:
        pass
    cagr = (eq_strat[-1] ** (1.0 / max(cal_years, 1e-4)) - 1.0) if eq_strat[-1] > 0 else -1.0

    std_s = float(np.std(act_rets, ddof=1)) if len(act_rets) > 2 else 0.0
    mean_s = float(np.mean(act_rets)) if len(act_rets) else 0.0
    sharpe = (mean_s / std_s * math.sqrt(252.0)) if std_s > 1e-8 else 0.0
    sr_non_ann_ex = (float(np.mean(act_ex_rets)) / float(np.std(act_ex_rets, ddof=1))) if len(act_ex_rets) > 2 and np.std(act_ex_rets, ddof=1) > 1e-8 else 0.0
    info_ratio = sr_non_ann_ex * math.sqrt(252.0)

    # Full-sample LPM2 downside semi-deviation around 0
    lpm_down = float(np.sqrt(np.mean(np.minimum(0.0, act_rets) ** 2))) if len(act_rets) > 2 else (std_s or 1e-6)
    sortino = (mean_s / lpm_down * math.sqrt(252.0)) if lpm_down > 1e-8 else 0.0

    dsr_prob = compute_deflated_sharpe_ratio(act_ex_rets, sr_non_ann_ex, n_trials=n_trials)

    cyc_ex = [float(c.get("cycle_excess_pct", 0.0)) for c in cycle_summaries]
    oos_win_rate = float(np.mean([x > 0 for x in cyc_ex])) if cyc_ex else 0.0

    tr_rets = [float(t.get("net_ret_pct", 0.0)) for t in trades]
    tr_ex = [float(t.get("excess_ret_pct", 0.0)) for t in trades]
    tr_hits = [int(t.get("actual_added", 0)) for t in trades if int(t.get("actual_added", -1)) >= 0]
    hold_d = [int(t.get("holding_days", 0)) for t in trades if t.get("holding_days")]

    return {
        "total_return_pct": round(tot_ret * 100.0, 2),
        "benchmark_return_pct": round(tot_bench * 100.0, 2),
        "excess_return_pct": round(tot_excess * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "active_capital_annualized_pct": round(cap_ann * 100.0, 2),
        "excess_capital_annualized_pct": round(ex_cap_ann * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "information_ratio": round(info_ratio, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "max_excess_drawdown_pct": round(max_excess_dd * 100.0, 2),
        "calmar_ratio": round((cap_ann / abs(max_dd)) if abs(max_dd) > 1e-4 else 0.0, 2),
        "deflated_sharpe_prob": dsr_prob,
        "oos_cycles_count": len(cycle_summaries),
        "oos_cycle_win_rate": round(oos_win_rate * 100.0, 1),
        "total_trades": len(trades),
        "trade_win_rate": round(float(np.mean([x > 0 for x in tr_rets])) * 100.0, 1) if tr_rets else 0.0,
        "trade_excess_win_rate": round(float(np.mean([x > 0 for x in tr_ex])) * 100.0, 1) if tr_ex else 0.0,
        "avg_trade_net_ret_pct": round(float(np.mean(tr_rets)), 2) if tr_rets else 0.0,
        "avg_holding_days": round(float(np.mean(hold_d)), 1) if hold_d else 0.0,
        "inclusion_hit_rate": round(float(np.mean(tr_hits)) * 100.0, 1) if tr_hits else 0.0,
        "active_trading_days": active_days,
        "n_trials_adjusted": n_trials,
    }
