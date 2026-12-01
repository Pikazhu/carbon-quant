from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd


class CrossSectionalFactorProcessor:
    """
    Institutional cross-sectional factor hygiene:
    1. MAD (Median Absolute Deviation) Winsorization (outlier clipping without mean distortion)
    2. Optional Log-Market-Cap linear neutralization
    3. Rank-percentile or Z-score standardization mapped into [0, 100]
    """

    @staticmethod
    def winsorize_mad(s: pd.Series, n_mad: float = 3.5) -> pd.Series:
        x = pd.to_numeric(s, errors="coerce")
        med = x.median()
        if pd.isna(med):
            return x.fillna(0.0)
        mad = (x - med).abs().median()
        if mad <= 1e-12:
            std = x.std()
            if pd.isna(std) or std <= 1e-12:
                return x.fillna(med)
            return x.clip(med - 3.0 * std, med + 3.0 * std)
        scale = 1.4826 * mad
        return x.clip(med - n_mad * scale, med + n_mad * scale)

    @classmethod
    def zscore(cls, s: pd.Series, higher_is_better: bool = True) -> pd.Series:
        w = cls.winsorize_mad(s)
        mu = w.mean()
        sd = w.std()
        if pd.isna(sd) or sd <= 1e-12:
            z = pd.Series(0.0, index=s.index)
        else:
            z = (w - mu) / sd
        return z if higher_is_better else -z

    @classmethod
    def score_0_100(cls, s: pd.Series, higher_is_better: bool = True) -> pd.Series:
        if len(s) == 0:
            return pd.Series(dtype=float)
        if len(s) == 1:
            return pd.Series([65.0], index=s.index)
        z = cls.zscore(s, higher_is_better=higher_is_better).fillna(0.0)
        # Smooth logistic mapping centered at 50, ±2.5 sigma -> ~[8, 92]
        scores = 100.0 / (1.0 + np.exp(-0.85 * z))
        return scores.clip(1.0, 99.0)


class FactorLibrary:
    """
    Standardized multi-factor calculators shared across Index Rebalance, Momentum,
    Weight Adjustment, Buyback, and Multi-Factor Scoring engines.
    """

    DEFAULT_FACTOR_WEIGHTS: Dict[str, float] = {
        "f_passive_flow_days": 0.34,       # Net ETF Passive Buying / ADV20 (17-cycle proven 2.4x alpha driver)
        "f_inclusion_prob": 0.24,          # Calibrated CSIndex inclusion probability
        "f_non_consensus_asymmetry": 0.18, # Borderline / 240-vacuum surprise potential * uncrowdedness
        "f_anti_crowding": 0.14,           # Penalizes excessive pre-announcement front-running
        "f_residual_momentum": 0.08,       # Medium-term trend stability
        "f_liquidity_quality": 0.02,       # Light tradability floor only (avoids over-rewarding giant ADV)
    }

    @staticmethod
    def csindex_free_float_ratio(raw_float_ratio: float) -> float:
        """
        Official CSIndex Free-Float Tiering Rule (分级靠档法):
        <= 15%: ceil to nearest 1%; (15%, 80%]: ceil to nearest 10%; > 80%: 100%.
        """
        r = max(0.01, min(1.0, float(raw_float_ratio)))
        if r <= 0.15 + 1e-9:
            return min(0.15, float(np.ceil(round(r * 100.0, 9))) / 100.0)
        if r <= 0.80 + 1e-9:
            return min(0.80, float(np.ceil(round(r * 10.0, 9))) / 10.0)
        return 1.0

    @classmethod
    def compute_rebalance_factors(
        cls,
        df: pd.DataFrame,
        selection_mode: str = "balanced",
        custom_weights: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Computes standardized 0-100 factor scores and composite quant score for candidate stocks.
        `selection_mode`:
          - 'balanced': Equilibrium between hit-rate, flow impact, and non-crowding
          - 'non_consensus_roce': Maximizes Active Capital Annualized Return (资金占用年化收益率)
                                  by up-weighting borderline surprise + flow-impact-per-ADV + anti-crowding
          - 'high_precision_consensus': Maximizes inclusion hit-rate (high P_inc & top rank)
        """
        if df.empty:
            return df
        out = df.copy()
        proc = CrossSectionalFactorProcessor

        # Log-saturated flow_impact_days (empirical 17-cycle alpha peaks at 0.35~1.25d; >1.5d plateaus)
        fid_sat = np.log1p(out["flow_impact_days"].clip(lower=0.0, upper=1.25) * 4.0)
        out["f_passive_flow_days"] = proc.score_0_100(fid_sat, higher_is_better=True)
        out["f_inclusion_prob"] = (out["inclusion_prob"].clip(0.0, 1.0) * 100.0)

        # Non-consensus asymmetry peaks around P_inc in [0.58, 0.86] where inclusion is likely
        # yet NOT fully priced in; mild 1.15x boost for high-conviction 240-vacuum (p>=0.62) avoids inflating tail-end bubbles!
        p = out["inclusion_prob"].clip(0.01, 0.99)
        surprise_bell = np.exp(-((p - 0.68) ** 2) / (2.0 * (0.20 ** 2)))
        uncrowded_mult = np.clip(1.0 - np.maximum(0.0, out["pre_runup_20d"] - 0.04) * 3.2, 0.2, 1.25)
        vac_flag = out["is_240_vacuum"].fillna(0).astype(float) if "is_240_vacuum" in out.columns else pd.Series(0.0, index=out.index)
        vac_mult = np.where((vac_flag > 0.5) & (p >= 0.62) & (out["pre_runup_20d"] <= 0.14), 1.15, 1.0)
        raw_non_consensus = surprise_bell * uncrowded_mult * vac_mult * np.log1p(out["flow_impact_days"].clip(lower=0.0, upper=1.25) * 3.0)
        out["f_non_consensus_asymmetry"] = proc.score_0_100(raw_non_consensus, higher_is_better=True)

        # Anti-crowding penalizes stocks that already surged >12-20% ahead of announcement
        out["f_anti_crowding"] = proc.score_0_100(out["pre_runup_20d"], higher_is_better=False)
        out["f_residual_momentum"] = proc.score_0_100(out.get("review_ret", pd.Series(0.0, index=out.index)), higher_is_better=True)
        out["f_liquidity_quality"] = proc.score_0_100(np.log1p(out["adv20_yi"].clip(lower=0.01)), higher_is_better=True)

        if custom_weights:
            w = dict(custom_weights)
        elif selection_mode == "non_consensus_roce":
            w = {
                "f_passive_flow_days": 0.32,
                "f_inclusion_prob": 0.14,
                "f_non_consensus_asymmetry": 0.30,
                "f_anti_crowding": 0.16,
                "f_residual_momentum": 0.04,
                "f_liquidity_quality": 0.04,
            }
        elif selection_mode == "high_precision_consensus":
            w = {
                "f_passive_flow_days": 0.32,
                "f_inclusion_prob": 0.38,
                "f_non_consensus_asymmetry": 0.10,
                "f_anti_crowding": 0.12,
                "f_residual_momentum": 0.06,
                "f_liquidity_quality": 0.02,
            }
        else:
            w = dict(cls.DEFAULT_FACTOR_WEIGHTS)

        w_sum = sum(w.values()) or 1.0
        comp = pd.Series(0.0, index=out.index)
        for fk, fw in w.items():
            if fk in out.columns:
                comp += out[fk] * (fw / w_sum)

        # Re-calibrate variance loss from averaging 6 factors so composite spans the same [0, 100] dynamic range
        stretched = 50.0 + (comp - 50.0) * 1.38
        out["quant_score"] = stretched.clip(5.0, 97.5).round(2)
        return out
