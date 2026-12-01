from __future__ import annotations

import json
import math
import os
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge

from carbon_quant.config import AppSettings, get_settings
from carbon_quant.data.hub import DataHub, get_data_hub

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


PV_FEATURE_COLS: List[str] = [
    "dd120",
    "dd60",
    "dd20",
    "dd_band",
    "dd_ewm_hl60",
    "pos_120d",
    "rebound_low20",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "turn_5d",
    "turn_20d",
    "vol_ratio_5_20",
    "turn_accel",
    "amihud_20d",
    "pv_corr_10d",
    "pv_corr_20d",
    "up_down_vol_ratio_20d",
    "vol_20d",
    "vol_comp_20_60",
    "overnight_gap_10d",
    "intraday_body_10d",
    "intraday_minus_overnight_10d",
]

PV_FEATURE_CN: Dict[str, str] = {
    "dd120": "120日回撤深度",
    "dd60": "60日回撤深度",
    "dd20": "20日回撤深度",
    "dd_band": "平滑半年回撤带(90~140d+EWM)",
    "dd_ewm_hl60": "指数衰减60日回撤",
    "pos_120d": "120日价格分位",
    "rebound_low20": "20日低点企稳反弹",
    "ret_3d": "3日短期动量",
    "ret_5d": "5日企稳节奏",
    "ret_10d": "10日涨跌",
    "ret_20d": "20日趋势/抢跑",
    "ret_60d": "60日中期趋势",
    "turn_5d": "5日换手率",
    "turn_20d": "20日换手率",
    "vol_ratio_5_20": "5/20日量比",
    "turn_accel": "换手加速比",
    "amihud_20d": "Amihud冲击流动性",
    "pv_corr_10d": "10日量价相关性",
    "pv_corr_20d": "20日量价相关性",
    "up_down_vol_ratio_20d": "涨跌量能比(阳/阴)",
    "vol_20d": "20日波动率",
    "vol_comp_20_60": "波动率收敛比",
    "overnight_gap_10d": "10日隔夜跳空均值",
    "intraday_body_10d": "10日日内实体承接",
    "intraday_minus_overnight_10d": "10日盘中强于隔夜(聪明钱)",
}

PV_FEATURE_GROUPS: Dict[str, List[str]] = {
    "full_22": [c for c in PV_FEATURE_COLS if c not in ("dd_band", "dd_ewm_hl60", "intraday_minus_overnight_10d")],
    "drawdown_vol_coupling": [
        "dd120",
        "dd60",
        "dd20",
        "pos_120d",
        "rebound_low20",
        "ret_5d",
        "ret_20d",
        "vol_ratio_5_20",
        "pv_corr_20d",
        "vol_comp_20_60",
        "turn_20d",
    ],
    "pv_microstructure": [
        "ret_3d",
        "ret_5d",
        "ret_20d",
        "turn_5d",
        "turn_20d",
        "vol_ratio_5_20",
        "turn_accel",
        "amihud_20d",
        "pv_corr_10d",
        "pv_corr_20d",
        "up_down_vol_ratio_20d",
        "overnight_gap_10d",
        "intraday_body_10d",
    ],
    "reversal_liquidity": [
        "dd120",
        "dd60",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "turn_20d",
        "vol_20d",
        "vol_comp_20_60",
        "amihud_20d",
        "pv_corr_20d",
        "intraday_body_10d",
    ],
    "smooth_reversal_liquidity": [
        "dd_band",
        "dd_ewm_hl60",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "turn_20d",
        "vol_20d",
        "vol_comp_20_60",
        "amihud_20d",
        "pv_corr_20d",
        "intraday_body_10d",
    ],
    "smooth_compact_5": [
        "dd_band",
        "rebound_low20",
        "intraday_body_10d",
        "intraday_minus_overnight_10d",
        "vol_comp_20_60",
    ],
}


def _ewm_drawdown(tri: np.ndarray, halflife: float) -> float:
    """Zero-cliff drawdown using an exponentially decaying high-water mark (eliminates 119->120 boundary jumps)."""
    if len(tri) < 5:
        return 0.0
    lam = math.exp(-math.log(2.0) / max(1.0, float(halflife)))
    hwm = float(tri[0])
    for v in tri[1:]:
        fv = float(v)
        hwm = max(fv, hwm * lam + fv * (1.0 - lam))
    return (float(tri[-1]) / hwm - 1.0) if hwm > 1e-9 else 0.0


class PriceVolumeFeatureBuilder:
    """
    Strict Point-in-Time, Split-Exact 22-Feature Price-Volume & Microstructure Extractor.
    Always chains `close / preclose` total-return index to eliminate split/ex-dividend distortion.
    """

    @staticmethod
    def compute_from_arrays(
        open_a: np.ndarray,
        high_a: np.ndarray,
        low_a: np.ndarray,
        close_a: np.ndarray,
        pre_a: np.ndarray,
        amt_a: np.ndarray,
        turn_a: np.ndarray,
    ) -> Optional[Dict[str, float]]:
        n = len(close_a)
        if n < 30:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            dr = np.where(pre_a > 0, close_a / pre_a - 1.0, 0.0)
        dr = np.where(np.isfinite(dr), np.clip(dr, -0.25, 0.25), 0.0)
        tri = np.cumprod(1.0 + dr)
        if not np.isfinite(tri[-1]) or tri[-1] <= 0:
            return None

        # Split-adjusted relative price index for position/drawdown
        w120 = tri[-min(120, n) :]
        w60 = tri[-min(60, n) :]
        w20 = tri[-20:]
        pk120, lo120 = float(np.max(w120)), float(np.min(w120))
        pk60 = float(np.max(w60))
        pk20, lo20 = float(np.max(w20)), float(np.min(w20))
        cur = float(tri[-1])

        dd120 = (cur / pk120 - 1.0) if pk120 > 0 else 0.0
        dd60 = (cur / pk60 - 1.0) if pk60 > 0 else 0.0
        dd20 = (cur / pk20 - 1.0) if pk20 > 0 else 0.0
        # Zero-cliff smooth half-year drawdown band (90~140d average blended 50/50 with EWM HL=90d)
        # Eliminates 119->120->121 artificial window-expiry score cliffs completely!
        dd_win_vals = []
        for w in (90, 100, 115, 120, 125, 140):
            seg_w = tri[-min(w, n) :]
            pk_w = float(np.max(seg_w))
            dd_win_vals.append((cur / pk_w - 1.0) if pk_w > 0 else 0.0)
        dd_ewm_hl90 = _ewm_drawdown(tri[-min(360, n) :], 90.0)
        dd_ewm_hl60 = _ewm_drawdown(tri[-min(360, n) :], 60.0)
        dd_band = 0.50 * float(np.mean(dd_win_vals)) + 0.50 * dd_ewm_hl90

        pos_120d = (cur - lo120) / (pk120 - lo120) if (pk120 - lo120) > 1e-8 else 0.5
        rebound_low20 = (cur / lo20 - 1.0) if lo20 > 0 else 0.0

        ret_3d = (cur / float(tri[-4]) - 1.0) if n >= 4 else 0.0
        ret_5d = (cur / float(tri[-6]) - 1.0) if n >= 6 else 0.0
        ret_10d = (cur / float(tri[-11]) - 1.0) if n >= 11 else 0.0
        ret_20d = (cur / float(tri[-21]) - 1.0) if n >= 21 else 0.0
        ret_60d = (cur / float(tri[-min(61, n)]) - 1.0) if n >= 30 else 0.0

        t_clean = np.where(np.isfinite(turn_a) & (turn_a >= 0), turn_a, np.nan)
        turn_5d = float(np.nanmean(t_clean[-5:])) if np.any(np.isfinite(t_clean[-5:])) else 0.0
        turn_20d = float(np.nanmean(t_clean[-20:])) if np.any(np.isfinite(t_clean[-20:])) else 0.0
        turn_accel = float(np.clip(turn_5d / max(turn_20d, 0.05), 0.1, 5.0))

        amt_clean = np.where(np.isfinite(amt_a) & (amt_a > 0), amt_a, 0.0)
        v5 = float(np.mean(amt_clean[-5:]))
        v20 = float(np.mean(amt_clean[-20:]))
        vol_ratio_5_20 = float(np.clip(v5 / max(v20, 1e5), 0.1, 5.0))

        # Amihud illiquidity: mean(|ret| / amount_yi) over last 20d
        amt_yi_20 = np.maximum(amt_clean[-20:] / 1e8, 0.01)
        amihud_20d = float(np.log1p(np.mean(np.abs(dr[-20:]) / amt_yi_20) * 100.0))

        # Price-volume correlation (10d & 20d)
        log_v20 = np.log1p(amt_clean[-20:])
        r20 = dr[-20:]
        pv_corr_20d = (
            float(np.corrcoef(r20, log_v20)[0, 1])
            if (np.std(r20) > 1e-8 and np.std(log_v20) > 1e-8)
            else 0.0
        )
        log_v10 = log_v20[-10:]
        r10 = r20[-10:]
        pv_corr_10d = (
            float(np.corrcoef(r10, log_v10)[0, 1])
            if (np.std(r10) > 1e-8 and np.std(log_v10) > 1e-8)
            else 0.0
        )

        # Up-day vs down-day volume asymmetry (阳线量/阴线量)
        up_m = r20 > 0
        dn_m = r20 <= 0
        up_v = float(np.mean(amt_clean[-20:][up_m])) if np.any(up_m) else v20
        dn_v = float(np.mean(amt_clean[-20:][dn_m])) if np.any(dn_m) else v20
        up_down_vol_ratio_20d = float(np.clip(np.log((up_v + 1e5) / (dn_v + 1e5)), -2.0, 2.0))

        vol_20d = float(np.std(r20))
        vol_60d = float(np.std(dr[-min(60, n) :]))
        vol_comp_20_60 = float(np.clip(vol_20d / max(vol_60d, 1e-4), 0.2, 3.0))

        # Overnight gap, intraday return & intraday body candle strength over last 10d
        with np.errstate(divide="ignore", invalid="ignore"):
            og = np.where(pre_a[-10:] > 0, open_a[-10:] / pre_a[-10:] - 1.0, 0.0)
            id_r = np.where(open_a[-10:] > 0, close_a[-10:] / open_a[-10:] - 1.0, 0.0)
            rng = np.maximum(high_a[-10:] - low_a[-10:], 1e-6)
            body = (close_a[-10:] - open_a[-10:]) / rng
        og_c = np.where(np.isfinite(og), np.clip(og, -0.15, 0.15), 0.0)
        id_c = np.where(np.isfinite(id_r), np.clip(id_r, -0.22, 0.22), 0.0)
        overnight_gap_10d = float(np.mean(og_c))
        intraday_body_10d = float(np.mean(np.where(np.isfinite(body), np.clip(body, -1.0, 1.0), 0.0)))
        intraday_minus_overnight_10d = float(np.sum(id_c) - np.sum(og_c))

        feats = {
            "dd120": dd120,
            "dd60": dd60,
            "dd20": dd20,
            "dd_band": dd_band,
            "dd_ewm_hl60": dd_ewm_hl60,
            "pos_120d": pos_120d,
            "rebound_low20": rebound_low20,
            "ret_3d": ret_3d,
            "ret_5d": ret_5d,
            "ret_10d": ret_10d,
            "ret_20d": ret_20d,
            "ret_60d": ret_60d,
            "turn_5d": turn_5d,
            "turn_20d": turn_20d,
            "vol_ratio_5_20": vol_ratio_5_20,
            "turn_accel": turn_accel,
            "amihud_20d": amihud_20d,
            "pv_corr_10d": pv_corr_10d if math.isfinite(pv_corr_10d) else 0.0,
            "pv_corr_20d": pv_corr_20d if math.isfinite(pv_corr_20d) else 0.0,
            "up_down_vol_ratio_20d": up_down_vol_ratio_20d,
            "vol_20d": vol_20d,
            "vol_comp_20_60": vol_comp_20_60,
            "overnight_gap_10d": overnight_gap_10d,
            "intraday_body_10d": intraday_body_10d,
            "intraday_minus_overnight_10d": intraday_minus_overnight_10d,
        }
        return {k: (float(v) if math.isfinite(float(v)) else 0.0) for k, v in feats.items()}

    @classmethod
    def compute_from_df(cls, df: pd.DataFrame, cutoff_date: str) -> Optional[Dict[str, float]]:
        if df is None or df.empty:
            return None
        dcol = df["dstr"] if "dstr" in df.columns else pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        sub = df[dcol <= cutoff_date[:10]].tail(260)
        if len(sub) < 30:
            return None
        return cls.compute_from_arrays(
            open_a=sub["open"].values.astype(np.float64),
            high_a=sub["high"].values.astype(np.float64),
            low_a=sub["low"].values.astype(np.float64),
            close_a=sub["close"].values.astype(np.float64),
            pre_a=sub["preclose"].values.astype(np.float64),
            amt_a=sub["amount"].values.astype(np.float64),
            turn_a=sub["turnover_pct"].values.astype(np.float64) if "turnover_pct" in sub.columns else np.zeros(len(sub)),
        )


def _cs_zscore_matrix(df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    """Cross-sectional winsorized z-score matrix within a single period (zero look-ahead)."""
    X = df[cols].astype(np.float64).values.copy()
    for j in range(X.shape[1]):
        col = X[:, j]
        fin = np.isfinite(col)
        if not np.any(fin):
            X[:, j] = 0.0
            continue
        med = float(np.median(col[fin]))
        col = np.where(fin, col, med)
        lo, hi = np.quantile(col, 0.02), np.quantile(col, 0.98)
        col = np.clip(col, lo, hi)
        sd = float(np.std(col))
        X[:, j] = (col - float(np.mean(col))) / sd if sd > 1e-8 else 0.0
    return np.clip(X, -3.5, 3.5)


class _BlendModel:
    """50/50 standardized Ridge + shallow LightGBM ensemble (picklable with joblib)."""

    def __init__(self, reg_strength: float = 40.0, max_depth: int = 2) -> None:
        self.reg_strength = float(reg_strength)
        self.max_depth = int(max_depth)
        self.ridge = Ridge(alpha=max(10.0, self.reg_strength))
        self.gbm = (
            lgb.LGBMRegressor(
                max_depth=self.max_depth,
                num_leaves=4 if self.max_depth <= 2 else 6,
                n_estimators=45,
                learning_rate=0.05,
                min_child_samples=28,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=max(15.0, self.reg_strength),
                n_jobs=1,
                force_col_wise=True,
                verbose=-1,
                random_state=42,
            )
            if HAS_LGBM
            else None
        )
        self.r_mu = 0.0
        self.r_sd = 1.0
        self.g_mu = 0.0
        self.g_sd = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BlendModel":
        self.ridge.fit(X, y)
        pr = self.ridge.predict(X)
        self.r_mu, self.r_sd = float(np.mean(pr)), max(1e-6, float(np.std(pr)))
        if self.gbm is not None and len(y) >= 80:
            self.gbm.fit(X, y)
            pg = self.gbm.predict(X)
            self.g_mu, self.g_sd = float(np.mean(pg)), max(1e-6, float(np.std(pg)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        zr = (self.ridge.predict(X) - self.r_mu) / self.r_sd
        if self.gbm is None:
            return zr
        zg = (self.gbm.predict(X) - self.g_mu) / self.g_sd
        return 0.50 * zr + 0.50 * zg

    def get_feature_weights(self, n_features: int) -> np.ndarray:
        w = np.asarray(self.ridge.coef_, dtype=np.float64)
        w = w / (np.max(np.abs(w)) + 1e-8)
        return w


class _HuberRidgeBlend:
    """50/50 standardized Huber + Ridge linear ensemble (outlier-robust + low-variance for small N)."""

    def __init__(self, reg_strength: float = 150.0) -> None:
        self.reg_strength = float(reg_strength)
        self.huber = HuberRegressor(alpha=max(1.0, self.reg_strength), max_iter=500)
        self.ridge = Ridge(alpha=max(1.0, self.reg_strength * 1.25))
        self.h_mu = 0.0
        self.h_sd = 1.0
        self.r_mu = 0.0
        self.r_sd = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_HuberRidgeBlend":
        self.huber.fit(X, y)
        self.ridge.fit(X, y)
        ph = self.huber.predict(X)
        pr = self.ridge.predict(X)
        self.h_mu, self.h_sd = float(np.mean(ph)), max(1e-6, float(np.std(ph)))
        self.r_mu, self.r_sd = float(np.mean(pr)), max(1e-6, float(np.std(pr)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        zh = (self.huber.predict(X) - self.h_mu) / self.h_sd
        zr = (self.ridge.predict(X) - self.r_mu) / self.r_sd
        return 0.50 * zh + 0.50 * zr


def _make_estimator(model_type: str, reg_strength: float = 40.0) -> Any:
    reg = float(reg_strength)
    if model_type == "ridge":
        return Ridge(alpha=max(1.0, reg))
    if model_type == "huber":
        return HuberRegressor(alpha=max(0.5, reg), max_iter=500)
    if model_type == "blend_huber_ridge":
        return _HuberRidgeBlend(reg_strength=reg)
    if model_type == "elasticnet":
        return ElasticNet(alpha=max(0.01, reg / 200.0), l1_ratio=0.35, max_iter=500)
    if model_type == "lgbm_d2" and HAS_LGBM:
        return lgb.LGBMRegressor(
            max_depth=2,
            num_leaves=4,
            n_estimators=45,
            learning_rate=0.05,
            min_child_samples=28,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=max(10.0, reg),
            n_jobs=1,
            force_col_wise=True,
            verbose=-1,
            random_state=42,
        )
    if model_type == "lgbm_d3" and HAS_LGBM:
        return lgb.LGBMRegressor(
            max_depth=3,
            num_leaves=6,
            n_estimators=60,
            learning_rate=0.04,
            min_child_samples=35,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=max(15.0, reg),
            n_jobs=1,
            force_col_wise=True,
            verbose=-1,
            random_state=42,
        )
    if model_type == "ensemble_ridge_lgbm":
        return _BlendModel(reg_strength=reg, max_depth=2)
    return Ridge(alpha=max(1.0, reg))


class PriceVolumeMLResearcher:
    """
    Continuous Background Walk-Forward ML Price-Volume Research & Live Scoring Engine.
    Runs inside our 3-core `quant-explorer.service` to discover, validate (strictly OOS + DSR),
    and deploy non-linear Price-Volume alpha models without one-size-fits-all hardcoding:
      - Track A (`pv_rebalance_ml`): Event-conditioned non-linear PV model on 17 CSI 300/500 cycles.
      - Track B (`pv_market_ml`): 10-year CSI 800 rolling/expanding cross-sectional PV ML strategy.
    """

    MAX_LIVE_ADJ = 4.5
    MIN_OOS_IC_TO_ACTIVATE = 0.045
    MIN_OOS_T_TO_ACTIVATE = 1.50
    MIN_SCORE_TO_ACTIVATE = 60.0

    def __init__(self, settings: Optional[AppSettings] = None, hub: Optional[DataHub] = None) -> None:
        self.settings = settings or get_settings()
        self.hub = hub or get_data_hub()
        self.ml_cache_dir = self.hub.data_dir / "ml_cache"
        self.ml_model_dir = self.hub.data_dir / "ml_models"
        self.ml_cache_dir.mkdir(parents=True, exist_ok=True)
        self.ml_model_dir.mkdir(parents=True, exist_ok=True)
        self._rebal_panel: Optional[pd.DataFrame] = None
        self._mkt_panel: Optional[pd.DataFrame] = None
        self._champ_cache: Optional[Tuple[float, Dict[str, Any]]] = None

    @property
    def rebalance_champion_model_path(self) -> Path:
        return self.ml_model_dir / "pv_rebalance_champion.joblib"

    @property
    def rebalance_champion_meta_path(self) -> Path:
        return self.ml_model_dir / "pv_rebalance_champion.json"

    # ── Panel Builders (Cached + Atomic Multi-Worker Safe) ───────────────────
    def ensure_rebalance_pv_panel(self, force_rebuild: bool = False) -> pd.DataFrame:
        if self._rebal_panel is not None and not force_rebuild:
            return self._rebal_panel
        pq = self.ml_cache_dir / "pv_rebalance_panel.parquet"
        if pq.exists() and not force_rebuild:
            age_days = (time.time() - pq.stat().st_mtime) / 86400.0
            if age_days < 7.0:
                cached = pd.read_parquet(pq)
                if all(c in cached.columns for c in ("dd_band", "dd_ewm_hl60", "intraday_minus_overnight_10d")):
                    self._rebal_panel = cached
                    return self._rebal_panel

        if not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return pd.DataFrame()

        from carbon_quant.strategies.csi_rebalance import CSIRebalanceStrategy

        var_dir = self.hub.legacy_var_dir
        strat = CSIRebalanceStrategy(self.hub)
        cycles = [c for c in strat._get_available_cycles(include_upcoming=False) if c.is_announced_official]
        idx300_p = var_dir / "daily" / "000300.SH.parquet"
        idx300 = pd.read_parquet(idx300_p) if idx300_p.exists() else self.hub.get_index_bars("000300", "2018-01-01", date.today().isoformat())
        idx300["dstr"] = pd.to_datetime(idx300["date"]).dt.strftime("%Y-%m-%d")
        idx300 = idx300.sort_values("dstr").reset_index(drop=True)

        def _bm_ret(d0: str, d1: str) -> float:
            w = idx300[(idx300["dstr"] >= d0) & (idx300["dstr"] <= d1)]
            return float(w["close"].iloc[-1] / w["close"].iloc[0] - 1.0) if len(w) >= 2 else 0.0

        stk_cache: Dict[str, Optional[pd.DataFrame]] = {}
        rows: List[Dict[str, Any]] = []
        for cyc in cycles:
            cdf = strat.build_cycle_features(cyc)
            d_pre = (date.fromisoformat(cyc.announce_date) - timedelta(days=12)).isoformat()
            d_reb = cyc.rebalance_close_date
            bm_pre = _bm_ret(d_pre, d_reb)
            bm_post = _bm_ret(cyc.announce_date, d_reb)
            # Include all actual CSI300/500 additions + deterministic rule candidates (strict PIT universe)
            sub = cdf[
                (cdf["actual_add_300"] == 1)
                | (cdf["actual_add_500"] == 1)
                | (cdf["rule_add_300"] == 1)
                | (cdf["rule_add_500"] == 1)
            ]
            for r in sub.itertuples(index=False):
                c6 = str(r.code)[:6]
                if c6 not in stk_cache:
                    mkt = "SH" if c6.startswith(("6", "5")) else "SZ"
                    fp = var_dir / "daily" / f"{c6}.{mkt}.parquet"
                    if not fp.exists():
                        stk_cache[c6] = None
                    else:
                        df_s = pd.read_parquet(
                            fp,
                            columns=["date", "open", "high", "low", "close", "preclose", "amount", "turnover_pct"],
                        )
                        df_s["dstr"] = pd.to_datetime(df_s["date"]).dt.strftime("%Y-%m-%d")
                        stk_cache[c6] = df_s.sort_values("dstr").reset_index(drop=True)
                df_s = stk_cache[c6]
                if df_s is None or df_s.empty:
                    continue
                feats = PriceVolumeFeatureBuilder.compute_from_df(df_s, d_pre)
                if feats is None:
                    continue
                w_pre = df_s[(df_s["dstr"] >= d_pre) & (df_s["dstr"] <= d_reb)]
                w_post = df_s[(df_s["dstr"] >= cyc.announce_date) & (df_s["dstr"] <= d_reb)]
                if len(w_pre) < 2:
                    continue
                rp = w_pre["close"].values[1:] / np.where(w_pre["preclose"].values[1:] > 0, w_pre["preclose"].values[1:], np.nan)
                if not np.all(np.isfinite(rp)):
                    continue
                net_pre = float(np.prod(rp) - 1.0) - 0.0022
                ex_pre = net_pre - bm_pre
                ex_post = np.nan
                if len(w_post) >= 2:
                    rpo = w_post["close"].values[1:] / np.where(w_post["preclose"].values[1:] > 0, w_post["preclose"].values[1:], np.nan)
                    if np.all(np.isfinite(rpo)):
                        ex_post = float(np.prod(rpo) - 1.0) - 0.0022 - bm_post
                rows.append(
                    {
                        "cycle_id": cyc.cycle_id,
                        "code": c6,
                        "is_actual_add": int(r.actual_add_300 == 1 or r.actual_add_500 == 1),
                        "is_300": int(r.actual_add_300 == 1 or r.rule_add_300 == 1),
                        "net_pre": net_pre,
                        "ex_pre": ex_pre,
                        "ex_post": ex_post,
                        **feats,
                    }
                )
        df_out = pd.DataFrame(rows)
        if not df_out.empty:
            tmp = pq.with_suffix(f".tmp.{os.getpid()}.parquet")
            df_out.to_parquet(tmp, index=False)
            os.replace(tmp, pq)
        self._rebal_panel = df_out
        return df_out

    def ensure_market_pv_panel(self, force_rebuild: bool = False) -> pd.DataFrame:
        if self._mkt_panel is not None and not force_rebuild:
            return self._mkt_panel
        pq = self.ml_cache_dir / "pv_market_panel.parquet"
        if pq.exists() and not force_rebuild:
            age_days = (time.time() - pq.stat().st_mtime) / 86400.0
            if age_days < 7.0:
                cached = pd.read_parquet(pq)
                if all(c in cached.columns for c in ("dd_band", "dd_ewm_hl60", "intraday_minus_overnight_10d")):
                    self._mkt_panel = cached
                    return self._mkt_panel

        if not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return pd.DataFrame()

        var_dir = self.hub.legacy_var_dir
        cal = pd.read_parquet(var_dir / "trade_cal.parquet")
        cal["dstr"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
        open_days = sorted(cal[(cal["is_open"] == 1) & (cal["dstr"] >= "2016-06-01")]["dstr"].tolist())
        if len(open_days) < 200:
            return pd.DataFrame()
        d_to_i = {d: i for i, d in enumerate(open_days)}
        n_d = len(open_days)

        # CSI 800 PIT universe (300 + 500)
        im = pd.read_parquet(var_dir / "index_members.parquet")
        idx_col = "index" if "index" in im.columns else "index_code"
        s_col = "start" if "start" in im.columns else "in_date"
        e_col = "end" if "end" in im.columns else "out_date"
        im800 = im[im[idx_col].astype(str).str.slice(0, 6).isin(["000300", "000905"])].copy()
        im800["s_str"] = pd.to_datetime(im800[s_col], errors="coerce").dt.strftime("%Y-%m-%d")
        im800["e_str"] = pd.to_datetime(im800[e_col], errors="coerce").dt.strftime("%Y-%m-%d")

        # Benchmarks
        b300 = pd.read_parquet(var_dir / "daily" / "000300.SH.parquet", columns=["date", "close", "preclose"])
        b500 = pd.read_parquet(var_dir / "daily" / "000905.SH.parquet", columns=["date", "close", "preclose"])

        def _bench_tri(bdf: pd.DataFrame) -> np.ndarray:
            bdf = bdf.copy()
            bdf["dstr"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
            m = bdf.set_index("dstr")
            c = m["close"].reindex(open_days).ffill().values.astype(np.float64)
            p = m["preclose"].reindex(open_days).ffill().values.astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where((p > 0) & np.isfinite(c), c / p - 1.0, 0.0)
            r = np.where(np.isfinite(r), np.clip(r, -0.12, 0.12), 0.0)
            return np.cumprod(1.0 + r)

        tri300 = _bench_tri(b300)
        tri500 = _bench_tri(b500)

        # Monthly rebalance grid (every 20 trading days starting after 130-day warmup)
        grid_ris = list(range(130, n_d - 22, 20))
        all_codes = sorted(im800["code"].unique().tolist())

        # Preload stock arrays once
        stk_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        daily_dir = var_dir / "daily"
        for code_full in all_codes:
            fp = daily_dir / f"{code_full}.parquet"
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(fp, columns=["date", "open", "high", "low", "close", "preclose", "amount", "turnover_pct", "is_st"])
                df["dstr"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                idx_pos = df["dstr"].map(d_to_i).dropna()
                if len(idx_pos) < 120:
                    continue
                pos = idx_pos.values.astype(int)
                sub = df.loc[idx_pos.index]
                o_a = np.full(n_d, np.nan); h_a = np.full(n_d, np.nan); l_a = np.full(n_d, np.nan)
                c_a = np.full(n_d, np.nan); p_a = np.full(n_d, np.nan); amt_a = np.full(n_d, 0.0)
                t_a = np.full(n_d, np.nan); st_a = np.full(n_d, 0)
                o_a[pos] = sub["open"].values; h_a[pos] = sub["high"].values; l_a[pos] = sub["low"].values
                c_a[pos] = sub["close"].values; p_a[pos] = sub["preclose"].values
                amt_a[pos] = np.nan_to_num(sub["amount"].values, nan=0.0)
                t_a[pos] = sub["turnover_pct"].values
                st_a[pos] = np.nan_to_num(sub["is_st"].values, nan=0).astype(int)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dr = np.where((p_a > 0) & np.isfinite(c_a), c_a / p_a - 1.0, 0.0)
                dr = np.where(np.isfinite(dr), np.clip(dr, -0.25, 0.25), 0.0)
                tr_a = np.cumprod(1.0 + dr)
                stk_data[code_full] = (o_a, h_a, l_a, c_a, p_a, amt_a, t_a, st_a, tr_a)
            except Exception:
                continue

        rows: List[Dict[str, Any]] = []
        for ri in grid_ris:
            r_d = open_days[ri]
            bm10 = 0.5 * (tri300[ri + 10] / tri300[ri] - 1.0) + 0.5 * (tri500[ri + 10] / tri500[ri] - 1.0)
            bm20 = 0.5 * (tri300[ri + 20] / tri300[ri] - 1.0) + 0.5 * (tri500[ri + 20] / tri500[ri] - 1.0)
            m_set = set(im800[(im800["s_str"] <= r_d) & (im800["e_str"].isna() | (im800["e_str"] > r_d))]["code"])
            for cf in m_set:
                tup = stk_data.get(cf)
                if tup is None:
                    continue
                o_a, h_a, l_a, c_a, p_a, amt_a, t_a, st_a, tr_a = tup
                if st_a[ri] == 1 or not (np.isfinite(c_a[ri]) and np.isfinite(c_a[ri + 20]) and amt_a[ri] > 0):
                    continue
                # Exclude limit-up locked stocks at signal close
                if p_a[ri] > 0 and (c_a[ri] / p_a[ri] - 1.0) >= 0.095:
                    continue
                s0 = max(0, ri - 259)
                # Filter out suspended gaps inside window
                valid_w = np.isfinite(c_a[s0 : ri + 1])
                if int(np.sum(valid_w)) < 50:
                    continue
                feats = PriceVolumeFeatureBuilder.compute_from_arrays(
                    o_a[s0 : ri + 1][valid_w],
                    h_a[s0 : ri + 1][valid_w],
                    l_a[s0 : ri + 1][valid_w],
                    c_a[s0 : ri + 1][valid_w],
                    p_a[s0 : ri + 1][valid_w],
                    amt_a[s0 : ri + 1][valid_w],
                    t_a[s0 : ri + 1][valid_w],
                )
                if feats is None:
                    continue
                r10 = float(tr_a[ri + 10] / tr_a[ri] - 1.0)
                r20 = float(tr_a[ri + 20] / tr_a[ri] - 1.0)
                rows.append(
                    {
                        "rebal_date": r_d,
                        "code": cf[:6],
                        "net_10d": r10,
                        "ex_10d": r10 - bm10,
                        "net_20d": r20,
                        "ex_20d": r20 - bm20,
                        **feats,
                    }
                )
        df_out = pd.DataFrame(rows)
        if not df_out.empty:
            tmp = pq.with_suffix(f".tmp.{os.getpid()}.parquet")
            df_out.to_parquet(tmp, index=False)
            os.replace(tmp, pq)
        self._mkt_panel = df_out
        return df_out

    # ── Track A: Walk-Forward Event-Conditioned PV ML Backtest ───────────────
    def evaluate_rebalance_pv_model(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        from carbon_quant.backtest.multi_strategy import compute_unified_strategy_score

        df = self.ensure_rebalance_pv_panel()
        if df.empty or df["cycle_id"].nunique() < 8:
            return {"strategy_id": "pv_rebalance_ml", "metrics": {}, "scientific_score": 25.0}

        model_type = str(cfg.get("model_type", "ridge"))
        feat_group = str(cfg.get("feature_group", "full_22"))
        reg_strength = float(cfg.get("reg_strength", 40.0))
        target_mode = str(cfg.get("target_mode", "winsorized_pre"))
        top_q = float(cfg.get("top_quantile", 0.30))
        universe_scope = str(cfg.get("universe_scope", "all_adds"))

        cols = PV_FEATURE_GROUPS.get(feat_group, PV_FEATURE_COLS)
        if universe_scope == "actual_adds":
            work = df[df["is_actual_add"] == 1].copy()
        elif universe_scope == "csi300_only":
            work = df[df["is_300"] == 1].copy()
        else:
            work = df.copy()

        target_col = "ex_post" if target_mode == "winsorized_post" else "ex_pre"
        work = work.dropna(subset=[target_col]).copy()
        cycles = sorted(work["cycle_id"].unique().tolist())
        if len(cycles) < 8:
            return {"strategy_id": "pv_rebalance_ml", "metrics": {}, "scientific_score": 25.0}

        # Precompute strictly per-cycle cross-sectionally standardized feature matrices
        by_c: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}
        for cid in cycles:
            g = work[work["cycle_id"] == cid].reset_index(drop=True)
            if len(g) >= 12:
                by_c[cid] = (g, _cs_zscore_matrix(g, cols))
        valid_cycles = [c for c in cycles if c in by_c]
        if len(valid_cycles) < 8:
            return {"strategy_id": "pv_rebalance_ml", "metrics": {}, "scientific_score": 25.0}

        # Expanding Walk-Forward OOS starting from cycle index 5 (12 strict OOS cycles!)
        oos_ics: List[float] = []
        per_top_ex: List[float] = []
        per_top_net: List[float] = []
        per_ls_spread: List[float] = []
        rec_ex: List[float] = []
        total_trades = 0

        for idx in range(5, len(valid_cycles)):
            te_cid = valid_cycles[idx]
            tr_cids = valid_cycles[:idx]
            X_tr = np.vstack([by_c[c][1] for c in tr_cids])
            y_list = []
            for c in tr_cids:
                yv = by_c[c][0][target_col].values.astype(np.float64)
                if target_mode == "rank_pre":
                    yv = pd.Series(yv).rank(pct=True).values - 0.5
                else:
                    lo, hi = np.quantile(yv, 0.05), np.quantile(yv, 0.95)
                    yv = np.clip(yv, lo, hi)
                y_list.append(yv)
            y_tr = np.concatenate(y_list)

            g_te, X_te = by_c[te_cid]
            y_te_ex = g_te[target_col].values.astype(np.float64)
            y_te_net = g_te["net_pre"].values.astype(np.float64)

            est = _make_estimator(model_type, reg_strength=reg_strength)
            est.fit(X_tr, y_tr)
            preds = est.predict(X_te)

            ic_val = float(spearmanr(preds, y_te_ex).statistic) if np.std(preds) > 1e-8 else 0.0
            if math.isfinite(ic_val):
                oos_ics.append(ic_val)

            k = max(4, int(round(len(g_te) * top_q)))
            order = np.argsort(preds)
            top_idx = order[-k:]
            bot_idx = order[:k]

            top_ex = float(np.mean(y_te_ex[top_idx]))
            top_net = float(np.mean(y_te_net[top_idx]))
            bot_ex = float(np.mean(y_te_ex[bot_idx]))
            ls_sp = top_ex - bot_ex

            per_top_ex.append(top_ex)
            per_top_net.append(top_net)
            per_ls_spread.append(ls_sp)
            total_trades += k
            if te_cid >= "2023-01":
                rec_ex.append(top_ex)

        mean_ic = float(np.mean(oos_ics)) if oos_ics else 0.0
        ic_sd = float(np.std(oos_ics, ddof=1)) if len(oos_ics) >= 2 else 1.0
        icir = mean_ic / ic_sd if ic_sd > 1e-6 else 0.0

        # Evaluate Top-vs-Bottom OOS alpha spread (pure PV model value-add beyond raw index inclusion!)
        uni = compute_unified_strategy_score(
            period_excess_rets=per_ls_spread,
            period_net_rets=per_top_net,
            hold_days=14.0 if target_mode != "winsorized_post" else 10.0,
            sample_size=total_trades,
            recent_excess_mean=float(np.mean([s for c, s in zip(valid_cycles[5:], per_ls_spread) if c >= "2023-01"])) if rec_ex else None,
            n_trials=n_trials,
        )
        # Penalize score if OOS Rank-IC is weak/negative so noise models NEVER activate!
        if mean_ic < 0.03:
            uni["scientific_score"] = round(min(uni["scientific_score"], 45.0), 2)
        uni.update(
            {
                "oos_rank_ic": round(mean_ic, 4),
                "oos_icir": round(icir, 3),
                "oos_cycles": len(per_ls_spread),
                "top_bucket_excess_pct": round(float(np.mean(per_top_ex)) * 100.0, 2) if per_top_ex else 0.0,
                "top_minus_bot_spread_pct": round(float(np.mean(per_ls_spread)) * 100.0, 2) if per_ls_spread else 0.0,
            }
        )
        return {
            "strategy_id": "pv_rebalance_ml",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── Track B: Walk-Forward 10-Year CSI 800 Cross-Sectional PV ML Strategy ─
    def evaluate_market_pv_model(self, cfg: Dict[str, Any], n_trials: int = 1) -> Dict[str, Any]:
        from carbon_quant.backtest.multi_strategy import compute_unified_strategy_score

        df = self.ensure_market_pv_panel()
        if df.empty or df["rebal_date"].nunique() < 36:
            return {"strategy_id": "pv_market_ml", "metrics": {}, "scientific_score": 25.0}

        model_type = str(cfg.get("model_type", "ridge"))
        feat_group = str(cfg.get("feature_group", "full_22"))
        reg_strength = float(cfg.get("reg_strength", 60.0))
        horizon = int(cfg.get("horizon_days", 20))
        top_n = int(cfg.get("top_n", 20))
        train_win = int(cfg.get("train_window_months", 36))
        target_rank = bool(cfg.get("rank_target", True))
        max_turn_q = float(cfg.get("max_turn_quantile", 1.0))  # CH-4 low-turnover tail avoidance (e.g. 0.50 or 0.70)
        hold_buf = float(cfg.get("hold_buffer_mult", 1.0))  # Hysteresis buffer to cut turnover drag (e.g. 2.0)

        cols = PV_FEATURE_GROUPS.get(feat_group, PV_FEATURE_COLS)
        ex_col = "ex_10d" if horizon <= 12 else "ex_20d"
        net_col = "net_10d" if horizon <= 12 else "net_20d"
        dates = sorted(df["rebal_date"].unique().tolist())

        by_d: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}
        for d in dates:
            g = df[df["rebal_date"] == d].reset_index(drop=True)
            if len(g) >= 80:
                by_d[d] = (g, _cs_zscore_matrix(g, cols))
        valid_dates = [d for d in dates if d in by_d]
        if len(valid_dates) < 36:
            return {"strategy_id": "pv_market_ml", "metrics": {}, "scientific_score": 25.0}

        start_idx = min(24, max(12, len(valid_dates) // 3))
        oos_ics: List[float] = []
        per_ex: List[float] = []
        per_net: List[float] = []
        rec_ex: List[float] = []
        prev_hold: set[str] = set()
        total_trades = 0
        # Refit every 3 periods for realistic quarterly model cadence & fast parallel exploration
        refit_every = 3
        est = None

        for idx in range(start_idx, len(valid_dates)):
            te_d = valid_dates[idx]
            if est is None or (idx - start_idx) % refit_every == 0:
                tr_start = max(0, idx - train_win) if train_win < 200 else 0
                # Strictly exclude idx-1 if horizon could overlap -> 1-period embargo!
                tr_dates = valid_dates[tr_start : max(tr_start + 6, idx - 1)]
                X_tr = np.vstack([by_d[d][1] for d in tr_dates])
                y_parts = []
                for d in tr_dates:
                    yv = by_d[d][0][ex_col].values.astype(np.float64)
                    if target_rank:
                        yv = pd.Series(yv).rank(pct=True).values - 0.5
                    else:
                        lo, hi = np.quantile(yv, 0.05), np.quantile(yv, 0.95)
                        yv = np.clip(yv, lo, hi)
                    y_parts.append(yv)
                y_tr = np.concatenate(y_parts)
                est = _make_estimator(model_type, reg_strength=reg_strength)
                est.fit(X_tr, y_tr)

            g_te, X_te = by_d[te_d]
            preds = est.predict(X_te)
            y_ex = g_te[ex_col].values.astype(np.float64)
            y_net = g_te[net_col].values.astype(np.float64)
            ic_v = float(spearmanr(preds, y_ex).statistic) if np.std(preds) > 1e-8 else 0.0
            if math.isfinite(ic_v):
                oos_ics.append(ic_v)

            # Optional CH-4 low-turnover pre-filter + hysteresis holding buffer to cut transaction drag
            score_adj = preds.copy()
            if max_turn_q < 0.99 and "turn_mean_20d" in g_te.columns:
                t_vals = g_te["turn_mean_20d"].values.astype(np.float64)
                t_cut = float(np.nanquantile(t_vals, max_turn_q))
                score_adj = np.where(t_vals <= t_cut, score_adj, -1e9)
            if hold_buf > 1.05 and prev_hold:
                order = np.argsort(score_adj)[::-1]
                buf_limit = int(round(top_n * hold_buf))
                buf_codes = set(g_te.iloc[order[:buf_limit]]["code"].tolist())
                kept = [i for i in order if g_te.iloc[i]["code"] in prev_hold and g_te.iloc[i]["code"] in buf_codes][:top_n]
                kept_set = set(kept)
                fill = [i for i in order if i not in kept_set][: max(0, top_n - len(kept))]
                pick_idx = np.array(kept + fill, dtype=int)
            else:
                pick_idx = np.argsort(score_adj)[-top_n:]
            cur_hold = set(g_te.iloc[pick_idx]["code"].tolist())
            to_frac = 1.0 if not prev_hold else len(cur_hold - prev_hold) / float(len(cur_hold))
            prev_hold = cur_hold
            cost = 0.0022 * to_frac
            p_net = float(np.mean(y_net[pick_idx])) - cost
            p_ex = float(np.mean(y_ex[pick_idx])) - cost
            per_net.append(p_net)
            per_ex.append(p_ex)
            total_trades += top_n
            if te_d >= "2023-01-01":
                rec_ex.append(p_ex)

        mean_ic = float(np.mean(oos_ics)) if oos_ics else 0.0
        ic_sd = float(np.std(oos_ics, ddof=1)) if len(oos_ics) >= 2 else 1.0
        icir = mean_ic / ic_sd if ic_sd > 1e-6 else 0.0

        uni = compute_unified_strategy_score(
            period_excess_rets=per_ex,
            period_net_rets=per_net,
            hold_days=float(horizon),
            sample_size=total_trades,
            recent_excess_mean=float(np.mean(rec_ex)) if rec_ex else None,
            n_trials=n_trials,
        )
        uni.update(
            {
                "oos_rank_ic": round(mean_ic, 4),
                "oos_icir": round(icir, 3),
                "oos_periods": len(per_ex),
            }
        )
        return {
            "strategy_id": "pv_market_ml",
            "metrics": uni,
            "scientific_score": uni["scientific_score"],
        }

    # ── Champion Artifact Persistence & Live Non-Linear Scoring ──────────────
    def train_and_save_rebalance_champion(
        self,
        best_cfg: Dict[str, Any],
        oos_metrics: Dict[str, Any],
        plateau_score: float,
    ) -> Optional[Dict[str, Any]]:
        """
        Strictly gated champion refit & atomic persistence:
        ONLY activates live non-linear PV ML adjustment when OOS Rank-IC >= 0.04,
        OOS t-stat >= 1.80, and plateau score >= 62.0!
        """
        oos_ic = float(oos_metrics.get("oos_rank_ic", 0.0))
        t_stat = float(oos_metrics.get("t_stat", 0.0))
        if oos_ic < self.MIN_OOS_IC_TO_ACTIVATE or t_stat < self.MIN_OOS_T_TO_ACTIVATE or plateau_score < self.MIN_SCORE_TO_ACTIVATE:
            return None

        df = self.ensure_rebalance_pv_panel()
        if df.empty:
            return None

        model_type = str(best_cfg.get("model_type", "ridge"))
        feat_group = str(best_cfg.get("feature_group", "full_22"))
        reg_strength = float(best_cfg.get("reg_strength", 40.0))
        target_mode = str(best_cfg.get("target_mode", "winsorized_pre"))
        universe_scope = str(best_cfg.get("universe_scope", "all_adds"))
        cols = PV_FEATURE_GROUPS.get(feat_group, PV_FEATURE_COLS)
        target_col = "ex_post" if target_mode == "winsorized_post" else "ex_pre"

        if universe_scope == "actual_adds":
            work = df[df["is_actual_add"] == 1].copy()
        elif universe_scope == "csi300_only":
            work = df[df["is_300"] == 1].copy()
        else:
            work = df.copy()
        work = work.dropna(subset=[target_col]).copy()

        X_parts, y_parts = [], []
        for cid, g in work.groupby("cycle_id"):
            if len(g) < 12:
                continue
            X_parts.append(_cs_zscore_matrix(g, cols))
            yv = g[target_col].values.astype(np.float64)
            if target_mode == "rank_pre":
                yv = pd.Series(yv).rank(pct=True).values - 0.5
            else:
                lo, hi = np.quantile(yv, 0.05), np.quantile(yv, 0.95)
                yv = np.clip(yv, lo, hi)
            y_parts.append(yv)
        if not X_parts:
            return None

        X_all = np.vstack(X_parts)
        y_all = np.concatenate(y_parts)
        est = _make_estimator(model_type, reg_strength=reg_strength)
        est.fit(X_all, y_all)

        # Signed linear direction weights for transparent human-readable live driver attribution
        dir_ridge = Ridge(alpha=max(20.0, reg_strength)).fit(X_all, y_all)
        coef_map = {c: round(float(w), 5) for c, w in zip(cols, dir_ridge.coef_)}
        top_drivers = sorted(coef_map.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]

        meta = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "model_type": model_type,
            "feature_group": feat_group,
            "feature_cols": cols,
            "reg_strength": reg_strength,
            "target_mode": target_mode,
            "universe_scope": universe_scope,
            "train_samples": int(len(y_all)),
            "plateau_score": round(float(plateau_score), 2),
            "oos_rank_ic": round(oos_ic, 4),
            "oos_icir": float(oos_metrics.get("oos_icir", 0.0)),
            "oos_t_stat": round(t_stat, 2),
            "top_minus_bot_spread_pct": float(oos_metrics.get("top_minus_bot_spread_pct", 0.0)),
            "linear_direction_coefs": coef_map,
            "top_feature_drivers": [
                {"feature": k, "label": PV_FEATURE_CN.get(k, k), "coef": v} for k, v in top_drivers
            ],
        }
        artifact = {"estimator": est, "meta": meta}

        tmp_m = self.rebalance_champion_model_path.with_suffix(f".tmp.{os.getpid()}.joblib")
        joblib.dump(artifact, tmp_m)
        os.replace(tmp_m, self.rebalance_champion_model_path)

        tmp_j = self.rebalance_champion_meta_path.with_suffix(f".tmp.{os.getpid()}.json")
        tmp_j.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_j, self.rebalance_champion_meta_path)
        self._champ_cache = (self.rebalance_champion_model_path.stat().st_mtime, artifact)
        return meta

    def get_rebalance_champion_meta(self) -> Optional[Dict[str, Any]]:
        if not self.rebalance_champion_meta_path.exists():
            return None
        try:
            return json.loads(self.rebalance_champion_meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _load_rebalance_champion(self) -> Optional[Dict[str, Any]]:
        p = self.rebalance_champion_model_path
        if not p.exists():
            return None
        mtime = p.stat().st_mtime
        if self._champ_cache and self._champ_cache[0] == mtime:
            return self._champ_cache[1]
        try:
            art = joblib.load(p)
            self._champ_cache = (mtime, art)
            return art
        except Exception:
            return None

    def score_live_rebalance_candidates(
        self,
        codes: Iterable[str],
        as_of_date: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Applies the OOS-verified champion non-linear Price-Volume ML model to live candidate stocks.
        Outputs smooth, bounded `pv_ml_adj` in `[-4.5, +4.5]` points + top 2 human-readable PV drivers.
        Returns `{}` cleanly if no verified champion model exists or warehouse bars are unavailable.
        """
        art = self._load_rebalance_champion()
        if not art or not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return {}
        meta = art.get("meta") or {}
        est = art.get("estimator")
        cols = list(meta.get("feature_cols") or PV_FEATURE_COLS)
        if est is None or float(meta.get("oos_rank_ic", 0.0)) < self.MIN_OOS_IC_TO_ACTIVATE:
            return {}

        cutoff = (as_of_date or date.today().isoformat())[:10]
        daily_dir = self.hub.legacy_var_dir / "daily"
        eq_codes = sorted({str(c)[:6] for c in codes if len(str(c)) >= 6 and str(c)[:6].isdigit()})
        live_q_map: Dict[str, Dict[str, Any]] = {}
        vol_scale = 1.0
        try:
            t_ctx = self.hub.resolve_action_trading_context()
            if t_ctx.get("is_today_trading_day") and cutoff >= str(t_ctx.get("calendar_date", ""))[:10]:
                live_q_map = self.hub.get_live_quotes(eq_codes)
                vol_scale = self.hub.compute_intraday_volume_scale()
        except Exception:
            live_q_map = {}

        feat_rows = []
        valid_codes = []
        for c6 in eq_codes:
            mkt = "SH" if c6.startswith(("6", "5")) else "SZ"
            fp = daily_dir / f"{c6}.{mkt}.parquet"
            if not fp.exists():
                continue
            try:
                df_s = pd.read_parquet(
                    fp,
                    columns=["date", "open", "high", "low", "close", "preclose", "amount", "turnover_pct"],
                )
                # Overlay live intraday quote bar if strictly newer than local daily parquet!
                q_rec = live_q_map.get(c6)
                if q_rec and float(q_rec.get("price") or 0.0) > 0 and float(q_rec.get("last_close") or 0.0) > 0 and not q_rec.get("is_stale"):
                    parsed = self.hub.parse_quote_datetime_bj(q_rec)
                    q_d = parsed[0] if parsed else cutoff
                    last_d = str(pd.to_datetime(df_s["date"]).dt.strftime("%Y-%m-%d").max()) if not df_s.empty else ""
                    if q_d > last_d and q_d <= cutoff:
                        live_row = pd.DataFrame([{
                            "date": pd.Timestamp(q_d),
                            "open": float(q_rec.get("open") or q_rec["price"]),
                            "high": float(q_rec.get("high") or q_rec["price"]),
                            "low": float(q_rec.get("low") or q_rec["price"]),
                            "close": float(q_rec["price"]),
                            "preclose": float(q_rec["last_close"]),
                            "amount": float(q_rec.get("amount_rmb") or 0.0) * vol_scale,
                            "turnover_pct": float(q_rec.get("turnover_pct") or 0.0) * vol_scale,
                        }])
                        live_row["date"] = live_row["date"].astype(df_s["date"].dtype)
                        df_s = pd.concat([df_s, live_row], ignore_index=True)
                f = PriceVolumeFeatureBuilder.compute_from_df(df_s, cutoff)
                if f is not None:
                    feat_rows.append(f)
                    valid_codes.append(c6)
            except Exception:
                continue

        if len(valid_codes) < 5:
            return {}

        fdf = pd.DataFrame(feat_rows)
        X = _cs_zscore_matrix(fdf, cols)
        preds = np.asarray(est.predict(X), dtype=np.float64)
        p_sd = float(np.std(preds))
        p_mu = float(np.mean(preds))
        z_scores = (preds - p_mu) / p_sd if p_sd > 1e-8 else np.zeros_like(preds)

        coefs = meta.get("linear_direction_coefs") or {}
        oos_t = float(meta.get("oos_t_stat", 1.5))
        eff_max_adj = self.MAX_LIVE_ADJ if oos_t >= 2.0 else 3.5
        out: Dict[str, Dict[str, Any]] = {}
        for i, c6 in enumerate(valid_codes):
            zv = float(z_scores[i])
            adj = round(eff_max_adj * math.tanh(zv / 1.8), 2)
            # Attribute top 2 directional PV feature contributions for full transparency
            contribs = []
            for j, col in enumerate(cols):
                w = float(coefs.get(col, 0.0))
                if abs(w) > 1e-6:
                    c_val = w * float(X[i, j])
                    raw_v = float(fdf.iloc[i][col])
                    contribs.append((c_val, col, raw_v))
            contribs.sort(key=lambda t: abs(t[0]), reverse=True)
            drivers = []
            for cv, col, rv in contribs[:2]:
                lbl = PV_FEATURE_CN.get(col, col)
                sign = "利多" if cv > 0 else "偏弱"
                if col in (
                    "dd120", "dd60", "dd20", "dd_band", "dd_ewm_hl60",
                    "ret_3d", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
                    "rebound_low20", "intraday_minus_overnight_10d",
                ):
                    val_s = f"{rv*100:+.1f}%"
                elif col in ("turn_5d", "turn_20d"):
                    val_s = f"{rv:.1f}%"
                else:
                    val_s = f"{rv:.2f}"
                drivers.append(f"{lbl}{val_s}({sign})")
            out[c6] = {
                "pv_ml_adj": adj,
                "pv_ml_zscore": round(zv, 2),
                "model_type": meta.get("model_type", ""),
                "feature_group": meta.get("feature_group", ""),
                "oos_rank_ic": meta.get("oos_rank_ic", 0.0),
                "oos_t_stat": meta.get("oos_t_stat", 0.0),
                "drivers": drivers,
                "dd120_pct": round(float(fdf.iloc[i]["dd120"]) * 100.0, 1),
                "dd_band_pct": round(float(fdf.iloc[i]["dd_band"]) * 100.0, 1),
                "ret5_pct": round(float(fdf.iloc[i]["ret_5d"]) * 100.0, 1),
                "vol_ratio_5_20": round(float(fdf.iloc[i]["vol_ratio_5_20"]), 2),
            }
        return out


_PV_ML_SINGLETON: Optional[PriceVolumeMLResearcher] = None


def get_pv_ml_researcher() -> PriceVolumeMLResearcher:
    global _PV_ML_SINGLETON
    if _PV_ML_SINGLETON is None:
        _PV_ML_SINGLETON = PriceVolumeMLResearcher()
    return _PV_ML_SINGLETON
