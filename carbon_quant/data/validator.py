from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ValidationRecord:
    symbol: str
    trade_date: str
    check_type: str
    status: str  # 'VERIFIED' | 'RECONCILED' | 'SUSPICIOUS' | 'INCOMPLETE'
    primary_source: str
    secondary_sources: List[str]
    max_price_diff_pct: float
    max_vol_diff_pct: float
    reconciled_close: Optional[float]
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "trade_date": self.trade_date,
            "check_type": self.check_type,
            "status": self.status,
            "primary_source": self.primary_source,
            "secondary_sources": ",".join(self.secondary_sources),
            "max_price_diff_pct": round(float(self.max_price_diff_pct or 0.0), 4),
            "max_vol_diff_pct": round(float(self.max_vol_diff_pct or 0.0), 4),
            "reconciled_close": self.reconciled_close,
            "reason": self.reason,
            "details_json": json.dumps(self.details, ensure_ascii=False),
            "checked_at": self.checked_at,
        }


class DataCrossValidator:
    """
    Multi-source data hygiene and cross-verification engine.
    1. Detects internal bar anomalies (OHLC violations, negative/zero prices, missing bars,
       unadjusted >21.5% gaps on non-ChiNext/STAR or >31.5% gaps, zombie zero-volume quotes).
    2. Cross-checks suspicious or sampled records across independent sources
       (TDX daily pack, Tencent K-line, Baostock, Sina adjust factors) and reconciles
       via majority agreement or flags as SUSPICIOUS.
    """

    def __init__(self, price_tol_pct: float = 0.35, vol_tol_pct: float = 3.0) -> None:
        self.price_tol_pct = price_tol_pct
        self.vol_tol_pct = vol_tol_pct

    @staticmethod
    def scan_series_anomalies(df: pd.DataFrame, code: str = "") -> List[Dict[str, Any]]:
        """Fast single-source invariant check to identify dates requiring multi-source verification."""
        if df is None or df.empty:
            return [{"code": code, "date": "", "issue": "EMPTY_SERIES"}]
        issues: List[Dict[str, Any]] = []
        d = df.sort_values("date").reset_index(drop=True)
        is_20pct = str(code).startswith(("300", "301", "688", "689"))
        is_30pct = str(code).startswith(("43", "83", "87", "92"))
        max_daily_jump = 0.32 if is_30pct else (0.22 if is_20pct else 0.118)

        prev_c = None
        for row in d.to_dict("records"):
            dt = str(row.get("date", ""))[:10]
            o, h, l, c = (
                float(row.get("open") or 0.0),
                float(row.get("high") or 0.0),
                float(row.get("low") or 0.0),
                float(row.get("close") or 0.0),
            )
            vol = float(row.get("volume_shares") or 0.0)
            tradestatus = str(row.get("tradestatus", "1"))

            if c <= 0 or o <= 0 or h <= 0 or l <= 0 or not all(math.isfinite(x) for x in (o, h, l, c)):
                issues.append({"code": code, "date": dt, "issue": "NON_POSITIVE_OR_NAN_PRICE"})
                continue
            if l > min(o, c) * 1.001 or h < max(o, c) * 0.999 or l > h:
                issues.append({"code": code, "date": dt, "issue": "OHLC_ENVELOPE_VIOLATION"})
            if vol <= 0 and tradestatus == "1":
                issues.append({"code": code, "date": dt, "issue": "ZERO_VOLUME_UNFLAGGED_SUSPENSION"})
            if prev_c and prev_c > 0:
                ret = abs(c / prev_c - 1.0)
                if ret > max_daily_jump:
                    # Potential unadjusted ex-dividend/split gap or IPO day or bad tick
                    issues.append(
                        {
                            "code": code,
                            "date": dt,
                            "issue": f"EXTREME_DAILY_JUMP_{ret*100:.2f}PCT",
                            "ret": ret,
                        }
                    )
            prev_c = c
        return issues

    def reconcile_bar_across_sources(
        self,
        symbol: str,
        trade_date: str,
        source_bars: Dict[str, Dict[str, Any]],
        sina_factors: Optional[List[Dict[str, Any]]] = None,
    ) -> ValidationRecord:
        """
        Compare unadjusted daily bar across available sources (e.g. tdx_pack, tencent_kline, baostock).
        Reconciles via 2-of-3 consensus when possible, or flags SUSPICIOUS when all diverge.
        """
        valid_sources = {
            src: b
            for src, b in source_bars.items()
            if b and b.get("close") is not None and float(b.get("close") or 0) > 0
        }
        src_names = list(valid_sources.keys())
        primary = src_names[0] if src_names else "none"

        if len(valid_sources) == 0:
            return ValidationRecord(
                symbol=symbol,
                trade_date=trade_date,
                check_type="MULTI_SOURCE_BAR",
                status="INCOMPLETE",
                primary_source="none",
                secondary_sources=[],
                max_price_diff_pct=100.0,
                max_vol_diff_pct=100.0,
                reconciled_close=None,
                reason="所有数据源在该交易日均无有效收盘价（停牌/未上市/缺失）",
                details={"raw": source_bars},
            )

        if len(valid_sources) == 1:
            only_c = float(valid_sources[primary]["close"])
            return ValidationRecord(
                symbol=symbol,
                trade_date=trade_date,
                check_type="MULTI_SOURCE_BAR",
                status="INCOMPLETE",
                primary_source=primary,
                secondary_sources=[],
                max_price_diff_pct=0.0,
                max_vol_diff_pct=0.0,
                reconciled_close=only_c,
                reason=f"仅单一数据源 ({primary}) 返回有效数据，缺乏独立交叉印证源",
                details={"sources": valid_sources},
            )

        closes = np.array([float(valid_sources[s]["close"]) for s in src_names], dtype=float)
        vols = np.array([float(valid_sources[s].get("volume_shares") or 0.0) for s in src_names], dtype=float)

        med_close = float(np.median(closes))
        max_px_diff_pct = float(np.max(np.abs(closes - med_close)) / med_close * 100.0) if med_close > 0 else 0.0

        pos_vols = vols[vols > 0]
        if len(pos_vols) >= 2:
            med_vol = float(np.median(pos_vols))
            # Allow 200 shares absolute tolerance for lot rounding on low-volume stocks
            max_vol_diff_pct = float(
                np.max(np.maximum(0.0, np.abs(pos_vols - med_vol) - 200.0)) / max(med_vol, 1.0) * 100.0
            )
        else:
            max_vol_diff_pct = 0.0

        # Check if an extreme jump date corresponds to an official Sina corporate action / ex-div date
        has_corp_action = False
        if sina_factors:
            has_corp_action = any(str(f.get("date", ""))[:10] == trade_date[:10] for f in sina_factors)

        details = {
            "per_source_close": {s: round(float(valid_sources[s]["close"]), 4) for s in src_names},
            "per_source_vol_shares": {s: float(valid_sources[s].get("volume_shares") or 0.0) for s in src_names},
            "corporate_action_on_date": has_corp_action,
        }

        if max_px_diff_pct <= self.price_tol_pct and max_vol_diff_pct <= self.vol_tol_pct:
            return ValidationRecord(
                symbol=symbol,
                trade_date=trade_date,
                check_type="MULTI_SOURCE_BAR",
                status="VERIFIED",
                primary_source=primary,
                secondary_sources=src_names[1:],
                max_price_diff_pct=max_px_diff_pct,
                max_vol_diff_pct=max_vol_diff_pct,
                reconciled_close=round(med_close, 4),
                reason=f"{len(src_names)} 源交叉核验一致（最大价差 {max_px_diff_pct:.3f}%，量差 {max_vol_diff_pct:.2f}%）"
                + (" [含除权除息日核验]" if has_corp_action else ""),
                details=details,
            )

        # If >= 3 sources and at least 2 agree within tolerance, reconcile to majority pair!
        if len(src_names) >= 3:
            pairs: List[Tuple[float, float, str, str]] = []
            for i in range(len(src_names)):
                for j in range(i + 1, len(src_names)):
                    c_i, c_j = closes[i], closes[j]
                    diff_ij = abs(c_i - c_j) / max(0.5 * (c_i + c_j), 1e-8) * 100.0
                    pairs.append((diff_ij, 0.5 * (c_i + c_j), src_names[i], src_names[j]))
            pairs.sort(key=lambda x: x[0])
            best_diff, best_avg, s1, s2 = pairs[0]
            if best_diff <= self.price_tol_pct:
                outlier_srcs = [s for s in src_names if s not in (s1, s2)]
                return ValidationRecord(
                    symbol=symbol,
                    trade_date=trade_date,
                    check_type="MULTI_SOURCE_BAR",
                    status="RECONCILED",
                    primary_source=s1,
                    secondary_sources=[s2] + outlier_srcs,
                    max_price_diff_pct=max_px_diff_pct,
                    max_vol_diff_pct=max_vol_diff_pct,
                    reconciled_close=round(best_avg, 4),
                    reason=f"多源投票纠偏：{s1}+{s2} 一致（差 {best_diff:.3f}%），已标注并隔离异常源 {outlier_srcs}",
                    details=details,
                )

        # Otherwise flag SUSPICIOUS!
        reasons = []
        if max_px_diff_pct > self.price_tol_pct:
            reasons.append(f"价格偏差 {max_px_diff_pct:.3f}% > 阈值 {self.price_tol_pct}%")
        if max_vol_diff_pct > self.vol_tol_pct:
            reasons.append(f"成交股数偏差 {max_vol_diff_pct:.2f}% > 阈值 {self.vol_tol_pct}%")

        return ValidationRecord(
            symbol=symbol,
            trade_date=trade_date,
            check_type="MULTI_SOURCE_BAR",
            status="SUSPICIOUS",
            primary_source=primary,
            secondary_sources=src_names[1:],
            max_price_diff_pct=max_px_diff_pct,
            max_vol_diff_pct=max_vol_diff_pct,
            reconciled_close=round(med_close, 4),
            reason="可疑数据告警：" + "；".join(reasons),
            details=details,
        )
