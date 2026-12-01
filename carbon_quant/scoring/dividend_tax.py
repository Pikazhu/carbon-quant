from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from carbon_quant.data.adapters import norm_ticker
from carbon_quant.data.hub import DataHub, get_data_hub


class DividendTaxEvaluator:
    """
    Evaluates China A-share Differential Dividend Income Tax (#15):
      - Holding <= 1 month (<= 30 calendar days): 20% personal income tax withheld upon sale
      - Holding 1 month ~ 1 year: 10% withheld upon sale
      - Holding > 1 year: 0% tax
    For short-horizon strategies (`<= 30d`), if a stock's `EQUITY_RECORD_DATE` (or imminent
    announced `EX_DIVIDEND_DATE`) falls inside the holding window `[as_of_date, exit_date]`,
    the short-term investor immediately loses `20% * dividend_yield` in net tax plus ex-div drag!
    """

    def __init__(self, hub: Optional[DataHub] = None) -> None:
        self.hub = hub or get_data_hub()

    def evaluate_batch(
        self,
        codes: Iterable[str],
        as_of_date: Optional[str] = None,
        hold_calendar_days: int = 18,
        prices: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        cutoff = (as_of_date or date.today().isoformat())[:10]
        d_cut = date.fromisoformat(cutoff)
        tax_rate = 0.20 if hold_calendar_days <= 30 else (0.10 if hold_calendar_days <= 365 else 0.0)
        out: Dict[str, Dict[str, Any]] = {}
        clean = sorted({norm_ticker(c) for c in codes if c})
        if not clean or tax_rate <= 0 or not self.hub.has_var_warehouse() or self.hub.legacy_var_dir is None:
            return out

        div_dir = self.hub.legacy_var_dir / "em" / "dividend"
        if not div_dir.exists():
            return out

        files = sorted(div_dir.glob("*.parquet"))[-3:]
        frames: List[pd.DataFrame] = []
        for f in files:
            try:
                cols = ["code", "PLAN_NOTICE_DATE", "EQUITY_RECORD_DATE", "EX_DIVIDEND_DATE", "PRETAX_BONUS_RMB"]
                avail = pd.read_parquet(f)
                keep = [c for c in cols if c in avail.columns]
                if "code" in keep and "PRETAX_BONUS_RMB" in keep:
                    frames.append(avail[keep])
            except Exception:
                continue
        if not frames:
            return out

        ddf = pd.concat(frames, ignore_index=True)
        ddf["c6"] = ddf["code"].astype(str).str.slice(0, 6).str.zfill(6)
        ddf = ddf[ddf["c6"].isin(set(clean))].copy()
        if ddf.empty:
            return out

        ddf["bonus10"] = pd.to_numeric(ddf["PRETAX_BONUS_RMB"], errors="coerce").fillna(0.0)
        ddf = ddf[ddf["bonus10"] > 0.0].copy()
        if ddf.empty:
            return out

        ddf["plan_d"] = pd.to_datetime(ddf.get("PLAN_NOTICE_DATE"), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
        ddf["rec_d"] = pd.to_datetime(ddf.get("EQUITY_RECORD_DATE"), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
        ddf["ex_d"] = pd.to_datetime(ddf.get("EX_DIVIDEND_DATE"), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
        # Strictly PIT: only known pre-trade plans announced <= cutoff
        ddf = ddf[(ddf["plan_d"] == "") | (ddf["plan_d"] <= cutoff)].copy()
        if ddf.empty:
            return out

        win_end = (d_cut + timedelta(days=max(7, int(hold_calendar_days) + 3))).isoformat()
        # Match confirmed record/ex-div date within holding window
        ddf["target_d"] = ddf["ex_d"].where(ddf["ex_d"] != "", ddf["rec_d"])
        imminent = ddf[(ddf["target_d"] >= cutoff) & (ddf["target_d"] <= win_end)].copy()
        if imminent.empty:
            return out

        px_map = dict(prices or {})
        missing_px = [c for c in imminent["c6"].unique() if float(px_map.get(c) or 0.0) <= 0.0]
        if missing_px:
            try:
                qs = self.hub.get_live_quotes(missing_px)
                for c, q in qs.items():
                    px_map[c] = float(q.get("price") or q.get("last_close") or 0.0)
            except Exception:
                pass

        for c6, grp in imminent.groupby("c6"):
            c6s = str(c6)
            px = float(px_map.get(c6s) or 0.0)
            if px <= 0.0:
                continue
            row = grp.sort_values("target_d").iloc[0]
            bonus_per_share = float(row["bonus10"]) / 10.0
            div_yield_pct = (bonus_per_share / px) * 100.0
            tax_drag_pct = round(tax_rate * div_yield_pct, 3)
            if tax_drag_pct < 0.08:
                continue
            out[c6s] = {
                "code": c6s,
                "ex_dividend_date": str(row["ex_d"] or row["target_d"]),
                "record_date": str(row["rec_d"] or row["target_d"]),
                "pretax_bonus_per_10": round(float(row["bonus10"]), 2),
                "div_yield_pct": round(div_yield_pct, 2),
                "tax_rate": tax_rate,
                "tax_drag_pct": tax_drag_pct,
                "warning_badge": f"⚠️ 短期分红税(-{tax_drag_pct:.2f}%)",
                "detail": (
                    f"持仓期内预计除权除息日 {row['target_d']}，每10股派{float(row['bonus10']):.2f}元"
                    f"（股息率{div_yield_pct:.2f}%）；持仓≤1个月按20%扣缴股息红利税，净期望收益直接扣除 {tax_drag_pct:.2f}%。"
                ),
            }
        return out
