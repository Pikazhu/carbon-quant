from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional

from carbon_quant.data.adapters import SinaEastmoneyAdapter, norm_ticker
from carbon_quant.llm.driver import LLMDriver, get_llm_driver


@dataclass
class SemanticScoreCard:
    code: str
    name: str
    as_of_date: str
    semantic_score_0_100: float = 50.0
    alpha_tilt: float = 0.0
    crowdedness_assessment: str = "MODERATE"
    risk_veto: bool = False
    veto_reason: str = ""
    positive_catalysts: List[str] = field(default_factory=list)
    negative_risks: List[str] = field(default_factory=list)
    holding_window_advice: str = ""
    summary: str = ""
    model_used: str = ""
    disclosures_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SemanticQuantAnalyzer:
    """
    Point-in-time semantic factor & risk-veto scorer for A-share equities.
    Pulls CNINFO official announcements + Eastmoney stock news strictly filtered
    by `time/date <= as_of_date` so historical semantic analysis never leaks post-cutoff events.
    """

    def __init__(self, driver: Optional[LLMDriver] = None) -> None:
        self.driver = driver or get_llm_driver()

    def analyze_stock(
        self,
        code: str,
        name: str = "",
        as_of_date: Optional[str] = None,
        event_context: str = "指数定期调整候选与多因子联合评估",
        quant_features: Optional[Dict[str, Any]] = None,
        profile_name: Optional[str] = None,
        model: Optional[str] = None,
    ) -> SemanticScoreCard:
        t = norm_ticker(code)
        cutoff = (as_of_date or date.today().isoformat())[:10]

        anns = SinaEastmoneyAdapter.fetch_cninfo_announcements(t, limit=12)
        news = SinaEastmoneyAdapter.fetch_stock_news(t, page_size=12)

        # Strictly filter to <= cutoff to prevent look-ahead leakage!
        pit_anns = [a for a in anns if not a.get("date") or str(a["date"])[:10] <= cutoff]
        pit_news = [n for n in news if not n.get("time") or str(n["time"])[:10] <= cutoff]

        lines: List[str] = []
        for a in pit_anns[:8]:
            lines.append(f"[公告 {a.get('date', '')}] {a.get('title', '')}")
        for n in pit_news[:8]:
            lines.append(f"[资讯 {str(n.get('time', ''))[:10]} · {n.get('source', '')}] {n.get('title', '')} — {n.get('content', '')[:120]}")

        disclosures_text = "\n".join(lines) if lines else "截至基准日暂无重大异常公告或突发舆情。"

        res = self.driver.invoke_template(
            "quant_semantic_scoring",
            {
                "as_of_date": cutoff,
                "code": t,
                "name": name or t,
                "event_context": event_context,
                "quant_features": quant_features or {},
                "news_and_announcements": disclosures_text,
            },
            profile_name=profile_name,
            model=model,
        )
        j = res.get("json") or {}
        score = float(j.get("semantic_score_0_100", 50.0))
        score = max(0.0, min(100.0, score))
        tilt = float(j.get("alpha_tilt", (score - 50.0) / 50.0))
        tilt = max(-1.0, min(1.0, tilt))

        return SemanticScoreCard(
            code=t,
            name=name or t,
            as_of_date=cutoff,
            semantic_score_0_100=round(score, 2),
            alpha_tilt=round(tilt, 3),
            crowdedness_assessment=str(j.get("crowdedness_assessment", "MODERATE")),
            risk_veto=bool(j.get("risk_veto", False)),
            veto_reason=str(j.get("veto_reason", "")),
            positive_catalysts=list(j.get("positive_catalysts") or []),
            negative_risks=list(j.get("negative_risks") or []),
            holding_window_advice=str(j.get("holding_window_advice", "")),
            summary=str(j.get("summary", "")),
            model_used=str(res.get("model", "")),
            disclosures_count=len(pit_anns) + len(pit_news),
        )
