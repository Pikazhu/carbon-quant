from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carbon_quant.llm import SemanticQuantAnalyzer, get_llm_driver


def main() -> None:
    parser = argparse.ArgumentParser(description="CarbonQuant Universal LLM Driver CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("profiles", help="List configured and auto-discovered LLM profiles")

    p_ping = sub.add_parser("ping", help="Verify live LLM connectivity")
    p_ping.add_argument("--profile", default=None)
    p_ping.add_argument("--model", default=None)

    p_web = sub.add_parser("web-task", help="Execute a generic or synthesized prompt task")
    p_web.add_argument("--goal", required=True)
    p_web.add_argument("--context", default="")
    p_web.add_argument("--constraints", default="")
    p_web.add_argument("--synthesize", action="store_true")
    p_web.add_argument("--json", action="store_true")
    p_web.add_argument("--profile", default=None)
    p_web.add_argument("--model", default=None)

    p_sem = sub.add_parser("semantic", help="Run point-in-time semantic quant scoring on a stock")
    p_sem.add_argument("--code", required=True)
    p_sem.add_argument("--name", default="")
    p_sem.add_argument("--as-of", default=None)
    p_sem.add_argument("--context", default="指数调仓与多因子联合语义评估")
    p_sem.add_argument("--profile", default=None)
    p_sem.add_argument("--model", default=None)

    args = parser.parse_args()
    driver = get_llm_driver()

    if args.cmd == "profiles":
        print(json.dumps(driver.list_profiles(), ensure_ascii=False, indent=2))
    elif args.cmd == "ping":
        res = driver.invoke(
            user_prompt='请仅返回合法 JSON: {"ok": true, "service": "carbon_quant_llm"}',
            profile_name=args.profile,
            model=args.model,
            expect_json=True,
            task_type="cli_ping",
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "web-task":
        res = driver.execute_web_task(
            task_goal=args.goal,
            context_data=args.context,
            constraints=args.constraints,
            expect_json=args.json,
            auto_synthesize_prompt=args.synthesize,
            profile_name=args.profile,
            model=args.model,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "semantic":
        analyzer = SemanticQuantAnalyzer(driver)
        card = analyzer.analyze_stock(
            code=args.code,
            name=args.name,
            as_of_date=args.as_of,
            event_context=args.context,
            profile_name=args.profile,
            model=args.model,
        )
        print(json.dumps(card.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
