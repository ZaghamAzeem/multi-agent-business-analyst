"""Run the analyst against a fixed set of business questions and score the result.

    python scripts/evaluate.py

This is not a unit test - it needs a configured language model and makes real
calls. It answers the question the unit tests cannot: given a realistic business
question, does the supervisor involve the right specialists, does the analysis
reconcile with the data, and does the answer address what was asked?

Each case states which specialists the question genuinely requires. Routing is
scored on whether those were involved, not on an exact match, because a
supervisor that pulls in one extra perspective is being thorough rather than
wrong. Pulling in none of the required ones is a failure.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph import BusinessAnalyst  # noqa: E402
from src.llm import llm_available  # noqa: E402

# Each case: the question, the specialists it genuinely needs, and words that
# should appear somewhere in a relevant answer.
CASES = [
    {
        "question": "How are sales performing?",
        "requires": ["sales"],
        "expect_terms": ["revenue", "growth"],
    },
    {
        "question": "Which category is most profitable?",
        "requires": ["finance"],
        "expect_terms": ["margin", "beauty"],
    },
    {
        "question": "Why did profit change even though sales grew?",
        "requires": ["finance"],
        "expect_terms": ["margin", "discount"],
    },
    {
        "question": "Which customers are most valuable?",
        "requires": ["customers"],
        "expect_terms": ["customer", "revenue"],
    },
    {
        "question": "Which region is underperforming?",
        "requires": ["sales"],
        "expect_terms": ["south", "region"],
    },
    {
        "question": "What do you expect next week?",
        "requires": ["forecast"],
        "expect_terms": ["demand", "expect"],
    },
    {
        "question": "What should management focus on?",
        "requires": ["sales", "finance"],
        "expect_terms": ["priority", "margin", "electronics"],
    },
]


def _score(case: dict, report: dict, elapsed: float, warnings: list[str]) -> dict:
    agents = [name.split()[0].lower() for name in report.get("agents_used", [])]
    alias = {"financial": "finance", "customer": "customers", "forecasting": "forecast"}
    involved = {alias.get(name, name) for name in agents}

    verification = report.get("verification", {})
    total = verification.get("total_citations", 0)
    verified = verification.get("verified_citations", 0)
    answer = (report.get("executive_summary", "") or "").lower()

    routing_ok = bool(involved & set(case["requires"]))
    grounded_ok = total > 0 and verified / total >= 0.8
    relevance_ok = any(term in answer for term in case["expect_terms"])

    return {
        "question": case["question"],
        "specialists_involved": sorted(involved),
        "required": case["requires"],
        "routing_ok": routing_ok,
        "verdict": verification.get("verdict", "not run"),
        "figures_verified": f"{verified}/{total}",
        "grounded_ok": grounded_ok,
        "relevance_ok": relevance_ok,
        "recommendations": len(report.get("recommendations", [])),
        "passed": routing_ok and grounded_ok and relevance_ok,
        "seconds": round(elapsed, 1),
        # Kept so a failure can be read rather than guessed at.
        "answer": report.get("executive_summary", ""),
        "warnings": warnings,
        "unresolved_issues": [
            issue["problem"]
            for issue in verification.get("issues", [])
            if issue.get("severity") == "blocking"
        ],
    }


def main() -> int:
    if not llm_available():
        print("No language model is configured. Copy .env.example to .env and add a key.")
        return 1

    results = []
    for index, case in enumerate(CASES, start=1):
        print(f"[{index}/{len(CASES)}] {case['question']}")
        started = time.time()
        try:
            run = BusinessAnalyst().run(case["question"])
        except Exception as error:  # noqa: BLE001 - one bad case must not end the run
            print(f"    failed: {type(error).__name__}")
            results.append({**case, "passed": False, "error": type(error).__name__})
            continue

        outcome = _score(case, run.report, time.time() - started, run.warnings)
        results.append(outcome)
        print(
            f"    {'PASS' if outcome['passed'] else 'FAIL'}"
            f" | specialists: {', '.join(outcome['specialists_involved']) or 'none'}"
            f" | figures verified: {outcome['figures_verified']}"
            f" | {outcome['seconds']}s"
        )

    passed = sum(1 for item in results if item.get("passed"))
    print(f"\n{passed} of {len(CASES)} cases passed.")

    output = PROJECT_ROOT / "evaluation_results.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Full results written to {output.name}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
