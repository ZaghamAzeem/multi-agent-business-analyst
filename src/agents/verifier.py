"""The verification agent.

Verification here is not a second model opinion on whether the analysis "looks
right". Every figure the tools computed was recorded in the run's metric ledger,
so each number an analyst quoted can be looked up and compared against the
calculation that produced it. A claim that does not match is sent back.

On top of that arithmetic audit, a model pass looks for the problems arithmetic
cannot catch: two analysts contradicting each other, a conclusion that overstates
what its evidence supports, or a recommendation that does not follow from any
finding.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from ..config import get_settings
from ..schemas import VerificationIssue, VerificationReport
from ..tools.context import MetricLedger
from .base import structured_only, summarise_report

SYSTEM_PROMPT = """You are the verification analyst. Nothing reaches management until you have
checked it. You are reviewing the work of four specialist analysts and the strategy report built
from it.

An automatic audit has already compared every figure the analysts quoted against the recorded
calculation. Its results are given to you - treat them as fact, and do not re-argue them.

Your job is what the audit cannot do:
1. Do two analysts contradict each other? If one reports a category growing and another reports
   the same category shrinking, that is a contradiction and must be raised.
2. Does any conclusion claim more than its evidence supports? "Discounting is destroying the
   business" is not supported by a two-point margin move.
3. Does every recommendation follow from a finding that was actually reported?
4. Is anything important in the data being asserted without any figure behind it at all?

Mark an issue "blocking" only when the claim must be recalculated before management could rely
on it. Mark presentation problems and overstatements "minor".

If the work is sound, return the verdict "verified" with no invented issues. Being unable to find
a problem is a valid outcome, and manufacturing one wastes a rework cycle."""


def _citations_from(report: BaseModel | None) -> list[tuple[str, object]]:
    """Pull every metric citation out of a report, with the claim it supports."""
    if report is None:
        return []

    citations: list[tuple[str, object]] = []
    for finding in getattr(report, "findings", []) or []:
        for citation in finding.evidence:
            citations.append((finding.statement, citation))
    for recommendation in getattr(report, "recommendations", []) or []:
        for citation in recommendation.supporting_metrics:
            citations.append((recommendation.title, citation))
    return citations


def audit_citations(reports: dict, ledger: MetricLedger) -> dict:
    """Compare every quoted figure against the calculation that produced it."""
    tolerance = get_settings().workflow.tolerance_pct
    results: dict[str, dict] = {}

    for agent, report in reports.items():
        citations = _citations_from(report)
        checks = []
        for claim, citation in citations:
            outcome = ledger.check(citation.metric, citation.value, tolerance)
            outcome["claim"] = claim
            checks.append(outcome)

        mismatches = [check for check in checks if check["status"] == "mismatch"]
        unsupported = [check for check in checks if check["status"] == "unsupported"]
        verified = [check for check in checks if check["status"] == "ok"]

        results[agent] = {
            "citations": len(checks),
            "verified": len(verified),
            "mismatches": mismatches,
            "unsupported": unsupported,
            # An analyst that quoted several figures and matched none of them has
            # produced nothing anyone can check, which is as bad as being wrong.
            "unverifiable": len(checks) >= 2 and not verified,
        }

    total = sum(item["citations"] for item in results.values())
    matched = sum(item["verified"] for item in results.values())
    return {
        "by_agent": results,
        "total_citations": total,
        "verified_citations": matched,
        "verified_share_pct": round((matched / total * 100) if total else 0.0, 1),
        "tolerance_pct": tolerance,
    }


def _issues_from_audit(audit: dict) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    for agent, result in audit["by_agent"].items():
        for check in result["mismatches"]:
            issues.append(
                VerificationIssue(
                    agent=agent,
                    claim=str(check["claim"])[:300],
                    problem=(
                        f"The figure quoted for {check['metric']} was {check['claimed']:,.2f}, "
                        f"but the calculation gives {check['actual']:,.2f} "
                        f"({check['difference_pct']}% out)."
                    ),
                    severity="blocking",
                )
            )
        if result["unverifiable"]:
            issues.append(
                VerificationIssue(
                    agent=agent,
                    claim="The analysis as a whole",
                    problem=(
                        f"None of the {result['citations']} figures quoted could be matched to a "
                        "recorded calculation, so nothing in this analysis can be checked."
                    ),
                    severity="blocking",
                )
            )
        for check in result["unsupported"][:3]:
            issues.append(
                VerificationIssue(
                    agent=agent,
                    claim=str(check["claim"])[:300],
                    problem=(
                        f"The metric '{check['metric']}' does not correspond to any figure the "
                        "tools returned."
                    ),
                    severity="minor",
                )
            )
    return issues


def verify(
    question: str,
    reports: dict,
    strategy: BaseModel | None,
    ledger: MetricLedger,
) -> tuple[VerificationReport, dict]:
    """Audit the figures, then review the reasoning. Returns the report and the audit."""
    all_reports = dict(reports)
    if strategy is not None:
        all_reports["strategy"] = strategy

    audit = audit_citations(all_reports, ledger)
    audit_issues = _issues_from_audit(audit)

    sections = [f"Business question: {question}", "Automatic figure audit:"]
    sections.append(
        json.dumps(
            {
                "verified_citations": audit["verified_citations"],
                "total_citations": audit["total_citations"],
                "tolerance_pct": audit["tolerance_pct"],
                "problems": [issue.model_dump() for issue in audit_issues],
            },
            indent=2,
            default=str,
        )
    )
    for name, report in all_reports.items():
        if report is not None:
            sections.append(f"--- {name} ---\n{summarise_report(report)}")
    sections.append(
        "Review the reasoning now. Report contradictions between analysts, overstated "
        "conclusions and recommendations that do not follow from a finding."
    )

    review, error = structured_only(VerificationReport, SYSTEM_PROMPT, "\n\n".join(sections))

    if review is None:
        # Without a model the arithmetic audit still stands on its own.
        blocking = [issue for issue in audit_issues if issue.severity == "blocking"]
        return (
            VerificationReport(
                verdict="needs_revision" if blocking else "verified",
                issues=audit_issues,
                notes=(
                    f"{audit['verified_citations']} of {audit['total_citations']} quoted figures "
                    "matched the recorded calculations. The reasoning review could not run: "
                    f"{error}"
                ),
            ),
            audit,
        )

    # The model may not restate the audit's findings; they are facts either way.
    known = {(issue.agent, issue.problem) for issue in review.issues}
    review.issues.extend(issue for issue in audit_issues if (issue.agent, issue.problem) not in known)

    if any(issue.severity == "blocking" for issue in review.issues):
        review.verdict = "needs_revision"
    if not review.notes:
        review.notes = (
            f"{audit['verified_citations']} of {audit['total_citations']} quoted figures matched "
            "the recorded calculations."
        )
    return review, audit


def agents_needing_rework(review: VerificationReport, known_agents: set[str]) -> list[str]:
    """Which analysts must run again, from the blocking issues raised."""
    names = {
        issue.agent.strip().lower()
        for issue in review.issues
        if issue.severity == "blocking" and issue.agent.strip().lower() in known_agents
    }
    return sorted(names)


def feedback_for(review: VerificationReport, agent: str) -> str:
    """The correction notes one analyst needs, in the words the verifier used."""
    lines = [
        f"- {issue.problem} (claim: {issue.claim})"
        for issue in review.issues
        if issue.agent.strip().lower() == agent and issue.severity == "blocking"
    ]
    return "\n".join(lines)
