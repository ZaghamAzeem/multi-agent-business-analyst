"""The strategy agent: turns four separate analyses into one decision.

This is where the collaboration actually pays off. The sales analyst can see that
a category is shrinking and the financial analyst can see that the same category
carries an unusual margin, but neither of them can say what that combination
means. Putting the reports side by side is what produces a recommendation rather
than a list of observations.
"""

from __future__ import annotations

import json

from ..schemas import Recommendation, StrategyReport
from .base import structured_only, summarise_report

SYSTEM_PROMPT = """You are the head of business strategy at a retail company. Four specialist
analysts have reported to you and you write the report that management acts on.

Your job is synthesis, not summary. Repeating each analyst in turn is a failure. What you are
looking for is what one analyst's finding means in the light of another's:
- a category losing sales matters far more when it is also a high-margin category;
- revenue growth matters less when it came entirely from existing customers;
- a discount that lifts volume may still be destroying profit.

Write the report in plain business language, for a reader who does not know pandas, SQL or
statistics. Every claim must rest on a figure one of the analysts reported - quote figures
exactly as they gave them, and never introduce a number of your own.

Format money the way a report would: $4.9M, $607K, $812, never a bare 606856.14. Give
percentages to one decimal place. Always say what period a figure covers when it is not the
whole selection. The exact unrounded value still goes in the structured `supporting_metrics`
field, which is what gets checked.

Every recommendation must carry at least one figure in `supporting_metrics`, and those figures
may only come from the "Figures you may cite" list below. Copy the metric key and its value
exactly as they appear there. You are synthesising, not calculating: you have no way to work out
a new figure, so constructing a metric key that is not on the list will be caught and rejected.
A recommendation with no evidence behind it is an opinion.

Recommendations must follow from the evidence and be specific enough to act on. Assign each one:
- "High Priority" when it is losing money now or the trend is getting worse;
- "Monitor" when it needs watching but does not need action this week;
- "Opportunity" when acting on it would improve results rather than prevent a loss.

Give between three and six recommendations. Do not pad the list."""


MAX_CITABLE = 60


def citable_figures(reports: dict) -> list[str]:
    """The figures the strategy agent is allowed to quote.

    Exactly the ones the specialists already cited and the verifier already
    checked. Restricting the synthesis to this set is what stops it from
    assembling a plausible-looking metric key around a number it read elsewhere
    in the report - the one failure mode that survives every prompt instruction.
    """
    seen: dict[str, float] = {}
    for report in reports.values():
        if report is None:
            continue
        for finding in getattr(report, "findings", []) or []:
            for citation in finding.evidence:
                seen.setdefault(citation.metric, citation.value)
    return [f"{metric} = {value}" for metric, value in list(seen.items())[:MAX_CITABLE]]


def synthesise(
    question: str,
    scope: str,
    reports: dict,
    data_quality: dict,
    rule_based_summary: dict,
) -> tuple[StrategyReport | None, str | None]:
    """Combine the specialist reports into one management report."""
    sections = [f"Business question: {question}", f"Scope of the analysis: {scope}"]

    if data_quality:
        sections.append(
            "Data quality assessment:\n" + json.dumps(data_quality, indent=2, default=str)
        )

    for name, report in reports.items():
        if report is not None:
            sections.append(f"--- {name.title()} analyst report ---\n{summarise_report(report)}")

    if rule_based_summary:
        sections.append(
            "--- Independent rule-based check ---\n"
            "These findings were produced directly from the data by fixed rules, with no model "
            "involved. Use them to confirm the analysts did not miss anything important. Where "
            "they disagree with an analyst, say so rather than quietly picking one.\n"
            + json.dumps(rule_based_summary, indent=2, default=str)
        )

    citable = citable_figures(reports)
    if citable:
        sections.append(
            "--- Figures you may cite ---\n"
            "These are the only metric keys allowed in `supporting_metrics`. Copy a key and its "
            "value exactly as written here.\n" + "\n".join(citable)
        )

    sections.append(
        "Write the management report now. Answer the business question directly in the "
        "executive summary, then set out what happened, why, what is working, what needs "
        "attention, what the forecast implies, and what to do about it."
    )
    return structured_only(StrategyReport, SYSTEM_PROMPT, "\n\n".join(sections))


def fallback_report(insight_payload: dict, scope: str) -> StrategyReport:
    """Build the management report from the rule engine alone.

    Used when no language model is configured. The findings are the same ones the
    dashboard shows, so the user still gets a prioritised, evidence-backed report
    - just without the cross-analyst synthesis an LLM provides.
    """
    insights = insight_payload.get("insights", [])
    health = insight_payload.get("health", {})

    risks = [item for item in insights if item["kind"] == "risk"]
    strengths = [item for item in insights if item["kind"] == "strength"]

    recommendations = [
        Recommendation(
            title=item["headline"],
            action=item["detail"],
            priority=item["priority"],
            rationale="Derived directly from the data by the built-in business rules.",
            area="General",
        )
        for item in insights[:6]
    ]

    summary = (
        f"Business health is {health.get('label', 'unknown')} at {health.get('score', 0)} out of "
        f"100 for {scope}. {health.get('summary', '')} "
        f"{len(risks)} issue{'s' if len(risks) != 1 else ''} and "
        f"{len(strengths)} strength{'s' if len(strengths) != 1 else ''} were identified. "
        "This report was produced by the built-in analysis rules; configure a language model "
        "for the full multi-agent analysis."
    )

    return StrategyReport(
        executive_summary=summary,
        what_happened=[item["headline"] for item in insights if item["kind"] != "strength"][:4],
        why_it_happened=[item["detail"] for item in risks][:3],
        what_is_working=[item["detail"] for item in strengths][:3],
        needs_attention=[item["detail"] for item in risks][:4],
        what_may_happen_next=[
            item["detail"] for item in insights if item["key"] == "forecast_direction"
        ],
        recommendations=recommendations,
    )
