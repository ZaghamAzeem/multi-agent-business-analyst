"""Assembling the final management report.

The agents produce structured findings; this turns them into the one object the
interface renders. Nothing new is calculated here and nothing is invented - the
report is a rearrangement of what the workflow already established, plus the
headline figures a manager expects to see at the top of a report.
"""

from __future__ import annotations

import pandas as pd

from .analytics.customers import customer_metrics
from .analytics.finance import financial_metrics
from .analytics.insights import business_health
from .analytics.sales import sales_metrics
from .config import get_settings
from .schemas import AnalystReport, StrategyReport, VerificationReport
from .state import SPECIALIST_KEYS

AGENT_TITLES = {
    "sales": "Sales Analyst",
    "customers": "Customer Analyst",
    "finance": "Financial Analyst",
    "forecast": "Forecasting Analyst",
    "data": "Data Analyst",
}

PRIORITY_ORDER = {"High Priority": 0, "Monitor": 1, "Opportunity": 2}
PRIORITY_ICONS = {"High Priority": "🔴", "Monitor": "🟠", "Opportunity": "🟢"}


def headline_metrics(frame: pd.DataFrame) -> dict:
    """The six numbers that belong at the top of any business report."""
    sales = sales_metrics(frame)
    finance = financial_metrics(frame)
    customers = customer_metrics(frame)
    return {
        "revenue": finance["revenue"],
        "profit": finance["profit"],
        "margin_pct": finance["margin_pct"],
        "orders": sales["orders"],
        "customers": customers["total_customers"],
        "average_order_value": finance["average_order_value"],
        "revenue_growth_vs_same_period_last_year_pct": sales.get(
            "revenue_growth_vs_same_period_last_year_pct"
        ),
        "profit_growth_vs_same_period_last_year_pct": finance.get(
            "profit_growth_vs_same_period_last_year_pct"
        ),
    }


def _analyst_summary(agent: str, report: AnalystReport | None) -> dict | None:
    if report is None:
        return None
    return {
        "agent": agent,
        "title": AGENT_TITLES.get(agent, agent.title()),
        "headline": report.headline,
        "findings": [
            {
                "statement": finding.statement,
                "implication": finding.implication,
                "evidence": [citation.model_dump() for citation in finding.evidence],
            }
            for finding in report.findings
        ],
        "risks": list(report.risks),
        "opportunities": list(report.opportunities),
    }


def _verification_summary(
    review: VerificationReport | None, audit: dict
) -> dict:
    if review is None:
        return {
            "verdict": "not run",
            "notes": "The verification step did not run.",
            "issues": [],
            "contradictions": [],
            "verified_citations": 0,
            "total_citations": 0,
        }

    unresolved = [issue for issue in review.issues if issue.severity == "blocking"]
    total = audit.get("total_citations", 0)
    # "Verified" with nothing to verify would be the most misleading thing this
    # panel could say, so an empty audit is reported as exactly that.
    verdict = review.verdict if total else "not run"
    return {
        "verdict": verdict,
        "notes": review.notes,
        "issues": [issue.model_dump() for issue in review.issues],
        "contradictions": list(review.contradictions),
        "unresolved_count": len(unresolved),
        "verified_citations": audit.get("verified_citations", 0),
        "total_citations": audit.get("total_citations", 0),
        "verified_share_pct": audit.get("verified_share_pct", 0.0),
    }


def _recommendations(strategy: StrategyReport | None) -> list[dict]:
    if strategy is None:
        return []
    items = [
        {
            "title": item.title,
            "action": item.action,
            "priority": item.priority,
            "icon": PRIORITY_ICONS.get(item.priority, "•"),
            "rationale": item.rationale,
            "area": item.area,
            "evidence": [citation.model_dump() for citation in item.supporting_metrics],
        }
        for item in strategy.recommendations
    ]
    return sorted(items, key=lambda item: PRIORITY_ORDER.get(item["priority"], 3))


def build_final_report(state: dict, frame: pd.DataFrame, scope: str) -> dict:
    """Turn the finished workflow state into the report the interface renders."""
    strategy: StrategyReport | None = state.get("strategy")
    review: VerificationReport | None = state.get("verification")
    plan = state.get("plan")

    analyst_summaries = [
        summary
        for summary in (
            _analyst_summary("data", state.get("data_report")),
            _analyst_summary("sales", state.get("sales_analysis")),
            _analyst_summary("customers", state.get("customer_analysis")),
            _analyst_summary("finance", state.get("financial_analysis")),
            _analyst_summary("forecast", state.get("forecast_analysis")),
        )
        if summary is not None
    ]

    verification = _verification_summary(review, state.get("audit", {}))
    caveats: list[str] = []
    if verification["verdict"] == "needs_revision":
        caveats.append(
            "Some findings could not be fully reconciled with the underlying calculations. "
            "They are listed under Analysis Details and should be treated with caution."
        )
    quality = state.get("data_quality", {})
    if quality.get("verdict") == "Needs Attention":
        caveats.append(quality.get("headline", "The source data has quality issues."))
    for warning in state.get("warnings", []):
        if warning not in caveats:
            caveats.append(warning)

    return {
        "company": get_settings().company_name,
        "question": state.get("question", ""),
        "scope": scope,
        "answer": strategy.executive_summary if strategy else "",
        "executive_summary": strategy.executive_summary if strategy else "",
        "sections": {
            "What happened": list(strategy.what_happened) if strategy else [],
            "Why it happened": list(strategy.why_it_happened) if strategy else [],
            "What is working": list(strategy.what_is_working) if strategy else [],
            "What needs attention": list(strategy.needs_attention) if strategy else [],
            "What may happen next": list(strategy.what_may_happen_next) if strategy else [],
        },
        "recommendations": _recommendations(strategy),
        "headline_metrics": headline_metrics(frame),
        "health": business_health(frame),
        "analyst_summaries": analyst_summaries,
        # The agents that actually reported, not the ones the supervisor asked
        # for. A specialist that failed must not appear to have contributed.
        "agents_used": [
            AGENT_TITLES.get(name, name)
            for name in ("sales", "customers", "finance", "forecast")
            if state.get(SPECIALIST_KEYS[name]) is not None
        ],
        "agents_planned": [AGENT_TITLES.get(name, name) for name in (plan.agents if plan else [])],
        "plan": (
            {
                "question_type": plan.question_type,
                "focus": plan.focus,
                "rationale": plan.rationale,
            }
            if plan
            else {}
        ),
        "verification": verification,
        "data_quality": quality,
        "tool_calls": state.get("tool_calls", []),
        "retry_count": state.get("retry_count", 0),
        "caveats": caveats,
    }


def report_to_markdown(report: dict) -> str:
    """Render the report as Markdown, for download or copying into a deck."""
    lines = [
        f"# Business Analysis - {report.get('company', '')}",
        "",
        f"**Question:** {report.get('question', '')}",
        f"**Scope:** {report.get('scope', '')}",
        "",
        "## Executive summary",
        "",
        report.get("executive_summary", ""),
        "",
    ]

    metrics = report.get("headline_metrics", {})
    if metrics:
        lines += [
            "## Headline figures",
            "",
            f"- Revenue: ${metrics.get('revenue', 0):,.0f}",
            f"- Profit: ${metrics.get('profit', 0):,.0f}",
            f"- Profit margin: {metrics.get('margin_pct', 0):.1f}%",
            f"- Orders: {metrics.get('orders', 0):,}",
            f"- Customers: {metrics.get('customers', 0):,}",
            f"- Average order value: ${metrics.get('average_order_value', 0):,.2f}",
            "",
        ]

    for title, items in report.get("sections", {}).items():
        if items:
            lines += [f"## {title}", ""]
            lines += [f"- {item}" for item in items]
            lines.append("")

    recommendations = report.get("recommendations", [])
    if recommendations:
        lines += ["## Recommended actions", ""]
        for item in recommendations:
            lines += [
                f"### {item['icon']} {item['title']} ({item['priority']})",
                "",
                item["action"],
                "",
                f"*Why:* {item['rationale']}",
                "",
            ]

    verification = report.get("verification", {})
    if verification:
        lines += [
            "## Verification",
            "",
            f"Verdict: **{verification.get('verdict', 'not run')}**. "
            f"{verification.get('verified_citations', 0)} of "
            f"{verification.get('total_citations', 0)} quoted figures were confirmed against the "
            "underlying calculations.",
            "",
        ]

    lines += [
        "---",
        "",
        "Generated by the Multi-Agent Business Analyst. The dataset is synthetic and this is a "
        "portfolio project.",
    ]
    return "\n".join(lines)
