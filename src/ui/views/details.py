"""Analysis Details - how the answer was produced.

For the reader who wants to know what actually happened: which analysts were
involved, what they concluded, which figures were checked and what the data
quality assessment found. It shows conclusions and evidence - never prompts,
credentials or an agent's internal reasoning.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...analytics.quality import assess_data_quality, quality_headline
from ...config import get_settings
from ...data_access import dataset_summary
from ...llm import llm_available
from ..components import (
    agent_activity,
    empty_state,
    page_header,
    safe_markdown,
    section,
    verification_badge,
)

WORKFLOW_EXPLANATION = """
This application is not a single model answering a question. It is a workflow of specialist
agents, orchestrated as a state graph:

1. **Data Analyst** profiles the dataset and checks it for problems before anything is concluded
   from it.
2. **Supervisor** reads the question and decides which specialists it actually needs. A question
   about margin does not run a forecast.
3. **Sales, Customer, Financial and Forecasting Analysts** investigate in parallel. Each has its
   own tools, and each tool runs a real calculation over the order data rather than asking a model
   to estimate one.
4. **Strategy Agent** puts the separate findings side by side and works out what the combination
   means - which is where most of the useful conclusions come from.
5. **Verification Agent** re-checks every figure quoted anywhere in the analysis against the
   calculation that produced it, and looks for contradictions between analysts. Anything that
   does not reconcile is sent back for recalculation, up to a fixed retry limit.
6. **Report** is assembled only after that check.
"""


def _analyst_section(summary: dict) -> None:
    with st.expander(f"{summary['title']} — {summary['headline']}", expanded=False):
        for finding in summary.get("findings", []):
            st.markdown(f"**{safe_markdown(finding['statement'])}**")
            if finding.get("implication"):
                st.caption(safe_markdown(finding["implication"]))
            if finding.get("evidence"):
                evidence = ", ".join(
                    f"{item['metric']} = {item['value']:,.2f}" for item in finding["evidence"]
                )
                st.markdown(
                    f'<div class="nm-evidence">{evidence}</div>', unsafe_allow_html=True
                )
            st.write("")

        if summary.get("risks"):
            st.markdown("**Risks raised**")
            for risk in summary["risks"]:
                st.markdown(f"- {safe_markdown(risk)}")
        if summary.get("opportunities"):
            st.markdown("**Opportunities raised**")
            for opportunity in summary["opportunities"]:
                st.markdown(f"- {safe_markdown(opportunity)}")


def render(frame: pd.DataFrame, scope: str) -> None:
    settings = get_settings()
    page_header(
        "Analysis Details",
        "How the analysis is produced, what the agents concluded, and what was checked.",
        eyebrow="Under the hood",
    )

    section("How the analysis works")
    st.markdown(WORKFLOW_EXPLANATION)

    section("Configuration")
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(
            f"""
            <div class="nm-card">
                <div class="nm-metric-label">Model layer</div>
                <div class="nm-insight-body" style="margin-top:0.5rem">
                    Provider: <b>{settings.llm.provider}</b><br>
                    Model: <b>{settings.llm.model}</b><br>
                    Status: <b>{'configured' if llm_available() else 'not configured'}</b><br>
                    Verification retry limit: {settings.workflow.max_verification_retries}<br>
                    Figure tolerance: {settings.workflow.tolerance_pct}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        summary = dataset_summary(frame)
        st.markdown(
            f"""
            <div class="nm-card">
                <div class="nm-metric-label">Data in scope</div>
                <div class="nm-insight-body" style="margin-top:0.5rem">
                    {summary['rows']:,} order lines across {summary['orders']:,} orders<br>
                    {summary['customers']:,} customers, {summary['products']:,} products<br>
                    {summary['period_start']} to {summary['period_end']}<br>
                    Selection: {scope}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section("Data quality")
    quality = assess_data_quality(frame)
    st.markdown(f"**{quality_headline(quality)}**")
    if quality.get("issues"):
        for issue in quality["issues"]:
            st.markdown(f"- ⚠️ {issue}")
    for note in quality.get("notes", []):
        st.markdown(f"- {note}")

    analysis = st.session_state.get("analysis")
    if not analysis:
        section("Last analysis")
        empty_state(
            "No analysis has been run yet",
            "Ask a question on the AI Business Analyst page and the full workings will appear here.",
        )
        return

    report = analysis.get("report", {})

    section("Last analysis", f"Question: {analysis['question']}")
    plan = report.get("plan", {})
    if plan:
        chosen = ", ".join(report.get("agents_planned", [])) or "none"
        reported = ", ".join(report.get("agents_used", [])) or "none"
        st.markdown(
            f"**Question type:** {plan.get('question_type', 'general')}  \n"
            f"**Specialists chosen:** {chosen}  \n"
            f"**Specialists that reported:** {reported}  \n"
            f"**Why:** {plan.get('rationale', '')}"
        )

    verification_badge(report.get("verification", {}))

    verification = report.get("verification", {})
    if verification.get("issues"):
        with st.expander(f"Verification notes ({len(verification['issues'])})", expanded=False):
            for issue in verification["issues"]:
                icon = "🔴" if issue.get("severity") == "blocking" else "🟠"
                st.markdown(f"{icon} **{issue.get('agent', '')}** — {safe_markdown(issue.get('problem', ''))}")
                if issue.get("claim"):
                    st.caption(safe_markdown(issue["claim"]))
    if verification.get("contradictions"):
        st.markdown("**Contradictions found between analysts**")
        for item in verification["contradictions"]:
            st.markdown(f"- {safe_markdown(item)}")
    if report.get("retry_count"):
        st.caption(
            f"{report['retry_count']} recalculation round"
            f"{'s were' if report['retry_count'] != 1 else ' was'} triggered by verification."
        )

    section("What each analyst concluded")
    summaries = report.get("analyst_summaries", [])
    if summaries:
        for summary in summaries:
            _analyst_section(summary)
    else:
        empty_state(
            "No analyst reports were produced",
            "The specialists could not complete their analysis, so this report came from the "
            "built-in business rules instead. The workings of those rules are on the "
            "Recommendations page.",
        )

    section("Analyses run")
    activity = analysis.get("activity", [])
    if activity:
        seen: list[str] = []
        for step in activity:
            if step not in seen:
                seen.append(step)
        agent_activity(seen)

    tool_calls = report.get("tool_calls", [])
    if tool_calls:
        with st.expander(f"Calculations performed ({len(tool_calls)})", expanded=False):
            table = pd.DataFrame(tool_calls)
            table["arguments"] = table["arguments"].astype(str)
            table.columns = ["Analyst", "Calculation", "Parameters"]
            st.dataframe(table, hide_index=True)
