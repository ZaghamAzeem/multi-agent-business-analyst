"""AI Business Analyst - the agentic interface.

The user asks a question in plain English. Behind the page a supervisor decides
which specialists to involve, they investigate in parallel using the analysis
tools, a strategy agent synthesises the result and a verification agent checks
every figure before any of it is shown.

What the user sees while that happens is deliberately business language. The
mechanics are available on the Analysis Details page for anyone who wants them.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...data_access import Filters
from ...graph import BusinessAnalyst
from ...llm import MISSING_KEY_MESSAGE, llm_available
from ...reporting import report_to_markdown
from ...utils.helpers import format_compact_currency, format_percent
from ..components import (
    agent_activity,
    answer_block,
    metric_row,
    page_header,
    recommendation_card,
    safe_markdown,
    section,
    verification_badge,
)

EXAMPLE_QUESTIONS = [
    "Give me a complete business analysis",
    "Why did profit decline even though sales are growing?",
    "Which products are performing best?",
    "Which category generates the most profit?",
    "Which customers are most valuable?",
    "Which regions are underperforming?",
    "Are discounts helping sales?",
    "What should management focus on?",
    "What do you expect next week?",
]

FULL_ANALYSIS_QUESTION = (
    "Give me a complete business analysis: sales, customers, profitability, the outlook "
    "for the next two weeks, and what management should do about it."
)


def _run(question: str, frame: pd.DataFrame, filters: Filters) -> None:
    """Run the workflow, showing progress as the agents work."""
    analyst = BusinessAnalyst(frame=frame, filters=filters)

    status = st.status("Analysing your question...", expanded=True)
    trail: list[str] = []
    final_state: dict = {}

    with status:
        placeholder = st.empty()
        for label, payload in analyst.stream(question):
            if label == "Done":
                final_state = payload
                continue
            # A node reports its own activity in business language; the stage
            # label is only the fallback for a node that reported nothing.
            for step in payload.get("activity") or [label]:
                if step not in trail:
                    trail.append(step)
            placeholder.markdown(
                "\n".join(f"- {step}" for step in trail[-9:]), unsafe_allow_html=False
            )

    status.update(label="Analysis complete", state="complete", expanded=False)

    st.session_state["analysis"] = {
        "question": question,
        "report": final_state.get("final_report", {}),
        "activity": final_state.get("activity", []),
        "warnings": final_state.get("warnings", []),
        "scope": analyst.scope,
    }


def _render_report(analysis: dict) -> None:
    report = analysis.get("report") or {}
    if not report:
        st.warning("The analysis did not produce a report. Try asking the question again.")
        return

    for caveat in report.get("caveats", []):
        st.warning(safe_markdown(caveat))

    section("Answer")
    answer_block(report.get("executive_summary", ""))

    metrics = report.get("headline_metrics", {})
    if metrics:
        st.write("")
        metric_row(
            [
                {
                    "label": "Revenue",
                    "value": format_compact_currency(metrics.get("revenue", 0)),
                    "delta": metrics.get("revenue_growth_vs_same_period_last_year_pct"),
                },
                {
                    "label": "Profit",
                    "value": format_compact_currency(metrics.get("profit", 0)),
                    "delta": metrics.get("profit_growth_vs_same_period_last_year_pct"),
                },
                {"label": "Profit margin", "value": format_percent(metrics.get("margin_pct"))},
            ]
        )

    for title, items in report.get("sections", {}).items():
        if items:
            section(title)
            for item in items:
                st.markdown(f"- {safe_markdown(item)}")

    recommendations = report.get("recommendations", [])
    if recommendations:
        section("Recommended actions", "Ordered by urgency, each tied to a finding in the analysis.")
        for item in recommendations:
            recommendation_card(item)

    section("How this was checked")
    left, right = st.columns([1, 1], gap="medium")
    with left:
        verification_badge(report.get("verification", {}))
    with right:
        agents = report.get("agents_used", [])
        if agents:
            agent_activity([f"{name} contributed to this analysis" for name in agents])

    st.write("")
    st.download_button(
        "Download this report",
        data=report_to_markdown(report),
        file_name="novamart-business-analysis.md",
        mime="text/markdown",
    )


def render(frame: pd.DataFrame, filters: Filters, scope: str) -> None:
    page_header(
        "AI Business Analyst",
        "Ask a question about the business in plain English. A team of specialist analysts "
        "investigates the data, checks each other's figures and reports back.",
        eyebrow="Multi-agent analysis",
    )

    if not llm_available():
        st.info(MISSING_KEY_MESSAGE)
        st.caption(
            "Every other page works without a language model - the dashboards, the forecast "
            "and the rule-based recommendations are all computed locally."
        )

    st.markdown("**Ask the business analyst**")
    question = st.text_input(
        "Your question",
        placeholder="Why did profit decline even though sales are growing?",
        label_visibility="collapsed",
        key="analyst_question",
    )

    ask, full, _ = st.columns([1, 1.3, 3.2], gap="small")
    asked = ask.button("Analyse", type="primary", disabled=not llm_available())
    run_full = full.button("Run full business analysis", disabled=not llm_available())

    st.caption("Or try one of these:")
    example_columns = st.columns(3, gap="small")
    chosen_example = None
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        if example_columns[index % 3].button(
            example, key=f"example_{index}", disabled=not llm_available()
        ):
            chosen_example = example

    if run_full:
        _run(FULL_ANALYSIS_QUESTION, frame, filters)
    elif chosen_example:
        _run(chosen_example, frame, filters)
    elif asked and question.strip():
        _run(question.strip(), frame, filters)
    elif asked:
        st.warning("Type a question first, or pick one of the examples.")

    analysis = st.session_state.get("analysis")
    if analysis:
        st.divider()
        st.caption(f"Question: {analysis['question']}  ·  Scope: {analysis['scope']}")
        # The report already carries these as caveats; showing them twice would
        # bury the answer under a wall of banners.
        _render_report(analysis)
