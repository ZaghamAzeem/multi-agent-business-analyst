"""Recommendations - what to do about it.

Two sources appear here. The rule-based actions are computed from the data every
time the page loads and need no model, so this page is never empty. The agent
recommendations appear once a full analysis has been run, and carry the
cross-analyst reasoning the rules cannot produce.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...data_access import Filters
from ...llm import llm_available
from ..cached import health, insight_cards
from ..components import (
    empty_state,
    health_badge,
    insight_card,
    page_header,
    recommendation_card,
    section,
    verification_badge,
)

PRIORITY_TABS = ["High Priority", "Monitor", "Opportunity"]
PRIORITY_NOTES = {
    "High Priority": "Losing money now, or getting worse. Act this week.",
    "Monitor": "Worth watching. Not yet an emergency.",
    "Opportunity": "Acting here improves results rather than preventing a loss.",
}


def render(frame: pd.DataFrame, filters: Filters, scope: str) -> None:
    page_header(
        "Recommendations",
        "The actions the analysis points to, ordered by urgency and tied back to the "
        "evidence behind them.",
        eyebrow="Decisions",
    )

    if frame.empty:
        empty_state("No transactions in this selection", "Widen the filters to get recommendations.")
        return

    analysis = st.session_state.get("analysis")
    agent_recommendations = (analysis or {}).get("report", {}).get("recommendations", [])

    if agent_recommendations:
        section(
            "From the analyst team",
            f"Produced for the question: {analysis['question']}",
        )
        verification_badge(analysis["report"].get("verification", {}))
        st.write("")
        for item in agent_recommendations:
            recommendation_card(item)
    elif llm_available():
        st.info(
            "Run a full analysis on the AI Business Analyst page to get recommendations that "
            "combine the sales, customer, profitability and forecast findings."
        )

    section(
        "From the business rules",
        "Computed directly from the data by fixed rules, with no model involved. These are "
        "always available and always reproducible.",
    )

    insights = insight_cards(filters)
    health_column, findings_column = st.columns([1, 1.7], gap="medium")

    with health_column:
        health_badge(health(filters))

    with findings_column:
        tabs = st.tabs(PRIORITY_TABS)
        for tab, priority in zip(tabs, PRIORITY_TABS):
            with tab:
                st.caption(PRIORITY_NOTES[priority])
                matching = [item for item in insights if item["priority"] == priority]
                if not matching:
                    st.caption("Nothing in this selection falls into this band.")
                for item in matching:
                    insight_card(item)
