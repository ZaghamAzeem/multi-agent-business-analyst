"""The shared state that flows through the LangGraph workflow.

One state object is passed from node to node and each node adds its own piece.
Keys that several branches write concurrently carry a reducer so their updates
merge instead of overwriting one another; everything else is written by exactly
one node, which keeps the data flow easy to follow.

The state deliberately holds conclusions rather than data. The order table lives
in the analysis context, not in here.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from .schemas import AnalysisPlan, AnalystReport, StrategyReport, VerificationReport

SPECIALIST_KEYS = {
    "sales": "sales_analysis",
    "customers": "customer_analysis",
    "finance": "financial_analysis",
    "forecast": "forecast_analysis",
}


def merge_lists(existing: list, incoming: list) -> list:
    """Append-only reducer for the keys that parallel branches both write."""
    return [*(existing or []), *(incoming or [])]


def merge_unique(existing: list, incoming: list) -> list:
    """Like merge_lists, but keeps only the first occurrence of each entry.

    Four analysts hitting the same rate limit produce the same warning four
    times. The user needs to be told once.
    """
    merged: list = []
    for item in [*(existing or []), *(incoming or [])]:
        if item not in merged:
            merged.append(item)
    return merged


def merge_dicts(existing: dict, incoming: dict) -> dict:
    return {**(existing or {}), **(incoming or {})}


class BusinessAnalysisState(TypedDict, total=False):
    """Everything the workflow knows about one analysis run."""

    # The request
    question: str
    scope: str

    # What the data analyst established
    dataset_summary: dict
    data_quality: dict
    data_report: AnalystReport | None

    # What the supervisor decided
    plan: AnalysisPlan | None
    selected_agents: list[str]

    # What the specialists found. Each is written by exactly one branch.
    sales_analysis: AnalystReport | None
    customer_analysis: AnalystReport | None
    financial_analysis: AnalystReport | None
    forecast_analysis: AnalystReport | None

    # Synthesis and checking
    strategy: StrategyReport | None
    verification: VerificationReport | None
    audit: dict

    # The loop control for the verification retry path
    retry_count: int
    rework_agents: list[str]
    feedback: Annotated[dict, merge_dicts]

    # The finished article
    final_report: dict

    # Cross-cutting, written by several nodes at once
    activity: Annotated[list[str], merge_lists]
    tool_calls: Annotated[list[dict], merge_lists]
    warnings: Annotated[list[str], merge_unique]


def initial_state(question: str, scope: str) -> BusinessAnalysisState:
    return BusinessAnalysisState(
        question=question,
        scope=scope,
        dataset_summary={},
        data_quality={},
        data_report=None,
        plan=None,
        selected_agents=[],
        sales_analysis=None,
        customer_analysis=None,
        financial_analysis=None,
        forecast_analysis=None,
        strategy=None,
        verification=None,
        audit={},
        retry_count=0,
        rework_agents=[],
        feedback={},
        final_report={},
        activity=[],
        tool_calls=[],
        warnings=[],
    )


def collected_reports(state: BusinessAnalysisState) -> dict:
    """The specialist reports that were actually produced, keyed by agent name."""
    return {
        name: state.get(key)
        for name, key in SPECIALIST_KEYS.items()
        if state.get(key) is not None
    }
