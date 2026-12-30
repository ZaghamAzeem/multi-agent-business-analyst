"""The LangGraph workflow: wiring, routing, state and the retry loop.

The routing tests matter most. They are what proves the supervisor's decision
actually controls which specialists run, and that the verification retry path
terminates instead of spinning.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import get_settings
from src.data_access import Filters
from src.graph import STAGE_LABELS, BusinessAnalysisNodes, BusinessAnalyst, build_graph
from src.schemas import VerificationIssue, VerificationReport
from src.state import (
    SPECIALIST_KEYS,
    BusinessAnalysisState,
    collected_reports,
    initial_state,
    merge_dicts,
    merge_lists,
    merge_unique,
)
from src.tools import AnalysisContext

SPECIALIST_NODES = {
    "sales_analysis",
    "customer_analysis",
    "financial_analysis",
    "forecast_analysis",
}


@pytest.fixture
def nodes(orders: pd.DataFrame) -> BusinessAnalysisNodes:
    return BusinessAnalysisNodes(AnalysisContext(frame=orders))


# ---------------------------------------------------------------- the graph


def test_the_graph_compiles_with_every_node(nodes: BusinessAnalysisNodes) -> None:
    graph = build_graph(nodes)
    node_names = set(graph.get_graph().nodes)
    expected = {
        "inspect_data",
        "plan_analysis",
        "consolidate",
        "strategy_synthesis",
        "verify_findings",
        "rerun_analyses",
        "generate_report",
        *SPECIALIST_NODES,
    }
    assert expected <= node_names


def test_every_node_has_a_label_a_manager_can_read(nodes: BusinessAnalysisNodes) -> None:
    graph = build_graph(nodes)
    for name in graph.get_graph().nodes:
        if name in ("__start__", "__end__"):
            continue
        assert name in STAGE_LABELS, f"{name} has no user-facing label"
        assert not STAGE_LABELS[name].islower() or " " in STAGE_LABELS[name]


def test_the_rework_path_returns_through_synthesis(nodes: BusinessAnalysisNodes) -> None:
    """Reworked figures must change the report, so strategy is rebuilt first."""
    edges = {(edge.source, edge.target) for edge in build_graph(nodes).get_graph().edges}
    assert ("rerun_analyses", "strategy_synthesis") in edges
    assert ("strategy_synthesis", "verify_findings") in edges
    for branch in SPECIALIST_NODES:
        assert (branch, "consolidate") in edges


# ------------------------------------------------------------------ routing


def test_routing_runs_only_the_chosen_specialists(nodes: BusinessAnalysisNodes) -> None:
    state = initial_state("Why did profit fall?", "everything")
    state["selected_agents"] = ["sales", "finance"]
    assert set(nodes.route_to_specialists(state)) == {"sales_analysis", "financial_analysis"}


def test_routing_fans_out_to_everyone_for_a_full_analysis(nodes: BusinessAnalysisNodes) -> None:
    state = initial_state("Full analysis", "everything")
    state["selected_agents"] = ["sales", "customers", "finance", "forecast"]
    assert set(nodes.route_to_specialists(state)) == SPECIALIST_NODES


def test_routing_never_returns_nothing(nodes: BusinessAnalysisNodes) -> None:
    state = initial_state("A question", "everything")
    state["selected_agents"] = []
    assert nodes.route_to_specialists(state)


def test_routing_ignores_an_unknown_specialist(nodes: BusinessAnalysisNodes) -> None:
    state = initial_state("A question", "everything")
    state["selected_agents"] = ["sales", "astrology"]
    assert nodes.route_to_specialists(state) == ["sales_analysis"]


# ----------------------------------------------------- the verification loop


def _needs_revision(agent: str = "sales") -> VerificationReport:
    return VerificationReport(
        verdict="needs_revision",
        issues=[
            VerificationIssue(
                agent=agent, claim="A claim", problem="Figure does not match.", severity="blocking"
            )
        ],
    )


def test_a_verified_analysis_goes_straight_to_the_report(nodes: BusinessAnalysisNodes) -> None:
    state = initial_state("A question", "everything")
    state["verification"] = VerificationReport(verdict="verified")
    assert nodes.route_after_verification(state) == "report"


def test_a_rejected_analysis_is_sent_back(nodes: BusinessAnalysisNodes) -> None:
    state = initial_state("A question", "everything")
    state["verification"] = _needs_revision()
    state["rework_agents"] = ["sales"]
    assert nodes.route_after_verification(state) == "revise"


def test_the_retry_budget_is_enforced(nodes: BusinessAnalysisNodes) -> None:
    """The loop must terminate even when the analysis never reconciles."""
    limit = get_settings().workflow.max_verification_retries
    state = initial_state("A question", "everything")
    state["verification"] = _needs_revision()
    state["rework_agents"] = ["sales"]

    state["retry_count"] = limit - 1
    assert nodes.route_after_verification(state) == "revise"
    state["retry_count"] = limit
    assert nodes.route_after_verification(state) == "report"
    state["retry_count"] = limit + 5
    assert nodes.route_after_verification(state) == "report"


def test_an_unfixable_concern_is_reported_rather_than_retried(
    nodes: BusinessAnalysisNodes,
) -> None:
    state = initial_state("A question", "everything")
    state["verification"] = _needs_revision(agent="strategy")
    state["rework_agents"] = []
    assert nodes.route_after_verification(state) == "report"


def test_a_missing_verification_does_not_block_the_report(nodes: BusinessAnalysisNodes) -> None:
    state = initial_state("A question", "everything")
    state["verification"] = None
    assert nodes.route_after_verification(state) == "report"


def test_rework_reruns_only_the_flagged_analyst_with_its_feedback(
    nodes: BusinessAnalysisNodes,
) -> None:
    """The rework node must carry the verifier's objection back to the right agent."""
    from src.schemas import AnalystReport

    calls: list[tuple[str, str]] = []

    def fake_specialist(name: str, state: BusinessAnalysisState) -> dict:
        calls.append((name, (state.get("feedback") or {}).get(name, "")))
        return {
            SPECIALIST_KEYS[name]: AnalystReport(headline=f"{name} recalculated"),
            "activity": [f"Recalculating {name}"],
            "tool_calls": [],
        }

    nodes._run_specialist = fake_specialist  # type: ignore[method-assign]

    state = initial_state("A question", "everything")
    state["verification"] = _needs_revision("finance")
    state["rework_agents"] = ["finance"]
    state["retry_count"] = 0

    update = nodes.rerun_analyses(state)

    assert [name for name, _ in calls] == ["finance"]
    assert "Figure does not match." in calls[0][1]
    assert update["retry_count"] == 1
    assert update["financial_analysis"].headline == "finance recalculated"


# -------------------------------------------------------------------- state


def test_initial_state_is_complete() -> None:
    state = initial_state("Why did profit fall?", "the whole business")
    assert state["question"] == "Why did profit fall?"
    assert state["retry_count"] == 0
    for key in SPECIALIST_KEYS.values():
        assert key in state and state[key] is None


def test_parallel_branches_merge_rather_than_overwrite() -> None:
    assert merge_lists(["a"], ["b"]) == ["a", "b"]
    assert merge_lists(None, ["b"]) == ["b"]
    assert merge_dicts({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}


def test_warnings_are_not_repeated_once_per_branch() -> None:
    """Four analysts hitting the same rate limit must not produce four banners."""
    busy = "The AI analysis service is busy."
    assert merge_unique([busy], [busy, busy]) == [busy]
    assert merge_unique([], ["a", "b", "a"]) == ["a", "b"]


def test_collected_reports_skips_specialists_that_did_not_run() -> None:
    from src.schemas import AnalystReport

    state: BusinessAnalysisState = initial_state("A question", "everything")
    state["sales_analysis"] = AnalystReport(headline="Sales grew")
    collected = collected_reports(state)
    assert set(collected) == {"sales"}


# ---------------------------------------------------------- data inspection


def test_inspect_data_profiles_and_checks_the_data(
    nodes: BusinessAnalysisNodes, monkeypatch
) -> None:
    # The profiling and quality check are pure pandas; the model layer is stubbed
    # out so the suite never depends on a network call or an API key.
    monkeypatch.setattr("src.graph.llm_available", lambda: False)
    update = nodes.inspect_data(initial_state("A question", "everything"))
    assert update["dataset_summary"]["rows"] > 0
    assert update["data_quality"]["verdict"]
    assert update["data_quality"]["headline"]
    assert update["activity"]


def test_consolidate_reports_how_many_analyses_arrived(nodes: BusinessAnalysisNodes) -> None:
    from src.schemas import AnalystReport

    state = initial_state("A question", "everything")
    state["selected_agents"] = ["sales", "finance"]
    state["sales_analysis"] = AnalystReport(headline="Sales grew")
    update = nodes.consolidate(state)
    assert "1 of 2" in update["activity"][0]


# ------------------------------------------------------- the offline path


def test_the_workflow_completes_without_a_language_model(
    orders: pd.DataFrame, monkeypatch
) -> None:
    """With no model configured the dashboard analytics must still produce a report."""
    from src.agents import base
    from src.llm import LLMConfigurationError

    def refuse(*args, **kwargs):
        raise LLMConfigurationError("No language model is configured.")

    monkeypatch.setattr(base, "get_chat_model", refuse)
    monkeypatch.setattr("src.graph.llm_available", lambda: False)

    analyst = BusinessAnalyst(frame=orders.tail(4000), filters=Filters(regions=("North",)))
    run = analyst.run("What should management focus on?")

    report = run.report
    assert report["executive_summary"]
    assert report["recommendations"]
    assert report["headline_metrics"]["revenue"] > 0
    assert report["health"]["label"]
    # The user has to be told the AI layer was unavailable rather than left to guess.
    assert any("unavailable" in warning.lower() for warning in run.warnings)


def test_the_analyst_honours_the_filters_it_was_given(orders: pd.DataFrame) -> None:
    analyst = BusinessAnalyst(frame=orders, filters=Filters(regions=("South",)))
    assert set(analyst.context.frame["region"]) == {"South"}
    assert "South" in analyst.scope
