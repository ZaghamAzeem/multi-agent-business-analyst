"""The analysis tools and the metric ledger.

The ledger is what makes verification possible, so these tests are really about
one question: can a figure an agent quotes be traced back to the calculation that
produced it?
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.tools import ALL_TOOLS, TOOLS_BY_AGENT, AnalysisContext, MetricLedger, use_context
from src.tools.context import active_context

REQUIRED_ARGUMENTS = {
    "analyze_performance_by_dimension": {"dimension": "category"},
    "calculate_growth_by_dimension": {"dimension": "region"},
    "analyze_profitability_by_dimension": {"dimension": "category"},
}


@pytest.fixture
def context(orders: pd.DataFrame) -> AnalysisContext:
    return AnalysisContext(frame=orders)


def test_every_tool_runs_and_returns_json(context: AnalysisContext) -> None:
    with use_context(context):
        for tool in ALL_TOOLS:
            payload = json.loads(tool.invoke(REQUIRED_ARGUMENTS.get(tool.name, {})))
            assert "metric_prefix" in payload
            assert "result" in payload


def test_every_tool_has_a_description_the_model_can_act_on() -> None:
    for tool in ALL_TOOLS:
        assert tool.description and len(tool.description) > 60
        assert "{help}" not in tool.description


def test_each_agent_has_its_own_toolbox() -> None:
    assert set(TOOLS_BY_AGENT) == {"data", "sales", "customers", "finance", "forecast"}
    for name, tools in TOOLS_BY_AGENT.items():
        assert tools, f"{name} has no tools"


def test_tools_record_figures_in_the_ledger(context: AnalysisContext) -> None:
    with use_context(context):
        TOOLS_BY_AGENT["sales"][0].invoke({})
    assert context.ledger.values
    assert context.ledger.lookup("sales_metrics.revenue") == pytest.approx(
        context.frame["revenue"].sum(), rel=1e-4
    )


def test_recorded_figures_match_what_the_model_was_shown(context: AnalysisContext) -> None:
    """The ledger and the tool output must not drift apart."""
    with use_context(context):
        payload = json.loads(
            TOOLS_BY_AGENT["finance"][0].invoke({})
        )
    shown = payload["result"]["margin_pct"]
    assert context.ledger.lookup("profit_metrics.margin_pct") == pytest.approx(shown)


def test_tool_results_advertise_real_metric_keys(context: AnalysisContext) -> None:
    with use_context(context):
        payload = json.loads(
            TOOLS_BY_AGENT["sales"][1].invoke({"dimension": "category", "top_n": 5})
        )
    assert payload["example_metric_keys"]
    for key in payload["example_metric_keys"]:
        assert context.ledger.lookup(key) is not None


def test_rows_are_keyed_by_name_not_by_index(context: AnalysisContext) -> None:
    with use_context(context):
        TOOLS_BY_AGENT["sales"][1].invoke({"dimension": "category", "top_n": 10})
    assert context.ledger.lookup("sales_by_category.Electronics.margin_pct") is not None


def test_ledger_confirms_an_accurate_claim() -> None:
    ledger = MetricLedger()
    ledger.record_payload("sales_metrics", {"revenue": 1000.0, "margin_pct": 25.0})
    assert ledger.check("sales_metrics.revenue", 1000.0)["status"] == "ok"
    assert ledger.check("sales_metrics.revenue", 1005.0, tolerance_pct=2.0)["status"] == "ok"


def test_ledger_rejects_an_inaccurate_claim() -> None:
    ledger = MetricLedger()
    ledger.record_payload("sales_metrics", {"revenue": 1000.0})
    outcome = ledger.check("sales_metrics.revenue", 2000.0, tolerance_pct=2.0)
    assert outcome["status"] == "mismatch"
    assert outcome["actual"] == 1000.0
    assert outcome["difference_pct"] == pytest.approx(100.0)


def test_ledger_rejects_an_invented_metric() -> None:
    ledger = MetricLedger()
    ledger.record_payload("sales_metrics", {"revenue": 1000.0})
    assert ledger.check("sales_metrics.imaginary", 5.0)["status"] == "unsupported"


def test_ledger_resolves_a_key_with_a_level_dropped() -> None:
    """Models often omit an intermediate level; an unambiguous match is accepted."""
    ledger = MetricLedger()
    ledger.record_payload("discount_impact", {"effectiveness": {"undiscounted_margin_pct": 32.6}})
    assert ledger.lookup("discount_impact.undiscounted_margin_pct") == 32.6


def test_ledger_refuses_an_ambiguous_key() -> None:
    ledger = MetricLedger()
    ledger.record_payload("sales_by_category", [{"name": "A", "margin_pct": 10.0}])
    ledger.record_payload("profit_by_category", [{"name": "A", "margin_pct": 10.0}])
    assert ledger.lookup("A.margin_pct") is None


def test_ledger_ignores_booleans_and_text() -> None:
    ledger = MetricLedger()
    ledger.record_payload("thing", {"available": True, "note": "hello", "value": 3.0})
    assert ledger.values == {"thing.value": 3.0}


def test_tools_refuse_to_run_without_a_context() -> None:
    with pytest.raises(RuntimeError):
        active_context()


def test_tools_report_an_empty_selection_rather_than_failing(orders: pd.DataFrame) -> None:
    empty = AnalysisContext(frame=orders.iloc[0:0])
    with use_context(empty):
        payload = json.loads(
            TOOLS_BY_AGENT["sales"][1].invoke({"dimension": "category"})
        )
    assert payload["result"]["available"] is False
    assert payload["result"]["reason"]


def test_an_unknown_dimension_is_reported_not_raised(context: AnalysisContext) -> None:
    with use_context(context):
        payload = json.loads(
            TOOLS_BY_AGENT["sales"][1].invoke({"dimension": "colour"})
        )
    assert payload["result"]["available"] is False
    assert "Unknown dimension" in payload["result"]["reason"]


def test_forecast_tool_degrades_on_short_history(short_history: pd.DataFrame) -> None:
    with use_context(AnalysisContext(frame=short_history)):
        payload = json.loads(TOOLS_BY_AGENT["forecast"][0].invoke({"horizon_days": 14}))
    assert payload["result"]["available"] is False
