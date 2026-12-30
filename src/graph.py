"""The LangGraph workflow that orchestrates the analyst agents.

    START
      -> inspect_data          the data analyst profiles and quality-checks the data
      -> plan_analysis         the supervisor decides which specialists are needed
      -> (conditional fan-out) only the chosen specialists run, in parallel
            sales_analysis | customer_analysis | financial_analysis | forecast_analysis
      -> consolidate           the branches rejoin
      -> strategy_synthesis    one management view is built from all of them
      -> verify_findings       every quoted figure is audited, the reasoning reviewed
      -> (conditional)         verified -> generate_report -> END
                               needs revision -> rerun_analyses -> strategy -> verify
      -> generate_report
      -> END

The retry path is bounded by MAX_VERIFICATION_RETRIES. When the budget runs out
the report is still produced, with the unresolved concerns stated in it rather
than quietly dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import pandas as pd
from langgraph.graph import END, START, StateGraph

from .agents import (
    DATA_ANALYST,
    SPECIALISTS,
    agents_needing_rework,
    fallback_report,
    feedback_for,
    plan_analysis,
    synthesise,
    verify,
)
from .analytics.insights import insight_payload
from .analytics.quality import assess_data_quality, quality_headline
from .config import get_settings
from .data_access import Filters, apply_filters, dataset_summary, load_orders
from .llm import UNAVAILABLE_MESSAGE, llm_available
from .reporting import build_final_report
from .state import (
    SPECIALIST_KEYS,
    BusinessAnalysisState,
    collected_reports,
    initial_state,
)
from .tools import AnalysisContext, use_context
from .tools.context import record

# What the user sees for each stage. Business language, not node names.
STAGE_LABELS = {
    "inspect_data": "Reading and checking the business data",
    "plan_analysis": "Deciding which analysts this question needs",
    "sales_analysis": "Analysing sales performance",
    "customer_analysis": "Checking customer behaviour",
    "financial_analysis": "Reviewing profitability",
    "forecast_analysis": "Checking future demand",
    "consolidate": "Bringing the analyses together",
    "strategy_synthesis": "Working out what it means for the business",
    "verify_findings": "Validating findings against the data",
    "rerun_analyses": "Recalculating the figures that did not check out",
    "generate_report": "Writing the report",
}


@dataclass
class BusinessAnalysisNodes:
    """The node implementations, bound to one analysis context.

    Every node opens the context before doing anything, so the tools an agent
    calls read the same filtered order table the user is looking at - including
    inside the parallel branches, which run on their own threads.
    """

    context: AnalysisContext

    # ------------------------------------------------------------------ nodes

    def inspect_data(self, state: BusinessAnalysisState) -> dict:
        with use_context(self.context):
            frame = self.context.frame
            summary = dataset_summary(frame)
            quality = assess_data_quality(frame)
            quality["headline"] = quality_headline(quality)

            update: dict = {
                "dataset_summary": summary,
                "data_quality": quality,
                "activity": [STAGE_LABELS["inspect_data"]],
            }
            if llm_available():
                result = DATA_ANALYST.run(
                    "Profile the business data and assess whether it can support a management "
                    f"analysis. Scope: {self.context.scope}."
                )
                update["data_report"] = result.report
                update["tool_calls"] = result.tool_calls
                if result.error:
                    update["warnings"] = [result.error]
            return update

    def plan_analysis(self, state: BusinessAnalysisState) -> dict:
        with use_context(self.context):
            plan, error = plan_analysis(
                state["question"], state.get("dataset_summary", {}), self.context.scope
            )
            update: dict = {
                "plan": plan,
                "selected_agents": list(plan.agents),
                "activity": [STAGE_LABELS["plan_analysis"]],
            }
            if error:
                update["warnings"] = [error]
            return update

    def _run_specialist(self, name: str, state: BusinessAnalysisState) -> dict:
        """Run one specialist and file its report under that specialist's key."""
        agent = SPECIALISTS[name]
        plan = state.get("plan")
        focus = plan.focus if plan else "Give a complete picture of business performance."

        briefing = (
            f"Business question: {state['question']}\n"
            f"What to focus on: {focus}\n"
            f"Scope of the data: {self.context.scope}\n"
            f"Data quality: {state.get('data_quality', {}).get('headline', 'not assessed')}\n\n"
            "Investigate with your tools and report what you find."
        )
        feedback = (state.get("feedback") or {}).get(name)

        with use_context(self.context):
            result = agent.run(briefing, feedback)

        update: dict = {
            SPECIALIST_KEYS[name]: result.report,
            "activity": [agent.activity_label, *result.activity],
            "tool_calls": result.tool_calls,
        }
        if result.error:
            update["warnings"] = [result.error]
        return update

    def sales_analysis(self, state: BusinessAnalysisState) -> dict:
        return self._run_specialist("sales", state)

    def customer_analysis(self, state: BusinessAnalysisState) -> dict:
        return self._run_specialist("customers", state)

    def financial_analysis(self, state: BusinessAnalysisState) -> dict:
        return self._run_specialist("finance", state)

    def forecast_analysis(self, state: BusinessAnalysisState) -> dict:
        return self._run_specialist("forecast", state)

    def consolidate(self, state: BusinessAnalysisState) -> dict:
        """Rejoin the parallel branches and note what came back."""
        reports = collected_reports(state)
        produced = sorted(reports)
        return {
            "activity": [
                f"{STAGE_LABELS['consolidate']} ({len(produced)} of "
                f"{len(state.get('selected_agents', [])) or len(produced)} analyses complete)"
            ]
        }

    def strategy_synthesis(self, state: BusinessAnalysisState) -> dict:
        with use_context(self.context):
            reports = collected_reports(state)
            rule_based = insight_payload(self.context.frame)
            # The strategy agent is handed these findings directly rather than
            # calling a tool for them, so record them in the ledger here. Without
            # this, a figure it correctly quotes from the rule engine would look
            # unsupported to the verifier.
            record("business_summary", rule_based)

            if not llm_available():
                return {
                    "strategy": fallback_report(rule_based, self.context.scope),
                    "activity": [STAGE_LABELS["strategy_synthesis"]],
                    "warnings": [UNAVAILABLE_MESSAGE],
                }

            strategy, error = synthesise(
                question=state["question"],
                scope=self.context.scope,
                reports=reports,
                data_quality=state.get("data_quality", {}),
                rule_based_summary=rule_based,
            )
            update: dict = {"activity": [STAGE_LABELS["strategy_synthesis"]]}
            if strategy is None:
                update["strategy"] = fallback_report(rule_based, self.context.scope)
                update["warnings"] = [error or UNAVAILABLE_MESSAGE]
            else:
                update["strategy"] = strategy
            return update

    def verify_findings(self, state: BusinessAnalysisState) -> dict:
        with use_context(self.context):
            review, audit = verify(
                question=state["question"],
                reports=collected_reports(state),
                strategy=state.get("strategy"),
                ledger=self.context.ledger,
            )
            rework = agents_needing_rework(review, set(SPECIALISTS))
            return {
                "verification": review,
                "audit": audit,
                "rework_agents": rework,
                "activity": [
                    f"{STAGE_LABELS['verify_findings']} "
                    f"({audit['verified_citations']} of {audit['total_citations']} figures confirmed)"
                ],
            }

    def rerun_analyses(self, state: BusinessAnalysisState) -> dict:
        """Re-run the analysts whose figures did not check out, with the feedback."""
        review = state.get("verification")
        rework = [name for name in state.get("rework_agents", []) if name in SPECIALISTS]
        feedback = {name: feedback_for(review, name) for name in rework} if review else {}

        update: dict = {
            "retry_count": state.get("retry_count", 0) + 1,
            "feedback": feedback,
            "activity": [STAGE_LABELS["rerun_analyses"]],
        }

        for name in rework:
            result = self._run_specialist(name, {**state, "feedback": feedback})
            update[SPECIALIST_KEYS[name]] = result[SPECIALIST_KEYS[name]]
            update.setdefault("tool_calls", []).extend(result.get("tool_calls", []))
            update["activity"] = [*update["activity"], *result.get("activity", [])]
        return update

    def generate_report(self, state: BusinessAnalysisState) -> dict:
        with use_context(self.context):
            report = build_final_report(state, self.context.frame, self.context.scope)
        return {"final_report": report, "activity": [STAGE_LABELS["generate_report"]]}

    # ----------------------------------------------------------------- routing

    def route_to_specialists(self, state: BusinessAnalysisState) -> list[str]:
        """Fan out to the specialists the supervisor asked for, and no others."""
        selected = [name for name in state.get("selected_agents", []) if name in SPECIALISTS]
        if not selected:
            selected = ["sales", "finance"]
        return [f"{SPECIALIST_KEYS[name].replace('_analysis', '')}_analysis" for name in selected]

    def route_after_verification(self, state: BusinessAnalysisState) -> str:
        """Send the work back, but only while there is retry budget left."""
        review = state.get("verification")
        if review is None or review.verdict == "verified":
            return "report"
        if not state.get("rework_agents"):
            # A concern the analysts cannot fix by recalculating; report it instead.
            return "report"
        if state.get("retry_count", 0) >= get_settings().workflow.max_verification_retries:
            return "report"
        return "revise"


def build_graph(nodes: BusinessAnalysisNodes):
    """Wire the nodes into the workflow and compile it."""
    graph = StateGraph(BusinessAnalysisState)

    graph.add_node("inspect_data", nodes.inspect_data)
    graph.add_node("plan_analysis", nodes.plan_analysis)
    graph.add_node("sales_analysis", nodes.sales_analysis)
    graph.add_node("customer_analysis", nodes.customer_analysis)
    graph.add_node("financial_analysis", nodes.financial_analysis)
    graph.add_node("forecast_analysis", nodes.forecast_analysis)
    graph.add_node("consolidate", nodes.consolidate)
    graph.add_node("strategy_synthesis", nodes.strategy_synthesis)
    graph.add_node("verify_findings", nodes.verify_findings)
    graph.add_node("rerun_analyses", nodes.rerun_analyses)
    graph.add_node("generate_report", nodes.generate_report)

    graph.add_edge(START, "inspect_data")
    graph.add_edge("inspect_data", "plan_analysis")

    # The supervisor's decision becomes the fan-out: unselected specialists never run.
    graph.add_conditional_edges(
        "plan_analysis",
        nodes.route_to_specialists,
        {
            "sales_analysis": "sales_analysis",
            "customer_analysis": "customer_analysis",
            "financial_analysis": "financial_analysis",
            "forecast_analysis": "forecast_analysis",
        },
    )

    # Every branch rejoins here; the graph waits for the ones that actually ran.
    for branch in ("sales_analysis", "customer_analysis", "financial_analysis", "forecast_analysis"):
        graph.add_edge(branch, "consolidate")

    graph.add_edge("consolidate", "strategy_synthesis")
    graph.add_edge("strategy_synthesis", "verify_findings")

    graph.add_conditional_edges(
        "verify_findings",
        nodes.route_after_verification,
        {"revise": "rerun_analyses", "report": "generate_report"},
    )

    # Reworked figures change the synthesis, so the strategy is rebuilt before
    # the verifier sees it again.
    graph.add_edge("rerun_analyses", "strategy_synthesis")
    graph.add_edge("generate_report", END)

    return graph.compile()


@dataclass
class AnalysisRun:
    """The finished result of one pass through the workflow."""

    state: BusinessAnalysisState

    @property
    def report(self) -> dict:
        return self.state.get("final_report", {})

    @property
    def activity(self) -> list[str]:
        return self.state.get("activity", [])

    @property
    def warnings(self) -> list[str]:
        return self.state.get("warnings", [])


class BusinessAnalyst:
    """The multi-agent analyst, ready to answer questions about one slice of data."""

    def __init__(self, frame: pd.DataFrame | None = None, filters: Filters | None = None):
        source = load_orders() if frame is None else frame
        self.context = AnalysisContext(frame=apply_filters(source, filters), filters=filters)
        self.nodes = BusinessAnalysisNodes(self.context)
        self.graph = build_graph(self.nodes)

    @property
    def scope(self) -> str:
        return self.context.scope

    def run(self, question: str) -> AnalysisRun:
        """Answer a business question end to end."""
        state = self.graph.invoke(initial_state(question, self.scope))
        return AnalysisRun(state=state)

    def stream(self, question: str) -> Iterator[tuple[str, dict]]:
        """Run the workflow, yielding (stage label, payload) as each node finishes.

        The labels are what the user sees while they wait: they describe the work
        in business terms rather than naming graph nodes. The final yield carries
        the complete state, so a caller can show progress and then the report
        without running the workflow twice.
        """
        latest_state: dict = {}
        for mode, chunk in self.graph.stream(
            initial_state(question, self.scope), stream_mode=["updates", "values"]
        ):
            if mode == "values":
                latest_state = chunk
                continue
            for node_name, update in chunk.items():
                yield STAGE_LABELS.get(node_name, "Working"), update or {}
        yield "Done", latest_state


def analyse(question: str, filters: Filters | None = None) -> AnalysisRun:
    """Convenience entry point: one question, one answer."""
    return BusinessAnalyst(filters=filters).run(question)
