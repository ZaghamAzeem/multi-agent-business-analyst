"""The shared machinery behind every specialist analyst.

An analyst is a model with a job description, a set of analysis tools and a
required output shape. It decides which tools to call, the tools compute real
figures from the order table, and the analyst then has to express its conclusions
in a structure that names the metrics it relied on.

The tool loop is bounded. An agent that keeps asking for more data eventually
gets told to conclude with what it has, so a run cannot spin.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence, Type

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from ..config import get_settings
from ..llm import LLMConfigurationError, friendly_error, get_chat_model, invoke_with_backoff

ModelT = BaseModel

CONCLUDE_INSTRUCTION = (
    "You have gathered enough data. Do not call any more tools. Write up your "
    "conclusions now, using only figures returned by the tools you called."
)

EVIDENCE_RULE = (
    "Evidence rules, which are checked automatically:\n"
    "- Every figure you state must come from a tool result in this conversation. "
    "Never estimate, round loosely, or carry a number over from general knowledge.\n"
    "- In each finding's `evidence`, set `metric` to the dotted key of the figure: "
    "the tool result's `metric_prefix`, then the path to the value. For a result with "
    'metric_prefix "sales_by_category" containing a row named "Electronics" with '
    '"margin_pct": 16.63, the key is "sales_by_category.Electronics.margin_pct" and the '
    "value is 16.63.\n"
    "- Spaces in a row name become underscores: \"Home & Kitchen\" is \"Home_&_Kitchen\".\n"
    "- Quote the value exactly as the tool returned it. A claim whose figure does not "
    "match the recorded calculation is sent back for rework.\n"
    "- Write for a manager who does not know pandas, SQL or statistics. Say 'sales are "
    "growing', not 'a positive temporal trend was detected'.\n"
    "- Format money in your prose the way a report would: $4.9M, $607K, $812 - never a bare "
    "606856.14. Give percentages to one decimal place. The exact unrounded value still goes in "
    "the structured `evidence` field, which is what gets checked.\n"
    "- Say what period a figure covers whenever it is not the whole selection, for example "
    "'in the last 90 days' or 'against the same period last year'. A comparison figure with no "
    "stated basis is not a finding a manager can use."
)


@dataclass
class AgentResult:
    """What an analyst produced, plus a plain-language record of what it did."""

    report: BaseModel | None
    activity: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.report is not None


@dataclass
class ToolCallingAgent:
    """A specialist analyst: a role, a toolbox and a required output shape."""

    name: str
    title: str
    activity_label: str
    instructions: str
    tools: Sequence[BaseTool]
    output_schema: Type[ModelT]

    @property
    def _tool_map(self) -> dict[str, BaseTool]:
        return {tool.name: tool for tool in self.tools}

    def _system_prompt(self) -> str:
        return (
            f"You are the {self.title} for {get_settings().company_name}, a retail business.\n\n"
            f"{self.instructions}\n\n"
            "Work by calling the analysis tools available to you. Call the ones the question "
            "actually needs - do not call every tool out of habit, and do not repeat a call you "
            "have already made.\n\n" + EVIDENCE_RULE
        )

    def _run_tools(self, message: AIMessage) -> tuple[list[ToolMessage], list[dict], list[str]]:
        tool_map = self._tool_map
        messages: list[ToolMessage] = []
        calls: list[dict] = []
        activity: list[str] = []

        for call in message.tool_calls:
            tool = tool_map.get(call["name"])
            if tool is None:
                content = json.dumps({"error": f"No tool named {call['name']} is available."})
            else:
                try:
                    content = tool.invoke(call.get("args") or {})
                except Exception as error:  # noqa: BLE001 - a bad argument must not end the run
                    content = json.dumps(
                        {"error": f"That call failed: {error}. Try different arguments."}
                    )
            messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
            calls.append({"agent": self.name, "tool": call["name"], "arguments": call.get("args", {})})
            activity.append(_describe_tool_call(call["name"]))
        return messages, calls, activity

    def run(self, briefing: str, feedback: str | None = None) -> AgentResult:
        """Investigate the briefing and return a structured report."""
        settings = get_settings().workflow
        try:
            model = get_chat_model()
        except LLMConfigurationError as error:
            return AgentResult(report=None, error=str(error))

        prompt = briefing
        if feedback:
            prompt += (
                "\n\nA verification check rejected your previous conclusions for these reasons:\n"
                f"{feedback}\n"
                "Re-run the calculations you need, correct the figures, and drop any claim you "
                "cannot support with a tool result."
            )

        messages: list[BaseMessage] = [
            SystemMessage(content=self._system_prompt()),
            HumanMessage(content=prompt),
        ]
        activity: list[str] = []
        tool_calls: list[dict] = []

        bound = model.bind_tools(list(self.tools))
        try:
            for iteration in range(settings.max_tool_iterations):
                response = invoke_with_backoff(lambda: bound.invoke(list(messages)))
                messages.append(response)
                if not getattr(response, "tool_calls", None):
                    break

                tool_messages, calls, described = self._run_tools(response)
                messages.extend(tool_messages)
                tool_calls.extend(calls)
                activity.extend(described)

                if iteration == settings.max_tool_iterations - 1:
                    messages.append(HumanMessage(content=CONCLUDE_INSTRUCTION))

            write_up = messages + [
                HumanMessage(
                    content=(
                        "Write up your analysis now in the required structure, using only "
                        "figures from the tool results above."
                    )
                )
            ]
            report = invoke_with_backoff(
                lambda: model.with_structured_output(self.output_schema).invoke(write_up)
            )
        except LLMConfigurationError as error:
            return AgentResult(report=None, activity=activity, tool_calls=tool_calls, error=str(error))
        except Exception as error:  # noqa: BLE001 - surfaced to the user as a friendly message
            return AgentResult(
                report=None,
                activity=activity,
                tool_calls=tool_calls,
                error=friendly_error(error, self.title),
            )

        if not isinstance(report, self.output_schema):
            return AgentResult(
                report=None,
                activity=activity,
                tool_calls=tool_calls,
                error=f"{self.title} returned an unusable result.",
            )
        return AgentResult(report=report, activity=activity, tool_calls=tool_calls)


# What the user sees while an agent works. Deliberately business language: the
# point is to show that specialists are working, not to expose the call stack.
TOOL_ACTIVITY = {
    "inspect_dataset": "Reading the business data",
    "check_data_quality": "Checking data quality",
    "generate_business_summary": "Reviewing the overall business picture",
    "calculate_sales_metrics": "Measuring sales performance",
    "analyze_performance_by_dimension": "Comparing categories, regions and channels",
    "calculate_growth_by_dimension": "Working out what is growing and what is shrinking",
    "analyze_product_performance": "Ranking products by performance",
    "detect_sales_anomalies": "Looking for unusual trading periods",
    "analyze_trading_rhythm": "Studying weekly and seasonal patterns",
    "calculate_customer_metrics": "Measuring customer activity",
    "analyze_customer_segments": "Grouping customers by behaviour",
    "analyze_customer_behavior": "Comparing new and returning customers",
    "list_high_value_customers": "Identifying the most valuable customers",
    "calculate_profit_metrics": "Measuring profit and margin",
    "analyze_profitability_by_dimension": "Checking which lines actually make money",
    "analyze_discount_impact": "Assessing what discounting costs",
    "analyze_margin_trend": "Tracking how margin has moved",
    "find_high_sales_low_margin_lines": "Separating sales volume from profit",
    "forecast_sales": "Projecting demand for the weeks ahead",
    "get_recent_sales_trend": "Reviewing the recent sales trajectory",
}


def _describe_tool_call(tool_name: str) -> str:
    return TOOL_ACTIVITY.get(tool_name, "Running an analysis")


def structured_only(
    schema: Type[ModelT], system_prompt: str, user_prompt: str
) -> tuple[ModelT | None, str | None]:
    """One structured model call with no tools, for agents that only synthesise."""
    try:
        model = get_chat_model()
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        result = invoke_with_backoff(
            lambda: model.with_structured_output(schema).invoke(messages)
        )
    except LLMConfigurationError as error:
        return None, str(error)
    except Exception as error:  # noqa: BLE001
        return None, friendly_error(error, "This analysis step")

    if not isinstance(result, schema):
        return None, "The analysis step returned an unusable result."
    return result, None


def summarise_report(report: Any) -> str:
    """Condense an analyst's report into the briefing another agent will read."""
    if report is None:
        return "No analysis was produced."
    if isinstance(report, BaseModel):
        return json.dumps(report.model_dump(), indent=2, default=str)
    return json.dumps(report, indent=2, default=str)
