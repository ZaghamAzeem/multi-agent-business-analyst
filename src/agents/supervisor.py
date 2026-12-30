"""The supervisor: decides which specialists a question actually needs.

Running all four analysts on every question would be slower, more expensive and
noisier than the question deserves. 'Which region is underperforming?' needs the
sales analyst; it does not need a forecast. The supervisor makes that call, and
the graph routes accordingly.
"""

from __future__ import annotations

import json

from ..schemas import AnalysisPlan
from .base import structured_only

SYSTEM_PROMPT = """You are the supervising analyst at a retail business. Analysts report to you
and your job is to decide which of them a question needs.

The specialists available:
- sales: what sold, where, through which channel, and which way volumes are moving.
- customers: who is buying, how often, segmentation, retention, new against returning.
- finance: profit, margin, average order value, discounting, and where money is actually made.
- forecast: expected demand and revenue for the next one to four weeks.

Choose only the specialists whose work the question genuinely requires.
- A question about profit, margin or discounting needs finance, and usually sales for context.
- A question about why something changed usually needs sales and finance, and customers when
  the change could be driven by who is buying.
- A question about what happens next needs forecast, plus sales for the trend behind it.
- A broad request for a full business analysis needs all four.
- A narrow factual question may need only one.

Never pick a specialist just to be thorough. Never leave out one the question depends on."""

FULL_ANALYSIS_PLAN = AnalysisPlan(
    question_type="full business analysis",
    agents=["sales", "customers", "finance", "forecast"],
    focus=(
        "Give a complete picture of how the business is performing: what is selling, who is "
        "buying, what it earns, and what the next two weeks look like."
    ),
    rationale="A complete review draws on every specialist.",
)


def plan_analysis(question: str, dataset_summary: dict, scope: str) -> tuple[AnalysisPlan, str | None]:
    """Decide which specialists to run for this question."""
    user_prompt = (
        f"Business question: {question}\n\n"
        f"Scope of the data being analysed: {scope}\n"
        f"What the data covers: {json.dumps(dataset_summary, default=str)}\n\n"
        "Decide which specialists are needed, and give them one sentence of focus."
    )
    plan, error = structured_only(AnalysisPlan, SYSTEM_PROMPT, user_prompt)
    if plan is None:
        return FULL_ANALYSIS_PLAN, error

    # Guard against a plan with nobody in it; the graph must always have work to do.
    if not plan.agents:
        plan.agents = ["sales", "finance"]
        plan.rationale = (
            plan.rationale or "Defaulted to sales and profitability for a general question."
        )
    # Order them the way the report reads, not the order the model happened to list.
    preferred = ["sales", "customers", "finance", "forecast"]
    plan.agents = [name for name in preferred if name in set(plan.agents)]
    return plan, None
