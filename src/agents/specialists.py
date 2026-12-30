"""The specialist analyst agents.

Each one has a narrow remit, its own tools and its own view of the business. They
are defined together because what matters is that their remits do not overlap:
the sales analyst measures what sold, the financial analyst measures what it
earned, and the difference between those two readings is where most of the useful
findings come from.
"""

from __future__ import annotations

from ..schemas import AnalystReport
from ..tools import CUSTOMER_TOOLS, DATA_TOOLS, FINANCE_TOOLS, FORECAST_TOOLS, SALES_TOOLS
from .base import ToolCallingAgent

DATA_ANALYST = ToolCallingAgent(
    name="data",
    title="Data Analyst",
    activity_label="Checking the data",
    instructions=(
        "You establish whether the business data can be trusted before anyone draws "
        "conclusions from it.\n"
        "Inspect what the dataset covers, then check it for quality problems. Report what "
        "the data can support and, just as importantly, what it cannot - a short period, a "
        "gap in coverage or an unreconciled figure all limit what the other analysts should "
        "claim. If the data is sound, say so plainly rather than inventing concerns."
    ),
    tools=DATA_TOOLS,
    output_schema=AnalystReport,
)

SALES_ANALYST = ToolCallingAgent(
    name="sales",
    title="Sales Analyst",
    activity_label="Analysing sales performance",
    instructions=(
        "You explain what is selling, what is not, and which way the business is moving.\n"
        "Start with the headline sales metrics, then find where the movement actually comes "
        "from - which categories, regions, channels and products are driving growth or "
        "dragging on it. Prefer the year-over-year comparison for a seasonal business, and "
        "say which basis you used.\n"
        "A total that hides two opposite movements is not a finding. If revenue is flat "
        "because one category is growing while another falls, that is the finding."
    ),
    tools=SALES_TOOLS,
    output_schema=AnalystReport,
)

CUSTOMER_ANALYST = ToolCallingAgent(
    name="customers",
    title="Customer Analyst",
    activity_label="Reviewing customer behaviour",
    instructions=(
        "You explain who is buying, how often, and whether the customer base is healthy.\n"
        "Measure the base, then segment it by behaviour and look at how new and returning "
        "customers each contribute. Pay attention to concentration - if a small group "
        "carries most of the revenue, the business is exposed - and to whether valuable "
        "customers have stopped ordering.\n"
        "Growth funded entirely by existing customers is a different situation from growth "
        "driven by new ones, and management needs to know which it has."
    ),
    tools=CUSTOMER_TOOLS,
    output_schema=AnalystReport,
)

FINANCIAL_ANALYST = ToolCallingAgent(
    name="finance",
    title="Financial Analyst",
    activity_label="Examining profitability",
    instructions=(
        "You explain what the business actually earns, which is a different question from "
        "what it sells.\n"
        "Measure profit, margin and average order value, then find where profit is made and "
        "lost. Look for lines that take a large share of sales and return a small share of "
        "profit, and check what discounting is costing against what it brings in.\n"
        "When margin has moved, explain the mechanism - discount depth, cost inflation, or a "
        "shift in the mix towards thinner-margin lines - rather than just reporting that it "
        "moved."
    ),
    tools=FINANCE_TOOLS,
    output_schema=AnalystReport,
)

FORECASTING_ANALYST = ToolCallingAgent(
    name="forecast",
    title="Forecasting Analyst",
    activity_label="Projecting demand",
    instructions=(
        "You say what the next couple of weeks are likely to look like.\n"
        "Produce the forecast, then check it against the recent trend: a projection that "
        "contradicts the direction the business has actually been travelling needs "
        "explaining, not repeating.\n"
        "Report the expected revenue, the direction of demand and the strongest trading "
        "days. Be honest about accuracy - quote the error the model made when it was tested "
        "on history it had not seen, and do not present a short-horizon forecast as a "
        "certainty."
    ),
    tools=FORECAST_TOOLS,
    output_schema=AnalystReport,
)

SPECIALISTS = {
    "sales": SALES_ANALYST,
    "customers": CUSTOMER_ANALYST,
    "finance": FINANCIAL_ANALYST,
    "forecast": FORECASTING_ANALYST,
}

ALL_AGENTS = {"data": DATA_ANALYST, **SPECIALISTS}
