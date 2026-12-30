"""Profitability tools available to the Financial Analyst agent."""

from __future__ import annotations

from langchain_core.tools import tool

from ..analytics import finance
from ..data_access import DIMENSIONS
from ..utils.helpers import records
from .base import emit, no_data
from .context import active_frame

DIMENSION_HELP = "One of: " + ", ".join(sorted(DIMENSIONS))


@tool
def calculate_profit_metrics() -> str:
    """Calculate revenue, cost, profit, margin and average order value.

    Also returns how margin has moved against the previous period and against the
    same period last year, and how much money was given away as discount. The
    margin movement is usually where a profit question gets answered.
    """
    return emit("profit_metrics", finance.financial_metrics(active_frame()))


@tool
def analyze_profitability_by_dimension(dimension: str, top_n: int = 10) -> str:
    """Rank categories, regions, products or channels by profit rather than sales.

    For each member this returns revenue share, profit share and the gap between
    them. A negative gap means the line takes more of the sales than it returns
    in profit - the usual sign of a volume business running on thin margins.

    Args:
        dimension: What to break profitability down by. {help}
        top_n: How many rows to return.
    """
    try:
        table = finance.profitability_by(active_frame(), dimension)
    except ValueError as error:
        return no_data(f"profit_by_{dimension}", str(error))
    if table.empty:
        return no_data(f"profit_by_{dimension}", "No transactions match the current selection.")
    return emit(f"profit_by_{dimension}", records(table.head(max(1, min(top_n, 30)))))


@tool
def analyze_discount_impact() -> str:
    """Work out what discounting is buying and what it is costing.

    Returns margin and volume at each depth of discount, a comparison of campaign
    days against ordinary days, and a verdict on whether the extra business
    covers the margin given up. Basket size and campaign traffic are reported
    separately, because a discount can fail to enlarge the basket and still be
    worth running if it brings more customers in.
    """
    frame = active_frame()
    bands = finance.discount_impact(frame)
    if bands.empty:
        return no_data("discount_impact", "No transactions match the current selection.")
    payload = {
        "bands": records(bands),
        "effectiveness": finance.discount_effectiveness(frame),
    }
    return emit("discount_impact", payload)


@tool
def analyze_margin_trend(months: int = 12) -> str:
    """Track revenue, cost, profit, margin and average discount month by month.

    Use this to see whether a margin problem is recent or long-running, and
    whether it moves with discounting.

    Args:
        months: How many recent months to return.
    """
    trend = finance.margin_trend(active_frame())
    if trend.empty:
        return no_data("margin_trend", "No transactions match the current selection.")
    return emit("margin_trend", records(trend.tail(max(3, min(months, 36)))))


@tool
def find_high_sales_low_margin_lines() -> str:
    """Find the parts of the business that sell well but earn little.

    Returns categories carrying a meaningful share of revenue on a
    below-average margin, with the size of the gap. This is the clearest way to
    show that sales and profit are different questions.
    """
    table = finance.high_sales_low_margin(active_frame())
    if table.empty:
        return no_data(
            "high_sales_low_margin",
            "No category combines a large share of sales with a below-average margin.",
        )
    return emit("high_sales_low_margin", records(table))


for _tool in (analyze_profitability_by_dimension,):
    _tool.description = _tool.description.format(help=DIMENSION_HELP)

FINANCE_TOOLS = [
    calculate_profit_metrics,
    analyze_profitability_by_dimension,
    analyze_discount_impact,
    analyze_margin_trend,
    find_high_sales_low_margin_lines,
]
