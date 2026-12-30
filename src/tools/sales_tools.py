"""Sales analysis tools available to the Sales Analyst agent."""

from __future__ import annotations

from langchain_core.tools import tool

from ..analytics import sales
from ..data_access import DIMENSIONS
from ..utils.helpers import records
from .base import emit, no_data
from .context import active_frame

DIMENSION_HELP = "One of: " + ", ".join(sorted(DIMENSIONS))


@tool
def calculate_sales_metrics() -> str:
    """Calculate headline sales figures for the business.

    Returns total revenue, profit, orders, units and average order value, plus
    growth against both the previous period and the same period last year. Start
    here: the growth figures tell you whether anything needs explaining.
    """
    return emit("sales_metrics", sales.sales_metrics(active_frame()))


@tool
def analyze_performance_by_dimension(dimension: str, top_n: int = 10) -> str:
    """Break sales down by category, region, product, channel or customer type.

    Returns revenue, profit, margin, orders, units and share of total for each
    member of the dimension, ranked by revenue.

    Args:
        dimension: What to break the business down by. {help}
        top_n: How many rows to return, highest revenue first.
    """
    try:
        table = sales.breakdown(active_frame(), dimension, top_n=max(1, min(top_n, 30)))
    except ValueError as error:
        return no_data(f"sales_by_{dimension}", str(error))
    if table.empty:
        return no_data(f"sales_by_{dimension}", "No transactions match the current selection.")
    return emit(f"sales_by_{dimension}", records(table))


@tool
def calculate_growth_by_dimension(dimension: str, compare_with: str = "last_year") -> str:
    """Find which categories, regions, products or channels are growing or shrinking.

    Compares two equal windows and returns the revenue change, the percentage
    growth and a direction for each member.

    Args:
        dimension: What to break the business down by. {help}
        compare_with: 'last_year' for the same window a year earlier, or
            'previous_period' for the window immediately before this one.
            Year-over-year is steadier for a seasonal business.
    """
    basis = "year" if str(compare_with).lower().startswith("last") else "previous"
    try:
        table = sales.growth_by_dimension(active_frame(), dimension, basis=basis)
    except ValueError as error:
        return no_data(f"growth_by_{dimension}", str(error))
    if table.empty:
        return no_data(f"growth_by_{dimension}", "Not enough history to compare two periods.")
    return emit(f"growth_by_{dimension}", records(table))


@tool
def analyze_product_performance(limit: int = 10) -> str:
    """Identify the best-selling products and the ones losing the most ground.

    Returns the top products by revenue, and separately the products whose
    revenue has fallen the most against the previous period, restricted to
    products large enough for the swing to matter.

    Args:
        limit: How many products to return in each list.
    """
    frame = active_frame()
    limit = max(1, min(limit, 25))
    payload = {
        "top_products": records(sales.top_products(frame, limit)),
        "declining_products": records(sales.declining_products(frame, limit)),
    }
    if not payload["top_products"]:
        return no_data("product_performance", "No transactions match the current selection.")
    return emit("product_performance", payload)


@tool
def detect_sales_anomalies() -> str:
    """Find trading weeks that the trend and time of year do not explain.

    Fits the seasonal pattern to the history, then reports the weeks whose
    revenue sits far from what that pattern predicted. Ordinary seasonal peaks
    and troughs are not reported - only genuine surprises.
    """
    table = sales.detect_anomalies(active_frame())
    if table.empty:
        return no_data(
            "sales_anomalies", "No weeks in this period deviate meaningfully from the expected pattern."
        )
    return emit("sales_anomalies", records(table))


@tool
def analyze_trading_rhythm() -> str:
    """Show how trading varies by day of week and by month of year.

    Returns average revenue for each weekday and each calendar month, indexed
    against the average, which is what staffing and stock decisions hang on.
    """
    frame = active_frame()
    payload = {
        "weekday_profile": records(sales.weekday_profile(frame)),
        "monthly_seasonality": records(sales.monthly_seasonality(frame)),
    }
    if not payload["weekday_profile"]:
        return no_data("trading_rhythm", "No transactions match the current selection.")
    return emit("trading_rhythm", payload)


# The docstrings are templates so the dimension list stays correct if it changes.
for _tool in (analyze_performance_by_dimension, calculate_growth_by_dimension):
    _tool.description = _tool.description.format(help=DIMENSION_HELP)

SALES_TOOLS = [
    calculate_sales_metrics,
    analyze_performance_by_dimension,
    calculate_growth_by_dimension,
    analyze_product_performance,
    detect_sales_anomalies,
    analyze_trading_rhythm,
]
