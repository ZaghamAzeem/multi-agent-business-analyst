"""Customer analysis tools available to the Customer Analyst agent."""

from __future__ import annotations

from langchain_core.tools import tool

from ..analytics import customers
from ..utils.helpers import records
from .base import emit, no_data
from .context import active_frame


@tool
def calculate_customer_metrics() -> str:
    """Calculate headline customer figures for the business.

    Returns how many customers there are, how many buy more than once, what they
    spend on average, how often they buy, how many are new this period against
    last, and what share of revenue comes from the top tenth of customers.
    """
    return emit("customer_metrics", customers.customer_metrics(active_frame()))


@tool
def analyze_customer_segments() -> str:
    """Group customers by how they actually behave and size each group.

    Segments are derived from measured spend, order count and recency - High
    Value, Loyal, Regular, Occasional and At Risk - not from the account type
    recorded in the data. Returns the number of customers, revenue, profit and
    revenue share of each segment, along with the thresholds used.
    """
    frame = active_frame()
    summary = customers.segment_summary(frame)
    if summary.empty:
        return no_data("customer_segments", "No transactions match the current selection.")
    table = customers.segment_customers(frame)
    payload = {
        "segments": records(summary),
        "rules": table.attrs.get("thresholds", {}),
    }
    return emit("customer_segments", payload)


@tool
def analyze_customer_behavior() -> str:
    """Compare spending behaviour across customer types, and new against returning.

    Returns revenue, customer count, average spend and margin for each customer
    type, plus the monthly split of revenue between first-time and returning
    buyers - which shows whether growth is coming from new demand or existing
    relationships.
    """
    frame = active_frame()
    by_type = customers.customer_value_by_type(frame)
    if by_type.empty:
        return no_data("customer_behavior", "No transactions match the current selection.")
    payload = {
        "by_customer_type": records(by_type),
        "new_vs_returning_monthly": records(customers.new_vs_returning(frame)),
    }
    return emit("customer_behavior", payload)


@tool
def list_high_value_customers(limit: int = 10) -> str:
    """List the highest-spending customers with their segment and recency.

    Returns revenue, profit, order count, average order value and days since the
    last order for each, so it is clear which valuable customers have gone quiet.

    Args:
        limit: How many customers to return.
    """
    table = customers.top_customers(active_frame(), max(1, min(limit, 25)))
    if table.empty:
        return no_data("high_value_customers", "No transactions match the current selection.")
    return emit("high_value_customers", records(table))


CUSTOMER_TOOLS = [
    calculate_customer_metrics,
    analyze_customer_segments,
    analyze_customer_behavior,
    list_high_value_customers,
]
