"""Customer analytics: who buys, how often, and who is worth keeping.

Segments are derived from measured behaviour - spend, order count and recency -
not from the customer_type label already in the data, so the segmentation says
something the raw table does not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import get_settings
from ..utils.helpers import (
    clean_number,
    direction_of,
    percent_change,
    records,
    safe_divide,
    split_periods,
)

SEGMENT_ORDER = ["High Value", "Loyal", "Regular", "Occasional", "At Risk"]


def customer_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per customer: spend, orders, recency and basket size."""
    if frame.empty:
        return pd.DataFrame()

    as_of = frame["order_date"].max()
    table = (
        frame.groupby("customer_id")
        .agg(
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "nunique"),
            units=("quantity", "sum"),
            first_order=("order_date", "min"),
            last_order=("order_date", "max"),
            customer_type=("customer_type", "first"),
            region=("region", "first"),
        )
        .reset_index()
    )
    table["avg_order_value"] = table["revenue"].div(table["orders"].replace(0, np.nan)).fillna(0)
    table["days_since_last_order"] = (as_of - table["last_order"]).dt.days
    table["lifespan_days"] = (table["last_order"] - table["first_order"]).dt.days
    table["is_repeat"] = table["orders"] > 1
    # Purchase frequency in orders per 30 days, for customers seen more than once.
    table["orders_per_month"] = np.where(
        table["lifespan_days"] > 0,
        table["orders"] / (table["lifespan_days"] / 30.0),
        0.0,
    )
    return table


def segment_customers(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign a behavioural segment to every customer.

    The rules are ordered: a customer is placed in the first segment they qualify
    for, so 'High Value' beats 'At Risk' for someone who spends heavily but has
    gone quiet - the business still wants them back.
    """
    table = customer_table(frame)
    if table.empty:
        return table

    settings = get_settings().analysis
    spend_threshold = table["revenue"].quantile(settings.high_value_percentile)
    loyal_orders = max(3, int(table["orders"].quantile(0.75)))
    dormant_days = max(60, int(table["days_since_last_order"].quantile(0.80)))

    def classify(row: pd.Series) -> str:
        if row["revenue"] >= spend_threshold:
            return "High Value"
        if row["orders"] >= loyal_orders and row["days_since_last_order"] <= dormant_days:
            return "Loyal"
        if row["days_since_last_order"] > dormant_days and row["orders"] > 1:
            return "At Risk"
        if row["orders"] > 1:
            return "Regular"
        return "Occasional"

    table = table.copy()
    table["segment"] = table.apply(classify, axis=1)
    table.attrs["thresholds"] = {
        "high_value_revenue": clean_number(spend_threshold),
        "loyal_min_orders": loyal_orders,
        "inactive_after_days": dormant_days,
    }
    return table


def segment_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Size and value of each behavioural segment."""
    table = segment_customers(frame)
    if table.empty:
        return pd.DataFrame()

    summary = (
        table.groupby("segment")
        .agg(
            customers=("customer_id", "nunique"),
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            orders=("orders", "sum"),
            avg_revenue_per_customer=("revenue", "mean"),
            avg_order_value=("avg_order_value", "mean"),
            avg_days_since_order=("days_since_last_order", "mean"),
        )
        .reset_index()
    )
    total_revenue = summary["revenue"].sum()
    total_customers = summary["customers"].sum()
    summary["revenue_share_pct"] = (
        summary["revenue"].div(total_revenue).mul(100) if total_revenue else 0.0
    )
    summary["customer_share_pct"] = (
        summary["customers"].div(total_customers).mul(100) if total_customers else 0.0
    )
    summary["segment"] = pd.Categorical(summary["segment"], categories=SEGMENT_ORDER, ordered=True)
    return summary.sort_values("segment").reset_index(drop=True)


def customer_metrics(frame: pd.DataFrame, window_days: int | None = None) -> dict:
    """Headline customer figures, including how the base is changing."""
    window_days = window_days or get_settings().analysis.comparison_window_days
    table = customer_table(frame)
    if table.empty:
        return {
            "total_customers": 0,
            "repeat_customers": 0,
            "repeat_rate_pct": 0.0,
            "avg_revenue_per_customer": 0.0,
            "avg_orders_per_customer": 0.0,
            "avg_order_value": 0.0,
            "new_customers_current_period": 0,
            "new_customers_previous_period": 0,
            "new_customer_growth_vs_previous_period_pct": None,
            "active_customers_current_period": 0,
            "active_customer_growth_vs_previous_period_pct": None,
            "customer_trend_direction": "unclear",
            "top_decile_revenue_share_pct": 0.0,
            "comparison_window_days": window_days,
        }

    current, previous = split_periods(frame, window_days)
    first_orders = table.set_index("customer_id")["first_order"]

    def new_in(period: pd.DataFrame) -> int:
        if period.empty:
            return 0
        ids = period["customer_id"].unique()
        starts = first_orders.reindex(ids)
        return int(((starts >= period["order_date"].min()) & (starts <= period["order_date"].max())).sum())

    active_current = int(current["customer_id"].nunique()) if not current.empty else 0
    active_previous = int(previous["customer_id"].nunique()) if not previous.empty else 0
    new_current, new_previous = new_in(current), new_in(previous)

    ranked = table.sort_values("revenue", ascending=False)
    decile = max(1, int(len(ranked) * 0.10))
    top_decile_share = safe_divide(ranked.head(decile)["revenue"].sum(), table["revenue"].sum()) * 100
    active_growth = percent_change(active_current, active_previous)

    return {
        "total_customers": int(len(table)),
        "repeat_customers": int(table["is_repeat"].sum()),
        "repeat_rate_pct": clean_number(safe_divide(table["is_repeat"].sum(), len(table)) * 100),
        "avg_revenue_per_customer": clean_number(table["revenue"].mean()),
        "avg_orders_per_customer": clean_number(table["orders"].mean()),
        "avg_order_value": clean_number(table["avg_order_value"].mean()),
        "avg_purchase_frequency_per_month": clean_number(
            table.loc[table["is_repeat"], "orders_per_month"].mean()
        ),
        "new_customers_current_period": new_current,
        "new_customers_previous_period": new_previous,
        "new_customer_growth_vs_previous_period_pct": percent_change(new_current, new_previous),
        "active_customers_current_period": active_current,
        "active_customers_previous_period": active_previous,
        "active_customer_growth_vs_previous_period_pct": active_growth,
        "customer_trend_direction": direction_of(active_growth),
        "top_decile_revenue_share_pct": clean_number(top_decile_share),
        "comparison_window_days": window_days,
    }


def top_customers(frame: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    limit = limit or get_settings().analysis.top_n
    table = segment_customers(frame)
    if table.empty:
        return table
    columns = [
        "customer_id",
        "customer_type",
        "region",
        "segment",
        "revenue",
        "profit",
        "orders",
        "avg_order_value",
        "days_since_last_order",
    ]
    return table.sort_values("revenue", ascending=False).head(limit)[columns].reset_index(drop=True)


def new_vs_returning(frame: pd.DataFrame, frequency: str = "MS") -> pd.DataFrame:
    """How much revenue each month came from first-time versus returning buyers."""
    if frame.empty:
        return pd.DataFrame()

    working = frame[["order_date", "customer_id", "revenue", "order_id"]].copy()
    first_order = working.groupby("customer_id")["order_date"].transform("min")
    working["is_new"] = working["order_date"].eq(first_order)

    grouped = (
        working.set_index("order_date")
        .groupby([pd.Grouper(freq=frequency), "is_new"])
        .agg(revenue=("revenue", "sum"), customers=("customer_id", "nunique"))
        .reset_index()
    )
    grouped["cohort"] = np.where(grouped["is_new"], "New customers", "Returning customers")
    return grouped.drop(columns="is_new")


def customer_value_by_type(frame: pd.DataFrame) -> pd.DataFrame:
    """Spend behaviour split by the customer type recorded on the account."""
    if frame.empty:
        return pd.DataFrame()

    table = customer_table(frame)
    summary = (
        table.groupby("customer_type")
        .agg(
            customers=("customer_id", "nunique"),
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            orders=("orders", "sum"),
            avg_revenue_per_customer=("revenue", "mean"),
            avg_order_value=("avg_order_value", "mean"),
        )
        .reset_index()
    )
    total = summary["revenue"].sum()
    summary["revenue_share_pct"] = summary["revenue"].div(total).mul(100) if total else 0.0
    summary["margin_pct"] = (
        summary["profit"].div(summary["revenue"].replace(0, np.nan)).mul(100).fillna(0)
    )
    return summary.sort_values("revenue", ascending=False).reset_index(drop=True)


def customer_snapshot(frame: pd.DataFrame) -> dict:
    """Everything the Customer Analyst agent needs in one serialisable payload."""
    table = segment_customers(frame)
    thresholds = table.attrs.get("thresholds", {}) if not table.empty else {}
    return {
        "metrics": customer_metrics(frame),
        "segments": records(segment_summary(frame)),
        "segment_rules": thresholds,
        "by_customer_type": records(customer_value_by_type(frame)),
        "top_customers": records(top_customers(frame, 10)),
        "new_vs_returning": records(new_vs_returning(frame)),
    }
