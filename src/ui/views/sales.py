"""Sales Intelligence - what sold, where, and which way it is moving."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...analytics.sales import (
    breakdown,
    detect_anomalies,
    growth_by_dimension,
    monthly_seasonality,
    revenue_timeseries,
    sales_metrics,
    top_products,
    weekday_profile,
)
from ...utils.helpers import (
    format_compact_currency,
    format_currency,
    format_number,
    format_percent,
    titled_list,
)
from .. import charts
from ..components import empty_state, insight_card, metric_row, page_header, section


def _headline_insights(frame: pd.DataFrame) -> list[dict]:
    """A couple of plain-language reads on the numbers on this page."""
    growth = growth_by_dimension(frame, "category", basis="year")
    regions = growth_by_dimension(frame, "region", basis="year")
    cards: list[dict] = []

    if not growth.empty:
        rising = growth[growth["revenue_change"] > 0]
        falling = growth[growth["revenue_change"] < 0]
        if not rising.empty and not falling.empty:
            cards.append(
                {
                    "headline": "Growth and decline are happening at the same time",
                    "detail": (
                        f"{titled_list(rising['name'])} added "
                        f"{format_compact_currency(rising['revenue_change'].sum())} against last "
                        f"year, while {titled_list(falling['name'])} gave back "
                        f"{format_compact_currency(abs(falling['revenue_change'].sum()))}."
                    ),
                    "kind": "observation",
                    "priority": "Monitor",
                }
            )

    if not regions.empty:
        best, worst = regions.iloc[0], regions.iloc[-1]
        cards.append(
            {
                "headline": f"{best['name']} is pulling ahead of {worst['name']}",
                "detail": (
                    f"{best['name']} grew {format_percent(best['revenue_growth_pct'], signed=True)} "
                    f"against last year; {worst['name']} moved "
                    f"{format_percent(worst['revenue_growth_pct'], signed=True)}."
                ),
                "kind": "strength" if (best["revenue_growth_pct"] or 0) > 0 else "observation",
                "priority": "Opportunity",
            }
        )
    return cards


def render(frame: pd.DataFrame, scope: str) -> None:
    page_header(
        "Sales Intelligence",
        "Volume, trend and mix: what is selling, through which channels, and in which "
        "parts of the business.",
        eyebrow="Sales",
    )

    if frame.empty:
        empty_state("No transactions in this selection", "Widen the filters to see sales data.")
        return

    metrics = sales_metrics(frame)
    metric_row(
        [
            {
                "label": "Revenue",
                "value": format_compact_currency(metrics["revenue"]),
                "delta": metrics.get("revenue_growth_vs_same_period_last_year_pct"),
            },
            {"label": "Orders", "value": format_number(metrics["orders"])},
            {"label": "Units sold", "value": format_number(metrics["units"])},
            {
                "label": "Average order value",
                "value": format_currency(metrics["average_order_value"], 2),
            },
        ]
    )

    for card in _headline_insights(frame):
        st.write("")
        insight_card(card)

    section("Revenue trend", "Weekly revenue and profit across the selected period.")
    st.plotly_chart(charts.revenue_trend(revenue_timeseries(frame, "weekly")), key="sales_trend")

    section("Where the business grew and shrank", "Against the same period last year.")
    left, right = st.columns(2, gap="medium")
    with left:
        st.plotly_chart(
            charts.growth_waterfall(growth_by_dimension(frame, "category", basis="year"), "By category"),
            key="sales_growth_cat",
        )
    with right:
        st.plotly_chart(
            charts.growth_waterfall(growth_by_dimension(frame, "region", basis="year"), "By region"),
            key="sales_growth_region",
        )

    section("Sales mix")
    mix_left, mix_right = st.columns(2, gap="medium")
    with mix_left:
        st.plotly_chart(
            charts.ranked_bars(breakdown(frame, "region"), title="Revenue by region"),
            key="sales_region",
        )
    with mix_right:
        st.plotly_chart(
            charts.donut(breakdown(frame, "channel"), title="Revenue by sales channel"),
            key="sales_channel",
        )

    section("Products", "The strongest sellers, and the ones losing the most ground.")
    products = top_products(frame, 10)
    st.plotly_chart(
        charts.ranked_bars(products, title="Top products by revenue"), key="sales_products"
    )

    display = products[["name", "revenue", "profit", "margin_pct", "units", "orders"]].copy()
    display.columns = ["Product", "Revenue", "Profit", "Margin %", "Units", "Orders"]
    st.dataframe(
        display,
        hide_index=True,
        column_config={
            "Revenue": st.column_config.NumberColumn(format="$%.0f"),
            "Profit": st.column_config.NumberColumn(format="$%.0f"),
            "Margin %": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )

    section("Trading rhythm", "The weekly and seasonal pattern behind staffing and stock.")
    rhythm_left, rhythm_right = st.columns([1.1, 1], gap="medium")
    with rhythm_left:
        st.plotly_chart(charts.weekday_profile(weekday_profile(frame)), key="sales_weekday")
    with rhythm_right:
        seasonality = monthly_seasonality(frame)
        if not seasonality.empty:
            st.plotly_chart(
                charts.ranked_bars(
                    seasonality.rename(columns={"month_name": "name", "avg_revenue": "revenue"}),
                    title="Average revenue by month",
                ),
                key="sales_season",
            )

    anomalies = detect_anomalies(frame)
    if not anomalies.empty:
        section(
            "Unusual trading weeks",
            "Weeks whose revenue the trend and time of year do not account for.",
        )
        table = anomalies[["period", "revenue", "expected_revenue", "deviation_pct", "kind"]].copy()
        table.columns = ["Week starting", "Actual", "Expected", "Difference %", "Nature"]
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "Week starting": st.column_config.DateColumn(format="DD MMM YYYY"),
                "Actual": st.column_config.NumberColumn(format="$%.0f"),
                "Expected": st.column_config.NumberColumn(format="$%.0f"),
                "Difference %": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
