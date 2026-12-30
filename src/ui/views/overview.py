"""Executive Overview - the page that answers 'how is the business doing?'."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...analytics.customers import customer_metrics
from ...analytics.finance import financial_metrics, margin_trend
from ...analytics.sales import breakdown, growth_by_dimension, revenue_timeseries, sales_metrics
from ...data_access import Filters
from ...utils.helpers import format_compact_currency, format_currency, format_number, format_percent
from .. import charts
from ..cached import health, insight_cards
from ..components import (
    empty_state,
    health_badge,
    insight_card,
    metric_row,
    page_header,
    section,
)


def render(frame: pd.DataFrame, filters: Filters, scope: str) -> None:
    page_header(
        "Executive Overview",
        "How the business is performing right now, and the handful of things worth "
        "a manager's attention this week.",
        eyebrow="Business intelligence",
    )

    if frame.empty:
        empty_state(
            "No transactions in this selection",
            "The current filters exclude every order. Widen the date range or clear a filter.",
        )
        return

    sales = sales_metrics(frame)
    finance = financial_metrics(frame)
    customers = customer_metrics(frame)

    metric_row(
        [
            {
                "label": "Revenue",
                "value": format_compact_currency(finance["revenue"]),
                "delta": sales.get("revenue_growth_vs_same_period_last_year_pct"),
            },
            {
                "label": "Profit",
                "value": format_compact_currency(finance["profit"]),
                "delta": finance.get("profit_growth_vs_same_period_last_year_pct"),
            },
            {
                "label": "Profit margin",
                "value": format_percent(finance["margin_pct"]),
                "delta": finance.get("margin_change_vs_previous_period_pts"),
                "delta_unit": "pts",
                "delta_label": "vs previous period",
            },
        ]
    )
    st.write("")
    metric_row(
        [
            {"label": "Orders", "value": format_number(sales["orders"])},
            {"label": "Customers", "value": format_number(customers["total_customers"])},
            {
                "label": "Average order value",
                "value": format_currency(finance["average_order_value"], 2),
            },
        ]
    )

    section(
        "The business story",
        "Findings produced directly from the data, ordered by how much they matter.",
    )
    story_column, health_column = st.columns([1.65, 1], gap="medium")

    with story_column:
        insights = insight_cards(filters)
        if not insights:
            empty_state(
                "Nothing stands out",
                "No finding in this selection crossed the threshold worth reporting.",
            )
        for insight in insights[:6]:
            insight_card(insight)

    with health_column:
        health_badge(health(filters))

    section("Revenue and profit", "Where the two lines separate is where margin was lost.")
    frequency = "weekly" if len(frame["order_date"].dt.date.unique()) > 120 else "daily"
    st.plotly_chart(
        charts.revenue_trend(revenue_timeseries(frame, frequency), "Revenue and profit over time"),
        key="overview_trend",
    )

    left, right = st.columns(2, gap="medium")
    with left:
        st.plotly_chart(
            charts.growth_waterfall(
                growth_by_dimension(frame, "category", basis="year"),
                "Category revenue change against last year",
            ),
            key="overview_growth",
        )
    with right:
        st.plotly_chart(
            charts.margin_pressure(margin_trend(frame).tail(18)),
            key="overview_margin",
        )

    section("Where the money comes from", "Sales share against profit share, by category.")
    st.plotly_chart(
        charts.revenue_versus_profit(breakdown(frame, "category"), "Sales against profit by category"),
        key="overview_mix",
    )
