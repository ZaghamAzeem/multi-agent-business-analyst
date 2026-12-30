"""Customer Intelligence - who buys, how often, and who is worth keeping."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...analytics.customers import (
    customer_metrics,
    customer_value_by_type,
    new_vs_returning,
    segment_customers,
    segment_summary,
    top_customers,
)
from ...utils.helpers import format_currency, format_number, format_percent
from .. import charts
from ..components import empty_state, insight_card, metric_row, page_header, section

SEGMENT_MEANING = {
    "High Value": "The top spenders. A small group carrying a large share of revenue.",
    "Loyal": "Frequent buyers who are still active.",
    "Regular": "Bought more than once and still within normal buying rhythm.",
    "Occasional": "Bought once and have not returned.",
    "At Risk": "Proven buyers who have gone quiet for far longer than usual.",
}


def render(frame: pd.DataFrame, scope: str) -> None:
    page_header(
        "Customer Intelligence",
        "Who the customers are, how they behave, and where the revenue is concentrated.",
        eyebrow="Customers",
    )

    if frame.empty:
        empty_state("No transactions in this selection", "Widen the filters to see customer data.")
        return

    metrics = customer_metrics(frame)
    metric_row(
        [
            {"label": "Customers", "value": format_number(metrics["total_customers"])},
            {"label": "Repeat rate", "value": format_percent(metrics["repeat_rate_pct"])},
            {
                "label": "Average spend per customer",
                "value": format_currency(metrics["avg_revenue_per_customer"], 0),
            },
            {
                "label": "New customers this period",
                "value": format_number(metrics["new_customers_current_period"]),
                "delta": metrics.get("new_customer_growth_vs_previous_period_pct"),
                "delta_label": "vs previous period",
            },
        ]
    )

    concentration = metrics["top_decile_revenue_share_pct"]
    st.write("")
    insight_card(
        {
            "headline": "Revenue is concentrated in a small group",
            "detail": (
                f"The top 10% of customers account for {format_percent(concentration)} of revenue. "
                f"{format_percent(metrics['repeat_rate_pct'])} of customers have bought more than "
                f"once, and repeat buyers order about "
                f"{metrics['avg_purchase_frequency_per_month']:.1f} times a month."
            ),
            "kind": "risk" if concentration >= 50 else "observation",
            "priority": "Monitor",
        }
    )

    section(
        "Behavioural segments",
        "Groups derived from measured spend, order count and recency - not from the account "
        "type recorded against the customer.",
    )
    segments = segment_summary(frame)
    left, right = st.columns([1.25, 1], gap="medium")
    with left:
        st.plotly_chart(charts.segment_value(segments), key="cust_segments")
    with right:
        table = segment_customers(frame)
        rules = table.attrs.get("thresholds", {}) if not table.empty else {}
        if rules:
            st.markdown(
                f"""
                <div class="nm-card">
                    <div class="nm-metric-label">How the groups are drawn</div>
                    <div class="nm-insight-body" style="margin-top:0.5rem">
                        <b>High Value</b>: lifetime spend at or above
                        {format_currency(rules.get('high_value_revenue', 0), 0)}.<br>
                        <b>Loyal</b>: at least {rules.get('loyal_min_orders', 0)} orders and still
                        active.<br>
                        <b>At Risk</b>: bought more than once but silent for over
                        {rules.get('inactive_after_days', 0)} days.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if not segments.empty:
        display = segments[
            [
                "segment",
                "customers",
                "revenue",
                "revenue_share_pct",
                "avg_revenue_per_customer",
                "avg_days_since_order",
            ]
        ].copy()
        display["meaning"] = display["segment"].astype(str).map(SEGMENT_MEANING)
        display.columns = [
            "Segment",
            "Customers",
            "Revenue",
            "Share of revenue",
            "Average spend",
            "Days since last order",
            "What it means",
        ]
        st.dataframe(
            display,
            hide_index=True,
            column_config={
                "Revenue": st.column_config.NumberColumn(format="$%.0f"),
                "Share of revenue": st.column_config.NumberColumn(format="%.1f%%"),
                "Average spend": st.column_config.NumberColumn(format="$%.0f"),
                "Days since last order": st.column_config.NumberColumn(format="%.0f"),
            },
        )

    section(
        "New against returning revenue",
        "Growth funded by existing customers is a different situation from growth driven by "
        "new ones.",
    )
    st.plotly_chart(charts.stacked_cohorts(new_vs_returning(frame)), key="cust_cohorts")

    section("Customer types", "How the recorded account types compare on value and margin.")
    by_type = customer_value_by_type(frame)
    type_left, type_right = st.columns(2, gap="medium")
    with type_left:
        st.plotly_chart(
            charts.ranked_bars(
                by_type.rename(columns={"customer_type": "name"}), title="Revenue by customer type"
            ),
            key="cust_type_rev",
        )
    with type_right:
        st.plotly_chart(
            charts.ranked_bars(
                by_type.rename(
                    columns={"customer_type": "name", "avg_revenue_per_customer": "value"}
                ),
                value_column="value",
                title="Average spend per customer",
            ),
            key="cust_type_avg",
        )

    section("Most valuable customers", "Watch the last column: a quiet high-value account is a risk.")
    top = top_customers(frame, 12)
    if not top.empty:
        display = top[
            [
                "customer_id",
                "customer_type",
                "region",
                "segment",
                "revenue",
                "orders",
                "avg_order_value",
                "days_since_last_order",
            ]
        ].copy()
        display.columns = [
            "Customer",
            "Type",
            "Region",
            "Segment",
            "Revenue",
            "Orders",
            "Average order",
            "Days since last order",
        ]
        st.dataframe(
            display,
            hide_index=True,
            column_config={
                "Revenue": st.column_config.NumberColumn(format="$%.0f"),
                "Average order": st.column_config.NumberColumn(format="$%.0f"),
            },
        )
