"""Financial Intelligence - what the business earns, which is not what it sells."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...analytics.finance import (
    discount_effectiveness,
    discount_impact,
    financial_metrics,
    high_sales_low_margin,
    margin_trend,
    profitability_by,
    promotional_lift,
)
from ...utils.helpers import format_compact_currency, format_percent
from .. import charts
from ..components import empty_state, insight_card, metric_row, page_header, section


def render(frame: pd.DataFrame, scope: str) -> None:
    page_header(
        "Financial Intelligence",
        "Profit, margin and the cost of discounting. The biggest seller and the biggest "
        "earner are rarely the same thing.",
        eyebrow="Profitability",
    )

    if frame.empty:
        empty_state("No transactions in this selection", "Widen the filters to see financial data.")
        return

    metrics = financial_metrics(frame)
    metric_row(
        [
            {
                "label": "Revenue",
                "value": format_compact_currency(metrics["revenue"]),
                "delta": metrics.get("revenue_growth_vs_same_period_last_year_pct"),
            },
            {"label": "Cost of goods", "value": format_compact_currency(metrics["cost"])},
            {
                "label": "Profit",
                "value": format_compact_currency(metrics["profit"]),
                "delta": metrics.get("profit_growth_vs_same_period_last_year_pct"),
            },
            {
                "label": "Profit margin",
                "value": format_percent(metrics["margin_pct"]),
                "delta": metrics.get("margin_change_vs_previous_period_pts"),
                "delta_unit": "pts",
                "delta_label": "vs previous period",
            },
        ]
    )

    flagged = high_sales_low_margin(frame)
    if not flagged.empty:
        worst = flagged.iloc[0]
        st.write("")
        insight_card(
            {
                "headline": f"{worst['name']} sells more than it earns",
                "detail": (
                    f"{worst['name']} takes {format_percent(worst['revenue_share_pct'])} of sales "
                    f"and returns {format_percent(worst['profit_share_pct'])} of profit, on a "
                    f"{format_percent(worst['margin_pct'])} margin against a business average of "
                    f"{format_percent(worst['margin_pct'] - worst['margin_gap_pts'])}."
                ),
                "kind": "risk",
                "priority": "High Priority",
            }
        )

    section(
        "Sales are not profit",
        "Each category placed by its share of sales and the margin it earns. Anything large "
        "and low is where working capital is being spent least effectively.",
    )
    categories = profitability_by(frame, "category")
    st.plotly_chart(charts.margin_by_category(categories), key="fin_scatter")

    left, right = st.columns(2, gap="medium")
    with left:
        st.plotly_chart(
            charts.revenue_versus_profit(categories, "Revenue against profit by category"),
            key="fin_cat",
        )
    with right:
        st.plotly_chart(
            charts.ranked_bars(
                categories,
                value_column="margin_pct",
                title="Profit margin by category",
                prefix="",
            ),
            key="fin_margin",
        )

    section("How margin has moved", "Margin against the average discount that produced it.")
    st.plotly_chart(charts.margin_pressure(margin_trend(frame).tail(24)), key="fin_trend")

    section(
        "What discounting costs",
        "Revenue earned at each depth of discount, with the margin it came at.",
    )
    bands = discount_impact(frame)
    st.plotly_chart(charts.discount_bands(bands), key="fin_bands")

    effectiveness = discount_effectiveness(frame)
    lift = promotional_lift(frame)
    verdict_left, verdict_right = st.columns(2, gap="medium")

    with verdict_left:
        insight_card(
            {
                "headline": "Discount verdict",
                "detail": (
                    f"On the numbers, {effectiveness['verdict']}. Undiscounted business runs at a "
                    f"{format_percent(effectiveness['undiscounted_margin_pct'])} margin against "
                    f"{format_percent(effectiveness['discounted_margin_pct'])} on discounted "
                    f"lines - {effectiveness['margin_sacrificed_pts']:.1f} points given up on "
                    f"{format_percent(effectiveness['discounted_revenue_share_pct'])} of revenue."
                ),
                "kind": "risk" if "costing" in effectiveness["verdict"] else "observation",
                "priority": "High Priority" if "costing" in effectiveness["verdict"] else "Monitor",
            }
        )

    with verdict_right:
        if lift.get("available"):
            insight_card(
                {
                    "headline": "What campaigns actually buy",
                    "detail": (
                        f"Across {lift['campaign_days']} campaign days, orders ran "
                        f"{format_percent(lift['orders_lift_pct'], signed=True)} and revenue "
                        f"{format_percent(lift['revenue_lift_pct'], signed=True)} against ordinary "
                        f"days, at {lift['margin_cost_pts']:.1f} points less margin. Campaigns "
                        "bring customers in rather than making each basket bigger."
                    ),
                    "kind": "observation",
                    "priority": "Monitor",
                }
            )

    section("Profit by product", "The ten products contributing the most profit.")
    products = profitability_by(frame, "product").head(10)
    if not products.empty:
        display = products[
            ["name", "revenue", "profit", "margin_pct", "avg_discount", "contribution_gap_pts"]
        ].copy()
        display.columns = [
            "Product",
            "Revenue",
            "Profit",
            "Margin %",
            "Average discount %",
            "Profit share minus sales share",
        ]
        st.dataframe(
            display,
            hide_index=True,
            column_config={
                "Revenue": st.column_config.NumberColumn(format="$%.0f"),
                "Profit": st.column_config.NumberColumn(format="$%.0f"),
                "Margin %": st.column_config.NumberColumn(format="%.1f%%"),
                "Average discount %": st.column_config.NumberColumn(format="%.1f%%"),
                "Profit share minus sales share": st.column_config.NumberColumn(format="%+.1f pts"),
            },
        )
