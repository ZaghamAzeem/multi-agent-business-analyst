"""Forecast - what the next couple of weeks are likely to look like."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...analytics.forecasting import daily_series, forecast_frame
from ...data_access import Filters
from ...config import get_settings
from ...utils.helpers import format_compact_currency, format_number, format_percent
from .. import charts
from ..cached import forecast as cached_forecast
from ..components import empty_state, insight_card, metric_row, page_header, section

HISTORY_DAYS = 120


def render(frame: pd.DataFrame, filters: Filters, scope: str) -> None:
    settings = get_settings().analysis
    page_header(
        "Forecast",
        "Expected demand and revenue for the days immediately ahead, with an honest account "
        "of how accurate the model has been.",
        eyebrow="Outlook",
    )

    if frame.empty:
        empty_state("No transactions in this selection", "Widen the filters to produce a forecast.")
        return

    horizon = st.slider(
        "Forecast horizon (days)",
        min_value=7,
        max_value=28,
        value=settings.forecast_horizon_days,
        step=7,
    )

    forecast = cached_forecast(filters, horizon)
    if not forecast.get("available"):
        empty_state("Not enough history to forecast", forecast.get("reason", ""))
        return

    metric_row(
        [
            {
                "label": f"Expected revenue, next {horizon} days",
                "value": format_compact_currency(forecast["expected_revenue"]),
                "delta": forecast.get("change_vs_previous_pct"),
                "delta_label": f"vs last {horizon} days",
            },
            {"label": "Expected orders", "value": format_number(forecast["expected_orders"])},
            {"label": "Expected units", "value": format_number(forecast["expected_units"])},
            {
                "label": "Demand direction",
                "value": forecast["demand_direction"].title(),
            },
        ]
    )

    st.write("")
    insight_card(
        {
            "headline": "What to expect",
            "detail": forecast["message"],
            "kind": (
                "strength"
                if forecast["demand_direction"] == "increasing"
                else ("risk" if forecast["demand_direction"] == "decreasing" else "observation")
            ),
            "priority": "Opportunity"
            if forecast["demand_direction"] == "increasing"
            else "Monitor",
        }
    )

    section(
        "Recent trading and the outlook",
        "The shaded band is the range the forecast is likely to fall within, based on the "
        "errors the same model made on history it had not seen.",
    )
    history = daily_series(frame).tail(HISTORY_DAYS)
    st.plotly_chart(
        charts.forecast_chart(history, forecast_frame(forecast)), key="forecast_chart"
    )

    section("Day by day")
    daily = pd.DataFrame(forecast["daily_forecast"])
    display = daily[
        ["date", "weekday", "forecast_revenue", "revenue_lower", "revenue_upper", "forecast_orders"]
    ].copy()
    display.columns = ["Date", "Day", "Expected revenue", "Low", "High", "Expected orders"]
    st.dataframe(
        display,
        hide_index=True,
        column_config={
            "Expected revenue": st.column_config.NumberColumn(format="$%.0f"),
            "Low": st.column_config.NumberColumn(format="$%.0f"),
            "High": st.column_config.NumberColumn(format="$%.0f"),
            "Expected orders": st.column_config.NumberColumn(format="%.0f"),
        },
    )

    section("How this forecast was made")
    accuracy = forecast.get("accuracy_mape_pct")
    bias = forecast.get("backtest_total_bias_pct")
    st.markdown(
        f"""
        <div class="nm-card">
            <div class="nm-insight-body">
                <b>Method.</b> {forecast['method']}, fitted to
                {forecast['history_days']:,} days of trading history with recent days weighted
                more heavily.<br><br>
                <b>Accuracy.</b> Tested on the last {forecast['backtest_days']} days of history,
                which the model was not trained on, daily revenue was predicted to within
                {format_percent(accuracy)} on average, and the period total came in
                {format_percent(bias, signed=True)} against what actually happened.<br><br>
                <b>Range.</b> The shaded band is an {forecast['confidence_interval_pct']}% interval.
                A short-horizon retail forecast is a planning aid, not a promise: a single large
                wholesale order can move a day well outside it.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
