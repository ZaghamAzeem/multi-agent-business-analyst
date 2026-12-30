"""Forecasting tools available to the Forecasting Analyst agent."""

from __future__ import annotations

from langchain_core.tools import tool

from ..analytics import forecasting
from ..analytics.sales import revenue_timeseries
from ..utils.helpers import records
from .base import emit, no_data
from .context import active_frame


@tool
def forecast_sales(horizon_days: int = 14) -> str:
    """Project revenue, orders and units for the days after the data ends.

    Fits trend, day-of-week effects and annual seasonality to the trading
    history, and reports expected revenue per day with an 80% range, the
    direction of demand, the strongest days in the period and how accurate the
    same model was when tested on history it had not seen.

    Args:
        horizon_days: How many days ahead to forecast, between 1 and 60.
    """
    result = forecasting.forecast_snapshot(active_frame(), horizon_days)
    if not result.get("available"):
        return no_data("forecast", result.get("reason", "Not enough history to forecast."))

    # The day-by-day detail is for the chart; the agent reasons about the totals.
    summary = {key: value for key, value in result.items() if key != "daily_forecast"}
    summary["first_five_days"] = result["daily_forecast"][:5]
    return emit("forecast", summary)


@tool
def get_recent_sales_trend(weeks: int = 12) -> str:
    """Get the recent weekly revenue and profit history behind the forecast.

    Use this to see the trajectory the forecast is extending, and to sanity-check
    whether a projected rise or fall follows from what has actually been
    happening.

    Args:
        weeks: How many recent weeks to return.
    """
    weekly = revenue_timeseries(active_frame(), "weekly")
    if weekly.empty:
        return no_data("recent_trend", "No transactions match the current selection.")
    return emit("recent_trend", records(weekly.tail(max(4, min(weeks, 52)))))


FORECAST_TOOLS = [forecast_sales, get_recent_sales_trend]
