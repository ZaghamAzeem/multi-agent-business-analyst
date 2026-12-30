"""The forecasting model.

A forecast that is merely produced is not useful. These check the properties a
business can actually rely on: no negative predictions, an honest accuracy
figure, a stated range, and a clear refusal when the history is too short.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics.forecasting import (
    InsufficientHistoryError,
    business_message,
    daily_series,
    forecast_frame,
    forecast_sales,
    forecast_snapshot,
    seasonal_expectation,
)


def test_daily_series_has_no_gaps(orders: pd.DataFrame) -> None:
    series = daily_series(orders)
    expected_days = (orders["order_date"].max() - orders["order_date"].min()).days + 1
    assert len(series) == expected_days
    assert series["revenue"].isna().sum() == 0


def test_forecast_covers_the_requested_horizon(orders: pd.DataFrame) -> None:
    forecast = forecast_sales(orders, horizon_days=14)
    assert forecast["horizon_days"] == 14
    assert len(forecast["daily_forecast"]) == 14

    first = pd.Timestamp(forecast["forecast_start"])
    assert first == orders["order_date"].max().normalize() + pd.Timedelta(days=1)


def test_forecasts_are_never_negative(orders: pd.DataFrame) -> None:
    forecast = forecast_sales(orders, horizon_days=28)
    for day in forecast["daily_forecast"]:
        assert day["forecast_revenue"] >= 0
        assert day["forecast_orders"] >= 0
        assert day["forecast_units"] >= 0
        assert day["revenue_lower"] >= 0


def test_the_range_brackets_the_central_forecast(orders: pd.DataFrame) -> None:
    forecast = forecast_sales(orders, horizon_days=14)
    for day in forecast["daily_forecast"]:
        assert day["revenue_lower"] <= day["forecast_revenue"] <= day["revenue_upper"]


def test_expected_revenue_is_the_sum_of_the_days(orders: pd.DataFrame) -> None:
    forecast = forecast_sales(orders, horizon_days=14)
    total = sum(day["forecast_revenue"] for day in forecast["daily_forecast"])
    assert forecast["expected_revenue"] == pytest.approx(total, rel=1e-3)


def test_accuracy_is_measured_on_held_out_history(orders: pd.DataFrame) -> None:
    forecast = forecast_sales(orders)
    assert forecast["backtest_days"] > 0
    assert forecast["accuracy_mape_pct"] is not None
    # A daily retail forecast that claims near-perfect accuracy is broken, and one
    # that is wildly off is useless. This band is what an honest model produces.
    assert 1.0 < forecast["accuracy_mape_pct"] < 60.0
    assert abs(forecast["backtest_total_bias_pct"]) < 25.0


def test_demand_direction_follows_the_change(orders: pd.DataFrame) -> None:
    forecast = forecast_sales(orders)
    change = forecast["change_vs_previous_pct"]
    direction = forecast["demand_direction"]
    if change > 3:
        assert direction == "increasing"
    elif change < -3:
        assert direction == "decreasing"
    else:
        assert direction == "stable"


def test_horizon_is_clamped_to_something_sensible(orders: pd.DataFrame) -> None:
    assert forecast_sales(orders, horizon_days=500)["horizon_days"] == 60
    assert forecast_sales(orders, horizon_days=0)["horizon_days"] == 1


def test_short_history_is_refused_clearly(short_history: pd.DataFrame) -> None:
    with pytest.raises(InsufficientHistoryError) as error:
        forecast_sales(short_history)
    assert "not enough historical data" in str(error.value).lower()


def test_snapshot_degrades_instead_of_raising(short_history: pd.DataFrame) -> None:
    snapshot = forecast_snapshot(short_history)
    assert snapshot["available"] is False
    assert snapshot["reason"]


def test_business_message_reads_as_a_sentence(orders: pd.DataFrame) -> None:
    snapshot = forecast_snapshot(orders)
    message = business_message(snapshot)
    assert message.endswith(".")
    assert "next" in message.lower()
    assert str(snapshot["horizon_days"]) in message


def test_forecast_frame_is_chartable(orders: pd.DataFrame) -> None:
    frame = forecast_frame(forecast_snapshot(orders))
    assert not frame.empty
    assert pd.api.types.is_datetime64_any_dtype(frame["date"])
    assert {"forecast_revenue", "revenue_lower", "revenue_upper"} <= set(frame.columns)


def test_seasonal_expectation_explains_most_of_the_variation(orders: pd.DataFrame) -> None:
    from src.analytics.sales import revenue_timeseries

    scored = seasonal_expectation(revenue_timeseries(orders, "weekly"))
    assert not scored.empty
    assert {"expected_value", "z_score"} <= set(scored.columns)
    # Most weeks should sit close to the seasonal expectation; if they do not,
    # the model is not capturing the pattern and anomalies mean nothing.
    assert (scored["z_score"].abs() < 2.0).mean() > 0.9
