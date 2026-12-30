"""Short-horizon demand and revenue forecasting.

A ridge regression on calendar features - trend, day of week, and an annual
seasonal cycle - fitted to log revenue. That choice is deliberate:

* it trains in milliseconds on a laptop, with no GPU and no deep learning;
* fitting in log space makes the seasonality multiplicative and the forecast
  non-negative by construction;
* every future day's features are known in advance, so there is no recursive
  error accumulation from feeding predictions back in as inputs.

The model is backtested on a held-out tail before it is trusted, and the error it
made there becomes the uncertainty band shown to the user.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error

from ..config import get_settings
from ..utils.helpers import clean_number, direction_of, percent_change, safe_divide

HOLDOUT_DAYS = 28
CONFIDENCE_Z = 1.28  # ~80% interval, honest about a short-horizon forecast


class InsufficientHistoryError(ValueError):
    """Raised when there is not enough history to fit a credible model."""


def daily_series(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse order lines into a gap-free daily series."""
    if frame.empty:
        return pd.DataFrame(columns=["date", "revenue", "orders", "units"])

    daily = (
        frame.set_index("order_date")
        .resample("D")
        .agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"), units=("quantity", "sum"))
        .reset_index()
        .rename(columns={"order_date": "date"})
    )
    return daily.fillna({"revenue": 0.0, "orders": 0, "units": 0})


def _features(dates: pd.Series, origin: pd.Timestamp) -> pd.DataFrame:
    """Calendar features: linear trend, weekday effect, annual seasonal cycle."""
    days = (dates - origin).dt.days.astype(float)
    features = pd.DataFrame({"trend": days / 365.0})

    weekday = dates.dt.weekday
    for index in range(1, 7):  # Monday is the reference level
        features[f"weekday_{index}"] = (weekday == index).astype(float)

    day_of_year = dates.dt.dayofyear.astype(float)
    for harmonic in (1, 2):
        angle = 2.0 * np.pi * harmonic * day_of_year / 365.25
        features[f"annual_sin_{harmonic}"] = np.sin(angle)
        features[f"annual_cos_{harmonic}"] = np.cos(angle)

    features["month_start"] = (dates.dt.day <= 3).astype(float)
    features["month_end"] = (dates.dt.day >= 27).astype(float)
    return features


RECENCY_HALF_LIFE_DAYS = 180.0


def _recency_weights(dates: pd.Series) -> np.ndarray:
    """Weight recent days more heavily when fitting.

    Two years of history is enough to learn the annual shape, but the level and
    the trend that matter for next fortnight are the ones from recent months. An
    exponential decay lets the model use all the history without being anchored
    to the business as it was two years ago.
    """
    age_days = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    return np.power(0.5, age_days / RECENCY_HALF_LIFE_DAYS)


def _fit(history: pd.DataFrame, column: str, origin: pd.Timestamp) -> tuple[Ridge, float]:
    """Fit in log space and return the model with its smearing correction.

    Exponentiating a log-space prediction gives the median, not the mean. Daily
    retail revenue is right-skewed - a handful of large wholesale orders pull the
    average well above the typical day - so the naive back-transform forecasts
    consistently below what the business will actually bank. Duan's smearing
    estimator corrects for that using the model's own training residuals, weighted
    the same way the fit was.
    """
    features = _features(history["date"], origin)
    target = np.log1p(history[column].clip(lower=0))
    weights = _recency_weights(history["date"])

    model = Ridge(alpha=1.0)
    model.fit(features, target, sample_weight=weights)

    residuals = target - model.predict(features)
    smearing = float(np.average(np.exp(residuals), weights=weights))
    return model, smearing


def _predict(model: Ridge, smearing: float, dates: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    raw = np.expm1(model.predict(_features(dates, origin)))
    return np.clip((raw + 1.0) * smearing - 1.0, a_min=0.0, a_max=None)


def _backtest(history: pd.DataFrame, origin: pd.Timestamp) -> dict:
    """Fit on everything but the last few weeks, then score on those weeks."""
    if len(history) < HOLDOUT_DAYS * 3:
        return {"mape_pct": None, "residual_log_std": 0.35, "holdout_days": 0}

    train = history.iloc[:-HOLDOUT_DAYS]
    test = history.iloc[-HOLDOUT_DAYS:]
    model, smearing = _fit(train, "revenue", origin)
    predicted = _predict(model, smearing, test["date"], origin)

    actual = test["revenue"].to_numpy(dtype=float)
    scoreable = actual > 0
    mape = (
        float(mean_absolute_percentage_error(actual[scoreable], predicted[scoreable]) * 100)
        if scoreable.any()
        else None
    )
    residual_std = float(
        np.std(np.log1p(actual[scoreable]) - np.log1p(predicted[scoreable]))
        if scoreable.any()
        else 0.35
    )
    bias = percent_change(float(predicted.sum()), float(actual.sum()))
    return {
        "mape_pct": clean_number(mape) if mape is not None else None,
        "residual_log_std": max(residual_std, 0.05),
        "holdout_days": int(HOLDOUT_DAYS),
        "holdout_total_bias_pct": bias,
    }


def forecast_sales(frame: pd.DataFrame, horizon_days: int | None = None) -> dict:
    """Forecast revenue, orders and units for the days after the data ends."""
    settings = get_settings().analysis
    # An explicit 0 is a caller asking for the smallest horizon, not asking for
    # the default, so test for None rather than falsiness.
    requested = settings.forecast_horizon_days if horizon_days is None else horizon_days
    horizon_days = max(1, min(int(requested), 60))

    history = daily_series(frame)
    if history.empty or len(history) < settings.min_history_days:
        raise InsufficientHistoryError(
            "There is not enough historical data to make a reliable forecast. "
            f"At least {settings.min_history_days} days of trading history are needed, "
            f"and this selection has {len(history)}."
        )

    origin = history["date"].min()
    diagnostics = _backtest(history, origin)

    future_dates = pd.Series(
        pd.date_range(history["date"].max() + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    )

    forecast = pd.DataFrame({"date": future_dates})
    for column in ("revenue", "orders", "units"):
        model, smearing = _fit(history, column, origin)
        forecast[f"forecast_{column}"] = _predict(model, smearing, future_dates, origin)

    spread = CONFIDENCE_Z * diagnostics["residual_log_std"]
    forecast["revenue_lower"] = (forecast["forecast_revenue"] * np.exp(-spread)).clip(lower=0.0)
    forecast["revenue_upper"] = forecast["forecast_revenue"] * np.exp(spread)
    forecast["weekday"] = forecast["date"].dt.day_name()

    # Compare the forecast with the same number of days immediately before it.
    recent = history.tail(horizon_days)
    expected_revenue = float(forecast["forecast_revenue"].sum())
    expected_units = float(forecast["forecast_units"].sum())
    expected_orders = float(forecast["forecast_orders"].sum())
    recent_revenue = float(recent["revenue"].sum())
    change = percent_change(expected_revenue, recent_revenue)

    by_weekday = (
        forecast.groupby("weekday")["forecast_revenue"].mean().sort_values(ascending=False)
    )
    strongest_days = by_weekday.head(2).index.tolist()
    weekend_share = safe_divide(
        float(forecast.loc[forecast["date"].dt.weekday >= 4, "forecast_revenue"].sum()),
        expected_revenue,
    ) * 100

    records = [
        {
            "date": row["date"].date().isoformat(),
            "weekday": row["weekday"],
            "forecast_revenue": clean_number(row["forecast_revenue"]),
            "forecast_orders": clean_number(row["forecast_orders"], 1),
            "forecast_units": clean_number(row["forecast_units"], 1),
            "revenue_lower": clean_number(row["revenue_lower"]),
            "revenue_upper": clean_number(row["revenue_upper"]),
        }
        for _, row in forecast.iterrows()
    ]

    return {
        "available": True,
        "method": "Ridge regression on trend, weekday and annual seasonality (log scale)",
        "horizon_days": horizon_days,
        "history_days": int(len(history)),
        "forecast_start": records[0]["date"],
        "forecast_end": records[-1]["date"],
        "expected_revenue": clean_number(expected_revenue),
        "expected_units": clean_number(expected_units, 0),
        "expected_orders": clean_number(expected_orders, 0),
        "expected_daily_revenue": clean_number(safe_divide(expected_revenue, horizon_days)),
        "previous_period_revenue": clean_number(recent_revenue),
        "change_vs_previous_pct": change,
        "demand_direction": direction_of(change, flat_band=3.0),
        "strongest_days": strongest_days,
        "weekend_revenue_share_pct": clean_number(weekend_share),
        "accuracy_mape_pct": diagnostics["mape_pct"],
        "backtest_days": diagnostics["holdout_days"],
        "backtest_total_bias_pct": diagnostics.get("holdout_total_bias_pct"),
        "confidence_interval_pct": 80,
        "daily_forecast": records,
    }


def seasonal_expectation(
    series: pd.DataFrame, value_column: str = "revenue", period_column: str = "period"
) -> pd.DataFrame:
    """Fit trend plus annual seasonality and return what each period should have been.

    This is the same idea as the forecast, pointed backwards: once the underlying
    trend and the time of year are accounted for, whatever is left over is the
    part of a period that the calendar does not explain. That residual is what
    makes an anomaly worth a manager's attention - a quiet week in January is
    just January, a quiet week that the model expected to be busy is an event.
    """
    working = series.dropna(subset=[value_column]).reset_index(drop=True)
    if len(working) < 30:
        return pd.DataFrame()

    periods = pd.to_datetime(working[period_column])
    days = (periods - periods.min()).dt.days.astype(float)
    features = pd.DataFrame({"trend": days / 365.0})
    day_of_year = periods.dt.dayofyear.astype(float)
    for harmonic in (1, 2, 3):
        angle = 2.0 * np.pi * harmonic * day_of_year / 365.25
        features[f"annual_sin_{harmonic}"] = np.sin(angle)
        features[f"annual_cos_{harmonic}"] = np.cos(angle)

    target = np.log(working[value_column].clip(lower=1.0))
    model = Ridge(alpha=1.0).fit(features, target)
    fitted = model.predict(features)
    residual = target - fitted
    spread = float(residual.std())

    return working.assign(
        expected_value=np.exp(fitted).round(2),
        residual_log=residual.round(4),
        z_score=(residual / spread).round(2) if spread > 0 else 0.0,
    )


def forecast_frame(forecast: dict) -> pd.DataFrame:
    """The daily forecast as a frame, for charting."""
    if not forecast.get("available"):
        return pd.DataFrame()
    frame = pd.DataFrame(forecast["daily_forecast"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def business_message(forecast: dict) -> str:
    """Translate the forecast into a sentence a manager can act on."""
    if not forecast.get("available"):
        return "There is not enough history to project the next few weeks."

    direction = forecast["demand_direction"]
    horizon = forecast["horizon_days"]
    change = forecast.get("change_vs_previous_pct")
    strongest = forecast.get("strongest_days") or []

    if direction == "increasing":
        opening = f"Demand is expected to rise over the next {horizon} days"
    elif direction == "decreasing":
        opening = f"Demand is expected to soften over the next {horizon} days"
    else:
        opening = f"Demand is expected to hold steady over the next {horizon} days"

    if change is not None:
        opening += f" ({change:+.1f}% against the {horizon} days just ended)"

    if strongest:
        day_text = strongest[0] if len(strongest) == 1 else f"{strongest[0]} and {strongest[1]}"
        opening += f", with the strongest trading on {day_text}"

    return opening + "."


def forecast_snapshot(frame: pd.DataFrame, horizon_days: int | None = None) -> dict:
    """Forecast payload for the agent, with a friendly failure instead of an error."""
    try:
        forecast = forecast_sales(frame, horizon_days)
    except InsufficientHistoryError as error:
        return {"available": False, "reason": str(error)}
    forecast["message"] = business_message(forecast)
    return forecast
