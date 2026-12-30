"""Small shared helpers: safe arithmetic, period splitting and formatting.

Everything the agents and the dashboard both need to do the same way lives here,
so a growth rate shown on a chart is computed by the same code that produced the
number an agent quotes.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import pandas as pd

CURRENCY_SYMBOL = "$"


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that returns a default instead of raising or producing inf/nan."""
    try:
        if denominator in (0, None) or (isinstance(denominator, float) and math.isclose(denominator, 0.0)):
            return default
        value = float(numerator) / float(denominator)
    except (TypeError, ValueError, ZeroDivisionError):
        return default
    if math.isnan(value) or math.isinf(value):
        return default
    return value


def percent_change(current: float, previous: float) -> float | None:
    """Percentage change, or None when there is no meaningful baseline."""
    if previous is None or current is None:
        return None
    if previous == 0 or (isinstance(previous, float) and math.isclose(previous, 0.0)):
        return None
    return round(((float(current) - float(previous)) / abs(float(previous))) * 100.0, 2)


def direction_of(change_pct: float | None, flat_band: float = 2.0) -> str:
    """Turn a percentage change into a word a business reader can act on."""
    if change_pct is None:
        return "unclear"
    if change_pct > flat_band:
        return "increasing"
    if change_pct < -flat_band:
        return "decreasing"
    return "stable"


def clean_number(value: Any, digits: int = 2) -> float:
    """Coerce anything numeric-ish to a rounded float, mapping nan/inf to 0.0."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(number) or math.isinf(number):
        return 0.0
    return round(number, digits)


def split_periods(
    frame: pd.DataFrame, window_days: int, date_column: str = "order_date"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a frame into the most recent window and the window before it.

    Used for every like-for-like comparison, so 'compared with the previous
    period' always means the same thing.
    """
    if frame.empty:
        return frame, frame

    end = frame[date_column].max()
    current_start = end - pd.Timedelta(days=window_days - 1)
    previous_start = current_start - pd.Timedelta(days=window_days)

    current = frame[frame[date_column] >= current_start]
    previous = frame[(frame[date_column] >= previous_start) & (frame[date_column] < current_start)]
    return current, previous


def year_over_year_periods(
    frame: pd.DataFrame, window_days: int, date_column: str = "order_date"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into the most recent window and the same window one year earlier.

    Retail is seasonal, so a like-for-like read often means 'against last year',
    not 'against the previous quarter'. Returns an empty comparison frame when the
    history does not reach back far enough to make the comparison honest.
    """
    if frame.empty:
        return frame, frame.iloc[0:0]

    end = frame[date_column].max()
    current_start = end - pd.Timedelta(days=window_days - 1)
    prior_end = end - pd.DateOffset(years=1)
    prior_start = prior_end - pd.Timedelta(days=window_days - 1)

    current = frame[frame[date_column] >= current_start]
    if frame[date_column].min() > prior_start:
        return current, frame.iloc[0:0]

    prior = frame[(frame[date_column] >= prior_start) & (frame[date_column] <= prior_end)]
    return current, prior


def records(frame: pd.DataFrame, digits: int = 2) -> list[dict]:
    """Convert a frame to plain dictionaries that are safe to hand to an LLM."""
    if frame.empty:
        return []
    rounded = frame.copy()
    for column in rounded.select_dtypes(include="number").columns:
        rounded[column] = rounded[column].astype(float).round(digits)
    for column in rounded.select_dtypes(include=["datetime", "datetimetz"]).columns:
        rounded[column] = rounded[column].dt.strftime("%Y-%m-%d")
    return rounded.replace({pd.NA: None}).to_dict(orient="records")


def format_currency(value: float, digits: int = 0) -> str:
    return f"{CURRENCY_SYMBOL}{value:,.{digits}f}"


def format_compact_currency(value: float) -> str:
    """Money at a glance: $1.2M, $340.5K, $812."""
    number = float(value or 0.0)
    sign = "-" if number < 0 else ""
    number = abs(number)
    if number >= 1_000_000:
        return f"{sign}{CURRENCY_SYMBOL}{number / 1_000_000:.2f}M"
    if number >= 1_000:
        return f"{sign}{CURRENCY_SYMBOL}{number / 1_000:.1f}K"
    return f"{sign}{CURRENCY_SYMBOL}{number:,.0f}"


def format_percent(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value:.{digits}f}%"


def format_number(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}"


def titled_list(values: Iterable[str], limit: int = 3) -> str:
    """Join names into readable prose: 'A, B and C'."""
    items = [str(value) for value in values][:limit]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" and {items[-1]}"
