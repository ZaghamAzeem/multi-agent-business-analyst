"""Cached access to the expensive analyses.

Streamlit re-runs the whole script on every widget interaction, so the insight
engine, the health score and the forecast would each be recomputed when a user
does nothing more than open a filter dropdown - about a second and a half of work
for no change in the answer.

The cache key is the `Filters` object rather than the dataframe. Filters is a
frozen dataclass of scalars and tuples, so it hashes cheaply and exactly
describes the slice being analysed; hashing 33,000 rows to discover the same
thing would defeat the point.
"""

from __future__ import annotations

import streamlit as st

from ..analytics.forecasting import forecast_snapshot
from ..analytics.insights import build_insights, business_health
from ..data_access import Filters, get_orders

CACHE_SECONDS = 900


@st.cache_data(show_spinner=False, ttl=CACHE_SECONDS)
def insight_cards(filters: Filters) -> list[dict]:
    """The prioritised findings for a slice of the business."""
    return [insight.as_dict() for insight in build_insights(get_orders(filters))]


@st.cache_data(show_spinner=False, ttl=CACHE_SECONDS)
def health(filters: Filters) -> dict:
    """The business health score and the components behind it."""
    return business_health(get_orders(filters))


@st.cache_data(show_spinner=False, ttl=CACHE_SECONDS)
def forecast(filters: Filters, horizon_days: int) -> dict:
    """The demand forecast for a slice of the business."""
    return forecast_snapshot(get_orders(filters), horizon_days)
