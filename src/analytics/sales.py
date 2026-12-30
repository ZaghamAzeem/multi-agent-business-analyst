"""Sales analytics: volume, trend, mix and momentum.

Pure pandas. No LLM, no Streamlit - these functions are what the dashboard draws
and what the Sales Analyst agent calls through its tools, so both always agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import get_settings
from ..data_access import resolve_dimension
from ..utils.helpers import (
    clean_number,
    direction_of,
    percent_change,
    records,
    safe_divide,
    split_periods,
    year_over_year_periods,
)

FREQUENCY_ALIASES = {"daily": "D", "weekly": "W", "monthly": "MS", "d": "D", "w": "W", "m": "MS"}

# The last day each resampled bucket covers. Used to recognise, and drop, a
# bucket the data only partly fills.
BUCKET_END = {
    "W": lambda periods: periods + pd.Timedelta(days=6),
    "MS": lambda periods: periods + pd.offsets.MonthEnd(0),
}


def _totals(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"revenue": 0.0, "profit": 0.0, "cost": 0.0, "orders": 0, "units": 0, "lines": 0}
    return {
        "revenue": clean_number(frame["revenue"].sum()),
        "profit": clean_number(frame["profit"].sum()),
        "cost": clean_number(frame["cost"].sum()),
        "orders": int(frame["order_id"].nunique()),
        "units": int(frame["quantity"].sum()),
        "lines": int(len(frame)),
    }


def sales_metrics(frame: pd.DataFrame, window_days: int | None = None) -> dict:
    """Headline sales figures plus like-for-like growth against the prior window."""
    window_days = window_days or get_settings().analysis.comparison_window_days
    totals = _totals(frame)

    if frame.empty:
        return {
            **totals,
            "average_order_value": 0.0,
            "units_per_order": 0.0,
            "comparison_window_days": window_days,
            "revenue_growth_vs_previous_period_pct": None,
            "orders_growth_vs_previous_period_pct": None,
            "units_growth_vs_previous_period_pct": None,
            "trend_direction": "unclear",
            "current_period_revenue": 0.0,
            "previous_period_revenue": 0.0,
        }

    current, previous = split_periods(frame, window_days)
    current_totals, previous_totals = _totals(current), _totals(previous)
    revenue_growth = percent_change(current_totals["revenue"], previous_totals["revenue"])

    # Retail is seasonal, so the prior-quarter comparison is reported alongside
    # the same window a year earlier rather than instead of it.
    yoy_current, yoy_prior = year_over_year_periods(frame, window_days)
    yoy_totals = _totals(yoy_prior)
    yoy_growth = (
        percent_change(_totals(yoy_current)["revenue"], yoy_totals["revenue"])
        if not yoy_prior.empty
        else None
    )

    return {
        **totals,
        "average_order_value": clean_number(safe_divide(totals["revenue"], totals["orders"])),
        "units_per_order": clean_number(safe_divide(totals["units"], totals["orders"])),
        "comparison_window_days": window_days,
        "revenue_growth_vs_previous_period_pct": revenue_growth,
        "orders_growth_vs_previous_period_pct": percent_change(current_totals["orders"], previous_totals["orders"]),
        "units_growth_vs_previous_period_pct": percent_change(current_totals["units"], previous_totals["units"]),
        "trend_direction": direction_of(revenue_growth),
        "current_period_revenue": current_totals["revenue"],
        "previous_period_revenue": previous_totals["revenue"],
        "current_period_orders": current_totals["orders"],
        "previous_period_orders": previous_totals["orders"],
        "revenue_growth_vs_same_period_last_year_pct": yoy_growth,
        "year_ago_period_revenue": yoy_totals["revenue"],
        # Spelling out what each family of figures covers stops a whole-period
        # total from being reported as a quarterly one, or the other way round.
        "what_these_figures_cover": (
            f"revenue, profit, cost, orders, units and average order value are totals for the "
            f"entire selected period; every '..._vs_previous_period' figure compares the most "
            f"recent {window_days} days with the {window_days} days before that; every "
            f"'..._vs_same_period_last_year' figure compares the most recent {window_days} days "
            f"with the same {window_days} days one year earlier"
        ),
    }


def revenue_timeseries(
    frame: pd.DataFrame, frequency: str = "daily", drop_incomplete: bool = True
) -> pd.DataFrame:
    """Revenue, profit, orders and units aggregated to a calendar frequency.

    Partial buckets at either end are dropped by default. A week or month the
    data only half covers always looks like a collapse in trading, and that
    artefact is the single most common way a resampled chart misleads a reader.
    """
    if frame.empty:
        return pd.DataFrame(columns=["period", "revenue", "profit", "orders", "units"])

    rule = FREQUENCY_ALIASES.get(str(frequency).lower(), "D")
    # Label weekly buckets by the day the week starts. Pandas defaults to the
    # closing Sunday, which reads as the wrong week on a chart axis.
    resample_kwargs = {"label": "left", "closed": "left"} if rule == "W" else {}
    grouped = (
        frame.set_index("order_date")
        .resample(rule, **resample_kwargs)
        .agg(
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "nunique"),
            units=("quantity", "sum"),
        )
        .reset_index()
        .rename(columns={"order_date": "period"})
    )
    grouped["margin_pct"] = (
        grouped["profit"].div(grouped["revenue"].replace(0, np.nan)).mul(100).fillna(0).round(2)
    )

    if drop_incomplete and rule in BUCKET_END and not grouped.empty:
        start, end = frame["order_date"].min(), frame["order_date"].max()
        bucket_ends = BUCKET_END[rule](grouped["period"])
        complete = (grouped["period"] >= start.normalize()) & (bucket_ends <= end.normalize())
        grouped = grouped[complete].reset_index(drop=True)

    return grouped


def breakdown(
    frame: pd.DataFrame,
    dimension: str = "category",
    top_n: int | None = None,
    sort_by: str = "revenue",
) -> pd.DataFrame:
    """Performance of every member of a dimension, ranked."""
    if frame.empty:
        return pd.DataFrame()

    column = resolve_dimension(dimension)
    grouped = (
        frame.groupby(column, observed=True)
        .agg(
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            cost=("cost", "sum"),
            orders=("order_id", "nunique"),
            units=("quantity", "sum"),
            customers=("customer_id", "nunique"),
            avg_discount=("discount", "mean"),
        )
        .reset_index()
        .rename(columns={column: "name"})
    )
    grouped["margin_pct"] = (
        grouped["profit"].div(grouped["revenue"].replace(0, np.nan)).mul(100).fillna(0)
    )
    total_revenue = grouped["revenue"].sum()
    grouped["revenue_share_pct"] = (
        grouped["revenue"].div(total_revenue).mul(100) if total_revenue else 0.0
    )
    grouped["avg_order_value"] = grouped["revenue"].div(grouped["orders"].replace(0, np.nan)).fillna(0)
    grouped["avg_discount"] = grouped["avg_discount"].mul(100)

    sort_column = sort_by if sort_by in grouped.columns else "revenue"
    grouped = grouped.sort_values(sort_column, ascending=False).reset_index(drop=True)
    return grouped.head(top_n) if top_n else grouped


def growth_by_dimension(
    frame: pd.DataFrame,
    dimension: str = "category",
    window_days: int | None = None,
    basis: str = "previous",
) -> pd.DataFrame:
    """Which members grew and which shrank, comparing two equal windows.

    `basis` chooses what 'previous' means: the window immediately before this one,
    or the same window a year earlier. Year-over-year is the steadier read for a
    seasonal business, and falls back to the prior window when the history does
    not reach back far enough.
    """
    if frame.empty:
        return pd.DataFrame()

    window_days = window_days or get_settings().analysis.comparison_window_days
    column = resolve_dimension(dimension)

    if basis == "year":
        current, previous = year_over_year_periods(frame, window_days)
        if previous.empty:
            current, previous = split_periods(frame, window_days)
            basis = "previous"
    else:
        current, previous = split_periods(frame, window_days)

    current_totals = current.groupby(column, observed=True).agg(
        current_revenue=("revenue", "sum"), current_profit=("profit", "sum")
    )
    previous_totals = previous.groupby(column, observed=True).agg(
        previous_revenue=("revenue", "sum"), previous_profit=("profit", "sum")
    )

    merged = current_totals.join(previous_totals, how="outer").fillna(0.0).reset_index()
    merged = merged.rename(columns={column: "name"})
    merged["revenue_change"] = merged["current_revenue"] - merged["previous_revenue"]
    merged["revenue_growth_pct"] = merged.apply(
        lambda row: percent_change(row["current_revenue"], row["previous_revenue"]), axis=1
    )
    merged["profit_growth_pct"] = merged.apply(
        lambda row: percent_change(row["current_profit"], row["previous_profit"]), axis=1
    )
    merged["direction"] = merged["revenue_growth_pct"].apply(direction_of)
    merged["window_days"] = window_days
    merged["comparison_basis"] = (
        "the same period last year" if basis == "year" else "the previous period"
    )
    return merged.sort_values("revenue_change", ascending=False).reset_index(drop=True)


def top_products(frame: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    limit = limit or get_settings().analysis.top_n
    return breakdown(frame, "product", top_n=limit, sort_by="revenue")


def declining_products(frame: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    """Products losing the most revenue, restricted to ones that still matter."""
    limit = limit or get_settings().analysis.top_n
    growth = growth_by_dimension(frame, "product")
    if growth.empty:
        return growth
    # Ignore products too small for a swing to be meaningful.
    floor = growth["previous_revenue"].quantile(0.5)
    material = growth[growth["previous_revenue"] >= max(floor, 1.0)]
    falling = material[material["revenue_change"] < 0]
    return falling.sort_values("revenue_change").head(limit).reset_index(drop=True)


def weekday_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Average trading by day of week - the rhythm staffing decisions hang on."""
    if frame.empty:
        return pd.DataFrame()

    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily = (
        frame.groupby(frame["order_date"].dt.normalize())
        .agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"))
        .reset_index()
    )
    daily["weekday"] = daily["order_date"].dt.day_name()
    profile = (
        daily.groupby("weekday")
        .agg(avg_revenue=("revenue", "mean"), avg_orders=("orders", "mean"), days=("revenue", "size"))
        .reindex(order)
        .dropna()
        .reset_index()
    )
    overall = profile["avg_revenue"].mean()
    profile["index_vs_average"] = profile["avg_revenue"].div(overall).mul(100).round(1) if overall else 0
    return profile


def monthly_seasonality(frame: pd.DataFrame) -> pd.DataFrame:
    """Average revenue by calendar month, pooled across years."""
    if frame.empty:
        return pd.DataFrame()

    keys = frame["order_date"]
    monthly = (
        frame.groupby([keys.dt.year.rename("year"), keys.dt.month.rename("month")])["revenue"]
        .sum()
        .rename("revenue")
        .reset_index()
    )
    profile = monthly.groupby("month")["revenue"].mean().reset_index(name="avg_revenue")
    profile["month_name"] = pd.to_datetime(profile["month"], format="%m").dt.strftime("%b")
    overall = profile["avg_revenue"].mean()
    profile["index_vs_average"] = profile["avg_revenue"].div(overall).mul(100).round(1) if overall else 0
    return profile


def detect_anomalies(
    frame: pd.DataFrame, z_threshold: float | None = None, granularity: str = "weekly"
) -> pd.DataFrame:
    """Periods whose revenue is far from the local trend.

    Two choices make this report business events rather than noise. The baseline
    is a centred rolling *median* with a median-absolute-deviation scale, so one
    large wholesale order cannot inflate the baseline it is then measured against.
    And the default granularity is weekly, because a single quiet Tuesday is not
    something a manager can act on, whereas a quiet week is.
    """
    if frame.empty:
        return pd.DataFrame()

    from .forecasting import seasonal_expectation

    z_threshold = z_threshold or get_settings().analysis.anomaly_z_threshold
    weekly = granularity.lower().startswith("w")
    series = revenue_timeseries(frame, granularity)
    if series.empty:
        return pd.DataFrame()

    scored = seasonal_expectation(series, "revenue", "period")
    if scored.empty:
        return pd.DataFrame()

    scored = scored.rename(columns={"expected_value": "expected_revenue"})
    scored["deviation"] = (scored["revenue"] - scored["expected_revenue"]).round(2)

    flagged = scored[scored["z_score"].abs() >= z_threshold].copy()
    if flagged.empty:
        return pd.DataFrame()

    flagged["kind"] = np.where(flagged["z_score"] > 0, "unusually strong", "unusually weak")
    flagged["deviation_pct"] = (
        flagged["deviation"].div(flagged["expected_revenue"].replace(0, np.nan)).mul(100).round(1)
    )
    flagged["granularity"] = "week" if weekly else "day"
    return (
        flagged[
            [
                "period",
                "granularity",
                "revenue",
                "expected_revenue",
                "deviation",
                "deviation_pct",
                "z_score",
                "kind",
            ]
        ]
        .sort_values("period")
        .reset_index(drop=True)
    )


def sales_snapshot(frame: pd.DataFrame) -> dict:
    """Everything the Sales Analyst agent needs in one serialisable payload."""
    settings = get_settings().analysis
    metrics = sales_metrics(frame)
    category_growth = growth_by_dimension(frame, "category")
    region_growth = growth_by_dimension(frame, "region")

    return {
        "metrics": metrics,
        "by_category": records(breakdown(frame, "category")),
        "by_region": records(breakdown(frame, "region")),
        "by_channel": records(breakdown(frame, "channel")),
        "top_products": records(top_products(frame, settings.top_n)),
        "declining_products": records(declining_products(frame, 5)),
        "category_growth": records(category_growth),
        "region_growth": records(region_growth),
        "weekday_profile": records(weekday_profile(frame)),
        "anomalies": records(detect_anomalies(frame)),
    }
