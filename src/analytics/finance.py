"""Financial analytics: profitability, margin and the cost of discounting.

The recurring point this module exists to make is that revenue and profit are
different questions. A category can lead on sales and still be one of the worst
uses of working capital.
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

DISCOUNT_BANDS = [
    (0.0, 0.0001, "No discount"),
    (0.0001, 0.05, "Up to 5%"),
    (0.05, 0.10, "5-10%"),
    (0.10, 0.20, "10-20%"),
    (0.20, 0.30, "20-30%"),
    (0.30, 1.01, "Over 30%"),
]


def financial_metrics(frame: pd.DataFrame, window_days: int | None = None) -> dict:
    """Revenue, cost, profit, margin and average order value, with momentum."""
    window_days = window_days or get_settings().analysis.comparison_window_days
    if frame.empty:
        return {
            "revenue": 0.0,
            "cost": 0.0,
            "profit": 0.0,
            "margin_pct": 0.0,
            "average_order_value": 0.0,
            "profit_per_order": 0.0,
            "orders": 0,
            "revenue_growth_vs_previous_period_pct": None,
            "profit_growth_vs_previous_period_pct": None,
            "margin_change_vs_previous_period_pts": None,
            "current_margin_pct": 0.0,
            "previous_margin_pct": 0.0,
            "margin_direction": "unclear",
            "discount_given": 0.0,
            "discount_share_of_gross_pct": 0.0,
            "avg_discount_pct": 0.0,
            "comparison_window_days": window_days,
        }

    revenue = float(frame["revenue"].sum())
    cost = float(frame["cost"].sum())
    profit = float(frame["profit"].sum())
    orders = int(frame["order_id"].nunique())

    # Money handed back as discount, measured against the undiscounted list value.
    gross = float((frame["unit_price"] * frame["quantity"]).sum())
    discount_given = gross - revenue

    current, previous = split_periods(frame, window_days)
    current_revenue, current_profit = float(current["revenue"].sum()), float(current["profit"].sum())
    previous_revenue, previous_profit = (
        float(previous["revenue"].sum()),
        float(previous["profit"].sum()),
    )
    current_margin = safe_divide(current_profit, current_revenue) * 100
    previous_margin = safe_divide(previous_profit, previous_revenue) * 100
    margin_change = (
        clean_number(current_margin - previous_margin) if previous_revenue and current_revenue else None
    )

    yoy_current, yoy_prior = year_over_year_periods(frame, window_days)
    yoy_revenue = float(yoy_prior["revenue"].sum()) if not yoy_prior.empty else 0.0
    yoy_profit = float(yoy_prior["profit"].sum()) if not yoy_prior.empty else 0.0
    yoy_margin = safe_divide(yoy_profit, yoy_revenue) * 100 if not yoy_prior.empty else None

    return {
        "revenue": clean_number(revenue),
        "cost": clean_number(cost),
        "profit": clean_number(profit),
        "margin_pct": clean_number(safe_divide(profit, revenue) * 100),
        "average_order_value": clean_number(safe_divide(revenue, orders)),
        "profit_per_order": clean_number(safe_divide(profit, orders)),
        "orders": orders,
        "revenue_growth_vs_previous_period_pct": percent_change(current_revenue, previous_revenue),
        "profit_growth_vs_previous_period_pct": percent_change(current_profit, previous_profit),
        "margin_change_vs_previous_period_pts": margin_change,
        "current_margin_pct": clean_number(current_margin),
        "previous_margin_pct": clean_number(previous_margin),
        "margin_direction": direction_of(margin_change, flat_band=0.5),
        "discount_given": clean_number(discount_given),
        "discount_share_of_gross_pct": clean_number(safe_divide(discount_given, gross) * 100),
        "avg_discount_pct": clean_number(frame["discount"].mean() * 100),
        "comparison_window_days": window_days,
        "revenue_growth_vs_same_period_last_year_pct": (
            percent_change(float(yoy_current["revenue"].sum()), yoy_revenue)
            if not yoy_prior.empty
            else None
        ),
        "profit_growth_vs_same_period_last_year_pct": (
            percent_change(float(yoy_current["profit"].sum()), yoy_profit)
            if not yoy_prior.empty
            else None
        ),
        "year_ago_margin_pct": clean_number(yoy_margin) if yoy_margin is not None else None,
        # Spelling out what each family of figures covers stops a whole-period
        # total from being reported as a quarterly one, or the other way round.
        "what_these_figures_cover": (
            f"revenue, cost, profit, margin and average order value are totals for the entire "
            f"selected period; every '..._vs_previous_period' figure compares the most recent "
            f"{window_days} days with the {window_days} days before that; every "
            f"'..._vs_same_period_last_year' figure compares the most recent {window_days} days "
            f"with the same {window_days} days one year earlier"
        ),
    }


def profitability_by(frame: pd.DataFrame, dimension: str = "category") -> pd.DataFrame:
    """Rank a dimension by profit, and show where sales and profit disagree."""
    if frame.empty:
        return pd.DataFrame()

    column = resolve_dimension(dimension)
    grouped = (
        frame.groupby(column, observed=True)
        .agg(
            revenue=("revenue", "sum"),
            cost=("cost", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "nunique"),
            units=("quantity", "sum"),
            avg_discount=("discount", "mean"),
        )
        .reset_index()
        .rename(columns={column: "name"})
    )
    grouped["margin_pct"] = (
        grouped["profit"].div(grouped["revenue"].replace(0, np.nan)).mul(100).fillna(0)
    )
    grouped["avg_discount"] = grouped["avg_discount"].mul(100)

    total_revenue, total_profit = grouped["revenue"].sum(), grouped["profit"].sum()
    grouped["revenue_share_pct"] = (
        grouped["revenue"].div(total_revenue).mul(100) if total_revenue else 0.0
    )
    grouped["profit_share_pct"] = (
        grouped["profit"].div(total_profit).mul(100) if total_profit else 0.0
    )
    # Positive means the line contributes more profit than its sales share implies.
    grouped["contribution_gap_pts"] = grouped["profit_share_pct"] - grouped["revenue_share_pct"]
    return grouped.sort_values("profit", ascending=False).reset_index(drop=True)


def discount_impact(frame: pd.DataFrame) -> pd.DataFrame:
    """What each depth of discounting actually buys in volume and costs in margin."""
    if frame.empty:
        return pd.DataFrame()

    working = frame.copy()
    labels = [band[2] for band in DISCOUNT_BANDS]
    edges = [band[0] for band in DISCOUNT_BANDS] + [DISCOUNT_BANDS[-1][1]]
    working["band"] = pd.cut(
        working["discount"], bins=edges, labels=labels, include_lowest=True, right=False
    )

    grouped = (
        working.groupby("band", observed=False)
        .agg(
            lines=("revenue", "size"),
            units=("quantity", "sum"),
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            avg_units_per_line=("quantity", "mean"),
            avg_discount=("discount", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["lines"] > 0].copy()
    grouped["margin_pct"] = (
        grouped["profit"].div(grouped["revenue"].replace(0, np.nan)).mul(100).fillna(0)
    )
    grouped["avg_discount"] = grouped["avg_discount"].mul(100)
    total_revenue = grouped["revenue"].sum()
    grouped["revenue_share_pct"] = (
        grouped["revenue"].div(total_revenue).mul(100) if total_revenue else 0.0
    )
    grouped["band"] = grouped["band"].astype(str)
    return grouped.reset_index(drop=True)


def promotional_lift(frame: pd.DataFrame) -> dict:
    """Compare trading on campaign days with trading on ordinary days.

    Basket size and campaign traffic are different questions, and conflating them
    is the usual way discount analysis goes wrong: a promotion that does not make
    each customer buy more can still be worth running if it brings more customers
    through the door. This measures the door.
    """
    if frame.empty or "promotion" not in frame.columns:
        return {"available": False, "reason": "No campaign information is recorded in this data."}

    working = frame.copy()
    working["on_campaign"] = working["promotion"].astype(str).str.strip() != ""
    if not working["on_campaign"].any():
        return {"available": False, "reason": "No promotional campaigns fall inside this selection."}

    daily = (
        working.groupby([working["order_date"].dt.normalize(), "on_campaign"])
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"))
        .reset_index()
    )
    campaign_days = daily[daily["on_campaign"]]
    normal_days = daily[~daily["on_campaign"]]
    if campaign_days.empty or normal_days.empty:
        return {"available": False, "reason": "Not enough campaign and non-campaign days to compare."}

    campaign_revenue = float(campaign_days["revenue"].mean())
    normal_revenue = float(normal_days["revenue"].mean())
    campaign_margin = safe_divide(campaign_days["profit"].sum(), campaign_days["revenue"].sum()) * 100
    normal_margin = safe_divide(normal_days["profit"].sum(), normal_days["revenue"].sum()) * 100

    return {
        "available": True,
        "campaign_days": int(len(campaign_days)),
        "normal_days": int(len(normal_days)),
        "avg_daily_revenue_on_campaign": clean_number(campaign_revenue),
        "avg_daily_revenue_off_campaign": clean_number(normal_revenue),
        "revenue_lift_pct": percent_change(campaign_revenue, normal_revenue),
        "orders_lift_pct": percent_change(
            float(campaign_days["orders"].mean()), float(normal_days["orders"].mean())
        ),
        "campaign_margin_pct": clean_number(campaign_margin),
        "normal_margin_pct": clean_number(normal_margin),
        "margin_cost_pts": clean_number(normal_margin - campaign_margin),
        "campaigns": sorted(
            {name for name in working.loc[working["on_campaign"], "promotion"].unique() if name}
        ),
    }


def discount_effectiveness(frame: pd.DataFrame) -> dict:
    """Does discounting move enough extra business to pay for the margin given up?"""
    bands = discount_impact(frame)
    if bands.empty or len(bands) < 2:
        return {
            "verdict": "not enough discounting to judge",
            "undiscounted_margin_pct": 0.0,
            "discounted_margin_pct": 0.0,
            "margin_sacrificed_pts": 0.0,
            "volume_uplift_pct": None,
            "discounted_revenue_share_pct": 0.0,
            "promotional_lift": promotional_lift(frame),
        }

    undiscounted = bands[bands["band"] == "No discount"]
    discounted = bands[bands["band"] != "No discount"]

    base_units = float(undiscounted["avg_units_per_line"].mean()) if not undiscounted.empty else 0.0
    discounted_units = float(
        safe_divide((discounted["avg_units_per_line"] * discounted["lines"]).sum(), discounted["lines"].sum())
    )
    base_margin = float(undiscounted["margin_pct"].mean()) if not undiscounted.empty else 0.0
    discounted_margin = safe_divide(discounted["profit"].sum(), discounted["revenue"].sum()) * 100
    uplift = percent_change(discounted_units, base_units)
    sacrificed = base_margin - discounted_margin
    share = safe_divide(discounted["revenue"].sum(), bands["revenue"].sum()) * 100

    lift = promotional_lift(frame)
    traffic_lift = lift.get("orders_lift_pct") if lift.get("available") else None

    # Judge on both levers: does a discount make each basket bigger, and do
    # campaigns bring more baskets in? Either one can justify the margin given up.
    basket_helps = uplift is not None and uplift > 5
    traffic_helps = traffic_lift is not None and traffic_lift > 15
    if uplift is None and traffic_lift is None:
        verdict = "unclear"
    elif (basket_helps or traffic_helps) and sacrificed < 10:
        verdict = "discounts are paying for themselves"
    elif basket_helps or traffic_helps:
        verdict = "campaigns lift volume, but the margin given up is steep"
    else:
        verdict = "discounts are costing more margin than the volume they create"

    return {
        "verdict": verdict,
        "undiscounted_margin_pct": clean_number(base_margin),
        "discounted_margin_pct": clean_number(discounted_margin),
        "margin_sacrificed_pts": clean_number(sacrificed),
        "avg_units_undiscounted": clean_number(base_units),
        "avg_units_discounted": clean_number(discounted_units),
        "volume_uplift_pct": uplift,
        "discounted_revenue_share_pct": clean_number(share),
        "promotional_lift": lift,
    }


def margin_trend(frame: pd.DataFrame, frequency: str = "MS") -> pd.DataFrame:
    """Monthly revenue, cost, profit and margin - the shape of the squeeze."""
    if frame.empty:
        return pd.DataFrame()

    trend = (
        frame.set_index("order_date")
        .resample(frequency)
        .agg(
            revenue=("revenue", "sum"),
            cost=("cost", "sum"),
            profit=("profit", "sum"),
            avg_discount=("discount", "mean"),
        )
        .reset_index()
        .rename(columns={"order_date": "period"})
    )
    trend["margin_pct"] = (
        trend["profit"].div(trend["revenue"].replace(0, np.nan)).mul(100).fillna(0).round(2)
    )
    trend["avg_discount"] = trend["avg_discount"].mul(100).round(2)
    return trend


def high_sales_low_margin(frame: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    """Categories carrying real sales volume on below-average margins."""
    table = profitability_by(frame, "category")
    if table.empty:
        return table
    average_margin = safe_divide(table["profit"].sum(), table["revenue"].sum()) * 100
    flagged = table[
        (table["revenue_share_pct"] >= 10.0) & (table["margin_pct"] < average_margin)
    ].copy()
    flagged["margin_gap_pts"] = flagged["margin_pct"] - average_margin
    return flagged.sort_values("revenue", ascending=False).head(limit).reset_index(drop=True)


def finance_snapshot(frame: pd.DataFrame) -> dict:
    """Everything the Financial Analyst agent needs in one serialisable payload."""
    return {
        "metrics": financial_metrics(frame),
        "by_category": records(profitability_by(frame, "category")),
        "by_product": records(profitability_by(frame, "product").head(10)),
        "by_region": records(profitability_by(frame, "region")),
        "discount_bands": records(discount_impact(frame)),
        "discount_effectiveness": discount_effectiveness(frame),
        "promotional_lift": promotional_lift(frame),
        "margin_trend": records(margin_trend(frame).tail(12)),
        "high_sales_low_margin": records(high_sales_low_margin(frame)),
    }
