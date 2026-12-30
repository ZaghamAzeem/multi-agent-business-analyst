"""The business insight engine.

Everything here is deterministic: given the same data it produces the same
findings, with no model call involved. That matters for two reasons. The
dashboard has to work when no API key is configured, and the agents need a
factual baseline to be checked against rather than a second opinion generated
the same way they were.

Each insight carries the numbers it was derived from, so a claim can always be
traced back to the arithmetic that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from ..utils.helpers import clean_number, format_compact_currency, format_percent
from . import customers as customer_analytics
from . import finance as finance_analytics
from . import forecasting as forecast_analytics
from . import sales as sales_analytics

HIGH_PRIORITY = "High Priority"
MONITOR = "Monitor"
OPPORTUNITY = "Opportunity"

RISK = "risk"
STRENGTH = "strength"
OBSERVATION = "observation"

PRIORITY_RANK = {HIGH_PRIORITY: 0, MONITOR: 1, OPPORTUNITY: 2}


@dataclass
class Insight:
    """A single business finding, with the evidence that produced it."""

    key: str
    headline: str
    detail: str
    kind: str
    priority: str
    metrics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def _revenue_and_profit_divergence(finance_metrics: dict) -> Insight | None:
    """The single most useful thing to notice: sales up, profit down."""
    revenue_growth = finance_metrics.get("revenue_growth_vs_same_period_last_year_pct")
    profit_growth = finance_metrics.get("profit_growth_vs_same_period_last_year_pct")
    if revenue_growth is None or profit_growth is None:
        revenue_growth = finance_metrics.get("revenue_growth_vs_previous_period_pct")
        profit_growth = finance_metrics.get("profit_growth_vs_previous_period_pct")
        basis = "the previous period"
    else:
        basis = "the same period last year"
    if revenue_growth is None or profit_growth is None:
        return None

    gap = revenue_growth - profit_growth
    if gap < 5:
        return None

    if revenue_growth > 0 > profit_growth:
        headline = "Sales are growing but profit is falling"
        priority = HIGH_PRIORITY
    elif gap >= 15:
        headline = "Profit is growing far more slowly than sales"
        priority = HIGH_PRIORITY
    else:
        headline = "Profit is not keeping pace with sales"
        priority = MONITOR

    return Insight(
        key="profit_revenue_divergence",
        headline=headline,
        detail=(
            f"Revenue moved {format_percent(revenue_growth, signed=True)} against {basis} "
            f"while profit moved {format_percent(profit_growth, signed=True)}. "
            f"Margin is {format_percent(finance_metrics.get('current_margin_pct'))} "
            f"against {format_percent(finance_metrics.get('year_ago_margin_pct') or finance_metrics.get('previous_margin_pct'))} then."
        ),
        kind=RISK,
        priority=priority,
        metrics={
            "revenue_growth_vs_previous_period_pct": revenue_growth,
            "profit_growth_vs_previous_period_pct": profit_growth,
            "gap_pts": clean_number(gap),
            "current_margin_pct": finance_metrics.get("current_margin_pct"),
        },
    )


def _margin_pressure(finance_metrics: dict, effectiveness: dict) -> Insight | None:
    change = finance_metrics.get("margin_change_vs_previous_period_pts")
    if change is None or change > -0.5:
        return None

    discount_share = finance_metrics.get("discount_share_of_gross_pct", 0.0)
    detail = (
        f"Profit margin fell {abs(change):.1f} percentage points to "
        f"{format_percent(finance_metrics.get('current_margin_pct'))}. "
        f"Discounts gave back {format_compact_currency(finance_metrics.get('discount_given', 0))}, "
        f"{format_percent(discount_share)} of full-price value."
    )
    if effectiveness.get("verdict"):
        detail += f" On the numbers, {effectiveness['verdict']}."

    return Insight(
        key="margin_pressure",
        headline="Profit margin is under pressure",
        detail=detail,
        kind=RISK,
        priority=HIGH_PRIORITY if change <= -2.0 else MONITOR,
        metrics={
            "margin_change_vs_previous_period_pts": change,
            "current_margin_pct": finance_metrics.get("current_margin_pct"),
            "discount_share_of_gross_pct": discount_share,
        },
    )


def _category_insights(category_growth: pd.DataFrame, profitability: pd.DataFrame) -> list[Insight]:
    insights: list[Insight] = []
    if category_growth.empty or profitability.empty:
        return insights

    margins = profitability.set_index("name")
    falling = category_growth[category_growth["revenue_change"] < 0].sort_values("revenue_change")

    if not falling.empty:
        worst = falling.iloc[0]
        name = worst["name"]
        share = clean_number(margins.loc[name, "revenue_share_pct"]) if name in margins.index else 0.0
        margin = clean_number(margins.loc[name, "margin_pct"]) if name in margins.index else 0.0
        insights.append(
            Insight(
                key=f"category_decline_{name}",
                headline=f"{name} is losing ground",
                detail=(
                    f"{name} revenue fell {format_percent(abs(worst['revenue_growth_pct'] or 0))} "
                    f"({format_compact_currency(abs(worst['revenue_change']))}) against "
                    f"{worst.get('comparison_basis', 'the previous period')}. It is "
                    f"{format_percent(share)} of total sales at a "
                    f"{format_percent(margin)} margin."
                ),
                kind=RISK,
                priority=HIGH_PRIORITY if share >= 15 else MONITOR,
                metrics={
                    "category": name,
                    "revenue_growth_vs_previous_period_pct": worst["revenue_growth_pct"],
                    "revenue_change": clean_number(worst["revenue_change"]),
                    "revenue_share_pct": share,
                    "margin_pct": margin,
                },
            )
        )

    # A category that earns more of the profit than it takes of the sales is where
    # extra volume is worth the most.
    best = profitability.sort_values("contribution_gap_pts", ascending=False).iloc[0]
    if best["contribution_gap_pts"] > 2 and best["margin_pct"] > 0:
        insights.append(
            Insight(
                key=f"category_opportunity_{best['name']}",
                headline=f"{best['name']} earns more than its share",
                detail=(
                    f"{best['name']} is {format_percent(best['revenue_share_pct'])} of sales but "
                    f"{format_percent(best['profit_share_pct'])} of profit, on a "
                    f"{format_percent(best['margin_pct'])} margin. Growing it moves profit "
                    "faster than growing anything else."
                ),
                kind=STRENGTH,
                priority=OPPORTUNITY,
                metrics={
                    "category": best["name"],
                    "margin_pct": clean_number(best["margin_pct"]),
                    "revenue_share_pct": clean_number(best["revenue_share_pct"]),
                    "profit_share_pct": clean_number(best["profit_share_pct"]),
                },
            )
        )

    # And one that takes far more of the sales than it returns in profit.
    worst_gap = profitability.sort_values("contribution_gap_pts").iloc[0]
    if worst_gap["contribution_gap_pts"] < -4 and worst_gap["revenue_share_pct"] >= 8:
        insights.append(
            Insight(
                key=f"category_low_return_{worst_gap['name']}",
                headline=f"{worst_gap['name']} sells well but returns little",
                detail=(
                    f"{worst_gap['name']} takes {format_percent(worst_gap['revenue_share_pct'])} of "
                    f"sales and returns {format_percent(worst_gap['profit_share_pct'])} of profit, on "
                    f"a {format_percent(worst_gap['margin_pct'])} margin with an average discount of "
                    f"{format_percent(worst_gap['avg_discount'])}."
                ),
                kind=RISK,
                priority=HIGH_PRIORITY if worst_gap["contribution_gap_pts"] < -8 else MONITOR,
                metrics={
                    "category": worst_gap["name"],
                    "margin_pct": clean_number(worst_gap["margin_pct"]),
                    "revenue_share_pct": clean_number(worst_gap["revenue_share_pct"]),
                    "profit_share_pct": clean_number(worst_gap["profit_share_pct"]),
                    "avg_discount_pct": clean_number(worst_gap["avg_discount"]),
                },
            )
        )
    return insights


def _region_insights(region_growth: pd.DataFrame) -> list[Insight]:
    if region_growth.empty:
        return []

    insights: list[Insight] = []
    worst = region_growth.sort_values("revenue_change").iloc[0]
    if (worst["revenue_growth_pct"] or 0) < -5:
        insights.append(
            Insight(
                key=f"region_decline_{worst['name']}",
                headline=f"{worst['name']} is underperforming",
                detail=(
                    f"{worst['name']} revenue fell {format_percent(abs(worst['revenue_growth_pct']))} "
                    f"({format_compact_currency(abs(worst['revenue_change']))}) against "
                    f"{worst.get('comparison_basis', 'the previous period')}, the weakest of "
                    "any region."
                ),
                kind=RISK,
                priority=HIGH_PRIORITY if (worst["revenue_growth_pct"] or 0) < -12 else MONITOR,
                metrics={
                    "region": worst["name"],
                    "revenue_growth_vs_previous_period_pct": worst["revenue_growth_pct"],
                    "revenue_change": clean_number(worst["revenue_change"]),
                },
            )
        )

    best = region_growth.iloc[0]
    if (best["revenue_growth_pct"] or 0) > 8:
        insights.append(
            Insight(
                key=f"region_strength_{best['name']}",
                headline=f"{best['name']} is the strongest market",
                detail=(
                    f"{best['name']} grew {format_percent(best['revenue_growth_pct'], signed=True)} "
                    f"and added {format_compact_currency(best['revenue_change'])} of revenue - the "
                    "clearest place to put more inventory and sales effort."
                ),
                kind=STRENGTH,
                priority=OPPORTUNITY,
                metrics={
                    "region": best["name"],
                    "revenue_growth_vs_previous_period_pct": best["revenue_growth_pct"],
                    "revenue_change": clean_number(best["revenue_change"]),
                },
            )
        )
    return insights


def _customer_insights(metrics: dict, segments: pd.DataFrame) -> list[Insight]:
    insights: list[Insight] = []

    concentration = metrics.get("top_decile_revenue_share_pct", 0.0)
    if concentration >= 35:
        insights.append(
            Insight(
                key="customer_concentration",
                headline="Revenue leans heavily on a small group of customers",
                detail=(
                    f"The top 10% of customers produce {format_percent(concentration)} of revenue. "
                    f"Across the base, {format_percent(metrics.get('repeat_rate_pct'))} of customers "
                    "have bought more than once."
                ),
                kind=RISK if concentration >= 50 else OBSERVATION,
                priority=MONITOR,
                metrics={
                    "top_decile_revenue_share_pct": concentration,
                    "repeat_rate_pct": metrics.get("repeat_rate_pct"),
                },
            )
        )

    new_growth = metrics.get("new_customer_growth_vs_previous_period_pct")
    if new_growth is not None and new_growth < -10:
        insights.append(
            Insight(
                key="new_customer_decline",
                headline="Fewer new customers are coming in",
                detail=(
                    f"New customers fell {format_percent(abs(new_growth))} against the previous "
                    f"period, from {metrics.get('new_customers_previous_period', 0):,} to "
                    f"{metrics.get('new_customers_current_period', 0):,}. Today's revenue is "
                    "carried by existing buyers."
                ),
                kind=RISK,
                priority=HIGH_PRIORITY if new_growth < -25 else MONITOR,
                metrics={
                    "new_customer_growth_vs_previous_period_pct": new_growth,
                    "new_customers_current_period": metrics.get("new_customers_current_period"),
                },
            )
        )

    if not segments.empty and "At Risk" in set(segments["segment"].astype(str)):
        at_risk = segments[segments["segment"].astype(str) == "At Risk"].iloc[0]
        if at_risk["revenue_share_pct"] >= 4:
            insights.append(
                Insight(
                    key="customers_at_risk",
                    headline="A group of proven buyers has gone quiet",
                    detail=(
                        f"{int(at_risk['customers']):,} customers who used to buy regularly have not "
                        f"ordered in {int(at_risk['avg_days_since_order'])} days on average. They were "
                        f"worth {format_compact_currency(at_risk['revenue'])}, "
                        f"{format_percent(at_risk['revenue_share_pct'])} of revenue."
                    ),
                    kind=RISK,
                    priority=MONITOR,
                    metrics={
                        "at_risk_customers": int(at_risk["customers"]),
                        "at_risk_revenue": clean_number(at_risk["revenue"]),
                        "avg_days_since_order": clean_number(at_risk["avg_days_since_order"], 0),
                    },
                )
            )

    if not segments.empty and "High Value" in set(segments["segment"].astype(str)):
        high_value = segments[segments["segment"].astype(str) == "High Value"].iloc[0]
        insights.append(
            Insight(
                key="high_value_customers",
                headline="High-value customers are driving revenue",
                detail=(
                    f"{int(high_value['customers']):,} customers "
                    f"({format_percent(high_value['customer_share_pct'])} of the base) generate "
                    f"{format_percent(high_value['revenue_share_pct'])} of revenue, averaging "
                    f"{format_compact_currency(high_value['avg_revenue_per_customer'])} each."
                ),
                kind=STRENGTH,
                priority=OPPORTUNITY,
                metrics={
                    "high_value_customers": int(high_value["customers"]),
                    "revenue_share_pct": clean_number(high_value["revenue_share_pct"]),
                },
            )
        )
    return insights


def _forecast_insight(forecast: dict) -> Insight | None:
    if not forecast.get("available"):
        return None

    direction = forecast["demand_direction"]
    if direction == "decreasing":
        kind, priority = RISK, MONITOR
        headline = "Demand is expected to soften"
    elif direction == "increasing":
        kind, priority = STRENGTH, OPPORTUNITY
        headline = "Demand is expected to pick up"
    else:
        kind, priority = OBSERVATION, MONITOR
        headline = "Demand is expected to hold steady"

    return Insight(
        key="forecast_direction",
        headline=headline,
        detail=(
            f"{forecast['message']} Expected revenue is "
            f"{format_compact_currency(forecast['expected_revenue'])} over "
            f"{forecast['horizon_days']} days."
        ),
        kind=kind,
        priority=priority,
        metrics={
            "expected_revenue": forecast["expected_revenue"],
            "change_vs_previous_pct": forecast.get("change_vs_previous_pct"),
            "demand_direction": direction,
        },
    )


def _anomaly_insight(anomalies: pd.DataFrame) -> Insight | None:
    if anomalies.empty:
        return None

    weak = anomalies[anomalies["kind"] == "unusually weak"]
    target = weak.iloc[-1] if not weak.empty else anomalies.iloc[-1]
    period = pd.to_datetime(target["period"]).date().isoformat()
    return Insight(
        key="trading_anomaly",
        headline=f"An unusual trading {target['granularity']} stands out",
        detail=(
            f"The {target['granularity']} of {period} came in "
            f"{format_percent(abs(target['deviation_pct']))} "
            f"{'below' if target['deviation'] < 0 else 'above'} what the trend and time of year "
            f"predicted ({format_compact_currency(target['revenue'])} against "
            f"{format_compact_currency(target['expected_revenue'])})."
        ),
        kind=RISK if target["deviation"] < 0 else OBSERVATION,
        priority=MONITOR,
        metrics={
            "period": period,
            "deviation_pct": clean_number(target["deviation_pct"]),
            "revenue": clean_number(target["revenue"]),
        },
    )


def build_insights(frame: pd.DataFrame) -> list[Insight]:
    """Run every rule against the data and return the findings that fired."""
    if frame.empty:
        return []

    finance_metrics = finance_analytics.financial_metrics(frame)
    effectiveness = finance_analytics.discount_effectiveness(frame)
    profitability = finance_analytics.profitability_by(frame, "category")
    # Year-over-year is the steadier basis for a seasonal business: a quarter-on-
    # quarter read on a single region swings with the season rather than the market.
    category_growth = sales_analytics.growth_by_dimension(frame, "category", basis="year")
    region_growth = sales_analytics.growth_by_dimension(frame, "region", basis="year")
    customer_metrics = customer_analytics.customer_metrics(frame)
    segments = customer_analytics.segment_summary(frame)
    forecast = forecast_analytics.forecast_snapshot(frame)
    anomalies = sales_analytics.detect_anomalies(frame)

    candidates = [
        _revenue_and_profit_divergence(finance_metrics),
        _margin_pressure(finance_metrics, effectiveness),
        *_category_insights(category_growth, profitability),
        *_region_insights(region_growth),
        *_customer_insights(customer_metrics, segments),
        _forecast_insight(forecast),
        _anomaly_insight(anomalies),
    ]
    insights = [insight for insight in candidates if insight is not None]
    return sorted(insights, key=lambda item: PRIORITY_RANK.get(item.priority, 3))


def _score_band(value: float | None, good: float, bad: float) -> float:
    """Map a metric onto 0-100, where `good` scores 100 and `bad` scores 0."""
    if value is None:
        return 50.0
    if good == bad:
        return 50.0
    ratio = (float(value) - bad) / (good - bad)
    return round(max(0.0, min(1.0, ratio)) * 100, 1)


def business_health(frame: pd.DataFrame) -> dict:
    """Score the business on five measured dimensions.

    Every component is a real metric mapped onto a 0-100 band with explicit
    thresholds, so the headline number can always be taken apart and argued with.
    """
    if frame.empty:
        return {"score": 0.0, "label": "No data", "components": [], "summary": "No transactions match the current selection."}

    sales_metrics = sales_analytics.sales_metrics(frame)
    finance_metrics = finance_analytics.financial_metrics(frame)
    customer_metrics = customer_analytics.customer_metrics(frame)
    forecast = forecast_analytics.forecast_snapshot(frame)

    growth = (
        sales_metrics.get("revenue_growth_vs_same_period_last_year_pct")
        if sales_metrics.get("revenue_growth_vs_same_period_last_year_pct") is not None
        else sales_metrics.get("revenue_growth_vs_previous_period_pct")
    )
    forecast_change = forecast.get("change_vs_previous_pct") if forecast.get("available") else None

    components = [
        {
            "name": "Sales growth",
            "value": growth,
            "display": format_percent(growth, signed=True),
            "score": _score_band(growth, good=15.0, bad=-10.0),
            "weight": 0.25,
            "basis": "Revenue against the same period last year",
        },
        {
            "name": "Profitability",
            "value": finance_metrics.get("margin_pct"),
            "display": format_percent(finance_metrics.get("margin_pct")),
            "score": _score_band(finance_metrics.get("margin_pct"), good=30.0, bad=5.0),
            "weight": 0.25,
            "basis": "Profit margin across the selection",
        },
        {
            "name": "Margin trend",
            "value": finance_metrics.get("margin_change_vs_previous_period_pts"),
            "display": (
                f"{finance_metrics.get('margin_change_vs_previous_period_pts'):+.1f} pts"
                if finance_metrics.get("margin_change_vs_previous_period_pts") is not None
                else "n/a"
            ),
            "score": _score_band(finance_metrics.get("margin_change_vs_previous_period_pts"), good=2.0, bad=-4.0),
            "weight": 0.20,
            "basis": "Change in margin against the previous period",
        },
        {
            "name": "Customer activity",
            "value": customer_metrics.get("active_customer_growth_vs_previous_period_pct"),
            "display": format_percent(customer_metrics.get("active_customer_growth_vs_previous_period_pct"), signed=True),
            "score": _score_band(customer_metrics.get("active_customer_growth_vs_previous_period_pct"), good=10.0, bad=-15.0),
            "weight": 0.15,
            "basis": "Change in the number of customers buying",
        },
        {
            "name": "Demand outlook",
            "value": forecast_change,
            "display": format_percent(forecast_change, signed=True),
            "score": _score_band(forecast_change, good=10.0, bad=-15.0),
            "weight": 0.15,
            "basis": "Forecast revenue against the period just ended",
        },
    ]

    score = round(sum(item["score"] * item["weight"] for item in components), 1)
    if score >= 70:
        label = "Healthy"
    elif score >= 50:
        label = "Steady"
    elif score >= 35:
        label = "Needs Attention"
    else:
        label = "At Risk"

    weakest = min(components, key=lambda item: item["score"])
    strongest = max(components, key=lambda item: item["score"])
    summary = (
        f"{strongest['name'].lower()} is the strongest signal at {strongest['display']}, "
        f"{weakest['name'].lower()} the weakest at {weakest['display']}."
    )

    return {
        "score": score,
        "label": label,
        "components": components,
        "summary": summary.capitalize(),
    }


def executive_story(frame: pd.DataFrame, limit: int = 5) -> list[dict]:
    """The short list of things a manager should read first."""
    return [insight.as_dict() for insight in build_insights(frame)[:limit]]


def insight_payload(frame: pd.DataFrame) -> dict:
    """Insights and health in one serialisable object, for agents and the UI."""
    insights = build_insights(frame)
    return {
        "health": business_health(frame),
        "insights": [insight.as_dict() for insight in insights],
        "risks": [item.as_dict() for item in insights if item.kind == RISK],
        "strengths": [item.as_dict() for item in insights if item.kind == STRENGTH],
    }
