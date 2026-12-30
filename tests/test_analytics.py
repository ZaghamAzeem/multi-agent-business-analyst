"""Sales, customer and financial analytics.

Each test pins a calculation the agents quote, so a silent change in how growth
or margin is worked out fails here rather than in a report.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics import customers as customer_analytics
from src.analytics import finance as finance_analytics
from src.analytics import insights as insight_engine
from src.analytics import sales as sales_analytics
from src.utils.helpers import percent_change, safe_divide, split_periods

# ------------------------------------------------------------------ helpers


def test_percent_change_handles_a_zero_baseline() -> None:
    assert percent_change(10, 0) is None
    assert percent_change(110, 100) == 10.0
    assert percent_change(90, 100) == -10.0


def test_safe_divide_never_raises() -> None:
    assert safe_divide(1, 0) == 0.0
    assert safe_divide(10, 4) == 2.5
    assert safe_divide(1, None) == 0.0


def test_split_periods_returns_equal_windows(small_orders: pd.DataFrame) -> None:
    current, previous = split_periods(small_orders, 30)
    assert current["order_date"].nunique() == 30
    assert previous["order_date"].nunique() == 30
    assert current["order_date"].min() > previous["order_date"].max()


# -------------------------------------------------------------------- sales


def test_sales_totals_match_the_raw_columns(orders: pd.DataFrame) -> None:
    metrics = sales_analytics.sales_metrics(orders)
    assert metrics["revenue"] == pytest.approx(orders["revenue"].sum(), rel=1e-6)
    assert metrics["profit"] == pytest.approx(orders["profit"].sum(), rel=1e-6)
    assert metrics["orders"] == orders["order_id"].nunique()
    assert metrics["units"] == orders["quantity"].sum()


def test_average_order_value_is_revenue_over_orders(orders: pd.DataFrame) -> None:
    metrics = sales_analytics.sales_metrics(orders)
    expected = orders["revenue"].sum() / orders["order_id"].nunique()
    assert metrics["average_order_value"] == pytest.approx(expected, rel=1e-4)


def test_sales_metrics_of_an_empty_frame_are_zero(orders: pd.DataFrame) -> None:
    metrics = sales_analytics.sales_metrics(orders.iloc[0:0])
    assert metrics["revenue"] == 0.0
    assert metrics["revenue_growth_vs_previous_period_pct"] is None


def test_breakdown_shares_add_up(orders: pd.DataFrame) -> None:
    table = sales_analytics.breakdown(orders, "category")
    assert table["revenue"].sum() == pytest.approx(orders["revenue"].sum(), rel=1e-6)
    assert table["revenue_share_pct"].sum() == pytest.approx(100.0, abs=0.01)
    assert table["revenue"].is_monotonic_decreasing


def test_breakdown_margin_matches_manual_calculation(orders: pd.DataFrame) -> None:
    table = sales_analytics.breakdown(orders, "category").set_index("name")
    for name, row in table.iterrows():
        part = orders[orders["category"] == name]
        assert row["margin_pct"] == pytest.approx(
            part["profit"].sum() / part["revenue"].sum() * 100, rel=1e-4
        )


def test_growth_by_dimension_covers_every_member(orders: pd.DataFrame) -> None:
    growth = sales_analytics.growth_by_dimension(orders, "region", basis="year")
    assert set(growth["name"]) == set(orders["region"].unique())
    assert (growth["comparison_basis"] == "the same period last year").all()
    recomputed = growth["current_revenue"] - growth["previous_revenue"]
    assert (recomputed - growth["revenue_change"]).abs().max() < 0.01


def test_growth_falls_back_when_there_is_no_prior_year(small_orders: pd.DataFrame) -> None:
    short = small_orders[small_orders["order_date"] < "2024-06-01"]
    growth = sales_analytics.growth_by_dimension(short, "category", basis="year")
    assert (growth["comparison_basis"] == "the previous period").all()


def test_timeseries_drops_partial_buckets(orders: pd.DataFrame) -> None:
    weekly = sales_analytics.revenue_timeseries(orders, "weekly")
    assert not weekly.empty
    last_bucket_end = weekly["period"].max() + pd.Timedelta(days=6)
    assert last_bucket_end <= orders["order_date"].max()
    # And the daily series is untouched by that rule.
    daily = sales_analytics.revenue_timeseries(orders, "daily")
    assert daily["revenue"].sum() == pytest.approx(orders["revenue"].sum(), rel=1e-6)


def test_anomalies_are_reported_with_an_expected_value(orders: pd.DataFrame) -> None:
    anomalies = sales_analytics.detect_anomalies(orders)
    if anomalies.empty:
        pytest.skip("No anomalies in this dataset")
    assert {"period", "expected_revenue", "deviation_pct", "kind", "z_score"} <= set(anomalies.columns)
    assert anomalies["kind"].isin(["unusually strong", "unusually weak"]).all()
    assert (anomalies["z_score"].abs() >= 2.0).all()


def test_anomaly_detection_needs_enough_history(short_history: pd.DataFrame) -> None:
    assert sales_analytics.detect_anomalies(short_history).empty


def test_weekday_profile_covers_the_week(orders: pd.DataFrame) -> None:
    profile = sales_analytics.weekday_profile(orders)
    assert len(profile) == 7
    assert profile["avg_revenue"].min() > 0


# ---------------------------------------------------------------- customers


def test_customer_counts_match_the_raw_data(orders: pd.DataFrame) -> None:
    metrics = customer_analytics.customer_metrics(orders)
    assert metrics["total_customers"] == orders["customer_id"].nunique()
    assert 0 <= metrics["repeat_rate_pct"] <= 100
    assert 0 <= metrics["top_decile_revenue_share_pct"] <= 100


def test_repeat_customers_really_bought_twice(orders: pd.DataFrame) -> None:
    table = customer_analytics.customer_table(orders)
    repeat = table[table["is_repeat"]]
    assert (repeat["orders"] > 1).all()
    metrics = customer_analytics.customer_metrics(orders)
    assert metrics["repeat_customers"] == len(repeat)


def test_every_customer_lands_in_exactly_one_segment(orders: pd.DataFrame) -> None:
    table = customer_analytics.segment_customers(orders)
    assert len(table) == orders["customer_id"].nunique()
    assert table["segment"].isna().sum() == 0
    assert set(table["segment"]) <= set(customer_analytics.SEGMENT_ORDER)


def test_segment_summary_partitions_the_revenue(orders: pd.DataFrame) -> None:
    summary = customer_analytics.segment_summary(orders)
    assert summary["customers"].sum() == orders["customer_id"].nunique()
    assert summary["revenue"].sum() == pytest.approx(orders["revenue"].sum(), rel=1e-6)
    assert summary["revenue_share_pct"].sum() == pytest.approx(100.0, abs=0.01)


def test_high_value_segment_really_is_the_top_spenders(orders: pd.DataFrame) -> None:
    table = customer_analytics.segment_customers(orders)
    threshold = table.attrs["thresholds"]["high_value_revenue"]
    high_value = table[table["segment"] == "High Value"]
    assert (high_value["revenue"] >= threshold - 0.01).all()


def test_new_versus_returning_splits_all_revenue(orders: pd.DataFrame) -> None:
    split = customer_analytics.new_vs_returning(orders)
    assert split["revenue"].sum() == pytest.approx(orders["revenue"].sum(), rel=1e-6)
    assert set(split["cohort"]) <= {"New customers", "Returning customers"}


# ------------------------------------------------------------------ finance


def test_financial_totals_match_the_raw_columns(orders: pd.DataFrame) -> None:
    metrics = finance_analytics.financial_metrics(orders)
    assert metrics["revenue"] == pytest.approx(orders["revenue"].sum(), rel=1e-6)
    assert metrics["cost"] == pytest.approx(orders["cost"].sum(), rel=1e-6)
    assert metrics["profit"] == pytest.approx(orders["profit"].sum(), rel=1e-6)
    assert metrics["margin_pct"] == pytest.approx(
        orders["profit"].sum() / orders["revenue"].sum() * 100, rel=1e-4
    )


def test_margin_on_the_small_frame_is_exactly_what_it_should_be(
    small_orders: pd.DataFrame,
) -> None:
    metrics = finance_analytics.financial_metrics(small_orders)
    expected = small_orders["profit"].sum() / small_orders["revenue"].sum() * 100
    # Reported figures are rounded to two decimals before they leave the module.
    assert metrics["margin_pct"] == pytest.approx(expected, abs=0.005)


def test_discount_given_is_list_value_minus_revenue(small_orders: pd.DataFrame) -> None:
    metrics = finance_analytics.financial_metrics(small_orders)
    gross = (small_orders["unit_price"] * small_orders["quantity"]).sum()
    assert metrics["discount_given"] == pytest.approx(gross - small_orders["revenue"].sum(), rel=1e-6)


def test_profitability_shares_add_up(orders: pd.DataFrame) -> None:
    table = finance_analytics.profitability_by(orders, "category")
    assert table["revenue_share_pct"].sum() == pytest.approx(100.0, abs=0.01)
    assert table["profit_share_pct"].sum() == pytest.approx(100.0, abs=0.01)
    gap = table["profit_share_pct"] - table["revenue_share_pct"]
    assert (gap - table["contribution_gap_pts"]).abs().max() < 0.01


def test_discount_bands_partition_every_line(orders: pd.DataFrame) -> None:
    bands = finance_analytics.discount_impact(orders)
    assert bands["lines"].sum() == len(orders)
    assert bands["revenue"].sum() == pytest.approx(orders["revenue"].sum(), rel=1e-6)


def test_discount_effectiveness_returns_a_verdict(orders: pd.DataFrame) -> None:
    result = finance_analytics.discount_effectiveness(orders)
    assert isinstance(result["verdict"], str) and result["verdict"]
    assert "promotional_lift" in result


def test_promotional_lift_compares_campaign_and_normal_days(orders: pd.DataFrame) -> None:
    lift = finance_analytics.promotional_lift(orders)
    if not lift.get("available"):
        pytest.skip("No campaigns in this dataset")
    assert lift["campaign_days"] > 0 and lift["normal_days"] > 0
    assert lift["avg_daily_revenue_on_campaign"] > 0


def test_high_sales_low_margin_only_flags_material_lines(orders: pd.DataFrame) -> None:
    flagged = finance_analytics.high_sales_low_margin(orders)
    if flagged.empty:
        pytest.skip("Nothing flagged in this dataset")
    assert (flagged["revenue_share_pct"] >= 10.0).all()
    assert (flagged["margin_gap_pts"] < 0).all()


# ----------------------------------------------------------- insight engine


def test_insights_are_produced_and_prioritised(orders: pd.DataFrame) -> None:
    findings = insight_engine.build_insights(orders)
    assert findings, "the dataset should produce at least one finding"
    ranks = [insight_engine.PRIORITY_RANK[item.priority] for item in findings]
    assert ranks == sorted(ranks)
    for item in findings:
        assert item.headline and item.detail
        assert item.kind in ("risk", "strength", "observation")


def test_insights_on_an_empty_selection_are_empty(orders: pd.DataFrame) -> None:
    assert insight_engine.build_insights(orders.iloc[0:0]) == []


def test_health_score_is_built_from_real_components(orders: pd.DataFrame) -> None:
    health = insight_engine.business_health(orders)
    assert 0 <= health["score"] <= 100
    assert health["label"] in ("Healthy", "Steady", "Needs Attention", "At Risk")
    assert len(health["components"]) == 5
    assert sum(item["weight"] for item in health["components"]) == pytest.approx(1.0)

    weighted = sum(item["score"] * item["weight"] for item in health["components"])
    assert health["score"] == pytest.approx(weighted, abs=0.11)


def test_health_of_an_empty_selection_is_safe(orders: pd.DataFrame) -> None:
    health = insight_engine.business_health(orders.iloc[0:0])
    assert health["score"] == 0.0
    assert health["components"] == []
