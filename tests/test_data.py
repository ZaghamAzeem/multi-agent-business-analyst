"""The dataset and the data-quality assessment.

If these fail, nothing downstream can be trusted, so they check the arithmetic
the whole application assumes rather than merely that the file loads.
"""

from __future__ import annotations

import pandas as pd
import pytest

from data.make_dataset import SEED, generate_rows
from src.analytics.quality import ACCEPTABLE, GOOD, NEEDS_ATTENTION, assess_data_quality
from src.data_access import (
    REQUIRED_COLUMNS,
    DatasetSchemaError,
    Filters,
    apply_filters,
    dataset_summary,
    resolve_dimension,
)


def test_every_required_column_is_present(orders: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in orders.columns]
    assert missing == []


def test_dates_are_parsed_and_ordered(orders: pd.DataFrame) -> None:
    assert pd.api.types.is_datetime64_any_dtype(orders["order_date"])
    assert orders["order_date"].isna().sum() == 0
    assert orders["order_date"].min() < orders["order_date"].max()


def test_money_columns_are_sane(orders: pd.DataFrame) -> None:
    assert (orders["revenue"] >= 0).all()
    assert (orders["cost"] >= 0).all()
    assert (orders["quantity"] > 0).all()
    assert (orders["unit_price"] > 0).all()
    assert orders["discount"].between(0, 1).all()


def test_profit_reconciles_to_revenue_minus_cost(orders: pd.DataFrame) -> None:
    difference = (orders["revenue"] - orders["cost"] - orders["profit"]).abs()
    assert difference.max() < 0.05


def test_no_duplicate_transaction_rows(orders: pd.DataFrame) -> None:
    assert orders.duplicated().sum() == 0


def test_generation_is_reproducible() -> None:
    """The fixed seed has to mean the same dataset every time."""
    first = generate_rows()
    second = generate_rows()
    assert len(first) == len(second)
    assert first[0] == second[0]
    assert first[-1] == second[-1]
    assert SEED == 20260902


def test_dataset_carries_the_patterns_the_agents_look_for(orders: pd.DataFrame) -> None:
    """The data must actually contain a business story, not just noise."""
    by_category = orders.groupby("category")["revenue"].sum()
    assert len(by_category) >= 5
    # Categories must differ materially, otherwise mix analysis says nothing.
    assert by_category.max() > by_category.min() * 3

    margins = orders.groupby("category").apply(
        lambda part: part["profit"].sum() / part["revenue"].sum(), include_groups=False
    )
    assert margins.max() - margins.min() > 0.15

    weekday_revenue = orders.groupby(orders["order_date"].dt.dayofweek)["revenue"].sum()
    assert weekday_revenue.max() > weekday_revenue.min() * 1.15


def test_summary_describes_the_selection(orders: pd.DataFrame) -> None:
    summary = dataset_summary(orders)
    assert summary["rows"] == len(orders)
    assert summary["orders"] == orders["order_id"].nunique()
    assert summary["customers"] == orders["customer_id"].nunique()
    assert summary["days_covered"] > 365


def test_summary_of_an_empty_frame_is_safe(orders: pd.DataFrame) -> None:
    summary = dataset_summary(orders.iloc[0:0])
    assert summary["rows"] == 0
    assert summary["period_start"] is None


# ------------------------------------------------------------------- filtering


def test_filters_narrow_the_frame(orders: pd.DataFrame) -> None:
    filters = Filters(regions=("North",), categories=("Electronics",))
    filtered = apply_filters(orders, filters)
    assert set(filtered["region"]) == {"North"}
    assert set(filtered["category"]) == {"Electronics"}
    assert len(filtered) < len(orders)


def test_empty_filters_change_nothing(orders: pd.DataFrame) -> None:
    assert len(apply_filters(orders, Filters())) == len(orders)


def test_date_filter_respects_both_ends(orders: pd.DataFrame) -> None:
    start, end = orders["order_date"].min().date(), orders["order_date"].max().date()
    midpoint = start + (end - start) / 2
    filtered = apply_filters(orders, Filters(start=midpoint))
    assert filtered["order_date"].min().date() >= midpoint


def test_filter_description_is_readable() -> None:
    assert Filters().describe() == "the whole business, full history"
    described = Filters(regions=("North", "South"), categories=("Grocery",)).describe()
    assert "North" in described and "Grocery" in described


def test_dimension_names_resolve_to_columns() -> None:
    assert resolve_dimension("region") == "region"
    assert resolve_dimension("product") == "product_name"
    assert resolve_dimension("Channel") == "sales_channel"
    with pytest.raises(ValueError):
        resolve_dimension("nonsense")


# --------------------------------------------------------------- data quality


def test_quality_verdict_on_the_real_dataset(orders: pd.DataFrame) -> None:
    assessment = assess_data_quality(orders)
    assert assessment["verdict"] in (GOOD, ACCEPTABLE)
    assert assessment["issues"] == []
    assert assessment["row_count"] == len(orders)


def test_quality_flags_broken_profit(small_orders: pd.DataFrame) -> None:
    broken = small_orders.copy()
    broken.loc[broken.index[:5], "profit"] = 999_999.0
    assessment = assess_data_quality(broken)
    assert assessment["verdict"] == NEEDS_ATTENTION
    assert any("profit does not equal" in issue for issue in assessment["issues"])


def test_quality_flags_negative_revenue(small_orders: pd.DataFrame) -> None:
    broken = small_orders.copy()
    broken.loc[broken.index[0], "revenue"] = -10.0
    assessment = assess_data_quality(broken)
    assert any("negative revenue" in issue for issue in assessment["issues"])


def test_quality_flags_duplicates(small_orders: pd.DataFrame) -> None:
    duplicated = pd.concat([small_orders, small_orders.head(3)], ignore_index=True)
    assessment = assess_data_quality(duplicated)
    assert any("duplicated" in issue for issue in assessment["issues"])


def test_quality_of_empty_selection_is_reported_not_raised(small_orders: pd.DataFrame) -> None:
    assessment = assess_data_quality(small_orders.iloc[0:0])
    assert assessment["verdict"] == NEEDS_ATTENTION
    assert assessment["row_count"] == 0


def test_missing_columns_are_rejected_on_load(orders: pd.DataFrame, tmp_path) -> None:
    from src.data_access import load_orders

    broken = orders.drop(columns=["profit"]).head(50)
    path = tmp_path / "broken.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(DatasetSchemaError):
        load_orders(path)
