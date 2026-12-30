"""Shared fixtures.

The real generated dataset is used where a test is about whether the analysis
holds up on realistic data, and a small hand-built frame where a test is about
one specific calculation and a large input would only obscure it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_access import dataset_path, load_orders  # noqa: E402


@pytest.fixture(scope="session")
def orders() -> pd.DataFrame:
    """The full generated NovaMart dataset."""
    if not dataset_path().exists():
        pytest.skip("Dataset not generated. Run: python data/make_dataset.py")
    return load_orders()


@pytest.fixture
def small_orders() -> pd.DataFrame:
    """A tiny, fully predictable order table.

    Two customers, two categories, two regions, 400 days of daily orders. The
    numbers are chosen so expected results can be worked out by hand.
    """
    dates = pd.date_range("2024-01-01", periods=400, freq="D")
    rows = []
    for index, day in enumerate(dates):
        for offset in range(2):
            position = index * 2 + offset
            unit_price = 100.0
            quantity = 2
            discount = 0.10 if position % 5 == 0 else 0.0
            revenue = unit_price * quantity * (1 - discount)
            cost = 60.0 * quantity
            rows.append(
                {
                    "order_id": f"ORD-{position:05d}",
                    "order_date": day,
                    "customer_id": f"CUST-{position % 7:03d}",
                    "customer_type": "Consumer" if position % 3 else "Business",
                    "product_id": f"SKU-{position % 4:03d}",
                    "product_name": f"Product {position % 4}",
                    "category": "Electronics" if position % 2 else "Grocery",
                    "region": "North" if position % 2 else "South",
                    "sales_channel": "Online Store",
                    "quantity": quantity,
                    "unit_price": unit_price,
                    "discount": discount,
                    "revenue": round(revenue, 2),
                    "cost": round(cost, 2),
                    "profit": round(revenue - cost, 2),
                    "payment_method": "Credit Card",
                    "promotion": "Spring Sale" if position % 50 == 0 else "",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def short_history() -> pd.DataFrame:
    """Three weeks of trading - not enough to forecast from."""
    dates = pd.date_range("2026-01-01", periods=21, freq="D")
    return pd.DataFrame(
        {
            "order_id": [f"ORD-{index:04d}" for index in range(len(dates))],
            "order_date": dates,
            "customer_id": ["CUST-001"] * len(dates),
            "customer_type": ["Consumer"] * len(dates),
            "product_id": ["SKU-001"] * len(dates),
            "product_name": ["Product A"] * len(dates),
            "category": ["Grocery"] * len(dates),
            "region": ["North"] * len(dates),
            "sales_channel": ["Online Store"] * len(dates),
            "quantity": [1] * len(dates),
            "unit_price": [50.0] * len(dates),
            "discount": [0.0] * len(dates),
            "revenue": [50.0] * len(dates),
            "cost": [30.0] * len(dates),
            "profit": [20.0] * len(dates),
            "payment_method": ["Cash"] * len(dates),
            "promotion": [""] * len(dates),
        }
    )
