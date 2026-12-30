"""Loading, filtering and describing the business dataset.

This is the single source of truth for the order table. Everything else - the
analytics functions, the agent tools, the dashboard - reads through here, so a
filter applied in the sidebar is the same filter the agents reason about.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import pandas as pd

from .config import get_settings

REQUIRED_COLUMNS = (
    "order_id",
    "order_date",
    "customer_id",
    "customer_type",
    "product_id",
    "product_name",
    "category",
    "region",
    "sales_channel",
    "quantity",
    "unit_price",
    "discount",
    "revenue",
    "cost",
    "profit",
)

NUMERIC_COLUMNS = ("quantity", "unit_price", "discount", "revenue", "cost", "profit")

DIMENSIONS = {
    "category": "category",
    "region": "region",
    "product": "product_name",
    "channel": "sales_channel",
    "customer_type": "customer_type",
}


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the business dataset has not been generated yet."""


class DatasetSchemaError(ValueError):
    """Raised when the dataset is missing columns the analysis depends on."""


@dataclass(frozen=True)
class Filters:
    """A business scope: which slice of the company the analysis is about."""

    start: date | None = None
    end: date | None = None
    categories: tuple[str, ...] = field(default_factory=tuple)
    regions: tuple[str, ...] = field(default_factory=tuple)
    customer_types: tuple[str, ...] = field(default_factory=tuple)
    channels: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        return not any(
            (self.start, self.end, self.categories, self.regions, self.customer_types, self.channels)
        )

    def describe(self) -> str:
        """A one-line, human-readable description used in reports and prompts."""
        parts: list[str] = []
        if self.start and self.end:
            parts.append(f"{self.start.isoformat()} to {self.end.isoformat()}")
        elif self.start:
            parts.append(f"from {self.start.isoformat()}")
        elif self.end:
            parts.append(f"up to {self.end.isoformat()}")
        for label, values in (
            ("categories", self.categories),
            ("regions", self.regions),
            ("customer types", self.customer_types),
            ("channels", self.channels),
        ):
            if values:
                parts.append(f"{label}: {', '.join(values)}")
        return "; ".join(parts) if parts else "the whole business, full history"


def _coerce(frame: pd.DataFrame) -> pd.DataFrame:
    """Type the columns that are present.

    Deliberately tolerant: a file missing a column should reach the schema check
    and produce a message naming what is missing, not fail here with a KeyError.
    """
    frame = frame.copy()
    if "order_date" in frame.columns:
        frame["order_date"] = pd.to_datetime(frame["order_date"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "promotion" in frame.columns:
        frame["promotion"] = frame["promotion"].fillna("").astype(str)
    if "payment_method" in frame.columns:
        frame["payment_method"] = frame["payment_method"].fillna("").astype(str)
    return frame


@lru_cache(maxsize=4)
def _read_csv(path_text: str, fingerprint: tuple[int, int]) -> pd.DataFrame:
    # fingerprint is part of the cache key so an edited or regenerated file is
    # picked up without restarting the process.
    del fingerprint
    return _coerce(pd.read_csv(path_text, low_memory=False))


def dataset_path() -> Path:
    return get_settings().dataset_path


def dataset_exists() -> bool:
    return dataset_path().exists()


def load_orders(path: Path | None = None) -> pd.DataFrame:
    """Read the order-line table, with light type coercion and caching."""
    target = Path(path) if path is not None else dataset_path()
    if not target.exists():
        raise DatasetNotFoundError(
            "Business data is not available yet. Generate the sample dataset with "
            "'python data/make_dataset.py'."
        )
    stat = target.stat()
    frame = _read_csv(str(target), (stat.st_size, int(stat.st_mtime)))

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DatasetSchemaError(
            "The business dataset is missing required columns: " + ", ".join(missing)
        )
    return frame


def _isin(frame: pd.DataFrame, column: str, values: Sequence[str]) -> pd.Series:
    return frame[column].isin(list(values))


def apply_filters(frame: pd.DataFrame, filters: Filters | None) -> pd.DataFrame:
    """Narrow the order table to the requested business scope."""
    if filters is None or filters.is_empty:
        return frame

    mask = pd.Series(True, index=frame.index)
    if filters.start is not None:
        mask &= frame["order_date"] >= pd.Timestamp(filters.start)
    if filters.end is not None:
        mask &= frame["order_date"] <= pd.Timestamp(filters.end)
    if filters.categories:
        mask &= _isin(frame, "category", filters.categories)
    if filters.regions:
        mask &= _isin(frame, "region", filters.regions)
    if filters.customer_types:
        mask &= _isin(frame, "customer_type", filters.customer_types)
    if filters.channels:
        mask &= _isin(frame, "sales_channel", filters.channels)
    return frame.loc[mask]


def get_orders(filters: Filters | None = None, path: Path | None = None) -> pd.DataFrame:
    return apply_filters(load_orders(path), filters)


def available_values(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Distinct values for each filterable dimension, for building the sidebar."""
    return {
        "categories": sorted(frame["category"].dropna().unique().tolist()),
        "regions": sorted(frame["region"].dropna().unique().tolist()),
        "customer_types": sorted(frame["customer_type"].dropna().unique().tolist()),
        "channels": sorted(frame["sales_channel"].dropna().unique().tolist()),
    }


def date_bounds(frame: pd.DataFrame) -> tuple[date, date]:
    return frame["order_date"].min().date(), frame["order_date"].max().date()


def resolve_dimension(name: str) -> str:
    """Map a business word ('region', 'product') to the column that holds it."""
    key = (name or "").strip().lower().replace(" ", "_")
    if key in DIMENSIONS:
        return DIMENSIONS[key]
    if key in DIMENSIONS.values():
        return key
    raise ValueError(
        f"Unknown dimension '{name}'. Use one of: {', '.join(sorted(DIMENSIONS))}."
    )


def dataset_summary(frame: pd.DataFrame) -> dict:
    """A compact factual profile of the loaded slice, used to brief the agents."""
    if frame.empty:
        return {
            "rows": 0,
            "orders": 0,
            "customers": 0,
            "products": 0,
            "period_start": None,
            "period_end": None,
            "days_covered": 0,
            "categories": [],
            "regions": [],
            "channels": [],
            "customer_types": [],
        }

    start, end = date_bounds(frame)
    values = available_values(frame)
    return {
        "rows": int(len(frame)),
        "orders": int(frame["order_id"].nunique()),
        "customers": int(frame["customer_id"].nunique()),
        "products": int(frame["product_id"].nunique()),
        "period_start": start.isoformat(),
        "period_end": end.isoformat(),
        "days_covered": int((end - start).days) + 1,
        "categories": values["categories"],
        "regions": values["regions"],
        "channels": values["channels"],
        "customer_types": values["customer_types"],
    }
