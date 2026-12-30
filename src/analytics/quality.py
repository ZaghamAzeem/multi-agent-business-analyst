"""Data quality assessment.

The Data Analyst agent runs this before anyone analyses anything: if the table
has holes in it, every downstream conclusion inherits them. The checks are the
ones that would actually invalidate a business reading of this data.
"""

from __future__ import annotations

import pandas as pd

from ..data_access import REQUIRED_COLUMNS
from ..utils.helpers import clean_number, safe_divide

# Columns where a missing or impossible value breaks the arithmetic downstream.
CRITICAL_COLUMNS = ("order_id", "order_date", "customer_id", "revenue", "cost", "profit")
NON_NEGATIVE_COLUMNS = ("quantity", "unit_price", "revenue", "cost")

GOOD = "Good"
ACCEPTABLE = "Acceptable"
NEEDS_ATTENTION = "Needs Attention"


def _missing_value_report(frame: pd.DataFrame) -> list[dict]:
    report: list[dict] = []
    for column in frame.columns:
        if column == "promotion":
            # An empty promotion means 'no campaign running', not a missing value.
            continue
        blanks = frame[column].isna()
        if frame[column].dtype == object:
            blanks = blanks | (frame[column].astype(str).str.strip() == "")
        count = int(blanks.sum())
        if count:
            report.append(
                {
                    "column": column,
                    "missing": count,
                    "missing_pct": clean_number(safe_divide(count, len(frame)) * 100, 2),
                    "critical": column in CRITICAL_COLUMNS,
                }
            )
    return sorted(report, key=lambda item: item["missing"], reverse=True)


def assess_data_quality(frame: pd.DataFrame) -> dict:
    """Profile the dataset and return a verdict a non-technical reader can use."""
    if frame.empty:
        return {
            "verdict": NEEDS_ATTENTION,
            "row_count": 0,
            "issues": ["The selected filters return no transactions at all."],
            "notes": [],
            "checks": {},
            "missing_values": [],
        }

    issues: list[str] = []
    notes: list[str] = []

    missing = _missing_value_report(frame)
    critical_missing = [item for item in missing if item["critical"]]
    for item in critical_missing:
        issues.append(
            f"{item['missing']:,} rows ({item['missing_pct']}%) have no {item['column']}."
        )
    for item in missing:
        if not item["critical"]:
            notes.append(
                f"{item['missing']:,} rows ({item['missing_pct']}%) have no "
                f"{item['column'].replace('_', ' ')} recorded."
            )

    duplicates = int(frame.duplicated().sum())
    if duplicates:
        issues.append(f"{duplicates:,} fully duplicated transaction rows.")

    negatives: dict[str, int] = {}
    for column in NON_NEGATIVE_COLUMNS:
        if column in frame.columns:
            count = int((frame[column] < 0).sum())
            if count:
                negatives[column] = count
                issues.append(f"{count:,} rows have a negative {column}.")

    invalid_dates = int(frame["order_date"].isna().sum())
    if invalid_dates:
        issues.append(f"{invalid_dates:,} rows have an unreadable order date.")

    # Profit must equal revenue minus cost. A mismatch means the table was edited
    # somewhere between the source system and here.
    recomputed = frame["revenue"] - frame["cost"]
    mismatch = int((recomputed - frame["profit"]).abs().gt(0.05).sum())
    if mismatch:
        issues.append(f"{mismatch:,} rows where profit does not equal revenue minus cost.")

    discount_out_of_range = int(((frame["discount"] < 0) | (frame["discount"] > 1)).sum())
    if discount_out_of_range:
        issues.append(f"{discount_out_of_range:,} rows have a discount outside 0-100%.")

    loss_making = int((frame["profit"] < 0).sum())
    if loss_making:
        share = clean_number(safe_divide(loss_making, len(frame)) * 100, 1)
        notes.append(
            f"{loss_making:,} order lines ({share}%) were sold below cost - normally "
            "deep promotional discounting rather than a data fault."
        )

    start, end = frame["order_date"].min(), frame["order_date"].max()
    days_covered = int((end - start).days) + 1
    days_with_sales = int(frame["order_date"].dt.date.nunique())
    coverage = clean_number(safe_divide(days_with_sales, days_covered) * 100, 1)
    if coverage < 90:
        notes.append(f"Only {coverage}% of days in the period contain any transactions.")

    for column in ("category", "region", "sales_channel", "customer_type"):
        if column in frame.columns:
            raw = frame[column].dropna().astype(str)
            if len(raw.str.strip().str.lower().unique()) < len(raw.unique()):
                issues.append(
                    f"The {column.replace('_', ' ')} column contains values that differ "
                    "only by spacing or capitalisation."
                )

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        issues.append("Missing expected columns: " + ", ".join(missing_columns))

    if issues:
        verdict = NEEDS_ATTENTION
    elif notes:
        verdict = ACCEPTABLE
    else:
        verdict = GOOD

    return {
        "verdict": verdict,
        "row_count": int(len(frame)),
        "issues": issues,
        "notes": notes,
        "missing_values": missing,
        "checks": {
            "duplicate_rows": duplicates,
            "negative_values": negatives,
            "invalid_dates": invalid_dates,
            "profit_mismatches": mismatch,
            "discount_out_of_range": discount_out_of_range,
            "loss_making_lines": loss_making,
            "period_start": start.date().isoformat(),
            "period_end": end.date().isoformat(),
            "days_covered": days_covered,
            "days_with_sales": days_with_sales,
            "day_coverage_pct": coverage,
        },
    }


def quality_headline(assessment: dict) -> str:
    """One sentence a manager can read without opening the detail."""
    verdict = assessment.get("verdict", NEEDS_ATTENTION)
    rows = assessment.get("row_count", 0)
    if verdict == GOOD:
        return f"Data quality is good: {rows:,} transactions passed every check."
    if verdict == ACCEPTABLE:
        note_count = len(assessment.get("notes", []))
        return (
            f"Data quality is acceptable: {rows:,} transactions, "
            f"{note_count} minor observation{'s' if note_count != 1 else ''} worth knowing about."
        )
    issue_count = len(assessment.get("issues", []))
    return (
        f"Data quality needs attention: {issue_count} "
        f"issue{'s' if issue_count != 1 else ''} could affect the conclusions."
    )
