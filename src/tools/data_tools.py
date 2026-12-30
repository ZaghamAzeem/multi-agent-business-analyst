"""Tools for understanding the dataset itself, before anyone analyses it."""

from __future__ import annotations

from langchain_core.tools import tool

from ..analytics.insights import build_insights, business_health
from ..analytics.quality import assess_data_quality, quality_headline
from ..data_access import dataset_summary
from .base import emit
from .context import active_context, active_frame


@tool
def inspect_dataset() -> str:
    """Describe the business data currently under analysis.

    Returns the period covered, how many orders, customers and products it holds,
    and which categories, regions, channels and customer types appear in it. Call
    this first when you need to know what the data can and cannot answer.
    """
    context = active_context()
    summary = dataset_summary(context.frame)
    summary["scope"] = context.scope
    return emit("dataset", summary)


@tool
def check_data_quality() -> str:
    """Check the business data for problems that would undermine the analysis.

    Looks for missing values, duplicate transactions, negative amounts,
    unreadable dates, profit that does not reconcile to revenue minus cost, and
    discounts outside a sensible range. Returns a verdict of Good, Acceptable or
    Needs Attention together with the specific issues found.
    """
    assessment = assess_data_quality(active_frame())
    assessment["headline"] = quality_headline(assessment)
    return emit("data_quality", assessment)


@tool
def generate_business_summary() -> str:
    """Get the rule-based summary of the business: health score and key findings.

    This is computed directly from the data by fixed rules, with no model
    involved. Use it as a factual baseline to compare your own conclusions
    against, and to check you have not missed something important.
    """
    frame = active_frame()
    payload = {
        "health": business_health(frame),
        "findings": [insight.as_dict() for insight in build_insights(frame)],
    }
    return emit("business_summary", payload)
