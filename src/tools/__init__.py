"""The analysis toolbox the agents call.

Every tool performs a real calculation against the loaded business data and
records the figures it produced in the run's metric ledger.
"""

from .context import (
    AnalysisContext,
    MetricLedger,
    active_context,
    active_frame,
    use_context,
)
from .customer_tools import CUSTOMER_TOOLS
from .data_tools import check_data_quality, generate_business_summary, inspect_dataset
from .finance_tools import FINANCE_TOOLS
from .forecasting_tools import FORECAST_TOOLS
from .sales_tools import SALES_TOOLS

DATA_TOOLS = [inspect_dataset, check_data_quality, generate_business_summary]

TOOLS_BY_AGENT = {
    "data": DATA_TOOLS,
    "sales": SALES_TOOLS,
    "customers": CUSTOMER_TOOLS,
    "finance": FINANCE_TOOLS,
    "forecast": FORECAST_TOOLS,
}

ALL_TOOLS = [*DATA_TOOLS, *SALES_TOOLS, *CUSTOMER_TOOLS, *FINANCE_TOOLS, *FORECAST_TOOLS]

__all__ = [
    "ALL_TOOLS",
    "AnalysisContext",
    "CUSTOMER_TOOLS",
    "DATA_TOOLS",
    "FINANCE_TOOLS",
    "FORECAST_TOOLS",
    "MetricLedger",
    "SALES_TOOLS",
    "TOOLS_BY_AGENT",
    "active_context",
    "active_frame",
    "use_context",
]
