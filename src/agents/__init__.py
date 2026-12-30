"""The analyst agents.

A supervisor decides who is needed, four specialists investigate in parallel, a
strategy agent synthesises, and a verification agent checks the result before it
reaches anyone.
"""

from .base import AgentResult, ToolCallingAgent
from .specialists import (
    ALL_AGENTS,
    CUSTOMER_ANALYST,
    DATA_ANALYST,
    FINANCIAL_ANALYST,
    FORECASTING_ANALYST,
    SALES_ANALYST,
    SPECIALISTS,
)
from .strategy import fallback_report, synthesise
from .supervisor import FULL_ANALYSIS_PLAN, plan_analysis
from .verifier import agents_needing_rework, audit_citations, feedback_for, verify

__all__ = [
    "ALL_AGENTS",
    "AgentResult",
    "CUSTOMER_ANALYST",
    "DATA_ANALYST",
    "FINANCIAL_ANALYST",
    "FORECASTING_ANALYST",
    "FULL_ANALYSIS_PLAN",
    "SALES_ANALYST",
    "SPECIALISTS",
    "ToolCallingAgent",
    "agents_needing_rework",
    "audit_citations",
    "fallback_report",
    "feedback_for",
    "plan_analysis",
    "synthesise",
    "verify",
]
