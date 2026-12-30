"""Structured outputs exchanged between the agents.

Agents return objects, not prose. That is what makes the workflow checkable: a
finding has to name the metrics it rests on, and the verification agent can then
compare those figures against the ones the tools actually computed. A free-text
answer could not be audited that way.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AgentName = Literal["sales", "customers", "finance", "forecast"]
Priority = Literal["High Priority", "Monitor", "Opportunity"]


class MetricCitation(BaseModel):
    """A single figure quoted in support of a finding.

    `metric` must be the key of a value returned by one of the analysis tools, so
    the claim can be checked against the recorded calculation rather than taken on
    trust.
    """

    metric: str = Field(description="The exact metric key returned by an analysis tool.")
    value: float = Field(description="The value of that metric as used in the statement.")
    unit: Literal["currency", "percent", "count", "days", "ratio"] = Field(
        default="currency", description="What the number measures."
    )


class Finding(BaseModel):
    """One conclusion an analyst reached, with the evidence behind it."""

    statement: str = Field(
        description="The finding in plain business language, one or two sentences."
    )
    evidence: list[MetricCitation] = Field(
        default_factory=list,
        description="The metrics that support this statement. Quote values exactly as the tools returned them.",
    )
    implication: str = Field(
        default="", description="What this means for the business, in one sentence."
    )


class AnalystReport(BaseModel):
    """The standard shape every specialist analyst returns."""

    headline: str = Field(description="The single most important conclusion, one sentence.")
    findings: list[Finding] = Field(default_factory=list)
    risks: list[str] = Field(
        default_factory=list, description="Things that could hurt the business, in plain language."
    )
    opportunities: list[str] = Field(
        default_factory=list, description="Things worth acting on to improve results."
    )


class AnalysisPlan(BaseModel):
    """The supervisor's decision about which specialists the question needs."""

    question_type: str = Field(
        description="A short label for what is being asked, for example 'profitability' or 'forecast'."
    )
    agents: list[AgentName] = Field(
        description="Only the specialists whose analysis the question actually requires."
    )
    focus: str = Field(
        description="One sentence telling the specialists what to concentrate on."
    )
    rationale: str = Field(
        default="", description="One short sentence on why these specialists were chosen."
    )


class Recommendation(BaseModel):
    """A recommended action, tied to the evidence that justifies it."""

    title: str = Field(description="A short action title, for example 'Review Electronics pricing'.")
    action: str = Field(description="What to actually do, concretely, in one or two sentences.")
    priority: Priority
    rationale: str = Field(description="The evidence-based reason this action is worth taking.")
    supporting_metrics: list[MetricCitation] = Field(default_factory=list)
    area: str = Field(
        default="General",
        description="Which part of the business owns this, for example Merchandising, Pricing, Marketing, Operations.",
    )


class StrategyReport(BaseModel):
    """The synthesis across every specialist: the report a manager reads."""

    executive_summary: str = Field(
        description="Three or four sentences a busy manager can read on their own."
    )
    what_happened: list[str] = Field(
        default_factory=list, description="The major movements in the business."
    )
    why_it_happened: list[str] = Field(
        default_factory=list, description="The most likely drivers, each supported by the analysis."
    )
    what_is_working: list[str] = Field(default_factory=list)
    needs_attention: list[str] = Field(default_factory=list)
    what_may_happen_next: list[str] = Field(
        default_factory=list, description="What the forecast implies, if a forecast was produced."
    )
    recommendations: list[Recommendation] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    """One problem the verifier found with another agent's work."""

    agent: str = Field(description="Which analysis the problem is in: sales, customers, finance, forecast or strategy.")
    claim: str = Field(description="The specific claim that is in question.")
    problem: str = Field(description="What is wrong with it, in one sentence.")
    severity: Literal["blocking", "minor"] = Field(
        description="'blocking' if the claim must be recalculated before the report can be trusted."
    )


class VerificationReport(BaseModel):
    """The verifier's judgement on whether the analysis can be published."""

    verdict: Literal["verified", "needs_revision"]
    issues: list[VerificationIssue] = Field(default_factory=list)
    contradictions: list[str] = Field(
        default_factory=list,
        description="Places where two analyses disagree with each other.",
    )
    notes: str = Field(default="", description="A one-sentence summary of the check.")


class QuestionAnswer(BaseModel):
    """The direct answer to the user's question, drawn from the analysis."""

    answer: str = Field(description="The answer in plain business language, two to five sentences.")
    key_numbers: list[MetricCitation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = Field(default="medium")
