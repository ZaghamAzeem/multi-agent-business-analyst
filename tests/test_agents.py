"""The agents and the verification mechanism.

No language model is called here. Agent reports are constructed directly so the
audit can be tested against known-good and known-bad claims - which is the only
way to be sure the verifier would actually catch a wrong figure.
"""

from __future__ import annotations

import pytest

from src.agents import SPECIALISTS, agents_needing_rework, audit_citations, feedback_for
from src.agents.specialists import ALL_AGENTS
from src.agents.strategy import fallback_report
from src.agents.supervisor import FULL_ANALYSIS_PLAN
from src.analytics.insights import insight_payload
from src.schemas import (
    AnalysisPlan,
    AnalystReport,
    Finding,
    MetricCitation,
    Recommendation,
    StrategyReport,
    VerificationIssue,
    VerificationReport,
)
from src.tools import MetricLedger


@pytest.fixture
def ledger() -> MetricLedger:
    ledger = MetricLedger()
    ledger.record_payload(
        "sales_metrics", {"revenue": 1_000_000.0, "revenue_growth_vs_previous_period_pct": 8.0}
    )
    ledger.record_payload("profit_metrics", {"margin_pct": 24.5})
    return ledger


def _report(metric: str, value: float) -> AnalystReport:
    return AnalystReport(
        headline="Revenue grew",
        findings=[
            Finding(
                statement="Revenue grew over the period.",
                evidence=[MetricCitation(metric=metric, value=value, unit="currency")],
                implication="Demand is holding up.",
            )
        ],
    )


# --------------------------------------------------------------- agent setup


def test_every_specialist_is_configured() -> None:
    assert set(SPECIALISTS) == {"sales", "customers", "finance", "forecast"}
    for name, agent in ALL_AGENTS.items():
        assert agent.tools, f"{name} has no tools"
        assert agent.title and agent.activity_label
        assert len(agent.instructions) > 100
        assert agent.output_schema is AnalystReport


def test_agents_are_told_how_to_cite_evidence() -> None:
    prompt = SPECIALISTS["sales"]._system_prompt()
    assert "metric_prefix" in prompt
    assert "checked automatically" in prompt


def test_an_agent_without_a_model_fails_politely(monkeypatch) -> None:
    from src.agents import base
    from src.llm import LLMConfigurationError

    def refuse():
        raise LLMConfigurationError("No language model is configured.")

    monkeypatch.setattr(base, "get_chat_model", refuse)
    result = SPECIALISTS["sales"].run("Analyse sales.")
    assert result.report is None
    assert result.ok is False
    assert "language model" in result.error.lower()


# ------------------------------------------------------------------- audit


def test_audit_confirms_an_accurate_claim(ledger: MetricLedger) -> None:
    audit = audit_citations({"sales": _report("sales_metrics.revenue", 1_000_000.0)}, ledger)
    assert audit["verified_citations"] == 1
    assert audit["total_citations"] == 1
    assert audit["by_agent"]["sales"]["mismatches"] == []
    assert audit["verified_share_pct"] == 100.0


def test_audit_catches_a_wrong_figure(ledger: MetricLedger) -> None:
    audit = audit_citations({"sales": _report("sales_metrics.revenue", 4_000_000.0)}, ledger)
    assert audit["verified_citations"] == 0
    assert len(audit["by_agent"]["sales"]["mismatches"]) == 1
    assert audit["by_agent"]["sales"]["mismatches"][0]["actual"] == 1_000_000.0


def test_audit_catches_an_invented_metric(ledger: MetricLedger) -> None:
    audit = audit_citations({"sales": _report("sales_metrics.invented", 42.0)}, ledger)
    assert len(audit["by_agent"]["sales"]["unsupported"]) == 1


def test_audit_flags_an_entirely_unverifiable_analysis(ledger: MetricLedger) -> None:
    report = AnalystReport(
        headline="Everything is fine",
        findings=[
            Finding(
                statement="Made-up claim one.",
                evidence=[MetricCitation(metric="nowhere.a", value=1.0)],
            ),
            Finding(
                statement="Made-up claim two.",
                evidence=[MetricCitation(metric="nowhere.b", value=2.0)],
            ),
        ],
    )
    audit = audit_citations({"sales": report}, ledger)
    assert audit["by_agent"]["sales"]["unverifiable"] is True


def test_audit_reads_strategy_recommendations_too(ledger: MetricLedger) -> None:
    strategy = StrategyReport(
        executive_summary="Margin is under pressure.",
        recommendations=[
            Recommendation(
                title="Review pricing",
                action="Cut discount depth.",
                priority="High Priority",
                rationale="Margin is thin.",
                supporting_metrics=[MetricCitation(metric="profit_metrics.margin_pct", value=24.5)],
            )
        ],
    )
    audit = audit_citations({"strategy": strategy}, ledger)
    assert audit["verified_citations"] == 1


def test_audit_of_a_missing_report_is_empty(ledger: MetricLedger) -> None:
    audit = audit_citations({"sales": None}, ledger)
    assert audit["total_citations"] == 0


# -------------------------------------------------------------- rework path


def test_only_blocking_issues_trigger_rework() -> None:
    review = VerificationReport(
        verdict="needs_revision",
        issues=[
            VerificationIssue(
                agent="sales", claim="Revenue grew 40%", problem="Wrong figure.", severity="blocking"
            ),
            VerificationIssue(
                agent="finance", claim="Margin is thin", problem="Phrasing.", severity="minor"
            ),
        ],
    )
    assert agents_needing_rework(review, set(SPECIALISTS)) == ["sales"]


def test_rework_ignores_agents_that_cannot_be_rerun() -> None:
    review = VerificationReport(
        verdict="needs_revision",
        issues=[
            VerificationIssue(
                agent="strategy", claim="A claim", problem="Overstated.", severity="blocking"
            )
        ],
    )
    assert agents_needing_rework(review, set(SPECIALISTS)) == []


def test_feedback_only_carries_that_agents_blocking_issues() -> None:
    review = VerificationReport(
        verdict="needs_revision",
        issues=[
            VerificationIssue(
                agent="sales", claim="Claim A", problem="Figure is wrong.", severity="blocking"
            ),
            VerificationIssue(
                agent="finance", claim="Claim B", problem="Other problem.", severity="blocking"
            ),
        ],
    )
    feedback = feedback_for(review, "sales")
    assert "Figure is wrong." in feedback
    assert "Other problem." not in feedback


# --------------------------------------------------------------- supervisor


def test_the_default_plan_uses_everyone() -> None:
    assert set(FULL_ANALYSIS_PLAN.agents) == {"sales", "customers", "finance", "forecast"}


def test_a_plan_can_select_a_subset() -> None:
    plan = AnalysisPlan(
        question_type="forecast", agents=["forecast", "sales"], focus="Project demand."
    )
    assert set(plan.agents) == {"forecast", "sales"}


# ------------------------------------------------------- offline fallback


def test_the_rule_based_report_stands_on_its_own(orders) -> None:
    report = fallback_report(insight_payload(orders), "the whole business")
    assert isinstance(report, StrategyReport)
    assert report.executive_summary
    assert report.recommendations
    for recommendation in report.recommendations:
        assert recommendation.priority in ("High Priority", "Monitor", "Opportunity")
        assert recommendation.action


# ------------------------------------------------------- presentation safety


def test_money_in_agent_text_is_not_rendered_as_maths() -> None:
    """Streamlit reads text between two dollar signs as LaTeX."""
    from src.ui.components import safe_markdown

    written = "a loss of $15.9K on $229K of revenue"
    assert "$" not in safe_markdown(written).replace(r"\$", "")
    assert safe_markdown(written) == r"a loss of \$15.9K on \$229K of revenue"
    assert safe_markdown(None) == ""


def test_a_providers_own_retry_hint_is_used() -> None:
    """Guessing a backoff can retry straight back into a closed window."""
    from src.llm import is_rate_limited, retry_delay_for

    quota = Exception(
        "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
        "generate_content_free_tier_requests, limit: 20. Please retry in 34.2s."
    )
    assert is_rate_limited(quota)
    # The hint, plus a second of slack, rather than the caller's guess.
    assert retry_delay_for(quota, fallback=99.0) == pytest.approx(35.2)
    # No hint means fall back, and an absurd hint is capped.
    assert retry_delay_for(Exception("429 too many requests"), fallback=12.0) == 12.0
    assert retry_delay_for(Exception("Please retry in 9000s"), fallback=8.0) == 75.0
    assert not is_rate_limited(ValueError("something else went wrong"))


def test_calls_are_paced_so_parallel_agents_cannot_burst() -> None:
    """Four agents at once must not be able to exceed the provider's quota."""
    import threading
    import time

    from src.llm import RequestRateLimiter

    limiter = RequestRateLimiter(max_per_minute=4)
    started = time.monotonic()
    for _ in range(4):
        limiter.acquire()
    # The allowance is spent instantly; the fifth call has to wait for the window.
    assert time.monotonic() - started < 0.5

    blocked = threading.Event()

    def fifth() -> None:
        limiter.acquire()
        blocked.set()

    thread = threading.Thread(target=fifth, daemon=True)
    thread.start()
    assert not blocked.wait(timeout=1.0), "the fifth call should have been held back"


def test_pacing_can_be_turned_off_for_a_paid_key() -> None:
    from src.llm import RequestRateLimiter

    limiter = RequestRateLimiter(max_per_minute=0)
    for _ in range(50):
        limiter.acquire()


def test_only_agents_that_reported_are_credited(orders) -> None:
    """A specialist that failed must not appear to have contributed."""
    from src.reporting import build_final_report
    from src.schemas import AnalysisPlan
    from src.state import initial_state

    state = initial_state("Why did profit fall?", "the whole business")
    state["plan"] = AnalysisPlan(
        question_type="profitability",
        agents=["sales", "customers", "finance"],
        focus="Explain the margin move.",
    )
    state["sales_analysis"] = AnalystReport(headline="Sales grew")
    state["financial_analysis"] = AnalystReport(headline="Margin fell")
    # The customer analyst was asked for but never produced anything.

    report = build_final_report(state, orders, "the whole business")
    assert report["agents_used"] == ["Sales Analyst", "Financial Analyst"]
    assert "Customer Analyst" in report["agents_planned"]
    assert "Customer Analyst" not in report["agents_used"]
