"""Reusable interface pieces.

Every page builds from these, so a metric card looks the same on the finance page
as on the overview and a priority pill means the same thing everywhere.
"""

from __future__ import annotations

import html

import streamlit as st

from ..utils.helpers import format_percent
from .theme import ACCENT, BRAND_MARK, NEGATIVE, POSITIVE, PRIORITY_COLORS, TEXT_MUTED, WARNING

KIND_ICONS = {"risk": "▲", "strength": "◆", "observation": "●"}


def _escape(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def safe_markdown(value: object) -> str:
    """Prepare agent-written text for st.markdown.

    Streamlit renders anything between two dollar signs as LaTeX, so a sentence
    like 'a loss of $15.9K on $229K of revenue' silently turns into maths. Money
    is the single most common thing these agents write, so every dollar sign is
    escaped before it reaches the renderer.
    """
    return str(value if value is not None else "").replace("$", r"\$")


def brand_header(company: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="nm-brand">
            <div class="nm-brand-mark">{BRAND_MARK}</div>
            <div>
                <div class="nm-brand-name">{_escape(company)}</div>
                <div class="nm-brand-sub">{_escape(subtitle)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, description: str, eyebrow: str | None = None) -> None:
    eyebrow_html = f'<div class="nm-eyebrow">{_escape(eyebrow)}</div>' if eyebrow else ""
    st.markdown(
        f"""
        <div style="margin-bottom:1.4rem">
            {eyebrow_html}
            <h1 style="margin:0">{_escape(title)}</h1>
            <div class="nm-section-note" style="max-width:70ch">{_escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, note: str = "") -> None:
    note_html = f'<div class="nm-section-note">{_escape(note)}</div>' if note else ""
    st.markdown(
        f'<div class="nm-section"><div class="nm-section-title">{_escape(title)}</div>'
        f"{note_html}</div>",
        unsafe_allow_html=True,
    )


def metric_card(
    label: str,
    value: str,
    delta: float | None = None,
    delta_label: str = "vs last year",
    delta_unit: str = "%",
    higher_is_better: bool = True,
) -> None:
    """A headline figure with an optional change against a stated baseline.

    `delta_unit` matters: a margin that moved from 26% to 21% moved by five
    percentage *points*, not by five percent, and writing it the wrong way is a
    real reporting error rather than a cosmetic one.
    """
    delta_html = ""
    if delta is not None:
        improving = delta >= 0 if higher_is_better else delta <= 0
        css = "nm-up" if improving else "nm-down"
        if abs(delta) < 0.05:
            css = "nm-flat"
        arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "→")
        magnitude = (
            format_percent(abs(delta)) if delta_unit == "%" else f"{abs(delta):.1f} {delta_unit}"
        )
        delta_html = (
            f'<div class="nm-metric-delta {css}">{arrow} {magnitude} '
            f'<span style="color:{TEXT_MUTED}">{_escape(delta_label)}</span></div>'
        )
    st.markdown(
        f"""
        <div class="nm-metric">
            <div class="nm-metric-label">{_escape(label)}</div>
            <div class="nm-metric-value">{_escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_row(cards: list[dict]) -> None:
    columns = st.columns(len(cards), gap="small")
    for column, card in zip(columns, cards):
        with column:
            metric_card(**card)


def priority_pill(priority: str) -> str:
    color = PRIORITY_COLORS.get(priority, TEXT_MUTED)
    return f'<span class="nm-pill" style="color:{color}">{_escape(priority)}</span>'


def insight_card(insight: dict) -> None:
    """One finding: what it is, what the numbers say, how urgent it is."""
    kind = insight.get("kind", "observation")
    icon = KIND_ICONS.get(kind, "●")
    st.markdown(
        f"""
        <div class="nm-insight {_escape(kind)}">
            <div class="nm-insight-head">
                <div class="nm-insight-title">{icon}&nbsp; {_escape(insight.get('headline', ''))}</div>
                {priority_pill(insight.get('priority', 'Monitor'))}
            </div>
            <div class="nm-insight-body">{_escape(insight.get('detail', ''))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def recommendation_card(item: dict) -> None:
    st.markdown(
        f"""
        <div class="nm-rec">
            <div class="nm-insight-head">
                <div class="nm-rec-title">{_escape(item.get('icon', ''))} {_escape(item.get('title', ''))}</div>
                {priority_pill(item.get('priority', 'Monitor'))}
            </div>
            <div class="nm-rec-action">{_escape(item.get('action', ''))}</div>
            <div class="nm-rec-why"><strong>Why:</strong> {_escape(item.get('rationale', ''))}</div>
            <div class="nm-rec-area" style="margin-top:0.6rem">{_escape(item.get('area', 'General'))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def answer_block(text: str) -> None:
    st.markdown(f'<div class="nm-answer">{_escape(text)}</div>', unsafe_allow_html=True)


def agent_activity(steps: list[str]) -> None:
    """The trail of what the analysts did, in business language."""
    rows = "".join(
        f'<div class="nm-agent-row"><span class="nm-agent-dot"></span>{_escape(step)}</div>'
        for step in steps
    )
    st.markdown(f'<div class="nm-card">{rows}</div>', unsafe_allow_html=True)


def health_badge(health: dict) -> None:
    """The business health score, with the components that produced it."""
    score = health.get("score", 0)
    label = health.get("label", "Unknown")
    color = POSITIVE if score >= 70 else (WARNING if score >= 50 else NEGATIVE)

    bars = "".join(
        f"""
        <div style="margin-bottom:0.6rem">
            <div style="display:flex;justify-content:space-between;font-size:0.8rem;margin-bottom:0.25rem">
                <span style="color:var(--muted)">{_escape(item['name'])}</span>
                <span style="color:var(--text);font-variant-numeric:tabular-nums">{_escape(item['display'])}</span>
            </div>
            <div style="height:5px;background:var(--border);border-radius:3px;overflow:hidden">
                <div style="height:100%;width:{max(2, item['score'])}%;background:{ACCENT};opacity:0.85"></div>
            </div>
        </div>
        """
        for item in health.get("components", [])
    )

    st.markdown(
        f"""
        <div class="nm-card">
            <div class="nm-metric-label">Business health</div>
            <div style="display:flex;align-items:baseline;gap:0.7rem;margin:0.2rem 0 0.2rem">
                <div style="font-size:2.4rem;font-weight:600;color:{color};line-height:1;
                            font-variant-numeric:tabular-nums">{score:.0f}</div>
                <div style="font-size:1rem;color:{color};font-weight:600">{_escape(label)}</div>
                <div style="font-size:0.75rem;color:var(--faint)">out of 100</div>
            </div>
            <div class="nm-insight-body" style="margin-bottom:1rem">{_escape(health.get('summary', ''))}</div>
            {bars}
        </div>
        """,
        unsafe_allow_html=True,
    )


def verification_badge(verification: dict) -> None:
    """How much of the analysis was confirmed against the underlying calculations."""
    verdict = verification.get("verdict", "not run")
    verified = verification.get("verified_citations", 0)
    total = verification.get("total_citations", 0)

    if total == 0:
        # No analyst produced a citable finding, so there was nothing to check.
        # Saying "checked and confirmed" here would be worse than saying nothing.
        color, message = TEXT_MUTED, "Nothing to verify"
        detail = (
            "No analyst findings reached the verification step, so this report rests on the "
            "built-in business rules rather than on checked agent analysis."
        )
    elif verdict == "verified":
        color, message = POSITIVE, "Findings checked and confirmed"
        detail = (
            f"All {total} figures quoted in this analysis were re-checked against the "
            "calculations that produced them."
        )
    elif verdict == "needs_revision":
        color, message = WARNING, "Some findings could not be fully confirmed"
        detail = (
            f"{verified} of {total} figures quoted in this analysis matched the calculations "
            "that produced them. The rest are listed under Analysis Details."
        )
    else:
        color, message = TEXT_MUTED, "Verification did not run"
        detail = f"{verified} of {total} quoted figures were checked."

    st.markdown(
        f"""
        <div class="nm-card" style="border-color:{color}44">
            <div style="display:flex;align-items:center;gap:0.55rem">
                <span style="width:8px;height:8px;border-radius:50%;background:{color};
                             box-shadow:0 0 0 3px {color}22"></span>
                <span style="font-weight:600;font-size:0.93rem">{_escape(message)}</span>
            </div>
            <div class="nm-insight-body" style="margin-top:0.5rem">{_escape(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(title: str, message: str) -> None:
    st.markdown(
        f"""
        <div class="nm-card" style="text-align:center;padding:2.6rem 1.5rem">
            <div style="font-size:1.05rem;font-weight:600;margin-bottom:0.5rem">{_escape(title)}</div>
            <div class="nm-insight-body" style="max-width:52ch;margin:0 auto">{_escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def footer_note() -> None:
    st.markdown(
        '<div class="nm-note">NovaMart Retail is a fictional company and the dataset is '
        "synthetic. Built by Zagham Azeem as a portfolio project, with AI-assisted development "
        "and collaboration using Claude.</div>",
        unsafe_allow_html=True,
    )
