"""Plotly figures for the dashboard.

Chart choices follow the question being asked: a trend over time is a line, a
comparison between a handful of named things is a horizontal bar ranked by value,
and anything where sales and profit disagree puts the two on the same axes so the
disagreement is the thing you see first.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from ..utils.helpers import format_compact_currency
from .theme import (
    ACCENT,
    BORDER,
    CATEGORICAL,
    NEGATIVE,
    POSITIVE,
    TEXT_MUTED,
    VIOLET,
    WARNING,
)

BASE_HEIGHT = 330


def _empty(message: str = "No data for this selection") -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message, showarrow=False, font=dict(color=TEXT_MUTED, size=13), x=0.5, y=0.5
    )
    figure.update_layout(
        height=220,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return figure


def revenue_trend(series: pd.DataFrame, title: str = "Revenue over time") -> go.Figure:
    """Revenue with profit underneath it, so the gap between them is visible."""
    if series.empty:
        return _empty()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=series["period"],
            y=series["revenue"],
            name="Revenue",
            mode="lines",
            line=dict(color=ACCENT, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(62, 214, 197, 0.10)",
            hovertemplate="%{x|%d %b %Y}<br>Revenue %{y:$,.0f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=series["period"],
            y=series["profit"],
            name="Profit",
            mode="lines",
            line=dict(color=VIOLET, width=1.8),
            hovertemplate="%{x|%d %b %Y}<br>Profit %{y:$,.0f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=title, height=BASE_HEIGHT, hovermode="x unified", yaxis=dict(tickprefix="$")
    )
    return figure


def ranked_bars(
    table: pd.DataFrame,
    value_column: str = "revenue",
    label_column: str = "name",
    title: str = "",
    prefix: str = "$",
    color: str = ACCENT,
) -> go.Figure:
    """A ranked comparison of named things, largest at the top."""
    if table.empty:
        return _empty()

    ordered = table.sort_values(value_column)
    figure = go.Figure(
        go.Bar(
            x=ordered[value_column],
            y=ordered[label_column],
            orientation="h",
            marker=dict(color=color, line=dict(width=0)),
            hovertemplate="%{y}<br>%{x:,.1f}<extra></extra>",
            text=[f"{prefix}{value:,.0f}" if prefix else f"{value:,.1f}" for value in ordered[value_column]],
            textposition="outside",
            textfont=dict(size=11, color=TEXT_MUTED),
            cliponaxis=False,
        )
    )
    figure.update_layout(
        title=title,
        height=max(BASE_HEIGHT, 58 + 30 * len(ordered)),
        xaxis=dict(tickprefix=prefix, showgrid=True, range=[0, ordered[value_column].max() * 1.16]),
        yaxis=dict(showgrid=False),
        bargap=0.35,
    )
    return figure


def revenue_versus_profit(table: pd.DataFrame, title: str = "Sales against profit") -> go.Figure:
    """The core financial point: the biggest seller is not the biggest earner."""
    if table.empty:
        return _empty()

    ordered = table.sort_values("revenue", ascending=True)
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=ordered["revenue"],
            y=ordered["name"],
            orientation="h",
            name="Revenue",
            marker=dict(color="rgba(62, 214, 197, 0.55)"),
            hovertemplate="%{y}<br>Revenue %{x:$,.0f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=ordered["profit"],
            y=ordered["name"],
            orientation="h",
            name="Profit",
            marker=dict(color=VIOLET),
            hovertemplate="%{y}<br>Profit %{x:$,.0f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        height=max(BASE_HEIGHT, 60 + 42 * len(ordered)),
        barmode="group",
        bargap=0.28,
        xaxis=dict(tickprefix="$"),
        yaxis=dict(showgrid=False),
    )
    return figure


def margin_by_category(table: pd.DataFrame, title: str = "Margin by category") -> go.Figure:
    """Margin against revenue share: size of the business against quality of it."""
    if table.empty:
        return _empty()

    average_margin = (
        table["profit"].sum() / table["revenue"].sum() * 100 if table["revenue"].sum() else 0
    )
    colors = [POSITIVE if value >= average_margin else WARNING for value in table["margin_pct"]]

    figure = go.Figure(
        go.Scatter(
            x=table["revenue_share_pct"],
            y=table["margin_pct"],
            mode="markers+text",
            text=table["name"],
            textposition="top center",
            textfont=dict(size=11, color=TEXT_MUTED),
            marker=dict(
                size=table["revenue"] / max(table["revenue"].max(), 1) * 46 + 12,
                color=colors,
                opacity=0.75,
                line=dict(color=BORDER, width=1),
            ),
            hovertemplate=(
                "%{text}<br>Share of sales %{x:.1f}%<br>Margin %{y:.1f}%<extra></extra>"
            ),
        )
    )
    figure.add_hline(
        y=average_margin,
        line=dict(color=TEXT_MUTED, width=1, dash="dot"),
        annotation_text=f"business average {average_margin:.1f}%",
        annotation_position="top left",
        annotation_font=dict(size=11, color=TEXT_MUTED),
    )
    figure.update_layout(
        title=title,
        height=400,
        xaxis=dict(title="Share of total sales (%)", ticksuffix="%"),
        yaxis=dict(title="Profit margin (%)", ticksuffix="%"),
    )
    return figure


def growth_waterfall(table: pd.DataFrame, title: str = "Where revenue moved") -> go.Figure:
    """Who added revenue and who took it away, against the same period last year."""
    if table.empty:
        return _empty()

    ordered = table.sort_values("revenue_change")
    colors = [POSITIVE if value >= 0 else NEGATIVE for value in ordered["revenue_change"]]
    figure = go.Figure(
        go.Bar(
            x=ordered["revenue_change"],
            y=ordered["name"],
            orientation="h",
            marker=dict(color=colors),
            text=[format_compact_currency(value) for value in ordered["revenue_change"]],
            textposition="outside",
            textfont=dict(size=11, color=TEXT_MUTED),
            cliponaxis=False,
            hovertemplate="%{y}<br>Change %{x:$,.0f}<extra></extra>",
        )
    )
    span = max(abs(ordered["revenue_change"].min()), abs(ordered["revenue_change"].max()), 1)
    figure.update_layout(
        title=title,
        height=max(BASE_HEIGHT, 58 + 32 * len(ordered)),
        xaxis=dict(
            tickprefix="$",
            zeroline=True,
            zerolinecolor=TEXT_MUTED,
            zerolinewidth=1,
            range=[-span * 1.3, span * 1.3],
        ),
        yaxis=dict(showgrid=False),
        bargap=0.35,
    )
    return figure


def donut(
    table: pd.DataFrame,
    value_column: str = "revenue",
    label_column: str = "name",
    title: str = "",
) -> go.Figure:
    if table.empty:
        return _empty()

    figure = go.Figure(
        go.Pie(
            values=table[value_column],
            labels=table[label_column],
            hole=0.62,
            marker=dict(colors=CATEGORICAL, line=dict(color="rgba(0,0,0,0)", width=2)),
            textinfo="percent",
            textfont=dict(size=11),
            hovertemplate="%{label}<br>%{value:$,.0f} (%{percent})<extra></extra>",
        )
    )
    figure.update_layout(title=title, height=BASE_HEIGHT)
    return figure


def stacked_cohorts(table: pd.DataFrame, title: str = "New against returning customers") -> go.Figure:
    if table.empty:
        return _empty()

    figure = go.Figure()
    for index, (cohort, part) in enumerate(table.groupby("cohort")):
        figure.add_trace(
            go.Bar(
                x=part["order_date"],
                y=part["revenue"],
                name=str(cohort),
                marker=dict(color=ACCENT if index == 0 else VIOLET),
                hovertemplate="%{x|%b %Y}<br>" + str(cohort) + " %{y:$,.0f}<extra></extra>",
            )
        )
    figure.update_layout(
        title=title, height=BASE_HEIGHT, barmode="stack", yaxis=dict(tickprefix="$")
    )
    return figure


def margin_pressure(trend: pd.DataFrame, title: str = "Margin against discounting") -> go.Figure:
    """Margin and average discount on one chart, because they move together."""
    if trend.empty:
        return _empty()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=trend["period"],
            y=trend["margin_pct"],
            name="Profit margin",
            mode="lines+markers",
            line=dict(color=ACCENT, width=2.2),
            marker=dict(size=5),
            hovertemplate="%{x|%b %Y}<br>Margin %{y:.1f}%<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=trend["period"],
            y=trend["avg_discount"],
            name="Average discount",
            mode="lines",
            line=dict(color=WARNING, width=1.8, dash="dot"),
            yaxis="y2",
            hovertemplate="%{x|%b %Y}<br>Discount %{y:.1f}%<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        height=BASE_HEIGHT,
        hovermode="x unified",
        yaxis=dict(title="Profit margin (%)", ticksuffix="%"),
        yaxis2=dict(
            title="Average discount (%)",
            ticksuffix="%",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
    )
    return figure


def discount_bands(table: pd.DataFrame, title: str = "What each discount depth earns") -> go.Figure:
    if table.empty:
        return _empty()

    colors = [POSITIVE if value >= 0 else NEGATIVE for value in table["margin_pct"]]
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=table["band"],
            y=table["revenue"],
            name="Revenue",
            marker=dict(color="rgba(62, 214, 197, 0.45)"),
            hovertemplate="%{x}<br>Revenue %{y:$,.0f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=table["band"],
            y=table["margin_pct"],
            name="Margin",
            mode="lines+markers",
            yaxis="y2",
            line=dict(color=TEXT_MUTED, width=1.6),
            marker=dict(size=11, color=colors),
            hovertemplate="%{x}<br>Margin %{y:.1f}%<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        height=BASE_HEIGHT,
        yaxis=dict(title="Revenue", tickprefix="$"),
        yaxis2=dict(
            title="Margin (%)", ticksuffix="%", overlaying="y", side="right", showgrid=False
        ),
    )
    return figure


def forecast_chart(
    history: pd.DataFrame, forecast: pd.DataFrame, title: str = "Recent trading and the outlook"
) -> go.Figure:
    """History and forecast on one timeline, with the uncertainty band shown."""
    if history.empty:
        return _empty()

    figure = go.Figure()
    # Raw daily revenue sits behind a seven-day average. Daily retail is spiky
    # enough that the trend the forecast is extending is invisible without it,
    # and showing only the smooth line would hide how variable a single day is.
    figure.add_trace(
        go.Scatter(
            x=history["date"],
            y=history["revenue"],
            name="Daily actual",
            mode="lines",
            line=dict(color=ACCENT, width=1),
            opacity=0.32,
            hovertemplate="%{x|%d %b}<br>Actual %{y:$,.0f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=history["date"],
            y=history["revenue"].rolling(7, min_periods=3).mean(),
            name="7-day average",
            mode="lines",
            line=dict(color=ACCENT, width=2.4),
            hovertemplate="%{x|%d %b}<br>7-day average %{y:$,.0f}<extra></extra>",
        )
    )

    if not forecast.empty:
        figure.add_trace(
            go.Scatter(
                x=list(forecast["date"]) + list(forecast["date"][::-1]),
                y=list(forecast["revenue_upper"]) + list(forecast["revenue_lower"][::-1]),
                fill="toself",
                fillcolor="rgba(139, 123, 247, 0.13)",
                line=dict(width=0),
                name="Likely range",
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=forecast["date"],
                y=forecast["forecast_revenue"],
                name="Forecast",
                mode="lines+markers",
                line=dict(color=VIOLET, width=2.2, dash="dash"),
                marker=dict(size=5),
                hovertemplate="%{x|%d %b}<br>Forecast %{y:$,.0f}<extra></extra>",
            )
        )
        figure.add_vline(
            x=forecast["date"].min(),
            line=dict(color=TEXT_MUTED, width=1, dash="dot"),
            annotation_text="today",
            annotation_position="top left",
            annotation_font=dict(size=11, color=TEXT_MUTED),
        )

    figure.update_layout(
        title=title, height=380, hovermode="x unified", yaxis=dict(tickprefix="$")
    )
    return figure


def weekday_profile(table: pd.DataFrame, title: str = "Trading by day of week") -> go.Figure:
    if table.empty:
        return _empty()

    average = table["avg_revenue"].mean()
    colors = [ACCENT if value >= average else "rgba(62, 214, 197, 0.38)" for value in table["avg_revenue"]]
    figure = go.Figure(
        go.Bar(
            x=table["weekday"],
            y=table["avg_revenue"],
            marker=dict(color=colors),
            hovertemplate="%{x}<br>Average %{y:$,.0f}<extra></extra>",
        )
    )
    figure.update_layout(title=title, height=280, yaxis=dict(tickprefix="$"), bargap=0.4)
    return figure


def segment_value(table: pd.DataFrame, title: str = "What each customer group is worth") -> go.Figure:
    """Share of customers against share of revenue - concentration at a glance."""
    if table.empty:
        return _empty()

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=table["segment"].astype(str),
            y=table["customer_share_pct"],
            name="Share of customers",
            marker=dict(color="rgba(139, 123, 247, 0.55)"),
            hovertemplate="%{x}<br>%{y:.1f}% of customers<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=table["segment"].astype(str),
            y=table["revenue_share_pct"],
            name="Share of revenue",
            marker=dict(color=ACCENT),
            hovertemplate="%{x}<br>%{y:.1f}% of revenue<extra></extra>",
        )
    )
    figure.update_layout(
        title=title, height=BASE_HEIGHT, barmode="group", yaxis=dict(ticksuffix="%"), bargap=0.3
    )
    return figure
