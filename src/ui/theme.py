"""The visual language of the application.

One dark executive console: a deep slate ground, a single teal accent for the AI
layer, amber for anything that needs watching and red for anything losing money.
Colour is used to mean something here - a teal border says 'the agents produced
this', an amber pill says 'monitor' - so it is defined once, in this file, and
never improvised in a page.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# --------------------------------------------------------------------- palette
INK = "#0B0F14"
SURFACE = "#131A22"
SURFACE_RAISED = "#18212B"
BORDER = "#25313F"
BORDER_STRONG = "#33455A"

TEXT = "#E8EEF4"
TEXT_MUTED = "#8A9AAC"
TEXT_FAINT = "#5E6E80"

ACCENT = "#3ED6C5"
ACCENT_SOFT = "rgba(62, 214, 197, 0.12)"
POSITIVE = "#4CC38A"
WARNING = "#F2B544"
NEGATIVE = "#F0655C"
VIOLET = "#8B7BF7"

PRIORITY_COLORS = {
    "High Priority": NEGATIVE,
    "Monitor": WARNING,
    "Opportunity": POSITIVE,
}

# A categorical sequence that stays distinguishable on a dark ground and does not
# read as a rainbow. Ordered so the first few are the ones most often used.
CATEGORICAL = [
    "#3ED6C5",
    "#8B7BF7",
    "#F2B544",
    "#5AA9F5",
    "#F0655C",
    "#4CC38A",
    "#E07BB8",
    "#9BA8B8",
]

SEQUENTIAL = ["#16323C", "#1C4E58", "#22707A", "#2A9A9C", "#3ED6C5"]

PLOTLY_TEMPLATE = "novamart"


def register_plotly_template() -> None:
    """Register the chart template so every figure inherits the same look."""
    template = go.layout.Template()
    template.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, 'Segoe UI', system-ui, sans-serif",
            size=13,
            color=TEXT_MUTED,
        ),
        # The title sits top-left and the legend top-right on the same band, so
        # neither has to be given its own strip of vertical space.
        title=dict(font=dict(size=15, color=TEXT), x=0, xanchor="left", y=0.97, yanchor="top"),
        colorway=CATEGORICAL,
        margin=dict(l=8, r=8, t=58, b=8),
        hoverlabel=dict(
            bgcolor=SURFACE_RAISED,
            bordercolor=BORDER_STRONG,
            font=dict(color=TEXT, size=12),
        ),
        xaxis=dict(
            gridcolor=BORDER,
            zerolinecolor=BORDER,
            linecolor=BORDER,
            tickfont=dict(color=TEXT_FAINT, size=11),
            title=dict(font=dict(color=TEXT_FAINT, size=12)),
        ),
        yaxis=dict(
            gridcolor=BORDER,
            zerolinecolor=BORDER,
            linecolor=BORDER,
            tickfont=dict(color=TEXT_FAINT, size=11),
            title=dict(font=dict(color=TEXT_FAINT, size=12)),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_MUTED, size=11.5),
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1,
        ),
        colorscale=dict(sequential=[[index / 4, color] for index, color in enumerate(SEQUENTIAL)]),
    )
    pio.templates[PLOTLY_TEMPLATE] = template
    pio.templates.default = PLOTLY_TEMPLATE


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

:root {{
    --ink: {INK};
    --surface: {SURFACE};
    --surface-raised: {SURFACE_RAISED};
    --border: {BORDER};
    --border-strong: {BORDER_STRONG};
    --text: {TEXT};
    --muted: {TEXT_MUTED};
    --faint: {TEXT_FAINT};
    --accent: {ACCENT};
    --accent-soft: {ACCENT_SOFT};
    --positive: {POSITIVE};
    --warning: {WARNING};
    --negative: {NEGATIVE};
}}

html, body, [class*="st-"], button, input, textarea {{
    font-family: Inter, 'Segoe UI', system-ui, sans-serif;
}}

.stApp {{
    background:
        radial-gradient(1100px 500px at 12% -8%, rgba(62, 214, 197, 0.07), transparent 60%),
        radial-gradient(900px 420px at 92% 0%, rgba(139, 123, 247, 0.06), transparent 55%),
        var(--ink);
    color: var(--text);
}}

.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1380px; }}

h1, h2, h3, h4 {{ color: var(--text); letter-spacing: -0.015em; font-weight: 600; }}
h1 {{ font-size: 1.85rem; }}
p, li, label, .stMarkdown {{ color: var(--text); }}

/* ------------------------------------------------------------------ sidebar */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0D141B 0%, #0B1016 100%);
    border-right: 1px solid var(--border);
}}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.4rem; }}

.nm-brand {{ display: flex; align-items: center; gap: 0.7rem; margin-bottom: 0.35rem; }}
.nm-brand-mark {{
    width: 36px; height: 36px; border-radius: 10px; flex: none;
    background: linear-gradient(135deg, rgba(62,214,197,0.22), rgba(139,123,247,0.20));
    border: 1px solid rgba(62,214,197,0.38);
    display: flex; align-items: center; justify-content: center;
}}
.nm-brand-name {{ font-weight: 700; font-size: 1rem; color: var(--text); line-height: 1.15; }}
.nm-brand-sub {{ font-size: 0.72rem; color: var(--faint); letter-spacing: 0.06em; text-transform: uppercase; }}

.nm-sidebar-label {{
    font-size: 0.68rem; letter-spacing: 0.13em; text-transform: uppercase;
    color: var(--faint); margin: 1.5rem 0 0.5rem;
}}

/* -------------------------------------------------------------------- cards */
.nm-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    height: 100%;
}}

.nm-metric {{
    background: linear-gradient(160deg, var(--surface-raised) 0%, var(--surface) 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.95rem 1.1rem 1rem;
}}
.nm-metric-label {{
    font-size: 0.7rem; letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--faint); margin-bottom: 0.42rem;
}}
.nm-metric-value {{
    font-size: 1.72rem; font-weight: 600; color: var(--text);
    line-height: 1.05; letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
}}
.nm-metric-delta {{ font-size: 0.78rem; margin-top: 0.4rem; font-weight: 500; }}
.nm-up {{ color: var(--positive); }}
.nm-down {{ color: var(--negative); }}
.nm-flat {{ color: var(--muted); }}

/* ------------------------------------------------------------------ sections */
.nm-section {{ margin: 2.1rem 0 0.9rem; }}
.nm-section-title {{ font-size: 1.08rem; font-weight: 600; color: var(--text); }}
.nm-section-note {{ font-size: 0.84rem; color: var(--muted); margin-top: 0.2rem; }}

.nm-eyebrow {{
    display: inline-flex; align-items: center; gap: 0.45rem;
    font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--accent); margin-bottom: 0.5rem;
}}
.nm-eyebrow::before {{
    content: ''; width: 18px; height: 1px; background: var(--accent); opacity: 0.7;
}}

/* ------------------------------------------------------------------ insights */
.nm-insight {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--muted);
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.65rem;
}}
.nm-insight.risk {{ border-left-color: var(--negative); }}
.nm-insight.strength {{ border-left-color: var(--positive); }}
.nm-insight.observation {{ border-left-color: var(--warning); }}
.nm-insight-head {{
    display: flex; justify-content: space-between; align-items: baseline;
    gap: 1rem; margin-bottom: 0.3rem;
}}
.nm-insight-title {{ font-weight: 600; font-size: 0.97rem; color: var(--text); }}
.nm-insight-body {{ font-size: 0.88rem; color: var(--muted); line-height: 1.55; }}

.nm-pill {{
    font-size: 0.67rem; font-weight: 600; letter-spacing: 0.07em; text-transform: uppercase;
    padding: 0.2rem 0.55rem; border-radius: 999px; white-space: nowrap;
    border: 1px solid currentColor;
}}

/* --------------------------------------------------------------------- agent */
.nm-agent-row {{
    display: flex; align-items: center; gap: 0.65rem;
    padding: 0.42rem 0; font-size: 0.88rem; color: var(--muted);
    border-bottom: 1px dashed rgba(37, 49, 63, 0.7);
}}
.nm-agent-row:last-child {{ border-bottom: none; }}
.nm-agent-dot {{
    width: 7px; height: 7px; border-radius: 50%; flex: none;
    background: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft);
}}

.nm-answer {{
    background: linear-gradient(150deg, rgba(62,214,197,0.09), rgba(139,123,247,0.05));
    border: 1px solid rgba(62,214,197,0.28);
    border-radius: 16px;
    padding: 1.35rem 1.5rem;
    font-size: 1rem; line-height: 1.65; color: var(--text);
}}

.nm-rec {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
}}
.nm-rec-title {{ font-weight: 600; font-size: 1rem; color: var(--text); }}
.nm-rec-action {{ font-size: 0.9rem; color: var(--text); margin: 0.5rem 0 0.55rem; line-height: 1.55; }}
.nm-rec-why {{ font-size: 0.82rem; color: var(--muted); line-height: 1.5; }}
.nm-rec-area {{
    font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--faint);
}}

.nm-note {{
    font-size: 0.82rem; color: var(--faint); line-height: 1.55;
    border-top: 1px solid var(--border); padding-top: 0.85rem; margin-top: 2.2rem;
}}

.nm-evidence {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.74rem; color: var(--faint);
}}

/* ---------------------------------------------------------- streamlit chrome */
div[data-testid="stMetricValue"] {{ font-size: 1.5rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 0.4rem; border-bottom: 1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{
    background: transparent; color: var(--muted);
    padding: 0.5rem 0.9rem; font-size: 0.9rem;
}}
.stTabs [aria-selected="true"] {{ color: var(--accent); }}

div[data-testid="stExpander"] {{
    border: 1px solid var(--border); border-radius: 12px; background: var(--surface);
}}
.stDataFrame {{ border: 1px solid var(--border); border-radius: 10px; }}

.stButton > button, .stDownloadButton > button {{
    border-radius: 9px; border: 1px solid var(--border-strong);
    background: var(--surface-raised); color: var(--text);
    font-weight: 500; font-size: 0.88rem;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: var(--accent); color: var(--accent);
}}
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, rgba(62,214,197,0.9), rgba(62,196,214,0.85));
    color: #06231F; border: none; font-weight: 600;
}}

div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; color: var(--text);
}}
div[data-testid="stTextInput"] input:focus {{ border-color: var(--accent); }}

#MainMenu, footer, header {{ visibility: hidden; }}
</style>
"""

BRAND_MARK = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="12" cy="4.6" r="2.4" fill="#3ED6C5"/>
  <circle cx="4.6" cy="17" r="2.2" fill="#8B7BF7"/>
  <circle cx="19.4" cy="17" r="2.2" fill="#8B7BF7"/>
  <circle cx="12" cy="11.6" r="1.7" fill="#E8EEF4"/>
  <path d="M12 7v3M10.7 12.8 6.2 15.7M13.3 12.8l4.5 2.9M6.8 17h10.4"
        stroke="#3ED6C5" stroke-width="1.1" stroke-linecap="round" opacity="0.75"/>
</svg>
"""


def apply_theme() -> None:
    """Install the stylesheet and the chart template. Call once, at start-up."""
    import streamlit as st

    register_plotly_template()
    st.markdown(CSS, unsafe_allow_html=True)
