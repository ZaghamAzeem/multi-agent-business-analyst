"""Multi-Agent Business Analyst.

An agentic business intelligence application: specialist LangChain agents
collaborate through a LangGraph workflow to analyse sales, customers,
profitability and demand, then report what management should do about it.

    streamlit run app.py

Built by Zagham Azeem, with AI-assisted development and collaboration using Claude.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PORTFOLIO_OWNER, get_settings  # noqa: E402
from src.data_access import (  # noqa: E402
    DatasetNotFoundError,
    DatasetSchemaError,
    Filters,
    apply_filters,
    available_values,
    date_bounds,
    load_orders,
)
from src.llm import llm_available  # noqa: E402
from src.ui.components import brand_header, empty_state, footer_note  # noqa: E402
from src.ui.theme import apply_theme  # noqa: E402
from src.ui.views import (  # noqa: E402
    analyst,
    customers,
    details,
    finance,
    forecast,
    overview,
    recommendations,
    sales,
)

PAGES = {
    "Executive Overview": "🏠",
    "AI Business Analyst": "🤖",
    "Sales Intelligence": "📊",
    "Customer Intelligence": "👥",
    "Financial Intelligence": "💰",
    "Forecast": "🔮",
    "Recommendations": "💡",
    "Analysis Details": "🔍",
}


@st.cache_data(show_spinner=False)
def _load() -> pd.DataFrame:
    return load_orders()


def _dataset_missing(message: str) -> None:
    st.markdown("# Multi-Agent Business Analyst")
    empty_state("Business data is not available yet", message)
    st.write("")
    st.code("python data/make_dataset.py", language="bash")
    if st.button("Generate the sample dataset now", type="primary"):
        with st.spinner("Generating two years of NovaMart Retail transactions..."):
            from data.make_dataset import write_dataset

            write_dataset()
        _load.clear()
        st.rerun()


def _sidebar(frame: pd.DataFrame) -> tuple[str, Filters]:
    settings = get_settings()
    with st.sidebar:
        brand_header(settings.company_name, "Business Analyst")
        st.caption(
            "Agentic business intelligence — specialist analysts working together over your "
            "sales data."
        )

        st.markdown('<div class="nm-sidebar-label">Navigate</div>', unsafe_allow_html=True)
        page = st.radio(
            "Page",
            list(PAGES),
            format_func=lambda name: f"{PAGES[name]}  {name}",
            label_visibility="collapsed",
        )

        st.markdown('<div class="nm-sidebar-label">Filters</div>', unsafe_allow_html=True)
        earliest, latest = date_bounds(frame)
        values = available_values(frame)

        selected_range = st.date_input(
            "Date range",
            value=(earliest, latest),
            min_value=earliest,
            max_value=latest,
        )
        if isinstance(selected_range, (tuple, list)) and len(selected_range) == 2:
            start, end = selected_range
        else:
            start, end = earliest, latest

        categories = st.multiselect("Category", values["categories"])
        regions = st.multiselect("Region", values["regions"])
        customer_types = st.multiselect("Customer type", values["customer_types"])
        channels = st.multiselect("Sales channel", values["channels"])

        if st.button("Clear filters"):
            st.rerun()

        st.markdown('<div class="nm-sidebar-label">Status</div>', unsafe_allow_html=True)
        if llm_available():
            st.caption(f"AI analyst ready · {settings.llm.provider}/{settings.llm.model}")
        else:
            st.caption("AI analyst not configured. Dashboards and forecasts still work.")
        st.caption(f"Built by {PORTFOLIO_OWNER}")

    # A date range covering the whole dataset is not a filter. Leaving it unset
    # keeps the scope description honest ("the whole business, full history")
    # and lets the analysis cache hit across pages.
    start = start if isinstance(start, date) and start > earliest else None
    end = end if isinstance(end, date) and end < latest else None

    return page, Filters(
        start=start,
        end=end,
        categories=tuple(categories),
        regions=tuple(regions),
        customer_types=tuple(customer_types),
        channels=tuple(channels),
    )


def main() -> None:
    st.set_page_config(
        page_title="Multi-Agent Business Analyst",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()

    try:
        frame = _load()
    except DatasetNotFoundError as error:
        _dataset_missing(str(error))
        return
    except DatasetSchemaError as error:
        _dataset_missing(str(error))
        return

    page, filters = _sidebar(frame)
    scoped = apply_filters(frame, filters)
    scope = filters.describe()

    if page == "Executive Overview":
        overview.render(scoped, filters, scope)
    elif page == "AI Business Analyst":
        analyst.render(frame, filters, scope)
    elif page == "Sales Intelligence":
        sales.render(scoped, scope)
    elif page == "Customer Intelligence":
        customers.render(scoped, scope)
    elif page == "Financial Intelligence":
        finance.render(scoped, scope)
    elif page == "Forecast":
        forecast.render(scoped, filters, scope)
    elif page == "Recommendations":
        recommendations.render(scoped, filters, scope)
    elif page == "Analysis Details":
        details.render(scoped, scope)

    footer_note()


if __name__ == "__main__":
    main()
