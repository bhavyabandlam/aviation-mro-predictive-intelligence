"""Streamlit entry point for the Aviation MRO Predictive Intelligence dashboard.

Run from the project root:

    streamlit run src/dashboard/app.py

Pages (Sections 9.1-9.6):
    - Executive Overview
    - Data Explorer & Quality
    - Engine Health & RUL
    - Anomaly Analysis
    - Maintenance Forecasting
    - Inventory Intelligence
    - Financial Scenarios
    - Model Performance & Explainability
    - Data Sources & Model Registry

Every page reads only saved artefacts (JSON reports, Parquet datasets, model
cards). Missing artefacts surface a warning instead of crashing.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure ``src`` is importable regardless of the current working directory.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from aviation_mro.services.logging import setup_logging  # noqa: E402

# Configure structured application logging (NFR-07) before any page imports.
setup_logging()

import streamlit as st  # noqa: E402

from dashboard.components import (  # noqa: E402
    AeroDatasetSelector,
    AeroSidebar,
    AeroSidebarStatus,
    AeroTopBar,
)
from dashboard.theme import apply_theme  # noqa: E402
from dashboard.views import (  # noqa: E402
    anomaly,
    eda,
    executive,
    explainability,
    financial,
    forecasting,
    inventory,
    provenance,
    rul,
)


def main() -> None:
    """Configure navigation and run the selected page."""
    st.set_page_config(
        page_title="Aviation MRO Predictive Intelligence",
        layout="wide",
        initial_sidebar_state="auto",
    )
    apply_theme()
    AeroSidebar()
    AeroTopBar()
    AeroDatasetSelector()

    pages = [
        st.Page(
            executive.render,
            title="Executive Overview",
            url_path="home",
            default=True,
            icon=":material/space_dashboard:",
        ),
        st.Page(
            eda.render,
            title="Data Explorer & Quality",
            url_path="eda",
            icon=":material/query_stats:",
        ),
        st.Page(
            rul.render,
            title="Engine Health & RUL",
            url_path="rul",
            icon=":material/health_and_safety:",
        ),
        st.Page(
            anomaly.render,
            title="Anomaly Analysis",
            url_path="anomaly",
            icon=":material/warning:",
        ),
        st.Page(
            forecasting.render,
            title="Maintenance Forecasting",
            url_path="forecasting",
            icon=":material/calendar_month:",
        ),
        st.Page(
            inventory.render,
            title="Inventory Intelligence",
            url_path="inventory",
            icon=":material/inventory_2:",
        ),
        st.Page(
            financial.render,
            title="Financial Scenarios",
            url_path="financial",
            icon=":material/account_balance:",
        ),
        st.Page(
            explainability.render,
            title="Model Performance & Explainability",
            url_path="explainability",
            icon=":material/insights:",
        ),
        st.Page(
            provenance.render,
            title="Data Sources & Model Registry",
            url_path="provenance",
            icon=":material/database:",
        ),
    ]

    navigation = st.navigation(pages, position="hidden")
    nav_groups = {
        "Overview": pages[:2],
        "Engine Health": pages[2:4],
        "Planning & Cost": pages[4:7],
        "Governance": pages[7:],
    }
    with st.sidebar:
        st.markdown(
            '<div class="aero-nav-group">Command Modules</div>',
            unsafe_allow_html=True,
        )
        for group, group_pages in nav_groups.items():
            st.markdown(f'<div class="aero-nav-group">{group}</div>', unsafe_allow_html=True)
            for page in group_pages:
                st.page_link(page, width="stretch")
    AeroSidebarStatus()
    navigation.run()


if __name__ == "__main__":
    main()
