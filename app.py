"""LankaAuto AI — Sri Lankan Used Vehicle Listing Price Estimation Platform.

Run from the project root:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from ui.components import inject_app_styles
from ui.dataset_methodology import render_dataset_methodology_page
from ui.model_performance import render_model_performance_page
from ui.overview import render_overview_page
from ui.price_estimator import render_price_estimator_page

PAGES = [
    "Overview",
    "Price Estimator",
    "Model Performance",
    "Dataset & Methodology",
]


def main() -> None:
    """Configure page layout, restrained SaaS styling, sidebar navigation, and routing."""
    st.set_page_config(
        page_title="LankaAuto AI",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_app_styles()

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"

    with st.sidebar:
        st.markdown(
            """
            <div class="la-brand-box">
                <div class="la-brand-mark">LA</div>
                <div>
                    <div class="la-brand-title">LankaAuto AI</div>
                    <div class="la-brand-sub">Used Vehicle Price Intelligence</div>
                </div>
            </div>
            <div class="la-nav-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )

        st.radio(
            "Navigation",
            options=PAGES,
            key="active_page",
            label_visibility="collapsed",
        )

        st.markdown(
            """
            <div class="la-nav-label" style="margin-top: 1.1rem;">Model Profile</div>
            <div class="la-meta-card">
                <div class="la-meta-row">
                    <span class="la-meta-key">Engine</span>
                    <span class="la-meta-val">CatBoost (T09)</span>
                </div>
                <div class="la-meta-row">
                    <span class="la-meta-key">Scope</span>
                    <span class="la-meta-val">USED · No Lease</span>
                </div>
                <div class="la-meta-row">
                    <span class="la-meta-key">Window</span>
                    <span class="la-meta-val">Dec 24 – Feb 25</span>
                </div>
                <div class="la-meta-row">
                    <span class="la-meta-key">Price Scale</span>
                    <span class="la-meta-val">LKR (Lakhs*)</span>
                </div>
                <div class="la-meta-row">
                    <span class="la-meta-key">Assessment</span>
                    <span class="la-meta-val">CM3720 ML</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    page = st.session_state["active_page"]
    if page == "Overview":
        render_overview_page()
    elif page == "Price Estimator":
        render_price_estimator_page()
    elif page == "Model Performance":
        render_model_performance_page()
    else:
        render_dataset_methodology_page()


if __name__ == "__main__":
    main()
