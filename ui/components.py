"""Shared Streamlit UI helpers, restrained SaaS styling, and cached loaders for LankaAuto AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.coverage_metadata import DEFAULT_COVERAGE_METADATA_PATH, load_coverage_metadata
from src.feature_engineering import DEFAULT_FEATURE_SCHEMA_PATH
from src.model_loader import (
    DEFAULT_CATBOOST_MODEL_PATH,
    DEFAULT_MODEL_METADATA_PATH,
    LoadedDeploymentModel,
    load_deployment_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

LKR_PER_LAKH = 100_000

HISTORICAL_DISCLAIMER = (
    "Historical listing price estimate based on data collected from "
    "3 December 2024 to 5 February 2025. This is not a current market valuation."
)

UNIT_DISCLAIMER = (
    "Currency conversion assumes the source dataset expresses prices in LKR lakhs."
)


def format_lkr(value_in_lakhs: float) -> str:
    """Format a model-scale value (assumed LKR lakhs) as rounded Sri Lankan Rupees."""
    return f"LKR {round(float(value_in_lakhs) * LKR_PER_LAKH):,}"


def format_lakhs(value_in_lakhs: float) -> str:
    """Format a model-scale value as LKR lakhs to two decimal places."""
    return f"{float(value_in_lakhs):,.2f} Lakhs"

APP_CSS = """
<style>
/* Tighter, executive page spacing */
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1200px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #E2E8F0;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
}

/* Transform sidebar radio into clean pill navigation */
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 0.35rem;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 0.55rem 0.85rem;
    margin: 0;
    transition: background-color 0.15s ease, border-color 0.15s ease;
    cursor: pointer;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background-color: #EEF2F7;
    border-color: #CBD5E1;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background-color: #1B365D;
    border-color: #1B365D;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    display: none;
}

/* Sidebar brand block & metadata card */
.la-brand-box {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 0.85rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    margin-bottom: 0.75rem;
}
.la-brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 8px;
    background: #1B365D;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: 0.04em;
    flex-shrink: 0;
}
.la-brand-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}
.la-brand-sub {
    font-size: 0.74rem;
    color: #64748B;
    line-height: 1.3;
}
.la-nav-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748B;
    margin: 0.5rem 0 0.35rem 0.2rem;
}
.la-meta-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.8rem 0.9rem;
    margin-top: 0.5rem;
    font-size: 0.78rem;
    color: #334155;
}
.la-meta-row {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.25rem 0;
    border-bottom: 1px solid #F1F5F9;
}
.la-meta-row:last-child {
    border-bottom: none;
}
.la-meta-key {
    color: #64748B;
    font-weight: 500;
}
.la-meta-val {
    color: #0F172A;
    font-weight: 600;
    text-align: right;
}

/* Polished KPI metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #1B365D;
    border-radius: 10px;
    padding: 0.9rem 1.05rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"] {
    font-size: 0.8rem;
    color: #475569;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    font-size: 1.55rem;
    color: #0F172A;
    font-weight: 700;
}

/* Hero banner and prediction result card */
.la-hero {
    background: #1B365D;
    color: #FFFFFF;
    border-radius: 12px;
    padding: 1.6rem 1.85rem;
    margin-bottom: 1.25rem;
}
.la-hero-eyebrow {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #CBD5E1;
    font-weight: 600;
    margin-bottom: 0.35rem;
}
.la-hero-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0 0 0.45rem 0;
    line-height: 1.25;
}
.la-hero-desc {
    font-size: 0.94rem;
    color: #E2E8F0;
    margin: 0;
    line-height: 1.55;
}
.la-section-tag {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #336699;
    font-weight: 700;
    margin-bottom: 0.25rem;
}
.la-pill {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
}
.la-pill-common {
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #A7F3D0;
}
.la-pill-rare {
    background: #FFFBEB;
    color: #92400E;
    border: 1px solid #FDE68A;
}
.la-pill-unseen {
    background: #FEF2F2;
    color: #991B1B;
    border: 1px solid #FECACA;
}
</style>
"""


def inject_app_styles() -> None:
    """Inject restrained, responsive SaaS CSS once per rerun."""
    st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_json_artifact(relative_path: str) -> dict[str, Any] | None:
    """Safely load a JSON artifact relative to PROJECT_ROOT."""
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_coverage_metadata() -> dict[str, Any] | None:
    """Load local aggregate training coverage metadata if present."""
    if not DEFAULT_COVERAGE_METADATA_PATH.exists():
        return None
    return load_coverage_metadata(DEFAULT_COVERAGE_METADATA_PATH)


@st.cache_resource(show_spinner=False)
def get_verified_model() -> LoadedDeploymentModel:
    """Load and cache the SHA-256 verified native CatBoost deployment model."""
    return load_deployment_model(
        model_path=DEFAULT_CATBOOST_MODEL_PATH,
        metadata_path=DEFAULT_MODEL_METADATA_PATH,
        schema_path=DEFAULT_FEATURE_SCHEMA_PATH,
    )


def render_page_header(title: str, subtitle: str, eyebrow: str = "LANKAAUTO AI") -> None:
    """Render a consistent, restrained page header."""
    st.markdown(f'<div class="la-section-tag">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)
    st.divider()


def render_mandatory_disclaimers() -> None:
    """Display the two required historical-period and unverified-unit disclaimers."""
    st.info(f"{HISTORICAL_DISCLAIMER}\n\n{UNIT_DISCLAIMER}")


def render_coverage_summary(
    status: str,
    brand_model_count: int,
    town_count: int,
) -> None:
    """Render restrained training coverage status and occurrence counts."""
    status_lower = status.lower()
    if status_lower == "common":
        st.success(
            f"**Training Coverage: Common** — `{brand_model_count:,}` matching brand-model "
            f"records (≥ 10) and `{town_count:,}` matching town records in the 7,846-row "
            "training population."
        )
    elif status_lower == "rare":
        st.warning(
            f"**Training Coverage: Rare** — `{brand_model_count:,}` matching brand-model "
            f"records (1–9) and `{town_count:,}` matching town records in the 7,846-row "
            "training population."
        )
    else:
        st.error(
            f"**Training Coverage: Unseen** — `0` matching brand-model records and "
            f"`{town_count:,}` matching town records in the 7,846-row training population."
        )
    st.caption(
        "Coverage categories (Common ≥ 10, Rare 1–9, Unseen = 0) measure training data "
        "representation only — they are not calibrated prediction confidence scores."
    )


def render_figure_if_exists(filename: str, caption: str) -> None:
    """Display an existing PNG chart from reports/figures/ inside a bordered card."""
    fig_path = FIGURES_DIR / filename
    with st.container(border=True):
        if fig_path.exists():
            st.image(str(fig_path), caption=caption, width="stretch")
        else:
            st.warning(f"Chart artifact not available: `reports/figures/{filename}`.")
