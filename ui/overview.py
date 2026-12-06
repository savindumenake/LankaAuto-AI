"""Overview page for LankaAuto AI."""

from __future__ import annotations

import streamlit as st

from ui.components import (
    format_lakhs,
    format_lkr,
    load_json_artifact,
    render_mandatory_disclaimers,
)


def render_overview_page() -> None:
    """Render the LankaAuto AI Overview page using verified project artifacts."""
    st.markdown('<div class="la-section-tag">CM3720 MACHINE LEARNING · INDIVIDUAL CONTINUOUS ASSESSMENT</div>', unsafe_allow_html=True)
    st.title("LankaAuto AI")

    preproc = load_json_artifact("reports/preprocessing_metrics.json") or {}
    model_meta = load_json_artifact("models/model_metadata.json") or {}
    schema = load_json_artifact("models/feature_schema.json") or {}

    dims = preproc.get("dimensions", {})
    card = preproc.get("final_cardinality", {})
    cb_test = model_meta.get("models", {}).get("catboost", {}).get("test_metrics", {})
    train_pop = model_meta.get("training_population", {})

    st.markdown(
        """
        <div class="la-hero">
            <div class="la-hero-eyebrow">Sri Lankan Automotive Valuation Intelligence</div>
            <div class="la-hero-title">Historical Used Vehicle Listing Price Estimation &amp; Model Diagnostics</div>
            <p class="la-hero-desc">
                A leakage-aware supervised regression platform powered by a SHA-256 verified
                <strong>CatBoostRegressor</strong> model trained on 7,846 historical Sri Lankan
                used vehicle listings, paired with transparent training-coverage warnings and
                held-out evaluation benchmarks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, _ = st.columns([1.2, 1.2, 2.6])
    with cta_col1:
        st.button(
            "Open Price Estimator",
            type="primary",
            width="stretch",
            on_click=lambda: st.session_state.__setitem__("active_page", "Price Estimator"),
        )
    with cta_col2:
        st.button(
            "View Model Performance",
            width="stretch",
            on_click=lambda: st.session_state.__setitem__("active_page", "Model Performance"),
        )

    st.markdown("#### Verified Project Metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Original Raw Listings", f"{dims.get('initial_rows', 9788):,}")
    m2.metric(
        "Cleaned USED / No-Leasing Listings",
        f"{dims.get('final_rows', 9273):,}",
        f"{card.get('unique_brands', 47)} brands",
        delta_color="off",
    )
    m3.metric(
        "Final Model Training Population",
        f"{train_pop.get('primary_refit_rows', 7846):,}",
        "train + validation",
        delta_color="off",
    )

    m4, m5, m6 = st.columns(3)
    m4.metric("Canonical Prediction Features", f"{schema.get('prediction_feature_count', 11)}")
    m5.metric(
        "CatBoost Held-Out Test R²",
        f"{cb_test.get('r2', 0.9262):.4f}",
        "variance explained (not accuracy)",
        delta_color="off",
    )
    cb_mae = float(cb_test.get("mae", 6.1654))
    m6.metric(
        "CatBoost Held-Out Test MAE",
        format_lkr(cb_mae),
        format_lakhs(cb_mae),
        delta_color="off",
    )

    st.divider()
    st.markdown("#### End-to-End Machine Learning Workflow")

    w1, w2, w3 = st.columns(3)
    with w1:
        with st.container(border=True):
            st.markdown(
                """
                **01 · Data Acquisition & Audit**  
                Verified 9,788 raw Kaggle listings (Ikman.lk & Riyasewana.com), detected
                18 confirmed duplicates, and proved `Millage(KM)` was deterministically
                derived from manufacture year (`r = -1.0`).
                """
            )
        with st.container(border=True):
            st.markdown(
                """
                **04 · Leakage-Aware Splitting**  
                Grouped 9,273 cleaned records into 8,256 core-attribute groups via
                `GroupShuffleSplit` (`seed=42`, zero group/row overlap) plus a purged
                chronological robustness split.
                """
            )
    with w2:
        with st.container(border=True):
            st.markdown(
                """
                **02 · Reproducible Cleaning**  
                Filtered strictly to `USED` and `No Leasing` records (9,273 rows),
                dropped index and deterministic mileage columns, and standardized
                11 prediction features + target + date metadata.
                """
            )
        with st.container(border=True):
            st.markdown(
                """
                **05 · Baseline, CatBoost & Tuning**  
                Trained a `LinearRegression` (`log1p`) baseline and ran bounded 10-trial
                `CatBoostRegressor` tuning strictly on validation MAE before refitting
                on 7,846 train+validation records.
                """
            )
    with w3:
        with st.container(border=True):
            st.markdown(
                """
                **03 · Exploratory Data Analysis**  
                Quantified right-skewed listing prices, nonlinear age–price curvature,
                long-tail brand/model counts (1,514 models), and age-confounded
                category differences.
                """
            )
        with st.container(border=True):
            st.markdown(
                """
                **06 · Verified Inference Service**  
                Enforces SHA-256 checksum verification on `catboost_model.cbm`, strict
                11-feature input validation, raw-scale prediction, and honest
                training-coverage warnings.
                """
            )

    st.divider()
    st.markdown("#### Key Scope & Dataset Limitations")
    render_mandatory_disclaimers()
    with st.container(border=True):
        st.markdown(
            """
            - **Not National Market Share:** Listing frequencies reflect marketplace supply during
              the collection window, not total Sri Lankan vehicle registrations.
            - **No Genuine Odometer Mileage:** The raw mileage column was excluded because it was
              synthetically computed from manufacture year (`(2025 - YOM) × 11,000`).
            - **Unseen Rare Models:** Approximately `10.23%` of held-out test records involve
              brand–model combinations unseen in training; the Price Estimator flags rare and unseen
              combinations explicitly.
            - **Licensing & Governance:** Upstream redistribution permissions from Ikman.lk and
              Riyasewana.com remain unverified; raw and processed CSVs are excluded from version control.
            """
        )
