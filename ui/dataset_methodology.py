"""Dataset & Methodology page for LankaAuto AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import (
    load_json_artifact,
    render_figure_if_exists,
    render_mandatory_disclaimers,
    render_page_header,
)


def render_dataset_methodology_page() -> None:
    """Render dataset provenance, cleaning, splitting, and modeling methodology."""
    render_page_header(
        title="Dataset & Methodology",
        subtitle=(
            "Data provenance, quality audit findings, cleaning pipeline, leakage-aware splitting, "
            "and academic evaluation protocol for CM3720 Machine Learning."
        ),
    )

    preproc = load_json_artifact("reports/preprocessing_metrics.json") or {}
    split_m = load_json_artifact("reports/data_split_metrics.json") or {}
    schema = load_json_artifact("models/feature_schema.json") or {}

    st.subheader("1. Dataset Source & Provenance")
    st.markdown(
        """
        - **Dataset Name:** *SriLankan Vehicle(Car) Price Dataset* (Publisher: Prasad Nirmal, Kaggle)
        - **Original Kaggle URL:** https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset
        - **Original Marketplaces:** Scraped vehicle listings from **Ikman.lk** and **Riyasewana.com**
        - **Collection Window:** `2024-12-03` to `2025-02-05` (`64` days — historical snapshot)
        - **Declared Kaggle License:** MIT (confirmed via project owner screenshot). **Upstream
          redistribution permissions from Ikman.lk and Riyasewana.com remain unverified**, so raw
          and processed CSVs are excluded from version control and never exposed through this UI.
        """
    )

    st.divider()
    st.subheader("2. Data Cleaning & Deterministic Mileage Removal")
    steps = preproc.get("step_accounting", [])
    if steps:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Step": s["step"],
                        "Rows Before": s["rows_before"],
                        "Rows Removed": s["rows_removed"],
                        "Rows After": s["rows_after"],
                        "Rule": s["description"],
                    }
                    for s in steps
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    st.markdown(
        """
        - **Raw to Cleaned:** `9,788` rows × `17` columns → `9,273` rows × `13` columns (`515` rows removed: `18` confirmed non-index duplicates, `94` `NEW` vehicles, `403` `Ongoing Lease` listings).
        - **Why `Millage(KM)` Was Removed:** Task 03 auditing proved that across all `9,788` raw rows,
          `Millage(KM) = (2025 - YOM) × 11,000` (Pearson `r = -1.0`, zero exceptions). Because it
          was synthetically generated from manufacture year rather than independently observed
          odometer readings, keeping it adds zero new information and introduces exact
          multicollinearity for Linear Regression.
        - **Other Excluded Columns:** `Unnamed: 0` (exported index artifact), `Condition` (constant
          `'USED'`), and `Leasing` (constant `'No Leasing'`).
        """
    )

    st.divider()
    st.subheader("3. Canonical Feature Schema (11 Prediction Features)")
    features = schema.get("features", [])
    if features:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Order": f["order"],
                        "Feature": f["name"],
                        "Role": f["role"],
                        "Dtype": f["dtype"],
                        "Description": f["meaning"],
                    }
                    for f in features
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "Target: `price` (preserved in original numeric scale; displayed in LKR assuming 1 unit = 1 LKR Lakh = LKR 100,000). "
        "Metadata: `listing_date` (used only for temporal evaluation, strictly excluded from model inputs)."
    )

    st.divider()
    st.subheader("4. Leakage-Aware Group Splitting")
    prim = split_m.get("primary_group_splits", {})
    grp = split_m.get("grouping", {})
    if prim:
        split_df = pd.DataFrame(
            [
                {
                    "Partition": name,
                    "Records": prim[name]["rows"],
                    "Share (%)": prim[name]["row_share_pct"],
                    "Unique Vehicle Groups": prim[name]["unique_groups"],
                    "Date Range": f"{prim[name]['listing_date_min']} to {prim[name]['listing_date_max']}",
                }
                for name in ("train", "validation", "test")
                if name in prim
            ]
        )
        st.dataframe(split_df, hide_index=True, width="stretch")

    st.markdown(
        f"""
        - **Grouping Strategy:** Deterministic SHA-256 hash over 7 core vehicle attributes
          (`brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`;
          excluding `price` and `listing_date`), forming `{grp.get('unique_groups', 8256):,}` unique
          groups across `9,273` rows (`685` multi-row groups).
        - **Why Grouping Matters:** Without group-aware splitting (`GroupShuffleSplit`, `seed=42`),
          relisted vehicles posted on multiple dates or across both marketplaces could appear in
          both training and test sets, artificially inflating evaluation scores.
        - **Important Distinction:** These groups represent *possible relistings or
          identical-specification vehicles*, not confirmed identical physical vehicles.
        """
    )

    st.divider()
    st.subheader("5. Model Training, Tuning & Selection Rationale")
    st.markdown(
        """
        - **Baseline (`LinearRegression` + `log1p`):** Fitted in a `scikit-learn` `Pipeline`
          (`OneHotEncoder(handle_unknown='ignore')`, `StandardScaler`, binary passthrough) strictly
          on training data to establish a fast, transparent linear benchmark.
        - **Advanced (`CatBoostRegressor`):** Handles high-cardinality categoricals (`brand`,
          `model`, `town`) natively and learns nonlinear age–displacement interactions.
        - **Validation-Only Selection:** All 10 bounded hyperparameter trials were ranked strictly
          on validation MAE (`n = 1,406`), locking `T09_raw_d8_lr005_i800_l25` (`iterations=778`)
          before refitting on `train + validation` (`7,846` rows) and evaluating once on the
          untouched `1,427`-row held-out test set.
        """
    )

    st.divider()
    st.subheader("6. Aggregate Exploratory Data Analysis Highlights")
    e1, e2 = st.columns(2)
    with e1:
        render_figure_if_exists(
            "price_distribution.png",
            "Historical listing price distribution (n = 9,273; Lakhs assumed, 1 unit = LKR 100,000).",
        )
    with e2:
        render_figure_if_exists(
            "top_vehicle_brands.png",
            "Top 10 brands by listing count (marketplace supply, not national market share).",
        )
    e3, e4 = st.columns(2)
    with e3:
        render_figure_if_exists(
            "year_vs_price.png",
            "Aggregated manufacture year vs. listing price (Lakhs assumed, 1 unit = LKR 100,000).",
        )
    with e4:
        render_figure_if_exists(
            "engine_vs_price.png",
            "Aggregated engine capacity vs. listing price (Lakhs assumed, 1 unit = LKR 100,000).",
        )

    st.divider()
    st.subheader("7. Known Limitations")
    render_mandatory_disclaimers()
    st.markdown(
        """
        - No genuine odometer mileage is available in the source dataset.
        - Predictions estimate seller-posted asking prices rather than confirmed final sale prices.
        - Long-tail vehicle trims (`1,514` models) result in ~10.2% unseen `brand_model` test rows,
          where error is higher than on common models.
        - Upstream marketplace redistribution rights remain unverified.
        """
    )
