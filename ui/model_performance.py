"""Model Performance Dashboard page for LankaAuto AI (Task 14)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import (
    UNIT_DISCLAIMER,
    format_lakhs,
    format_lkr,
    load_json_artifact,
    render_figure_if_exists,
    render_page_header,
)


def render_model_performance_page() -> None:
    """Render the verified held-out test and chronological evaluation dashboard."""
    render_page_header(
        title="Model Performance Dashboard",
        subtitle=(
            "Verified evaluation results on the untouched 1,427-row held-out test set and "
            "secondary chronological robustness split (error metrics shown in LKR and Lakhs)."
        ),
    )

    metrics = load_json_artifact("reports/model_metrics.json")
    tuning = load_json_artifact("reports/tuning_results.json")
    if metrics is None:
        st.error("Model evaluation metrics (`reports/model_metrics.json`) could not be loaded.")
        return

    t10 = metrics["task10_primary_test_evaluation"]
    base = t10["baseline"]
    cb = t10["catboost"]
    bm = base["test_metrics"]
    cm = cb["test_metrics"]
    comp = t10["comparison"]

    st.subheader("1. Primary Held-Out Test Performance (n = 1,427)")
    st.caption(
        f"Refit population: 7,846 train + validation records (zero vehicle-group overlap with test). "
        f"{UNIT_DISCLAIMER} R² measures regression variance explained and is not a classification accuracy percentage."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "CatBoost Test MAE",
        format_lkr(cm["mae"]),
        f"{format_lakhs(cm['mae'])} · -{comp['mae_improvement_pct_vs_baseline']:.2f}% vs Baseline",
        delta_color="off",
    )
    k2.metric(
        "CatBoost Test RMSE",
        format_lkr(cm["rmse"]),
        f"{format_lakhs(cm['rmse'])} · -{comp['rmse_improvement_pct_vs_baseline']:.2f}% vs Baseline",
        delta_color="off",
    )
    k3.metric(
        "CatBoost Test R²",
        f"{cm['r2']:.4f}",
        f"+{comp['r2_delta_vs_baseline']:.4f} vs Baseline",
        delta_color="normal",
    )
    k4.metric("CatBoost Test MAPE", f"{cm['mape_pct']:.2f}%", f"Baseline: {bm['mape_pct']:.2f}%", delta_color="off")

    comparison_df = pd.DataFrame(
        [
            {
                "Model": f"Linear Regression Baseline ({base['config_name']})",
                "Target": base["target_transform"],
                "MAE (LKR)": format_lkr(bm["mae"]),
                "MAE (Lakhs)": f"{bm['mae']:.2f}",
                "RMSE (LKR)": format_lkr(bm["rmse"]),
                "RMSE (Lakhs)": f"{bm['rmse']:.2f}",
                "R²": bm["r2"],
                "Median AE (LKR)": format_lkr(bm["median_ae"]),
                "MAPE (%)": bm["mape_pct"],
                "Refit (s)": base["refit_runtime_sec"],
            },
            {
                "Model": f"Tuned CatBoost ({cb['trial_id']})",
                "Target": cb["target_transform"],
                "MAE (LKR)": format_lkr(cm["mae"]),
                "MAE (Lakhs)": f"{cm['mae']:.2f}",
                "RMSE (LKR)": format_lkr(cm["rmse"]),
                "RMSE (Lakhs)": f"{cm['rmse']:.2f}",
                "R²": cm["r2"],
                "Median AE (LKR)": format_lkr(cm["median_ae"]),
                "MAPE (%)": cm["mape_pct"],
                "Refit (s)": cb["refit_runtime_sec"],
            },
        ]
    )
    st.dataframe(comparison_df, hide_index=True, width="stretch")

    with st.expander("Metric Definitions & Honest Comparison Notes"):
        st.markdown(
            """
            - **MAE (Mean Absolute Error):** Average absolute error (primary selection metric), displayed in LKR and Lakhs (`1 Lakh = LKR 100,000`, assuming source dataset prices are in LKR lakhs).
            - **RMSE (Root Mean Squared Error):** Penalizes larger errors more heavily; CatBoost's `37.46%` RMSE reduction reflects substantially stronger handling of higher-priced and complex listings.
            - **R² (Coefficient of Determination):** Proportion of test target variance explained (`0.9262` for CatBoost vs `0.8113` for Linear Regression). This is **not** a classification accuracy percentage and is scale-invariant.
            - **Median AE:** Typical (50th-percentile) absolute error; note that Linear Regression achieved a slightly lower overall Median AE (`2.64 Lakhs` / `LKR 263,850` vs `3.08 Lakhs` / `LKR 307,680`) and slightly lower MAE on common seen models, whereas CatBoost wins decisively on overall MAE, RMSE, R², MAPE, and unseen models.
            - **MAPE (Mean Absolute Percentage Error):** Average relative percentage error on positive prices (scale-invariant); can over-weight low-priced vehicles.
            """
        )

    st.divider()
    st.subheader("2. Evaluation Visualizations")
    c1, c2 = st.columns(2)
    with c1:
        render_figure_if_exists(
            "model_error_comparison.png",
            "Baseline vs. CatBoost MAE and RMSE (Lakhs assumed; 1 unit = LKR 100,000).",
        )
    with c2:
        render_figure_if_exists(
            "model_r2_comparison.png",
            "Baseline vs. CatBoost R² comparison (validation and held-out test).",
        )

    c3, c4 = st.columns(2)
    with c3:
        render_figure_if_exists(
            "actual_vs_predicted_aggregated.png",
            "Quantile-binned actual vs. predicted listing prices on the held-out test set (Lakhs assumed; 1 unit = LKR 100,000).",
        )
    with c4:
        render_figure_if_exists(
            "residual_distribution.png",
            "Held-out test residual distribution (actual minus predicted, 1st–99th pct; Lakhs assumed).",
        )

    render_figure_if_exists(
        "catboost_feature_importance.png",
        "CatBoost global feature importance (PredictionValuesChange). Descriptive model attribution only — not causal evidence.",
    )

    st.divider()
    st.subheader("3. Seen, Rare, and Unseen Brand-Model Robustness")
    b_sub = base["brand_model_subgroups"]["subgroups"]
    c_sub = cb["brand_model_subgroups"]["subgroups"]
    sub_rows = []
    for key, label in [
        ("seen_brand_model", "Seen Brand-Model (freq >= 1)"),
        ("unseen_brand_model", "Unseen Brand-Model (freq == 0)"),
        ("seen_common_brand_model_ge_10", "Seen Common (freq >= 10)"),
        ("seen_rare_brand_model_1_to_9", "Seen Rare (freq 1–9)"),
        ("rare_or_unseen_lt_10_overlapping", "Rare or Unseen (freq < 10, overlapping)"),
    ]:
        sub_rows.append(
            {
                "Subgroup": label,
                "Test Records": c_sub[key]["n_samples"],
                "Share (%)": c_sub[key]["share_pct"],
                "Baseline MAE (LKR)": format_lkr(b_sub[key]["metrics"]["mae"]),
                "Baseline MAE (Lakhs)": f"{b_sub[key]['metrics']['mae']:.2f}",
                "CatBoost MAE (LKR)": format_lkr(c_sub[key]["metrics"]["mae"]),
                "CatBoost MAE (Lakhs)": f"{c_sub[key]['metrics']['mae']:.2f}",
                "CatBoost RMSE (LKR)": format_lkr(c_sub[key]["metrics"]["rmse"]),
            }
        )
    st.dataframe(pd.DataFrame(sub_rows), hide_index=True, width="stretch")
    st.caption(
        "Linear Regression slightly edges CatBoost on common seen models (3.89 vs 4.41 Lakhs), "
        "whereas CatBoost cuts unseen brand-model MAE by more than half (11.51 vs 24.28 Lakhs). "
        f"{UNIT_DISCLAIMER}"
    )

    st.divider()
    st.subheader("4. Secondary Chronological Evaluation (Historical Robustness Check)")
    chrono = metrics["secondary_chronological_evaluation"]
    st.warning(
        "This secondary evaluation uses separate evaluation-only models trained on `chrono_train.csv` "
        f"({chrono['chrono_train_rows']:,} rows, {chrono['chrono_train_date_range'][0]} to "
        f"{chrono['chrono_train_date_range'][1]}) and tested on `chrono_test.csv` "
        f"({chrono['chrono_test_rows']:,} rows, 3-day window {chrono['chrono_test_date_range'][0]} "
        f"to {chrono['chrono_test_date_range'][1]}). It partially overlaps the primary experiment "
        "population and is not an independent external validation dataset."
    )
    chrono_df = pd.DataFrame(
        [
            {
                "Evaluation-Only Model": f"Baseline ({base['config_name']})",
                "Chrono MAE (LKR)": format_lkr(chrono["baseline"]["metrics"]["mae"]),
                "Chrono MAE (Lakhs)": f"{chrono['baseline']['metrics']['mae']:.2f}",
                "Chrono RMSE (LKR)": format_lkr(chrono["baseline"]["metrics"]["rmse"]),
                "Chrono R²": chrono["baseline"]["metrics"]["r2"],
                "Chrono MAPE (%)": chrono["baseline"]["metrics"]["mape_pct"],
            },
            {
                "Evaluation-Only Model": f"CatBoost ({cb['trial_id']})",
                "Chrono MAE (LKR)": format_lkr(chrono["catboost"]["metrics"]["mae"]),
                "Chrono MAE (Lakhs)": f"{chrono['catboost']['metrics']['mae']:.2f}",
                "Chrono RMSE (LKR)": format_lkr(chrono["catboost"]["metrics"]["rmse"]),
                "Chrono R²": chrono["catboost"]["metrics"]["r2"],
                "Chrono MAPE (%)": chrono["catboost"]["metrics"]["mape_pct"],
            },
        ]
    )
    st.dataframe(chrono_df, hide_index=True, width="stretch")

    st.divider()
    st.subheader("5. Selected CatBoost Hyperparameters & Tuning Summary")
    p = cb["params"]
    st.markdown(
        f"- **Selected Trial:** `{cb['trial_id']}` (locked strictly from validation MAE = `5.8117`)\n"
        f"- **Parameters:** `target_transform={cb['target_transform']}`, `depth={p['depth']}`, "
        f"`learning_rate={p['learning_rate']}`, `iterations={cb['final_iterations']}`, "
        f"`l2_leaf_reg={p['l2_leaf_reg']}`, `random_strength={p['random_strength']}`, "
        f"`random_seed={p['random_seed']}`"
    )
    if tuning and tuning.get("trials"):
        with st.expander("View All 10 Bounded Tuning Trials (Validation Set, n = 1,406)"):
            t_rows = [
                {
                    "Trial ID": tr["trial_id"],
                    "Target": tr["target_transform"],
                    "Depth": tr["params"]["depth"],
                    "LR": tr["params"]["learning_rate"],
                    "L2": tr["params"]["l2_leaf_reg"],
                    "Eff. Trees": tr["effective_iterations"],
                    "Val MAE": tr["validation_metrics"]["mae"],
                    "Val RMSE": tr["validation_metrics"]["rmse"],
                    "Val R²": tr["validation_metrics"]["r2"],
                    "Time (s)": tr["train_runtime_sec"],
                }
                for tr in tuning["trials"]
            ]
            st.dataframe(pd.DataFrame(t_rows), hide_index=True, width="stretch")
