"""Task 10: Final Model Evaluation, Subgroup Analysis, Charts, Persistence, and Reports."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import catboost
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn

from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    PREDICTION_FEATURES,
    TARGET_COLUMN,
)
from src.train_baseline import build_baseline_estimator
from src.train_catboost import DEFAULT_CATBOOST_PARAMS, fit_catboost_model, predict_catboost
from src.training_utils import (
    DEFAULT_FIGURES_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_REPORTS_DIR,
    NONNEGATIVE_PREDICTION_POLICY,
    PROJECT_ROOT,
    RANDOM_SEED,
    apply_nonnegative_policy,
    compute_regression_metrics,
    load_catboost_model,
    load_sklearn_model,
    prepare_features_and_target,
    round_metric,
    save_catboost_model,
    save_sklearn_model,
    to_builtin,
    verify_group_isolation,
)

PRICE_AXIS_LABEL = "Listing price (original dataset units)"

EVALUATION_FIGURE_FILES: dict[str, str] = {
    "model_error_comparison": "model_error_comparison.png",
    "model_r2_comparison": "model_r2_comparison.png",
    "actual_vs_predicted_aggregated": "actual_vs_predicted_aggregated.png",
    "residual_distribution": "residual_distribution.png",
    "catboost_feature_importance": "catboost_feature_importance.png",
}


def evaluate_brand_model_subgroups(
    train_pop_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_test: pd.Series,
    y_pred_raw: np.ndarray,
) -> dict[str, Any]:
    """Evaluate test MAE/RMSE across seen, unseen, and rare (<10) brand-model subgroups."""
    tr_bm = train_pop_df["brand"].astype(str) + " | " + train_pop_df["model"].astype(str)
    te_bm = test_df["brand"].astype(str) + " | " + test_df["model"].astype(str)

    train_counts = tr_bm.value_counts()
    te_train_freq = te_bm.map(train_counts).fillna(0).astype(int)

    masks = {
        "seen_brand_model": te_train_freq >= 1,
        "unseen_brand_model": te_train_freq == 0,
        "seen_rare_brand_model_1_to_9": (te_train_freq >= 1) & (te_train_freq < 10),
        "seen_common_brand_model_ge_10": te_train_freq >= 10,
        "rare_or_unseen_lt_10_overlapping": te_train_freq < 10,
    }

    y_t = np.asarray(y_test, dtype="float64")
    y_p = np.asarray(y_pred_raw, dtype="float64")

    subgroups: dict[str, Any] = {}
    for name, mask in masks.items():
        idx = np.where(mask.to_numpy())[0]
        if len(idx) == 0:
            subgroups[name] = {"n_samples": 0, "share_pct": 0.0, "metrics": None}
        else:
            subgroups[name] = {
                "n_samples": int(len(idx)),
                "share_pct": round((len(idx) / len(y_t)) * 100, 2),
                "metrics": compute_regression_metrics(y_t[idx], y_p[idx]),
            }

    return {
        "overlap_rule": (
            "'seen_brand_model' (freq >= 1) and 'unseen_brand_model' (freq == 0) partition the "
            "test set cleanly; 'seen_brand_model' further partitions into 'seen_rare_brand_model_1_to_9' "
            "and 'seen_common_brand_model_ge_10'. 'rare_or_unseen_lt_10_overlapping' combines freq == 0 "
            "and 1 <= freq < 10."
        ),
        "subgroups": subgroups,
    }


def generate_evaluation_figures(
    baseline_val_metrics: dict[str, Any],
    catboost_val_metrics: dict[str, Any],
    baseline_test_metrics: dict[str, Any],
    catboost_test_metrics: dict[str, Any],
    y_test: pd.Series,
    best_model_pred_clean: np.ndarray,
    best_model_label: str,
    catboost_feature_importances: list[dict[str, Any]],
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> dict[str, str]:
    """Generate the five required aggregate academic-quality PNG evaluation charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: dict[str, str] = {}

    def _save(fig: plt.Figure, key: str) -> None:
        out_path = figures_dir / EVALUATION_FIGURE_FILES[key]
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved[key] = (
            str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if out_path.is_relative_to(PROJECT_ROOT)
            else str(out_path)
        )

    # 1. Baseline vs CatBoost MAE & RMSE comparison (Validation and Test)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    labels = ["Baseline\n(Linear)", "Advanced\n(CatBoost)"]
    x = np.arange(len(labels))
    width = 0.34

    for ax, metric_key, title in [
        (axes[0], "mae", "MAE Comparison (Lower is Better)"),
        (axes[1], "rmse", "RMSE Comparison (Lower is Better)"),
    ]:
        val_vals = [baseline_val_metrics[metric_key], catboost_val_metrics[metric_key]]
        test_vals = [baseline_test_metrics[metric_key], catboost_test_metrics[metric_key]]
        b1 = ax.bar(x - width / 2, val_vals, width, label="Validation (n=1,406)", color="#4c72b0")
        b2 = ax.bar(x + width / 2, test_vals, width, label="Held-out Test (n=1,427)", color="#dd8452")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + max(test_vals + val_vals) * 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(PRICE_AXIS_LABEL)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(test_vals + val_vals) * 1.18)
        ax.legend()
    fig.suptitle("Baseline vs. CatBoost Error Metrics (Original Dataset Scale)", fontsize=12, y=1.02)
    _save(fig, "model_error_comparison")

    # 2. Model R² comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    val_r2 = [baseline_val_metrics["r2"], catboost_val_metrics["r2"]]
    test_r2 = [baseline_test_metrics["r2"], catboost_test_metrics["r2"]]
    b1 = ax.bar(x - width / 2, val_r2, width, label="Validation (n=1,406)", color="#4c72b0")
    b2 = ax.bar(x + width / 2, test_r2, width, label="Held-out Test (n=1,427)", color="#55a868")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("R-squared (R²)")
    ax.set_ylim(min(0.0, min(val_r2 + test_r2) - 0.05), min(1.05, max(val_r2 + test_r2) + 0.12))
    ax.set_title("Model R² Comparison (Validation vs. Held-out Test)", fontsize=11.5)
    ax.legend()
    _save(fig, "model_r2_comparison")

    # 3. Aggregated actual-versus-predicted visualization (quantile bins, n >= 20 per bin)
    y_true_arr = np.asarray(y_test, dtype="float64")
    df_ap = pd.DataFrame({"actual": y_true_arr, "predicted": best_model_pred_clean})
    df_ap["bin"] = pd.qcut(df_ap["actual"], q=min(20, max(2, len(df_ap) // 30)), duplicates="drop")
    agg = df_ap.groupby("bin", observed=True).agg(
        actual_median=("actual", "median"),
        pred_median=("predicted", "median"),
        pred_q25=("predicted", lambda s: float(s.quantile(0.25))),
        pred_q75=("predicted", lambda s: float(s.quantile(0.75))),
        count=("actual", "count"),
    )
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    yerr_low = np.maximum(agg["pred_median"] - agg["pred_q25"], 0.0)
    yerr_high = np.maximum(agg["pred_q75"] - agg["pred_median"], 0.0)
    ax.errorbar(
        agg["actual_median"],
        agg["pred_median"],
        yerr=[yerr_low, yerr_high],
        fmt="o-",
        color="#2b6cb0",
        ecolor="#93c5fd",
        elinewidth=2.0,
        capsize=3,
        label="Quantile-binned median (error bars = IQR)",
    )
    lim_max = float(max(agg["actual_median"].max(), agg["pred_q75"].max()) * 1.08)
    ax.plot([0, lim_max], [0, lim_max], linestyle="--", color="#dc2626", linewidth=1.5, label="Ideal (y = x)")
    ax.set_xlabel(f"Actual {PRICE_AXIS_LABEL}")
    ax.set_ylabel(f"Predicted {PRICE_AXIS_LABEL}")
    ax.set_title(
        f"Aggregated Actual vs. Predicted ({best_model_label})\nHeld-out Test Set (n={len(df_ap):,}, 20 quantile bins)",
        fontsize=11,
    )
    ax.legend()
    _save(fig, "actual_vs_predicted_aggregated")

    # 4. Residual distribution (actual - predicted)
    residuals = y_true_arr - best_model_pred_clean
    p1, p99 = float(np.percentile(residuals, 1)), float(np.percentile(residuals, 99))
    clipped_res = residuals[(residuals >= p1) & (residuals <= p99)]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.hist(clipped_res, bins=40, color="#6b46c1", edgecolor="white", alpha=0.88)
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.6, label="Zero residual")
    med_res = float(np.median(residuals))
    ax.axvline(med_res, color="#d97706", linestyle="-.", linewidth=1.6, label=f"Median residual: {med_res:.2f}")
    ax.set_xlabel(f"Residual: Actual - Predicted ({PRICE_AXIS_LABEL})")
    ax.set_ylabel("Number of test listings")
    ax.set_title(
        f"Test Residual Distribution ({best_model_label}, 1st–99th pct shown)\nHeld-out Test Set (n={len(residuals):,})",
        fontsize=11,
    )
    ax.legend()
    _save(fig, "residual_distribution")

    # 5. CatBoost native global feature importance
    fi_df = pd.DataFrame(catboost_feature_importances).sort_values("importance_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    bars = ax.barh(fi_df["feature"], fi_df["importance_pct"], color="#2f855a", alpha=0.9)
    max_imp = float(fi_df["importance_pct"].max()) if not fi_df.empty else 1.0
    for bar, val in zip(bars, fi_df["importance_pct"]):
        ax.text(val + max_imp * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max_imp * 1.18)
    ax.set_xlabel("CatBoost native feature importance (%)")
    ax.set_ylabel("Feature")
    ax.set_title(
        "CatBoost Global Feature Importance (PredictionValuesChange)\nDescriptive model attribution — not causal evidence",
        fontsize=11,
    )
    _save(fig, "catboost_feature_importance")

    return saved


def run_final_evaluation_and_persistence(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    chrono_train_df: pd.DataFrame,
    chrono_test_df: pd.DataFrame,
    baseline_val_summary: dict[str, Any],
    catboost_default_summary: dict[str, Any],
    tuning_summary: dict[str, Any],
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> dict[str, Any]:
    """Lock configs, refit on train+val (7,846 rows), evaluate on test & chrono, persist & report."""
    # --- Lock configurations using validation results only ---
    locked_baseline = baseline_val_summary["selected_config"]
    locked_catboost_trial = tuning_summary["best_trial"]

    baseline_val_mae = locked_baseline["validation_metrics"]["mae"]
    catboost_val_mae = locked_catboost_trial["validation_metrics"]["mae"]
    recommended_model_key = "catboost" if catboost_val_mae < baseline_val_mae else "baseline"

    # Combine train + validation (7,846 rows) and verify zero group overlap with test
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    verify_group_isolation(train_val_df, test_df, "train+validation vs test")

    x_tv, y_tv = prepare_features_and_target(train_val_df)
    x_test, y_test = prepare_features_and_target(test_df)

    # --- Refit locked Baseline on train+val (7,846 rows) ---
    t0 = time.perf_counter()
    final_baseline_model = build_baseline_estimator(
        estimator_type=locked_baseline["estimator_type"],
        target_transform=locked_baseline["target_transform"],
        ridge_alpha=locked_baseline.get("ridge_alpha") or 1.0,
    )
    final_baseline_model.fit(x_tv, y_tv)
    baseline_refit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    baseline_test_pred_raw = final_baseline_model.predict(x_test)
    baseline_infer_sec = time.perf_counter() - t1
    baseline_test_metrics = compute_regression_metrics(y_test, baseline_test_pred_raw)

    # --- Refit locked CatBoost on train+val using validation-selected effective_iterations ---
    cb_final_params = dict(DEFAULT_CATBOOST_PARAMS)
    cb_final_params.update(locked_catboost_trial["params"])
    cb_final_params["iterations"] = int(locked_catboost_trial["effective_iterations"])
    cb_target_tf = locked_catboost_trial["target_transform"]

    final_catboost_model, cb_refit_trees, cb_refit_sec = fit_catboost_model(
        x_train=x_tv,
        y_train=y_tv,
        params=cb_final_params,
        target_transform=cb_target_tf,
        x_val=None,
        y_val=None,
        early_stopping_rounds=None,
    )
    cb_test_pred_raw, cb_infer_sec = predict_catboost(
        final_catboost_model, x_test, target_transform=cb_target_tf
    )
    catboost_test_metrics = compute_regression_metrics(y_test, cb_test_pred_raw)

    # Relative improvement of CatBoost vs Baseline on held-out test set
    def _rel_improvement(base: float, adv: float, lower_is_better: bool = True) -> float | None:
        if base == 0:
            return None
        pct = ((base - adv) / abs(base)) * 100.0 if lower_is_better else ((adv - base) / abs(base)) * 100.0
        return round_metric(pct, 2)

    comparison = {
        "mae_improvement_pct_vs_baseline": _rel_improvement(
            baseline_test_metrics["mae"], catboost_test_metrics["mae"], lower_is_better=True
        ),
        "rmse_improvement_pct_vs_baseline": _rel_improvement(
            baseline_test_metrics["rmse"], catboost_test_metrics["rmse"], lower_is_better=True
        ),
        "r2_delta_vs_baseline": round_metric(
            catboost_test_metrics["r2"] - baseline_test_metrics["r2"], 4
        ),
        "catboost_outperforms_baseline_on_test_mae": bool(
            catboost_test_metrics["mae"] < baseline_test_metrics["mae"]
        ),
    }

    # --- Unseen-category subgroup evaluation on test set ---
    subgroups_baseline = evaluate_brand_model_subgroups(
        train_val_df, test_df, y_test, baseline_test_pred_raw
    )
    subgroups_catboost = evaluate_brand_model_subgroups(
        train_val_df, test_df, y_test, cb_test_pred_raw
    )

    # --- Secondary Chronological Evaluation (separate evaluation-only models) ---
    x_ctr, y_ctr = prepare_features_and_target(chrono_train_df)
    x_cte, y_cte = prepare_features_and_target(chrono_test_df)

    t_cb0 = time.perf_counter()
    chrono_base_model = build_baseline_estimator(
        estimator_type=locked_baseline["estimator_type"],
        target_transform=locked_baseline["target_transform"],
        ridge_alpha=locked_baseline.get("ridge_alpha") or 1.0,
    )
    chrono_base_model.fit(x_ctr, y_ctr)
    chrono_base_train_sec = time.perf_counter() - t_cb0
    chrono_base_pred = chrono_base_model.predict(x_cte)
    chrono_base_metrics = compute_regression_metrics(y_cte, chrono_base_pred)

    chrono_cb_model, chrono_cb_trees, chrono_cb_train_sec = fit_catboost_model(
        x_train=x_ctr,
        y_train=y_ctr,
        params=cb_final_params,
        target_transform=cb_target_tf,
        x_val=None,
        y_val=None,
        early_stopping_rounds=None,
    )
    chrono_cb_pred, _ = predict_catboost(chrono_cb_model, x_cte, target_transform=cb_target_tf)
    chrono_cb_metrics = compute_regression_metrics(y_cte, chrono_cb_pred)

    # --- CatBoost native global feature importance ---
    raw_imp = final_catboost_model.get_feature_importance()
    imp_sum = float(np.sum(raw_imp)) or 1.0
    catboost_feature_importances = sorted(
        [
            {
                "feature": feat,
                "importance_pct": round_metric((float(val) / imp_sum) * 100.0, 2),
            }
            for feat, val in zip(PREDICTION_FEATURES, raw_imp)
        ],
        key=lambda item: item["importance_pct"],
        reverse=True,
    )

    # --- Generate 5 academic evaluation charts ---
    best_pred_clean, _ = apply_nonnegative_policy(
        cb_test_pred_raw if recommended_model_key == "catboost" else baseline_test_pred_raw
    )
    best_label = "Tuned CatBoostRegressor" if recommended_model_key == "catboost" else locked_baseline["name"]

    figure_paths = generate_evaluation_figures(
        baseline_val_metrics=locked_baseline["validation_metrics"],
        catboost_val_metrics=locked_catboost_trial["validation_metrics"],
        baseline_test_metrics=baseline_test_metrics,
        catboost_test_metrics=catboost_test_metrics,
        y_test=y_test,
        best_model_pred_clean=best_pred_clean,
        best_model_label=best_label,
        catboost_feature_importances=catboost_feature_importances,
        figures_dir=figures_dir,
    )

    # --- Persist models locally and verify exact reload prediction equivalence ---
    baseline_model_path = models_dir / "baseline_linear_pipeline.joblib"
    catboost_model_path = models_dir / "catboost_model.cbm"
    baseline_sha = save_sklearn_model(final_baseline_model, baseline_model_path)
    catboost_sha = save_catboost_model(final_catboost_model, catboost_model_path)

    reloaded_baseline = load_sklearn_model(baseline_model_path)
    reloaded_catboost = load_catboost_model(catboost_model_path)

    sample_x = x_test.head(25)
    base_reload_ok = bool(
        np.allclose(final_baseline_model.predict(sample_x), reloaded_baseline.predict(sample_x))
    )
    cb_orig_p, _ = predict_catboost(final_catboost_model, sample_x, target_transform=cb_target_tf)
    cb_relo_p, _ = predict_catboost(reloaded_catboost, sample_x, target_transform=cb_target_tf)
    cb_reload_ok = bool(np.allclose(cb_orig_p, cb_relo_p))

    if not (base_reload_ok and cb_reload_ok):
        raise RuntimeError("Reloaded model predictions did not match in-memory model predictions!")

    # --- Assemble structured metrics & metadata ---
    model_metrics: dict[str, Any] = {
        "random_seed": RANDOM_SEED,
        "prediction_policy": NONNEGATIVE_PREDICTION_POLICY,
        "primary_selection_metric": "validation_mae_original_scale",
        "task07_baseline_validation": {
            "candidates": baseline_val_summary["candidates"],
            "selected_config": locked_baseline,
            "selection_rationale": baseline_val_summary["selection_rationale"],
        },
        "task08_catboost_default_validation": catboost_default_summary,
        "task09_catboost_tuning_summary": {
            "total_attempted": tuning_summary["total_attempted"],
            "total_succeeded": tuning_summary["total_succeeded"],
            "total_failed": tuning_summary["total_failed"],
            "best_trial": locked_catboost_trial,
        },
        "locked_deployment_selection": {
            "recommended_model": recommended_model_key,
            "selected_baseline_name": locked_baseline["name"],
            "selected_catboost_trial_id": locked_catboost_trial["trial_id"],
            "selection_basis": "Validation MAE on original target scale (before accessing test set).",
            "refit_population_rows": int(len(train_val_df)),
            "test_population_rows": int(len(test_df)),
            "train_val_vs_test_group_overlap": 0,
        },
        "task10_primary_test_evaluation": {
            "baseline": {
                "config_name": locked_baseline["name"],
                "estimator_type": locked_baseline["estimator_type"],
                "target_transform": locked_baseline["target_transform"],
                "refit_runtime_sec": round_metric(baseline_refit_sec),
                "test_inference_runtime_sec": round_metric(baseline_infer_sec),
                "test_metrics": baseline_test_metrics,
                "brand_model_subgroups": subgroups_baseline,
            },
            "catboost": {
                "trial_id": locked_catboost_trial["trial_id"],
                "target_transform": cb_target_tf,
                "final_iterations": cb_refit_trees,
                "params": cb_final_params,
                "refit_runtime_sec": round_metric(cb_refit_sec),
                "test_inference_runtime_sec": round_metric(cb_infer_sec),
                "test_metrics": catboost_test_metrics,
                "brand_model_subgroups": subgroups_catboost,
                "global_feature_importance": catboost_feature_importances,
            },
            "comparison": comparison,
        },
        "secondary_chronological_evaluation": {
            "note": (
                "Secondary historical robustness check using separate evaluation-only models fit on "
                "chrono_train.csv and evaluated on chrono_test.csv (3-day window 2025-02-03 to 2025-02-05). "
                "Partially overlaps the primary experiment population; not an independent external dataset."
            ),
            "chrono_train_rows": int(len(chrono_train_df)),
            "chrono_test_rows": int(len(chrono_test_df)),
            "chrono_train_date_range": [
                str(chrono_train_df["listing_date"].min()),
                str(chrono_train_df["listing_date"].max()),
            ],
            "chrono_test_date_range": [
                str(chrono_test_df["listing_date"].min()),
                str(chrono_test_df["listing_date"].max()),
            ],
            "baseline": {
                "train_runtime_sec": round_metric(chrono_base_train_sec),
                "metrics": chrono_base_metrics,
            },
            "catboost": {
                "train_runtime_sec": round_metric(chrono_cb_train_sec),
                "effective_iterations": chrono_cb_trees,
                "metrics": chrono_cb_metrics,
            },
        },
        "generated_figures": figure_paths,
        "persisted_artifacts": {
            "baseline_model_path": "models/baseline_linear_pipeline.joblib",
            "baseline_model_sha256": baseline_sha,
            "baseline_reload_verified": base_reload_ok,
            "catboost_model_path": "models/catboost_model.cbm",
            "catboost_model_sha256": catboost_sha,
            "catboost_reload_verified": cb_reload_ok,
        },
    }

    metadata: dict[str, Any] = {
        "schema_version": "1.0.0",
        "project": "LankaAuto AI",
        "recommended_deployment_model": recommended_model_key,
        "prediction_feature_order": PREDICTION_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "target_unit_status": "unverified_original_dataset_scale",
        "prediction_policy": NONNEGATIVE_PREDICTION_POLICY,
        "random_seed": RANDOM_SEED,
        "training_population": {
            "primary_refit_rows": int(len(train_val_df)),
            "primary_test_rows": int(len(test_df)),
            "source_cleaned_dataset_sha256": "6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2",
            "split_strategy": "GroupShuffleSplit (70/15/15 target, seed=42, zero group overlap)",
        },
        "models": {
            "baseline": {
                "artifact_path": "models/baseline_linear_pipeline.joblib",
                "format": "joblib",
                "sha256": baseline_sha,
                "reload_verified": base_reload_ok,
                "config_name": locked_baseline["name"],
                "estimator_type": locked_baseline["estimator_type"],
                "target_transform": locked_baseline["target_transform"],
                "validation_metrics": locked_baseline["validation_metrics"],
                "test_metrics": baseline_test_metrics,
            },
            "catboost": {
                "artifact_path": "models/catboost_model.cbm",
                "format": "catboost_cbm",
                "sha256": catboost_sha,
                "reload_verified": cb_reload_ok,
                "trial_id": locked_catboost_trial["trial_id"],
                "target_transform": cb_target_tf,
                "hyperparameters": cb_final_params,
                "validation_metrics": locked_catboost_trial["validation_metrics"],
                "test_metrics": catboost_test_metrics,
            },
        },
        "library_versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "catboost": catboost.__version__,
            "joblib": joblib.__version__,
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    (reports_dir / "model_metrics.json").write_text(
        json.dumps(model_metrics, indent=2, default=to_builtin) + "\n", encoding="utf-8"
    )
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=to_builtin) + "\n", encoding="utf-8"
    )
    (reports_dir / "model_training_report.md").write_text(
        render_training_report(model_metrics, tuning_summary), encoding="utf-8"
    )
    (reports_dir / "model_evaluation_report.md").write_text(
        render_evaluation_report(model_metrics), encoding="utf-8"
    )

    return model_metrics


def render_training_report(metrics: dict[str, Any], tuning_summary: dict[str, Any]) -> str:
    """Render Task 07–09 training and hyperparameter tuning Markdown report."""
    b_val = metrics["task07_baseline_validation"]
    c_def = metrics["task08_catboost_default_validation"]
    best_t = tuning_summary["best_trial"]

    lines: list[str] = [
        "# Model Training & Hyperparameter Tuning Report — Tasks 07–09",
        "",
        "**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  ",
        "**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  ",
        "**Entry Point:** `python -m src.train_models`  ",
        "**Selection Rule:** Validation MAE on original dataset price scale (primary test set kept untouched during training and tuning).",
        "",
        "---",
        "",
        "## 1. Task 07 — Linear Regression Baseline (Validation Results)",
        "",
        "Linear Regression provides an interpretable, fast linear reference model using `ColumnTransformer` (`OneHotEncoder(handle_unknown='ignore')`, `StandardScaler`, binary passthrough) fit strictly on the 6,440-row training split.",
        "",
        "| Configuration | Target Transform | Val MAE | Val RMSE | Val R² | Val Median AE | Val MAPE % | Train Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in b_val["candidates"]:
        m = c["validation_metrics"]
        lines.append(
            f"| `{c['name']}` | `{c['target_transform']}` | {m['mae']} | {m['rmse']} | {m['r2']} | {m['median_ae']} | {m['mape_pct']} | {c['train_runtime_sec']} |"
        )
    lines.extend(["", f"- **Selection Rationale:** {b_val['selection_rationale']}", ""])

    lines.extend(
        [
            "---",
            "",
            "## 2. Task 08 — Default CatBoost Regressor (Validation Results)",
            "",
            "CatBoostRegressor handles high-cardinality categoricals (`brand`, `model`, `town`) natively via ordered target statistics and captures nonlinear age/engine interactions without sparse one-hot explosion.",
            "",
            "| Configuration | Target Transform | Effective Trees | Val MAE | Val RMSE | Val R² | Train Time (s) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for c in c_def["candidates"]:
        m = c["validation_metrics"]
        lines.append(
            f"| `{c['name']}` | `{c['target_transform']}` | {c['effective_iterations']} | {m['mae']} | {m['rmse']} | {m['r2']} | {c['train_runtime_sec']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Task 09 — Bounded CatBoost Hyperparameter Tuning (Validation Results)",
            "",
            f"- **Strategy:** {tuning_summary['search_strategy']}",
            f"- **Trials:** `{tuning_summary['total_succeeded']}` succeeded / `{tuning_summary['total_attempted']}` attempted (`{tuning_summary['total_failed']}` failed)",
            "",
            "| Trial ID | Target | Depth | LR | Max Iter | L2 | Rand Str | Eff. Trees | Val MAE | Val RMSE | Val R² | Time (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t in tuning_summary["trials"]:
        p = t["params"]
        m = t["validation_metrics"]
        lines.append(
            f"| `{t['trial_id']}` | `{t['target_transform']}` | {p['depth']} | {p['learning_rate']} | {p['iterations']} | {p['l2_leaf_reg']} | {p['random_strength']} | {t['effective_iterations']} | {m['mae']} | {m['rmse']} | {m['r2']} | {t['train_runtime_sec']} |"
        )

    lines.extend(
        [
            "",
            f"- **Selected Tuned CatBoost Configuration:** `{best_t['trial_id']}` (`target_transform={best_t['target_transform']}`, `effective_iterations={best_t['effective_iterations']}`, `params={best_t['params']}`, Val MAE=`{best_t['validation_metrics']['mae']}`, Val RMSE=`{best_t['validation_metrics']['rmse']}`, Val R²=`{best_t['validation_metrics']['r2']}`).",
            "",
        ]
    )
    return "\n".join(lines)


def render_evaluation_report(metrics: dict[str, Any]) -> str:
    """Render Task 10 final held-out test and secondary chronological evaluation report."""
    lock = metrics["locked_deployment_selection"]
    t10 = metrics["task10_primary_test_evaluation"]
    bm = t10["baseline"]["test_metrics"]
    cm = t10["catboost"]["test_metrics"]
    comp = t10["comparison"]
    chrono = metrics["secondary_chronological_evaluation"]
    pers = metrics["persisted_artifacts"]

    lines: list[str] = [
        "# Final Model Evaluation & Comparison Report — Task 10",
        "",
        "**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  ",
        "**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  ",
        f"**Locked Refit Population:** `train + validation` (`{lock['refit_population_rows']:,}` rows; `0` group overlap with held-out test)  ",
        f"**Held-Out Test Set:** `data/processed/test.csv` (`{lock['test_population_rows']:,}` rows; untouched during model selection/tuning)",
        "",
        "> **Metric & Scope Notice:** All error metrics are in **original unconverted dataset units** (historical asking prices from `2024-12-03` to `2025-02-05`). `R²` measures variance explained in regression and is **not** a classification accuracy percentage. MAPE is computed only on positive targets and can over-weight low-priced vehicles.",
        "",
        "---",
        "",
        "## 1. Held-Out Test Set Comparison (`n = 1,427`)",
        "",
        "| Model | Target Transform | MAE | RMSE | R² | Median AE | MAPE % | Mean Actual | Mean Pred | Bias | Pred Range | Refit (s) | Infer (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        f"| Baseline (`{t10['baseline']['config_name']}`) | `{t10['baseline']['target_transform']}` | {bm['mae']} | {bm['rmse']} | {bm['r2']} | {bm['median_ae']} | {bm['mape_pct']} | {bm['mean_actual']} | {bm['mean_predicted']} | {bm['prediction_bias']} | {bm['pred_min']}–{bm['pred_max']} | {t10['baseline']['refit_runtime_sec']} | {t10['baseline']['test_inference_runtime_sec']} |",
        f"| CatBoost (`{t10['catboost']['trial_id']}`) | `{t10['catboost']['target_transform']}` | {cm['mae']} | {cm['rmse']} | {cm['r2']} | {cm['median_ae']} | {cm['mape_pct']} | {cm['mean_actual']} | {cm['mean_predicted']} | {cm['prediction_bias']} | {cm['pred_min']}–{cm['pred_max']} | {t10['catboost']['refit_runtime_sec']} | {t10['catboost']['test_inference_runtime_sec']} |",
        "",
        f"- **Relative Change (CatBoost vs. Baseline):** MAE `{comp['mae_improvement_pct_vs_baseline']}%`, RMSE `{comp['rmse_improvement_pct_vs_baseline']}%`, R² delta `{comp['r2_delta_vs_baseline']:+.4f}`.",
        f"- **Recommended Deployment Model (Locked from Validation):** `{lock['recommended_model']}` (`catboost_outperforms_baseline_on_test_mae = {comp['catboost_outperforms_baseline_on_test_mae']}`).",
        f"- **Prediction Policy:** {metrics['prediction_policy']}",
        "",
        "---",
        "",
        "## 2. Seen vs. Unseen Brand-Model Robustness (`test.csv` vs. `7,846`-row Refit Population)",
        "",
        f"{t10['catboost']['brand_model_subgroups']['overlap_rule']}",
        "",
        "| Subgroup | n | Share % | Baseline MAE | Baseline RMSE | CatBoost MAE | CatBoost RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    b_sub = t10["baseline"]["brand_model_subgroups"]["subgroups"]
    c_sub = t10["catboost"]["brand_model_subgroups"]["subgroups"]
    for name in (
        "seen_brand_model",
        "unseen_brand_model",
        "seen_common_brand_model_ge_10",
        "seen_rare_brand_model_1_to_9",
        "rare_or_unseen_lt_10_overlapping",
    ):
        bs = b_sub[name]
        cs = c_sub[name]
        b_mae = bs["metrics"]["mae"] if bs["metrics"] else "N/A"
        b_rmse = bs["metrics"]["rmse"] if bs["metrics"] else "N/A"
        c_mae = cs["metrics"]["mae"] if cs["metrics"] else "N/A"
        c_rmse = cs["metrics"]["rmse"] if cs["metrics"] else "N/A"
        lines.append(
            f"| `{name}` | {cs['n_samples']:,} | {cs['share_pct']:.2f}% | {b_mae} | {b_rmse} | {c_mae} | {c_rmse} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Secondary Chronological Evaluation (`chrono_train` -> `chrono_test`)",
            "",
            f"- **Caveat:** {chrono['note']}",
            f"- **Chronological Train:** `{chrono['chrono_train_rows']:,}` rows (`{chrono['chrono_train_date_range'][0]}` to `{chrono['chrono_train_date_range'][1]}`)",
            f"- **Chronological Test:** `{chrono['chrono_test_rows']:,}` rows (`{chrono['chrono_test_date_range'][0]}` to `{chrono['chrono_test_date_range'][1]}`)",
            "",
            "| Model (Evaluation-Only Chronological Refit) | MAE | RMSE | R² | Median AE | MAPE % |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Baseline (`{t10['baseline']['config_name']}`) | {chrono['baseline']['metrics']['mae']} | {chrono['baseline']['metrics']['rmse']} | {chrono['baseline']['metrics']['r2']} | {chrono['baseline']['metrics']['median_ae']} | {chrono['baseline']['metrics']['mape_pct']} |",
            f"| CatBoost (`{t10['catboost']['trial_id']}`) | {chrono['catboost']['metrics']['mae']} | {chrono['catboost']['metrics']['rmse']} | {chrono['catboost']['metrics']['r2']} | {chrono['catboost']['metrics']['median_ae']} | {chrono['catboost']['metrics']['mape_pct']} |",
            "",
            "---",
            "",
            "## 4. CatBoost Global Feature Importance (Non-Causal)",
            "",
            "| Feature | Relative Importance (%) |",
            "|---|---:|",
        ]
    )
    for item in t10["catboost"]["global_feature_importance"]:
        lines.append(f"| `{item['feature']}` | {item['importance_pct']:.2f}% |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Persisted Artifacts & Generated Figures",
            "",
            f"- **Baseline Pipeline (Local-Only, Ignored by Git):** `{pers['baseline_model_path']}` (SHA-256: `{pers['baseline_model_sha256']}`, reload verified: `{pers['baseline_reload_verified']}`)",
            f"- **CatBoost Model (Local-Only, Ignored by Git):** `{pers['catboost_model_path']}` (SHA-256: `{pers['catboost_model_sha256']}`, reload verified: `{pers['catboost_reload_verified']}`)",
            "- **Tracked Metadata:** `models/model_metadata.json`",
            "- **Evaluation Figures:**",
        ]
    )
    for k, p in metrics["generated_figures"].items():
        lines.append(f"  - `{k}`: `{p}`")
    lines.append("")
    return "\n".join(lines)
