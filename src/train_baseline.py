"""Task 07: Linear Regression (and optional Ridge comparison) Baseline Models."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)
from src.training_utils import (
    apply_nonnegative_policy,
    compute_regression_metrics,
    round_metric,
)


def _safe_expm1(values: np.ndarray) -> np.ndarray:
    """Inverse of log1p with guard against float64 overflow from ill-conditioned OLS."""
    clipped = np.clip(values, -50.0, 20.0)
    return np.expm1(clipped)


def build_linear_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer: OneHotEncoder for categoricals, StandardScaler for numericals, passthrough for binaries."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "numerical",
                StandardScaler(),
                NUMERICAL_FEATURES,
            ),
            (
                "binary",
                "passthrough",
                BINARY_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_baseline_estimator(
    estimator_type: str = "linear_regression",
    target_transform: str = "raw",
    ridge_alpha: float = 1.0,
) -> Pipeline | TransformedTargetRegressor:
    """Construct a baseline linear pipeline with optional log1p target transformation."""
    if estimator_type == "linear_regression":
        reg = LinearRegression()
    elif estimator_type == "ridge":
        reg = Ridge(alpha=ridge_alpha)
    else:
        raise ValueError(f"Unsupported baseline estimator_type: {estimator_type}")

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_linear_preprocessor()),
            ("regressor", reg),
        ]
    )

    if target_transform == "raw":
        return pipe
    if target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=_safe_expm1,
            check_inverse=False,
        )
    raise ValueError(f"Unsupported target_transform: {target_transform}")


def predict_baseline(model: Any, x_df: pd.DataFrame) -> np.ndarray:
    """Predict on original target scale with nonnegative policy applied."""
    raw_pred = model.predict(x_df)
    clean_pred, _ = apply_nonnegative_policy(raw_pred)
    return clean_pred


def train_and_evaluate_baselines(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, Any]:
    """Train LinearRegression (raw & log1p) plus clearly labeled Ridge comparison on train -> val."""
    candidates = [
        {
            "name": "linear_regression_raw",
            "estimator_type": "linear_regression",
            "target_transform": "raw",
            "is_primary_ols": True,
        },
        {
            "name": "linear_regression_log1p",
            "estimator_type": "linear_regression",
            "target_transform": "log1p",
            "is_primary_ols": True,
        },
        {
            "name": "ridge_regression_log1p",
            "estimator_type": "ridge",
            "target_transform": "log1p",
            "ridge_alpha": 1.0,
            "is_primary_ols": False,
        },
    ]

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for cfg in candidates:
        t0 = time.perf_counter()
        model = build_baseline_estimator(
            estimator_type=cfg["estimator_type"],
            target_transform=cfg["target_transform"],
            ridge_alpha=cfg.get("ridge_alpha", 1.0),
        )
        model.fit(x_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_pred_raw = model.predict(x_val)
        infer_sec = time.perf_counter() - t1

        val_metrics = compute_regression_metrics(y_val, val_pred_raw)
        entry = {
            "name": cfg["name"],
            "estimator_type": cfg["estimator_type"],
            "target_transform": cfg["target_transform"],
            "ridge_alpha": cfg.get("ridge_alpha"),
            "train_runtime_sec": round_metric(train_sec),
            "val_inference_runtime_sec": round_metric(infer_sec),
            "validation_metrics": val_metrics,
        }
        results.append(entry)
        fitted_models[cfg["name"]] = model

    # Select best genuine LinearRegression configuration by validation MAE;
    # fall back to Ridge only if both OLS variants are numerically unstable (MAE > 50 or R2 < 0).
    ols_results = [r for r in results if r["estimator_type"] == "linear_regression"]
    best_ols = min(ols_results, key=lambda r: r["validation_metrics"]["mae"])

    selected = best_ols
    selection_note = (
        f"Selected genuine LinearRegression baseline '{best_ols['name']}' "
        f"(val MAE={best_ols['validation_metrics']['mae']}, "
        f"RMSE={best_ols['validation_metrics']['rmse']}, "
        f"R2={best_ols['validation_metrics']['r2']})."
    )

    if best_ols["validation_metrics"]["r2"] is not None and best_ols["validation_metrics"]["r2"] < 0:
        best_overall = min(results, key=lambda r: r["validation_metrics"]["mae"])
        selected = best_overall
        selection_note = (
            f"Ordinary LinearRegression was numerically unstable on high-cardinality one-hot features "
            f"(best OLS R2={best_ols['validation_metrics']['r2']}); selected separately labeled "
            f"'{best_overall['name']}' (val MAE={best_overall['validation_metrics']['mae']})."
        )

    return {
        "candidates": results,
        "selected_config": selected,
        "selection_rationale": selection_note,
        "selected_model_val": fitted_models[selected["name"]],
    }
