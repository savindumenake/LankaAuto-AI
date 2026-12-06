"""Task 08: Advanced CatBoostRegressor Model Training (CPU, Native Categoricals)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.feature_engineering import CATEGORICAL_FEATURES
from src.training_utils import (
    RANDOM_SEED,
    apply_nonnegative_policy,
    compute_regression_metrics,
    round_metric,
)

DEFAULT_CATBOOST_PARAMS: dict[str, Any] = {
    "loss_function": "RMSE",
    "iterations": 500,
    "depth": 6,
    "learning_rate": 0.05,
    "l2_leaf_reg": 3.0,
    "random_strength": 1.0,
    "random_seed": RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
}


def fit_catboost_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, Any],
    target_transform: str = "raw",
    x_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    early_stopping_rounds: int | None = 50,
) -> tuple[CatBoostRegressor, int, float]:
    """Fit a CatBoostRegressor with native categorical features and return (model, effective_trees, runtime_sec)."""
    cb_params = dict(DEFAULT_CATBOOST_PARAMS)
    cb_params.update(params)

    model = CatBoostRegressor(**cb_params)

    y_tr_fit = np.log1p(y_train.to_numpy(dtype="float64")) if target_transform == "log1p" else y_train.to_numpy(dtype="float64")

    fit_kwargs: dict[str, Any] = {
        "cat_features": CATEGORICAL_FEATURES,
        "verbose": False,
    }
    if x_val is not None and y_val is not None:
        y_va_fit = (
            np.log1p(y_val.to_numpy(dtype="float64"))
            if target_transform == "log1p"
            else y_val.to_numpy(dtype="float64")
        )
        fit_kwargs["eval_set"] = (x_val, y_va_fit)
        fit_kwargs["use_best_model"] = True
        if early_stopping_rounds is not None:
            fit_kwargs["early_stopping_rounds"] = early_stopping_rounds

    t0 = time.perf_counter()
    model.fit(x_train, y_tr_fit, **fit_kwargs)
    runtime_sec = time.perf_counter() - t0

    best_iter = model.get_best_iteration()
    effective_trees = int(best_iter + 1) if (best_iter is not None and best_iter >= 0) else int(model.tree_count_)
    return model, effective_trees, runtime_sec


def predict_catboost(
    model: CatBoostRegressor,
    x_df: pd.DataFrame,
    target_transform: str = "raw",
) -> tuple[np.ndarray, float]:
    """Generate original-scale predictions from CatBoostRegressor and measure inference time."""
    t0 = time.perf_counter()
    pred_space = np.asarray(model.predict(x_df), dtype="float64")
    if target_transform == "log1p":
        pred_raw = np.expm1(np.clip(pred_space, -50.0, 20.0))
    else:
        pred_raw = pred_space
    infer_sec = time.perf_counter() - t0
    return pred_raw, infer_sec


def predict_catboost_clean(
    model: CatBoostRegressor,
    x_df: pd.DataFrame,
    target_transform: str = "raw",
) -> np.ndarray:
    """Predict on original scale with nonnegative floor policy applied."""
    raw_pred, _ = predict_catboost(model, x_df, target_transform=target_transform)
    clean_pred, _ = apply_nonnegative_policy(raw_pred)
    return clean_pred


def train_and_evaluate_default_catboost(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, Any]:
    """Train initial Task 08 CatBoost configurations (raw vs log1p) on train -> val."""
    configs = [
        {"name": "catboost_default_raw", "target_transform": "raw"},
        {"name": "catboost_default_log1p", "target_transform": "log1p"},
    ]

    results: list[dict[str, Any]] = []
    for cfg in configs:
        model, eff_trees, train_sec = fit_catboost_model(
            x_train=x_train,
            y_train=y_train,
            params=DEFAULT_CATBOOST_PARAMS,
            target_transform=cfg["target_transform"],
            x_val=x_val,
            y_val=y_val,
            early_stopping_rounds=50,
        )
        val_pred_raw, infer_sec = predict_catboost(
            model, x_val, target_transform=cfg["target_transform"]
        )
        val_metrics = compute_regression_metrics(y_val, val_pred_raw)
        results.append(
            {
                "name": cfg["name"],
                "target_transform": cfg["target_transform"],
                "params": dict(DEFAULT_CATBOOST_PARAMS),
                "effective_iterations": eff_trees,
                "train_runtime_sec": round_metric(train_sec),
                "val_inference_runtime_sec": round_metric(infer_sec),
                "validation_metrics": val_metrics,
            }
        )

    best_default = min(results, key=lambda r: r["validation_metrics"]["mae"])
    return {
        "candidates": results,
        "best_default": best_default,
    }
