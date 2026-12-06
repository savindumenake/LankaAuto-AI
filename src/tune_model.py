"""Task 09: Bounded, Reproducible CatBoost Hyperparameter Tuning (Validation Only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.train_catboost import (
    DEFAULT_CATBOOST_PARAMS,
    fit_catboost_model,
    predict_catboost,
)
from src.training_utils import (
    DEFAULT_REPORTS_DIR,
    RANDOM_SEED,
    compute_regression_metrics,
    round_metric,
    to_builtin,
)

DEFAULT_TUNING_RESULTS_PATH = DEFAULT_REPORTS_DIR / "tuning_results.json"

# 10 bounded, diverse configurations spanning depth, learning_rate, iterations,
# l2_leaf_reg, random_strength, and both raw and log1p targets.
TUNING_CANDIDATES: list[dict[str, Any]] = [
    {
        "trial_id": "T01_log1p_d6_lr005_i500_l23",
        "target_transform": "log1p",
        "params": {"depth": 6, "learning_rate": 0.05, "iterations": 500, "l2_leaf_reg": 3.0, "random_strength": 1.0},
    },
    {
        "trial_id": "T02_log1p_d6_lr005_i800_l23",
        "target_transform": "log1p",
        "params": {"depth": 6, "learning_rate": 0.05, "iterations": 800, "l2_leaf_reg": 3.0, "random_strength": 1.0},
    },
    {
        "trial_id": "T03_log1p_d8_lr005_i800_l25",
        "target_transform": "log1p",
        "params": {"depth": 8, "learning_rate": 0.05, "iterations": 800, "l2_leaf_reg": 5.0, "random_strength": 1.0},
    },
    {
        "trial_id": "T04_log1p_d8_lr003_i800_l23",
        "target_transform": "log1p",
        "params": {"depth": 8, "learning_rate": 0.03, "iterations": 800, "l2_leaf_reg": 3.0, "random_strength": 0.5},
    },
    {
        "trial_id": "T05_log1p_d6_lr010_i500_l25",
        "target_transform": "log1p",
        "params": {"depth": 6, "learning_rate": 0.10, "iterations": 500, "l2_leaf_reg": 5.0, "random_strength": 1.0},
    },
    {
        "trial_id": "T06_log1p_d4_lr010_i800_l23",
        "target_transform": "log1p",
        "params": {"depth": 4, "learning_rate": 0.10, "iterations": 800, "l2_leaf_reg": 3.0, "random_strength": 1.0},
    },
    {
        "trial_id": "T07_log1p_d6_lr005_i800_l210",
        "target_transform": "log1p",
        "params": {"depth": 6, "learning_rate": 0.05, "iterations": 800, "l2_leaf_reg": 10.0, "random_strength": 2.0},
    },
    {
        "trial_id": "T08_raw_d6_lr005_i800_l23",
        "target_transform": "raw",
        "params": {"depth": 6, "learning_rate": 0.05, "iterations": 800, "l2_leaf_reg": 3.0, "random_strength": 1.0},
    },
    {
        "trial_id": "T09_raw_d8_lr005_i800_l25",
        "target_transform": "raw",
        "params": {"depth": 8, "learning_rate": 0.05, "iterations": 800, "l2_leaf_reg": 5.0, "random_strength": 1.0},
    },
    {
        "trial_id": "T10_raw_d4_lr010_i300_l210",
        "target_transform": "raw",
        "params": {"depth": 4, "learning_rate": 0.10, "iterations": 300, "l2_leaf_reg": 10.0, "random_strength": 2.0},
    },
]


def run_catboost_tuning(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    candidates: list[dict[str, Any]] | None = None,
    early_stopping_rounds: int = 50,
    output_path: Path | None = DEFAULT_TUNING_RESULTS_PATH,
) -> dict[str, Any]:
    """Run bounded CatBoost hyperparameter tuning strictly on train -> validation."""
    trial_specs = candidates if candidates is not None else TUNING_CANDIDATES
    trials: list[dict[str, Any]] = []
    failed_trials: list[dict[str, Any]] = []

    for spec in trial_specs:
        full_params = dict(DEFAULT_CATBOOST_PARAMS)
        full_params.update(spec["params"])
        target_tf = spec["target_transform"]
        trial_id = spec["trial_id"]

        try:
            model, eff_trees, train_sec = fit_catboost_model(
                x_train=x_train,
                y_train=y_train,
                params=full_params,
                target_transform=target_tf,
                x_val=x_val,
                y_val=y_val,
                early_stopping_rounds=early_stopping_rounds,
            )
            val_pred_raw, infer_sec = predict_catboost(model, x_val, target_transform=target_tf)
            val_metrics = compute_regression_metrics(y_val, val_pred_raw)
            trials.append(
                {
                    "trial_id": trial_id,
                    "status": "succeeded",
                    "target_transform": target_tf,
                    "params": spec["params"],
                    "effective_iterations": eff_trees,
                    "train_runtime_sec": round_metric(train_sec),
                    "val_inference_runtime_sec": round_metric(infer_sec),
                    "validation_metrics": val_metrics,
                }
            )
        except Exception as exc:  # noqa: BLE001
            failed_trials.append(
                {
                    "trial_id": trial_id,
                    "status": "failed",
                    "target_transform": target_tf,
                    "params": spec["params"],
                    "error": str(exc),
                }
            )

    if not trials:
        raise RuntimeError("All CatBoost tuning trials failed.")

    best_trial = min(trials, key=lambda t: t["validation_metrics"]["mae"])

    summary: dict[str, Any] = {
        "search_strategy": "Bounded deterministic manual search (10 diverse configurations) on train -> validation with early stopping",
        "primary_selection_metric": "validation_mae_original_scale",
        "supporting_metrics": ["validation_rmse_original_scale", "validation_r2"],
        "random_seed": RANDOM_SEED,
        "early_stopping_rounds": early_stopping_rounds,
        "total_attempted": len(trial_specs),
        "total_succeeded": len(trials),
        "total_failed": len(failed_trials),
        "best_trial": best_trial,
        "trials": trials,
        "failed_trials": failed_trials,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(summary, indent=2, default=to_builtin) + "\n",
            encoding="utf-8",
        )

    return summary
