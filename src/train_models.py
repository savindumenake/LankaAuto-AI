"""Reproducible End-to-End Entry Point for Tasks 07–10 (LankaAuto AI).

Run from the project root:
    python -m src.train_models

Executes:
    - Task 07: Baseline Linear Regression (and Ridge comparison) on train -> val
    - Task 08: Default CatBoostRegressor (raw & log1p) on train -> val
    - Task 09: Bounded 10-trial CatBoost hyperparameter tuning on train -> val
    - Task 10: Locked refit on train+val (7,846 rows), held-out test evaluation
      (1,427 rows), unseen brand-model robustness, secondary chronological
      evaluation, 5 evaluation PNG charts, model persistence & reload verification.
"""

from __future__ import annotations

import time
from typing import Any

from src.evaluate_models import run_final_evaluation_and_persistence
from src.train_baseline import train_and_evaluate_baselines
from src.train_catboost import train_and_evaluate_default_catboost
from src.training_utils import (
    load_chronological_splits,
    load_feature_schema,
    load_primary_splits,
    prepare_features_and_target,
)
from src.tune_model import run_catboost_tuning


def run_training_milestone() -> dict[str, Any]:
    """Run Tasks 07–10 end-to-end using the established Task 06 splits."""
    t_start = time.perf_counter()

    load_feature_schema()
    train_df, val_df, test_df = load_primary_splits()
    chrono_train_df, chrono_test_df = load_chronological_splits()

    x_train, y_train = prepare_features_and_target(train_df)
    x_val, y_val = prepare_features_and_target(val_df)

    print("Running Task 07: Baseline Linear Regression models (train -> validation)...")
    baseline_summary = train_and_evaluate_baselines(x_train, y_train, x_val, y_val)

    print("Running Task 08: Default CatBoostRegressor models (train -> validation)...")
    catboost_default_summary = train_and_evaluate_default_catboost(x_train, y_train, x_val, y_val)

    print("Running Task 09: Bounded CatBoost hyperparameter tuning (10 trials, train -> validation)...")
    tuning_summary = run_catboost_tuning(x_train, y_train, x_val, y_val)

    print("Running Task 10: Locked refit, held-out test evaluation, chronological check, charts & persistence...")
    final_metrics = run_final_evaluation_and_persistence(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        chrono_train_df=chrono_train_df,
        chrono_test_df=chrono_test_df,
        baseline_val_summary=baseline_summary,
        catboost_default_summary=catboost_default_summary,
        tuning_summary=tuning_summary,
    )

    total_sec = round(time.perf_counter() - t_start, 2)
    t10 = final_metrics["task10_primary_test_evaluation"]
    print(f"Milestone complete in {total_sec}s.")
    print(
        f"Test Baseline ({t10['baseline']['config_name']}): "
        f"MAE={t10['baseline']['test_metrics']['mae']}, "
        f"RMSE={t10['baseline']['test_metrics']['rmse']}, "
        f"R2={t10['baseline']['test_metrics']['r2']}"
    )
    print(
        f"Test CatBoost ({t10['catboost']['trial_id']}): "
        f"MAE={t10['catboost']['test_metrics']['mae']}, "
        f"RMSE={t10['catboost']['test_metrics']['rmse']}, "
        f"R2={t10['catboost']['test_metrics']['r2']}"
    )
    return final_metrics


def main() -> None:
    run_training_milestone()


if __name__ == "__main__":
    main()
