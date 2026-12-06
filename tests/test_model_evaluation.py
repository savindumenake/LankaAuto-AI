"""Focused unit tests for Task 10 evaluation metrics, group isolation, and subgroups."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate_models import evaluate_brand_model_subgroups
from src.training_utils import (
    apply_nonnegative_policy,
    compute_regression_metrics,
    verify_group_isolation,
)


def test_regression_metrics_and_nonnegative_policy() -> None:
    y_true = np.array([20.0, 40.0, 60.0, 80.0])
    y_pred_raw = np.array([-5.0, 42.0, 58.0, 84.0])

    clamped, neg_count = apply_nonnegative_policy(y_pred_raw)
    assert neg_count == 1
    assert clamped[0] == 0.0

    metrics = compute_regression_metrics(y_true, y_pred_raw)
    assert metrics["n_samples"] == 4
    assert metrics["negative_raw_predictions_count"] == 1
    assert metrics["mae"] == pytest.approx((20.0 + 2.0 + 2.0 + 4.0) / 4.0, rel=1e-4)
    assert metrics["rmse"] > 0
    assert metrics["r2"] is not None
    assert metrics["mape_pct"] is not None
    assert metrics["pred_min"] == 0.0


def test_group_isolation_passes_disjoint_and_rejects_overlap() -> None:
    row_a = {
        "brand": "TOYOTA",
        "model": "Vitz",
        "manufacture_year": 2016,
        "engine_cc": 1000.0,
        "transmission": "Automatic",
        "fuel_type": "Petrol",
        "town": "Colombo",
        "listing_date": "2025-01-05",
        "air_condition": 1,
        "power_steering": 1,
        "power_mirror": 1,
        "power_window": 1,
        "price": 55.0,
    }
    row_b = dict(row_a, model="Aqua", engine_cc=1500.0, price=72.0)

    df_train = pd.DataFrame([row_a])
    df_test_clean = pd.DataFrame([row_b])
    assert verify_group_isolation(df_train, df_test_clean) == 0

    df_test_leak = pd.DataFrame([dict(row_a, listing_date="2025-01-25", price=54.0)])
    with pytest.raises(RuntimeError, match="Vehicle group leakage detected"):
        verify_group_isolation(df_train, df_test_leak)


def test_brand_model_subgroup_evaluation_counts() -> None:
    train_pop = pd.DataFrame(
        {
            "brand": ["TOYOTA"] * 12 + ["SUZUKI"] * 3,
            "model": ["Vitz"] * 12 + ["Alto"] * 3,
        }
    )
    test_df = pd.DataFrame(
        {
            "brand": ["TOYOTA", "SUZUKI", "BMW"],
            "model": ["Vitz", "Alto", "X1"],
        }
    )
    y_test = pd.Series([60.0, 30.0, 200.0])
    y_pred = np.array([58.0, 32.0, 180.0])

    res = evaluate_brand_model_subgroups(train_pop, test_df, y_test, y_pred)
    subs = res["subgroups"]

    assert subs["seen_brand_model"]["n_samples"] == 2
    assert subs["unseen_brand_model"]["n_samples"] == 1
    assert subs["seen_common_brand_model_ge_10"]["n_samples"] == 1
    assert subs["seen_rare_brand_model_1_to_9"]["n_samples"] == 1
    assert subs["rare_or_unseen_lt_10_overlapping"]["n_samples"] == 2
