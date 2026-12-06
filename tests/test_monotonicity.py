"""Automated manufacture-year prediction consistency tests for LankaAuto AI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor

from src.feature_engineering import CATEGORICAL_FEATURES, PREDICTION_FEATURES
from src.inference import predict_vehicle_price
from src.monotonicity_experiment import (
    EXPERIMENTAL_MODEL_FILENAME,
    REPRESENTATIVE_VEHICLES,
    VehicleSweepSpec,
    evaluate_year_monotonicity,
)
from src.training_utils import compute_sha256, load_catboost_model

MODELS_DIR = Path("models")
PROD_MODEL_PATH = MODELS_DIR / "catboost_model.cbm"
EXP_MODEL_PATH = MODELS_DIR / EXPERIMENTAL_MODEL_FILENAME
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def test_monotonicity_evaluator_detects_reversals_and_accepts_non_decreasing() -> None:
    """Verify evaluate_year_monotonicity counts drops accurately on controlled predictions."""

    class _StubModel:
        def __init__(self, preds: list[float]) -> None:
            self._preds = preds

        def predict(self, df: pd.DataFrame) -> np.ndarray:
            return np.asarray(self._preds[: len(df)], dtype="float64")

    spec = [
        VehicleSweepSpec(
            label="STUB CAR",
            bucket="common",
            profile={
                "brand": "TOYOTA",
                "model": "VITZ",
                "transmission": "Automatic",
                "fuel_type": "Petrol",
                "town": "Colombo",
                "engine_cc": 1000.0,
                "air_condition": 1,
                "power_steering": 1,
                "power_mirror": 1,
                "power_window": 1,
            },
            year_min=2015,
            year_max=2018,
        )
    ]

    ok_res = evaluate_year_monotonicity(_StubModel([40.0, 42.0, 42.0, 46.5]), spec)
    assert ok_res["profiles_with_reversal"] == 0
    assert ok_res["reversal_steps"] == 0
    assert ok_res["max_single_year_drop"] == 0.0

    bad_res = evaluate_year_monotonicity(_StubModel([40.0, 45.0, 41.25, 48.0]), spec)
    assert bad_res["profiles_with_reversal"] == 1
    assert bad_res["reversal_steps"] == 1
    assert bad_res["max_single_year_drop"] == 3.75


def test_constrained_catboost_training_enforces_year_monotonicity() -> None:
    """Verify CatBoost with monotone_constraints={'manufacture_year': 1} and max_ctr_complexity=1 removes reversals."""
    rows = []
    targets = []
    years = list(range(2008, 2023))
    for rep in range(3):
        for yr in years:
            rows.append(
                {
                    "brand": "TOYOTA" if rep % 2 == 0 else "SUZUKI",
                    "model": "VITZ" if rep % 2 == 0 else "ALTO",
                    "transmission": "Automatic",
                    "fuel_type": "Petrol",
                    "town": "Colombo",
                    "manufacture_year": yr,
                    "engine_cc": 1000.0,
                    "air_condition": 1,
                    "power_steering": 1,
                    "power_mirror": 1,
                    "power_window": 1,
                }
            )
            # Deliberate sharp noisy reversal at 2019-2021 in training data
            base = 25.0 + (yr - 2008) * 3.5
            if yr in (2020, 2021):
                base -= 18.0
            targets.append(base)

    x_df = pd.DataFrame(rows, columns=PREDICTION_FEATURES)
    y_s = pd.Series(targets, dtype="float64")

    model = CatBoostRegressor(
        iterations=80,
        depth=4,
        learning_rate=0.1,
        monotone_constraints={"manufacture_year": 1},
        max_ctr_complexity=1,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_df, y_s, cat_features=CATEGORICAL_FEATURES)

    res = evaluate_year_monotonicity(model, REPRESENTATIVE_VEHICLES[:2])
    assert res["reversal_steps"] == 0
    assert res["max_single_year_drop"] == 0.0


def test_experimental_model_artifact_consistency_and_schema() -> None:
    """Verify the saved experimental constrained model matches schema and prevents severe collapses."""
    if not EXP_MODEL_PATH.exists():
        pytest.skip(
            f"Optional local experimental artifact not present in fresh checkout: {EXP_MODEL_PATH}"
        )
    exp_model = load_catboost_model(EXP_MODEL_PATH)
    assert list(exp_model.feature_names_) == PREDICTION_FEATURES

    prod_model = load_catboost_model(PROD_MODEL_PATH)
    prod_diag = evaluate_year_monotonicity(prod_model, REPRESENTATIVE_VEHICLES)
    exp_diag = evaluate_year_monotonicity(exp_model, REPRESENTATIVE_VEHICLES)

    # All predictions remain finite and nonnegative
    for prof in exp_diag["per_profile"]:
        assert all(np.isfinite(val) and val >= 0.0 for val in prof["predictions"])

    # Experimental constrained model must sharply reduce severity and reversal step count
    assert exp_diag["reversal_steps"] < prod_diag["reversal_steps"]
    assert exp_diag["max_single_year_drop"] < 1.0
    assert prod_diag["max_single_year_drop"] > 15.0


def test_production_model_unchanged_and_inference_preserved() -> None:
    """Ensure the production model artifact was never overwritten and production inference works."""
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    expected_sha = meta["models"]["catboost"]["sha256"].upper()
    assert compute_sha256(PROD_MODEL_PATH) == expected_sha

    res = predict_vehicle_price(
        {
            "brand": "TOYOTA",
            "model": "VITZ",
            "transmission": "Automatic",
            "fuel_type": "Petrol",
            "town": "Colombo",
            "manufacture_year": 2016,
            "engine_cc": 1000.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        }
    )
    assert res["model_version"] == "T09_raw_d8_lr005_i800_l25"
    assert res["predicted_price"] == 78.6916
