"""Focused unit tests for Tasks 07–09 model training, transforms, and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import PREDICTION_FEATURES
from src.train_baseline import build_baseline_estimator, predict_baseline
from src.train_catboost import fit_catboost_model, predict_catboost
from src.training_utils import (
    load_catboost_model,
    load_sklearn_model,
    prepare_features_and_target,
    save_catboost_model,
    save_sklearn_model,
)


def _tiny_vehicle_df(n: int = 24) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "brand": ["TOYOTA", "SUZUKI", "HONDA", "NISSAN"][i % 4],
                "model": ["Vitz", "Alto", "Fit", "Leaf", "Aqua", "Swift"][i % 6],
                "manufacture_year": 2010 + (i % 10),
                "engine_cc": 800.0 + (i % 4) * 300.0,
                "transmission": "Automatic" if i % 2 == 0 else "Manual",
                "fuel_type": ["Petrol", "Hybrid", "Diesel", "Electric"][i % 4],
                "town": ["Colombo", "Kandy", "Gampaha"][i % 3],
                "listing_date": f"2025-01-{(i % 20) + 1:02d}",
                "air_condition": 1,
                "power_steering": 1 if i % 3 else 0,
                "power_mirror": 1 if i % 2 == 0 else 0,
                "power_window": 1,
                "price": 25.0 + (i % 10) * 5.5 + (10.0 if i % 2 == 0 else 0.0),
            }
        )
    return pd.DataFrame(rows)


def test_canonical_feature_selection_and_metadata_exclusion() -> None:
    df = _tiny_vehicle_df(10)
    x_df, y_s = prepare_features_and_target(df)

    assert list(x_df.columns) == PREDICTION_FEATURES
    assert len(x_df.columns) == 11
    assert "price" not in x_df.columns
    assert "listing_date" not in x_df.columns
    assert len(y_s) == 10


def test_baseline_log1p_unknown_category_handling_and_reload(tmp_path: Path) -> None:
    df = _tiny_vehicle_df(24)
    x_train, y_train = prepare_features_and_target(df.iloc[:18])
    x_test, _ = prepare_features_and_target(df.iloc[18:])

    # Inject unseen brand/model/town in test set
    x_test = x_test.copy()
    x_test.iloc[0, x_test.columns.get_loc("brand")] = "UNSEEN_BRAND"
    x_test.iloc[0, x_test.columns.get_loc("model")] = "UNSEEN_MODEL"
    x_test.iloc[0, x_test.columns.get_loc("town")] = "UNSEEN_TOWN"

    model = build_baseline_estimator(estimator_type="linear_regression", target_transform="log1p")
    model.fit(x_train, y_train)
    preds = predict_baseline(model, x_test)

    assert preds.shape == (len(x_test),)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)

    saved_path = tmp_path / "baseline.joblib"
    sha = save_sklearn_model(model, saved_path)
    assert len(sha) == 64

    reloaded = load_sklearn_model(saved_path)
    preds_reloaded = predict_baseline(reloaded, x_test)
    assert np.allclose(preds, preds_reloaded)


def test_catboost_lightweight_fit_unknown_category_and_cbm_reload(tmp_path: Path) -> None:
    df = _tiny_vehicle_df(24)
    x_train, y_train = prepare_features_and_target(df.iloc[:18])
    x_val, y_val = prepare_features_and_target(df.iloc[18:])

    x_val_unseen = x_val.copy()
    x_val_unseen.iloc[0, x_val_unseen.columns.get_loc("model")] = "NEVER_SEEN_TRIM"

    model, eff_trees, runtime = fit_catboost_model(
        x_train=x_train,
        y_train=y_train,
        params={"iterations": 20, "depth": 4, "learning_rate": 0.1},
        target_transform="log1p",
        x_val=x_val,
        y_val=y_val,
        early_stopping_rounds=10,
    )
    assert eff_trees >= 1
    assert runtime >= 0.0

    preds, _ = predict_catboost(model, x_val_unseen, target_transform="log1p")
    assert preds.shape == (len(x_val_unseen),)
    assert np.all(np.isfinite(preds))

    cbm_path = tmp_path / "catboost.cbm"
    sha = save_catboost_model(model, cbm_path)
    assert len(sha) == 64

    reloaded = load_catboost_model(cbm_path)
    preds_reloaded, _ = predict_catboost(reloaded, x_val_unseen, target_transform="log1p")
    assert np.allclose(preds, preds_reloaded)
