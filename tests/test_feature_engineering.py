"""Focused unit tests for LankaAuto AI feature schema and vehicle grouping (Task 06)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.feature_engineering import (
    PREDICTION_FEATURES,
    build_feature_schema_dict,
    extract_model_features,
    generate_vehicle_group_ids,
    save_feature_schema,
    validate_cleaned_schema,
)


def _cleaned_sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "brand": ["TOYOTA", "TOYOTA", "SUZUKI"],
            "model": ["Vitz", "Vitz", "Alto"],
            "manufacture_year": [2017, 2017, 2015],
            "engine_cc": [1000.0, 1000.0, 800.0],
            "transmission": ["Automatic", "Automatic", "Manual"],
            "fuel_type": ["Petrol", "Petrol", "Petrol"],
            "town": ["Colombo", "Colombo", "Kandy"],
            "listing_date": ["2024-12-10", "2025-01-15", "2025-01-20"],
            "air_condition": [1, 1, 1],
            "power_steering": [1, 1, 0],
            "power_mirror": [1, 1, 0],
            "power_window": [1, 1, 0],
            "price": [62.0, 60.5, 31.0],
        }
    )


def test_feature_schema_ordering_and_target_metadata_exclusion(tmp_path: Path) -> None:
    df = _cleaned_sample()
    validate_cleaned_schema(df)

    x_df = extract_model_features(df)
    assert len(x_df.columns) == 11
    assert list(x_df.columns) == PREDICTION_FEATURES
    assert "price" not in x_df.columns
    assert "listing_date" not in x_df.columns

    schema = build_feature_schema_dict()
    assert schema["prediction_feature_count"] == 11
    assert schema["prediction_feature_order"] == PREDICTION_FEATURES
    assert schema["training_time_transformation_policy"]["fitted_in_task06"] is False

    out_path = save_feature_schema(tmp_path / "feature_schema.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["prediction_feature_order"] == PREDICTION_FEATURES


def test_deterministic_vehicle_group_ids_ignore_price_and_date() -> None:
    df = _cleaned_sample()
    g1 = generate_vehicle_group_ids(df)
    g2 = generate_vehicle_group_ids(df)

    pd.testing.assert_series_equal(g1, g2)
    assert g1.iloc[0] == g1.iloc[1]  # Same 7 core attributes despite different date & price
    assert g1.iloc[0] != g1.iloc[2]  # Distinct vehicle gets distinct group ID
    assert all(str(val).startswith("veh_") for val in g1)


def test_validate_cleaned_schema_rejects_invalid_inputs() -> None:
    df = _cleaned_sample()

    with pytest.raises(ValueError, match="Cleaned schema validation failed"):
        validate_cleaned_schema(df.drop(columns=["town"]))

    bad_bin = df.copy()
    bad_bin.loc[0, "air_condition"] = 2
    with pytest.raises(ValueError, match="non-binary values"):
        validate_cleaned_schema(bad_bin)

    bad_price = df.copy()
    bad_price.loc[0, "price"] = -10.0
    with pytest.raises(ValueError, match="non-positive"):
        validate_cleaned_schema(bad_price)
