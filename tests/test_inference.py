"""Focused unit and integration tests for Task 11 model loader, coverage, and inference."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from catboost import CatBoostRegressor

from src.coverage_metadata import evaluate_input_coverage
from src.inference import clear_coverage_cache, predict_vehicle_price
from src.input_validation import validate_and_prepare_input
from src.model_loader import (
    DEFAULT_CATBOOST_MODEL_PATH,
    DEFAULT_MODEL_METADATA_PATH,
    clear_model_cache,
    load_deployment_model,
)


def _common_vehicle() -> dict:
    return {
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


def test_coverage_warnings_for_common_rare_unseen_and_out_of_range() -> None:
    cov_meta = {
        "brand_model_counts": {"TOYOTA | VITZ": 50, "HONDA | INSIGHT": 4},
        "town_counts": {"Colombo": 200, "Nuwara Eliya": 3},
        "numerical_training_ranges": {
            "manufacture_year": {"min": 1980, "max": 2024},
            "engine_cc": {"min": 600.0, "max": 4800.0},
        },
    }

    common_res = evaluate_input_coverage(_common_vehicle(), cov_meta)
    assert common_res["data_coverage_status"] == "common"
    assert common_res["coverage_warnings"] == []

    rare_inp = dict(_common_vehicle(), brand="HONDA", model="INSIGHT", town="Nuwara Eliya")
    rare_res = evaluate_input_coverage(rare_inp, cov_meta)
    assert rare_res["data_coverage_status"] == "rare"
    assert len(rare_res["coverage_warnings"]) == 2

    unseen_inp = dict(_common_vehicle(), model="UNKNOWN_TRIM", manufacture_year=2025, engine_cc=5500.0)
    unseen_res = evaluate_input_coverage(unseen_inp, cov_meta)
    assert unseen_res["data_coverage_status"] == "unseen"
    assert len(unseen_res["coverage_warnings"]) == 3


def test_model_loader_missing_and_corrupt_checksum_rejection(tmp_path: Path) -> None:
    clear_model_cache()
    with pytest.raises(FileNotFoundError, match="Trained CatBoost model artifact not found"):
        load_deployment_model(model_path=tmp_path / "missing.cbm")

    corrupt_file = tmp_path / "corrupt.cbm"
    corrupt_file.write_bytes(b"corrupted-binary-payload")
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        load_deployment_model(
            model_path=corrupt_file,
            metadata_path=DEFAULT_MODEL_METADATA_PATH,
        )


def test_saved_model_inference_equivalence_and_no_csv_dependency() -> None:
    """Integration test against the real saved CatBoost model without reading any CSV."""
    clear_model_cache()
    clear_coverage_cache()

    inp = _common_vehicle()
    res = predict_vehicle_price(inp)

    assert math.isfinite(res["predicted_price"])
    assert res["predicted_price"] >= 0.0
    assert res["price_unit_status"] == "unverified_original_dataset_units"
    assert res["model_name"] == "CatBoostRegressor"
    assert res["model_version"] == "T09_raw_d8_lr005_i800_l25"
    assert res["data_coverage_status"] == "common"
    assert res["brand_model_training_count"] >= 10
    assert res["dataset_period"] == "2024-12-03 to 2025-02-05"
    assert any("2024-12-03 to 2025-02-05" in w for w in res["warnings"])
    assert any("original unconverted dataset units" in w for w in res["warnings"])

    # Verify exact prediction equivalence with direct native CatBoost load (raw target, no expm1)
    direct_model = CatBoostRegressor()
    direct_model.load_model(str(DEFAULT_CATBOOST_MODEL_PATH), format="cbm")
    _, row_df = validate_and_prepare_input(inp)
    direct_pred = float(np.maximum(direct_model.predict(row_df)[0], 0.0))
    assert res["predicted_price"] == pytest.approx(round(direct_pred, 4), abs=1e-4)

    # Verify unseen brand-model emits explicit warning
    unseen_res = predict_vehicle_price(dict(inp, model="NONEXISTENT_MODEL_XYZ"))
    assert unseen_res["data_coverage_status"] == "unseen"
    assert unseen_res["brand_model_training_count"] == 0
    assert any("Unseen brand-model" in w for w in unseen_res["warnings"])

    # Verify model_metadata.json is valid JSON
    meta = json.loads(DEFAULT_MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["recommended_deployment_model"] == "catboost"
