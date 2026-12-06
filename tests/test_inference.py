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


def test_manufacture_year_and_brand_model_year_coverage_warnings() -> None:
    """Verify manufacture-year and brand-model-year coverage warnings and prediction invariance."""
    clear_model_cache()
    clear_coverage_cache()

    cov_meta = {
        "training_population_rows": 7846,
        "post_2019_training_count": 40,
        "post_2019_cleaned_reference_count": 47,
        "brand_model_counts": {"TOYOTA | VITZ": 284, "HONDA | INSIGHT": 12},
        "town_counts": {"Colombo": 792},
        "numerical_training_ranges": {
            "manufacture_year": {"min": 1956, "max": 2024},
            "engine_cc": {"min": 600.0, "max": 4800.0},
        },
        "manufacture_year_counts": {"1979": 8, "2016": 450, "2017": 300, "2022": 5},
        "brand_model_year_counts": {
            "TOYOTA | VITZ | 2016": 42,
            "TOYOTA | VITZ | 2017": 3,
            "HONDA | INSIGHT | 2016": 0,
        },
        "brand_model_year_ranges": {
            "TOYOTA | VITZ": {"min": 1999, "max": 2019},
            "HONDA | INSIGHT": {"min": 2009, "max": 2018},
        },
    }

    # 1. Well-covered year & brand-model-year -> zero warnings
    ok = evaluate_input_coverage(_common_vehicle(), cov_meta)
    assert ok["manufacture_year_training_count"] == 450
    assert ok["brand_model_year_training_count"] == 42
    assert ok["coverage_warnings"] == []

    # 2. Post-2019 sparse year + outside brand-model observed range -> both warnings
    post2019 = evaluate_input_coverage(dict(_common_vehicle(), manufacture_year=2022), cov_meta)
    assert post2019["manufacture_year_training_count"] == 5
    assert post2019["brand_model_year_training_count"] == 0
    assert any("40 final training listings (47 in the full 9,273-row cleaned dataset)" in w for w in post2019["coverage_warnings"])
    assert any("outside the observed training year range [1999, 2019]" in w for w in post2019["coverage_warnings"])

    # 3. Limited brand-model-year coverage (< 5) inside well-covered year
    limited_bmy = evaluate_input_coverage(dict(_common_vehicle(), manufacture_year=2017), cov_meta)
    assert any("Limited brand-model-year training coverage" in w for w in limited_bmy["coverage_warnings"])

    # 4. Zero direct records inside observed brand-model range
    zero_bmy = evaluate_input_coverage(
        dict(_common_vehicle(), brand="HONDA", model="INSIGHT", manufacture_year=2016),
        cov_meta,
    )
    assert any("No direct training records for 'HONDA INSIGHT' manufactured in 2016" in w for w in zero_bmy["coverage_warnings"])

    # 5. Sparse pre-2020 year (< 25)
    old_yr = evaluate_input_coverage(dict(_common_vehicle(), manufacture_year=1979), cov_meta)
    assert any("Poorly represented manufacture year (1979)" in w for w in old_yr["coverage_warnings"])

    # 6. Overall out-of-range year (2025)
    oob = evaluate_input_coverage(dict(_common_vehicle(), manufacture_year=2025), cov_meta)
    assert any("outside the observed training range [1956, 2024]" in w for w in oob["coverage_warnings"])

    # 7. Real prediction on baseline common vehicle remains identical (no post-processing)
    real_res = predict_vehicle_price(_common_vehicle())
    assert real_res["predicted_price"] == 78.6916
    assert real_res["manufacture_year_training_count"] >= 25
    assert real_res["brand_model_year_training_count"] >= 5

    # 8. Real prediction on post-2019 TOYOTA VITZ (2022) emits sparse-year and brand-model-year warnings
    real_2022 = predict_vehicle_price(dict(_common_vehicle(), manufacture_year=2022))
    assert real_2022["manufacture_year_training_count"] == 5
    assert any("40 final training listings (47 in the full 9,273-row cleaned dataset)" in w for w in real_2022["warnings"])
    assert any("outside the observed training year range" in w for w in real_2022["warnings"])
