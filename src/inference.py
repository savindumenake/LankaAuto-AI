"""Reusable Inference Service and CLI Smoke Test for LankaAuto AI (Task 11).

Run CLI smoke test from the project root:
    python -m src.inference --demo

Runtime inference depends ONLY on:
    - models/catboost_model.cbm (verified via SHA-256)
    - models/model_metadata.json
    - models/feature_schema.json
    - models/training_coverage.json (aggregate training category counts)
It has zero runtime dependency on raw or processed CSV files.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from src.coverage_metadata import (
    DEFAULT_COVERAGE_METADATA_PATH,
    evaluate_input_coverage,
    load_coverage_metadata,
)
from src.feature_engineering import DEFAULT_FEATURE_SCHEMA_PATH
from src.input_validation import validate_and_prepare_input
from src.model_loader import (
    DEFAULT_CATBOOST_MODEL_PATH,
    DEFAULT_MODEL_METADATA_PATH,
    load_deployment_model,
)
from src.training_utils import apply_nonnegative_policy

DATASET_PERIOD = "2024-12-03 to 2025-02-05"

MANDATORY_LIMITATION_WARNINGS: list[str] = [
    (
        "Historical asking price only: This output estimates historical seller-posted "
        f"listing prices based on data collected from {DATASET_PERIOD}. It is not a "
        "verified current market valuation or confirmed transaction price."
    ),
    (
        "Unverified price scale: Predicted price is reported in original unconverted "
        "dataset units (not labeled as LKR, rupees, lakhs, or millions without publisher confirmation)."
    ),
]


@lru_cache(maxsize=4)
def _load_coverage_cached(coverage_path_str: str) -> dict[str, Any]:
    return load_coverage_metadata(Path(coverage_path_str))


def clear_coverage_cache() -> None:
    """Clear the cached coverage metadata (useful for testing)."""
    _load_coverage_cached.cache_clear()


def predict_vehicle_price(
    vehicle_input: dict[str, Any],
    model_path: Path = DEFAULT_CATBOOST_MODEL_PATH,
    metadata_path: Path = DEFAULT_MODEL_METADATA_PATH,
    schema_path: Path = DEFAULT_FEATURE_SCHEMA_PATH,
    coverage_path: Path = DEFAULT_COVERAGE_METADATA_PATH,
) -> dict[str, Any]:
    """Validate one vehicle specification, run CatBoost inference, and return a structured result."""
    normalized_input, row_df = validate_and_prepare_input(vehicle_input)

    loaded = load_deployment_model(
        model_path=model_path,
        metadata_path=metadata_path,
        schema_path=schema_path,
    )

    # Selected CatBoost deployment model uses raw target scale; never apply expm1.
    if loaded.target_transform != "raw":
        raise ValueError(
            f"Unsupported target_transform '{loaded.target_transform}' for deployment CatBoost model."
        )

    raw_pred_arr = np.asarray(loaded.model.predict(row_df), dtype="float64")
    if raw_pred_arr.shape != (1,):
        raise RuntimeError(f"Expected 1 prediction, got shape {raw_pred_arr.shape}.")

    clean_pred_arr, neg_count = apply_nonnegative_policy(raw_pred_arr)
    predicted_price = float(clean_pred_arr[0])
    if not math.isfinite(predicted_price):
        raise RuntimeError("Inference produced a non-finite prediction.")

    coverage_meta = _load_coverage_cached(str(coverage_path.resolve()))
    cov_info = evaluate_input_coverage(normalized_input, coverage_meta)

    warnings: list[str] = list(cov_info["coverage_warnings"])
    if neg_count > 0:
        warnings.append(
            "Raw model output was below 0.0 and floor-clamped to 0.0 per the evaluated prediction policy."
        )
    warnings.extend(MANDATORY_LIMITATION_WARNINGS)

    return {
        "predicted_price": round(predicted_price, 4),
        "price_unit_status": "unverified_original_dataset_units",
        "model_name": loaded.model_name,
        "model_version": loaded.model_version,
        "brand_model_training_count": cov_info["brand_model_training_count"],
        "town_training_count": cov_info["town_training_count"],
        "manufacture_year_training_count": cov_info.get("manufacture_year_training_count"),
        "brand_model_year_training_count": cov_info.get("brand_model_year_training_count"),
        "brand_model_observed_year_range": cov_info.get("brand_model_observed_year_range"),
        "data_coverage_status": cov_info["data_coverage_status"],
        "warnings": warnings,
        "dataset_period": coverage_meta.get("dataset_period", DATASET_PERIOD),
    }


def run_cli_demo() -> None:
    """Execute a 4-case CLI smoke test against the real saved CatBoost model."""
    print("=== LankaAuto AI — Task 11 Inference Pipeline Smoke Test ===\n")

    # 1. Common supported vehicle combination
    common_vehicle = {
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
    res_common = predict_vehicle_price(common_vehicle)
    print("[1] Common Vehicle (TOYOTA VITZ, 2016, 1000cc, Automatic, Petrol, Colombo):")
    print(json.dumps(res_common, indent=2))
    print()

    # 2. Unseen vehicle combination
    unseen_vehicle = {
        "brand": "TOYOTA",
        "model": "YARIS CROSS HYBRID GR",
        "transmission": "Automatic",
        "fuel_type": "Hybrid",
        "town": "Colombo",
        "manufacture_year": 2022,
        "engine_cc": 1500.0,
        "air_condition": 1,
        "power_steering": 1,
        "power_mirror": 1,
        "power_window": 1,
    }
    res_unseen = predict_vehicle_price(unseen_vehicle)
    print("[2] Unseen Brand-Model Combination (TOYOTA YARIS CROSS HYBRID GR, 2022):")
    print(json.dumps(res_unseen, indent=2))
    print()

    # 3. Invalid numerical input check
    invalid_vehicle = dict(common_vehicle, engine_cc=-500.0)
    print("[3] Invalid Numerical Input Check (engine_cc = -500.0):")
    try:
        predict_vehicle_price(invalid_vehicle)
        raise RuntimeError("Invalid input was unexpectedly accepted!")
    except ValueError as exc:
        print(f"    Rejected cleanly with ValueError: {exc}\n")

    # 4. Missing model artifact check
    print("[4] Missing Model Artifact Check (models/nonexistent_model.cbm):")
    try:
        predict_vehicle_price(
            common_vehicle,
            model_path=Path("models/nonexistent_model.cbm"),
        )
        raise RuntimeError("Missing model was unexpectedly accepted!")
    except FileNotFoundError as exc:
        print(f"    Rejected cleanly with FileNotFoundError: {exc}\n")

    print("=== Smoke Test Complete: All 4 checks passed ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="LankaAuto AI inference CLI.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the 4-case smoke test against the saved CatBoost model.",
    )
    args = parser.parse_args()
    if args.demo:
        run_cli_demo()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
