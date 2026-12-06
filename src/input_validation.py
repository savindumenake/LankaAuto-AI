"""Strict prediction input validation and normalization for LankaAuto AI (Task 11)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.feature_engineering import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    PREDICTION_FEATURES,
)

ALLOWED_TRANSMISSIONS = frozenset({"Automatic", "Manual"})
ALLOWED_FUEL_TYPES = frozenset({"Petrol", "Hybrid", "Diesel", "Electric"})
BINARY_STRING_MAP = {"Available": 1, "Not_Available": 0}

MIN_MANUFACTURE_YEAR = 1950
MAX_MANUFACTURE_YEAR = 2025
MAX_ENGINE_CC = 8000.0


def _validate_nonempty_string(field: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Field '{field}' must be a non-empty string, got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"Field '{field}' must not be empty or whitespace-only.")
    return cleaned


def _validate_manufacture_year(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Field 'manufacture_year' must be an integer, got {type(value).__name__} ({value!r})."
        )
    if value < MIN_MANUFACTURE_YEAR or value > MAX_MANUFACTURE_YEAR:
        raise ValueError(
            f"Field 'manufacture_year' ({value}) must be within "
            f"[{MIN_MANUFACTURE_YEAR}, {MAX_MANUFACTURE_YEAR}]."
        )
    return int(value)


def _validate_engine_cc(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Field 'engine_cc' must be a finite positive number, got {type(value).__name__}."
        )
    num = float(value)
    if not math.isfinite(num) or num <= 0.0 or num > MAX_ENGINE_CC:
        raise ValueError(
            f"Field 'engine_cc' ({value}) must be finite and within (0, {MAX_ENGINE_CC}]."
        )
    return num


def _validate_binary(field: str, value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return int(value)
    if isinstance(value, str) and value.strip() in BINARY_STRING_MAP:
        return BINARY_STRING_MAP[value.strip()]
    raise ValueError(
        f"Field '{field}' must be 0, 1, bool, 'Available', or 'Not_Available', got {value!r}."
    )


def validate_and_prepare_input(
    vehicle_input: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Validate one vehicle specification and return (normalized_dict, one_row_df).

    Enforces the exact 11-feature canonical schema from ``models/feature_schema.json``
    and rejects missing fields, unexpected fields (including target/metadata/IDs),
    invalid numeric/binary values, and invalid controlled categorical values.
    Valid non-empty unseen ``brand``, ``model``, and ``town`` strings are accepted
    so the inference service can score them with explicit coverage warnings.
    """
    if not isinstance(vehicle_input, dict):
        raise ValueError("Vehicle input must be a dictionary.")

    expected_set = set(PREDICTION_FEATURES)
    actual_set = set(vehicle_input.keys())

    missing = [f for f in PREDICTION_FEATURES if f not in actual_set]
    unexpected = sorted(actual_set - expected_set)
    if missing:
        raise ValueError(f"Missing required prediction fields: {missing}")
    if unexpected:
        raise ValueError(
            f"Unexpected fields are not allowed in prediction input: {unexpected}"
        )

    brand = _validate_nonempty_string("brand", vehicle_input["brand"])
    model = _validate_nonempty_string("model", vehicle_input["model"])
    town = _validate_nonempty_string("town", vehicle_input["town"])

    transmission = _validate_nonempty_string("transmission", vehicle_input["transmission"])
    if transmission not in ALLOWED_TRANSMISSIONS:
        raise ValueError(
            f"Invalid 'transmission' value {transmission!r}. "
            f"Allowed values: {sorted(ALLOWED_TRANSMISSIONS)}"
        )

    fuel_type = _validate_nonempty_string("fuel_type", vehicle_input["fuel_type"])
    if fuel_type not in ALLOWED_FUEL_TYPES:
        raise ValueError(
            f"Invalid 'fuel_type' value {fuel_type!r}. "
            f"Allowed values: {sorted(ALLOWED_FUEL_TYPES)}"
        )

    manufacture_year = _validate_manufacture_year(vehicle_input["manufacture_year"])
    engine_cc = _validate_engine_cc(vehicle_input["engine_cc"])

    normalized: dict[str, Any] = {
        "brand": brand,
        "model": model,
        "transmission": transmission,
        "fuel_type": fuel_type,
        "town": town,
        "manufacture_year": manufacture_year,
        "engine_cc": engine_cc,
    }
    for col in BINARY_FEATURES:
        normalized[col] = _validate_binary(col, vehicle_input[col])

    # Build one-row DataFrame in strict canonical feature order
    row_df = pd.DataFrame([normalized])[PREDICTION_FEATURES]
    for col in CATEGORICAL_FEATURES:
        row_df[col] = row_df[col].astype(str)
    row_df["manufacture_year"] = row_df["manufacture_year"].astype("int64")
    row_df["engine_cc"] = row_df["engine_cc"].astype("float64")
    for col in BINARY_FEATURES:
        row_df[col] = row_df[col].astype("int64")

    return normalized, row_df
