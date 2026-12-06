"""Feature schema definition and deterministic vehicle grouping for LankaAuto AI (Task 06).

This module defines the authoritative 11-feature modeling schema, validates
cleaned dataset inputs, extracts model input features while excluding target
and metadata columns, generates deterministic vehicle group identifiers for
leakage-aware splitting, and writes ``models/feature_schema.json``.

No encoders, scalers, or other learned transformations are fit in this module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FEATURE_SCHEMA_PATH = PROJECT_ROOT / "models" / "feature_schema.json"

CATEGORICAL_FEATURES: list[str] = [
    "brand",
    "model",
    "transmission",
    "fuel_type",
    "town",
]

NUMERICAL_FEATURES: list[str] = [
    "manufacture_year",
    "engine_cc",
]

BINARY_FEATURES: list[str] = [
    "air_condition",
    "power_steering",
    "power_mirror",
    "power_window",
]

PREDICTION_FEATURES: list[str] = (
    CATEGORICAL_FEATURES + NUMERICAL_FEATURES + BINARY_FEATURES
)

TARGET_COLUMN: str = "price"
METADATA_COLUMNS: list[str] = ["listing_date"]

EXPECTED_CLEANED_COLUMNS: list[str] = [
    "brand",
    "model",
    "manufacture_year",
    "engine_cc",
    "transmission",
    "fuel_type",
    "town",
    "listing_date",
    "air_condition",
    "power_steering",
    "power_mirror",
    "power_window",
    "price",
]

GROUP_KEY_COLUMNS: list[str] = [
    "brand",
    "model",
    "manufacture_year",
    "engine_cc",
    "transmission",
    "fuel_type",
    "town",
]

EXCLUDED_FROM_MODEL_INPUT: dict[str, str] = {
    "price": "Target variable (regression output; must never be included in X).",
    "listing_date": "Historical posting date metadata; used for temporal evaluation only, excluded from model inputs.",
    "row_id": "Generated row identifier for split manifest reproducibility; excluded from model inputs.",
    "vehicle_group_id": "Generated deterministic group identifier for leakage-aware splitting; excluded from model inputs.",
    "primary_split": "Generated split assignment label; excluded from model inputs.",
    "chronological_split": "Generated secondary split assignment label; excluded from model inputs.",
}


def validate_cleaned_schema(df: pd.DataFrame) -> None:
    """Validate that a cleaned DataFrame matches the exact 13-column Task 04 schema."""
    if df.empty:
        raise ValueError("Cleaned dataset is empty.")
    missing = [c for c in EXPECTED_CLEANED_COLUMNS if c not in df.columns]
    unexpected = [c for c in df.columns if c not in EXPECTED_CLEANED_COLUMNS]
    if missing or unexpected:
        raise ValueError(
            f"Cleaned schema validation failed. Missing: {missing}; Unexpected: {unexpected}"
        )
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Cleaned dataset contains unexpected missing values.")
    if (df["price"] <= 0).any() or (df["engine_cc"] <= 0).any():
        raise ValueError("Cleaned dataset contains non-positive 'price' or 'engine_cc'.")
    for col in BINARY_FEATURES:
        vals = set(df[col].unique().tolist())
        if not vals.issubset({0, 1}):
            raise ValueError(f"Binary feature '{col}' contains non-binary values: {vals}")


def extract_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return strictly the 11 prediction features in canonical order."""
    missing = [c for c in PREDICTION_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required prediction features: {missing}")
    return df[PREDICTION_FEATURES].copy()


def _serialize_group_key_row(values: tuple[Any, ...]) -> str:
    """Serialize a 7-column core vehicle tuple unambiguously to canonical JSON."""
    brand, model, year, engine_cc, transmission, fuel_type, town = values
    payload = [
        str(brand).strip(),
        str(model).strip(),
        int(year),
        round(float(engine_cc), 4),
        str(transmission).strip(),
        str(fuel_type).strip(),
        str(town).strip(),
    ]
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def generate_vehicle_group_ids(df: pd.DataFrame) -> pd.Series:
    """Generate deterministic SHA-256 group IDs from the seven core vehicle attributes.

    Excludes ``price`` and ``listing_date``. Groups represent possible relistings
    or identical-specification vehicles, not confirmed unique physical vehicles.
    """
    missing = [c for c in GROUP_KEY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required group key columns: {missing}")

    group_ids: list[str] = []
    for row_vals in df[GROUP_KEY_COLUMNS].itertuples(index=False, name=None):
        canonical = _serialize_group_key_row(row_vals)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        group_ids.append(f"veh_{digest}")

    return pd.Series(group_ids, index=df.index, name="vehicle_group_id", dtype="object")


def build_feature_schema_dict() -> dict[str, Any]:
    """Construct the machine-readable feature schema without any row-level data."""
    feature_definitions: list[dict[str, Any]] = [
        {
            "name": "brand",
            "order": 1,
            "role": "categorical",
            "dtype": "string",
            "meaning": "Vehicle manufacturer / make (e.g., TOYOTA, SUZUKI).",
            "constraints": {"nullable": False, "non_empty_string": True},
        },
        {
            "name": "model",
            "order": 2,
            "role": "categorical",
            "dtype": "string",
            "meaning": "Specific vehicle model or trim identifier.",
            "constraints": {"nullable": False, "non_empty_string": True},
        },
        {
            "name": "transmission",
            "order": 3,
            "role": "categorical",
            "dtype": "string",
            "meaning": "Transmission type (Automatic or Manual).",
            "constraints": {"nullable": False, "allowed_values": ["Automatic", "Manual"]},
        },
        {
            "name": "fuel_type",
            "order": 4,
            "role": "categorical",
            "dtype": "string",
            "meaning": "Powertrain fuel category.",
            "constraints": {
                "nullable": False,
                "allowed_values": ["Petrol", "Hybrid", "Diesel", "Electric"],
            },
        },
        {
            "name": "town",
            "order": 5,
            "role": "categorical",
            "dtype": "string",
            "meaning": "Sri Lankan town or city listed for the vehicle.",
            "constraints": {"nullable": False, "non_empty_string": True},
        },
        {
            "name": "manufacture_year",
            "order": 6,
            "role": "numerical",
            "dtype": "int64",
            "meaning": "Year of vehicle manufacture (no redundant vehicle_age feature added).",
            "constraints": {"nullable": False, "min": 1950, "max": 2025},
        },
        {
            "name": "engine_cc",
            "order": 7,
            "role": "numerical",
            "dtype": "float64",
            "meaning": "Engine displacement capacity in cubic centimeters (cc).",
            "constraints": {"nullable": False, "exclusive_min": 0.0, "max": 8000.0},
        },
        {
            "name": "air_condition",
            "order": 8,
            "role": "binary",
            "dtype": "int64",
            "meaning": "Air conditioning availability (1 = Available, 0 = Not_Available).",
            "constraints": {"nullable": False, "allowed_values": [0, 1]},
        },
        {
            "name": "power_steering",
            "order": 9,
            "role": "binary",
            "dtype": "int64",
            "meaning": "Power steering availability (1 = Available, 0 = Not_Available).",
            "constraints": {"nullable": False, "allowed_values": [0, 1]},
        },
        {
            "name": "power_mirror",
            "order": 10,
            "role": "binary",
            "dtype": "int64",
            "meaning": "Power mirror availability (1 = Available, 0 = Not_Available).",
            "constraints": {"nullable": False, "allowed_values": [0, 1]},
        },
        {
            "name": "power_window",
            "order": 11,
            "role": "binary",
            "dtype": "int64",
            "meaning": "Power window availability (1 = Available, 0 = Not_Available).",
            "constraints": {"nullable": False, "allowed_values": [0, 1]},
        },
    ]

    return {
        "schema_version": "1.0.0",
        "project": "LankaAuto AI",
        "prediction_feature_count": len(PREDICTION_FEATURES),
        "prediction_feature_order": PREDICTION_FEATURES,
        "feature_groups": {
            "categorical": CATEGORICAL_FEATURES,
            "numerical": NUMERICAL_FEATURES,
            "binary": BINARY_FEATURES,
        },
        "target": {
            "name": TARGET_COLUMN,
            "dtype": "float64",
            "meaning": "Historical vehicle listing price (original unconverted dataset units; not confirmed transaction price).",
            "constraints": {"nullable": False, "exclusive_min": 0.0},
        },
        "metadata": [
            {
                "name": "listing_date",
                "dtype": "string",
                "format": "YYYY-MM-DD",
                "meaning": "Historical marketplace posting date; retained for temporal evaluation only and excluded from model inputs.",
            }
        ],
        "excluded_from_model_input": EXCLUDED_FROM_MODEL_INPUT,
        "vehicle_grouping": {
            "key_columns": GROUP_KEY_COLUMNS,
            "excluded_from_key": ["price", "listing_date"],
            "method": "Deterministic SHA-256 hash (prefixed 'veh_') over canonical JSON tuple of the 7 core attributes.",
            "interpretation": "Groups represent possible relistings or identical-specification vehicles, not confirmed unique physical vehicles.",
        },
        "training_time_transformation_policy": {
            "fitted_in_task06": False,
            "baseline_model": "LinearRegression in a scikit-learn Pipeline with OneHotEncoder(handle_unknown='ignore'); optional Ridge Regression clearly labeled separately if needed.",
            "advanced_model": "CatBoostRegressor using native categorical feature handling.",
            "fit_scope": "Fit all encoders, scalers, and learned transformations strictly on training data (or inside training folds).",
            "target_transform_option": "Evaluate optional log1p(price) target transformation during training; evaluate all models on the original target scale.",
            "tuning_and_test_policy": "Use group-aware CV or the designated validation set for tuning; keep the primary test set untouched until final evaluation.",
        },
        "features": feature_definitions,
    }


def save_feature_schema(output_path: Path = DEFAULT_FEATURE_SCHEMA_PATH) -> Path:
    """Write ``models/feature_schema.json`` and return its path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = build_feature_schema_dict()
    output_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return output_path
