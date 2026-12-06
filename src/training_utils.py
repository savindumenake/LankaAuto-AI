"""Shared training, validation, metrics, and persistence utilities for LankaAuto AI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error

from src.feature_engineering import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    DEFAULT_FEATURE_SCHEMA_PATH,
    NUMERICAL_FEATURES,
    PREDICTION_FEATURES,
    TARGET_COLUMN,
    generate_vehicle_group_ids,
    validate_cleaned_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIGURES_DIR = DEFAULT_REPORTS_DIR / "figures"

RANDOM_SEED = 42

NONNEGATIVE_PREDICTION_POLICY = (
    "All model predictions are evaluated on the original target scale. "
    "Raw predictions below 0.0 are floor-clamped to 0.0 (np.maximum(pred, 0.0)), "
    "and the exact count of raw negative predictions is logged without dropping any test rows."
)


def compute_sha256(file_path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().upper()


def to_builtin(value: Any) -> Any:
    """Convert NumPy/pandas scalar types to JSON-serializable Python builtins."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if np.isnan(val) or np.isinf(val) else val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def round_metric(value: float | None, digits: int = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    val = float(value)
    if np.isnan(val) or np.isinf(val):
        return None
    return round(val, digits)


def load_feature_schema(schema_path: Path = DEFAULT_FEATURE_SCHEMA_PATH) -> dict[str, Any]:
    """Load and verify models/feature_schema.json."""
    if not schema_path.exists():
        raise FileNotFoundError(f"Feature schema not found: {schema_path}")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if schema.get("prediction_feature_order") != PREDICTION_FEATURES:
        raise ValueError("Feature schema prediction_feature_order mismatch.")
    return schema


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract canonical 11 prediction features (X) and original-scale target (y)."""
    validate_cleaned_schema(df)
    x_df = df[PREDICTION_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        x_df[col] = x_df[col].astype(str)
    for col in NUMERICAL_FEATURES:
        x_df[col] = pd.to_numeric(x_df[col], errors="raise")
    for col in BINARY_FEATURES:
        x_df[col] = pd.to_numeric(x_df[col], errors="raise").astype("int64")

    y_s = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype("float64")
    return x_df, y_s


def verify_group_isolation(df_a: pd.DataFrame, df_b: pd.DataFrame, label: str = "split") -> int:
    """Assert zero vehicle group overlap between two DataFrames and return overlap count."""
    g_a = set(generate_vehicle_group_ids(df_a).tolist())
    g_b = set(generate_vehicle_group_ids(df_b).tolist())
    overlap = len(g_a & g_b)
    if overlap > 0:
        raise RuntimeError(f"Vehicle group leakage detected in {label}: {overlap} overlapping groups!")
    return overlap


def load_primary_splits(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, and test CSVs and verify schema and zero group overlap."""
    paths = {name: processed_dir / f"{name}.csv" for name in ("train", "validation", "test")}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required split file missing: {path}")

    train_df = pd.read_csv(paths["train"])
    val_df = pd.read_csv(paths["validation"])
    test_df = pd.read_csv(paths["test"])

    for df in (train_df, val_df, test_df):
        validate_cleaned_schema(df)

    verify_group_isolation(train_df, val_df, "train vs validation")
    verify_group_isolation(train_df, test_df, "train vs test")
    verify_group_isolation(val_df, test_df, "validation vs test")
    return train_df, val_df, test_df


def load_chronological_splits(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load chrono_train.csv and chrono_test.csv and verify date order and group isolation."""
    tr_path = processed_dir / "chrono_train.csv"
    te_path = processed_dir / "chrono_test.csv"
    if not tr_path.exists() or not te_path.exists():
        raise FileNotFoundError("Chronological split files missing under data/processed/.")

    tr_df = pd.read_csv(tr_path)
    te_df = pd.read_csv(te_path)
    validate_cleaned_schema(tr_df)
    validate_cleaned_schema(te_df)

    verify_group_isolation(tr_df, te_df, "chrono_train vs chrono_test")
    if str(tr_df["listing_date"].max()) >= str(te_df["listing_date"].min()):
        raise RuntimeError("Chronological split violates strict date ordering!")
    return tr_df, te_df


def apply_nonnegative_policy(y_pred_raw: np.ndarray) -> tuple[np.ndarray, int]:
    """Apply the documented nonnegative floor policy and count raw negative predictions."""
    arr = np.asarray(y_pred_raw, dtype="float64")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Model produced non-finite (NaN or Inf) predictions.")
    neg_count = int((arr < 0.0).sum())
    return np.maximum(arr, 0.0), neg_count


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred_raw: np.ndarray,
) -> dict[str, Any]:
    """Compute consistent regression metrics on the original target scale."""
    y_t = np.asarray(y_true, dtype="float64")
    y_p, neg_count = apply_nonnegative_policy(y_pred_raw)

    if len(y_t) == 0 or len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(root_mean_squared_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 else None
    med_ae = float(median_absolute_error(y_t, y_p))

    if np.all(y_t > 0):
        mape_pct = float(np.mean(np.abs((y_t - y_p) / y_t)) * 100.0)
    else:
        mape_pct = None

    mean_actual = float(np.mean(y_t))
    mean_pred = float(np.mean(y_p))

    return {
        "n_samples": int(len(y_t)),
        "mae": round_metric(mae),
        "rmse": round_metric(rmse),
        "r2": round_metric(r2),
        "median_ae": round_metric(med_ae),
        "mape_pct": round_metric(mape_pct),
        "mean_actual": round_metric(mean_actual),
        "mean_predicted": round_metric(mean_pred),
        "prediction_bias": round_metric(mean_pred - mean_actual),
        "pred_min": round_metric(float(np.min(y_p))),
        "pred_max": round_metric(float(np.max(y_p))),
        "negative_raw_predictions_count": neg_count,
    }


def save_sklearn_model(model: Any, path: Path) -> str:
    """Serialize a scikit-learn pipeline via joblib and return its SHA-256 checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return compute_sha256(path)


def load_sklearn_model(path: Path) -> Any:
    """Load a trusted local scikit-learn pipeline via joblib."""
    return joblib.load(path)


def save_catboost_model(model: CatBoostRegressor, path: Path) -> str:
    """Serialize a CatBoostRegressor in native .cbm format and return its SHA-256 checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path), format="cbm")
    return compute_sha256(path)


def load_catboost_model(path: Path) -> CatBoostRegressor:
    """Load a trusted local CatBoostRegressor from native .cbm format."""
    model = CatBoostRegressor()
    model.load_model(str(path), format="cbm")
    return model
