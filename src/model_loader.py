"""Verified, cached native CatBoost model loader for LankaAuto AI (Task 11)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from catboost import CatBoostRegressor

from src.feature_engineering import DEFAULT_FEATURE_SCHEMA_PATH, PREDICTION_FEATURES
from src.training_utils import DEFAULT_MODELS_DIR, compute_sha256

DEFAULT_CATBOOST_MODEL_PATH = DEFAULT_MODELS_DIR / "catboost_model.cbm"
DEFAULT_MODEL_METADATA_PATH = DEFAULT_MODELS_DIR / "model_metadata.json"


@dataclass(frozen=True)
class LoadedDeploymentModel:
    """Verified, cached deployment model bundle."""

    model: CatBoostRegressor
    model_path: Path
    sha256: str
    model_name: str
    model_version: str
    target_transform: str
    feature_order: list[str]
    metadata: dict[str, Any]


@lru_cache(maxsize=4)
def _load_verified_catboost_cached(
    model_path_str: str,
    metadata_path_str: str,
    schema_path_str: str,
) -> LoadedDeploymentModel:
    model_path = Path(model_path_str)
    metadata_path = Path(metadata_path_str)
    schema_path = Path(schema_path_str)

    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata file not found: {metadata_path}")
    if not schema_path.exists():
        raise FileNotFoundError(f"Feature schema file not found: {schema_path}")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained CatBoost model artifact not found: {model_path}. "
            "Run 'python -m src.train_models' locally to generate the artifact."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    schema_order = schema.get("prediction_feature_order")
    meta_order = metadata.get("prediction_feature_order")
    if schema_order != PREDICTION_FEATURES or meta_order != PREDICTION_FEATURES:
        raise ValueError(
            "Feature schema and model metadata feature ordering do not match canonical 11 features."
        )

    cb_meta = metadata.get("models", {}).get("catboost")
    if not cb_meta:
        raise ValueError("CatBoost model entry missing from model_metadata.json.")

    expected_sha = str(cb_meta.get("sha256", "")).upper()
    actual_sha = compute_sha256(model_path)
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError(
            f"CatBoost model SHA-256 verification failed for {model_path}. "
            f"Expected {expected_sha}, got {actual_sha}."
        )

    model = CatBoostRegressor()
    try:
        model.load_model(str(model_path), format="cbm")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Failed to load native CatBoost model from {model_path}: {exc}") from exc

    model_features = list(model.feature_names_ or [])
    if model_features != PREDICTION_FEATURES:
        raise ValueError(
            f"Loaded CatBoost feature_names_ mismatch. Expected {PREDICTION_FEATURES}, got {model_features}."
        )

    target_transform = str(cb_meta.get("target_transform", "raw"))
    if target_transform != "raw":
        raise ValueError(
            f"Unexpected CatBoost target_transform {target_transform!r}; locked deployment model uses 'raw'."
        )

    return LoadedDeploymentModel(
        model=model,
        model_path=model_path,
        sha256=actual_sha,
        model_name="CatBoostRegressor",
        model_version=str(cb_meta.get("trial_id", "unknown")),
        target_transform=target_transform,
        feature_order=list(PREDICTION_FEATURES),
        metadata=metadata,
    )


def load_deployment_model(
    model_path: Path = DEFAULT_CATBOOST_MODEL_PATH,
    metadata_path: Path = DEFAULT_MODEL_METADATA_PATH,
    schema_path: Path = DEFAULT_FEATURE_SCHEMA_PATH,
) -> LoadedDeploymentModel:
    """Load and cache the verified native CatBoost deployment model."""
    return _load_verified_catboost_cached(
        str(model_path.resolve()),
        str(metadata_path.resolve()),
        str(schema_path.resolve()),
    )


def clear_model_cache() -> None:
    """Clear the in-process model cache (useful for testing)."""
    _load_verified_catboost_cached.cache_clear()
