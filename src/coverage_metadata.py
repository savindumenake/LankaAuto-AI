"""Training coverage metadata builder and lookup utilities for LankaAuto AI (Task 11).

Generates aggregate-only category and range coverage strictly from the final
7,846-row training population (``data/processed/train.csv`` + ``validation.csv``).
Never reads ``test.csv`` and never exports row-level records or prices.

Run from the project root:
    python -m src.coverage_metadata
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.training_utils import (
    DEFAULT_MODELS_DIR,
    DEFAULT_PROCESSED_DIR,
    verify_group_isolation,
)

DEFAULT_COVERAGE_METADATA_PATH = DEFAULT_MODELS_DIR / "training_coverage.json"

COMMON_THRESHOLD = 10


def build_coverage_metadata_from_df(train_pop_df: pd.DataFrame) -> dict[str, Any]:
    """Compute aggregate training-population coverage metadata without row-level exports."""
    if train_pop_df.empty:
        raise ValueError("Training population DataFrame is empty.")

    brands = sorted(train_pop_df["brand"].astype(str).unique().tolist())
    brand_to_models: dict[str, list[str]] = {}
    for brand in brands:
        models = sorted(
            train_pop_df.loc[train_pop_df["brand"].astype(str) == brand, "model"]
            .astype(str)
            .unique()
            .tolist()
        )
        brand_to_models[brand] = models

    bm_series = train_pop_df["brand"].astype(str) + " | " + train_pop_df["model"].astype(str)
    bm_counts = {str(k): int(v) for k, v in bm_series.value_counts().sort_index().items()}
    town_counts = {
        str(k): int(v)
        for k, v in train_pop_df["town"].astype(str).value_counts().sort_index().items()
    }

    return {
        "schema_version": "1.0.0",
        "source": "Combined train.csv + validation.csv refit population (test.csv excluded)",
        "training_population_rows": int(len(train_pop_df)),
        "dataset_period": f"{train_pop_df['listing_date'].min()} to {train_pop_df['listing_date'].max()}",
        "coverage_thresholds": {
            "unseen": "frequency == 0",
            "rare": f"1 <= frequency < {COMMON_THRESHOLD}",
            "common": f"frequency >= {COMMON_THRESHOLD}",
        },
        "supported_brands": brands,
        "brand_to_models": brand_to_models,
        "valid_fuel_types": sorted(train_pop_df["fuel_type"].astype(str).unique().tolist()),
        "valid_transmissions": sorted(train_pop_df["transmission"].astype(str).unique().tolist()),
        "supported_towns": sorted(town_counts.keys()),
        "numerical_training_ranges": {
            "manufacture_year": {
                "min": int(train_pop_df["manufacture_year"].min()),
                "max": int(train_pop_df["manufacture_year"].max()),
            },
            "engine_cc": {
                "min": float(train_pop_df["engine_cc"].min()),
                "max": float(train_pop_df["engine_cc"].max()),
            },
        },
        "brand_model_counts": bm_counts,
        "town_counts": town_counts,
        "summary_counts": {
            "unique_brands": len(brands),
            "unique_brand_model_pairs": len(bm_counts),
            "common_brand_model_pairs_ge_10": sum(1 for v in bm_counts.values() if v >= COMMON_THRESHOLD),
            "rare_brand_model_pairs_1_to_9": sum(1 for v in bm_counts.values() if 1 <= v < COMMON_THRESHOLD),
            "unique_towns": len(town_counts),
        },
    }


def generate_coverage_metadata(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    output_path: Path = DEFAULT_COVERAGE_METADATA_PATH,
) -> dict[str, Any]:
    """Load train.csv + validation.csv (7,846 rows), verify isolation, and save local coverage JSON."""
    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "validation.csv"
    test_path = processed_dir / "test.csv"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("train.csv and validation.csv are required to build coverage metadata.")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    train_pop = pd.concat([train_df, val_df], ignore_index=True)

    if test_path.exists():
        test_df = pd.read_csv(test_path)
        verify_group_isolation(train_pop, test_df, "coverage train+val vs test")

    metadata = build_coverage_metadata_from_df(train_pop)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_coverage_metadata(
    coverage_path: Path = DEFAULT_COVERAGE_METADATA_PATH,
) -> dict[str, Any]:
    """Load local training coverage metadata JSON."""
    if not coverage_path.exists():
        raise FileNotFoundError(
            f"Training coverage metadata not found: {coverage_path}. "
            "Run 'python -m src.coverage_metadata' to generate it from local splits."
        )
    return json.loads(coverage_path.read_text(encoding="utf-8"))


def evaluate_input_coverage(
    normalized_input: dict[str, Any],
    coverage_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Classify training data representation for one validated vehicle specification."""
    brand = str(normalized_input["brand"])
    model = str(normalized_input["model"])
    town = str(normalized_input["town"])
    year = int(normalized_input["manufacture_year"])
    engine_cc = float(normalized_input["engine_cc"])

    bm_key = f"{brand} | {model}"
    bm_count = int(coverage_metadata.get("brand_model_counts", {}).get(bm_key, 0))
    town_count = int(coverage_metadata.get("town_counts", {}).get(town, 0))

    warnings: list[str] = []

    if bm_count == 0:
        bm_status = "unseen"
        warnings.append(
            f"Unseen brand-model combination ('{brand} {model}', 0 training records). "
            "Held-out evaluation showed substantially higher error on unseen brand-model pairs."
        )
    elif bm_count < COMMON_THRESHOLD:
        bm_status = "rare"
        warnings.append(
            f"Rare brand-model combination ('{brand} {model}', {bm_count} training records, < {COMMON_THRESHOLD}). "
            "Limited training representation may increase prediction error."
        )
    else:
        bm_status = "common"

    if town_count == 0:
        warnings.append(
            f"Unseen town ('{town}', 0 training records). Location adjustment has no direct training examples."
        )
    elif town_count < COMMON_THRESHOLD:
        warnings.append(
            f"Rare town ('{town}', {town_count} training records, < {COMMON_THRESHOLD})."
        )

    ranges = coverage_metadata.get("numerical_training_ranges", {})
    yr_range = ranges.get("manufacture_year", {})
    if yr_range and (year < yr_range["min"] or year > yr_range["max"]):
        warnings.append(
            f"Manufacture year ({year}) is outside the observed training range "
            f"[{yr_range['min']}, {yr_range['max']}]."
        )

    cc_range = ranges.get("engine_cc", {})
    if cc_range and (engine_cc < cc_range["min"] or engine_cc > cc_range["max"]):
        warnings.append(
            f"Engine capacity ({engine_cc} cc) is outside the observed training range "
            f"[{cc_range['min']}, {cc_range['max']}] cc."
        )

    return {
        "brand_model_training_count": bm_count,
        "town_training_count": town_count,
        "data_coverage_status": bm_status,
        "coverage_warnings": warnings,
    }


def main() -> None:
    meta = generate_coverage_metadata()
    sc = meta["summary_counts"]
    print(
        f"Training coverage metadata written to {DEFAULT_COVERAGE_METADATA_PATH} "
        f"({meta['training_population_rows']} rows, {sc['unique_brands']} brands, "
        f"{sc['unique_brand_model_pairs']} brand-model pairs, {sc['unique_towns']} towns)."
    )


if __name__ == "__main__":
    main()
