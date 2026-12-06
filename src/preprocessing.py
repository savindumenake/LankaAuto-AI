"""Reproducible Data Cleaning and Preprocessing Pipeline for LankaAuto AI (Task 04).

Run from the project root:
    python -m src.preprocessing

This module reads ``data/raw/car_price_dataset.csv`` without modifying it,
applies the approved Task 04 cleaning and scope-filtering steps, saves the
cleaned dataset to ``data/processed/vehicles_cleaned.csv``, verifies reload
integrity, and writes factual reports to:
    - reports/preprocessing_metrics.json
    - reports/preprocessing_report.md
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "car_price_dataset.csv"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "dataset_metadata.json"
DEFAULT_PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "vehicles_cleaned.csv"
DEFAULT_JSON_REPORT_PATH = PROJECT_ROOT / "reports" / "preprocessing_metrics.json"
DEFAULT_MD_REPORT_PATH = PROJECT_ROOT / "reports" / "preprocessing_report.md"

EXPECTED_RAW_COLUMNS: list[str] = [
    "Unnamed: 0",
    "Brand",
    "Model",
    "YOM",
    "Engine (cc)",
    "Gear",
    "Fuel Type",
    "Millage(KM)",
    "Town",
    "Date",
    "Leasing",
    "Condition",
    "AIR CONDITION",
    "POWER STEERING",
    "POWER MIRROR",
    "POWER WINDOW",
    "Price",
]

ALLOWED_CONDITION_VALUES = frozenset({"USED", "NEW"})
ALLOWED_LEASING_VALUES = frozenset({"No Leasing", "Ongoing Lease"})
BINARY_EQUIPMENT_MAPPING: dict[str, int] = {
    "Available": 1,
    "Not_Available": 0,
}

COLUMN_RENAME_MAP: dict[str, str] = {
    "Brand": "brand",
    "Model": "model",
    "YOM": "manufacture_year",
    "Engine (cc)": "engine_cc",
    "Gear": "transmission",
    "Fuel Type": "fuel_type",
    "Town": "town",
    "Date": "listing_date",
    "AIR CONDITION": "air_condition",
    "POWER STEERING": "power_steering",
    "POWER MIRROR": "power_mirror",
    "POWER WINDOW": "power_window",
    "Price": "price",
}

CLEANED_COLUMN_ORDER: list[str] = [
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

CATEGORICAL_TEXT_COLUMNS: list[str] = [
    "brand",
    "model",
    "transmission",
    "fuel_type",
    "town",
]

BINARY_EQUIPMENT_COLUMNS: list[str] = [
    "air_condition",
    "power_steering",
    "power_mirror",
    "power_window",
]

GROUP_SPLIT_KEY_COLUMNS: list[str] = [
    "brand",
    "model",
    "manufacture_year",
    "engine_cc",
    "transmission",
    "fuel_type",
    "town",
]

REMOVED_COLUMNS_REASONS: dict[str, str] = {
    "Unnamed: 0": "Exported CSV row index artifact; not a vehicle attribute and poses row-ordering leakage risk.",
    "Millage(KM)": "Exact deterministic linear function of YOM ((2025 - YOM) * 11,000; r = -1.0); not independently observed mileage and causes exact multicollinearity.",
    "Condition": "Becomes constant ('USED') after filtering to used vehicles.",
    "Leasing": "Becomes constant ('No Leasing') after excluding ongoing-lease listings.",
}


def compute_sha256(file_path: Path) -> str:
    """Compute the uppercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().upper()


def _to_builtin(value: Any) -> Any:
    """Convert NumPy/pandas scalar types to JSON-serializable Python builtins."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if np.isnan(val) or np.isinf(val) else val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _round_float(value: float | None, digits: int = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Validate that the raw DataFrame contains the exact expected 17 columns."""
    actual = list(df.columns)
    missing = [c for c in EXPECTED_RAW_COLUMNS if c not in actual]
    unexpected = [c for c in actual if c not in EXPECTED_RAW_COLUMNS]
    if missing or unexpected:
        raise ValueError(
            f"Raw schema validation failed. Missing: {missing}; Unexpected: {unexpected}"
        )


def remove_index_column(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the exported ``Unnamed: 0`` index column."""
    if "Unnamed: 0" not in df.columns:
        raise ValueError("Expected index column 'Unnamed: 0' not found.")
    return df.drop(columns=["Unnamed: 0"]).copy()


def remove_confirmed_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove confirmed duplicate records across all original non-index columns."""
    before = len(df)
    deduped = df.drop_duplicates(keep="first").reset_index(drop=True)
    removed = before - len(deduped)
    return deduped, removed


def filter_used_vehicles(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Validate ``Condition`` values and retain only ``USED`` vehicles."""
    if "Condition" not in df.columns:
        raise ValueError("Expected column 'Condition' not found.")
    if df["Condition"].isna().any():
        raise ValueError("Missing values found in 'Condition' before filtering.")

    normalized = df["Condition"].astype(str).str.strip().str.upper()
    unknown = sorted(set(normalized.unique()) - ALLOWED_CONDITION_VALUES)
    if unknown:
        raise ValueError(f"Unexpected values in 'Condition': {unknown}")

    before = len(df)
    filtered = df.loc[normalized == "USED"].reset_index(drop=True)
    removed = before - len(filtered)
    return filtered, removed


def filter_no_leasing(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Validate ``Leasing`` values and retain only ``No Leasing`` listings."""
    if "Leasing" not in df.columns:
        raise ValueError("Expected column 'Leasing' not found.")
    if df["Leasing"].isna().any():
        raise ValueError("Missing values found in 'Leasing' before filtering.")

    stripped = df["Leasing"].astype(str).str.strip()
    unknown = sorted(set(stripped.unique()) - ALLOWED_LEASING_VALUES)
    if unknown:
        raise ValueError(f"Unexpected values in 'Leasing': {unknown}")

    before = len(df)
    filtered = df.loc[stripped == "No Leasing"].reset_index(drop=True)
    removed = before - len(filtered)
    return filtered, removed


def drop_unreliable_and_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop deterministic ``Millage(KM)`` and now-constant ``Condition`` and ``Leasing``."""
    required = ["Millage(KM)", "Condition", "Leasing"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns missing before removal: {missing}")

    if df["Condition"].nunique(dropna=False) > 1:
        raise ValueError("'Condition' is not constant; filter to USED before dropping.")
    if df["Leasing"].nunique(dropna=False) > 1:
        raise ValueError("'Leasing' is not constant; filter to No Leasing before dropping.")

    return df.drop(columns=required).copy()


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize remaining columns to the clean snake_case schema."""
    missing = [c for c in COLUMN_RENAME_MAP if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns before renaming: {missing}")
    renamed = df.rename(columns=COLUMN_RENAME_MAP)
    return renamed[CLEANED_COLUMN_ORDER].copy()


def normalize_categorical_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """Trim leading and trailing whitespace on categorical text fields."""
    out = df.copy()
    for col in CATEGORICAL_TEXT_COLUMNS:
        if out[col].isna().any():
            raise ValueError(f"Missing values found in categorical column '{col}'.")
        out[col] = out[col].astype(str).str.strip()
        if (out[col] == "").any():
            raise ValueError(f"Empty string found after whitespace stripping in '{col}'.")
    return out


def validate_numeric_and_date_types(df: pd.DataFrame) -> pd.DataFrame:
    """Validate numeric columns, preserve original price scale, and enforce ISO dates."""
    out = df.copy()

    # manufacture_year
    yom = pd.to_numeric(out["manufacture_year"], errors="coerce")
    if yom.isna().any() or not np.all(np.isclose(yom, np.round(yom))):
        raise ValueError("Invalid non-integer values found in 'manufacture_year'.")
    out["manufacture_year"] = yom.astype("int64")

    # engine_cc
    eng = pd.to_numeric(out["engine_cc"], errors="coerce")
    if eng.isna().any() or (eng <= 0).any():
        raise ValueError("Invalid or non-positive values found in 'engine_cc'.")
    out["engine_cc"] = eng.astype("float64")

    # price (preserve original numeric scale without currency conversion)
    price = pd.to_numeric(out["price"], errors="coerce")
    if price.isna().any() or (price <= 0).any():
        raise ValueError("Invalid or non-positive values found in 'price'.")
    out["price"] = price.astype("float64")

    # listing_date -> strict ISO YYYY-MM-DD
    raw_dates = out["listing_date"].astype(str).str.strip()
    parsed = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():
        raise ValueError("Invalid or non-ISO dates found in 'listing_date'.")
    out["listing_date"] = parsed.dt.strftime("%Y-%m-%d")

    return out


def normalize_binary_equipment(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and map binary equipment columns strictly from Available/Not_Available to 1/0."""
    out = df.copy()
    allowed = set(BINARY_EQUIPMENT_MAPPING.keys())
    for col in BINARY_EQUIPMENT_COLUMNS:
        if out[col].isna().any():
            raise ValueError(f"Missing values found in binary equipment column '{col}'.")
        stripped = out[col].astype(str).str.strip()
        unknown = sorted(set(stripped.unique()) - allowed)
        if unknown:
            raise ValueError(
                f"Unknown values in binary equipment column '{col}': {unknown}. "
                f"Allowed values: {sorted(allowed)}"
            )
        out[col] = stripped.map(BINARY_EQUIPMENT_MAPPING).astype("int64")
    return out


def validate_cleaned_dataset(df: pd.DataFrame) -> None:
    """Run final structural and value assertions on the cleaned DataFrame."""
    if df.empty:
        raise ValueError("Cleaned dataset is empty.")
    if list(df.columns) != CLEANED_COLUMN_ORDER:
        raise ValueError(
            f"Cleaned column order mismatch. Expected {CLEANED_COLUMN_ORDER}, got {list(df.columns)}"
        )
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Cleaned dataset contains unexpected missing values.")

    for col in BINARY_EQUIPMENT_COLUMNS:
        vals = set(df[col].unique().tolist())
        if not vals.issubset({0, 1}):
            raise ValueError(f"Binary column '{col}' contains non-binary values: {vals}")

    if (df["price"] <= 0).any() or (df["engine_cc"] <= 0).any():
        raise ValueError("Cleaned dataset contains non-positive 'price' or 'engine_cc'.")

    iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    if not df["listing_date"].astype(str).map(lambda x: bool(iso_re.match(x))).all():
        raise ValueError("Cleaned 'listing_date' contains non-ISO formatted values.")


def _duplicate_stats(df: pd.DataFrame, subset: list[str] | None) -> dict[str, int]:
    extra = int(df.duplicated(subset=subset, keep="first").sum())
    total_in_groups = int(df.duplicated(subset=subset, keep=False).sum())
    return {
        "extra_duplicate_rows": extra,
        "total_rows_in_duplicate_groups": total_in_groups,
        "duplicate_group_count": total_in_groups - extra,
    }


def preprocess_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the full deterministic Task 04 preprocessing pipeline on a DataFrame."""
    validate_raw_schema(raw_df)

    initial_rows = int(raw_df.shape[0])
    initial_cols = int(raw_df.shape[1])
    step_accounting: list[dict[str, Any]] = []

    df = remove_index_column(raw_df)

    # Step 1: Remove confirmed duplicates across all original non-index columns
    rows_before = len(df)
    df, dup_removed = remove_confirmed_duplicates(df)
    step_accounting.append(
        {
            "step": "remove_confirmed_duplicates",
            "description": "Remove exact duplicate rows across all 16 original non-index columns (keep first).",
            "rows_before": rows_before,
            "rows_after": len(df),
            "rows_removed": dup_removed,
        }
    )

    # Step 2: Filter to USED vehicles only
    rows_before = len(df)
    df, non_used_removed = filter_used_vehicles(df)
    step_accounting.append(
        {
            "step": "filter_used_vehicles",
            "description": "Retain only Condition == 'USED' records (exclude 'NEW' vehicles).",
            "rows_before": rows_before,
            "rows_after": len(df),
            "rows_removed": non_used_removed,
        }
    )

    # Step 3: Filter to No Leasing listings only
    rows_before = len(df)
    df, lease_removed = filter_no_leasing(df)
    step_accounting.append(
        {
            "step": "filter_no_leasing",
            "description": "Retain only Leasing == 'No Leasing' records (exclude 'Ongoing Lease').",
            "rows_before": rows_before,
            "rows_after": len(df),
            "rows_removed": lease_removed,
        }
    )

    # Column removal, renaming, normalization, and validation
    df = drop_unreliable_and_constant_columns(df)
    df = rename_columns(df)
    df = normalize_categorical_whitespace(df)
    df = validate_numeric_and_date_types(df)
    df = normalize_binary_equipment(df)
    validate_cleaned_dataset(df)

    final_rows = int(df.shape[0])
    final_cols = int(df.shape[1])
    total_removed = sum(int(s["rows_removed"]) for s in step_accounting)
    if initial_rows - total_removed != final_rows:
        raise RuntimeError(
            f"Row-count reconciliation failed: {initial_rows} - {total_removed} != {final_rows}"
        )

    # Post-cleaning duplicate checks (distinguishing confirmed vs possible relistings)
    cleaned_no_date = [c for c in CLEANED_COLUMN_ORDER if c != "listing_date"]
    duplicate_checks = {
        "exact_all_cleaned_columns": _duplicate_stats(df, subset=CLEANED_COLUMN_ORDER),
        "possible_relistings_excl_listing_date": _duplicate_stats(df, subset=cleaned_no_date),
        "possible_relistings_core_group_key": _duplicate_stats(df, subset=GROUP_SPLIT_KEY_COLUMNS),
        "recommended_task06_group_key_columns": GROUP_SPLIT_KEY_COLUMNS,
    }

    price_s = df["price"]
    price_stats = {
        "count": int(price_s.shape[0]),
        "min": _round_float(price_s.min()),
        "q1": _round_float(price_s.quantile(0.25)),
        "median": _round_float(price_s.median()),
        "mean": _round_float(price_s.mean()),
        "q3": _round_float(price_s.quantile(0.75)),
        "max": _round_float(price_s.max()),
        "std": _round_float(price_s.std()),
        "skewness": _round_float(price_s.skew()) if len(price_s) > 2 else None,
        "unit_converted": False,
        "unit_status": "unverified_original_scale_preserved",
    }

    metrics: dict[str, Any] = {
        "dimensions": {
            "initial_rows": initial_rows,
            "initial_columns": initial_cols,
            "final_rows": final_rows,
            "final_columns": final_cols,
            "total_rows_removed": total_removed,
            "rows_retained_pct": round((final_rows / initial_rows) * 100, 2) if initial_rows else 0.0,
            "reconciliation_valid": (initial_rows - total_removed == final_rows),
        },
        "step_accounting": step_accounting,
        "removed_columns": REMOVED_COLUMNS_REASONS,
        "column_rename_map": COLUMN_RENAME_MAP,
        "final_schema": {col: str(df[col].dtype) for col in CLEANED_COLUMN_ORDER},
        "remaining_missing_values": int(df.isna().sum().sum()),
        "duplicate_checks_after_cleaning": duplicate_checks,
        "final_price_statistics": price_stats,
        "final_cardinality": {
            "unique_brands": int(df["brand"].nunique()),
            "unique_models": int(df["model"].nunique()),
            "unique_brand_model_pairs": int(df[["brand", "model"]].drop_duplicates().shape[0]),
            "unique_towns": int(df["town"].nunique()),
            "listing_date_min": str(df["listing_date"].min()),
            "listing_date_max": str(df["listing_date"].max()),
        },
    }

    return df, metrics


def render_preprocessing_report(metrics: dict[str, Any]) -> str:
    """Render a factual Markdown report summarizing Task 04 preprocessing."""
    integ = metrics["integrity"]
    dims = metrics["dimensions"]
    dups = metrics["duplicate_checks_after_cleaning"]
    price = metrics["final_price_statistics"]
    card = metrics["final_cardinality"]

    lines: list[str] = [
        "# Data Cleaning and Preprocessing Report — Task 04",
        "",
        "**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  ",
        "**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  ",
        "**Script:** `src/preprocessing.py` (`python -m src.preprocessing`)",
        "",
        "---",
        "",
        "## 1. File Integrity & Verification",
        "",
        f"- **Raw Input:** `{integ['raw_data_path']}` (SHA-256: `{integ['raw_sha256_after']}`, matches Task 02: `{integ['raw_checksum_unchanged']}`)",
        f"- **Processed Output:** `{integ['processed_data_path']}` (`{integ['processed_file_size_bytes']:,}` bytes, SHA-256: `{integ['processed_sha256']}`)",
        f"- **Reload Verification:** Passed (`{integ['reloaded_rows']:,}` rows × `{integ['reloaded_columns']}` columns)",
        "- **Git Tracking:** Both raw and processed CSV files remain excluded via `.gitignore` until upstream redistribution permissions are resolved.",
        "",
        "---",
        "",
        "## 2. Record-Count Reconciliation",
        "",
        f"- **Before Cleaning:** `{dims['initial_rows']:,}` rows × `{dims['initial_columns']}` columns",
        f"- **After Cleaning:** `{dims['final_rows']:,}` rows × `{dims['final_columns']}` columns (`{dims['rows_retained_pct']:.2f}%` retained)",
        f"- **Total Rows Removed:** `{dims['total_rows_removed']:,}` (Reconciliation valid: `{dims['reconciliation_valid']}`)",
        "",
        "| Step | Rows Before | Rows Removed | Rows After | Operation |",
        "|---|---:|---:|---:|---|",
    ]

    for step in metrics["step_accounting"]:
        lines.append(
            f"| `{step['step']}` | {step['rows_before']:,} | {step['rows_removed']:,} | "
            f"{step['rows_after']:,} | {step['description']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Schema Changes and Removed Columns",
            "",
            "### Removed Columns",
            "",
            "| Removed Column | Reason |",
            "|---|---|",
        ]
    )

    for col, reason in metrics["removed_columns"].items():
        lines.append(f"| `{col}` | {reason} |")

    lines.extend(
        [
            "",
            "### Standardized Cleaned Schema (13 Columns)",
            "",
            "| Original Column | Cleaned Column | Final Dtype | Notes |",
            "|---|---|---|---|",
        ]
    )

    reverse_map = {v: k for k, v in metrics["column_rename_map"].items()}
    for col, dtype in metrics["final_schema"].items():
        orig = reverse_map.get(col, col)
        note = "Binary mapped (`Available` -> `1`, `Not_Available` -> `0`)" if col in BINARY_EQUIPMENT_COLUMNS else (
            "Metadata for leakage-aware splitting; not a direct UI input" if col == "listing_date" else (
                "Target variable (original numeric scale preserved)" if col == "price" else "Validated & retained"
            )
        )
        lines.append(f"| `{orig}` | `{col}` | `{dtype}` | {note} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Post-Cleaning Quality & Duplicate Checks",
            "",
            f"- **Remaining Missing Values:** `{metrics['remaining_missing_values']}`",
            f"- **Exact Duplicates Across All 13 Cleaned Columns:** `{dups['exact_all_cleaned_columns']['extra_duplicate_rows']:,}` extra rows (`{dups['exact_all_cleaned_columns']['duplicate_group_count']:,}` groups)",
            f"- **Possible Relistings (Same Specs + Price, Different `listing_date`):** `{dups['possible_relistings_excl_listing_date']['extra_duplicate_rows']:,}` extra rows (`{dups['possible_relistings_excl_listing_date']['duplicate_group_count']:,}` groups)",
            f"- **Possible Relistings / Identical-Spec Vehicles (Core Group Key):** `{dups['possible_relistings_core_group_key']['extra_duplicate_rows']:,}` extra rows (`{dups['possible_relistings_core_group_key']['duplicate_group_count']:,}` groups)",
            f"- **Recommended Group-Aware Split Key for Task 06:** {', '.join(f'`{c}`' for c in dups['recommended_task06_group_key_columns'])}",
            "",
            "### Final Cardinality & Target (`price`) Summary",
            "",
            f"- **Unique Brands / Models / (Brand, Model) Pairs / Towns:** `{card['unique_brands']:,}` / `{card['unique_models']:,}` / `{card['unique_brand_model_pairs']:,}` / `{card['unique_towns']:,}`",
            f"- **Listing Date Span:** `{card['listing_date_min']}` to `{card['listing_date_max']}`",
            f"- **`price` (Original Unconverted Scale):** min=`{price['min']}`, Q1=`{price['q1']}`, median=`{price['median']}`, mean=`{price['mean']}`, Q3=`{price['q3']}`, max=`{price['max']}`, std=`{price['std']}`, skewness=`{price['skewness']}`",
            "",
            "---",
            "",
            "## 5. Key Decisions, Justifications, and Limitations",
            "",
            "1. **Why deterministic mileage (`Millage(KM)`) was excluded:** Task 03 proved that `Millage(KM) == (2025 - YOM) * 11,000` (`r = -1.0`) across all 9,788 raw rows. Because it is a synthetic linear transform of manufacture year rather than observed odometer mileage, keeping it adds zero new information and introduces exact multicollinearity for Linear Regression.",
            "2. **Why `NEW` vehicles were excluded:** The project scope is Sri Lankan *used* vehicle price prediction. Brand-new vehicles follow a distinct pricing regime and represented a small minority (`94` raw rows), so filtering to `Condition == 'USED'` keeps the modeling target coherent.",
            "3. **Why `Ongoing Lease` listings were excluded:** In Sri Lankan classifieds, listings with an ongoing lease frequently quote the seller's hand/down-payment amount rather than the full vehicle valuation. Excluding `'Ongoing Lease'` prevents mixing incompatible price conventions in the target variable.",
            "4. **Why genuine expensive vehicles (statistical price outliers) were retained:** Right-skewed vehicle markets naturally include legitimate luxury and high-end models (e.g., high-spec SUVs and premium European brands). No record was demonstrated to be an invalid price error, so retaining valid upper-tail listings avoids artificial truncation bias.",
            "5. **Why the `price` scale remains unconverted:** Although numeric magnitudes are consistent with LKR lakhs (`100,000 LKR`), neither the CSV header nor the Kaggle dataset page explicitly confirms the unit. No currency conversion is applied without verification.",
            "6. **Historical listing prices vs. current transaction prices:** Listings span `2024-12-03` to `2025-02-05` (`64` days) and reflect seller-posted asking prices rather than confirmed final sale prices. Any model trained on this dataset will estimate historical listing prices, not current transaction prices.",
            "7. **No pre-split learned transformations:** Global imputation, scaling, target encoding, and categorical encoding were intentionally omitted here and will be fit strictly inside training folds after Task 06 splitting.",
            "",
        ]
    )

    return "\n".join(lines)


def run_preprocessing(
    raw_data_path: Path = DEFAULT_RAW_DATA_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    processed_data_path: Path = DEFAULT_PROCESSED_DATA_PATH,
    json_report_path: Path = DEFAULT_JSON_REPORT_PATH,
    md_report_path: Path = DEFAULT_MD_REPORT_PATH,
) -> dict[str, Any]:
    """Run the full preprocessing pipeline from disk, save outputs, and verify reload."""
    if not raw_data_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_data_path}")

    raw_sha_before = compute_sha256(raw_data_path)
    expected_raw_sha: str | None = None
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_raw_sha = meta.get("sha256_checksum")
    if expected_raw_sha and raw_sha_before != expected_raw_sha.upper():
        raise ValueError(
            f"Raw dataset SHA-256 mismatch! Expected {expected_raw_sha}, got {raw_sha_before}"
        )

    raw_df = pd.read_csv(raw_data_path)
    cleaned_df, metrics = preprocess_dataframe(raw_df)

    processed_data_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_data_path, index=False)

    # Reload verification
    reloaded_df = pd.read_csv(processed_data_path)
    validate_cleaned_dataset(reloaded_df)
    if reloaded_df.shape != cleaned_df.shape:
        raise RuntimeError(
            f"Reloaded CSV shape mismatch: {reloaded_df.shape} != {cleaned_df.shape}"
        )
    if not np.allclose(reloaded_df["price"].to_numpy(), cleaned_df["price"].to_numpy()):
        raise RuntimeError("Reloaded 'price' values do not match cleaned DataFrame.")

    raw_sha_after = compute_sha256(raw_data_path)
    if raw_sha_after != raw_sha_before:
        raise RuntimeError("Raw dataset checksum changed unexpectedly during preprocessing!")

    processed_sha = compute_sha256(processed_data_path)
    metrics["integrity"] = {
        "raw_data_path": str(raw_data_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if raw_data_path.is_relative_to(PROJECT_ROOT)
        else str(raw_data_path),
        "raw_sha256_expected": expected_raw_sha,
        "raw_sha256_after": raw_sha_after,
        "raw_checksum_unchanged": (
            raw_sha_before == raw_sha_after
            and (expected_raw_sha is None or raw_sha_after == expected_raw_sha.upper())
        ),
        "processed_data_path": str(processed_data_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if processed_data_path.is_relative_to(PROJECT_ROOT)
        else str(processed_data_path),
        "processed_file_size_bytes": processed_data_path.stat().st_size,
        "processed_sha256": processed_sha,
        "reloaded_rows": int(reloaded_df.shape[0]),
        "reloaded_columns": int(reloaded_df.shape[1]),
    }

    json_report_path.parent.mkdir(parents=True, exist_ok=True)
    json_report_path.write_text(
        json.dumps(metrics, indent=2, default=_to_builtin) + "\n",
        encoding="utf-8",
    )
    md_report_path.write_text(render_preprocessing_report(metrics), encoding="utf-8")

    return metrics


def main() -> None:
    """CLI entry point for ``python -m src.preprocessing``."""
    metrics = run_preprocessing()
    dims = metrics["dimensions"]
    integ = metrics["integrity"]
    print(
        f"Preprocessing complete: {dims['initial_rows']} -> {dims['final_rows']} rows "
        f"({dims['initial_columns']} -> {dims['final_columns']} cols)"
    )
    print(f"Raw SHA-256 unchanged: {integ['raw_checksum_unchanged']}")
    print(f"Processed CSV saved: {integ['processed_data_path']} (SHA-256: {integ['processed_sha256']})")
    print(f"Reports written: {DEFAULT_JSON_REPORT_PATH} and {DEFAULT_MD_REPORT_PATH}")


if __name__ == "__main__":
    main()
