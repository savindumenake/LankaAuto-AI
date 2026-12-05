"""Reproducible Dataset Quality Audit for LankaAuto AI (Task 03).

Run from the project root:
    python -m src.data_audit

This module performs a read-only audit of ``data/raw/car_price_dataset.csv``
without modifying, cleaning, filtering, or overwriting the raw dataset.
It writes factual, aggregate audit results to:
    - reports/dataset_quality_metrics.json
    - reports/dataset_quality_audit.md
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
DEFAULT_JSON_REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_quality_metrics.json"
DEFAULT_MD_REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_quality_audit.md"

PLACEHOLDER_STRINGS = frozenset(
    {"unknown", "n/a", "na", "null", "none", "-", "--", "?", "nan", "missing"}
)

EXPECTED_TYPES: dict[str, str] = {
    "Unnamed: 0": "index artifact (not a modeling feature)",
    "Brand": "categorical (string)",
    "Model": "categorical (string)",
    "YOM": "numeric (integer year)",
    "Engine (cc)": "numeric (float/int)",
    "Gear": "categorical (string)",
    "Fuel Type": "categorical (string)",
    "Millage(KM)": "numeric (float/int)",
    "Town": "categorical (string)",
    "Date": "temporal (date)",
    "Leasing": "categorical (string)",
    "Condition": "categorical (string)",
    "AIR CONDITION": "binary categorical (string)",
    "POWER STEERING": "binary categorical (string)",
    "POWER MIRROR": "binary categorical (string)",
    "POWER WINDOW": "binary categorical (string)",
    "Price": "numeric target (float)",
}

BINARY_EQUIPMENT_COLS = [
    "AIR CONDITION",
    "POWER STEERING",
    "POWER MIRROR",
    "POWER WINDOW",
]

CORE_VEHICLE_ATTR_COLS = [
    "Brand",
    "Model",
    "YOM",
    "Engine (cc)",
    "Gear",
    "Fuel Type",
    "Millage(KM)",
    "Town",
    "Condition",
]


def compute_sha256(file_path: Path) -> str:
    """Compute the uppercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().upper()


def _is_string_series(series: pd.Series) -> bool:
    """Return True if a pandas Series holds object or string data."""
    return pd.api.types.is_string_dtype(series.dtype) or series.dtype == object


def _to_builtin(value: Any) -> Any:
    """Convert NumPy/pandas scalar types to JSON-serializable Python builtins."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if np.isnan(val) or np.isinf(val) else val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return value


def _round_float(value: float | None, digits: int = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def audit_structure(df: pd.DataFrame) -> dict[str, Any]:
    """Audit dataset dimensions, columns, types, unique counts, and index artifacts."""
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

    columns_info: list[dict[str, Any]] = []
    for col in df.columns:
        columns_info.append(
            {
                "name": str(col),
                "inferred_dtype": str(df[col].dtype),
                "expected_type": EXPECTED_TYPES.get(str(col), "unexpected / undocumented"),
                "role": "numeric" if col in numeric_cols else "categorical_or_text",
                "non_null_count": int(df[col].notna().sum()),
                "unique_count": int(df[col].nunique(dropna=True)),
            }
        )

    index_artifacts: list[dict[str, Any]] = []
    for col in df.columns:
        if str(col).startswith("Unnamed:") or str(col).lower() in {"index", "id"}:
            s = df[col]
            is_sequential = bool(
                pd.api.types.is_integer_dtype(s)
                and s.notna().all()
                and np.array_equal(s.to_numpy(), np.arange(len(df)))
            )
            index_artifacts.append(
                {
                    "column": str(col),
                    "dtype": str(s.dtype),
                    "unique_count": int(s.nunique(dropna=True)),
                    "is_exact_zero_based_sequence": is_sequential,
                    "min": _to_builtin(s.min()) if pd.api.types.is_numeric_dtype(s) else None,
                    "max": _to_builtin(s.max()) if pd.api.types.is_numeric_dtype(s) else None,
                }
            )

    unexpected_columns = [str(c) for c in df.columns if str(c) not in EXPECTED_TYPES]

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "numeric_columns": [str(c) for c in numeric_cols],
        "categorical_or_text_columns": [str(c) for c in categorical_cols],
        "column_details": columns_info,
        "potential_index_artifacts": index_artifacts,
        "unexpected_columns": unexpected_columns,
    }


def audit_missing_and_invalid(df: pd.DataFrame) -> dict[str, Any]:
    """Audit nulls, empty/whitespace strings, placeholders, and domain anomalies."""
    n_rows = len(df)
    per_column: dict[str, dict[str, Any]] = {}
    total_nulls = 0
    total_empty_or_ws = 0
    total_placeholders = 0

    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        total_nulls += null_count

        empty_or_ws_count = 0
        placeholder_count = 0
        placeholder_values_found: dict[str, int] = {}

        if _is_string_series(s):
            non_null = s.dropna().astype(str)
            empty_or_ws_mask = non_null.str.strip() == ""
            empty_or_ws_count = int(empty_or_ws_mask.sum())
            total_empty_or_ws += empty_or_ws_count

            normalized = non_null.str.strip().str.lower()
            placeholder_mask = normalized.isin(PLACEHOLDER_STRINGS)
            placeholder_count = int(placeholder_mask.sum())
            total_placeholders += placeholder_count
            if placeholder_count > 0:
                vc = non_null[placeholder_mask].value_counts()
                placeholder_values_found = {str(k): int(v) for k, v in vc.items()}

        per_column[str(col)] = {
            "null_count": null_count,
            "null_pct": round((null_count / n_rows) * 100, 4) if n_rows else 0.0,
            "empty_or_whitespace_count": empty_or_ws_count,
            "placeholder_count": placeholder_count,
            "placeholder_values_found": placeholder_values_found,
        }

    # Check expected numeric columns for invalid strings if loaded as non-numeric
    expected_numeric_cols = ["Unnamed: 0", "YOM", "Engine (cc)", "Millage(KM)", "Price"]
    numeric_string_errors: dict[str, int] = {}
    zero_and_negative: dict[str, dict[str, int]] = {}

    for col in expected_numeric_cols:
        if col not in df.columns:
            continue
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            coerced = pd.to_numeric(s, errors="coerce")
            invalid_str_count = int((s.notna() & coerced.isna()).sum())
            numeric_string_errors[col] = invalid_str_count
            num_s = coerced
        else:
            numeric_string_errors[col] = 0
            num_s = s

        zero_and_negative[col] = {
            "zero_count": int((num_s == 0).sum()),
            "negative_count": int((num_s < 0).sum()),
        }

    # Domain-specific suspicious value checks
    suspicious_checks: dict[str, Any] = {}

    if "YOM" in df.columns:
        yom = pd.to_numeric(df["YOM"], errors="coerce")
        suspicious_checks["yom"] = {
            "min": _to_builtin(yom.min()),
            "max": _to_builtin(yom.max()),
            "below_1950_count": int((yom < 1950).sum()),
            "below_1980_count": int((yom < 1980).sum()),
            "above_2025_count": int((yom > 2025).sum()),
            "above_2026_count": int((yom > 2026).sum()),
        }

    if "Engine (cc)" in df.columns:
        eng = pd.to_numeric(df["Engine (cc)"], errors="coerce")
        fuel = (
            df["Fuel Type"].astype(str).str.strip().str.lower()
            if "Fuel Type" in df.columns
            else pd.Series("", index=df.index)
        )
        is_ev = fuel == "electric"
        suspicious_checks["engine_cc"] = {
            "min": _to_builtin(eng.min()),
            "max": _to_builtin(eng.max()),
            "zero_count_total": int((eng == 0).sum()),
            "zero_count_electric": int(((eng == 0) & is_ev).sum()),
            "zero_count_non_electric": int(((eng == 0) & (~is_ev)).sum()),
            "negative_count": int((eng < 0).sum()),
            "below_100_non_zero_count": int(((eng > 0) & (eng < 100)).sum()),
            "above_6000_count": int((eng > 6000).sum()),
            "above_8000_count": int((eng > 8000).sum()),
        }

    if "Millage(KM)" in df.columns:
        mil = pd.to_numeric(df["Millage(KM)"], errors="coerce")
        cond = (
            df["Condition"].astype(str).str.strip().str.upper()
            if "Condition" in df.columns
            else pd.Series("", index=df.index)
        )
        suspicious_checks["mileage_km"] = {
            "min": _to_builtin(mil.min()),
            "max": _to_builtin(mil.max()),
            "negative_count": int((mil < 0).sum()),
            "zero_count_total": int((mil == 0).sum()),
            "zero_count_used": int(((mil == 0) & (cond == "USED")).sum()),
            "zero_count_new": int(((mil == 0) & (cond == "NEW")).sum()),
            "below_100_used_count": int(((mil > 0) & (mil < 100) & (cond == "USED")).sum()),
            "above_500000_count": int((mil > 500000).sum()),
            "above_1000000_count": int((mil > 1000000).sum()),
        }

    return {
        "total_null_cells": total_nulls,
        "total_empty_or_whitespace_cells": total_empty_or_ws,
        "total_placeholder_cells": total_placeholders,
        "per_column": per_column,
        "numeric_invalid_string_counts": numeric_string_errors,
        "zero_and_negative_counts": zero_and_negative,
        "suspicious_domain_checks": suspicious_checks,
    }


def _duplicate_summary(df: pd.DataFrame, subset: list[str] | None) -> dict[str, Any]:
    """Compute extra duplicate rows, total rows in duplicate groups, and group count."""
    if subset is not None and not all(col in df.columns for col in subset):
        return {
            "subset": subset,
            "available": False,
            "extra_duplicate_rows": 0,
            "total_rows_in_duplicate_groups": 0,
            "duplicate_group_count": 0,
        }

    dup_extra = df.duplicated(subset=subset, keep="first")
    dup_all = df.duplicated(subset=subset, keep=False)
    n_extra = int(dup_extra.sum())
    n_all = int(dup_all.sum())
    n_groups = n_all - n_extra  # Each group of size k contributes k to n_all and k-1 to n_extra.

    return {
        "subset": subset if subset is not None else list(df.columns),
        "available": True,
        "extra_duplicate_rows": n_extra,
        "total_rows_in_duplicate_groups": n_all,
        "duplicate_group_count": n_groups,
    }


def audit_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze exact duplicates, non-index duplicates, and potential listing duplicates."""
    exact_all = _duplicate_summary(df, subset=None)

    non_index_cols = [c for c in df.columns if str(c) != "Unnamed: 0"]
    excl_index = _duplicate_summary(df, subset=non_index_cols)

    non_index_no_date = [c for c in non_index_cols if str(c) != "Date"]
    same_vehicle_and_price_diff_date = _duplicate_summary(df, subset=non_index_no_date)

    core_attrs = [c for c in CORE_VEHICLE_ATTR_COLS if c in df.columns]
    same_core_attrs_any_date_price = _duplicate_summary(df, subset=core_attrs)

    return {
        "exact_full_row_duplicates": exact_all,
        "confirmed_duplicates_excluding_index": excl_index,
        "possible_duplicates_excluding_index_and_date": same_vehicle_and_price_diff_date,
        "possible_duplicates_core_vehicle_attributes": same_core_attrs_any_date_price,
    }


def audit_target_price(df: pd.DataFrame) -> dict[str, Any]:
    """Audit the Price target variable and document unit verification status."""
    if "Price" not in df.columns:
        return {"available": False}

    raw_s = df["Price"]
    num_s = pd.to_numeric(raw_s, errors="coerce")
    valid = num_s.dropna()

    q1 = float(valid.quantile(0.25)) if len(valid) else None
    q3 = float(valid.quantile(0.75)) if len(valid) else None
    iqr = (q3 - q1) if (q1 is not None and q3 is not None) else None
    lower_fence = (q1 - 1.5 * iqr) if (q1 is not None and iqr is not None) else None
    upper_fence = (q3 + 1.5 * iqr) if (q3 is not None and iqr is not None) else None

    percentiles = {
        f"p{p}": _round_float(valid.quantile(p / 100.0)) if len(valid) else None
        for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)
    }

    return {
        "available": True,
        "dtype": str(raw_s.dtype),
        "non_null_count": int(valid.shape[0]),
        "missing_count": int(raw_s.isna().sum()),
        "invalid_non_numeric_count": int((raw_s.notna() & num_s.isna()).sum()),
        "min": _round_float(valid.min()) if len(valid) else None,
        "max": _round_float(valid.max()) if len(valid) else None,
        "mean": _round_float(valid.mean()) if len(valid) else None,
        "median": _round_float(valid.median()) if len(valid) else None,
        "std": _round_float(valid.std()) if len(valid) else None,
        "skewness": _round_float(valid.skew()) if len(valid) > 2 else None,
        "percentiles": percentiles,
        "iqr": _round_float(iqr),
        "iqr_lower_fence": _round_float(lower_fence),
        "iqr_upper_fence": _round_float(upper_fence),
        "below_iqr_fence_count": int((valid < lower_fence).sum()) if lower_fence is not None else 0,
        "above_iqr_fence_count": int((valid > upper_fence).sum()) if upper_fence is not None else 0,
        "zero_count": int((valid == 0).sum()),
        "negative_count": int((valid < 0).sum()),
        "extreme_low_below_1_count": int((valid < 1.0).sum()),
        "extreme_low_below_5_count": int((valid < 5.0).sum()),
        "extreme_high_above_300_count": int((valid > 300.0).sum()),
        "extreme_high_above_500_count": int((valid > 500.0).sum()),
        "extreme_high_above_1000_count": int((valid > 1000.0).sum()),
        "price_unit_verification": {
            "status": "unverified",
            "currency_conversion_performed": False,
            "supporting_observation": (
                "Observed Price values (e.g., median and quartiles around tens to low hundreds) "
                "are numerically consistent with Sri Lankan Rupees scaled in lakhs (100,000 LKR), "
                "where 100.0 would correspond to 10,000,000 LKR. However, neither the CSV header "
                "nor the available Kaggle dataset page screenshot explicitly states the unit."
            ),
            "required_confirmation": (
                "Confirm the exact Price unit directly from the Kaggle publisher or cross-check "
                "original Ikman.lk / Riyasewana.com listings before presenting currency-converted "
                "figures in the final UI or report."
            ),
        },
    }


def audit_condition_scope(df: pd.DataFrame) -> dict[str, Any]:
    """Audit the Condition column and evaluate used-vehicle scope definitions."""
    if "Condition" not in df.columns:
        return {"available": False}

    raw = df["Condition"]
    raw_counts = {str(k): int(v) for k, v in raw.value_counts(dropna=False).items()}

    non_null = raw.dropna().astype(str)
    has_leading_or_trailing_ws = int((non_null != non_null.str.strip()).sum())
    normalized = non_null.str.strip().str.upper()
    norm_counts = {str(k): int(v) for k, v in normalized.value_counts().items()}

    n_total = len(df)
    used_only = int((normalized == "USED").sum())
    used_plus_recond = int(normalized.isin({"USED", "RECONDITIONED"}).sum())
    excl_new = int((~normalized.isin({"NEW", "BRAND NEW"})).sum())

    return {
        "available": True,
        "raw_value_counts": raw_counts,
        "normalized_value_counts": norm_counts,
        "leading_or_trailing_whitespace_count": has_leading_or_trailing_ws,
        "capitalization_inconsistency_detected": len(
            {k for k in raw_counts if k != "nan"}
        )
        != len(norm_counts),
        "scope_scenarios": {
            "all_records_unfiltered": n_total,
            "used_only": used_only,
            "used_and_reconditioned": used_plus_recond,
            "excluding_new_and_brand_new": excl_new,
        },
        "recommendation": (
            "Filter to Condition == 'USED' in Task 04 to align strictly with the project scope "
            "(Sri Lankan Used Vehicle Price Prediction), while documenting the exact count of "
            "excluded non-used records."
        ),
    }


def audit_temporal(df: pd.DataFrame) -> dict[str, Any]:
    """Audit the Date column, date formats, range, monthly counts, and YOM consistency."""
    if "Date" not in df.columns:
        return {"available": False}

    raw = df["Date"]
    non_null = raw.dropna().astype(str).str.strip()

    def _classify_pattern(val: str) -> str:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", val):
            return "YYYY-MM-DD"
        if re.fullmatch(r"\d{2}/\d{2}/\d{4}", val):
            return "DD/MM/YYYY_or_MM/DD/YYYY"
        if re.fullmatch(r"\d{4}/\d{2}/\d{2}", val):
            return "YYYY/MM/DD"
        return "other"

    pattern_counts = (
        non_null.map(_classify_pattern).value_counts().to_dict() if len(non_null) else {}
    )
    pattern_counts = {str(k): int(v) for k, v in pattern_counts.items()}

    parsed = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
    fallback_mask = raw.notna() & parsed.isna()
    if fallback_mask.any():
        parsed_fallback = pd.to_datetime(raw[fallback_mask], errors="coerce")
        parsed = parsed.fillna(parsed_fallback)

    valid_dates = parsed.dropna()
    invalid_date_count = int((raw.notna() & parsed.isna()).sum())
    ambiguous_count = int(pattern_counts.get("DD/MM/YYYY_or_MM/DD/YYYY", 0))

    earliest = valid_dates.min().strftime("%Y-%m-%d") if len(valid_dates) else None
    latest = valid_dates.max().strftime("%Y-%m-%d") if len(valid_dates) else None
    span_days = int((valid_dates.max() - valid_dates.min()).days) if len(valid_dates) else None

    monthly_dist = (
        valid_dates.dt.to_period("M").astype(str).value_counts().sort_index().to_dict()
        if len(valid_dates)
        else {}
    )
    monthly_dist = {str(k): int(v) for k, v in monthly_dist.items()}

    yom_consistency: dict[str, Any] = {}
    if "YOM" in df.columns:
        yom = pd.to_numeric(df["YOM"], errors="coerce")
        both_valid = yom.notna() & parsed.notna()
        listing_year = parsed.dt.year
        yom_gt_listing = int((both_valid & (yom > listing_year)).sum())
        yom_eq_listing = int((both_valid & (yom == listing_year)).sum())
        yom_lt_listing = int((both_valid & (yom < listing_year)).sum())
        yom_consistency = {
            "yom_greater_than_listing_year_count": yom_gt_listing,
            "yom_equal_to_listing_year_count": yom_eq_listing,
            "yom_less_than_listing_year_count": yom_lt_listing,
        }

    return {
        "available": True,
        "format_pattern_counts": pattern_counts,
        "valid_parsed_count": int(valid_dates.shape[0]),
        "missing_count": int(raw.isna().sum()),
        "invalid_unparseable_count": invalid_date_count,
        "ambiguous_format_count": ambiguous_count,
        "earliest_valid_date": earliest,
        "latest_valid_date": latest,
        "date_span_days": span_days,
        "year_month_distribution": monthly_dist,
        "yom_vs_listing_year": yom_consistency,
        "split_recommendation": (
            "Use a deduplicated, group-aware and/or chronological split strategy in Task 05. "
            "Deduplicate confirmed duplicate rows first, and group potential relisted vehicles "
            "so the same listing never spans both train and test sets. If temporal drift across "
            "months is significant, evaluate a chronological holdout alongside grouped CV."
        ),
    }


def audit_features(df: pd.DataFrame) -> dict[str, Any]:
    """Audit categorical and numerical features, relationships, and IQR outliers."""
    cat_cols = [
        c
        for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) and str(c) != "Date"
    ]
    n_rows = len(df)

    categorical_audit: dict[str, Any] = {}
    for col in cat_cols:
        s = df[col].dropna().astype(str)
        vc = s.value_counts()
        rare_lt_10 = int((vc < 10).sum())
        rare_lt_1pct = int(((vc / n_rows) < 0.01).sum()) if n_rows else 0

        ws_count = int((s != s.str.strip()).sum())
        norm_unique = int(s.str.strip().str.casefold().nunique())
        case_or_ws_collisions = int(vc.shape[0] - norm_unique)

        top_10 = [
            {
                "value": str(k),
                "count": int(v),
                "pct": round((int(v) / n_rows) * 100, 2) if n_rows else 0.0,
            }
            for k, v in vc.head(10).items()
        ]

        categorical_audit[str(col)] = {
            "unique_count": int(vc.shape[0]),
            "rare_categories_lt_10_count": rare_lt_10,
            "rare_categories_lt_1pct_count": rare_lt_1pct,
            "leading_or_trailing_whitespace_count": ws_count,
            "case_or_whitespace_collision_count": case_or_ws_collisions,
            "top_categories": top_10,
        }

    brand_model: dict[str, Any] = {}
    if "Brand" in df.columns and "Model" in df.columns:
        bm = df[["Brand", "Model"]].dropna().astype(str)
        brand_per_model = bm.groupby("Model")["Brand"].nunique()
        shared_models = brand_per_model[brand_per_model > 1]
        brand_model = {
            "unique_brands": int(bm["Brand"].nunique()),
            "unique_models": int(bm["Model"].nunique()),
            "unique_brand_model_pairs": int(bm.drop_duplicates().shape[0]),
            "models_associated_with_multiple_brands_count": int(shared_models.shape[0]),
            "sample_shared_model_names": [str(m) for m in shared_models.index[:10]],
        }

    binary_equipment: dict[str, dict[str, int]] = {}
    for col in BINARY_EQUIPMENT_COLS:
        if col in df.columns:
            vc = df[col].value_counts(dropna=False)
            binary_equipment[col] = {str(k): int(v) for k, v in vc.items()}

    leasing_audit: dict[str, Any] = {}
    if "Leasing" in df.columns:
        vc = df["Leasing"].value_counts(dropna=False)
        leasing_audit = {
            "value_counts": {str(k): int(v) for k, v in vc.items()},
            "encoding_note": (
                "Observed categorical labels describe whether a vehicle listing has an ongoing "
                "lease or no leasing attached, rather than a simple Yes/No flag."
            ),
        }

    numeric_audit: dict[str, Any] = {}
    for col in ("YOM", "Engine (cc)", "Millage(KM)", "Price"):
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) == 0:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        low_f = q1 - 1.5 * iqr
        high_f = q3 + 1.5 * iqr
        numeric_audit[col] = {
            "count": int(s.shape[0]),
            "mean": _round_float(s.mean()),
            "std": _round_float(s.std()),
            "min": _round_float(s.min()),
            "q1": _round_float(q1),
            "median": _round_float(s.median()),
            "q3": _round_float(q3),
            "max": _round_float(s.max()),
            "iqr": _round_float(iqr),
            "iqr_lower_fence": _round_float(low_f),
            "iqr_upper_fence": _round_float(high_f),
            "below_iqr_fence_count": int((s < low_f).sum()),
            "above_iqr_fence_count": int((s > high_f).sum()),
        }

    yom_mileage_collinearity: dict[str, Any] = {}
    if "YOM" in df.columns and "Millage(KM)" in df.columns:
        yom_s = pd.to_numeric(df["YOM"], errors="coerce")
        mil_s = pd.to_numeric(df["Millage(KM)"], errors="coerce")
        valid_pair = yom_s.notna() & mil_s.notna()
        if int(valid_pair.sum()) > 1:
            corr = float(yom_s[valid_pair].corr(mil_s[valid_pair]))
            expected_mil = (2025 - yom_s[valid_pair]) * 11000
            exact_formula_matches = int(((mil_s[valid_pair] - expected_mil).abs() == 0).sum())
            yom_mileage_collinearity = {
                "pearson_correlation": _round_float(corr, 6),
                "exact_linear_formula_match_count": exact_formula_matches,
                "valid_pair_count": int(valid_pair.sum()),
                "is_exact_deterministic_formula": exact_formula_matches == int(valid_pair.sum()),
                "formula_observed": "Millage(KM) == (2025 - YOM) * 11000",
            }

    return {
        "categorical": categorical_audit,
        "brand_model_relationship": brand_model,
        "binary_equipment_features": binary_equipment,
        "leasing_feature": leasing_audit,
        "numerical": numeric_audit,
        "yom_mileage_collinearity": yom_mileage_collinearity,
    }


def assess_leakage(
    duplicates: dict[str, Any],
    temporal: dict[str, Any],
) -> dict[str, Any]:
    """Document potential data leakage risks and proposed feature inclusion table."""
    excl_idx_dups = duplicates["confirmed_duplicates_excluding_index"]["extra_duplicate_rows"]
    core_dups = duplicates["possible_duplicates_core_vehicle_attributes"]["extra_duplicate_rows"]

    risks = [
        {
            "category": "Exported Index Artifact (`Unnamed: 0`)",
            "status": "Confirmed artifact — exclude from modeling",
            "detail": (
                "`Unnamed: 0` is an exported row index. If rows are ordered by Brand, Date, or "
                "Price, retaining it can leak row-ordering patterns into tree-based models."
            ),
        },
        {
            "category": "Duplicate & Relisted Vehicles Across Splits",
            "status": "Confirmed risk if not deduplicated/grouped before splitting",
            "detail": (
                f"Detected {excl_idx_dups} confirmed extra duplicate rows (excluding `Unnamed: 0`) "
                f"and {core_dups} additional potential duplicate rows sharing core vehicle "
                "attributes. Random splitting without deduplication/grouping would leak identical "
                "vehicles across train and test sets."
            ),
        },
        {
            "category": "Target-Derived Features",
            "status": "No confirmed target-derived feature columns detected",
            "detail": (
                "None of the 15 vehicle/listing feature columns is mathematically derived from "
                "`Price`. Any target encoding or scaling in later tasks must be fit strictly "
                "inside training folds."
            ),
        },
        {
            "category": "Leasing Status (`Leasing`)",
            "status": "Potential risk — not confirmed without domain/data evidence",
            "detail": (
                "`Leasing` ('No Leasing' vs 'Ongoing Lease') reflects the seller's financing "
                "status on the vehicle rather than a direct calculation from `Price`. However, "
                "if ongoing-lease listings quote down-payment/hand-price instead of full vehicle "
                "price, it could distort the target distribution and must be verified in Task 04."
            ),
        },
        {
            "category": "Prediction-Time Feature Availability (`Date`)",
            "status": "Potential deployment mismatch — handle explicitly",
            "detail": (
                "`Date` reflects historical listing posting dates "
                f"({temporal.get('earliest_valid_date')} to {temporal.get('latest_valid_date')}). "
                "Raw listing date should not be used directly as an uncalibrated user input for "
                "future predictions unless modeled carefully or excluded from user-facing inputs."
            ),
        },
        {
            "category": "Temporal Leakage",
            "status": "Potential risk — evaluate chronological split",
            "detail": (
                "Random splits mix earlier and later listing dates across train and test sets. "
                "If Sri Lankan vehicle listing prices shifted over the collection window, a "
                "chronological holdout should be evaluated alongside grouped cross-validation."
            ),
        },
    ]

    feature_table = [
        ("Unnamed: 0", "Exclude", "Exported row index artifact; potential ordering leakage."),
        ("Brand", "Include", "Core vehicle attribute available at prediction time."),
        ("Model", "Include", "Core vehicle attribute; consider pairing/normalizing with Brand."),
        ("YOM", "Include", "Core age-related attribute; audit/handle any invalid years."),
        ("Engine (cc)", "Include", "Core technical specification; interpret 0 cc carefully for EVs."),
        ("Gear", "Include", "Core transmission attribute available at prediction time."),
        ("Fuel Type", "Include", "Core powertrain attribute available at prediction time."),
        ("Millage(KM)", "Exclude (Redundant / Collinear)", "Deterministic function of YOM ((2025 - YOM) * 11,000; r = -1.0) across all rows; adds no independent signal and causes exact multicollinearity in Linear Regression."),
        ("Town", "Include (Review rare)", "Location signal; rare towns may need grouping."),
        ("Date", "Exclude from UI / Use for Split & Audit", "Historical posting date; use for temporal validation/age calculation rather than raw future prediction input."),
        ("Leasing", "Review before Inclusion", "Verify in Task 04 whether 'Ongoing Lease' listings report full vehicle price or hand/down-payment price."),
        ("Condition", "Use for Scope Filter", "If Task 04 filters to 'USED' only, column becomes constant and is dropped from features."),
        ("AIR CONDITION", "Include", "Binary equipment feature available at prediction time."),
        ("POWER STEERING", "Include", "Binary equipment feature available at prediction time."),
        ("POWER MIRROR", "Include", "Binary equipment feature available at prediction time."),
        ("POWER WINDOW", "Include", "Binary equipment feature available at prediction time."),
        ("Price", "Target Variable", "Supervised regression target (listing price; unit unverified)."),
    ]

    return {
        "risks": risks,
        "proposed_feature_table": [
            {"column": c, "decision": d, "reason": r} for c, d, r in feature_table
        ],
    }


def build_cleaning_plan(
    structure: dict[str, Any],
    missing_invalid: dict[str, Any],
    duplicates: dict[str, Any],
    target_price: dict[str, Any],
    condition_scope: dict[str, Any],
    temporal: dict[str, Any],
    features: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build a factual Task 04 preprocessing recommendation plan from audit metrics."""
    plan: list[dict[str, Any]] = []

    if structure["potential_index_artifacts"]:
        plan.append(
            {
                "issue": "Exported index column (`Unnamed: 0`)",
                "affected_records": structure["rows"],
                "recommended_action": "Drop `Unnamed: 0` before modeling.",
                "justification": "Confirmed exported row index artifact; not a vehicle attribute and poses row-ordering leakage risk.",
                "confirmation_status": "Confirmed",
            }
        )

    dup_excl_idx = duplicates["confirmed_duplicates_excluding_index"]["extra_duplicate_rows"]
    if dup_excl_idx > 0:
        plan.append(
            {
                "issue": "Confirmed duplicate rows (excluding `Unnamed: 0`)",
                "affected_records": dup_excl_idx,
                "recommended_action": "Remove exact duplicate rows (keep first occurrence) before splitting.",
                "justification": "Identical across all 16 non-index columns; retaining them inflates evaluation metrics via train/test leakage.",
                "confirmation_status": "Confirmed",
            }
        )

    dup_core = duplicates["possible_duplicates_core_vehicle_attributes"]["extra_duplicate_rows"]
    if dup_core > dup_excl_idx:
        plan.append(
            {
                "issue": "Possible duplicate / relisted vehicles sharing core attributes",
                "affected_records": dup_core - dup_excl_idx,
                "recommended_action": "Use group-aware splitting (or deduplicate after verifying whether records are relistings vs distinct vehicles).",
                "justification": "Prevents the same vehicle listed on multiple dates or platforms from leaking across train and test folds.",
                "confirmation_status": "Requires further evidence",
            }
        )

    non_used = (
        condition_scope["scope_scenarios"]["all_records_unfiltered"]
        - condition_scope["scope_scenarios"]["used_only"]
        if condition_scope.get("available")
        else 0
    )
    if non_used > 0:
        plan.append(
            {
                "issue": "Non-used vehicle records in `Condition` (e.g., `NEW`)",
                "affected_records": non_used,
                "recommended_action": "Filter dataset to `Condition == 'USED'` (and drop constant `Condition` column) to match project scope.",
                "justification": "Project objective is Sri Lankan *used* vehicle price prediction; new vehicles follow a distinct pricing distribution.",
                "confirmation_status": "Confirmed (pending final scope sign-off)",
            }
        )

    if missing_invalid["total_null_cells"] > 0:
        plan.append(
            {
                "issue": "Missing (null) values across columns",
                "affected_records": missing_invalid["total_null_cells"],
                "recommended_action": "Impute inside training pipelines (or drop rows if target is missing) after inspecting missingness patterns.",
                "justification": "Prevents pipeline failures and avoids data leakage from global imputation.",
                "confirmation_status": "Confirmed",
            }
        )

    # Whitespace / casing inconsistencies across categorical columns
    ws_or_case_cols = [
        col
        for col, info in features["categorical"].items()
        if info["leading_or_trailing_whitespace_count"] > 0
        or info["case_or_whitespace_collision_count"] > 0
    ]
    if ws_or_case_cols:
        affected_ws = sum(
            features["categorical"][c]["leading_or_trailing_whitespace_count"]
            for c in ws_or_case_cols
        )
        plan.append(
            {
                "issue": f"Whitespace or capitalization inconsistencies in categorical columns ({', '.join(ws_or_case_cols)})",
                "affected_records": affected_ws if affected_ws > 0 else "Multiple categories",
                "recommended_action": "Trim whitespace and standardize casing consistently across train/test pipelines.",
                "justification": "Merges duplicate category spellings (e.g., 'Model X' vs 'model x') to reduce noise and cardinality.",
                "confirmation_status": "Confirmed",
            }
        )

    yom_gt = temporal.get("yom_vs_listing_year", {}).get("yom_greater_than_listing_year_count", 0)
    if yom_gt > 0:
        plan.append(
            {
                "issue": "`YOM` greater than listing year",
                "affected_records": yom_gt,
                "recommended_action": "Inspect and either correct or exclude rows where manufacture year exceeds posting year.",
                "justification": "A vehicle cannot normally be manufactured after the date it was listed (unless pre-order `NEW` vehicle).",
                "confirmation_status": "Requires further evidence",
            }
        )

    eng_checks = missing_invalid["suspicious_domain_checks"].get("engine_cc", {})
    non_ev_zero_eng = eng_checks.get("zero_count_non_electric", 0)
    if non_ev_zero_eng > 0 or eng_checks.get("above_8000_count", 0) > 0:
        plan.append(
            {
                "issue": "Suspicious `Engine (cc)` values (non-EV 0 cc or > 8,000 cc)",
                "affected_records": non_ev_zero_eng + eng_checks.get("above_8000_count", 0),
                "recommended_action": "Inspect records; treat confirmed impossible values as missing for imputation while preserving valid Electric vehicle entries.",
                "justification": "Internal combustion cars cannot have 0 cc displacement, whereas EVs legitimately lack engine displacement.",
                "confirmation_status": "Requires further evidence",
            }
        )

    mil_checks = missing_invalid["suspicious_domain_checks"].get("mileage_km", {})
    suspicious_mil = (
        mil_checks.get("negative_count", 0)
        + mil_checks.get("zero_count_used", 0)
        + mil_checks.get("above_1000000_count", 0)
    )
    if suspicious_mil > 0:
        plan.append(
            {
                "issue": "Suspicious `Millage(KM)` values (negative, 0 km for USED, or > 1,000,000 km)",
                "affected_records": suspicious_mil,
                "recommended_action": "Review suspicious mileage records; convert confirmed entry errors to NaN for pipeline imputation without blindly deleting legitimate high-mileage vehicles.",
                "justification": "Separates data-entry errors from valid high-mileage listings.",
                "confirmation_status": "Requires further evidence",
            }
        )

    collin = features.get("yom_mileage_collinearity", {})
    if collin.get("is_exact_deterministic_formula"):
        plan.append(
            {
                "issue": "Exact collinearity / synthetic derivation of `Millage(KM)` from `YOM`",
                "affected_records": collin["valid_pair_count"],
                "recommended_action": "Drop `Millage(KM)` before modeling (especially for Linear Regression) and document as a dataset limitation.",
                "justification": "Every record satisfies `Millage(KM) = (2025 - YOM) * 11,000` (Pearson r = -1.0), proving mileage is not an independent odometer measurement and causes exact multicollinearity.",
                "confirmation_status": "Confirmed",
            }
        )

    if target_price.get("available"):
        plan.append(
            {
                "issue": "Unverified `Price` unit and extreme values",
                "affected_records": target_price["non_null_count"],
                "recommended_action": "Keep `Price` in its original numeric scale until unit is confirmed; inspect extreme low/high values rather than blindly dropping all IQR outliers.",
                "justification": "Avoids introducing unverified currency assumptions and preserves legitimate luxury vehicles in the Sri Lankan market.",
                "confirmation_status": "Requires further evidence",
            }
        )

    leasing_counts = features.get("leasing_feature", {}).get("value_counts", {})
    ongoing_lease = leasing_counts.get("Ongoing Lease", 0)
    if ongoing_lease > 0:
        plan.append(
            {
                "issue": "`Ongoing Lease` listings in `Leasing` column",
                "affected_records": ongoing_lease,
                "recommended_action": "Compare `Price` distributions of `Ongoing Lease` vs `No Leasing` in Task 04 to verify whether leased listings quote hand/down-payment prices.",
                "justification": "If `Ongoing Lease` quotes partial down-payments rather than full vehicle prices, mixing them with full prices would corrupt regression targets.",
                "confirmation_status": "Requires further evidence",
            }
        )

    return plan


def run_audit(
    raw_data_path: Path = DEFAULT_RAW_DATA_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    """Run the full read-only dataset quality audit and return structured results."""
    if not raw_data_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_data_path}")

    actual_sha256 = compute_sha256(raw_data_path)
    file_size_bytes = raw_data_path.stat().st_size

    expected_sha256: str | None = None
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_sha256 = meta.get("sha256_checksum")

    df = pd.read_csv(raw_data_path)

    structure = audit_structure(df)
    missing_invalid = audit_missing_and_invalid(df)
    duplicates = audit_duplicates(df)
    target_price = audit_target_price(df)
    condition_scope = audit_condition_scope(df)
    temporal = audit_temporal(df)
    features = audit_features(df)
    leakage = assess_leakage(duplicates, temporal)
    cleaning_plan = build_cleaning_plan(
        structure=structure,
        missing_invalid=missing_invalid,
        duplicates=duplicates,
        target_price=target_price,
        condition_scope=condition_scope,
        temporal=temporal,
        features=features,
    )

    return {
        "integrity": {
            "raw_data_path": str(raw_data_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if raw_data_path.is_relative_to(PROJECT_ROOT)
            else str(raw_data_path),
            "file_size_bytes": file_size_bytes,
            "expected_sha256": expected_sha256,
            "actual_sha256": actual_sha256,
            "checksum_matches_task02": (
                expected_sha256 is not None and actual_sha256 == expected_sha256.upper()
            ),
        },
        "structure": structure,
        "missing_and_invalid": missing_invalid,
        "duplicates": duplicates,
        "target_price": target_price,
        "condition_scope": condition_scope,
        "temporal": temporal,
        "features": features,
        "leakage_assessment": leakage,
        "task04_cleaning_plan": cleaning_plan,
    }


def render_markdown_report(metrics: dict[str, Any]) -> str:
    """Render a concise, factual Markdown audit report from structured metrics."""
    integ = metrics["integrity"]
    struct = metrics["structure"]
    miss = metrics["missing_and_invalid"]
    dups = metrics["duplicates"]
    price = metrics["target_price"]
    cond = metrics["condition_scope"]
    temp = metrics["temporal"]
    feats = metrics["features"]
    leak = metrics["leakage_assessment"]
    plan = metrics["task04_cleaning_plan"]

    lines: list[str] = [
        "# Dataset Quality Audit Report — Task 03",
        "",
        "**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  ",
        "**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  ",
        "**Dataset:** `data/raw/car_price_dataset.csv` (read-only audit; unmodified)",
        "",
        "---",
        "",
        "## 1. Data Integrity Verification",
        "",
        f"- **File Path:** `{integ['raw_data_path']}`",
        f"- **File Size:** `{integ['file_size_bytes']:,}` bytes",
        f"- **Expected SHA-256 (Task 02):** `{integ['expected_sha256']}`",
        f"- **Actual SHA-256:** `{integ['actual_sha256']}`",
        f"- **Checksum Match:** `{integ['checksum_matches_task02']}`",
        "",
        "---",
        "",
        "## 2. Dataset Structure Audit",
        "",
        f"- **Dimensions:** `{struct['rows']:,}` rows × `{struct['columns']}` columns",
        f"- **Numeric Columns ({len(struct['numeric_columns'])}):** {', '.join(f'`{c}`' for c in struct['numeric_columns'])}",
        f"- **Categorical / Text Columns ({len(struct['categorical_or_text_columns'])}):** {', '.join(f'`{c}`' for c in struct['categorical_or_text_columns'])}",
        f"- **Unexpected Columns:** {', '.join(struct['unexpected_columns']) if struct['unexpected_columns'] else 'None'}",
        "",
        "| Column | Inferred Dtype | Expected Type | Non-Null | Unique |",
        "|---|---|---|---:|---:|",
    ]

    for c in struct["column_details"]:
        lines.append(
            f"| `{c['name']}` | `{c['inferred_dtype']}` | {c['expected_type']} | "
            f"{c['non_null_count']:,} | {c['unique_count']:,} |"
        )

    lines.extend(["", "### Potential Index Artifacts", ""])
    if struct["potential_index_artifacts"]:
        for art in struct["potential_index_artifacts"]:
            lines.append(
                f"- `{art['column']}` (`{art['dtype']}`): unique={art['unique_count']:,}, "
                f"min={art['min']}, max={art['max']}, "
                f"exact `0..N-1` sequence=`{art['is_exact_zero_based_sequence']}`."
            )
    else:
        lines.append("- None detected.")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Missing and Invalid Data Audit",
            "",
            f"- **Total Null Cells:** `{miss['total_null_cells']:,}`",
            f"- **Total Empty / Whitespace-Only Cells:** `{miss['total_empty_or_whitespace_cells']:,}`",
            f"- **Total Placeholder Cells** (`unknown`, `N/A`, `null`, `none`, `-`, etc.): `{miss['total_placeholder_cells']:,}`",
            "",
            "| Column | Nulls | Null % | Empty / Whitespace | Placeholders |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for col, info in miss["per_column"].items():
        lines.append(
            f"| `{col}` | {info['null_count']:,} | {info['null_pct']:.2f}% | "
            f"{info['empty_or_whitespace_count']:,} | {info['placeholder_count']:,} |"
        )

    lines.extend(["", "### Zero, Negative, and Domain-Specific Suspicious Values", ""])
    lines.append("| Numeric Column | Invalid Strings | Zero Count | Negative Count |")
    lines.append("|---|---:|---:|---:|")
    for col, zn in miss["zero_and_negative_counts"].items():
        inv_s = miss["numeric_invalid_string_counts"].get(col, 0)
        lines.append(f"| `{col}` | {inv_s:,} | {zn['zero_count']:,} | {zn['negative_count']:,} |")

    susp = miss["suspicious_domain_checks"]
    if "yom" in susp:
        y = susp["yom"]
        lines.append(
            f"\n- **`YOM`:** min=`{y['min']}`, max=`{y['max']}`, `< 1950`: `{y['below_1950_count']}`, "
            f"`< 1980`: `{y['below_1980_count']}`, `> 2025`: `{y['above_2025_count']}`, `> 2026`: `{y['above_2026_count']}`."
        )
    if "engine_cc" in susp:
        e = susp["engine_cc"]
        lines.append(
            f"- **`Engine (cc)`:** min=`{e['min']}`, max=`{e['max']}`, "
            f"`== 0` total=`{e['zero_count_total']}` (Electric=`{e['zero_count_electric']}`, "
            f"non-Electric=`{e['zero_count_non_electric']}`), `0 < cc < 100`: `{e['below_100_non_zero_count']}`, "
            f"`> 6,000`: `{e['above_6000_count']}`, `> 8,000`: `{e['above_8000_count']}`."
        )
    if "mileage_km" in susp:
        m = susp["mileage_km"]
        lines.append(
            f"- **`Millage(KM)`:** min=`{m['min']}`, max=`{m['max']}`, negative=`{m['negative_count']}`, "
            f"`== 0` total=`{m['zero_count_total']}` (`USED`=`{m['zero_count_used']}`, `NEW`=`{m['zero_count_new']}`), "
            f"`0 < km < 100` for `USED`: `{m['below_100_used_count']}`, "
            f"`> 500,000`: `{m['above_500000_count']}`, `> 1,000,000`: `{m['above_1000000_count']}`."
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Duplicate Analysis",
            "",
            "| Duplicate Definition | Classification | Extra Duplicate Rows | Total Rows in Groups | Duplicate Groups |",
            "|---|---|---:|---:|---:|",
            f"| Exact full row (all 17 columns) | Confirmed | {dups['exact_full_row_duplicates']['extra_duplicate_rows']:,} | {dups['exact_full_row_duplicates']['total_rows_in_duplicate_groups']:,} | {dups['exact_full_row_duplicates']['duplicate_group_count']:,} |",
            f"| Excluding `Unnamed: 0` (16 columns) | Confirmed duplicate | {dups['confirmed_duplicates_excluding_index']['extra_duplicate_rows']:,} | {dups['confirmed_duplicates_excluding_index']['total_rows_in_duplicate_groups']:,} | {dups['confirmed_duplicates_excluding_index']['duplicate_group_count']:,} |",
            f"| Excluding `Unnamed: 0` & `Date` (same vehicle + price) | Possible relisting / cross-platform duplicate | {dups['possible_duplicates_excluding_index_and_date']['extra_duplicate_rows']:,} | {dups['possible_duplicates_excluding_index_and_date']['total_rows_in_duplicate_groups']:,} | {dups['possible_duplicates_excluding_index_and_date']['duplicate_group_count']:,} |",
            f"| Core vehicle attributes only (excluding index, Date, Price) | Possible relisting / price-updated duplicate | {dups['possible_duplicates_core_vehicle_attributes']['extra_duplicate_rows']:,} | {dups['possible_duplicates_core_vehicle_attributes']['total_rows_in_duplicate_groups']:,} | {dups['possible_duplicates_core_vehicle_attributes']['duplicate_group_count']:,} |",
            "",
            "---",
            "",
            "## 5. Target Variable (`Price`) Audit",
            "",
            f"- **Dtype:** `{price['dtype']}` | **Missing:** `{price['missing_count']}` | **Invalid Non-Numeric:** `{price['invalid_non_numeric_count']}`",
            f"- **Min / Max:** `{price['min']}` / `{price['max']}`",
            f"- **Mean / Median / Std:** `{price['mean']}` / `{price['median']}` / `{price['std']}` (Skewness: `{price['skewness']}`)",
            f"- **Quartiles & IQR:** Q1=`{price['percentiles']['p25']}`, Q3=`{price['percentiles']['p75']}`, IQR=`{price['iqr']}`",
            f"- **IQR Fences:** Lower=`{price['iqr_lower_fence']}` (`{price['below_iqr_fence_count']}` below), Upper=`{price['iqr_upper_fence']}` (`{price['above_iqr_fence_count']}` above)",
            f"- **Percentiles:** P1=`{price['percentiles']['p1']}`, P5=`{price['percentiles']['p5']}`, P10=`{price['percentiles']['p10']}`, P50=`{price['percentiles']['p50']}`, P90=`{price['percentiles']['p90']}`, P95=`{price['percentiles']['p95']}`, P99=`{price['percentiles']['p99']}`",
            f"- **Zero / Negative Prices:** zero=`{price['zero_count']}`, negative=`{price['negative_count']}`",
            f"- **Extreme Threshold Counts:** `< 1`: `{price['extreme_low_below_1_count']}`, `< 5`: `{price['extreme_low_below_5_count']}`, `> 300`: `{price['extreme_high_above_300_count']}`, `> 500`: `{price['extreme_high_above_500_count']}`, `> 1000`: `{price['extreme_high_above_1000_count']}`",
            "",
            "### Price Unit Verification Status",
            "",
            f"- **Status:** `{price['price_unit_verification']['status']}` (Currency conversion performed: `{price['price_unit_verification']['currency_conversion_performed']}`)",
            f"- **Observation:** {price['price_unit_verification']['supporting_observation']}",
            f"- **Required Confirmation:** {price['price_unit_verification']['required_confirmation']}",
            "",
            "---",
            "",
            "## 6. Vehicle Condition and Scope Audit",
            "",
            "| Raw `Condition` Value | Count |",
            "|---|---:|",
        ]
    )

    for k, v in cond["raw_value_counts"].items():
        lines.append(f"| `{k}` | {v:,} |")

    sc = cond["scope_scenarios"]
    lines.extend(
        [
            "",
            f"- **Leading/Trailing Whitespace Count:** `{cond['leading_or_trailing_whitespace_count']}`",
            f"- **Capitalization Inconsistency Detected:** `{cond['capitalization_inconsistency_detected']}`",
            f"- **Scope Scenarios:** All records=`{sc['all_records_unfiltered']:,}`, `USED` only=`{sc['used_only']:,}`, `USED` + `RECONDITIONED`=`{sc['used_and_reconditioned']:,}`, Excluding `NEW`/`BRAND NEW`=`{sc['excluding_new_and_brand_new']:,}`.",
            f"- **Recommendation for Task 04:** {cond['recommendation']}",
            "",
            "---",
            "",
            "## 7. Temporal Data Audit (`Date`)",
            "",
            f"- **Observed Formats:** {temp['format_pattern_counts']}",
            f"- **Valid Parsed Dates:** `{temp['valid_parsed_count']:,}` | **Missing:** `{temp['missing_count']}` | **Invalid:** `{temp['invalid_unparseable_count']}` | **Ambiguous:** `{temp['ambiguous_format_count']}`",
            f"- **Date Range:** `{temp['earliest_valid_date']}` to `{temp['latest_valid_date']}` (`{temp['date_span_days']}` days)",
            f"- **`YOM` vs Listing Year:** `YOM > listing_year`: `{temp['yom_vs_listing_year'].get('yom_greater_than_listing_year_count', 0)}`, `YOM == listing_year`: `{temp['yom_vs_listing_year'].get('yom_equal_to_listing_year_count', 0)}`, `YOM < listing_year`: `{temp['yom_vs_listing_year'].get('yom_less_than_listing_year_count', 0)}`",
            "",
            "| Year-Month | Listing Count |",
            "|---|---:|",
        ]
    )

    for ym, cnt in temp["year_month_distribution"].items():
        lines.append(f"| `{ym}` | {cnt:,} |")

    lines.extend(
        [
            "",
            f"- **Split Recommendation:** {temp['split_recommendation']}",
            "",
            "---",
            "",
            "## 8. Categorical and Numeric Feature Audit",
            "",
            "### Categorical Summary",
            "",
            "| Column | Unique | Rare (<10) | Rare (<1%) | Whitespace Issues | Case/WS Collisions |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for col, info in feats["categorical"].items():
        lines.append(
            f"| `{col}` | {info['unique_count']:,} | {info['rare_categories_lt_10_count']:,} | "
            f"{info['rare_categories_lt_1pct_count']:,} | {info['leading_or_trailing_whitespace_count']:,} | "
            f"{info['case_or_whitespace_collision_count']:,} |"
        )

    bm = feats["brand_model_relationship"]
    lines.extend(
        [
            "",
            f"- **Brand–Model Relationship:** `{bm.get('unique_brands')}` unique brands, `{bm.get('unique_models')}` unique models, `{bm.get('unique_brand_model_pairs')}` unique `(Brand, Model)` pairs, `{bm.get('models_associated_with_multiple_brands_count')}` model names shared across multiple brands.",
            f"- **`Leasing` Encoding:** `{feats['leasing_feature'].get('value_counts')}` — {feats['leasing_feature'].get('encoding_note')}",
            "",
            "### Binary Equipment Features",
            "",
            "| Feature | Value Counts |",
            "|---|---|",
        ]
    )

    for col, vc in feats["binary_equipment_features"].items():
        lines.append(f"| `{col}` | `{vc}` |")

    lines.extend(
        [
            "",
            "### Numerical Feature Summary (IQR Bounds)",
            "",
            "| Feature | Mean | Std | Min | Q1 | Median | Q3 | Max | Below IQR | Above IQR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for col, ninfo in feats["numerical"].items():
        lines.append(
            f"| `{col}` | {ninfo['mean']} | {ninfo['std']} | {ninfo['min']} | {ninfo['q1']} | "
            f"{ninfo['median']} | {ninfo['q3']} | {ninfo['max']} | "
            f"{ninfo['below_iqr_fence_count']:,} | {ninfo['above_iqr_fence_count']:,} |"
        )

    lines.extend(
        [
            "",
            "> **Outlier Note:** Statistical IQR outliers (such as high-priced luxury vehicles or older collector cars) are **not** automatically data errors and must not be blindly deleted.",
        ]
    )

    collin = feats.get("yom_mileage_collinearity", {})
    if collin:
        lines.extend(
            [
                "",
                f"- **Critical Numeric Collinearity Check (`YOM` vs `Millage(KM)`):** Pearson `r = {collin.get('pearson_correlation')}`; `{collin.get('exact_linear_formula_match_count'):,}` / `{collin.get('valid_pair_count'):,}` rows exactly satisfy `{collin.get('formula_observed')}` (`is_exact_deterministic_formula = {collin.get('is_exact_deterministic_formula')}`).",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 9. Data Leakage Assessment",
            "",
        ]
    )

    for risk in leak["risks"]:
        lines.append(f"- **{risk['category']}** (*{risk['status']}*): {risk['detail']}")

    lines.extend(
        [
            "",
            "### Proposed Feature Inclusion / Exclusion Table",
            "",
            "| Column | Proposed Decision | Reason |",
            "|---|---|---|",
        ]
    )

    for row in leak["proposed_feature_table"]:
        lines.append(f"| `{row['column']}` | {row['decision']} | {row['reason']} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 10. Proposed Task 04 Cleaning Plan",
            "",
            "| Identified Issue | Affected Records | Recommended Action | Justification | Status |",
            "|---|---:|---|---|---|",
        ]
    )

    for item in plan:
        aff = (
            f"{item['affected_records']:,}"
            if isinstance(item["affected_records"], int)
            else str(item["affected_records"])
        )
        lines.append(
            f"| {item['issue']} | {aff} | {item['recommended_action']} | "
            f"{item['justification']} | {item['confirmation_status']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Execute the Task 03 audit and write JSON and Markdown reports."""
    metrics = run_audit(
        raw_data_path=DEFAULT_RAW_DATA_PATH,
        metadata_path=DEFAULT_METADATA_PATH,
    )

    DEFAULT_JSON_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_JSON_REPORT_PATH.write_text(
        json.dumps(metrics, indent=2, default=_to_builtin) + "\n",
        encoding="utf-8",
    )

    md_report = render_markdown_report(metrics)
    DEFAULT_MD_REPORT_PATH.write_text(md_report, encoding="utf-8")

    print(f"Audit complete: {metrics['structure']['rows']} rows x {metrics['structure']['columns']} cols")
    print(f"Checksum match: {metrics['integrity']['checksum_matches_task02']}")
    print(f"JSON report written to: {DEFAULT_JSON_REPORT_PATH}")
    print(f"Markdown report written to: {DEFAULT_MD_REPORT_PATH}")


if __name__ == "__main__":
    main()
