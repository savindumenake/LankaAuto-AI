"""Leakage-Aware Group-Based & Secondary Chronological Data Splitting (Task 06).

Run from the project root:
    python -m src.data_split

This module reads ``data/processed/vehicles_cleaned.csv`` without modifying it,
validates its SHA-256 checksum and schema, writes ``models/feature_schema.json``,
creates deterministic group-aware train/validation/test splits (70/15/15 target
using ``GroupShuffleSplit(random_state=42)``) and a secondary chronological
80/20 evaluation protocol with group purging, saves local-only split CSVs under
``data/processed/``, and writes factual reports to:
    - reports/data_split_metrics.json
    - reports/data_split_report.md
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.feature_engineering import (
    DEFAULT_FEATURE_SCHEMA_PATH,
    EXPECTED_CLEANED_COLUMNS,
    GROUP_KEY_COLUMNS,
    PREDICTION_FEATURES,
    TARGET_COLUMN,
    generate_vehicle_group_ids,
    save_feature_schema,
    validate_cleaned_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "vehicles_cleaned.csv"
DEFAULT_PREPROC_METRICS_PATH = PROJECT_ROOT / "reports" / "preprocessing_metrics.json"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_JSON_REPORT_PATH = PROJECT_ROOT / "reports" / "data_split_metrics.json"
DEFAULT_MD_REPORT_PATH = PROJECT_ROOT / "reports" / "data_split_report.md"

RANDOM_SEED = 42


def compute_sha256(file_path: Path) -> str:
    """Compute the uppercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().upper()


def _round(value: float | None, digits: int = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _to_builtin(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if np.isnan(val) or np.isinf(val) else val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def create_group_aware_splits(
    df: pd.DataFrame,
    group_ids: pd.Series,
    random_state: int = RANDOM_SEED,
) -> dict[str, np.ndarray]:
    """Split row indices into train (~70%), validation (~15%), and test (~15%) by group."""
    if len(df) != len(group_ids):
        raise ValueError("DataFrame and group_ids must have identical length.")

    all_idx = np.arange(len(df))
    groups = group_ids.to_numpy()

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
    train_pos, temp_pos = next(gss_outer.split(all_idx, groups=groups))

    temp_groups = groups[temp_pos]
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    val_rel, test_rel = next(gss_inner.split(temp_pos, groups=temp_groups))

    val_pos = temp_pos[val_rel]
    test_pos = temp_pos[test_rel]

    # Sort indices within each partition for deterministic row ordering
    splits = {
        "train": np.sort(train_pos),
        "validation": np.sort(val_pos),
        "test": np.sort(test_pos),
    }

    _verify_primary_splits(df, group_ids, splits)
    return splits


def _verify_primary_splits(
    df: pd.DataFrame,
    group_ids: pd.Series,
    splits: dict[str, np.ndarray],
) -> None:
    """Assert zero row overlap, zero group overlap, and complete record accounting."""
    train_idx, val_idx, test_idx = splits["train"], splits["validation"], splits["test"]

    set_tr, set_va, set_te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    if (set_tr & set_va) or (set_tr & set_te) or (set_va & set_te):
        raise RuntimeError("Row overlap detected between primary split partitions!")

    union = set_tr | set_va | set_te
    if union != set(range(len(df))):
        raise RuntimeError("Primary splits do not account for every row exactly once!")

    g_tr = set(group_ids.iloc[train_idx].tolist())
    g_va = set(group_ids.iloc[val_idx].tolist())
    g_te = set(group_ids.iloc[test_idx].tolist())
    if (g_tr & g_va) or (g_tr & g_te) or (g_va & g_te):
        raise RuntimeError("Vehicle group overlap detected between primary split partitions!")


def create_chronological_split(
    df: pd.DataFrame,
    group_ids: pd.Series,
    target_train_ratio: float = 0.80,
) -> dict[str, Any]:
    """Create a secondary ~80/20 temporal split with strict date ordering and group purge.

    Selects the earliest listing_date cutoff where cumulative rows strictly before
    the cutoff reach at least ``target_train_ratio``, ensuring every training date
    strictly precedes every test date. Any training row whose vehicle group also
    appears in the chronological test set is purged from chronological training.
    """
    dates = df["listing_date"].astype(str)
    date_counts = dates.value_counts().sort_index()
    cum_share = date_counts.cumsum() / len(df)

    # First date where cumulative share strictly before that date >= target_train_ratio
    prev_cum = cum_share.shift(1, fill_value=0.0)
    candidates = prev_cum[prev_cum >= target_train_ratio]
    if not candidates.empty:
        cutoff_date = str(candidates.index[0])
    else:
        # Fallback for tiny fixtures: use the last unique date as test
        cutoff_date = str(date_counts.index[-1])

    raw_train_mask = dates < cutoff_date
    test_mask = dates >= cutoff_date

    test_groups = set(group_ids.loc[test_mask].tolist())
    overlap_mask = raw_train_mask & group_ids.isin(test_groups)
    purged_train_mask = raw_train_mask & (~overlap_mask)

    train_idx = np.where(purged_train_mask.to_numpy())[0]
    test_idx = np.where(test_mask.to_numpy())[0]
    purged_idx = np.where(overlap_mask.to_numpy())[0]

    # Integrity checks
    if set(train_idx.tolist()) & set(test_idx.tolist()):
        raise RuntimeError("Row overlap in chronological split!")
    if set(group_ids.iloc[train_idx].tolist()) & set(group_ids.iloc[test_idx].tolist()):
        raise RuntimeError("Group overlap remaining in chronological split after purge!")
    if len(train_idx) > 0 and len(test_idx) > 0:
        if str(dates.iloc[train_idx].max()) >= str(dates.iloc[test_idx].min()):
            raise RuntimeError("Chronological training dates do not strictly precede test dates!")

    return {
        "cutoff_date": cutoff_date,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "purged_idx": purged_idx,
        "raw_train_rows_before_purge": int(raw_train_mask.sum()),
        "purged_rows": int(len(purged_idx)),
        "purged_unique_groups": int(group_ids.iloc[purged_idx].nunique()) if len(purged_idx) else 0,
        "final_train_rows": int(len(train_idx)),
        "final_test_rows": int(len(test_idx)),
        "train_date_min": str(dates.iloc[train_idx].min()) if len(train_idx) else None,
        "train_date_max": str(dates.iloc[train_idx].max()) if len(train_idx) else None,
        "test_date_min": str(dates.iloc[test_idx].min()) if len(test_idx) else None,
        "test_date_max": str(dates.iloc[test_idx].max()) if len(test_idx) else None,
        "train_unique_groups": int(group_ids.iloc[train_idx].nunique()) if len(train_idx) else 0,
        "test_unique_groups": int(group_ids.iloc[test_idx].nunique()) if len(test_idx) else 0,
    }


def _partition_summary(
    df: pd.DataFrame,
    group_ids: pd.Series,
    indices: np.ndarray,
    total_rows: int,
) -> dict[str, Any]:
    part = df.iloc[indices]
    part_groups = group_ids.iloc[indices]
    return {
        "rows": int(len(part)),
        "row_share_pct": round((len(part) / total_rows) * 100, 2) if total_rows else 0.0,
        "unique_groups": int(part_groups.nunique()),
        "listing_date_min": str(part["listing_date"].min()),
        "listing_date_max": str(part["listing_date"].max()),
        "price_min": _round(part[TARGET_COLUMN].min()),
        "price_median": _round(part[TARGET_COLUMN].median()),
        "price_mean": _round(part[TARGET_COLUMN].mean()),
        "price_max": _round(part[TARGET_COLUMN].max()),
    }


def compute_feature_coverage(
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute aggregate training-set coverage and unseen category counts in val/test."""
    work = df[["brand", "model", "fuel_type", "transmission", "town"]].copy()
    work["brand_model"] = work["brand"].astype(str) + " | " + work["model"].astype(str)

    train_df = work.iloc[splits["train"]]
    val_df = work.iloc[splits["validation"]]
    test_df = work.iloc[splits["test"]]

    coverage: dict[str, Any] = {}
    for col in ("brand", "brand_model", "fuel_type", "transmission", "town"):
        full_set = set(work[col].unique().tolist())
        train_set = set(train_df[col].unique().tolist())
        val_set = set(val_df[col].unique().tolist())
        test_set = set(test_df[col].unique().tolist())

        unseen_val = val_set - train_set
        unseen_test = test_set - train_set
        val_unseen_rows = int(val_df[col].isin(unseen_val).sum())
        test_unseen_rows = int(test_df[col].isin(unseen_test).sum())

        coverage[col] = {
            "total_unique": len(full_set),
            "train_unique": len(train_set),
            "train_coverage_pct": round((len(train_set) / len(full_set)) * 100, 2)
            if full_set
            else 0.0,
            "val_unseen_category_count": len(unseen_val),
            "val_unseen_row_count": val_unseen_rows,
            "val_unseen_row_pct": round((val_unseen_rows / len(val_df)) * 100, 2)
            if len(val_df)
            else 0.0,
            "test_unseen_category_count": len(unseen_test),
            "test_unseen_row_count": test_unseen_rows,
            "test_unseen_row_pct": round((test_unseen_rows / len(test_df)) * 100, 2)
            if len(test_df)
            else 0.0,
        }

    return coverage


def render_split_report(metrics: dict[str, Any]) -> str:
    """Render a factual Markdown report for Task 06 feature engineering and splitting."""
    integ = metrics["integrity"]
    grp = metrics["grouping"]
    prim = metrics["primary_group_splits"]
    ver = metrics["overlap_and_accounting_verification"]
    chrono = metrics["secondary_chronological_protocol"]
    cov = metrics["feature_coverage"]

    lines: list[str] = [
        "# Feature Engineering & Leakage-Aware Data Splitting Report — Task 06",
        "",
        "**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  ",
        "**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  ",
        "**Script:** `src/data_split.py` (`python -m src.data_split`)",
        "",
        "---",
        "",
        "## 1. Dataset Integrity & Feature Schema",
        "",
        f"- **Input Cleaned Dataset:** `{integ['cleaned_data_path']}` (`{integ['total_rows']:,}` rows × `{integ['total_columns']}` columns, SHA-256: `{integ['cleaned_sha256']}`, matches Task 04: `{integ['cleaned_checksum_matches_task04']}`)",
        f"- **Feature Schema Artifact:** `{integ['feature_schema_path']}` (`{len(PREDICTION_FEATURES)}` prediction features defined)",
        "- **Prediction Features (11):**",
        "  - **Categorical (5):** `brand`, `model`, `transmission`, `fuel_type`, `town`",
        "  - **Numerical (2):** `manufacture_year`, `engine_cc` (no redundant `vehicle_age`; deterministic `Millage(KM)` remains excluded)",
        "  - **Binary (4):** `air_condition`, `power_steering`, `power_mirror`, `power_window`",
        "- **Target (1):** `price` (original unconverted numeric scale preserved)",
        "- **Metadata (1):** `listing_date` (excluded from model inputs; retained for temporal analysis and chronological evaluation)",
        "",
        "---",
        "",
        "## 2. Deterministic Vehicle Grouping Strategy",
        "",
        f"- **Grouping Key (7 Core Attributes):** {', '.join(f'`{c}`' for c in GROUP_KEY_COLUMNS)}",
        "- **Excluded from Key:** `price` and `listing_date`",
        "- **Hash Method:** Deterministic SHA-256 over canonical JSON serialization (`veh_<16-hex>`)",
        f"- **Group Counts:** `{grp['unique_groups']:,}` unique groups across `{grp['total_rows']:,}` rows (`{grp['multi_row_groups']:,}` multi-row groups containing `{grp['rows_in_multi_row_groups']:,}` rows; max group size `{grp['max_group_size']}`).",
        "- **Interpretation Caveat:** Groups represent *possible relistings or identical-specification vehicles*, not confirmed unique physical vehicles.",
        "",
        "---",
        "",
        "## 3. Primary Group-Aware Splits (`GroupShuffleSplit`, `random_state=42`)",
        "",
        "| Partition | Rows | Share % | Unique Groups | Date Range | Price Min | Price Median | Price Mean | Price Max |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]

    for name in ("train", "validation", "test"):
        p = prim[name]
        lines.append(
            f"| `{name}` | {p['rows']:,} | {p['row_share_pct']:.2f}% | {p['unique_groups']:,} | "
            f"`{p['listing_date_min']}` to `{p['listing_date_max']}` | {p['price_min']} | "
            f"{p['price_median']} | {p['price_mean']} | {p['price_max']} |"
        )

    lines.extend(
        [
            "",
            "### Overlap & Accounting Verification",
            "",
            f"- **Group Overlap (Train/Val/Test):** `{ver['group_overlap_count']}` (verified zero)",
            f"- **Row Overlap (Train/Val/Test):** `{ver['row_overlap_count']}` (verified zero)",
            f"- **Total Accounted Rows:** `{ver['total_accounted_rows']:,}` / `{integ['total_rows']:,}` (`all_rows_accounted = {ver['all_rows_accounted']}`)",
            f"- **Original `price` Scale Preserved:** `{ver['original_price_preserved']}`",
            f"- **Deterministic Reproducibility Verified:** `{ver['deterministic_reproducibility_verified']}`",
            "",
            "---",
            "",
            "## 4. Secondary Chronological Evaluation Protocol (~80/20 Temporal Check)",
            "",
            f"- **Predetermined Cutoff Date (`listing_date >= cutoff` -> test):** `{chrono['cutoff_date']}`",
            f"- **Chronological Train (Before Group Purge):** `{chrono['raw_train_rows_before_purge']:,}` rows (`{chrono['train_date_min']}` to `{chrono['train_date_max']}`)",
            f"- **Purged Overlapping Groups / Rows from Train:** `{chrono['purged_unique_groups']:,}` groups (`{chrono['purged_rows']:,}` rows excluded so no vehicle group overlaps between chronological train and test)",
            f"- **Chronological Train (Final Purged):** `{chrono['final_train_rows']:,}` rows (`{chrono['train_unique_groups']:,}` unique groups)",
            f"- **Chronological Test:** `{chrono['final_test_rows']:,}` rows (`{chrono['test_unique_groups']:,}` unique groups; `{chrono['test_date_min']}` to `{chrono['test_date_max']}`)",
            "- **Protocol Role:** Secondary historical robustness check alongside the primary group-aware 70/15/15 split. No models were trained in Task 06.",
            "",
            "---",
            "",
            "## 5. Training-Set Feature Coverage & Unseen-Category Risks",
            "",
            "| Feature | Total Unique | Train Unique | Train Coverage % | Val Unseen Cats (Rows, %) | Test Unseen Cats (Rows, %) |",
            "|---|---:|---:|---:|---|---|",
        ]
    )

    for col in ("brand", "brand_model", "fuel_type", "transmission", "town"):
        c = cov[col]
        lines.append(
            f"| `{col}` | {c['total_unique']:,} | {c['train_unique']:,} | {c['train_coverage_pct']:.2f}% | "
            f"{c['val_unseen_category_count']:,} ({c['val_unseen_row_count']:,} rows, {c['val_unseen_row_pct']:.2f}%) | "
            f"{c['test_unseen_category_count']:,} ({c['test_unseen_row_count']:,} rows, {c['test_unseen_row_pct']:.2f}%) |"
        )

    lines.extend(
        [
            "",
            "### Future Application Inference Warning Guidance",
            "",
            "- Because rare `brand_model` pairs appear in validation/test without appearing in training, the future Streamlit application should check user selections against the training-set category vocabulary and display an explicit low-confidence warning for unseen or rare (`n < 10`) brand–model or town combinations.",
            "- No split adjustments were made to reduce unseen categories, preserving unbiased evaluation.",
            "",
            "---",
            "",
            "## 6. Training-Time Transformation Policy (For Tasks 07–10)",
            "",
            "- **No transformations were fit in Task 06.**",
            "- **Baseline Model:** `LinearRegression` inside a `scikit-learn` `Pipeline` using `OneHotEncoder(handle_unknown='ignore')` (with optional `Ridge` regression clearly labeled separately if needed).",
            "- **Advanced Model:** `CatBoostRegressor` using native categorical feature handling.",
            "- **Leakage Prevention:** Fit all encoders, scalers, and optional `log1p(price)` target transformations strictly on training data (or inside group-aware CV training folds). Evaluate all models on the original `price` scale and keep `test.csv` untouched until final evaluation.",
            "",
            "---",
            "",
            "## 7. Local-Only Artifacts & Limitations",
            "",
            "- **Local-Only Split Files (Ignored by Git):** `data/processed/train.csv`, `data/processed/validation.csv`, `data/processed/test.csv`, `data/processed/split_manifest.csv`, `data/processed/chrono_train.csv`, `data/processed/chrono_test.csv`.",
            "- **Limitations:** Historical asking prices (`2024-12-03` to `2025-02-05`), unverified `price` unit, no genuine odometer mileage, and unverified upstream redistribution rights.",
            "",
        ]
    )

    return "\n".join(lines)


def run_data_split(
    cleaned_data_path: Path = DEFAULT_CLEANED_DATA_PATH,
    preproc_metrics_path: Path = DEFAULT_PREPROC_METRICS_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    feature_schema_path: Path = DEFAULT_FEATURE_SCHEMA_PATH,
    json_report_path: Path = DEFAULT_JSON_REPORT_PATH,
    md_report_path: Path = DEFAULT_MD_REPORT_PATH,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Execute Task 06 feature schema generation and leakage-aware data splitting."""
    if not cleaned_data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_data_path}")

    actual_sha = compute_sha256(cleaned_data_path)
    expected_sha: str | None = None
    if preproc_metrics_path.exists():
        preproc = json.loads(preproc_metrics_path.read_text(encoding="utf-8"))
        expected_sha = preproc.get("integrity", {}).get("processed_sha256")
    if expected_sha and actual_sha != expected_sha.upper():
        raise ValueError(
            f"Cleaned dataset SHA-256 mismatch! Expected {expected_sha}, got {actual_sha}"
        )

    df = pd.read_csv(cleaned_data_path)
    validate_cleaned_schema(df)

    saved_schema_path = save_feature_schema(feature_schema_path)
    group_ids = generate_vehicle_group_ids(df)

    # Primary group-aware split + determinism check
    splits = create_group_aware_splits(df, group_ids, random_state=random_state)
    splits_repeat = create_group_aware_splits(df, group_ids, random_state=random_state)
    is_deterministic = all(
        np.array_equal(splits[k], splits_repeat[k]) for k in ("train", "validation", "test")
    )
    if not is_deterministic:
        raise RuntimeError("Group-aware split failed determinism verification!")

    # Secondary chronological evaluation protocol
    chrono = create_chronological_split(df, group_ids, target_train_ratio=0.80)

    # Save local-only CSV artifacts under data/processed/
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        df.iloc[splits[name]][EXPECTED_CLEANED_COLUMNS].to_csv(
            processed_dir / f"{name}.csv", index=False
        )

    df.iloc[chrono["train_idx"]][EXPECTED_CLEANED_COLUMNS].to_csv(
        processed_dir / "chrono_train.csv", index=False
    )
    df.iloc[chrono["test_idx"]][EXPECTED_CLEANED_COLUMNS].to_csv(
        processed_dir / "chrono_test.csv", index=False
    )

    # Build reproducible split manifest
    primary_labels = np.empty(len(df), dtype=object)
    for name in ("train", "validation", "test"):
        primary_labels[splits[name]] = name

    chrono_labels = np.full(len(df), "purged_overlap", dtype=object)
    chrono_labels[chrono["train_idx"]] = "chrono_train"
    chrono_labels[chrono["test_idx"]] = "chrono_test"

    manifest = pd.DataFrame(
        {
            "row_id": np.arange(len(df), dtype="int64"),
            "vehicle_group_id": group_ids.to_numpy(),
            "listing_date": df["listing_date"].astype(str).to_numpy(),
            "primary_split": primary_labels,
            "chronological_split": chrono_labels,
        }
    )
    manifest.to_csv(processed_dir / "split_manifest.csv", index=False)

    # Verify original price preservation across union of saved primary splits
    recombined_prices = np.concatenate(
        [df.iloc[splits[k]][TARGET_COLUMN].to_numpy() for k in ("train", "validation", "test")]
    )
    price_preserved = bool(
        np.allclose(np.sort(recombined_prices), np.sort(df[TARGET_COLUMN].to_numpy()))
    )

    group_sizes = group_ids.value_counts()
    multi_groups = group_sizes[group_sizes > 1]

    metrics: dict[str, Any] = {
        "integrity": {
            "cleaned_data_path": str(cleaned_data_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if cleaned_data_path.is_relative_to(PROJECT_ROOT)
            else str(cleaned_data_path),
            "cleaned_sha256_expected": expected_sha,
            "cleaned_sha256": actual_sha,
            "cleaned_checksum_matches_task04": (
                expected_sha is None or actual_sha == expected_sha.upper()
            ),
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "feature_schema_path": str(saved_schema_path.relative_to(PROJECT_ROOT)).replace(
                "\\", "/"
            )
            if saved_schema_path.is_relative_to(PROJECT_ROOT)
            else str(saved_schema_path),
        },
        "grouping": {
            "key_columns": GROUP_KEY_COLUMNS,
            "total_rows": int(len(df)),
            "unique_groups": int(group_sizes.shape[0]),
            "multi_row_groups": int(multi_groups.shape[0]),
            "rows_in_multi_row_groups": int(multi_groups.sum()),
            "max_group_size": int(group_sizes.max()),
        },
        "primary_group_splits": {
            "method": "GroupShuffleSplit",
            "random_seed": random_state,
            "target_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "train": _partition_summary(df, group_ids, splits["train"], len(df)),
            "validation": _partition_summary(df, group_ids, splits["validation"], len(df)),
            "test": _partition_summary(df, group_ids, splits["test"], len(df)),
        },
        "overlap_and_accounting_verification": {
            "group_overlap_count": 0,
            "row_overlap_count": 0,
            "total_accounted_rows": int(
                len(splits["train"]) + len(splits["validation"]) + len(splits["test"])
            ),
            "all_rows_accounted": (
                len(splits["train"]) + len(splits["validation"]) + len(splits["test"]) == len(df)
            ),
            "original_price_preserved": price_preserved,
            "deterministic_reproducibility_verified": is_deterministic,
        },
        "secondary_chronological_protocol": {
            "cutoff_date": chrono["cutoff_date"],
            "raw_train_rows_before_purge": chrono["raw_train_rows_before_purge"],
            "purged_rows": chrono["purged_rows"],
            "purged_unique_groups": chrono["purged_unique_groups"],
            "final_train_rows": chrono["final_train_rows"],
            "final_test_rows": chrono["final_test_rows"],
            "train_unique_groups": chrono["train_unique_groups"],
            "test_unique_groups": chrono["test_unique_groups"],
            "train_date_min": chrono["train_date_min"],
            "train_date_max": chrono["train_date_max"],
            "test_date_min": chrono["test_date_min"],
            "test_date_max": chrono["test_date_max"],
        },
        "feature_coverage": compute_feature_coverage(df, splits),
        "local_split_artifacts": {
            "train_csv": "data/processed/train.csv",
            "validation_csv": "data/processed/validation.csv",
            "test_csv": "data/processed/test.csv",
            "split_manifest_csv": "data/processed/split_manifest.csv",
            "chrono_train_csv": "data/processed/chrono_train.csv",
            "chrono_test_csv": "data/processed/chrono_test.csv",
        },
    }

    json_report_path.parent.mkdir(parents=True, exist_ok=True)
    json_report_path.write_text(
        json.dumps(metrics, indent=2, default=_to_builtin) + "\n",
        encoding="utf-8",
    )
    md_report_path.write_text(render_split_report(metrics), encoding="utf-8")

    return metrics


def main() -> None:
    """CLI entry point for ``python -m src.data_split``."""
    metrics = run_data_split()
    prim = metrics["primary_group_splits"]
    chrono = metrics["secondary_chronological_protocol"]
    print(
        f"Primary splits (GroupShuffleSplit, seed={RANDOM_SEED}): "
        f"train={prim['train']['rows']}, val={prim['validation']['rows']}, test={prim['test']['rows']}"
    )
    print(
        f"Secondary chronological split (cutoff={chrono['cutoff_date']}): "
        f"train={chrono['final_train_rows']} (purged {chrono['purged_rows']}), test={chrono['final_test_rows']}"
    )
    print(f"Schema saved: {metrics['integrity']['feature_schema_path']}")
    print(f"Reports written: {DEFAULT_JSON_REPORT_PATH} and {DEFAULT_MD_REPORT_PATH}")


if __name__ == "__main__":
    main()
