"""Focused unit tests for LankaAuto AI preprocessing pipeline (Task 04)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing import (
    CLEANED_COLUMN_ORDER,
    filter_no_leasing,
    filter_used_vehicles,
    normalize_binary_equipment,
    preprocess_dataframe,
    remove_confirmed_duplicates,
    remove_index_column,
    validate_raw_schema,
)


def _minimal_raw_fixture() -> pd.DataFrame:
    """Return a minimal 6-row in-memory fixture covering all Task 04 rules."""
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3, 4, 5],
            "Brand": [" TOYOTA ", " TOYOTA ", "TOYOTA", "HONDA", "NISSAN", "BMW"],
            "Model": [" Vitz ", " Vitz ", "Vitz", "Fit", "Leaf", "X1"],
            "YOM": [2018, 2018, 2018, 2019, 2024, 2020],
            "Engine (cc)": [1000.0, 1000.0, 1000.0, 1300.0, 1200.0, 1500.0],
            "Gear": ["Automatic", "Automatic", "Automatic", "Automatic", "Automatic", "Automatic"],
            "Fuel Type": ["Petrol", "Petrol", "Petrol", "Hybrid", "Petrol", "Petrol"],
            "Millage(KM)": [77000.0, 77000.0, 77000.0, 66000.0, 11000.0, 55000.0],
            "Town": [" Colombo ", " Colombo ", "Colombo", "Kandy", "Gampaha", "Colombo"],
            "Date": [
                "2025-01-10",
                "2025-01-10",  # Confirmed duplicate of row 0 (differs only in Unnamed: 0)
                "2025-01-20",  # Possible relisting on a different date (must be retained)
                "2025-01-12",  # Ongoing Lease (must be excluded)
                "2025-01-14",  # NEW + Ongoing Lease (overlapping exclusion; must not double-count)
                "2025-01-15",  # High-priced valid USED vehicle (must be retained)
            ],
            "Leasing": [
                "No Leasing",
                "No Leasing",
                "No Leasing",
                "Ongoing Lease",
                "Ongoing Lease",
                "No Leasing",
            ],
            "Condition": ["USED", "USED", "USED", "USED", "NEW", "USED"],
            "AIR CONDITION": ["Available"] * 6,
            "POWER STEERING": ["Available"] * 5 + ["Not_Available"],
            "POWER MIRROR": ["Available", "Available", "Available", "Not_Available", "Available", "Available"],
            "POWER WINDOW": ["Available", "Available", "Available", "Available", "Not_Available", "Not_Available"],
            "Price": [65.5, 65.5, 65.5, 42.0, 120.0, 310.0],
        }
    )


def test_raw_schema_validation_accepts_valid_and_rejects_invalid() -> None:
    df = _minimal_raw_fixture()
    validate_raw_schema(df)

    with pytest.raises(ValueError, match="Raw schema validation failed"):
        validate_raw_schema(df.drop(columns=["Price"]))

    df_extra = df.copy()
    df_extra["ExtraCol"] = 1
    with pytest.raises(ValueError, match="Raw schema validation failed"):
        validate_raw_schema(df_extra)


def test_index_and_confirmed_duplicate_removal() -> None:
    df = _minimal_raw_fixture()
    no_idx = remove_index_column(df)
    assert "Unnamed: 0" not in no_idx.columns

    deduped, removed = remove_confirmed_duplicates(no_idx)
    assert removed == 1
    assert len(deduped) == 5


def test_condition_and_leasing_filters_reject_unknown_values() -> None:
    df = _minimal_raw_fixture()

    used_df, used_removed = filter_used_vehicles(df)
    assert used_removed == 1
    assert set(used_df["Condition"]) == {"USED"}

    bad_cond = df.copy()
    bad_cond.loc[0, "Condition"] = "RECONDITIONED"
    with pytest.raises(ValueError, match="Unexpected values in 'Condition'"):
        filter_used_vehicles(bad_cond)

    no_lease_df, lease_removed = filter_no_leasing(used_df)
    assert lease_removed == 1
    assert set(no_lease_df["Leasing"]) == {"No Leasing"}

    bad_lease = used_df.copy()
    bad_lease.loc[0, "Leasing"] = "Bank Loan"
    with pytest.raises(ValueError, match="Unexpected values in 'Leasing'"):
        filter_no_leasing(bad_lease)


def test_binary_equipment_mapping_and_unknown_value_rejection() -> None:
    df = pd.DataFrame(
        {
            "air_condition": ["Available", "Not_Available"],
            "power_steering": ["Not_Available", "Available"],
            "power_mirror": ["Available", "Available"],
            "power_window": ["Not_Available", "Not_Available"],
        }
    )
    mapped = normalize_binary_equipment(df)
    assert mapped["air_condition"].tolist() == [1, 0]
    assert mapped["power_steering"].tolist() == [0, 1]
    assert all(str(mapped[c].dtype) == "int64" for c in df.columns)

    bad_df = df.copy()
    bad_df.loc[1, "air_condition"] = "Yes"
    with pytest.raises(ValueError, match="Unknown values in binary equipment column"):
        normalize_binary_equipment(bad_df)


def test_full_pipeline_schema_reconciliation_price_preservation_and_determinism() -> None:
    raw = _minimal_raw_fixture()
    cleaned_a, metrics_a = preprocess_dataframe(raw)
    cleaned_b, metrics_b = preprocess_dataframe(raw)

    # Exact standardized column schema; index, mileage, condition, leasing excluded
    assert list(cleaned_a.columns) == CLEANED_COLUMN_ORDER
    for dropped in ("Unnamed: 0", "Millage(KM)", "Condition", "Leasing"):
        assert dropped not in cleaned_a.columns

    # Row accounting reconciles without double-counting overlapping NEW + Ongoing Lease row
    # 6 raw -> -1 confirmed dup (5) -> -1 NEW (4) -> -1 Ongoing Lease (3)
    assert metrics_a["dimensions"]["initial_rows"] == 6
    assert metrics_a["dimensions"]["total_rows_removed"] == 3
    assert metrics_a["dimensions"]["final_rows"] == 3
    assert metrics_a["dimensions"]["reconciliation_valid"] is True
    assert [s["rows_removed"] for s in metrics_a["step_accounting"]] == [1, 1, 1]

    # Whitespace trimmed, target prices preserved in original scale (including expensive 310.0)
    assert cleaned_a["brand"].tolist() == ["TOYOTA", "TOYOTA", "BMW"]
    assert cleaned_a["price"].tolist() == [65.5, 65.5, 310.0]

    # Deterministic output across repeated runs
    pd.testing.assert_frame_equal(cleaned_a, cleaned_b)
    assert metrics_a == metrics_b
