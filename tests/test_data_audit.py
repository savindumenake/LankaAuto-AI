"""Unit tests for LankaAuto AI dataset quality audit functions."""

from __future__ import annotations

import pandas as pd

from src.data_audit import (
    audit_condition_scope,
    audit_duplicates,
    audit_features,
    audit_missing_and_invalid,
    audit_structure,
    audit_target_price,
    audit_temporal,
)


def _sample_df() -> pd.DataFrame:
    """Create a minimal in-memory DataFrame for deterministic unit testing."""
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3, 4],
            "Brand": ["TOYOTA", "TOYOTA", "TOYOTA", "NISSAN", "UNKNOWN"],
            "Model": ["Corolla", "Corolla", "Corolla", "Leaf", "   "],
            "YOM": [2018, 2018, 2018, 2026, 1940],
            "Engine (cc)": [1500.0, 1500.0, 1500.0, 0.0, 0.0],
            "Gear": ["Automatic", "Automatic", "Automatic", "Automatic", "N/A"],
            "Fuel Type": ["Petrol", "Petrol", "Petrol", "Electric", "Petrol"],
            "Millage(KM)": [50000.0, 50000.0, 50000.0, 0.0, -10.0],
            "Town": ["Colombo", "Colombo", "Colombo", "Kandy", "-"],
            "Date": ["2025-01-10", "2025-01-10", "2025-01-20", "2025-01-15", "bad-date"],
            "Leasing": ["No Leasing", "No Leasing", "No Leasing", "Ongoing Lease", None],
            "Condition": ["USED", "USED", "USED", "NEW", "USED"],
            "AIR CONDITION": ["Available", "Available", "Available", "Available", "Not_Available"],
            "POWER STEERING": ["Available", "Available", "Available", "Available", "Not_Available"],
            "POWER MIRROR": ["Available", "Available", "Available", "Available", "Not_Available"],
            "POWER WINDOW": ["Available", "Available", "Available", "Available", "Not_Available"],
            "Price": [85.0, 85.0, 82.0, 0.0, -5.0],
        }
    )


def test_missing_whitespace_and_placeholder_detection() -> None:
    """Detect actual nulls, empty/whitespace strings, and placeholder tokens."""
    df = _sample_df()
    res = audit_missing_and_invalid(df)

    assert res["total_null_cells"] == 1
    assert res["per_column"]["Leasing"]["null_count"] == 1
    assert res["per_column"]["Model"]["empty_or_whitespace_count"] == 1
    assert res["per_column"]["Brand"]["placeholder_count"] == 1
    assert res["per_column"]["Gear"]["placeholder_count"] == 1
    assert res["per_column"]["Town"]["placeholder_count"] == 1
    assert res["total_placeholder_cells"] == 3


def test_invalid_domain_values_and_context_interpretation() -> None:
    """Distinguish EV 0 cc vs non-EV 0 cc, negative mileage, and invalid YOM/dates."""
    df = _sample_df()
    miss = audit_missing_and_invalid(df)

    eng = miss["suspicious_domain_checks"]["engine_cc"]
    assert eng["zero_count_total"] == 2
    assert eng["zero_count_electric"] == 1
    assert eng["zero_count_non_electric"] == 1

    mil = miss["suspicious_domain_checks"]["mileage_km"]
    assert mil["negative_count"] == 1
    assert mil["zero_count_new"] == 1
    assert mil["zero_count_used"] == 0

    yom = miss["suspicious_domain_checks"]["yom"]
    assert yom["below_1950_count"] == 1
    assert yom["above_2025_count"] == 1

    price = audit_target_price(df)
    assert price["zero_count"] == 1
    assert price["negative_count"] == 1
    assert price["price_unit_verification"]["status"] == "unverified"
    assert price["price_unit_verification"]["currency_conversion_performed"] is False

    temp = audit_temporal(df)
    assert temp["invalid_unparseable_count"] == 1
    assert temp["yom_vs_listing_year"]["yom_greater_than_listing_year_count"] == 1


def test_duplicate_detection_excludes_index_artifact() -> None:
    """Detect confirmed duplicates excluding Unnamed: 0 and possible relisted duplicates."""
    df = _sample_df()
    dups = audit_duplicates(df)

    # Rows 0 and 1 differ only in Unnamed: 0
    assert dups["exact_full_row_duplicates"]["extra_duplicate_rows"] == 0
    assert dups["confirmed_duplicates_excluding_index"]["extra_duplicate_rows"] == 1
    assert dups["confirmed_duplicates_excluding_index"]["duplicate_group_count"] == 1

    # Row 2 shares core vehicle attributes with rows 0 and 1, with different Date and Price
    assert dups["possible_duplicates_core_vehicle_attributes"]["extra_duplicate_rows"] == 2
    assert dups["possible_duplicates_core_vehicle_attributes"]["total_rows_in_duplicate_groups"] == 3


def test_structure_and_condition_scope() -> None:
    """Verify index artifact identification and used-vehicle scope counts."""
    df = _sample_df()
    struct = audit_structure(df)
    assert struct["rows"] == 5
    assert struct["columns"] == 17
    assert struct["potential_index_artifacts"][0]["column"] == "Unnamed: 0"
    assert struct["potential_index_artifacts"][0]["is_exact_zero_based_sequence"] is True

    cond = audit_condition_scope(df)
    assert cond["scope_scenarios"]["all_records_unfiltered"] == 5
    assert cond["scope_scenarios"]["used_only"] == 4
    assert cond["scope_scenarios"]["excluding_new_and_brand_new"] == 4


def test_feature_collinearity_detection() -> None:
    """Detect exact deterministic linear relationship between YOM and Millage(KM)."""
    df = pd.DataFrame(
        {
            "YOM": [2020, 2015, 2010],
            "Millage(KM)": [55000.0, 110000.0, 165000.0],
            "Brand": ["TOYOTA", "HONDA", "NISSAN"],
            "Model": ["Aqua", "Fit", "Leaf"],
            "Leasing": ["No Leasing", "No Leasing", "Ongoing Lease"],
        }
    )
    feats = audit_features(df)
    collin = feats["yom_mileage_collinearity"]
    assert collin["is_exact_deterministic_formula"] is True
    assert collin["pearson_correlation"] == -1.0
    assert collin["exact_linear_formula_match_count"] == 3
