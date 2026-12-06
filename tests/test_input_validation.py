"""Focused unit tests for Task 11 strict prediction input validation."""

from __future__ import annotations

import math

import pytest

from src.feature_engineering import PREDICTION_FEATURES
from src.input_validation import validate_and_prepare_input


def _valid_vehicle() -> dict:
    return {
        "brand": " TOYOTA ",
        "model": " VITZ ",
        "transmission": "Automatic",
        "fuel_type": "Petrol",
        "town": " Colombo ",
        "manufacture_year": 2016,
        "engine_cc": 1000.0,
        "air_condition": 1,
        "power_steering": True,
        "power_mirror": "Available",
        "power_window": "Not_Available",
    }


def test_valid_input_normalized_and_canonical_order() -> None:
    norm, row_df = validate_and_prepare_input(_valid_vehicle())

    assert list(row_df.columns) == PREDICTION_FEATURES
    assert row_df.shape == (1, 11)
    assert norm["brand"] == "TOYOTA"
    assert norm["model"] == "VITZ"
    assert norm["town"] == "Colombo"
    assert norm["power_steering"] == 1
    assert norm["power_mirror"] == 1
    assert norm["power_window"] == 0


def test_missing_and_unexpected_fields_rejected() -> None:
    missing_inp = _valid_vehicle()
    del missing_inp["town"]
    with pytest.raises(ValueError, match="Missing required prediction fields"):
        validate_and_prepare_input(missing_inp)

    extra_inp = _valid_vehicle()
    extra_inp["listing_date"] = "2025-01-15"
    with pytest.raises(ValueError, match="Unexpected fields"):
        validate_and_prepare_input(extra_inp)

    target_inp = _valid_vehicle()
    target_inp["price"] = 50.0
    with pytest.raises(ValueError, match="Unexpected fields"):
        validate_and_prepare_input(target_inp)


def test_invalid_numeric_controlled_categorical_and_binary_values_rejected() -> None:
    # Non-integer manufacture_year
    bad_year = _valid_vehicle()
    bad_year["manufacture_year"] = 2016.5
    with pytest.raises(ValueError, match="manufacture_year"):
        validate_and_prepare_input(bad_year)

    # Out-of-range engine_cc and NaN
    bad_cc = _valid_vehicle()
    bad_cc["engine_cc"] = -100.0
    with pytest.raises(ValueError, match="engine_cc"):
        validate_and_prepare_input(bad_cc)

    nan_cc = _valid_vehicle()
    nan_cc["engine_cc"] = math.nan
    with pytest.raises(ValueError, match="engine_cc"):
        validate_and_prepare_input(nan_cc)

    # Invalid controlled categorical
    bad_fuel = _valid_vehicle()
    bad_fuel["fuel_type"] = "Nuclear"
    with pytest.raises(ValueError, match="Invalid 'fuel_type'"):
        validate_and_prepare_input(bad_fuel)

    # Invalid binary value
    bad_bin = _valid_vehicle()
    bad_bin["air_condition"] = 2
    with pytest.raises(ValueError, match="air_condition"):
        validate_and_prepare_input(bad_bin)

    # Valid unseen brand/model is accepted (not rejected as invalid)
    unseen = _valid_vehicle()
    unseen["brand"] = "TESLA"
    unseen["model"] = "MODEL 3"
    norm, row_df = validate_and_prepare_input(unseen)
    assert norm["brand"] == "TESLA"
    assert row_df.shape == (1, 11)
