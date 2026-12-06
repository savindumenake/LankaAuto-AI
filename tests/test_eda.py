"""Focused unit tests for LankaAuto AI Exploratory Data Analysis (Task 05)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.eda import (
    EXPECTED_FIGURE_FILES,
    compute_eda_metrics,
    generate_eda_figures,
    validate_eda_input,
)


def _cleaned_fixture() -> pd.DataFrame:
    """Create a minimal in-memory cleaned DataFrame for deterministic EDA tests."""
    return pd.DataFrame(
        {
            "brand": ["TOYOTA", "TOYOTA", "SUZUKI", "HONDA", "NISSAN", "TOYOTA"],
            "model": ["Vitz", "Aqua", "Alto", "Fit", "Leaf", "Vitz"],
            "manufacture_year": [2015, 2016, 2014, 2018, 2017, 2019],
            "engine_cc": [1000.0, 1500.0, 800.0, 1300.0, 1200.0, 1000.0],
            "transmission": ["Automatic", "Automatic", "Manual", "Automatic", "Automatic", "Automatic"],
            "fuel_type": ["Petrol", "Hybrid", "Petrol", "Hybrid", "Electric", "Petrol"],
            "town": ["Colombo", "Kandy", "Gampaha", "Colombo", "Galle", "Colombo"],
            "listing_date": [
                "2024-12-10",
                "2024-12-15",
                "2025-01-05",
                "2025-01-12",
                "2025-01-20",
                "2025-02-01",
            ],
            "air_condition": [1, 1, 1, 1, 1, 1],
            "power_steering": [1, 1, 0, 1, 1, 1],
            "power_mirror": [1, 1, 0, 1, 1, 1],
            "power_window": [1, 1, 0, 1, 1, 1],
            "price": [55.0, 72.0, 28.0, 80.0, 60.0, 68.0],
        }
    )


def test_validate_eda_input_rejects_invalid_schema_nulls_and_prices() -> None:
    df = _cleaned_fixture()
    validate_eda_input(df)

    with pytest.raises(ValueError, match="Processed schema validation failed"):
        validate_eda_input(df.drop(columns=["price"]))

    df_null = df.copy()
    df_null.loc[0, "town"] = None
    with pytest.raises(ValueError, match="unexpected missing values"):
        validate_eda_input(df_null)

    df_bad_price = df.copy()
    df_bad_price.loc[0, "price"] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        validate_eda_input(df_bad_price)


def test_compute_eda_metrics_descriptive_stats_and_group_counts() -> None:
    df = _cleaned_fixture()
    metrics = compute_eda_metrics(df)

    assert metrics["overview"]["rows"] == 6
    assert metrics["overview"]["columns"] == 13
    assert metrics["overview"]["price_unit_status"] == "unverified_original_scale"

    price_stats = metrics["numerical_summary"]["price"]
    assert price_stats["min"] == 28.0
    assert price_stats["max"] == 80.0
    assert price_stats["median"] == 64.0

    assert metrics["brand_and_model"]["unique_brands"] == 4
    assert metrics["brand_and_model"]["top_10_brands"][0]["brand"] == "TOYOTA"
    assert metrics["brand_and_model"]["top_10_brands"][0]["count"] == 3

    fuel_counts = {row["category"]: row["count"] for row in metrics["fuel_type_summary"]}
    assert fuel_counts == {"Petrol": 3, "Hybrid": 2, "Electric": 1}

    trans_counts = {row["category"]: row["count"] for row in metrics["transmission_summary"]}
    assert trans_counts == {"Automatic": 5, "Manual": 1}

    assert metrics["equipment_availability"]["air_condition"]["available_count"] == 6
    assert metrics["equipment_availability"]["power_steering"]["available_count"] == 5
    assert "price" in metrics["correlations"]["pearson"]


def test_generate_eda_figures_creates_seven_valid_pngs(tmp_path: Path) -> None:
    df = _cleaned_fixture()
    saved = generate_eda_figures(df, tmp_path)

    assert set(saved.keys()) == set(EXPECTED_FIGURE_FILES.keys())
    for filename in EXPECTED_FIGURE_FILES.values():
        png_path = tmp_path / filename
        assert png_path.exists()
        data = png_path.read_bytes()
        assert len(data) > 1000
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
