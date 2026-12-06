"""Focused unit tests for LankaAuto AI leakage-aware data splitting (Task 06)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_split import create_chronological_split, create_group_aware_splits
from src.feature_engineering import generate_vehicle_group_ids


def _multi_group_fixture() -> pd.DataFrame:
    """Create a deterministic 24-row fixture spanning 15 groups and multiple dates."""
    rows = []
    dates = [
        "2024-12-05",
        "2024-12-12",
        "2024-12-20",
        "2025-01-04",
        "2025-01-12",
        "2025-01-20",
        "2025-01-28",
        "2025-02-02",
    ]
    for i in range(15):
        brand = ["TOYOTA", "SUZUKI", "HONDA", "NISSAN", "MAZDA"][i % 5]
        model = f"Model_{i}"
        year = 2010 + (i % 10)
        cc = 1000.0 + (i % 4) * 200.0
        trans = "Automatic" if i % 2 == 0 else "Manual"
        fuel = "Hybrid" if i % 3 == 0 else "Petrol"
        town = ["Colombo", "Kandy", "Gampaha"][i % 3]
        base_price = 30.0 + i * 3.5

        # First listing for group i
        rows.append(
            {
                "brand": brand,
                "model": model,
                "manufacture_year": year,
                "engine_cc": cc,
                "transmission": trans,
                "fuel_type": fuel,
                "town": town,
                "listing_date": dates[i % len(dates)],
                "air_condition": 1,
                "power_steering": 1,
                "power_mirror": 1,
                "power_window": 1,
                "price": base_price,
            }
        )
        # Add relistings for the first 9 groups (including across chronological cutoff)
        if i < 9:
            rows.append(
                {
                    "brand": brand,
                    "model": model,
                    "manufacture_year": year,
                    "engine_cc": cc,
                    "transmission": trans,
                    "fuel_type": fuel,
                    "town": town,
                    "listing_date": "2025-02-02" if i == 0 else dates[(i + 1) % len(dates)],
                    "air_condition": 1,
                    "power_steering": 1,
                    "power_mirror": 1,
                    "power_window": 1,
                    "price": base_price - 0.5,
                }
            )
    return pd.DataFrame(rows)


def test_group_aware_split_reproducible_zero_overlap_and_complete_accounting() -> None:
    df = _multi_group_fixture()
    gids = generate_vehicle_group_ids(df)

    s1 = create_group_aware_splits(df, gids, random_state=42)
    s2 = create_group_aware_splits(df, gids, random_state=42)

    for key in ("train", "validation", "test"):
        assert np.array_equal(s1[key], s2[key])
        assert len(s1[key]) > 0

    # Zero row overlap and complete accounting
    tr, va, te = set(s1["train"].tolist()), set(s1["validation"].tolist()), set(s1["test"].tolist())
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert (tr | va | te) == set(range(len(df)))

    # Zero group overlap
    g_tr = set(gids.iloc[s1["train"]].tolist())
    g_va = set(gids.iloc[s1["validation"]].tolist())
    g_te = set(gids.iloc[s1["test"]].tolist())
    assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te)

    # Original target prices preserved exactly
    recombined = np.sort(
        np.concatenate([df.iloc[s1[k]]["price"].to_numpy() for k in ("train", "validation", "test")])
    )
    assert np.allclose(recombined, np.sort(df["price"].to_numpy()))


def test_chronological_split_strict_date_ordering_and_group_purge() -> None:
    df = _multi_group_fixture()
    gids = generate_vehicle_group_ids(df)

    chrono = create_chronological_split(df, gids, target_train_ratio=0.80)
    tr_idx, te_idx = chrono["train_idx"], chrono["test_idx"]

    assert len(tr_idx) > 0 and len(te_idx) > 0
    assert chrono["train_date_max"] < chrono["test_date_min"]

    # Group 0 has a listing on 2024-12-05 and a relisting on 2025-02-02, so it must be purged from train
    assert chrono["purged_rows"] >= 1
    assert not (
        set(gids.iloc[tr_idx].tolist()) & set(gids.iloc[te_idx].tolist())
    )
