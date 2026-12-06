# LankaAuto AI — Cleaned Sri Lankan Used Vehicle Listings (Copy-Ready Publication Description)

> **Governance Note:** Use this text **only** if dataset publication is explicitly permitted/approved under the CM3720 governance review (`reports/dataset_publication_review.md`).

## Overview

This dataset is a cleaned, modeling-ready derivative of the **SriLankan Vehicle(Car) Price Dataset** originally published on Kaggle by **Prasad Nirmal** (`https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset`, declared license: MIT), compiled from historical vehicle classified listings posted on **Ikman.lk** and **Riyasewana.com** between **3 December 2024 and 5 February 2025** (`64` days).

It was prepared for the **CM3720 Machine Learning Individual Continuous Assessment (LankaAuto AI)** to support reproducible supervised regression of historical Sri Lankan used vehicle asking prices.

## Dimensions & Integrity

- **Source Raw Dataset:** `9,788` rows × `17` columns (SHA-256: `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`)
- **Cleaned Dataset (`vehicles_cleaned.csv`):** `9,273` rows × `13` columns (SHA-256: `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`)

## Cleaning Steps Applied

1. Dropped exported CSV index column (`Unnamed: 0`).
2. Removed `18` confirmed exact duplicate rows across all 16 original non-index columns.
3. Filtered to `USED` vehicles only (removed `94` `NEW` listings) and dropped constant `Condition`.
4. Filtered to `No Leasing` listings only (removed `403` `Ongoing Lease` listings that may quote down-payment prices) and dropped constant `Leasing`.
5. Excluded `Millage(KM)` after auditing proved it was an exact deterministic formula of manufacture year (`(2025 - YOM) × 11,000`, Pearson `r = -1.0`) rather than observed odometer mileage.
6. Standardized column names to snake_case and mapped binary equipment indicators (`Available`/`Not_Available`) to `1`/`0`.

## Field Definitions (13 Columns)

- `brand` (`string`): Vehicle manufacturer (`47` unique brands).
- `model` (`string`): Vehicle model/trim identifier (`1,514` unique models).
- `manufacture_year` (`int64`): Year of manufacture (`1956`–`2024`).
- `engine_cc` (`float64`): Engine displacement in cc (`600.0`–`4,800.0`).
- `transmission` (`string`): `Automatic` or `Manual`.
- `fuel_type` (`string`): `Petrol`, `Hybrid`, `Diesel`, or `Electric`.
- `town` (`string`): Sri Lankan listing town (`107` unique towns).
- `listing_date` (`string`): ISO posting date (`YYYY-MM-DD`, metadata for temporal evaluation only).
- `air_condition`, `power_steering`, `power_mirror`, `power_window` (`int64`): Binary equipment availability (`1` = Available, `0` = Not_Available).
- `price` (`float64`): Target variable — historical seller-posted listing price (`2.65`–`790.0`, original unconverted scale).

## Attribution & Limitations

- **Attribution:** Original Kaggle compilation by **Prasad Nirmal** (`https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset`, declared MIT). Underlying listings originated from **Ikman.lk** and **Riyasewana.com**.
- **Unverified Currency Scale:** The exact unit of `price` is not explicitly confirmed by the original publisher; values are preserved unconverted (numerically consistent with LKR lakhs as a working assumption).
- **Historical Asking Prices Only:** Reflects asking prices from `2024-12-03` to `2025-02-05`, not confirmed transaction prices or current market valuations.
- **No Odometer Mileage:** Genuine mileage is absent because the source mileage column was deterministically derived from `manufacture_year`.
- **Possible Relistings:** `1,017` extra rows share the 7-column core vehicle attribute key; downstream modeling must use group-aware splitting to prevent train/test leakage.
