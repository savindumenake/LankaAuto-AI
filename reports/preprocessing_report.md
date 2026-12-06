# Data Cleaning and Preprocessing Report — Task 04

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Script:** `src/preprocessing.py` (`python -m src.preprocessing`)

---

## 1. File Integrity & Verification

- **Raw Input:** `data/raw/car_price_dataset.csv` (SHA-256: `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`, matches Task 02: `True`)
- **Processed Output:** `data/processed/vehicles_cleaned.csv` (`744,085` bytes, SHA-256: `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`)
- **Reload Verification:** Passed (`9,273` rows × `13` columns)
- **Git Tracking:** Both raw and processed CSV files remain excluded via `.gitignore` until upstream redistribution permissions are resolved.

---

## 2. Record-Count Reconciliation

- **Before Cleaning:** `9,788` rows × `17` columns
- **After Cleaning:** `9,273` rows × `13` columns (`94.74%` retained)
- **Total Rows Removed:** `515` (Reconciliation valid: `True`)

| Step | Rows Before | Rows Removed | Rows After | Operation |
|---|---:|---:|---:|---|
| `remove_confirmed_duplicates` | 9,788 | 18 | 9,770 | Remove exact duplicate rows across all 16 original non-index columns (keep first). |
| `filter_used_vehicles` | 9,770 | 94 | 9,676 | Retain only Condition == 'USED' records (exclude 'NEW' vehicles). |
| `filter_no_leasing` | 9,676 | 403 | 9,273 | Retain only Leasing == 'No Leasing' records (exclude 'Ongoing Lease'). |

---

## 3. Schema Changes and Removed Columns

### Removed Columns

| Removed Column | Reason |
|---|---|
| `Unnamed: 0` | Exported CSV row index artifact; not a vehicle attribute and poses row-ordering leakage risk. |
| `Millage(KM)` | Exact deterministic linear function of YOM ((2025 - YOM) * 11,000; r = -1.0); not independently observed mileage and causes exact multicollinearity. |
| `Condition` | Becomes constant ('USED') after filtering to used vehicles. |
| `Leasing` | Becomes constant ('No Leasing') after excluding ongoing-lease listings. |

### Standardized Cleaned Schema (13 Columns)

| Original Column | Cleaned Column | Final Dtype | Notes |
|---|---|---|---|
| `Brand` | `brand` | `str` | Validated & retained |
| `Model` | `model` | `str` | Validated & retained |
| `YOM` | `manufacture_year` | `int64` | Validated & retained |
| `Engine (cc)` | `engine_cc` | `float64` | Validated & retained |
| `Gear` | `transmission` | `str` | Validated & retained |
| `Fuel Type` | `fuel_type` | `str` | Validated & retained |
| `Town` | `town` | `str` | Validated & retained |
| `Date` | `listing_date` | `str` | Metadata for leakage-aware splitting; not a direct UI input |
| `AIR CONDITION` | `air_condition` | `int64` | Binary mapped (`Available` -> `1`, `Not_Available` -> `0`) |
| `POWER STEERING` | `power_steering` | `int64` | Binary mapped (`Available` -> `1`, `Not_Available` -> `0`) |
| `POWER MIRROR` | `power_mirror` | `int64` | Binary mapped (`Available` -> `1`, `Not_Available` -> `0`) |
| `POWER WINDOW` | `power_window` | `int64` | Binary mapped (`Available` -> `1`, `Not_Available` -> `0`) |
| `Price` | `price` | `float64` | Target variable (original numeric scale preserved) |

---

## 4. Post-Cleaning Quality & Duplicate Checks

- **Remaining Missing Values:** `0`
- **Exact Duplicates Across All 13 Cleaned Columns:** `0` extra rows (`0` groups)
- **Possible Relistings (Same Specs + Price, Different `listing_date`):** `231` extra rows (`184` groups)
- **Possible Relistings / Identical-Spec Vehicles (Core Group Key):** `1,017` extra rows (`685` groups)
- **Recommended Group-Aware Split Key for Task 06:** `brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`

### Final Cardinality & Target (`price`) Summary

- **Unique Brands / Models / (Brand, Model) Pairs / Towns:** `47` / `1,514` / `1,530` / `107`
- **Listing Date Span:** `2024-12-03` to `2025-02-05`
- **`price` (Original Unconverted Scale):** min=`2.65`, Q1=`26.5`, median=`43.5`, mean=`53.6996`, Q3=`69.8111`, max=`790.0`, std=`43.366`, skewness=`3.438`

---

## 5. Key Decisions, Justifications, and Limitations

1. **Why deterministic mileage (`Millage(KM)`) was excluded:** Task 03 proved that `Millage(KM) == (2025 - YOM) * 11,000` (`r = -1.0`) across all 9,788 raw rows. Because it is a synthetic linear transform of manufacture year rather than observed odometer mileage, keeping it adds zero new information and introduces exact multicollinearity for Linear Regression.
2. **Why `NEW` vehicles were excluded:** The project scope is Sri Lankan *used* vehicle price prediction. Brand-new vehicles follow a distinct pricing regime and represented a small minority (`94` raw rows), so filtering to `Condition == 'USED'` keeps the modeling target coherent.
3. **Why `Ongoing Lease` listings were excluded:** In Sri Lankan classifieds, listings with an ongoing lease frequently quote the seller's hand/down-payment amount rather than the full vehicle valuation. Excluding `'Ongoing Lease'` prevents mixing incompatible price conventions in the target variable.
4. **Why genuine expensive vehicles (statistical price outliers) were retained:** Right-skewed vehicle markets naturally include legitimate luxury and high-end models (e.g., high-spec SUVs and premium European brands). No record was demonstrated to be an invalid price error, so retaining valid upper-tail listings avoids artificial truncation bias.
5. **Why the `price` scale remains unconverted:** Although numeric magnitudes are consistent with LKR lakhs (`100,000 LKR`), neither the CSV header nor the Kaggle dataset page explicitly confirms the unit. No currency conversion is applied without verification.
6. **Historical listing prices vs. current transaction prices:** Listings span `2024-12-03` to `2025-02-05` (`64` days) and reflect seller-posted asking prices rather than confirmed final sale prices. Any model trained on this dataset will estimate historical listing prices, not current transaction prices.
7. **No pre-split learned transformations:** Global imputation, scaling, target encoding, and categorical encoding were intentionally omitted here and will be fit strictly inside training folds after Task 06 splitting.
