# Dataset Quality Audit Report — Task 03

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Dataset:** `data/raw/car_price_dataset.csv` (read-only audit; unmodified)

---

## 1. Data Integrity Verification

- **File Path:** `data/raw/car_price_dataset.csv`
- **File Size:** `1,401,533` bytes
- **Expected SHA-256 (Task 02):** `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`
- **Actual SHA-256:** `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`
- **Checksum Match:** `True`

---

## 2. Dataset Structure Audit

- **Dimensions:** `9,788` rows × `17` columns
- **Numeric Columns (5):** `Unnamed: 0`, `YOM`, `Engine (cc)`, `Millage(KM)`, `Price`
- **Categorical / Text Columns (12):** `Brand`, `Model`, `Gear`, `Fuel Type`, `Town`, `Date`, `Leasing`, `Condition`, `AIR CONDITION`, `POWER STEERING`, `POWER MIRROR`, `POWER WINDOW`
- **Unexpected Columns:** None

| Column | Inferred Dtype | Expected Type | Non-Null | Unique |
|---|---|---|---:|---:|
| `Unnamed: 0` | `int64` | index artifact (not a modeling feature) | 9,788 | 9,788 |
| `Brand` | `str` | categorical (string) | 9,788 | 50 |
| `Model` | `str` | categorical (string) | 9,788 | 1,555 |
| `YOM` | `int64` | numeric (integer year) | 9,788 | 62 |
| `Engine (cc)` | `float64` | numeric (float/int) | 9,788 | 278 |
| `Gear` | `str` | categorical (string) | 9,788 | 2 |
| `Fuel Type` | `str` | categorical (string) | 9,788 | 4 |
| `Millage(KM)` | `float64` | numeric (float/int) | 9,788 | 62 |
| `Town` | `str` | categorical (string) | 9,788 | 107 |
| `Date` | `str` | temporal (date) | 9,788 | 65 |
| `Leasing` | `str` | categorical (string) | 9,788 | 2 |
| `Condition` | `str` | categorical (string) | 9,788 | 2 |
| `AIR CONDITION` | `str` | binary categorical (string) | 9,788 | 2 |
| `POWER STEERING` | `str` | binary categorical (string) | 9,788 | 2 |
| `POWER MIRROR` | `str` | binary categorical (string) | 9,788 | 2 |
| `POWER WINDOW` | `str` | binary categorical (string) | 9,788 | 2 |
| `Price` | `float64` | numeric target (float) | 9,788 | 1,697 |

### Potential Index Artifacts

- `Unnamed: 0` (`int64`): unique=9,788, min=0, max=9788, exact `0..N-1` sequence=`False`.

---

## 3. Missing and Invalid Data Audit

- **Total Null Cells:** `0`
- **Total Empty / Whitespace-Only Cells:** `0`
- **Total Placeholder Cells** (`unknown`, `N/A`, `null`, `none`, `-`, etc.): `0`

| Column | Nulls | Null % | Empty / Whitespace | Placeholders |
|---|---:|---:|---:|---:|
| `Unnamed: 0` | 0 | 0.00% | 0 | 0 |
| `Brand` | 0 | 0.00% | 0 | 0 |
| `Model` | 0 | 0.00% | 0 | 0 |
| `YOM` | 0 | 0.00% | 0 | 0 |
| `Engine (cc)` | 0 | 0.00% | 0 | 0 |
| `Gear` | 0 | 0.00% | 0 | 0 |
| `Fuel Type` | 0 | 0.00% | 0 | 0 |
| `Millage(KM)` | 0 | 0.00% | 0 | 0 |
| `Town` | 0 | 0.00% | 0 | 0 |
| `Date` | 0 | 0.00% | 0 | 0 |
| `Leasing` | 0 | 0.00% | 0 | 0 |
| `Condition` | 0 | 0.00% | 0 | 0 |
| `AIR CONDITION` | 0 | 0.00% | 0 | 0 |
| `POWER STEERING` | 0 | 0.00% | 0 | 0 |
| `POWER MIRROR` | 0 | 0.00% | 0 | 0 |
| `POWER WINDOW` | 0 | 0.00% | 0 | 0 |
| `Price` | 0 | 0.00% | 0 | 0 |

### Zero, Negative, and Domain-Specific Suspicious Values

| Numeric Column | Invalid Strings | Zero Count | Negative Count |
|---|---:|---:|---:|
| `Unnamed: 0` | 0 | 1 | 0 |
| `YOM` | 0 | 0 | 0 |
| `Engine (cc)` | 0 | 0 | 0 |
| `Millage(KM)` | 0 | 0 | 0 |
| `Price` | 0 | 0 | 0 |

- **`YOM`:** min=`1956`, max=`2024`, `< 1950`: `0`, `< 1980`: `75`, `> 2025`: `0`, `> 2026`: `0`.
- **`Engine (cc)`:** min=`573.0`, max=`4800.0`, `== 0` total=`0` (Electric=`0`, non-Electric=`0`), `0 < cc < 100`: `0`, `> 6,000`: `0`, `> 8,000`: `0`.
- **`Millage(KM)`:** min=`11000.0`, max=`759000.0`, negative=`0`, `== 0` total=`0` (`USED`=`0`, `NEW`=`0`), `0 < km < 100` for `USED`: `0`, `> 500,000`: `75`, `> 1,000,000`: `0`.

---

## 4. Duplicate Analysis

| Duplicate Definition | Classification | Extra Duplicate Rows | Total Rows in Groups | Duplicate Groups |
|---|---|---:|---:|---:|
| Exact full row (all 17 columns) | Confirmed | 0 | 0 | 0 |
| Excluding `Unnamed: 0` (16 columns) | Confirmed duplicate | 18 | 36 | 18 |
| Excluding `Unnamed: 0` & `Date` (same vehicle + price) | Possible relisting / cross-platform duplicate | 252 | 455 | 203 |
| Core vehicle attributes only (excluding index, Date, Price) | Possible relisting / price-updated duplicate | 1,099 | 1,837 | 738 |

---

## 5. Target Variable (`Price`) Audit

- **Dtype:** `float64` | **Missing:** `0` | **Invalid Non-Numeric:** `0`
- **Min / Max:** `2.65` / `790.0`
- **Mean / Median / Std:** `53.4643` / `43.0` / `43.625` (Skewness: `3.4596`)
- **Quartiles & IQR:** Q1=`26.25`, Q3=`69.75`, IQR=`43.5`
- **IQR Fences:** Lower=`-39.0` (`0` below), Upper=`135.0` (`383` above)
- **Percentiles:** P1=`6.2435`, P5=`10.5`, P10=`15.0`, P50=`43.0`, P90=`95.0`, P95=`125.0`, P99=`225.0`
- **Zero / Negative Prices:** zero=`0`, negative=`0`
- **Extreme Threshold Counts:** `< 1`: `0`, `< 5`: `40`, `> 300`: `46`, `> 500`: `3`, `> 1000`: `0`

### Price Unit Verification Status

- **Status:** `unverified` (Currency conversion performed: `False`)
- **Observation:** Observed Price values (e.g., median and quartiles around tens to low hundreds) are numerically consistent with Sri Lankan Rupees scaled in lakhs (100,000 LKR), where 100.0 would correspond to 10,000,000 LKR. However, neither the CSV header nor the available Kaggle dataset page screenshot explicitly states the unit.
- **Required Confirmation:** Confirm the exact Price unit directly from the Kaggle publisher or cross-check original Ikman.lk / Riyasewana.com listings before presenting currency-converted figures in the final UI or report.

---

## 6. Vehicle Condition and Scope Audit

| Raw `Condition` Value | Count |
|---|---:|
| `USED` | 9,694 |
| `NEW` | 94 |

- **Leading/Trailing Whitespace Count:** `0`
- **Capitalization Inconsistency Detected:** `False`
- **Scope Scenarios:** All records=`9,788`, `USED` only=`9,694`, `USED` + `RECONDITIONED`=`9,694`, Excluding `NEW`/`BRAND NEW`=`9,694`.
- **Recommendation for Task 04:** Filter to Condition == 'USED' in Task 04 to align strictly with the project scope (Sri Lankan Used Vehicle Price Prediction), while documenting the exact count of excluded non-used records.

---

## 7. Temporal Data Audit (`Date`)

- **Observed Formats:** {'YYYY-MM-DD': 9788}
- **Valid Parsed Dates:** `9,788` | **Missing:** `0` | **Invalid:** `0` | **Ambiguous:** `0`
- **Date Range:** `2024-12-03` to `2025-02-05` (`64` days)
- **`YOM` vs Listing Year:** `YOM > listing_year`: `0`, `YOM == listing_year`: `3`, `YOM < listing_year`: `9785`

| Year-Month | Listing Count |
|---|---:|
| `2024-12` | 2,871 |
| `2025-01` | 4,485 |
| `2025-02` | 2,432 |

- **Split Recommendation:** Use a deduplicated, group-aware and/or chronological split strategy in Task 05. Deduplicate confirmed duplicate rows first, and group potential relisted vehicles so the same listing never spans both train and test sets. If temporal drift across months is significant, evaluate a chronological holdout alongside grouped CV.

---

## 8. Categorical and Numeric Feature Audit

### Categorical Summary

| Column | Unique | Rare (<10) | Rare (<1%) | Whitespace Issues | Case/WS Collisions |
|---|---:|---:|---:|---:|---:|
| `Brand` | 50 | 19 | 38 | 0 | 0 |
| `Model` | 1,555 | 1,378 | 1,539 | 0 | 0 |
| `Gear` | 2 | 0 | 0 | 0 | 0 |
| `Fuel Type` | 4 | 0 | 1 | 0 | 0 |
| `Town` | 107 | 19 | 81 | 0 | 0 |
| `Leasing` | 2 | 0 | 0 | 0 | 0 |
| `Condition` | 2 | 0 | 1 | 0 | 0 |
| `AIR CONDITION` | 2 | 0 | 0 | 0 | 0 |
| `POWER STEERING` | 2 | 0 | 0 | 0 | 0 |
| `POWER MIRROR` | 2 | 0 | 0 | 0 | 0 |
| `POWER WINDOW` | 2 | 0 | 0 | 0 | 0 |

- **Brand–Model Relationship:** `50` unique brands, `1555` unique models, `1572` unique `(Brand, Model)` pairs, `14` model names shared across multiple brands.
- **`Leasing` Encoding:** `{'No Leasing': 9384, 'Ongoing Lease': 404}` — Observed categorical labels describe whether a vehicle listing has an ongoing lease or no leasing attached, rather than a simple Yes/No flag.

### Binary Equipment Features

| Feature | Value Counts |
|---|---|
| `AIR CONDITION` | `{'Available': 9590, 'Not_Available': 198}` |
| `POWER STEERING` | `{'Available': 8918, 'Not_Available': 870}` |
| `POWER MIRROR` | `{'Available': 7281, 'Not_Available': 2507}` |
| `POWER WINDOW` | `{'Available': 8003, 'Not_Available': 1785}` |

### Numerical Feature Summary (IQR Bounds)

| Feature | Mean | Std | Min | Q1 | Median | Q3 | Max | Below IQR | Above IQR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `YOM` | 2006.7591 | 9.8316 | 1956.0 | 2001.0 | 2009.0 | 2015.0 | 2024.0 | 75 | 0 |
| `Engine (cc)` | 1260.4424 | 403.7691 | 573.0 | 1000.0 | 1300.0 | 1500.0 | 4800.0 | 0 | 110 |
| `Millage(KM)` | 200649.9796 | 108147.3149 | 11000.0 | 110000.0 | 176000.0 | 264000.0 | 759000.0 | 0 | 75 |
| `Price` | 53.4643 | 43.625 | 2.65 | 26.25 | 43.0 | 69.75 | 790.0 | 0 | 383 |

> **Outlier Note:** Statistical IQR outliers (such as high-priced luxury vehicles or older collector cars) are **not** automatically data errors and must not be blindly deleted.

- **Critical Numeric Collinearity Check (`YOM` vs `Millage(KM)`):** Pearson `r = -1.0`; `9,788` / `9,788` rows exactly satisfy `Millage(KM) == (2025 - YOM) * 11000` (`is_exact_deterministic_formula = True`).

---

## 9. Data Leakage Assessment

- **Exported Index Artifact (`Unnamed: 0`)** (*Confirmed artifact — exclude from modeling*): `Unnamed: 0` is an exported row index. If rows are ordered by Brand, Date, or Price, retaining it can leak row-ordering patterns into tree-based models.
- **Duplicate & Relisted Vehicles Across Splits** (*Confirmed risk if not deduplicated/grouped before splitting*): Detected 18 confirmed extra duplicate rows (excluding `Unnamed: 0`) and 1099 additional potential duplicate rows sharing core vehicle attributes. Random splitting without deduplication/grouping would leak identical vehicles across train and test sets.
- **Target-Derived Features** (*No confirmed target-derived feature columns detected*): None of the 15 vehicle/listing feature columns is mathematically derived from `Price`. Any target encoding or scaling in later tasks must be fit strictly inside training folds.
- **Leasing Status (`Leasing`)** (*Potential risk — not confirmed without domain/data evidence*): `Leasing` ('No Leasing' vs 'Ongoing Lease') reflects the seller's financing status on the vehicle rather than a direct calculation from `Price`. However, if ongoing-lease listings quote down-payment/hand-price instead of full vehicle price, it could distort the target distribution and must be verified in Task 04.
- **Prediction-Time Feature Availability (`Date`)** (*Potential deployment mismatch — handle explicitly*): `Date` reflects historical listing posting dates (2024-12-03 to 2025-02-05). Raw listing date should not be used directly as an uncalibrated user input for future predictions unless modeled carefully or excluded from user-facing inputs.
- **Temporal Leakage** (*Potential risk — evaluate chronological split*): Random splits mix earlier and later listing dates across train and test sets. If Sri Lankan vehicle listing prices shifted over the collection window, a chronological holdout should be evaluated alongside grouped cross-validation.

### Proposed Feature Inclusion / Exclusion Table

| Column | Proposed Decision | Reason |
|---|---|---|
| `Unnamed: 0` | Exclude | Exported row index artifact; potential ordering leakage. |
| `Brand` | Include | Core vehicle attribute available at prediction time. |
| `Model` | Include | Core vehicle attribute; consider pairing/normalizing with Brand. |
| `YOM` | Include | Core age-related attribute; audit/handle any invalid years. |
| `Engine (cc)` | Include | Core technical specification; interpret 0 cc carefully for EVs. |
| `Gear` | Include | Core transmission attribute available at prediction time. |
| `Fuel Type` | Include | Core powertrain attribute available at prediction time. |
| `Millage(KM)` | Exclude (Redundant / Collinear) | Deterministic function of YOM ((2025 - YOM) * 11,000; r = -1.0) across all rows; adds no independent signal and causes exact multicollinearity in Linear Regression. |
| `Town` | Include (Review rare) | Location signal; rare towns may need grouping. |
| `Date` | Exclude from UI / Use for Split & Audit | Historical posting date; use for temporal validation/age calculation rather than raw future prediction input. |
| `Leasing` | Review before Inclusion | Verify in Task 04 whether 'Ongoing Lease' listings report full vehicle price or hand/down-payment price. |
| `Condition` | Use for Scope Filter | If Task 04 filters to 'USED' only, column becomes constant and is dropped from features. |
| `AIR CONDITION` | Include | Binary equipment feature available at prediction time. |
| `POWER STEERING` | Include | Binary equipment feature available at prediction time. |
| `POWER MIRROR` | Include | Binary equipment feature available at prediction time. |
| `POWER WINDOW` | Include | Binary equipment feature available at prediction time. |
| `Price` | Target Variable | Supervised regression target (listing price; unit unverified). |

---

## 10. Proposed Task 04 Cleaning Plan

| Identified Issue | Affected Records | Recommended Action | Justification | Status |
|---|---:|---|---|---|
| Exported index column (`Unnamed: 0`) | 9,788 | Drop `Unnamed: 0` before modeling. | Confirmed exported row index artifact; not a vehicle attribute and poses row-ordering leakage risk. | Confirmed |
| Confirmed duplicate rows (excluding `Unnamed: 0`) | 18 | Remove exact duplicate rows (keep first occurrence) before splitting. | Identical across all 16 non-index columns; retaining them inflates evaluation metrics via train/test leakage. | Confirmed |
| Possible duplicate / relisted vehicles sharing core attributes | 1,081 | Use group-aware splitting (or deduplicate after verifying whether records are relistings vs distinct vehicles). | Prevents the same vehicle listed on multiple dates or platforms from leaking across train and test folds. | Requires further evidence |
| Non-used vehicle records in `Condition` (e.g., `NEW`) | 94 | Filter dataset to `Condition == 'USED'` (and drop constant `Condition` column) to match project scope. | Project objective is Sri Lankan *used* vehicle price prediction; new vehicles follow a distinct pricing distribution. | Confirmed (pending final scope sign-off) |
| Exact collinearity / synthetic derivation of `Millage(KM)` from `YOM` | 9,788 | Drop `Millage(KM)` before modeling (especially for Linear Regression) and document as a dataset limitation. | Every record satisfies `Millage(KM) = (2025 - YOM) * 11,000` (Pearson r = -1.0), proving mileage is not an independent odometer measurement and causes exact multicollinearity. | Confirmed |
| Unverified `Price` unit and extreme values | 9,788 | Keep `Price` in its original numeric scale until unit is confirmed; inspect extreme low/high values rather than blindly dropping all IQR outliers. | Avoids introducing unverified currency assumptions and preserves legitimate luxury vehicles in the Sri Lankan market. | Requires further evidence |
| `Ongoing Lease` listings in `Leasing` column | 404 | Compare `Price` distributions of `Ongoing Lease` vs `No Leasing` in Task 04 to verify whether leased listings quote hand/down-payment prices. | If `Ongoing Lease` quotes partial down-payments rather than full vehicle prices, mixing them with full prices would corrupt regression targets. | Requires further evidence |
