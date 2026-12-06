# Feature Engineering & Leakage-Aware Data Splitting Report — Task 06

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Script:** `src/data_split.py` (`python -m src.data_split`)

---

## 1. Dataset Integrity & Feature Schema

- **Input Cleaned Dataset:** `data/processed/vehicles_cleaned.csv` (`9,273` rows × `13` columns, SHA-256: `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`, matches Task 04: `True`)
- **Feature Schema Artifact:** `models/feature_schema.json` (`11` prediction features defined)
- **Prediction Features (11):**
  - **Categorical (5):** `brand`, `model`, `transmission`, `fuel_type`, `town`
  - **Numerical (2):** `manufacture_year`, `engine_cc` (no redundant `vehicle_age`; deterministic `Millage(KM)` remains excluded)
  - **Binary (4):** `air_condition`, `power_steering`, `power_mirror`, `power_window`
- **Target (1):** `price` (original unconverted numeric scale preserved)
- **Metadata (1):** `listing_date` (excluded from model inputs; retained for temporal analysis and chronological evaluation)

---

## 2. Deterministic Vehicle Grouping Strategy

- **Grouping Key (7 Core Attributes):** `brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`
- **Excluded from Key:** `price` and `listing_date`
- **Hash Method:** Deterministic SHA-256 over canonical JSON serialization (`veh_<16-hex>`)
- **Group Counts:** `8,256` unique groups across `9,273` rows (`685` multi-row groups containing `1,702` rows; max group size `15`).
- **Interpretation Caveat:** Groups represent *possible relistings or identical-specification vehicles*, not confirmed unique physical vehicles.

---

## 3. Primary Group-Aware Splits (`GroupShuffleSplit`, `random_state=42`)

| Partition | Rows | Share % | Unique Groups | Date Range | Price Min | Price Median | Price Mean | Price Max |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `train` | 6,440 | 69.45% | 5,779 | `2024-12-03` to `2025-02-05` | 2.65 | 43.316 | 53.3667 | 790.0 |
| `validation` | 1,406 | 15.16% | 1,238 | `2024-12-04` to `2025-02-05` | 4.0 | 42.75 | 52.868 | 360.0 |
| `test` | 1,427 | 15.39% | 1,239 | `2024-12-04` to `2025-02-05` | 3.4 | 45.5 | 56.0214 | 450.0 |

### Overlap & Accounting Verification

- **Group Overlap (Train/Val/Test):** `0` (verified zero)
- **Row Overlap (Train/Val/Test):** `0` (verified zero)
- **Total Accounted Rows:** `9,273` / `9,273` (`all_rows_accounted = True`)
- **Original `price` Scale Preserved:** `True`
- **Deterministic Reproducibility Verified:** `True`

---

## 4. Secondary Chronological Evaluation Protocol (~80/20 Temporal Check)

- **Predetermined Cutoff Date (`listing_date >= cutoff` -> test):** `2025-02-03`
- **Chronological Train (Before Group Purge):** `7,688` rows (`2024-12-03` to `2025-02-02`)
- **Purged Overlapping Groups / Rows from Train:** `196` groups (`328` rows excluded so no vehicle group overlaps between chronological train and test)
- **Chronological Train (Final Purged):** `7,360` rows (`6,719` unique groups)
- **Chronological Test:** `1,585` rows (`1,537` unique groups; `2025-02-03` to `2025-02-05`)
- **Protocol Role:** Secondary historical robustness check alongside the primary group-aware 70/15/15 split. No models were trained in Task 06.

---

## 5. Training-Set Feature Coverage & Unseen-Category Risks

| Feature | Total Unique | Train Unique | Train Coverage % | Val Unseen Cats (Rows, %) | Test Unseen Cats (Rows, %) |
|---|---:|---:|---:|---|---|
| `brand` | 47 | 46 | 97.87% | 0 (0 rows, 0.00%) | 1 (1 rows, 0.07%) |
| `brand_model` | 1,530 | 1,246 | 81.44% | 143 (152 rows, 10.81%) | 152 (158 rows, 11.07%) |
| `fuel_type` | 4 | 4 | 100.00% | 0 (0 rows, 0.00%) | 0 (0 rows, 0.00%) |
| `transmission` | 2 | 2 | 100.00% | 0 (0 rows, 0.00%) | 0 (0 rows, 0.00%) |
| `town` | 107 | 106 | 99.07% | 0 (0 rows, 0.00%) | 1 (1 rows, 0.07%) |

### Future Application Inference Warning Guidance

- Because rare `brand_model` pairs appear in validation/test without appearing in training, the future Streamlit application should check user selections against the training-set category vocabulary and display an explicit low-confidence warning for unseen or rare (`n < 10`) brand–model or town combinations.
- No split adjustments were made to reduce unseen categories, preserving unbiased evaluation.

---

## 6. Training-Time Transformation Policy (For Tasks 07–10)

- **No transformations were fit in Task 06.**
- **Baseline Model:** `LinearRegression` inside a `scikit-learn` `Pipeline` using `OneHotEncoder(handle_unknown='ignore')` (with optional `Ridge` regression clearly labeled separately if needed).
- **Advanced Model:** `CatBoostRegressor` using native categorical feature handling.
- **Leakage Prevention:** Fit all encoders, scalers, and optional `log1p(price)` target transformations strictly on training data (or inside group-aware CV training folds). Evaluate all models on the original `price` scale and keep `test.csv` untouched until final evaluation.

---

## 7. Local-Only Artifacts & Limitations

- **Local-Only Split Files (Ignored by Git):** `data/processed/train.csv`, `data/processed/validation.csv`, `data/processed/test.csv`, `data/processed/split_manifest.csv`, `data/processed/chrono_train.csv`, `data/processed/chrono_test.csv`.
- **Limitations:** Historical asking prices (`2024-12-03` to `2025-02-05`), unverified `price` unit, no genuine odometer mileage, and unverified upstream redistribution rights.
