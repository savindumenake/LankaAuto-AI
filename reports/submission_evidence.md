# Academic Submission Evidence Summary — LankaAuto AI

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 — Machine Learning (Individual Continuous Assessment)  
**Date:** 2026-12-06  
**Live Application URL:** https://lankaauto-ai.streamlit.app/  
**GitHub Repository URL:** https://github.com/savindumenake/LankaAuto-AI  
**Original Kaggle Dataset URL:** https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset  
**Data Card:** `data/DATA_CARD.md`

---

## 1. Dataset Statistics & Provenance

- **Source:** *SriLankan Vehicle(Car) Price Dataset* published on Kaggle by **Prasad Nirmal** (compiled from **Ikman.lk** and **Riyasewana.com**).
- **Listing Date Window:** `2024-12-03` to `2025-02-05` (`64` days; historical snapshot of seller-posted asking prices).
- **Raw Dataset (`data/raw/car_price_dataset.csv`, excluded from Git):**
  - Dimensions: `9,788` rows × `17` columns (`1,401,533` bytes)
  - SHA-256: `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`
  - Missing/Placeholder Values: `0` null cells, `0` empty strings, `0` placeholder tokens, `0` invalid dates
- **Cleaned Dataset (`data/processed/vehicles_cleaned.csv`, excluded from Git):**
  - Dimensions: `9,273` rows × `13` columns (`744,085` bytes; `94.74%` retained)
  - SHA-256: `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`
  - Scope: `USED` vehicles with `No Leasing`
  - Cardinality: `47` brands (`TOYOTA` `31.91%`, `SUZUKI` `25.40%`; top 10 cover `90.21%`), `1,514` unique models (`1,346` with `n < 10`), `106` towns
  - Target (`price`, original unconverted dataset scale): min `2.65`, Q1 `26.5`, median `43.5`, mean `53.6996`, Q3 `69.8111`, max `790.0`, skewness `3.438` (`log1p` skewness `-0.2325`)
- **Dataset Publication Status:** The cleaned dataset has **not** been independently republished due to unverified upstream marketplace redistribution permissions (see Section 6). Reproducible preprocessing scripts (`src/preprocessing.py`) and governance documentation (`data/DATA_CARD.md`, `reports/dataset_publication_review.md`) are provided instead.

---

## 2. Preprocessing & Leakage-Aware Splitting Methodology

1. **Deterministic Cleaning (`src/preprocessing.py`):**
   - Removed `18` confirmed exact duplicate rows (excluding exported index `Unnamed: 0`), `94` `NEW` vehicles, and `403` `Ongoing Lease` listings (`515` total removed; reconciled with zero double-counting).
   - Dropped `Unnamed: 0`, constant `Condition` and `Leasing`, and `Millage(KM)` after Task 03 auditing proved `Millage(KM) = (2025 - YOM) * 11,000` (Pearson `r = -1.0`) across all `9,788` rows.
   - Standardized `13` snake_case columns, mapped `4` binary equipment indicators (`air_condition`, `power_steering`, `power_mirror`, `power_window`) to `0`/`1`, and preserved original `price` values and `listing_date` metadata.
2. **Canonical 11-Feature Prediction Schema (`models/feature_schema.json`):**
   - Categorical (`5`): `brand`, `model`, `transmission`, `fuel_type`, `town`
   - Numeric (`2`): `manufacture_year`, `engine_cc`
   - Binary (`4`): `air_condition`, `power_steering`, `power_mirror`, `power_window`
3. **Leakage-Aware Group Splitting (`src/feature_engineering.py`, `src/data_split.py`):**
   - Constructed deterministic 7-attribute SHA-256 vehicle group keys (`8,256` unique groups across `9,273` rows) to prevent relisted-vehicle leakage across splits.
   - Applied `GroupShuffleSplit` (`random_state=42`):
     - `train`: `6,440` rows (`69.45%`, `5,779` groups)
     - `validation`: `1,406` rows (`15.16%`, `1,238` groups)
     - `test`: `1,427` rows (`15.39%`, `1,239` groups)
   - Verified `0` group overlap and `0` row overlap across all splits.
   - Secondary purged chronological split (`cutoff = 2025-02-03`): `7,360` purged train rows (`2024-12-03` to `2025-02-02`, after purging `328` rows across `196` overlapping groups) → `1,585` test rows (`2025-02-03` to `2025-02-05`).

---

## 3. Model Training & Bounded Hyperparameter Tuning

All candidate selection was performed strictly on the validation set (`n = 1,406`) using original-scale MAE as the primary metric (`random_seed = 42`, nonnegative prediction floor `np.maximum(pred, 0.0)` with `0` negative predictions observed on final models):

- **Baseline Selection (`src/train_baseline.py`):**
  - `linear_regression_raw`: Val MAE `8.3504`, RMSE `18.0572`, R² `0.8129` (`15` raw negative predictions)
  - **`linear_regression_log1p` (Selected Baseline):** Val MAE `6.2977`, RMSE `14.9156`, R² `0.8723` (`OneHotEncoder(handle_unknown="ignore")` + `StandardScaler` + `LinearRegression` on `log1p(price)`)
  - `ridge_regression_log1p` (Reference only): Val MAE `5.9846`, RMSE `13.4831`, R² `0.8957`
- **Default CatBoost (`src/train_catboost.py`):**
  - `catboost_default_raw`: Val MAE `6.5375`, RMSE `11.6919`, R² `0.9216`
  - `catboost_default_log1p`: Val MAE `6.3316`, RMSE `13.5892`, R² `0.8940`
- **Bounded 10-Trial Hyperparameter Tuning (`src/tune_model.py`, `reports/tuning_results.json`):**
  - `10` deterministic configurations attempted on `train → validation` with `early_stopping_rounds = 50` (`10` succeeded, `0` failed).
  - **Selected Configuration (`T09_raw_d8_lr005_i800_l25`):** `target_transform = raw`, `loss_function = RMSE`, `depth = 8`, `learning_rate = 0.05`, `l2_leaf_reg = 5.0`, `random_strength = 1.0`, `effective_iterations = 778` (Val MAE `5.8117`, RMSE `11.0710`, R² `0.9297`).
- **Final Refit (`src/evaluate_models.py`):** Locked Baseline and Tuned CatBoost configurations were refit once on `train + validation` (`7,846` rows, zero group overlap with test) and persisted to `models/catboost_model.cbm` (`5.37 MiB`, SHA-256 `301868837DCC9369FE39B375D7A55F5606A4F2894375D1B34401119CB22AA905`, reload-verified) and local-only `models/baseline_linear_pipeline.joblib`.

---

## 4. Final Held-Out & Chronological Evaluation Results

Evaluated once on the untouched held-out test set (`n = 1,427`). **R² and MAPE are never converted.** Monetary equivalents apply the documented working assumption (`1 dataset unit = 1 LKR Lakh = LKR 100,000`):

| Model | Test MAE (`n=1,427`) | Test RMSE | Test R² | Test Median AE | Test MAPE | Chrono Test MAE (`n=1,585`) | Chrono Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`linear_regression_log1p`) | `7.1357` (`LKR 713,570`) | `20.2873` (`LKR 2,028,730`) | `0.8113` | `2.6385` | `14.97%` | `6.8362` | `0.7361` |
| **Tuned CatBoost (`T09_raw_d8_lr005_i800_l25`)** | **`6.1654` (`LKR 616,540`)** | **`12.6881` (`LKR 1,268,810`)** | **`0.9262`** | **`3.0768`** | **`13.88%`** | **`6.1314`** | **`0.8873`** |

- **Relative Gains (Tuned CatBoost vs. Baseline on Held-Out Test):**
  - MAE reduced by **`13.60%`** (`-0.9703` dataset units / `-LKR 97,030`)
  - RMSE reduced by **`37.46%`** (`-7.5992` dataset units / `-LKR 759,920`)
  - R² increased by **`+0.1149`**
  - Unseen `brand_model` subgroup (`n = 146`, `10.23%` of test): CatBoost MAE **`11.5133`** vs. Baseline **`24.2759`** (`52.57%` error reduction); Seen `brand_model` subgroup: CatBoost MAE **`5.56`**.

---

## 5. Deployment & Production Verification Evidence

- **Live Deployment:** https://lankaauto-ai.streamlit.app/ (Streamlit Community Cloud, deployed from `savindumenake/LankaAuto-AI`, branch `main`, entry point `app.py`, Python `3.12`, commit `1e1eaa7`).
- **Runtime Architecture:** Self-contained 36-file runtime bundle requiring **zero** raw or processed CSV files at startup, with SHA-256 model integrity enforcement (`src/model_loader.py`), strict 11-feature validation (`src/input_validation.py`), and aggregate-only training coverage warnings (`models/training_coverage.json`, `80.9 KiB`, zero row-level records or prices).
- **Verified Cloud Evidence:**
  - Project owner screenshots confirm that all four cloud-hosted pages (`Overview`, `Price Estimator`, `Model Performance`, `Dataset & Methodology`) render cleanly on Streamlit Community Cloud.
  - Automated live-browser inspection via Chrome DevTools could not execute in the local environment (`DevToolsActivePort` ENOENT); unperformed live interactive/viewport checks are honestly recorded as unchecked in `reports/production_verification_checklist.md`.

---

## 6. Automated Testing & Smoke-Test Evidence

- **Full `pytest` Suite (`python -m pytest -v`):** **`36 passed`** across all `10` test modules (`test_app`, `test_data_audit`, `test_data_split`, `test_eda`, `test_feature_engineering`, `test_inference`, `test_input_validation`, `test_model_evaluation`, `test_model_training`, `test_preprocessing`).
- **Dependency Check (`python -m pip check`):** `No broken requirements found.` (`Python 3.12.7`).
- **Inference CLI Smoke Test (`python -m src.inference --demo`):** `4 / 4` checks passed:
  - Common (`TOYOTA VITZ`, 2016, 1000cc, Automatic, Petrol, Colombo) → `78.6916` (`LKR 7,869,160` / `78.69 Lakhs`, `common`, `284` training records)
  - Unseen (`TOYOTA YARIS CROSS HYBRID GR`, 2022) → `148.3632` (`LKR 14,836,320` / `148.36 Lakhs`, `unseen` warning)
  - Invalid (`engine_cc = -500.0`) → `ValueError`; Missing model → `FileNotFoundError`
- **Isolated 36-File Deployment Simulation:** Passed `AppTest` across all 4 pages with zero `data/` directory, verifying real CatBoost prediction, LKR/Lakhs formatting, disclosures, and corrupt-model SHA-256 rejection.

---

## 7. Key Limitations & Governance Disclosures

1. **Historical Asking Prices Only:** Listings span `2024-12-03` to `2025-02-05` (`64` days) and reflect posted asking prices rather than current market transaction values.
2. **Unverified Price Unit:** Currency display applies the documented working assumption (`1 unit = 1 LKR Lakh = LKR 100,000`) with explicit UI disclosure (*"Currency conversion assumes the source dataset expresses prices in LKR lakhs."*), while keeping model predictions and R²/MAPE unchanged.
3. **No Genuine Odometer Mileage:** `Millage(KM)` was excluded because it was deterministically derived from `YOM` (`r = -1.0`).
4. **Unseen Rare Models:** `10.23%` of test listings involve `brand_model` pairs absent from training; the UI flags `Rare` and `Unseen` combinations explicitly.
5. **Licensing & Dataset Governance:** Kaggle declares MIT (`KaggleLicenseImage.png`), but upstream marketplace rights (Ikman.lk / Riyasewana.com) remain unverified and no third-party legal clearance has been obtained. Raw, cleaned, and split CSVs remain excluded from Git and the cleaned dataset has **not** been independently republished. The project owner elected to deploy the derived CatBoost model and aggregate coverage metadata for academic evaluation while documenting this uncertainty transparently.
