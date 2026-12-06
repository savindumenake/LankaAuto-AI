# Inference Pipeline Integration Report — Task 11

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Branch:** `feat/inference-pipeline`  
**CLI Smoke Test:** `python -m src.inference --demo`

---

## 1. Inference Architecture

The inference pipeline decouples runtime scoring completely from raw datasets, processed CSVs, and training code:

1. **Input Validation (`src/input_validation.py`):** Validates a single vehicle specification dictionary against the authoritative 11-feature schema (`models/feature_schema.json`), rejects missing/unexpected fields (including `price`, `listing_date`, and generated IDs), validates controlled categorical values (`transmission`, `fuel_type`), integer `manufacture_year` (`[1950, 2025]`), positive finite `engine_cc` (`(0, 8000]`), and binary equipment flags (`0`/`1`, `bool`, or `'Available'`/`'Not_Available'`), and returns a canonical one-row DataFrame.
2. **Verified Native Model Loader (`src/model_loader.py`):** Loads `models/catboost_model.cbm` via CatBoost's native `.cbm` loader, verifies its SHA-256 checksum against `models/model_metadata.json`, confirms canonical 11-feature ordering against both `models/feature_schema.json` and `model.feature_names_`, and caches the loaded model in memory (`@lru_cache`) to avoid reloading on every prediction. Never retrains automatically or fabricates outputs on missing/corrupt files.
3. **Training Coverage Metadata (`src/coverage_metadata.py`):** Built strictly from the `7,846`-row refit training population (`train.csv` + `validation.csv`, excluding `test.csv`) and saved locally to `models/training_coverage.json` (`46` brands, `1,389` brand-model pairs, `106` towns; zero row-level records or prices). Classifies inputs as `common` (`>= 10`), `rare` (`1–9`), or `unseen` (`0`).
4. **Inference Service (`src/inference.py`):** Runs `CatBoostRegressor.predict()` on the **raw** target scale (no `expm1`, matching the locked `T09_raw_d8_lr005_i800_l25` model), applies the exact evaluated nonnegative floor policy (`np.maximum(pred, 0.0)`), checks finiteness, and returns a structured result with honest coverage and historical-data warnings.

---

## 2. Prediction Input & Output Contracts

### Input Contract (11 Canonical Features)
- **Categorical (5):** `brand`, `model`, `transmission` (`Automatic`/`Manual`), `fuel_type` (`Petrol`/`Hybrid`/`Diesel`/`Electric`), `town`
- **Numerical (2):** `manufacture_year` (`int`, `1950–2025`), `engine_cc` (`float`, `(0, 8000]`)
- **Binary (4):** `air_condition`, `power_steering`, `power_mirror`, `power_window` (`0`/`1`)

### Output Contract (Structured Dictionary)
- `predicted_price` (`float`, original unconverted dataset units)
- `price_unit_status` (`"unverified_original_dataset_units"`)
- `model_name` (`"CatBoostRegressor"`) & `model_version` (`"T09_raw_d8_lr005_i800_l25"`)
- `brand_model_training_count` (`int`) & `town_training_count` (`int`)
- `data_coverage_status` (`"common"` | `"rare"` | `"unseen"`)
- `warnings` (`list[str]` — coverage warnings + mandatory historical asking-price & unverified-unit disclaimers; no fabricated confidence percentages or intervals)
- `dataset_period` (`"2024-12-03 to 2025-02-05"`)

---

## 3. Verified CLI Smoke-Test Results (`python -m src.inference --demo`)

| Case | Input Summary | Result | Coverage Status |
|---|---|---|---|
| 1. Common Vehicle | `TOYOTA VITZ`, 2016, 1000cc, Automatic, Petrol, Colombo | `predicted_price = 78.6916` | `common` (`brand_model_count=284`, `town_count=792`) |
| 2. Unseen Brand-Model | `TOYOTA YARIS CROSS HYBRID GR`, 2022, 1500cc, Automatic, Hybrid, Colombo | `predicted_price = 148.3632` | `unseen` (`brand_model_count=0`, unseen warning emitted) |
| 3. Invalid Numerical | `engine_cc = -500.0` | Rejected cleanly with `ValueError` | N/A |
| 4. Missing Model File | `models/nonexistent_model.cbm` | Rejected cleanly with `FileNotFoundError` | N/A |

All predictions were verified to match direct `CatBoostRegressor.load_model("models/catboost_model.cbm")` outputs within floating-point tolerance (`np.allclose`), with zero runtime dependency on raw or processed CSVs.
