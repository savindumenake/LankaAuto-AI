# LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System

## Project Objective

**LankaAuto AI** is a supervised machine learning project aimed at predicting used vehicle listing prices in Sri Lanka using a real local dataset. The system is designed to progress incrementally from data validation and exploratory analysis to baseline and advanced regression modeling, concluding with an interactive web application deployed on Streamlit Community Cloud.

## Academic Context

- **Module:** CM3720 Machine Learning (Individual Continuous Assessment)
- **Problem Formulation:** Supervised Regression (predicting continuous vehicle listing prices)

## Dataset Information

- **Dataset Name:** SriLankan Vehicle(Car) Price Dataset
- **Publisher:** Prasad Nirmal (Kaggle)
- **Source URL:** https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset
- **Original Marketplaces:** Ikman.lk and Riyasewana.com
- **Verified Raw Local File:** `data/raw/car_price_dataset.csv` (`9,788` rows × `17` columns, `1,401,533` bytes; listing dates `2024-12-03` to `2025-02-05`; excluded from Git)
- **Processed Local File (Task 04):** `data/processed/vehicles_cleaned.csv` (`9,273` rows × `13` columns, `744,085` bytes; `USED` & `No Leasing` scope; confirmed duplicates, index, and deterministic mileage removed; excluded from Git)
- **Target Variable:** `price` (`Price` in raw CSV) — vehicle **listing price**, not confirmed transaction or selling price; range `2.65`–`790.0` (original unconverted scale, unit unverified)
- **License & Governance Status:** Declared **MIT** on Kaggle (confirmed via project owner screenshot), while original marketplace redistribution permissions remain **unverified**. Raw and processed datasets are excluded from Git tracking.
- **Documentation:** See `data/DATA_CARD.md`, `data/SOURCES.md`, `data/LICENSE_NOTICE.md`, `data/PUBLICATION_DESCRIPTION.md`, `data/dataset_metadata.json`, `models/feature_schema.json`, `models/model_metadata.json`, `reports/dataset_acquisition.md`, `reports/dataset_quality_audit.md`, `reports/preprocessing_report.md`, `reports/eda_report.md`, `reports/data_split_report.md`, `reports/model_training_report.md`, `reports/model_evaluation_report.md`, `reports/inference_report.md`, `reports/application_report.md`, `reports/deployment_readiness.md`, `reports/dataset_publication_review.md`, `reports/dataset_publication_checklist.md`, `reports/deployment_guide.md`, and `reports/production_verification_checklist.md`.

## Model Evaluation Summary (Tasks 07–10)

All models were selected strictly on the validation set (`n = 1,406`, primary metric: original-scale MAE), refit on `train + validation` (`n = 7,846`, zero group overlap with test), and evaluated once on the untouched held-out test set (`n = 1,427`) in **original unconverted dataset units**:

| Model | Target Transform | Val MAE (n=1,406) | Test MAE (n=1,427) | Test RMSE | Test R² | Chrono Test MAE (n=1,585) |
|---|---|---:|---:|---:|---:|---:|
| Baseline (`linear_regression_log1p`) | `log1p` | `6.2977` | `7.1357` | `20.2873` | `0.8113` | `6.8362` |
| **Selected:** Tuned CatBoost (`T09_raw_d8_lr005_i800_l25`) | `raw` | `5.8117` | **`6.1654`** | **`12.6881`** | **`0.9262`** | **`6.1314`** |

- **Why Linear Regression Baseline:** Fast, interpretable linear reference (`OneHotEncoder(handle_unknown="ignore")` + `StandardScaler` + binary passthrough).
- **Why CatBoost Advanced Model:** Native handling of high-cardinality categoricals (`brand`, `model`, `town`) and nonlinear interactions, reducing held-out test MAE by `13.60%`, RMSE by `37.46%`, and unseen `brand_model` MAE from `24.28` to `11.51`.
- **Saved Local Model Artifacts (Ignored by Git):** `models/catboost_model.cbm` (recommended deployment model) and `models/baseline_linear_pipeline.joblib`; tracked metadata in `models/model_metadata.json`.

## Proposed Technology Stack

- **Language & Runtime:** Python 3.12
- **Data Processing:** `pandas`, `numpy`
- **Machine Learning:**
  - Baseline model: Linear Regression (`scikit-learn`)
  - Advanced model: CatBoost Regressor (`catboost`)
- **Visualization:** `matplotlib`, `seaborn`, `plotly`
- **Model Persistence:** `joblib`
- **Web Application & Deployment:** `streamlit`, Streamlit Community Cloud
- **Testing:** `pytest`

## Project Structure

```text
LankaAuto-AI/
├── .streamlit/
│   └── config.toml                    # Restrained navy/white/neutral Streamlit theme
├── ui/
│   ├── components.py                  # Cached artifact loaders and shared UI helpers
│   ├── overview.py                    # Overview page with verified KPIs and workflow
│   ├── price_estimator.py             # 11-feature Price Estimator backed by src.inference
│   ├── model_performance.py           # Held-out test, subgroup, and chronological dashboard
│   └── dataset_methodology.py         # Provenance, cleaning, group splits, and EDA highlights
├── data/
│   ├── raw/                     # Raw datasets (excluded from Git via .gitignore)
│   ├── processed/               # Processed datasets (excluded from Git until verified)
│   ├── DATA_CARD.md             # Dataset overview, schema, limitations, open questions
│   ├── LICENSE_NOTICE.md        # Declared MIT license and unverified upstream rights
│   ├── SOURCES.md               # Kaggle source, original marketplaces, attribution
│   └── dataset_metadata.json    # Machine-readable checksum, schema, and provenance
├── models/
│   ├── feature_schema.json            # Task 06 11-feature schema (binaries excluded from Git)
│   └── model_metadata.json            # Tasks 07–10 model metadata, checksums, and metrics
├── notebooks/                         # Exploratory data analysis and experimentation notebooks
├── reports/
│   ├── figures/                       # Generated EDA (7) and evaluation (5) PNG charts
│   ├── dataset_acquisition.md         # Task 02 acquisition and verification report
│   ├── dataset_quality_audit.md       # Task 03 human-readable quality audit report
│   ├── dataset_quality_metrics.json   # Task 03 machine-readable audit metrics
│   ├── preprocessing_report.md        # Task 04 cleaning and preprocessing report
│   ├── preprocessing_metrics.json     # Task 04 machine-readable preprocessing metrics
│   ├── eda_report.md                  # Task 05 exploratory data analysis report
│   ├── eda_metrics.json               # Task 05 machine-readable EDA metrics
│   ├── data_split_report.md           # Task 06 feature schema and leakage-aware split report
│   ├── data_split_metrics.json        # Task 06 machine-readable split and coverage metrics
│   ├── model_training_report.md       # Tasks 07–09 training and tuning report
│   ├── model_evaluation_report.md     # Task 10 held-out test and chronological evaluation report
│   ├── model_metrics.json             # Tasks 07–10 machine-readable metrics
│   ├── tuning_results.json            # Task 09 bounded hyperparameter tuning trials
│   ├── inference_report.md            # Task 11 inference contract and smoke-test report
│   ├── deployment_readiness.md        # Tasks 11/15 Streamlit Cloud deployment readiness review
│   └── application_report.md          # Tasks 12–15 Streamlit application implementation report
├── src/
│   ├── data_audit.py                  # Reproducible Task 03 dataset quality audit
│   ├── preprocessing.py               # Reproducible Task 04 data cleaning pipeline
│   ├── eda.py                         # Reproducible Task 05 exploratory data analysis
│   ├── feature_engineering.py         # Task 06 feature schema and deterministic grouping
│   ├── data_split.py                  # Task 06 group-aware & chronological split pipeline
│   ├── training_utils.py              # Shared split loading, metrics, and persistence helpers
│   ├── train_baseline.py              # Task 07 Linear Regression (& Ridge comparison)
│   ├── train_catboost.py              # Task 08 CatBoostRegressor training
│   ├── tune_model.py                  # Task 09 bounded 10-trial CatBoost tuning
│   ├── evaluate_models.py             # Task 10 evaluation, subgroups, charts, and persistence
│   ├── train_models.py                # Single CLI entry point for Tasks 07–10
│   ├── coverage_metadata.py           # Task 11 aggregate training coverage builder & lookup
│   ├── input_validation.py            # Task 11 strict 11-feature prediction input contract
│   ├── model_loader.py                # Task 11 SHA-256 verified cached native CatBoost loader
│   └── inference.py                   # Task 11 reusable inference service & CLI smoke test
├── tests/
│   ├── test_data_audit.py             # Unit tests for dataset quality audit
│   ├── test_preprocessing.py          # Unit tests for preprocessing pipeline
│   ├── test_eda.py                    # Unit tests for exploratory data analysis
│   ├── test_feature_engineering.py    # Unit tests for feature schema and grouping
│   ├── test_data_split.py             # Unit tests for group-aware & chronological splits
│   ├── test_model_training.py         # Unit tests for training, transforms, and reload
│   ├── test_model_evaluation.py       # Unit tests for metrics, group isolation, and subgroups
│   ├── test_input_validation.py       # Unit tests for Task 11 input validation contract
│   ├── test_inference.py              # Unit & integration tests for loader, coverage, inference
│   └── test_app.py                    # Tasks 12–15 Streamlit AppTest integration tests
├── app.py               # Streamlit multi-page application entry point
├── PROJECT_STATUS.md    # Incremental task progress and validation log
├── README.md            # Project documentation
├── requirements.txt     # Direct project dependencies
└── .gitignore           # Git exclusion rules
```

## Local Setup Instructions

### 1. Clone or Open the Repository

```powershell
cd path\to\LankaAuto-AI
```

### 2. Create and Activate a Virtual Environment

Using Python 3.12 (recommended for dependency compatibility):

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If Python 3.12 is installed outside the `py` launcher, invoke its full executable path to create `.venv`.)*

**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Run the Reproducible Data, Training, Inference Smoke Test, and Test Suite

```powershell
python -m src.data_audit
python -m src.preprocessing
python -m src.eda
python -m src.data_split
python -m src.train_models
python -m src.coverage_metadata
python -m src.inference --demo
pytest -v
```

### 5. Run the Streamlit Application

```powershell
streamlit run app.py
```

## Current Limitations

- **Development Stage:** Tasks 01–16 and Task 17 deployment artifact preparation (`models/catboost_model.cbm` and `models/training_coverage.json` enabled in `.gitignore` per project owner's academic deployment decision, `reports/deployment_guide.md`, and `reports/production_verification_checklist.md`) are complete. Public deployment on Streamlit Community Cloud and Task 18 live URL verification remain pending manual push and cloud launch.
- **Historical Listing Prices Only:** Listings span `2024-12-03` to `2025-02-05` (`64` days) and represent seller-posted asking prices rather than current 2026 market transaction prices.
- **No Genuine Odometer Mileage:** `Millage(KM)` was excluded because it was an exact deterministic function of `YOM` (`(2025 - YOM) * 11,000`, `r = -1.0`).
- **Unseen Rare Models:** `10.23%` of test rows contain `brand_model` pairs unseen in the 7,846-row refit training set (CatBoost MAE `11.51` vs `5.56` on seen models); the Price Estimator emits explicit `Rare` / `Unseen` coverage warnings without fabricating confidence scores.
- **Dataset & Deployment Governance:** Upstream redistribution permissions from Ikman.lk and Riyasewana.com remain unverified and no third-party legal clearance has been obtained; all raw, cleaned, and split CSV files (plus `models/baseline_linear_pipeline.joblib`) remain strictly excluded from Git. The project owner has elected to include `models/catboost_model.cbm` and `models/training_coverage.json` for academic Streamlit Community Cloud deployment while acknowledging this licensing uncertainty. Model outputs remain on the original dataset scale; UI display converts values to LKR (`× 100,000`) and Lakhs under the documented working assumption that source prices are in LKR lakhs (pending publisher confirmation).
