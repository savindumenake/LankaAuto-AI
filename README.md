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
- **Documentation:** See `data/DATA_CARD.md`, `data/SOURCES.md`, `data/LICENSE_NOTICE.md`, `data/dataset_metadata.json`, `models/feature_schema.json`, `reports/dataset_acquisition.md`, `reports/dataset_quality_audit.md`, `reports/preprocessing_report.md`, `reports/eda_report.md`, and `reports/data_split_report.md`.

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
├── .streamlit/          # Streamlit configuration (secrets excluded from Git)
├── data/
│   ├── raw/                     # Raw datasets (excluded from Git via .gitignore)
│   ├── processed/               # Processed datasets (excluded from Git until verified)
│   ├── DATA_CARD.md             # Dataset overview, schema, limitations, open questions
│   ├── LICENSE_NOTICE.md        # Declared MIT license and unverified upstream rights
│   ├── SOURCES.md               # Kaggle source, original marketplaces, attribution
│   └── dataset_metadata.json    # Machine-readable checksum, schema, and provenance
├── models/
│   └── feature_schema.json            # Task 06 11-feature schema (binaries excluded from Git)
├── notebooks/                         # Exploratory data analysis and experimentation notebooks
├── reports/
│   ├── figures/                       # Generated EDA charts (7 static PNGs)
│   ├── dataset_acquisition.md         # Task 02 acquisition and verification report
│   ├── dataset_quality_audit.md       # Task 03 human-readable quality audit report
│   ├── dataset_quality_metrics.json   # Task 03 machine-readable audit metrics
│   ├── preprocessing_report.md        # Task 04 cleaning and preprocessing report
│   ├── preprocessing_metrics.json     # Task 04 machine-readable preprocessing metrics
│   ├── eda_report.md                  # Task 05 exploratory data analysis report
│   ├── eda_metrics.json               # Task 05 machine-readable EDA metrics
│   ├── data_split_report.md           # Task 06 feature schema and leakage-aware split report
│   └── data_split_metrics.json        # Task 06 machine-readable split and coverage metrics
├── src/
│   ├── data_audit.py                  # Reproducible Task 03 dataset quality audit
│   ├── preprocessing.py               # Reproducible Task 04 data cleaning pipeline
│   ├── eda.py                         # Reproducible Task 05 exploratory data analysis
│   ├── feature_engineering.py         # Task 06 feature schema and deterministic grouping
│   └── data_split.py                  # Task 06 group-aware & chronological split pipeline
├── tests/
│   ├── test_data_audit.py             # Unit tests for dataset quality audit
│   ├── test_preprocessing.py          # Unit tests for preprocessing pipeline
│   ├── test_eda.py                    # Unit tests for exploratory data analysis
│   ├── test_feature_engineering.py    # Unit tests for feature schema and grouping
│   └── test_data_split.py             # Unit tests for group-aware & chronological splits
├── app.py               # Streamlit application entry point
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

### 4. Run the Reproducible Data, EDA, Split Pipelines, and Tests

```powershell
python -m src.data_audit
python -m src.preprocessing
python -m src.eda
python -m src.data_split
pytest -v
```

### 5. Run the Streamlit Application

```powershell
streamlit run app.py
```

## Current Limitations

- **Development Stage:** Tasks 01–06 are complete (environment setup, dataset acquisition/license documentation, quality audit, cleaning/preprocessing, EDA, and feature schema/leakage-aware data splitting). Model training (Tasks 07–10) has not started.
- **Historical Listing Prices Only:** Listings span `2024-12-03` to `2025-02-05` (`64` days) and represent seller-posted asking prices rather than current market transaction prices.
- **No Genuine Odometer Mileage:** `Millage(KM)` was excluded because it was an exact deterministic function of `YOM` (`(2025 - YOM) * 11,000`, `r = -1.0`).
- **Unseen Rare Models:** `10.81%` of validation rows and `11.07%` of test rows contain `brand_model` pairs unseen in training (`81.44%` training coverage), requiring `handle_unknown="ignore"`, native categorical handling in CatBoost, and future UI low-confidence warnings.
- **Dataset & Licensing:** Upstream redistribution permissions from Ikman.lk and Riyasewana.com remain unverified, so raw, cleaned, and split CSV files stay excluded from Git. `price` units remain unverified and unconverted.
- **No Trained Models:** Neither the Linear Regression baseline nor the CatBoost Regressor has been trained yet. `app.py` currently displays an honest initial status page without generating predictions.
