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
- **Verified Local File:** `data/raw/car_price_dataset.csv` (`9,788` rows × `17` columns, `1,401,533` bytes; excluded from Git)
- **Target Variable:** `Price` (vehicle **listing price**, not confirmed transaction or selling price; unit verification pending Task 03)
- **License & Governance Status:** Declared **MIT** on Kaggle (confirmed via project owner screenshot), while original marketplace redistribution permissions remain **unverified**. Raw and unverified processed datasets are excluded from Git tracking.
- **Documentation:** See `data/DATA_CARD.md`, `data/SOURCES.md`, `data/LICENSE_NOTICE.md`, `data/dataset_metadata.json`, and `reports/dataset_acquisition.md`.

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
├── models/                      # Serialized model artifacts (excluded from Git by default)
├── notebooks/                   # Exploratory data analysis and experimentation notebooks
├── reports/
│   ├── figures/                 # Generated charts and report figures
│   └── dataset_acquisition.md   # Task 02 acquisition and verification report
├── src/                 # Modular Python source code
├── tests/               # Automated unit and integration tests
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

### 4. Run the Streamlit Application

```powershell
streamlit run app.py
```

## Current Limitations

- **Development Stage:** Tasks 01 and 02 are complete (environment setup, dataset acquisition, and license documentation). Data quality auditing, preprocessing, and modeling have not started.
- **Dataset & Licensing:** `data/raw/car_price_dataset.csv` is acquired locally and verified with `pandas`, with a declared MIT license on Kaggle. However, upstream redistribution permissions from Ikman.lk and Riyasewana.com have not been independently verified, so raw and unverified processed datasets remain excluded from Git.
- **Unresolved Data Questions:** Exact `Price` units/scaling and vehicle `Condition` scope (`USED`, `NEW`, or Reconditioned) require formal auditing in Task 03.
- **No Trained Models:** Neither the Linear Regression baseline nor the CatBoost Regressor has been trained yet. `app.py` currently displays an honest initial status page without generating predictions.
