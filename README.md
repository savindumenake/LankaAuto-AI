# LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System

## Project Objective

**LankaAuto AI** is a supervised machine learning project aimed at predicting used vehicle listing prices in Sri Lanka using a real local dataset. The system is designed to progress incrementally from data validation and exploratory analysis to baseline and advanced regression modeling, concluding with an interactive web application deployed on Streamlit Community Cloud.

## Academic Context

- **Module:** CM3720 Machine Learning (Individual Continuous Assessment)
- **Problem Formulation:** Supervised Regression (predicting continuous vehicle listing prices)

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
│   ├── raw/             # Raw datasets (excluded from Git until licensing is verified)
│   └── processed/       # Processed datasets (excluded from Git until verified)
├── models/              # Serialized model artifacts (excluded from Git by default)
├── notebooks/           # Exploratory data analysis and experimentation notebooks
├── reports/
│   └── figures/         # Generated charts and report figures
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

- **Development Stage:** Only Task 01 (project initialization and development environment setup) has been implemented.
- **Dataset & Licensing:** The local Sri Lankan used vehicle dataset and its redistribution license have not yet been verified. Raw and unverified processed datasets are excluded via `.gitignore` and must not be committed until licensing is confirmed.
- **No Trained Models:** Neither the Linear Regression baseline nor the CatBoost Regressor has been trained yet. `app.py` currently displays an honest initial status page without generating predictions.
