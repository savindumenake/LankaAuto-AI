# Project Status — LankaAuto AI

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Last Updated:** 2026-12-05  
**Current Phase:** Task 01 Complete (Project Initialization and Development Environment Setup)

---

## 1. Completed Work

### Task 01: Project Initialization and Development Environment Setup
- Inspected workspace (`c:\Users\USER\Desktop\LankaAuto-AI`), installed Python runtimes (`3.12.7` and `3.14.4`), and Git (`2.53.0.windows.1`).
- Initialized a dedicated local Git repository in `c:\Users\USER\Desktop\LankaAuto-AI` (isolating the project from an unrelated `.git` directory found in a parent user directory).
- Created a Python `3.12.7` virtual environment at `.venv/`.
- Created the minimal modular directory structure:
  - `data/raw/` (`.gitkeep`)
  - `data/processed/` (`.gitkeep`)
  - `notebooks/` (`.gitkeep`)
  - `src/` (`__init__.py`)
  - `models/` (`.gitkeep`)
  - `reports/figures/` (`.gitkeep`)
  - `tests/` (`__init__.py`)
  - `.streamlit/` (`.gitkeep`)
- Created `requirements.txt` with only the 10 required direct dependencies and installed them into `.venv/`.
- Created `.gitignore` excluding `.venv/`, Python caches, secrets (`.env`, `.streamlit/secrets.toml`), raw datasets (`data/raw/*`), unverified processed datasets (`data/processed/*`), trained model binaries (`models/*`), and CatBoost temporary directories (`catboost_info/`).
- Created a minimal placeholder Streamlit application (`app.py`) presenting the project name and honest initial development status without generating fake predictions.
- Created `README.md` and `PROJECT_STATUS.md`.
- Verified dependency compatibility, Python imports, `AppTest` execution, and a live Streamlit server health check.

---

## 2. Technical Decisions

1. **Python 3.12.7 Selected Over Python 3.14.4:** Although `py` defaulted to Python `3.14.4`, Python `3.12.7` was found installed locally and selected for `.venv` to guarantee stable prebuilt binary wheel support for `catboost`, `scikit-learn`, `pandas`, `numpy`, and `streamlit` (and compatibility with Streamlit Community Cloud).
2. **Local Git Initialization:** Initial inspection showed `git status` traversing up to an unrelated `.git` in `C:\Users\USER\`. Running `git init` directly inside `LankaAuto-AI` establishes a clean, isolated repository without modifying any parent history.
3. **Strict Data & Secrets Exclusion:** Because the local dataset and its redistribution license have not yet been verified, `data/raw/*` and `data/processed/*` (except `.gitkeep`) are excluded in `.gitignore` to prevent accidental commits of unverified data.
4. **Minimal Dependency Surface:** `requirements.txt` contains only the 10 specified direct dependencies (`pandas`, `numpy`, `scikit-learn`, `catboost`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `joblib`, `pytest`), avoiding unnecessary abstractions or extra packages.

---

## 3. Validation Results

| Check | Result | Details |
|---|---|---|
| Virtual Environment | Passed | `.venv\Scripts\python.exe` reports `Python 3.12.7` |
| Dependency Compatibility (`pip check`) | Passed | `No broken requirements found.` |
| Package Imports | Passed | `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `catboost 1.2.10`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `plotly 7.2.0`, `streamlit 1.68.0`, `joblib 1.6.0`, `pytest 9.2.0` |
| Streamlit `AppTest` | Passed | `AppTest.from_file('app.py').run()` completed with zero exceptions; rendered title `LankaAuto AI` and honest status banner |
| Streamlit Server Smoke Test | Passed | `streamlit run app.py --server.headless true --server.port 8502` returned HTTP `200 ok` on `/_stcore/health` and shut down cleanly |

---

## 4. Pending Work

- Dataset acquisition, schema inspection, and redistribution license verification.
- Exploratory Data Analysis (EDA) and data quality assessment.
- Data cleaning, feature engineering, and train/validation/test split pipeline.
- Baseline modeling (Linear Regression) and evaluation metrics.
- Advanced modeling (CatBoost Regressor), hyperparameter tuning, and comparison against baseline.
- Model serialization (`joblib`) and integration into `app.py`.
- Automated tests (`pytest`) and deployment to Streamlit Community Cloud.

---

## 5. Next Task

**Task 02 (Pending User Instruction):** Dataset Acquisition, Licensing Verification, and Initial Data Inspection. Do not proceed until explicitly instructed.
