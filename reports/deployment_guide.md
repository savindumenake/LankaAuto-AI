# Streamlit Community Cloud Deployment Guide — LankaAuto AI (Task 17)

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Target Repository:** https://github.com/savindumenake/LankaAuto-AI (`savindumenake/LankaAuto-AI`)  
**Deployment Branch:** `main`  
**Main Application Entry Point:** `app.py`  
**Target Python Version:** `3.12` (verified locally on `Python 3.12.7`)  
**Live Application URL:** https://lankaauto-ai.streamlit.app/  
**Deployment Portal:** https://share.streamlit.io/

> **Deployment & Governance Notice:** On `2026-12-06`, the project owner elected to proceed with academic Streamlit Community Cloud deployment using `models/catboost_model.cbm` and `models/training_coverage.json`, acknowledging that upstream marketplace (Ikman.lk / Riyasewana.com) redistribution rights remain unverified and no third-party legal clearance has been obtained. Raw, cleaned, and split CSV datasets remain strictly excluded from Git. The application is now **live at https://lankaauto-ai.streamlit.app/** (`main` @ `1e1eaa7`). See `reports/production_verification_checklist.md` for Task 18 verification status.

---

## 1. Verified Runtime Dependencies (`requirements.txt`, `pip check` Passed)

Zero Windows-specific packages; verified compatible with Python `3.12.7`:

| Package | Verified Local Version | Role |
|---|---:|---|
| `streamlit` | `1.68.0` | Web application runtime |
| `catboost` | `1.2.10` | Native `.cbm` CatBoostRegressor inference |
| `pandas` | `3.1.2` | Tabular input & display tables |
| `numpy` | `2.5.5` | Numerical operations & nonnegative policy |
| `scikit-learn` | `1.9.1` | Shared metrics/utilities compatibility |
| `matplotlib` | `3.11.2` | Evaluation/EDA module compatibility |
| `seaborn` | `0.13.2` | Evaluation/EDA module compatibility |
| `plotly` | `7.2.0` | Visualization dependency |
| `joblib` | `1.6.0` | Utility module compatibility |
| `pytest` | `9.2.0` | Automated verification suite |

---

## 2. Minimal Runtime File Manifest (36 Files, Zero Dataset CSVs)

- **App & Config (3):** `app.py`, `requirements.txt`, `.streamlit/config.toml`
- **UI Package (6):** `ui/__init__.py`, `ui/components.py`, `ui/overview.py`, `ui/price_estimator.py`, `ui/model_performance.py`, `ui/dataset_methodology.py`
- **Inference Source (7):** `src/__init__.py`, `src/feature_engineering.py`, `src/training_utils.py`, `src/input_validation.py`, `src/coverage_metadata.py`, `src/model_loader.py`, `src/inference.py`
- **Model & Schema Artifacts (4):**
  - `models/catboost_model.cbm` (`5,626,500` bytes / `5.37 MiB`, SHA-256: `301868837DCC9369FE39B375D7A55F5606A4F2894375D1B34401119CB22AA905`) *(allowed via `.gitignore`)*
  - `models/training_coverage.json` (`82,816` bytes / `80.9 KiB`, SHA-256: `1DD91096A07BF59BFAA145021B0FE288F32B0F00326F3C5CABF739E2FFBFB8A3`) *(allowed via `.gitignore`)*
  - `models/feature_schema.json` (`6,669` bytes, SHA-256: `6BD3808D03CB6F00C715E4FF7D471B412D4824D71C34919DA474BB3896BE919B`)
  - `models/model_metadata.json` (`3,964` bytes, SHA-256: `336D2A8A8AE1B57779467767B58DAFFD75C50ADA54B45EAD86CA9EEF7903B470`)
- **Read-Only Display Metrics & Charts (16):** `reports/preprocessing_metrics.json`, `reports/data_split_metrics.json`, `reports/model_metrics.json`, `reports/tuning_results.json`, and 12 aggregate PNG charts under `reports/figures/`.
- **Strictly Excluded:** `data/raw/*`, `data/processed/*`, `models/baseline_linear_pipeline.joblib`, `.venv/`, `.env`, `.streamlit/secrets.toml`.

---

## 3. Step-by-Step Manual Deployment Procedure

### Step 1 — Prepare Runtime Artifacts (ONLY After Distribution Clearance)

Add these two lines immediately below `!models/model_metadata.json` in `.gitignore`:

```gitignore
!models/catboost_model.cbm
!models/training_coverage.json
```

Verify that **no** CSVs or secrets are staged:

```bash
git status --short
```

### Step 2 — Commit on `feat/deployment`

```bash
git add .gitignore reports/deployment_guide.md reports/production_verification_checklist.md reports/deployment_readiness.md PROJECT_STATUS.md README.md models/catboost_model.cbm models/training_coverage.json
git commit -m "chore(deploy): prepare Streamlit Community Cloud deployment artifacts and guides"
git push origin feat/deployment
```

### Step 3 — Merge `feat/deployment` into `develop`

```bash
git switch develop
git pull --ff-only origin develop
git merge --no-ff feat/deployment -m "merge: integrate Tasks 17-18 deployment preparation"
git push origin develop
```

### Step 4 — Merge Verified `develop` into `main`

```bash
git switch main
git pull --ff-only origin main
git merge --no-ff develop -m "release: deploy LankaAuto AI to Streamlit Community Cloud"
git push origin main
```

### Step 5 — Deploy on Streamlit Community Cloud

1. Open **https://share.streamlit.io/** and sign in with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Configure deployment settings:
   - **Repository:** `savindumenake/LankaAuto-AI`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** `lankaauto-ai`
4. Open **Advanced settings** and select **Python version: `3.12`**.
5. Click **Deploy** and wait for dependency installation (`requirements.txt`) and app startup.
6. Click **Manage app** (bottom right) to inspect build and runtime logs.
7. Once live, copy the actual public URL, complete `reports/production_verification_checklist.md`, and record the verified public URL in `README.md` and `PROJECT_STATUS.md`.

---

## 4. Troubleshooting Common Deployment Issues

- **`FileNotFoundError: Trained CatBoost model artifact not found`:** Confirm `models/catboost_model.cbm` and `models/training_coverage.json` are committed and pushed on `main` (not ignored by `.gitignore`).
- **`ValueError: CatBoost model SHA-256 verification failed`:** Ensure `models/catboost_model.cbm` was not corrupted by Git line-ending conversion (add `*.cbm binary` to `.gitattributes` if needed) and matches `models/model_metadata.json`.
- **Dependency build failure on Linux:** Verify Python `3.12` is selected in Advanced settings (avoid Python `3.13`/`3.14` where prebuilt `catboost` wheels may be unavailable).
- **Missing charts on Dashboard/Methodology pages:** Confirm all 12 PNG files under `reports/figures/` are committed on `main`.
