# Deployment Readiness Review — LankaAuto AI (Task 11)

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Target Platform:** Streamlit Community Cloud  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)

---

## 1. Artifact Inventory, Sizes, and Integrity

| Artifact | Path | Size | SHA-256 | Current Git Status | Required at Runtime? |
|---|---|---:|---|---|---|
| Selected CatBoost Model | `models/catboost_model.cbm` | `5,626,500` bytes (~5.37 MiB) | `301868837DCC9369FE39B375D7A55F5606A4F2894375D1B34401119CB22AA905` | Ignored (`models/*`) | **Yes** |
| Baseline Linear Pipeline | `models/baseline_linear_pipeline.joblib` | `38,643` bytes (~37.7 KiB) | `712F8EC614B93720C01C28AE94E2E9F1EF479002DB4F4A12FE172D11401D5363` | Ignored (`models/*`) | No (academic comparison only) |
| Model Metadata | `models/model_metadata.json` | `3,964` bytes | Tracked JSON | Tracked (`!models/model_metadata.json`) | **Yes** |
| Feature Schema | `models/feature_schema.json` | `6,669` bytes | Tracked JSON | Tracked (`!models/feature_schema.json`) | **Yes** |
| Training Coverage Metadata | `models/training_coverage.json` | Aggregate JSON | Local-only | Ignored (`models/*`) | **Yes** (for UI dropdowns & warnings) |

---

## 2. Runtime Compatibility & Dependency Review

- **Python Runtime:** Verified on `Python 3.12.7` (Streamlit Community Cloud supports Python 3.12 via `runtime.txt` or cloud settings).
- **Portable Paths:** All inference modules use `pathlib.Path` relative to `PROJECT_ROOT` with zero Windows-specific paths.
- **No Dataset / Training Dependency at Startup:** Runtime inference (`src/inference.py`, `src/model_loader.py`, `src/input_validation.py`, `src/coverage_metadata.py`) requires **no** raw CSVs, **no** processed CSVs, and **no** model training at startup.
- **Dependency Footprint:** `requirements.txt` contains only the 10 direct packages (`pandas`, `numpy`, `scikit-learn`, `catboost`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `joblib`, `pytest`), all compatible with Python 3.12 wheels on Linux (Streamlit Community Cloud).

---

## 3. Minimal Deployment Bundle

For Streamlit Community Cloud deployment (Tasks 12–15), the application needs ONLY:

- `app.py`, `.streamlit/config.toml`, `requirements.txt`
- `ui/__init__.py`, `ui/components.py`, `ui/overview.py`, `ui/price_estimator.py`, `ui/model_performance.py`, `ui/dataset_methodology.py`
- `src/__init__.py`, `src/feature_engineering.py`, `src/training_utils.py`, `src/input_validation.py`, `src/coverage_metadata.py`, `src/model_loader.py`, `src/inference.py`
- `models/feature_schema.json`, `models/model_metadata.json`
- `models/catboost_model.cbm` (~5.37 MiB) and `models/training_coverage.json` *(subject to artifact distribution & licensing review below)*
- Read-only dashboard display artifacts: `reports/preprocessing_metrics.json`, `reports/data_split_metrics.json`, `reports/model_metrics.json`, `reports/tuning_results.json`, and `reports/figures/*.png`

Raw datasets (`data/raw/*`), processed splits (`data/processed/*`), training scripts, and unit tests are **not** required at runtime.

---

## 4. Proposed Artifact Distribution Strategy for Streamlit Community Cloud

Because `models/catboost_model.cbm` (~5.37 MiB) and `models/training_coverage.json` are currently excluded by `.gitignore`:

1. **Recommended Option A (Private/Access-Controlled Artifact Download at Startup — Preferred if Upstream Rights Remain Unverified):**
   - Host `catboost_model.cbm` and `training_coverage.json` in a private GitHub Release asset or private object storage bucket.
   - Store the access token and artifact URLs in **Streamlit Community Cloud Secrets** (`.streamlit/secrets.toml`, never committed).
   - On cold start (cached via `@st.cache_resource`), download missing artifacts to a local cache directory and verify their SHA-256 checksums against tracked `models/model_metadata.json` before loading.
2. **Option B (Explicitly Tracked Deployment Artifacts — Only After Academic/Licensing Review):**
   - If the module instructor/project owner confirms that a trained model binary (`5.37 MiB`, well under GitHub's 100 MB limit) and aggregate category lists (`training_coverage.json`, containing zero rows or prices) are permissible to include in the submission repository, add explicit `.gitignore` exceptions (`!models/catboost_model.cbm` and `!models/training_coverage.json`).

---

## 5. Remaining Deployment & Governance Blockers

1. **Upstream Redistribution Review:** Original marketplace (Ikman.lk / Riyasewana.com) terms of service have not been independently verified; trained models and derived category lists must not be assumed automatically free of redistribution concerns without review.
2. **Unverified Price Unit:** The UI must display predictions strictly in `"original dataset units"` (not LKR/lakhs) unless publisher confirmation is obtained.
3. **Public Deployment Pending (Tasks 16–18):** The 4-page Streamlit application (`app.py` + `ui/`) is implemented and verified locally (`35` pytest tests passing), but has not yet been publicly deployed to Streamlit Community Cloud.
