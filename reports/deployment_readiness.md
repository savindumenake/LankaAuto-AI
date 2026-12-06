# Deployment Readiness Review — LankaAuto AI (Tasks 11, 17–18)

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Target Platform:** Streamlit Community Cloud  
**Live Application URL:** https://lankaauto-ai.streamlit.app/  
**GitHub Repository:** https://github.com/savindumenake/LankaAuto-AI  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)

---

## 1. Artifact Inventory, Sizes, and Integrity

| Artifact | Path | Size | SHA-256 | Current Git Status | Required at Runtime? |
|---|---|---:|---|---|---|
| Selected CatBoost Model | `models/catboost_model.cbm` | `5,626,500` bytes (~5.37 MiB) | `301868837DCC9369FE39B375D7A55F5606A4F2894375D1B34401119CB22AA905` | Tracked on `main` (`!models/catboost_model.cbm`) | **Yes** |
| Baseline Linear Pipeline | `models/baseline_linear_pipeline.joblib` | `38,643` bytes (~37.7 KiB) | `712F8EC614B93720C01C28AE94E2E9F1EF479002DB4F4A12FE172D11401D5363` | Ignored (`models/*`) | No (academic comparison only) |
| Model Metadata | `models/model_metadata.json` | `3,964` bytes | `336D2A8A8AE1B57779467767B58DAFFD75C50ADA54B45EAD86CA9EEF7903B470` | Tracked (`!models/model_metadata.json`) | **Yes** |
| Feature Schema | `models/feature_schema.json` | `6,669` bytes | `6BD3808D03CB6F00C715E4FF7D471B412D4824D71C34919DA474BB3896BE919B` | Tracked (`!models/feature_schema.json`) | **Yes** |
| Training Coverage Metadata | `models/training_coverage.json` | `301,788` bytes (~294.7 KiB) | `A3D8053B62C7A5EB82EF667B394FB7D88078BCECB9EDF221D6446534596AB7A0` | Tracked (`!models/training_coverage.json`) | **Yes** (for UI dropdowns & year/model warnings) |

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

Because `models/catboost_model.cbm` (`5.37 MiB`) and `models/training_coverage.json` (`80.9 KiB`) total only **~5.45 MiB** (far below GitHub's 100 MB file limit) and contain **zero row-level listings, prices, or PII**:

1. **Recommended Minimal Approach (Once Explicitly Approved by Project Owner / Lecturer):**
   - Use **explicitly reviewed repository inclusion** by adding `!models/catboost_model.cbm` and `!models/training_coverage.json` to `.gitignore` and deploying directly from GitHub to Streamlit Community Cloud.
   - This avoids unnecessary external object storage infrastructure and secrets management while keeping raw (`data/raw/*`) and processed (`data/processed/*`) CSV files strictly excluded from Git.
2. **Governance Caveat:** Derived artifacts are **not automatically exempt** from upstream marketplace terms of service (Ikman.lk / Riyasewana.com), and private hosting does **not** by itself resolve licensing obligations. Do **not** add `.gitignore` exceptions or publish artifacts until explicit owner/lecturer approval is confirmed. See `reports/dataset_publication_review.md` and `reports/dataset_publication_checklist.md`.

---

## 5. Deployment Status & Remaining Governance Notes

1. **Public Deployment Live (Task 17–18):** Deployed on Streamlit Community Cloud at **https://lankaauto-ai.streamlit.app/** from `savindumenake/LankaAuto-AI` (`main` @ `1e1eaa7`). Project owner screenshots confirm all four cloud-hosted pages render cleanly. Automated Chrome DevTools browser checks could not run in the local environment (`DevToolsActivePort` unavailable); see `reports/production_verification_checklist.md` for verified vs. pending manual checks.
2. **Upstream Licensing Uncertainty (Acknowledged):** Original marketplace (Ikman.lk / Riyasewana.com) redistribution rights have not been independently verified and no third-party legal clearance has been obtained. The project owner elected to proceed with academic deployment of the derived model and aggregate coverage metadata while keeping all raw, cleaned, and split CSV files strictly excluded from Git and refraining from independent dataset republication.
3. **Unverified Price Unit:** Model outputs remain in original dataset units; UI display formats values in LKR (`× 100,000`) and Lakhs under the documented working assumption with explicit disclosure.
