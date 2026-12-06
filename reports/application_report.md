# Streamlit Application Implementation Report — Tasks 12–15

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Branch:** `feat/streamlit-application`  
**Launch Command:** `streamlit run app.py` (Local URL: `http://localhost:8501`)

---

## 1. Application Architecture

The application follows a clean, modular separation between Streamlit presentation (`app.py`, `ui/`) and the verified ML inference layer (`src/`):

- **`app.py`:** Entry point configuring wide responsive layout, restrained navy/white/grey theme (`.streamlit/config.toml`), sidebar navigation bound to `st.session_state["active_page"]`, and page dispatch.
- **`ui/components.py`:** Portable `pathlib`-based cached JSON/coverage loaders (`@st.cache_data`), verified model cache helper, restrained coverage status banners, mandatory disclaimers, and safe PNG figure display.
- **`ui/overview.py`:** Product identity, primary CTA button to the Price Estimator, dynamically loaded verified project metrics (`9,788` raw, `9,273` cleaned, `47` brands, `7,846` training population, `11` features, `0.9262` CatBoost test R²), 6-stage workflow summary, and key limitations.
- **`ui/price_estimator.py`:** Logically grouped 11-feature form with dynamic brand-dependent model selection (`models/training_coverage.json`), custom/unseen brand/model/town entry, explicit `"Estimate Listing Price"` submission calling `src.inference.predict_vehicle_price()`, coverage badge (`Common` / `Rare` / `Unseen`), warnings, and mandatory historical & unverified-unit disclaimers.
- **`ui/model_performance.py`:** Held-out test KPI cards (`n = 1,427`), Linear Regression vs. CatBoost comparison table, metric definitions, all 5 existing evaluation PNG charts, seen/rare/unseen subgroup breakdown, secondary chronological evaluation (`chrono_train` `7,360` → `chrono_test` `1,585`, 3-day window caveat), and 10-trial hyperparameter tuning summary.
- **`ui/dataset_methodology.py`:** Kaggle provenance link, cleaning reconciliation (`9,788` → `9,273`), removed deterministic mileage explanation, 11-feature schema table, group-aware split summary (`6,440` / `1,406` / `1,427`), aggregate EDA charts, and known limitations.

---

## 2. Verification Summary

- **Automated Integration & Unit Tests (`pytest -v`):** `36 passed` across all 10 test modules, including 6 tests in `tests/test_app.py` verifying LKR/Lakhs display formatting (`142.61` → `LKR 14,261,000` / `142.61 Lakhs`), Overview CTA, all 4 pages, dependent brand→model switching (`TOYOTA` → `SUZUKI`), real CatBoost prediction (`LKR 7,869,160` / `78.69 Lakhs` for `TOYOTA VITZ`, 2016), model caching (`cache_info().hits >= 1`), unseen model warning, invalid input rejection, and missing model error handling without fake predictions.
- **Display Currency Policy:** Original model predictions and evaluation metrics are preserved unchanged; UI display converts values via `prediction × 100,000` (`LKR`) alongside `Lakhs` with the explicit disclosure `"Currency conversion assumes the source dataset expresses prices in LKR lakhs."` and the preserved historical market data disclaimer. `R²` and `MAPE` are not converted.
- **Live HTTP Server Smoke Test:** `streamlit run app.py --server.headless true --server.port 8503` returned HTTP `200 ok` on `/_stcore/health` and HTTP `200` on `/`.
- **Browser Visual Verification Note:** Interactive Chrome desktop/mobile viewport inspection was not executed inside the sandboxed test environment. Manual verification instructions:
  1. Run `.\.venv\Scripts\streamlit.exe run app.py` from the project root and open `http://localhost:8501`.
  2. Check desktop (`1440×900`) and mobile (`390×844` via browser DevTools) layouts across all four sidebar pages and test an estimate on the Price Estimator page.
- **Runtime Independence:** Verified that `app.py` requires no raw or processed CSVs and runs no training at startup.
