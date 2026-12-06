# Production Verification Checklist — LankaAuto AI (Task 18)

**Deployment Status:** Live on Streamlit Community Cloud (`main` @ `1e1eaa7`)  
**Public URL:** https://lankaauto-ai.streamlit.app/  
**GitHub Repository:** https://github.com/savindumenake/LankaAuto-AI  
**Verification Date:** 2026-12-06  

> **Verification Evidence & Honesty Notice:**
> - **Owner-Provided Cloud Evidence:** The project owner confirmed deployment at `https://lankaauto-ai.streamlit.app/` and provided screenshots confirming that all four cloud-hosted application pages (`Overview`, `Price Estimator`, `Model Performance`, and `Dataset & Methodology`) render successfully on Streamlit Community Cloud.
> - **Local Automated Verification:** An isolated 36-file deployment simulation (zero `data/` directory) and the full `pytest` suite (`36 passed`) verified `AppTest` rendering across all 4 pages, real CatBoost prediction (`TOYOTA VITZ` 2016 → `LKR 7,869,160` / `78.69 Lakhs`), unseen/invalid input handling, SHA-256 checksum verification, and mandatory disclosures.
> - **Automated Live-Browser Tool Limitation:** Automated Chrome DevTools browser verification against `https://lankaauto-ai.streamlit.app/` could not execute in this environment because Chrome remote debugging was unavailable (`DevToolsActivePort` ENOENT). Therefore, live-cloud interactive and viewport checks not directly evidenced by the owner's page-render screenshots remain **unchecked (`[ ]`)** below and have **not** been fabricated.

---

## 1. Public Accessibility & Security

- [x] **Cloud Deployment Live:** Public URL `https://lankaauto-ai.streamlit.app/` deployed from `savindumenake/LankaAuto-AI` (`main`, `app.py`, Python `3.12`) and confirmed rendering by project owner screenshots.
- [ ] **Incognito Public Access (Manual Check):** Open `https://lankaauto-ai.streamlit.app/` in an incognito/private browser window to confirm zero authentication prompts.
- [x] **No Secrets or Raw Datasets in Deployed Repo:** Verified via `git check-ignore` and commit `1e1eaa7` that `data/raw/*`, `data/processed/*`, `models/baseline_linear_pipeline.joblib`, `.env`, and `.streamlit/secrets.toml` are excluded from Git.
- [x] **Zero CSV / Training Dependency at Startup:** Verified by isolated 36-file deployment simulation (zero `data/` directory) and successful cloud page rendering (`Overview`, `Price Estimator`, `Model Performance`, `Dataset & Methodology`).
- [x] **SHA-256 Model Integrity Enforcement:** `src/model_loader.py` enforces SHA-256 check on `models/catboost_model.cbm` (`30186883…22AA905`) on startup; verified in `pytest` and isolated simulation, and implied by successful cloud startup without exception.

---

## 2. Four-Page Navigation & Content (Cloud-Hosted)

- [x] **Overview:** Confirmed rendering on Streamlit Community Cloud via project owner screenshot (displays verified dataset/model KPIs and navigation).
- [x] **Price Estimator:** Confirmed rendering on Streamlit Community Cloud via project owner screenshot (11 canonical vehicle specification inputs).
- [x] **Model Performance:** Confirmed rendering on Streamlit Community Cloud via project owner screenshot (held-out test metrics, comparison tables, and evaluation charts).
- [x] **Dataset & Methodology:** Confirmed rendering on Streamlit Community Cloud via project owner screenshot (provenance, cleaning reconciliation, splits, and aggregate EDA charts).

---

## 3. Live Cloud Prediction, Formatting & Error Handling

*(Verified locally via `tests/test_app.py` and `python -m src.inference --demo`; live-cloud interactive clicks remain unchecked because automated Chrome DevTools could not connect.)*

- [ ] **Live Cloud Common Vehicle (`TOYOTA VITZ`, 2016, 1000cc, Automatic, Petrol, Colombo):** Click `"Estimate Listing Price"` on `https://lankaauto-ai.streamlit.app/` and confirm `LKR 7,869,160` prominently with `78.69 Lakhs` below it and `Common` coverage (`284` records).
- [ ] **Live Cloud Unseen Vehicle (`Custom / Unseen Model...` → `YARIS CROSS HYBRID GR`, 2022):** Confirm finite LKR/Lakhs prediction with explicit `Unseen` coverage warning on the live URL.
- [ ] **Live Cloud Invalid Input (empty custom model name):** Confirm clean validation error and no fake prediction on the live URL.
- [ ] **Live Cloud Mandatory Disclaimers Visible Alongside Prediction:**
  - *"Historical listing price estimate based on data collected from 3 December 2024 to 5 February 2025. This is not a current market valuation."*
  - *"Currency conversion assumes the source dataset expresses prices in LKR lakhs."*
- [x] **Unconverted Metrics (Code & Test Verified):** R² (`0.9262`) and MAPE (`13.88%`) remain unconverted (verified in `ui/model_performance.py`, `ui/overview.py`, and `tests/test_app.py`).

---

## 4. Responsive Layout Verification (Live Cloud)

- [ ] **Desktop Viewport (`1440×900`):** Confirm sidebar brand card, navigation, KPI cards, forms, tables, and charts render without horizontal overflow or clipping on `https://lankaauto-ai.streamlit.app/`.
- [ ] **Mobile Viewport (`390×844` via DevTools or phone):** Confirm sidebar collapses cleanly, columns stack readably, and inputs / `"Estimate Listing Price"` button remain accessible on `https://lankaauto-ai.streamlit.app/`.
