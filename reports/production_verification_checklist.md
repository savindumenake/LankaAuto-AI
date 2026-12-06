# Production Verification Checklist — LankaAuto AI (Task 18)

**Status:** Pending Public Deployment (do not check off production items until the real Streamlit Community Cloud URL is live).  
**Public URL:** *Pending deployment (do not fabricate)*  
**Verification Date:** *Pending*

---

## 1. Public Accessibility & Security

- [ ] Public URL loads over HTTPS without errors.
- [ ] Accessible in an incognito/private browser window without evaluator authentication.
- [ ] Zero secrets, tokens, environment variables, or local file paths exposed in UI or logs.
- [ ] Startup logs confirm zero training execution and zero dependency on `data/raw/` or `data/processed/` CSV files.
- [ ] `models/catboost_model.cbm` passes SHA-256 integrity verification on startup.

---

## 2. Four-Page Navigation & Content

- [ ] **Overview:** Displays `9,788` raw, `9,273` cleaned (`47` brands), `7,846` training population, `11` features, CatBoost test R² `0.9262` (not labeled accuracy), CatBoost test MAE `LKR 616,540` (`6.17 Lakhs`), and working `"Open Price Estimator"` CTA.
- [ ] **Price Estimator:** All 11 canonical features render cleanly with dependent Brand → Model dropdowns (`TOYOTA` → `VITZ`, switching to `SUZUKI` updates models to include `ALTO`, etc.).
- [ ] **Model Performance:** Displays held-out test metrics (`n = 1,427`: CatBoost MAE `LKR 616,540` / `6.17 Lakhs`, RMSE `LKR 1,268,810` / `12.69 Lakhs`, R² `0.9262`, MAPE `13.88%`), Baseline comparison, subgroup table, secondary chronological check (3-day window caveat), and all 5 evaluation PNG charts.
- [ ] **Dataset & Methodology:** Displays Kaggle provenance link, cleaning reconciliation, deterministic mileage exclusion, 11-feature schema, group-aware splits (`6,440` / `1,406` / `1,427`), and all 4 aggregate EDA charts.

---

## 3. Live Prediction, Formatting & Error Handling

- [ ] **Common Vehicle (`TOYOTA VITZ`, 2016, 1000cc, Automatic, Petrol, Colombo):** Returns `LKR 7,869,160` prominently with `78.69 Lakhs` below it and `Common` coverage (`284` brand-model records).
- [ ] **Unseen Vehicle (`Custom / Unseen Model...` → `YARIS CROSS HYBRID GR`, 2022):** Returns a finite LKR/Lakhs prediction with explicit `Unseen` coverage warning.
- [ ] **Invalid Input (empty custom model name):** Displays a clean validation error and produces no fake prediction.
- [ ] **Mandatory Disclaimers Visible Alongside Predictions:**
  - *"Historical listing price estimate based on data collected from 3 December 2024 to 5 February 2025. This is not a current market valuation."*
  - *"Currency conversion assumes the source dataset expresses prices in LKR lakhs."*
- [ ] **Unconverted Metrics:** R² (`0.9262`) and MAPE (`13.88%`) remain unconverted.

---

## 4. Responsive Layout Verification

- [ ] **Desktop Viewport (`1440×900`):** Sidebar brand card, pill navigation, KPI metric cards, forms, tables, and charts render without horizontal overflow or clipping.
- [ ] **Mobile Viewport (`390×844` via DevTools or phone):** Sidebar collapses cleanly, columns stack readably, inputs and `"Estimate Listing Price"` button remain accessible.
