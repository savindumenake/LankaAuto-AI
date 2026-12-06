# LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System

[![Live App](https://img.shields.io/badge/Streamlit_Cloud-Live_App-0F2C59?style=flat-square)](https://lankaauto-ai.streamlit.app/)
[![GitHub Repository](https://img.shields.io/badge/GitHub-savindumenake%2FLankaAuto--AI-24292E?style=flat-square)](https://github.com/savindumenake/LankaAuto-AI)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)](https://www.python.org/)

- **Live Application:** https://lankaauto-ai.streamlit.app/
- **GitHub Repository:** https://github.com/savindumenake/LankaAuto-AI
- **Original Kaggle Dataset:** https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset
- **Academic Data Card:** [data/DATA_CARD.md](data/DATA_CARD.md)
- **Academic Submission Evidence:** [reports/submission_evidence.md](reports/submission_evidence.md)

---

## 1. Project Introduction

**LankaAuto AI** is an end-to-end supervised machine learning system and public web application for estimating used vehicle listing prices in Sri Lanka. Built for **CM3720 — Machine Learning (Individual Continuous Assessment)**, the project progresses systematically from raw dataset acquisition, quality auditing, cleaning, and exploratory analysis through leakage-aware data splitting, baseline and tuned gradient-boosted regression modeling, strict inference validation, and deployment on Streamlit Community Cloud.

---

## 2. Problem Statement

Used vehicle pricing in Sri Lanka is fragmented across online classifieds with high brand/model cardinality (`47` brands, `1,514` models), wide age and engine capacity variation, and strong nonlinear interactions across fuel type, transmission, and vehicle specifications. Buyers and sellers lack a transparent, data-driven benchmark that accounts for both common models and rarely seen trims.

LankaAuto AI formulates this as a **supervised regression** problem predicting continuous used vehicle listing prices (`price`) from `11` verified vehicle attributes (`5` categorical, `2` numeric, `4` binary equipment indicators), strictly scoped to **USED** vehicles with **No Leasing**.

---

## 3. Application Features

The deployed Streamlit application ([https://lankaauto-ai.streamlit.app/](https://lankaauto-ai.streamlit.app/)) provides four pages backed by the live trained CatBoost model (`models/catboost_model.cbm`) with zero runtime dependency on raw or processed CSV files:

1. **Overview:** Verified project KPIs (`9,788` raw records, `9,273` cleaned records, `7,846` refit training records, `11` canonical features, CatBoost held-out test R² `0.9262` and MAE `LKR 616,540` / `6.17 Lakhs`), system summary, and direct navigation to the estimator.
2. **Price Estimator:** Interactive 11-feature form with dependent Brand → Model dropdowns, custom/unseen model entry support, strict input validation (`src/input_validation.py`), and live predictions via `src/inference.py`.
   - Displays formatted **Sri Lankan Rupees (LKR)** prominently (`prediction × 100,000`, e.g., `LKR 7,869,160`) with the equivalent **Lakhs** (`78.69 Lakhs`) directly underneath.
   - Emits transparent training-set coverage badges (`Common`, `Rare`, `Unseen`) derived from aggregate training counts (`models/training_coverage.json`) without fabricating confidence intervals.
   - Displays mandatory historical data (`3 December 2024 to 5 February 2025`) and currency assumption disclosures alongside every estimate.
3. **Model Performance:** Held-out test comparison (`n = 1,427`) between Linear Regression Baseline and Tuned CatBoost, bounded 10-trial tuning summary, seen/rare/unseen `brand_model` subgroup diagnostics, secondary chronological validation (`n = 1,585`, 3-day window caveat), and 5 evaluation charts.
4. **Dataset & Methodology:** Full provenance, cleaning reconciliation (`9,788` → `9,273`), removal of deterministic mileage, 11-feature schema, leakage-aware group splitting (`6,440` / `1,406` / `1,427`), and 4 aggregate EDA charts (zero row-level listing exposure).

---

## 4. System Architecture

```text
Raw Kaggle CSV (local only, gitignored)
  └─► src/data_audit.py         ──► reports/dataset_quality_audit.md & .json
  └─► src/preprocessing.py      ──► data/processed/vehicles_cleaned.csv (9,273 × 13, gitignored)
  └─► src/eda.py                ──► reports/eda_report.md + 7 PNG figures
  └─► src/feature_engineering.py ──► models/feature_schema.json (11 canonical features)
  └─► src/data_split.py         ──► GroupShuffleSplit (6,440 / 1,406 / 1,427) + Chrono Split
  └─► src/train_models.py       ──► Baseline (joblib, gitignored) + Tuned CatBoost (.cbm)
  └─► src/coverage_metadata.py  ──► models/training_coverage.json (aggregate counts only)
                                         │
                                         ▼
                     ┌──────────────────────────────────────┐
                     │  Runtime Inference & Web Application │
                     │  (Zero runtime CSV dependency)       │
                     ├──────────────────────────────────────┤
                     │  src/model_loader.py  (SHA-256 check)│
                     │  src/input_validation.py (11 fields) │
                     │  src/inference.py     (CatBoost raw) │
                     │  app.py + ui/*        (4-page UI)    │
                     └──────────────────────────────────────┘
                                         │
                                         ▼
              Streamlit Community Cloud (https://lankaauto-ai.streamlit.app/)
```

---

## 5. Dataset & Machine Learning Methodology

- **Source & Scope:** *SriLankan Vehicle(Car) Price Dataset* published on Kaggle by **Prasad Nirmal** (compiled from Ikman.lk and Riyasewana.com; listing dates `2024-12-03` to `2025-02-05`). See [data/DATA_CARD.md](data/DATA_CARD.md), [data/SOURCES.md](data/SOURCES.md), and [data/LICENSE_NOTICE.md](data/LICENSE_NOTICE.md).
- **Data Quality & Cleaning (`9,788` → `9,273` rows, `94.74%` retained):**
  - Removed `18` confirmed exact duplicate rows (excluding `Unnamed: 0`), `94` `NEW` vehicles, and `403` `Ongoing Lease` listings (`515` total removed, zero double-counting).
  - Dropped exported index column `Unnamed: 0`, constant `Condition`/`Leasing`, and `Millage(KM)` after Task 03 auditing proved `Millage(KM) = (2025 - YOM) * 11,000` (Pearson `r = -1.0`) across all `9,788` rows.
  - Preserved original `price` scale (`2.65`–`790.0`, median `43.5`) without altering target values.
- **Canonical 11-Feature Schema (`models/feature_schema.json`):**
  - Categorical (`5`): `brand`, `model`, `transmission`, `fuel_type`, `town`
  - Numeric (`2`): `manufacture_year`, `engine_cc`
  - Binary (`4`): `air_condition`, `power_steering`, `power_mirror`, `power_window`
- **Leakage-Aware Splitting:** Constructed deterministic 7-attribute SHA-256 vehicle group keys (`8,256` unique groups across `9,273` rows) and applied `GroupShuffleSplit` (`random_state=42`) to form `train` (`6,440`), `validation` (`1,406`), and `test` (`1,427`) with **zero group overlap** and **zero row overlap**. Added a secondary purged chronological split (`7,360` train → `1,585` test, `2025-02-03` to `2025-02-05`).
- **Modeling & Tuning:**
  - **Baseline (`linear_regression_log1p`):** `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler` + `LinearRegression` on `log1p(price)`, selected over raw OLS (`val MAE 6.2977` vs `8.3504`).
  - **Advanced (`CatBoostRegressor`):** Native high-cardinality categorical handling, tuned across a bounded deterministic 10-trial search on `train → validation` (early stopping `50` rounds). Selected `T09_raw_d8_lr005_i800_l25` (`target_transform=raw`, `depth=8`, `learning_rate=0.05`, `l2_leaf_reg=5.0`, `random_strength=1.0`, `effective_iterations=778`, `val MAE 5.8117`).
  - **Final Refit & Evaluation:** Locked configuration refit once on `train + validation` (`7,846` rows, zero group overlap with test) and evaluated once on the untouched held-out test set (`1,427` rows).

---

## 6. Actual Model Evaluation Results

All metrics below are exact held-out evaluation results (`n = 1,427`) on the untouched test set. **R² and MAPE are never converted.** Monetary equivalents apply the documented working assumption (`1 dataset unit = 1 LKR Lakh = LKR 100,000`):

| Model | Target Transform | Val MAE (`n=1,406`) | Test MAE (`n=1,427`) | Test RMSE | Test R² | Test MAPE | Chrono Test MAE (`n=1,585`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`linear_regression_log1p`) | `log1p` | `6.2977` | `7.1357` (`LKR 713,570`) | `20.2873` (`LKR 2,028,730`) | `0.8113` | `14.97%` | `6.8362` |
| **Selected:** Tuned CatBoost (`T09_raw_d8_lr005_i800_l25`) | `raw` | `5.8117` | **`6.1654` (`LKR 616,540`)** | **`12.6881` (`LKR 1,268,810`)** | **`0.9262`** | **`13.88%`** | **`6.1314`** |

- **Improvement over Baseline:** Tuned CatBoost reduces held-out test MAE by **`13.60%`**, reduces RMSE by **`37.46%`**, increases R² by **`+0.1149`**, and cuts unseen `brand_model` subgroup MAE (`n = 146`, `10.23%` of test) from **`24.28`** to **`11.51`**.
- **Manufacture-Year Consistency Investigation (`reports/monotonicity_experiment_report.md`):** Held-out test results were already inspected prior to this investigation, so validation comparison (`n = 1,406`) evaluated `monotone_constraints={"manufacture_year": 1}` (`Val MAE 6.1279`, `1.65%` year-step reversal rate) and a strict `max_ctr_complexity=1` variant (`Val MAE 6.8394`, `0%` reversals on the finite evaluated benchmark—not universal monotonicity) against the existing unconstrained `T09` model (`Val MAE 5.8117`, `11.88%` reversal rate). Because both constrained alternatives introduce measurable validation error increases, the existing unconstrained `T09` production model is **retained unchanged** without manual prediction smoothing, paired with explicit manufacture-year and brand-model-year coverage warnings.
- **Display Policy:** Model predictions remain unchanged on the original dataset scale; the UI displays formatted LKR (`prediction × 100,000`) prominently with Lakhs underneath and the explicit disclosure: *"Currency conversion assumes the source dataset expresses prices in LKR lakhs."*

---

## 7. Technology Stack

- **Language & Runtime:** Python 3.12 (`3.12.7` verified locally; `3.12` on Streamlit Community Cloud)
- **Data & Modeling:** `pandas`, `numpy`, `scikit-learn`, `catboost`, `joblib`
- **Visualization & Web App:** `streamlit`, `matplotlib`, `seaborn`, `plotly`
- **Automated Testing:** `pytest` (`36` unit and Streamlit `AppTest` integration tests)

---

## 8. Installation & Execution Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/savindumenake/LankaAuto-AI.git
cd LankaAuto-AI
```

### 2. Create and Activate a Python 3.12 Virtual Environment

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit Application Locally

The deployed runtime artifacts (`models/catboost_model.cbm`, `models/training_coverage.json`, `models/feature_schema.json`, `models/model_metadata.json`) are included in the repository so the application runs immediately without raw CSV files:

```bash
streamlit run app.py
```

### 5. Run the Inference Smoke Test and Automated Test Suite

```bash
python -m src.inference --demo
python -m pytest -v
```

### 6. Reproduce the Full Data & Training Pipeline (Optional — Requires Local Kaggle CSV)

Download `car_price_dataset.csv` from Kaggle into `data/raw/car_price_dataset.csv` and run:

```bash
python -m src.data_audit
python -m src.preprocessing
python -m src.eda
python -m src.data_split
python -m src.train_models
python -m src.coverage_metadata
```

---

## 9. Project Structure

```text
LankaAuto-AI/
├── .streamlit/
│   └── config.toml                          # Navy/white/neutral Streamlit theme
├── .gitattributes                           # Marks *.cbm as binary for cross-OS integrity
├── .gitignore                               # Excludes datasets, baseline joblib, .venv, secrets
├── app.py                                   # Streamlit 4-page application entry point
├── requirements.txt                         # 10 direct Python 3.12 dependencies
├── README.md                                # Project documentation
├── PROJECT_STATUS.md                        # Incremental task progress and validation log
├── ui/
│   ├── components.py                        # Cached loaders, LKR/Lakhs formatters, UI helpers
│   ├── overview.py                          # Overview page
│   ├── price_estimator.py                   # 11-feature interactive Price Estimator
│   ├── model_performance.py                 # Evaluation, tuning, subgroup, and chrono dashboard
│   └── dataset_methodology.py               # Provenance, cleaning, splits, and EDA highlights
├── src/
│   ├── data_audit.py                        # Task 03 quality audit
│   ├── preprocessing.py                     # Task 04 cleaning pipeline
│   ├── eda.py                               # Task 05 aggregate EDA & charts
│   ├── feature_engineering.py               # Task 06 11-feature schema & group keys
│   ├── data_split.py                        # Task 06 group-aware & chronological splits
│   ├── training_utils.py                    # Shared split loading, metrics, persistence
│   ├── train_baseline.py                    # Task 07 Linear Regression (& Ridge reference)
│   ├── train_catboost.py                    # Task 08 CatBoostRegressor training
│   ├── tune_model.py                        # Task 09 bounded 10-trial tuning
│   ├── evaluate_models.py                   # Task 10 evaluation, subgroups, charts
│   ├── train_models.py                      # Unified CLI for Tasks 07–10
│   ├── coverage_metadata.py                 # Task 11 aggregate training coverage builder
│   ├── input_validation.py                  # Task 11 strict 11-feature validation contract
│   ├── model_loader.py                      # Task 11 SHA-256 verified cached model loader
│   └── inference.py                         # Task 11 reusable inference service & CLI demo
├── models/
│   ├── catboost_model.cbm                   # Trained CatBoost model (5.37 MiB, tracked)
│   ├── training_coverage.json               # Aggregate category & year counts (294.7 KiB, tracked)
│   ├── feature_schema.json                  # Canonical 11-feature schema (tracked)
│   └── model_metadata.json                  # Checksums, hyperparameters, metrics (tracked)
├── data/
│   ├── raw/                                 # Raw Kaggle CSV (excluded from Git)
│   ├── processed/                           # Cleaned & split CSVs (excluded from Git)
│   ├── DATA_CARD.md                         # Academic Data Card
│   ├── LICENSE_NOTICE.md                    # Declared MIT license vs unverified upstream rights
│   ├── SOURCES.md                           # Kaggle & marketplace attribution
│   ├── PUBLICATION_DESCRIPTION.md           # Governance-ready publication description
│   └── dataset_metadata.json                # Machine-readable checksum & provenance
├── reports/
│   ├── figures/                             # 7 EDA + 5 evaluation PNG charts
│   ├── submission_evidence.md               # Academic submission evidence summary
│   ├── deployment_guide.md                  # Streamlit Community Cloud deployment guide
│   ├── deployment_readiness.md              # Artifact & runtime readiness review
│   ├── production_verification_checklist.md # Task 18 live verification record
│   ├── dataset_publication_review.md        # Task 16 governance & licensing review
│   ├── dataset_publication_checklist.md     # Task 16 governance sign-off checklist
│   └── *.md / *.json                        # Task 02–15 technical reports & metrics
└── tests/
    └── test_*.py                            # 10 pytest modules (36 automated tests)
```

---

## 10. Limitations, Governance, and Attribution

- **Historical Listing Prices Only:** Source listings span `2024-12-03` to `2025-02-05` (`64` days) and represent seller-posted asking prices rather than current transaction or valuation prices.
- **Currency Unit Working Assumption:** The original Kaggle publisher did not explicitly document the `Price` currency unit. Model outputs remain on the original dataset scale; UI display converts values to LKR (`× 100,000`) and Lakhs under the documented working assumption: *"Currency conversion assumes the source dataset expresses prices in LKR lakhs."*
- **No Genuine Odometer Mileage:** `Millage(KM)` was excluded because it was deterministically computed from `YOM` (`(2025 - YOM) * 11,000`, `r = -1.0`).
- **Unseen Rare Models & Sparse Manufacture Years:** `10.23%` of held-out test records contain `brand_model` pairs absent from the `7,846`-row refit training set (CatBoost MAE `11.51` vs `5.56` on seen models), and only `47` records in the `9,273`-row cleaned dataset (`40` records in the `7,846`-row final training set) were manufactured in `2020–2024`. The Price Estimator emits explicit `Rare`/`Unseen`, sparse manufacture-year (`< 25`), and limited/out-of-range brand-model-year (`< 5` or outside observed span) warnings without fabricating confidence scores or clamping predictions.
- **Dataset Licensing & Governance:** The Kaggle dataset declares an **MIT** license (confirmed via `KaggleLicenseImage.png`), but original marketplace redistribution permissions from **Ikman.lk** (Saltside Technologies AB) and **Riyasewana.com** remain **unverified**, and no third-party legal clearance has been obtained. Accordingly, the cleaned dataset has **not** been independently republished, and all raw, cleaned, and split CSV files (plus `models/baseline_linear_pipeline.joblib`) remain strictly excluded from Git. The project owner elected to include `models/catboost_model.cbm` and `models/training_coverage.json` in the repository for academic Streamlit Community Cloud deployment while explicitly acknowledging this licensing uncertainty.
- **Attribution:** Source dataset compiled and published on Kaggle by **Prasad Nirmal** ([dataset page](https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset)) from listings on **Ikman.lk** and **Riyasewana.com**.
