# LankaAuto AI — Final Academic Presentation Content (CM3720)

> **Visual Design System (Consistent with LankaAuto AI `.streamlit/config.toml`)**
> - **Aspect Ratio:** 16:9 widescreen (`1920 × 1080` px)
> - **Color Palette:** Primary Navy `#1B365D` | Canvas White `#FFFFFF` | Card/Panel Neutral Grey `#F5F7FA` | Body Text Slate `#1E293B` | Subtle Divider `#CBD5E1`
> - **Typography:** Clean sans-serif (`Inter` / `Segoe UI` / `Arial`); Slide Title `28–32 pt` Bold Navy; Section Subtitles `16–18 pt` Bold; Body & Callouts `14–16 pt` Regular Slate; Table/Footnote Text `11–13 pt`
> - **Slide Layout Rules:** High-contrast white canvas, `#F5F7FA` structured cards with `1 px` `#CBD5E1` borders, concise bullet points (`<= 12` words per line), zero decorative clip art or gradients.
> - **Total Presentation Duration:** **5 minutes (`5:00`)** across **8 slides**

---

## Slide 1: Project Title and Introduction
*Timing: `0:00 – 0:30` (`30s`)*

### Title Block (Navy `#1B365D` Header Band / White Canvas)
- **Title:** LankaAuto AI: Sri Lankan Used Vehicle Price Prediction System
- **Subtitle:** CM3720 — Machine Learning | Individual Continuous Assessment
- **Presenter:** `[Student Full Name]` (`[Student Registration Number]`)
- **Date:** 6 December 2026

### Core Summary
- End-to-end supervised regression system and public Streamlit Cloud application estimating historical used vehicle listing prices in Sri Lanka.

### Verified Highlight Pills (3 Neutral `#F5F7FA` Cards)
| `9,273` Cleaned Listings | `0.9262` Test R² *(Variance Explained)* | `36 / 36` Tests Passed |
|---|---|---|
| Scoped to `USED`, `No Leasing` (`9,788` raw) | Tuned CatBoost on `1,427` held-out vehicles | Unit, pipeline, inference & Streamlit UI tests |

### Links
- **Live App:** https://lankaauto-ai.streamlit.app/ | **GitHub:** https://github.com/savindumenake/LankaAuto-AI

---

## Slide 2: Problem Statement and Objectives
*Timing: `0:30 – 1:00` (`30s`)*

### Two-Column Layout (`#F5F7FA` Cards)

**Column 1 — Problem Statement**
- **Fragmented Online Market:** Sri Lankan classifieds span `47` brands and `1,514` models with wide price dispersion.
- **Complex Pricing Drivers:** Nonlinear interactions across manufacture year, engine capacity, powertrain, and tax tiers.
- **No Unseen-Model Safeguards:** Manual benchmarks ignore rare trims (`1,346` models have `< 10` records) and relisting leakage.
- **Target Scope:** Predict **historical seller-posted listing prices** (`Dec 2024 – Feb 2025`), not current transaction valuations.

**Column 2 — Project Objectives**
1. **Audit & Clean:** Verify data integrity and filter strictly to `USED`, `No Leasing` listings.
2. **Prevent Leakage:** Use deterministic vehicle grouping (`0` train/val/test overlap).
3. **Benchmark Models:** Compare a `log1p` Linear Regression baseline against tuned `CatBoostRegressor`.
4. **Deploy Transparently:** Host a CSV-independent Streamlit app with coverage warnings and honest disclosures.

---

## Slide 3: Dataset and Data Preprocessing
*Timing: `1:00 – 1:40` (`40s`)*

### Dataset Provenance
- **Source:** *SriLankan Vehicle(Car) Price Dataset* (Kaggle, **Prasad Nirmal**; scraped from **Ikman.lk** & **Riyasewana.com**).
- **Historical Window:** `2024-12-03` to `2025-02-05` (`64` days) | **Target Unit:** Unverified (LKR lakhs working assumption).

### Visual Data Preprocessing Pipeline (`src/preprocessing.py`)

```mermaid
flowchart LR
    A["Raw CSV<br/>9,788 × 17"] --> B["Remove Confirmed<br/>Duplicates (-18)"]
    B --> C["Filter Condition<br/>= USED (-94 NEW)"]
    C --> D["Filter Leasing<br/>= No Leasing (-403)"]
    D --> E["Drop Index, Constant Cols<br/>& Synthetic Mileage (r = -1.0)"]
    E --> F["Cleaned Dataset<br/>9,273 × 13 (94.74%)"]
```

### Critical Audit Findings & Governance Callouts
- **Deterministic Mileage Removed:** `Millage(KM) = (2025 - YOM) × 11,000` (`r = -1.0`) across all `9,788` rows — synthetic linear transform, dropped to prevent exact multicollinearity.
- **Zero Nulls / Placeholders:** `0` missing cells; `515` out-of-scope/duplicate rows removed with zero double-counting.
- **Governance:** Raw/cleaned CSVs remain excluded from Git; the cleaned dataset has **not** been independently republished due to unverified upstream marketplace rights.

---

## Slide 4: Exploratory Data Analysis and Feature Engineering
*Timing: `1:40 – 2:15` (`35s`)*

### Visual Evidence (Existing Project Charts)

| Listing Price Distribution | Manufacture Year vs. Price |
|---|---|
| ![Price Distribution](../figures/price_distribution.png) | ![Year vs Price](../figures/year_vs_price.png) |
| *Strong right skew (`skewness 3.438`, median `43.5`, mean `53.70`)* | *Nonlinear trend (`Pearson r = 0.5048`, `Spearman rho = 0.6524`)* |

### Key EDA & Feature Engineering Takeaways
- **Market Concentration:** Top 10 brands cover `90.21%` of listings (`TOYOTA 31.91%`, `SUZUKI 25.40%`); `Hybrid` (`73.75`) and `Automatic` (`61.50`) medians reflect age confounding (`median year 2015 / 2012`).
- **11 Canonical Prediction Features (`models/feature_schema.json`):**
  - **Categorical (`5`):** `brand`, `model`, `transmission`, `fuel_type`, `town`
  - **Numerical (`2`):** `manufacture_year`, `engine_cc` *(no redundant `vehicle_age`)*
  - **Binary (`4`):** `air_condition`, `power_steering`, `power_mirror`, `power_window`

---

## Slide 5: Machine Learning Methodology and Model Selection
*Timing: `2:15 – 2:55` (`40s`)*

### Visual Machine Learning Workflow

```mermaid
flowchart LR
    A["Cleaned Data<br/>9,273 rows"] --> B["7-Attr SHA-256<br/>Grouping (8,256)"]
    B --> C["GroupShuffleSplit (0 Overlap)<br/>Train 6,440 | Val 1,406 | Test 1,427"]
    C --> D["Baseline: Linear (log1p)<br/>vs. 10-Trial CatBoost Tuning"]
    D --> E["Locked Refit<br/>(Train+Val = 7,846)"]
    E --> F["Single Held-Out<br/>Test Eval (1,427)"]
```

### Modeling & Selection Highlights
- **Leakage Prevention:** `685` multi-row identical-spec groups isolated (`0` overlap across splits); secondary purged chronological check (`7,360 → 1,585`) confirms temporal stability.
- **Baseline (`linear_regression_log1p`):** `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler` on `log1p(price)` (`Val MAE 6.2977`, `0` negative predictions vs. `15` for raw OLS).
- **Selected Model (`T09_raw_d8_lr005_i800_l25`):** Best of **`10` tuning trials** (`depth=8`, `lr=0.05`, `l2=5.0`, `778` trees; `Val MAE 5.8117`). Chosen for native ordered categorical encoding and nonlinear interaction capture.

---

## Slide 6: Model Evaluation and Comparative Results
*Timing: `2:55 – 3:40` (`45s`)*

### Headline Held-Out Test Gains (`n = 1,427` Untouched Vehicles)
- **`-13.60%` MAE Reduction** (`6.1654` vs. `7.1357`) | **`-37.46%` RMSE Reduction** (`12.6881` vs. `20.2873`)
- **`R² = 0.9262`** *(proportion of listing price variance explained, NOT classification accuracy; vs. `0.8113`)* | **`MAPE = 13.88%`** *(unconverted; vs. `14.97%`)*

### Linear Regression vs. CatBoost Comparison Charts

| Error Comparison (MAE & RMSE) | Explained Variance (R²) Comparison |
|---|---|
| ![Model Error Comparison](../figures/model_error_comparison.png) | ![Model R2 Comparison](../figures/model_r2_comparison.png) |

### Compact Metric & Subgroup Summary
| Model | Test MAE *(Orig. / LKR\*)* | Test RMSE *(Orig. / LKR\*)* | Test R² | Test MAPE | Unseen Model MAE (`n=146`) |
|---|---|---|---:|---:|---:|
| Linear Baseline (`log1p`) | `7.1357` (`LKR 713,570`) | `20.2873` (`LKR 2,028,730`) | `0.8113` | `14.97%` | `24.2759` |
| **Tuned CatBoost (`T09`)** | **`6.1654` (`LKR 616,540`)** | **`12.6881` (`LKR 1,268,810`)** | **`0.9262`** | **`13.88%`** | **`11.5133` (`-52.57%`)** |

*\*Footnote: LKR equivalents assume 1 dataset unit = 1 LKR Lakh (`× 100,000`); R² and MAPE are never converted. Chronological check (`n=1,585`): CatBoost MAE `6.1314`, R² `0.8873`.*

---

## Slide 7: Live Application Demonstration
*Timing: `3:40 – 4:25` (`45s`)*

### Public Deployment Overview
- **Live URL:** https://lankaauto-ai.streamlit.app/ *(Streamlit Community Cloud | `main` @ `1e1eaa7` | Python `3.12`)*
- **Four Pages:** `Overview` · `Price Estimator` · `Model Performance` · `Dataset & Methodology`
- **Production Architecture:** `36`-file runtime bundle with **zero** runtime CSV dependency, startup SHA-256 check (`models/catboost_model.cbm`, `5.37 MiB`), and **`36 / 36` passing `pytest` tests**.

### Live Prediction Walkthrough Card (`TOYOTA VITZ`, 2016)
- **Inputs:** `TOYOTA` · `VITZ` · `2016` · `1000 cc` · `Automatic` · `Petrol` · `Colombo` · All 4 Equipment = `Yes`
- **Displayed Estimate:** **`LKR 7,869,160`** *(prominent)* / **`78.69 Lakhs`** *(below)*
- **Training Coverage:** `Common` (`284` training records); unseen combinations (`YARIS CROSS HYBRID GR`) emit explicit `Unseen` warnings.
- **Disclosures Shown:** Historical data window (`3 Dec 2024 – 5 Feb 2025`) & currency assumption (*"Currency conversion assumes the source dataset expresses prices in LKR lakhs."*).
- **Cloud Evidence:** Owner screenshots confirm all 4 cloud-hosted pages render cleanly *(automated live-browser test checks left open due to DevTools unavailability)*.

---

## Slide 8: Limitations and Conclusion
*Timing: `4:25 – 5:00` (`35s`)*

### Two-Column Summary

**Column 1 — Key Limitations & Governance**
- **Historical Asking Prices Only:** Snapshot from `Dec 2024 – Feb 2025` (`64` days); not current 2026 market transaction valuations.
- **Unverified Currency Scale:** LKR lakhs (`× 100,000`) remains a documented working assumption until confirmed by the dataset publisher.
- **Missing Vehicle History:** No true odometer mileage (`Millage(KM)` was synthetic), service records, or physical condition grades.
- **Rare/Unseen Uncertainty:** Higher error on unseen trims (`MAE 11.51`) vs. common trims (`MAE 4.41`), mitigated via honest `Rare`/`Unseen` badges.
- **Dataset Republication Status:** Cleaned CSV is **not** independently republished due to unverified Ikman.lk / Riyasewana.com redistribution rights.

**Column 2 — Conclusion & Project Links**
- Delivered a reproducible, leakage-free regression pipeline and public Streamlit web app verified by **`36 / 36`** automated tests.
- Tuned CatBoost achieved **`R² = 0.9262`**, **`-13.60%` MAE**, and **`-37.46%` RMSE** over Linear Regression.
- **Live App:** https://lankaauto-ai.streamlit.app/
- **GitHub:** https://github.com/savindumenake/LankaAuto-AI
- **Dataset:** https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset
