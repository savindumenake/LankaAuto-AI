# LankaAuto AI: Sri Lankan Used Vehicle Price Prediction System

## 1. Cover Page

| Field | Details |
|---|---|
| **Project Title** | LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System |
| **Module Code & Title** | CM3720 — Machine Learning |
| **Assessment Type** | Individual Continuous Assessment |
| **Student Name** | `[Student Full Name]` |
| **Student Registration / Index Number** | `[Student Registration Number]` |
| **Degree Programme** | `[Degree Programme Name]` |
| **Department & Faculty** | `[Department / Faculty Name]` |
| **Institution** | `[University / Institution Name]` |
| **Module Lecturer / Supervisor** | `[Module Lecturer Name]` |
| **Submission Date** | 2026-12-06 |
| **Live Web Application** | https://lankaauto-ai.streamlit.app/ |
| **Source Code Repository** | https://github.com/savindumenake/LankaAuto-AI |
| **Primary Dataset Source** | https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset |

> **Assignment Specification Availability Notice:** The original institutional CM3720 assignment specification document (PDF/DOCX) was not present inside the local project repository during report preparation. Consequently, the following institution-specific formatting or administrative requirements could **not** be independently confirmed and should be verified by the student prior to final PDF export and submission: (a) prescribed page or word limits, (b) institutional cover-page template or declaration of originality wording, (c) required citation format (e.g., IEEE vs. APA vs. Harvard), (d) rubric mark allocation across sections, and (e) whether independent public dataset hosting is a strict requirement or whether the reproducible pipeline plus Data Card (Option C) satisfies the module rubric given upstream marketplace terms. All technical content, experimental results, and project evidence below are grounded exclusively in verified project artifacts.

---

## 2. Abstract

Used vehicle pricing in Sri Lanka exhibits high heterogeneity across vehicle makes, trims, ages, engine capacities, powertrains, and macroeconomic market conditions, creating substantial information asymmetry for buyers and sellers. This report presents **LankaAuto AI**, an end-to-end supervised machine learning system and publicly deployed web application developed for the CM3720 Machine Learning Individual Continuous Assessment to predict historical used vehicle listing prices in Sri Lanka.

The project utilizes the *SriLankan Vehicle(Car) Price Dataset* (`9,788` raw records × `17` columns, collected between `2024-12-03` and `2025-02-05`). A reproducible data quality audit identified zero missing values, an exported index artifact (`Unnamed: 0`), `18` confirmed exact duplicate rows, out-of-scope `NEW` (`94`) and `Ongoing Lease` (`403`) listings, and a critical defect in `Millage(KM)`, which proved to be an exact deterministic linear function of manufacture year (`Millage(KM) = (2025 - YOM) × 11,000`, Pearson `r = -1.0`). Sequential deterministic preprocessing yielded a clean dataset of `9,273` records across `13` standardized columns (`11` canonical prediction features, `price` target, and `listing_date` metadata). To prevent relisting leakage across `685` multi-row identical-specification groups, deterministic 7-attribute SHA-256 vehicle group keys were partitioned via `GroupShuffleSplit` (`seed = 42`) into disjoint `train` (`6,440`), `validation` (`1,406`), and held-out `test` (`1,427`) splits with zero group overlap, supplemented by a purged secondary chronological check (`7,360` train → `1,585` test).

A `log1p`-transformed `LinearRegression` pipeline served as the interpretable baseline, compared against `CatBoostRegressor` tuned across a bounded `10`-trial deterministic search on the validation set. Locked models were refit on `train + validation` (`7,846` rows) and evaluated once on the untouched held-out test set (`1,427` rows). The tuned CatBoost model (`T09_raw_d8_lr005_i800_l25`) outperformed the Linear Regression baseline across all primary metrics, achieving a held-out test MAE of **`6.1654`** vs. **`7.1357`** (**`13.60%`** reduction), RMSE of **`12.6881`** vs. **`20.2873`** (**`37.46%`** reduction), coefficient of determination (**R²**) of **`0.9262`** vs. **`0.8113`**, and MAPE of **`13.88%`** vs. **`14.97%`**. On unseen `brand_model` combinations (`10.23%` of test rows), CatBoost reduced MAE from `24.2759` to `11.5133`.

The verified model (`models/catboost_model.cbm`, `5.37 MiB`) and aggregate training coverage metadata (`models/training_coverage.json`, `80.9 KiB`) were integrated into a modular four-page Streamlit application verified by `36` passing automated `pytest` tests and deployed publicly to Streamlit Community Cloud at https://lankaauto-ai.streamlit.app/. All raw, cleaned, and split CSV datasets remain excluded from Git and have **not** been independently republished due to unverified upstream marketplace redistribution permissions. Monetary displays convert model predictions to Sri Lankan Rupees (`prediction × 100,000`) and Lakhs under a transparently disclosed working assumption, accompanied by explicit historical market disclaimers.

---

## 3. Introduction and Problem Statement

### 3.1 Domain Context
Sri Lanka's automotive market is characterized by high vehicle valuations relative to household income, strong buyer preference for Japanese compact hatchbacks, hybrids, and sedans, and sustained price volatility following multi-year vehicle import restrictions. Online classified marketplaces such as **Ikman.lk** and **Riyasewana.com** serve as primary price-discovery venues for second-hand vehicles. However, listing prices vary widely even within similar vehicle classes due to nonlinear depreciation across manufacture years, import-tax-sensitive engine displacement brackets, powertrain transitions (petrol vs. hybrid vs. diesel vs. electric), and a long tail of over `1,500` distinct model and trim designations (`47` brands, `1,514` unique models).

### 3.2 Problem Statement
Manual price estimation from classifieds is slow, subjective, and prone to anchoring bias, especially for infrequent model trims or non-standard specifications. Existing informal estimates rarely quantify model generalization error or warn users when a requested vehicle specification is rare or absent from historical reference data.

This project formulates Sri Lankan used vehicle valuation as a **supervised tabular regression problem**: given `11` structured vehicle attributes describing a **USED**, **No Leasing** vehicle, predict its continuous historical listing price `price` in original dataset units, and deliver the verified estimator through an accessible, honest web interface. Crucially, the system explicitly distinguishes **historical seller-posted asking prices** (collected between `2024-12-03` and `2025-02-05`) from confirmed transaction prices or current market valuations.

---

## 4. Project Objectives

1. **Data Acquisition and Provenance Governance:** Acquire and verify the raw Sri Lankan used vehicle dataset with cryptographic integrity (SHA-256), document its schema and limitations in an academic Data Card, and evaluate upstream marketplace licensing obligations before any redistribution.
2. **Rigorous Data Auditing and Preprocessing:** Conduct an automated, read-only quality audit to detect duplicates, out-of-scope records, invalid domain values, and feature defects, followed by a deterministic, reproducible cleaning pipeline.
3. **Exploratory Data Analysis (EDA):** Quantify target skewness, brand/model concentration, nonlinear numerical relationships, categorical confounding, and pairwise correlations through aggregate statistical summaries and publication-quality visualizations.
4. **Leakage-Aware Feature Engineering and Splitting:** Define an explicit, minimal canonical prediction schema and construct deterministic group-aware and secondary chronological train/validation/test splits that eliminate relisting leakage.
5. **Baseline and Advanced Regression Modeling:** Implement and compare an interpretable `LinearRegression` baseline against a tuned `CatBoostRegressor` capable of native high-cardinality categorical processing, using strict validation-only model selection and a single untouched held-out test evaluation.
6. **Production-Grade Inference, Testing, and Public Deployment:** Build a CSV-independent inference service with SHA-256 integrity checks, strict input validation, and training-coverage warnings; validate the entire pipeline with automated unit and UI integration tests; and deploy a transparent four-page Streamlit application publicly on Streamlit Community Cloud.

---

## 5. Dataset Description and Data Provenance

### 5.1 Source Identification and Attribution
The project uses the **SriLankan Vehicle(Car) Price Dataset** published on Kaggle by **Prasad Nirmal** (`https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset`). According to the Kaggle dataset description, the records were compiled from vehicle listings posted on two major Sri Lankan online classified portals: **Ikman.lk** (`https://ikman.lk`) and **Riyasewana.com** (`https://riyasewana.com`). The dataset represents a `64`-day historical snapshot spanning listing dates from **`2024-12-03`** to **`2025-02-05`**.

### 5.2 Artifact Dimensions and Cryptographic Integrity
Table 1 summarizes the exact verified dimensions, byte sizes, and SHA-256 checksums of the local raw and cleaned datasets. Neither CSV file is tracked in Git or publicly redistributed.

**Table 1: Verified Raw and Cleaned Dataset Inventory**

| Artifact | Local Path (Git-Excluded) | Dimensions | File Size | SHA-256 Checksum |
|---|---|---|---:|---|
| Raw Source CSV | `data/raw/car_price_dataset.csv` | `9,788` rows × `17` cols | `1,401,533` bytes | `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB` |
| Cleaned Dataset | `data/processed/vehicles_cleaned.csv` | `9,273` rows × `13` cols | `744,085` bytes | `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2` |

### 5.3 Target Semantics and Unverified Currency Scale
The target column (`Price` in the raw CSV; `price` after standardization) captures **seller-posted asking (listing) prices**, not negotiated sale prices. Neither the CSV header nor the Kaggle dataset description explicitly declares the monetary unit. Observed magnitudes in the cleaned dataset (minimum `2.65`, median `43.5`, mean `53.70`, maximum `790.0`; e.g., `~78.69` for a 2016 Toyota Vitz) are numerically consistent with **Sri Lankan Rupee (LKR) lakhs** (`1 Lakh = LKR 100,000`). Throughout this project, raw/cleaned data files and model training/evaluation remain strictly on the **original unconverted dataset scale**, while **LKR lakhs** is adopted strictly as a **documented working assumption** for user-facing display (`prediction × 100,000`).

### 5.4 Licensing and Governance Status
The Kaggle upload declares an **MIT License** (verified via `KaggleLicenseImage.png` provided by the project owner). However, governance verification conducted on `2026-12-06` established that **Ikman.lk** (Saltside Technologies AB) Terms and Conditions explicitly prohibit copying, reproducing, or redistributing site material without written permission, and **Riyasewana.com** (Riyasewana Lanka (Pvt) Ltd) does not grant third-party scraping or public redistribution rights. Because a Kaggle publisher's MIT declaration does not supersede upstream website terms, the cleaned dataset has **not been independently republished**, and all raw, cleaned, and split CSV files remain excluded from the public repository via `.gitignore` (detailed in `data/DATA_CARD.md`, `data/LICENSE_NOTICE.md`, and `reports/dataset_publication_review.md`).

---

## 6. Data Quality Assessment

Before cleaning or modeling, a reproducible, read-only audit script (`src/data_audit.py`) inspected all `9,788` rows and `17` columns of `data/raw/car_price_dataset.csv` and persisted verified findings to `reports/dataset_quality_audit.md` and `reports/dataset_quality_metrics.json`. Key findings included:

1. **Completeness and Formatting:** Zero null cells, zero empty/whitespace-only strings, zero placeholder tokens (e.g., `"N/A"`, `"?"`), and zero malformed dates across all `9,788` rows. Every listing date satisfied `YOM <= listing_year`.
2. **Exported Index Artifact (`Unnamed: 0`):** Contained `9,788` unique integer values (`0..9788`), confirming it was a serialized spreadsheet/DataFrame index carrying no vehicle semantics and posing row-ordering leakage risk.
3. **Exact and Possible Duplicates:** Excluding `Unnamed: 0`, `18` confirmed exact duplicate rows occurred across all `16` remaining columns. Furthermore, `1,099` extra rows in the raw dataset shared core vehicle attributes across listings (potential relistings or identical-spec vehicles), necessitating group-aware data splitting.
4. **Scope Contamination (`Condition` and `Leasing`):** The dataset contained `9,694` `USED` (`99.04%`) and `94` `NEW` (`0.96%`) vehicles, plus `Ongoing Lease` listings (`403` among used non-duplicate rows). In Sri Lankan classifieds, ongoing-lease listings frequently quote the seller's hand/down-payment amount rather than full vehicle value, creating target inconsistency if mixed with `No Leasing` listings.
5. **Critical Defect — Deterministic Mileage (`Millage(KM)`):** Collinearity auditing uncovered an exact mathematical identity across all `9,788` raw rows:
   $$\text{Millage(KM)} = (2025 - \text{YOM}) \times 11{,}000 \quad (\text{Pearson } r = -1.0000)$$
   This proved that `Millage(KM)` was synthetically imputed by the dataset creator rather than recorded from actual vehicle odometers. Retaining it would provide zero independent predictive signal while inducing exact multicollinearity (singular design matrix) in ordinary least squares Linear Regression.
6. **Target Outliers:** `Price` ranged from `2.65` to `790.0` (Q1 `26.25`, median `43.0`, Q3 `69.75`), with `383` records above the upper Tukey IQR fence (`135.0`). Inspection showed these represented genuine high-end/luxury vehicles rather than corrupted entries, justifying their retention to prevent artificial truncation bias.

---

## 7. Data Cleaning and Preprocessing

All data cleaning was implemented deterministically in `src/preprocessing.py` (`python -m src.preprocessing`), validating the raw SHA-256 checksum prior to transformation and verifying output reload integrity (`9,273 × 13`). No learned transformations (encoding, scaling, or imputation) were fit before data splitting.

### 7.1 Sequential Record-Count Reconciliation
Table 2 reconciles every removed row from `9,788` raw records down to `9,273` cleaned records (`94.74%` retention; `515` removed with zero double-counting).

**Table 2: Deterministic Preprocessing Record-Count Reconciliation (`src/preprocessing.py`)**

| Step | Operation | Rows Before | Rows Removed | Rows After | Justification |
|---|---|---:|---:|---:|---|
| 1 | `remove_confirmed_duplicates` | `9,788` | `18` | `9,770` | Removes exact duplicate rows across all `16` non-index columns (`keep='first'`). |
| 2 | `filter_used_vehicles` | `9,770` | `94` | `9,676` | Restricts scope strictly to `Condition == 'USED'`; removes brand-new vehicles. |
| 3 | `filter_no_leasing` | `9,676` | `403` | `9,273` | Restricts scope to `Leasing == 'No Leasing'` to prevent mixing down-payments with full prices. |
| **Total** | **Net Reconciliation** | **`9,788`** | **`515`** | **`9,273`** | **`94.74%` retained; zero missing values; zero exact duplicates remaining.** |

### 7.2 Column Removal and Schema Standardization
Four raw columns were dropped: `Unnamed: 0` (exported index), `Millage(KM)` (exact deterministic function of `YOM`, `r = -1.0`), `Condition` (constant `'USED'` post-filtering), and `Leasing` (constant `'No Leasing'` post-filtering). The remaining `13` columns were standardized to `snake_case`, and the four equipment columns (`AIR CONDITION`, `POWER STEERING`, `POWER MIRROR`, `POWER WINDOW`) were strictly validated and binary-mapped (`Available → 1`, `Not_Available → 0`), raising errors on any unrecognized label. Original `price` values were preserved untouched.

---

## 8. Exploratory Data Analysis

Descriptive, aggregate-only EDA was executed reproducibly via `src/eda.py` on `data/processed/vehicles_cleaned.csv` (`9,273 × 13`), producing `reports/eda_metrics.json`, `reports/eda_report.md`, and seven static visualizations under `reports/figures/`. All interpretations below represent non-causal descriptive associations on historical asking prices (`2024-12-03` to `2025-02-05`).

### 8.1 Numerical and Categorical Summary Statistics
Table 3 reports descriptive statistics for the continuous variables. Listing `price` exhibits strong positive skewness (`3.438`), with mean (`53.6996`) exceeding median (`43.5`) by `23.4%`; applying `log1p(price)` reduces skewness to `-0.2325`, strongly motivating evaluation of a log-target transform for Linear Regression.

**Table 3: Numerical Descriptive Statistics (`n = 9,273` Cleaned Listings)**

| Feature | Mean | Std | Min | Q1 | Median | Q3 | P95 | P99 | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `manufacture_year` | `2006.78` | `9.85` | `1956` | `2001` | `2009` | `2015` | `2018` | `2019` | `2024` | `-1.0634` |
| `engine_cc` | `1259.25` | `405.06` | `600.0` | `1000.0` | `1300.0` | `1500.0` | `1997.0` | `2352.8` | `4800.0` | `0.5170` |
| `price` *(orig. units)* | `53.70` | `43.37` | `2.65` | `26.50` | `43.50` | `69.81` | `125.00` | `223.42` | `790.00` | `3.4380` |

**Table 4: Categorical Powertrain & Transmission Breakdown (`n = 9,273`)**

| Feature | Category | Count | Share (%) | Median Price | Mean Price | Median Year |
|---|---|---:|---:|---:|---:|---:|
| `fuel_type` | `Petrol` | `7,447` | `80.31%` | `38.77` | `49.95` | `2008` |
| `fuel_type` | `Hybrid` | `1,185` | `12.78%` | `73.75` | `82.98` | `2015` |
| `fuel_type` | `Diesel` | `577` | `6.22%` | `25.00` | `40.79` | `1996` |
| `fuel_type` | `Electric` | `64` | `0.69%` | `53.50` | `64.34` | `2014` |
| `transmission` | `Automatic` | `6,014` | `64.85%` | `61.50` | `69.69` | `2012` |
| `transmission` | `Manual` | `3,259` | `35.15%` | `22.95` | `24.19` | `2003` |

### 8.2 Visual Analysis and Modeling Implications

![Figure 1: Distribution of Historical Used Vehicle Listing Prices](figures/price_distribution.png)

*Figure 1: Histogram of `price` (original unconverted dataset units) across `9,273` cleaned listings showing pronounced right skew (skewness `3.438`, median `43.5`, mean `53.70`, upper tail extending to `790.0`).*

![Figure 2: Top 10 Vehicle Brands by Listing Volume](figures/top_vehicle_brands.png)

*Figure 2: Horizontal bar chart of the top 10 brands. `TOYOTA` (`2,959`, `31.91%`) and `SUZUKI` (`2,355`, `25.40%`) dominate marketplace supply; the top 10 brands cover `90.21%` of all listings across `47` brands and `1,514` unique models (`1,346` models have `< 10` records).*

![Figure 3: Manufacture Year vs. Historical Listing Price](figures/year_vs_price.png)

*Figure 3: Aggregate 2D hexbin density overlaid with yearly median listing price markers (`n >= 10` per year). Demonstrates a strong positive, nonlinear depreciation relationship (Pearson `r = 0.5048`, Spearman `rho = 0.6524`) with steeper price increases among post-2010 vehicles.*

![Figure 4: Engine Capacity (cc) vs. Historical Listing Price](figures/engine_vs_price.png)

*Figure 4: Aggregate 2D hexbin density overlaid with 250 cc binned medians. Overall linear correlation is moderate (Pearson `r = 0.2001`, Spearman `rho = 0.0949`), with dense clustering in Sri Lankan compact commuter brackets (`<= 1000 cc`: `3,582`; `1001–1500 cc`: `4,541`) and strong interaction with brand and age (`r = -0.4044` between `engine_cc` and `manufacture_year`).*

![Figure 5: Listing Price Distribution by Fuel Type](figures/fuel_type_vs_price.png)

*Figure 5: Box plot of aggregate price quartiles by `fuel_type`. Higher `Hybrid` (`73.75`) and `Electric` (`53.50`) medians relative to `Petrol` (`38.77`) and `Diesel` (`25.00`) are heavily confounded by vehicle age (median year `2015` for `Hybrid` vs. `1996` for `Diesel`).*

![Figure 6: Listing Price Distribution by Transmission Type](figures/transmission_vs_price.png)

*Figure 6: Box plot comparing `Automatic` (median `61.50`, median year `2012`) and `Manual` (median `22.95`, median year `2003`) listings, reflecting combined transmission preference and newer import vintage.*

![Figure 7: Pairwise Pearson Correlation Heatmap of Numerical and Binary Features](figures/numerical_correlation.png)

*Figure 7: Pearson correlation matrix across continuous and binary equipment features. Confirms `manufacture_year` (`r = 0.5048`) as the strongest linear numeric predictor, moderate positive inter-correlation among binary comfort features (`air_condition`, `power_steering`, `power_mirror`, `power_window`), and complete absence of exact collinearity (`|r| = 1.0`) after dropping deterministic `Millage(KM)`.*

---

## 9. Feature Engineering

Feature definition was formalized in `src/feature_engineering.py` and serialized to the authoritative contract `models/feature_schema.json`. Rather than inventing noisy synthetic ratios or redundant linear combinations (such as `vehicle_age = 2025 - manufacture_year`, which is perfectly collinear with `manufacture_year` and adds no information for either linear or tree models), the feature set preserves the exact `11` clean, domain-meaningful vehicle specifications available to an end user at inference time (Table 5).

**Table 5: Canonical 11-Feature Prediction Schema (`models/feature_schema.json`)**

| # | Feature Name | Role | Dtype | Constraints / Cardinality (Cleaned Data) |
|---|---|---|---|---|
| 1 | `brand` | Categorical | `string` | Non-empty (`47` unique; `46` in refit training set) |
| 2 | `model` | Categorical | `string` | Non-empty (`1,514` unique; `1,530` `(brand, model)` pairs) |
| 3 | `transmission` | Categorical | `string` | Controlled: `{"Automatic", "Manual"}` |
| 4 | `fuel_type` | Categorical | `string` | Controlled: `{"Petrol", "Hybrid", "Diesel", "Electric"}` |
| 5 | `town` | Categorical | `string` | Non-empty (`107` unique; `106` in refit training set) |
| 6 | `manufacture_year` | Numerical | `int64` | Bounded `[1950, 2025]` (observed `1956–2024`) |
| 7 | `engine_cc` | Numerical | `float64` | Bounded `(0.0, 8000.0]` (observed `600.0–4800.0`) |
| 8 | `air_condition` | Binary | `int64` | `{0, 1}` (`98.00%` available) |
| 9 | `power_steering` | Binary | `int64` | `{0, 1}` (`91.19%` available) |
| 10 | `power_mirror` | Binary | `int64` | `{0, 1}` (`74.45%` available) |
| 11 | `power_window` | Binary | `int64` | `{0, 1}` (`81.73%` available) |

**Explicitly Excluded from Model Inputs (`X`):** `price` (target), `listing_date` (temporal evaluation metadata only, unavailable as a vehicle attribute for future estimation), and internal split identifiers (`row_id`, `vehicle_group_id`, `primary_split`, `chronological_split`). All training-time transformations (`OneHotEncoder`, `StandardScaler`, target transforms, and CatBoost ordered target statistics) are fit exclusively inside training partitions.

---

## 10. Dataset Splitting and Data Leakage Prevention

### 10.1 Deterministic Vehicle Grouping
Post-cleaning diagnostics revealed `231` extra rows sharing all `12` cleaned columns except `listing_date` (`184` groups) and `1,017` extra rows sharing the `7` core vehicle attributes (`brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`) across `685` multi-row groups (`1,702` rows total, maximum group size `15`). Random row-level splitting would place near-identical relistings of the same vehicle into both training and test sets, artificially deflating test error.

To eliminate this leakage vector, `src/feature_engineering.py` assigns each row a deterministic group identifier (`veh_<16-hex>`) computed as the SHA-256 hash of the canonical JSON tuple of the `7` core attributes (explicitly excluding `price` and `listing_date`). Across `9,273` cleaned rows, this yielded **`8,256` unique vehicle groups**. Groups are carefully interpreted as *possible relistings or identical-specification vehicles*, not confirmed identical physical vehicles.

### 10.2 Primary Group-Aware Split and Secondary Chronological Check
`src/data_split.py` applied two-stage `GroupShuffleSplit` (`random_state = 42`, targeting 70/15/15) on `vehicle_group_id` to produce disjoint `train`, `validation`, and `test` partitions (Table 6). Automated assertions verified **`0` group overlap**, **`0` row overlap**, complete accounting (`9,273 / 9,273`), and deterministic reproducibility.

**Table 6: Primary Group-Aware Split and Secondary Chronological Split Summary**

| Protocol | Partition | Rows | Share (%) | Unique Groups | Listing Date Span | Median Price | Mean Price |
|---|---|---:|---:|---:|---|---:|---:|
| **Primary (Group-Aware)** | `train` | `6,440` | `69.45%` | `5,779` | `2024-12-03` – `2025-02-05` | `43.32` | `53.37` |
| **Primary (Group-Aware)** | `validation` | `1,406` | `15.16%` | `1,238` | `2024-12-04` – `2025-02-05` | `42.75` | `52.87` |
| **Primary (Group-Aware)** | `test` *(held-out)* | `1,427` | `15.39%` | `1,239` | `2024-12-04` – `2025-02-05` | `45.50` | `56.02` |
| **Secondary (Chronological)** | `chrono_train` *(purged)* | `7,360` | — | `6,719` | `2024-12-03` – `2025-02-02` | — | — |
| **Secondary (Chronological)** | `chrono_test` | `1,585` | — | `1,537` | `2025-02-03` – `2025-02-05` | — | — |

In the secondary chronological protocol (`cutoff = 2025-02-03`), `328` rows spanning `196` vehicle groups that appeared on both sides of the temporal boundary were purged from `chrono_train` (`7,688 → 7,360`), ensuring strict zero group overlap during temporal robustness verification. Training coverage analysis also revealed that `11.07%` of primary test rows (and `10.23%` after refitting on `train + validation`) involved `brand_model` pairs unseen during training, directly motivating the runtime `Rare`/`Unseen` warning system.

---

## 11. Linear Regression Baseline

To establish a transparent, fast benchmark, `src/train_baseline.py` implemented a leak-free `scikit-learn` `Pipeline` combining a `ColumnTransformer`—applying `OneHotEncoder(handle_unknown="ignore")` to the `5` categorical features, `StandardScaler` to the `2` numeric features, and passthrough for the `4` binary indicators—with ordinary least squares `LinearRegression`. All predictions were evaluated on the original target scale using a nonnegative floor (`np.maximum(pred, 0.0)`).

On the `1,406`-row validation set (Table 7), raw-scale OLS (`linear_regression_raw`) struggled with right-skewed prices (MAE `8.3504`, RMSE `18.0572`, R² `0.8129`, and `15` raw negative predictions). Transforming the target via `log1p(price)` (`linear_regression_log1p`, inverted via `expm1`) eliminated negative predictions (`0` raw negatives) and substantially improved validation performance to MAE **`6.2977`**, RMSE **`14.9156`**, and R² **`0.8723`**. A regularized `ridge_regression_log1p` (`alpha = 1.0`) reference model was also evaluated separately (Val MAE `5.9846`), while genuine `linear_regression_log1p` was locked as the official baseline per the experimental design.

**Table 7: Baseline Linear Model Validation Comparison (`n = 1,406`, Original Price Scale)**

| Configuration | Target Transform | Val MAE | Val RMSE | Val R² | Val Median AE | Val MAPE (%) | Raw Neg. Preds | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `linear_regression_raw` | `raw` | `8.3504` | `18.0572` | `0.8129` | `4.0115` | `22.81%` | `15` | `0.3458` |
| **`linear_regression_log1p` (Selected)** | **`log1p`** | **`6.2977`** | **`14.9156`** | **`0.8723`** | **`2.6920`** | **`15.24%`** | **`0`** | **`0.3152`** |
| `ridge_regression_log1p` *(reference)* | `log1p` | `5.9846` | `13.4831` | `0.8957` | `2.9314` | `13.89%` | `0` | `0.0688` |

---

## 12. Advanced CatBoost Regression Model

### 12.1 Justification for Selecting CatBoost
`CatBoostRegressor` (Prokhorenkova et al., 2018) was selected as the advanced modeling architecture over standard linear models and generic one-hot tree ensembles for four domain-specific technical reasons:

1. **Native High-Cardinality Categorical Processing:** The dataset contains `1,514` unique models (`1,530` `brand_model` pairs), `107` towns, and `47` brands, with `1,346` models having fewer than `10` listings. One-hot encoding expands feature dimensionality into sparse binary columns where rare trims suffer high variance and unseen trims collapse to zero weight. CatBoost encodes categoricals natively via **ordered target statistics**, mitigating target leakage and prediction shift without manual one-hot explosion.
2. **Nonlinear Depreciation and Feature Interactions:** Vehicle valuation depends heavily on multi-way interactions (e.g., `brand × model × manufacture_year × engine_cc × fuel_type`). CatBoost's symmetric (oblivious) decision trees naturally capture high-order interactions while acting as a structural regularizer against overfitting.
3. **Resilience to Right-Skewed Price Tails:** Unlike additive linear models sensitive to high-value leverage points, tree-based partitioning isolates luxury and niche price brackets cleanly even on the raw target scale.
4. **Compact, Portable Inference Artifact:** CatBoost serializes to a self-contained native binary (`models/catboost_model.cbm`, `5.37 MiB`) with deterministic `~13 ms` batch inference and no external preprocessing encoder dependencies at scoring time.

### 12.2 Default CatBoost Validation Results
Default CatBoost (`depth = 6`, `learning_rate = 0.05`, `iterations = 500`, `l2_leaf_reg = 3.0`, `loss_function = RMSE`, `random_seed = 42`) was evaluated in `src/train_catboost.py` on both `raw` and `log1p` target scales:
- `catboost_default_raw`: Val MAE `6.5375`, Val RMSE **`11.6919`**, Val R² **`0.9216`** (`5.99 s`).
- `catboost_default_log1p`: Val MAE **`6.3316`**, Val RMSE `13.5892`, Val R² `0.8940` (`6.67 s`).

Notably, even untuned raw CatBoost reduced validation RMSE from `14.9156` (Baseline) to `11.6919`, motivating systematic tuning of tree depth, iterations, learning rate, regularization, and target transform.

---

## 13. Hyperparameter Tuning and Model Selection

`src/tune_model.py` executed a **bounded deterministic 10-trial manual search** (`T01`–`T10`, `random_seed = 42`) strictly on `train` (`6,440`) → `validation` (`1,406`) with `early_stopping_rounds = 50`, keeping `test.csv` completely untouched. Primary selection minimized validation MAE on the original price scale, supported by RMSE and R². All `10` trials succeeded (`0` failed; persisted in `reports/tuning_results.json`), as detailed in Table 8.

**Table 8: Bounded 10-Trial CatBoost Hyperparameter Tuning Results (`train → validation`, `n = 1,406`)**

| Trial ID | Target | Depth | LR | Max Iter | L2 Reg | Rand Str | Eff. Trees | Val MAE | Val RMSE | Val R² | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T01_log1p_d6_lr005_i500_l23` | `log1p` | `6` | `0.05` | `500` | `3.0` | `1.0` | `500` | `6.3316` | `13.5892` | `0.8940` | `5.98` |
| `T02_log1p_d6_lr005_i800_l23` | `log1p` | `6` | `0.05` | `800` | `3.0` | `1.0` | `800` | `6.0646` | `13.4801` | `0.8957` | `8.89` |
| `T03_log1p_d8_lr005_i800_l25` | `log1p` | `8` | `0.05` | `800` | `5.0` | `1.0` | `529` | `6.1073` | `14.0753` | `0.8863` | `10.04` |
| `T04_log1p_d8_lr003_i800_l23` | `log1p` | `8` | `0.03` | `800` | `3.0` | `0.5` | `800` | `6.0568` | `14.1633` | `0.8849` | `13.68` |
| `T05_log1p_d6_lr010_i500_l25` | `log1p` | `6` | `0.10` | `500` | `5.0` | `1.0` | `489` | `5.9188` | `13.0671` | `0.9020` | `5.56` |
| `T06_log1p_d4_lr010_i800_l23` | `log1p` | `4` | `0.10` | `800` | `3.0` | `1.0` | `784` | `6.2204` | `13.9999` | `0.8875` | `5.72` |
| `T07_log1p_d6_lr005_i800_l210` | `log1p` | `6` | `0.05` | `800` | `10.0` | `2.0` | `774` | `6.3516` | `13.4389` | `0.8964` | `8.85` |
| `T08_raw_d6_lr005_i800_l23` | `raw` | `6` | `0.05` | `800` | `3.0` | `1.0` | `799` | `6.1377` | `11.3336` | `0.9263` | `9.40` |
| **`T09_raw_d8_lr005_i800_l25`** | **`raw`** | **`8`** | **`0.05`** | **`800`** | **`5.0`** | **`1.0`** | **`778`** | **`5.8117`** | **`11.0710`** | **`0.9297`** | **`13.72`** |
| `T10_raw_d4_lr010_i300_l210` | `raw` | `4` | `0.10` | `300` | `10.0` | `2.0` | `299` | `7.4097` | `12.4014` | `0.9117` | `2.05` |

**Selected Model:** Trial **`T09_raw_d8_lr005_i800_l25`** achieved the lowest validation MAE (`5.8117`), lowest validation RMSE (`11.0710`), and highest validation R² (`0.9297`), with near-zero prediction bias (`+0.0988`). Increasing tree depth from `6` to `8` paired with stronger L2 leaf regularization (`5.0`) on the `raw` target allowed CatBoost to capture complex multi-attribute interactions without Jensen's-inequality retransformation bias observed in `log1p` trials (which exhibited systematic negative bias of `-0.86` to `-0.93`).

---

## 14. Model Evaluation and Comparative Results

### 14.1 Final Held-Out Test Evaluation (`n = 1,427`)
Following validation lock-in, `src/evaluate_models.py` refit both the Baseline (`linear_regression_log1p`) and Tuned CatBoost (`T09_raw_d8_lr005_i800_l25`, `iterations = 778`) once on `train + validation` (`7,846` rows, zero group overlap with `test.csv`) and evaluated both models once on the untouched held-out test set (`1,427` rows). Table 9 presents the exact verified test metrics. **R²** represents the proportion of listing price variance explained by the regression model (not classification accuracy), and **neither R² nor MAPE is converted**.

**Table 9: Held-Out Test Set Evaluation Comparison (`n = 1,427`)**

| Model | Target Scale | Test MAE *(Orig. / LKR Equiv.\*)* | Test RMSE *(Orig. / LKR Equiv.\*)* | Test R² | Median AE | Test MAPE | Bias | Refit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`linear_regression_log1p`) | `log1p` | `7.1357` (`LKR 713,570`) | `20.2873` (`LKR 2,028,730`) | `0.8113` | `2.6385` | `14.97%` | `-2.2586` | `0.44` | `0.0250` |
| **Tuned CatBoost (`T09_raw_d8_lr005_i800_l25`)** | **`raw`** | **`6.1654` (`LKR 616,540`)** | **`12.6881` (`LKR 1,268,810`)** | **`0.9262`** | **`3.0768`** | **`13.88%`** | **`-0.9111`** | **`13.86`** | **`0.0126`** |
| **Relative Improvement (CatBoost vs. Baseline)** | — | **`-13.60%` MAE** | **`-37.46%` RMSE** | **`+0.1149`** | `+0.4383` | **`-1.09 pp`** | Less bias | — | `2×` faster |

*\*LKR equivalents apply the documented working assumption (`1 dataset unit = 1 LKR Lakh = LKR 100,000`).*

![Figure 8: Held-Out Test Error Comparison (MAE and RMSE)](figures/model_error_comparison.png)

*Figure 8: Comparison of held-out test MAE and RMSE (`n = 1,427`) in original dataset units. Tuned CatBoost reduces MAE by `13.60%` and RMSE by `37.46%` relative to Linear Regression.*

![Figure 9: Held-Out Test Coefficient of Determination (R²) Comparison](figures/model_r2_comparison.png)

*Figure 9: Held-out test R² comparison (`0.9262` for Tuned CatBoost vs. `0.8113` for Linear Regression Baseline), reflecting a `+0.1149` gain in explained price variance.*

![Figure 10: Aggregated Actual vs. Predicted Listing Prices on Held-Out Test Set](figures/actual_vs_predicted_aggregated.png)

*Figure 10: Aggregate actual vs. predicted diagnostic comparison showing tighter alignment along the identity line for CatBoost across mid- and upper-price ranges, where Linear Regression exhibits large tail errors.*

![Figure 11: Residual Error Distribution on Held-Out Test Set](figures/residual_distribution.png)

*Figure 11: Residual distributions on `test.csv` (`n = 1,427`). CatBoost residuals are more tightly concentrated around zero with substantially shorter extreme error tails and smaller mean bias (`-0.9111` vs. `-2.2586`).*

### 14.2 Subgroup Performance: Seen vs. Rare vs. Unseen `brand_model` Pairs
A critical finding of this study emerges when disaggregating held-out test errors by training-set frequency of `(brand, model)` pairs (`7,846`-row refit population), shown in Table 10.

**Table 10: Held-Out Test Subgroup Evaluation (`n = 1,427`)**

| Subgroup | `n` | Share (%) | Baseline MAE | Baseline RMSE | CatBoost MAE | CatBoost RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `seen_brand_model` (`freq >= 1`) | `1,281` | `89.77%` | `5.1821` | `13.9633` | `5.5559` | **`11.3696`** |
| `seen_common_brand_model_ge_10` (`freq >= 10`) | `1,027` | `71.97%` | **`3.8895`** | **`6.7098`** | `4.4067` | `7.1150` |
| `seen_rare_brand_model_1_to_9` (`1 <= freq <= 9`) | `254` | `17.80%` | `10.4086` | `28.3067` | **`10.2023`** | **`21.1484`** |
| **`unseen_brand_model` (`freq == 0`)** | **`146`** | **`10.23%`** | `24.2759` | `48.0837` | **`11.5133`** | **`20.9597`** |
| `rare_or_unseen_lt_10_overlapping` (`freq < 10`) | `400` | `28.03%` | `15.4702` | `36.7791` | **`10.6808`** | **`21.0797`** |

On very common models (`freq >= 10`, `71.97%` of test), the log-linear baseline achieves slightly lower MAE (`3.8895` vs. `4.4067`) and Median AE (`2.6385` vs. `3.0768` overall) because one-hot coefficients memorize dense model-specific intercepts accurately. However, on **unseen `brand_model` combinations** (`146` rows, `10.23%` of test), Linear Regression suffers catastrophic failure (MAE `24.2759`, RMSE `48.0837`) because unseen one-hot columns receive zero weight. CatBoost cuts unseen-model MAE by **`52.57%`** (`11.5133`) and RMSE by **`56.41%`** (`20.9597`) by generalizing from `brand`, `manufacture_year`, `engine_cc`, `fuel_type`, and `transmission`. Nevertheless, CatBoost's error on rare (`10.20`) and unseen (`11.51`) trims remains more than double its error on common trims (`4.41`), directly justifying explicit runtime coverage warnings in the UI.

### 14.3 Secondary Chronological Robustness Evaluation (`n = 1,585`)
Separate evaluation-only models fit on `chrono_train` (`7,360` rows, `2024-12-03` to `2025-02-02`) and evaluated on `chrono_test` (`1,585` rows, `2025-02-03` to `2025-02-05`) confirmed CatBoost's robustness across a temporal boundary (Table 11), noting the caveat that this 3-day window partially overlaps the primary dataset and is not an independent external dataset.

**Table 11: Secondary Chronological Evaluation (`chrono_train` → `chrono_test`, `n = 1,585`)**

| Model (Evaluation-Only Chronological Refit) | Chrono MAE | Chrono RMSE | Chrono R² | Median AE | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| Baseline (`linear_regression_log1p`) | `6.8362` | `21.4208` | `0.7361` | `2.7958` | `14.98%` |
| **Tuned CatBoost (`T09_raw_d8_lr005_i800_l25`)** | **`6.1314`** | **`14.0003`** | **`0.8873`** | `3.1916` | `15.13%` |

### 14.4 Global Feature Importance (Non-Causal)
CatBoost's internal prediction-value-change feature importance (Figure 12) indicates that `manufacture_year` (`32.72%`), `brand` (`28.06%`), and `engine_cc` (`19.36%`) together account for **`80.14%`** of relative split importance, followed by `transmission` (`7.42%`), `fuel_type` (`6.10%`), `model` (`3.69%`), `town` (`1.52%`), and the four binary equipment indicators (`power_mirror` `0.89%`, `power_window` `0.16%`, `power_steering` `0.07%`, `air_condition` `0.01%`).

![Figure 12: CatBoost Global Feature Importance](figures/catboost_feature_importance.png)

*Figure 12: Relative non-causal feature importance of the locked Tuned CatBoost model (`T09_raw_d8_lr005_i800_l25`).*

---

## 15. System Architecture

LankaAuto AI enforces strict separation between offline data/training pipelines and the lightweight online inference runtime. The deployed web application has **zero runtime dependency on raw or processed CSV files** and never executes model training at startup.

```mermaid
flowchart LR
    subgraph Offline["Offline Data & Training Pipeline (Local Only)"]
        RAW["data/raw/car_price_dataset.csv<br/>(9,788 x 17, Git-Excluded)"] --> AUDIT["src/data_audit.py"]
        RAW --> PREP["src/preprocessing.py"]
        PREP --> CLEAN["data/processed/vehicles_cleaned.csv<br/>(9,273 x 13, Git-Excluded)"]
        CLEAN --> EDA["src/eda.py<br/>(7 EDA PNGs)"]
        CLEAN --> SPLIT["src/feature_engineering.py<br/>src/data_split.py"]
        SPLIT --> TRAIN["src/train_models.py<br/>(Baseline + 10-Trial CatBoost)"]
        SPLIT --> COVGEN["src/coverage_metadata.py"]
    end

    subgraph Artifacts["Tracked Runtime Artifacts (~5.45 MiB)"]
        CBM["models/catboost_model.cbm<br/>(5.37 MiB, SHA-256 Verified)"]
        SCHEMA["models/feature_schema.json"]
        META["models/model_metadata.json"]
        COV["models/training_coverage.json<br/>(80.9 KiB, Aggregate Counts)"]
    end

    subgraph Runtime["Online Inference & Streamlit Cloud Runtime"]
        VAL["src/input_validation.py<br/>(11-Feature Contract)"] --> INF["src/inference.py"]
        LOAD["src/model_loader.py<br/>(@lru_cache + SHA-256 Check)"] --> INF
        INF --> UI["app.py + ui/*<br/>(4-Page Streamlit App)"]
    end

    TRAIN --> CBM
    TRAIN --> META
    SPLIT --> SCHEMA
    COVGEN --> COV
    CBM --> LOAD
    SCHEMA --> VAL
    META --> LOAD
    COV --> INF
    COV --> UI
```

*Figure 13: End-to-end system architecture separating offline local data/training pipelines from the CSV-independent online inference runtime.*

**Table 12: Core Software Modules and Responsibilities**

| Layer | Module(s) | Responsibility |
|---|---|---|
| **Offline Data & EDA** | `src/data_audit.py`, `src/preprocessing.py`, `src/eda.py` | Read-only quality auditing, deterministic cleaning (`9,788 → 9,273`), and aggregate EDA figure generation. |
| **Splitting & Training** | `src/feature_engineering.py`, `src/data_split.py`, `src/train_baseline.py`, `src/train_catboost.py`, `src/tune_model.py`, `src/evaluate_models.py`, `src/train_models.py` | Canonical schema, SHA-256 vehicle grouping, disjoint splits, baseline/CatBoost training, 10-trial tuning, evaluation, and artifact persistence. |
| **Runtime Inference** | `src/input_validation.py`, `src/model_loader.py`, `src/coverage_metadata.py`, `src/inference.py` | Strict 11-feature validation, SHA-256 verified cached `.cbm` loader, aggregate coverage lookup (`common`/`rare`/`unseen`), nonnegative raw prediction service. |
| **Web Application UI** | `app.py`, `ui/components.py`, `ui/overview.py`, `ui/price_estimator.py`, `ui/model_performance.py`, `ui/dataset_methodology.py` | Four-page Streamlit interface with cached loaders, dependent dropdowns, LKR/Lakhs display formatting, charts, and mandatory disclosures. |

---

## 16. Streamlit Application Development

The user interface was developed in `app.py` and the `ui/` package using a restrained navy/white/neutral visual theme (`.streamlit/config.toml`) and modular page dispatch bound to `st.session_state["active_page"]`:

1. **Overview (`ui/overview.py`):** Dynamically loads verified project KPIs from tracked JSON metadata (`9,788` raw records, `9,273` cleaned records across `47` brands, `7,846` training population, `11` features, CatBoost test R² `0.9262`, and MAE `LKR 616,540` / `6.17 Lakhs`), outlines the end-to-end methodology, and provides a direct call-to-action button to the Price Estimator.
2. **Price Estimator (`ui/price_estimator.py`):** Collects all `11` canonical prediction features with brand-dependent model dropdowns sourced from aggregate `models/training_coverage.json` (`46` brands, `1,389` brand-model pairs, `106` towns), plus explicit support for entering custom/unseen brands, models, or towns. Clicking `"Estimate Listing Price"` invokes `src.inference.predict_vehicle_price()`, rendering:
   - **Prominent LKR Amount** (`prediction × 100,000`, e.g., `LKR 7,869,160` for a 2016 `TOYOTA VITZ`) with equivalent **Lakhs** (`78.69 Lakhs`) directly below, while preserving original model outputs unchanged.
   - **Training Coverage Badge (`Common` / `Rare` / `Unseen`):** Derived purely from aggregate training frequencies without fabricating confidence percentages or prediction intervals.
   - **Mandatory Disclosures:** Always displays *"Historical listing price estimate based on data collected from 3 December 2024 to 5 February 2025. This is not a current market valuation."* and *"Currency conversion assumes the source dataset expresses prices in LKR lakhs."*
3. **Model Performance (`ui/model_performance.py`):** Displays held-out test KPIs (`n = 1,427`), Linear Regression vs. CatBoost comparison tables, unconverted R² and MAPE values, all `5` evaluation figures, seen/rare/unseen subgroup tables, the secondary chronological check with its 3-day window caveat, and the `10`-trial hyperparameter tuning summary.
4. **Dataset & Methodology (`ui/dataset_methodology.py`):** Presents Kaggle provenance, cleaning reconciliation, deterministic mileage exclusion, canonical 11-feature schema, group-aware split summary, aggregate EDA highlights, and documented governance/data limitations with zero row-level exposure.

---

## 17. Public Deployment

LankaAuto AI was deployed to **Streamlit Community Cloud** from the public GitHub repository (`savindumenake/LankaAuto-AI`, branch `main`, commit `1e1eaa7`, entry point `app.py`, Python `3.12`) and is live at:

- **Public Application URL:** https://lankaauto-ai.streamlit.app/

### 17.1 Minimal Runtime Manifest and Integrity Controls
To support cloud hosting without exposing raw or processed datasets, `.gitignore` was updated to allow only the two required derived runtime artifacts (`models/catboost_model.cbm` at `5.37 MiB` and `models/training_coverage.json` at `80.9 KiB`, totaling `~5.45 MiB`), paired with `.gitattributes` (`*.cbm binary`) to prevent Windows/Linux line-ending corruption. All raw, cleaned, and split CSV files (`data/raw/*`, `data/processed/*`), `models/baseline_linear_pipeline.joblib`, `.venv/`, and secrets remain strictly excluded from Git. The minimal runtime bundle comprises exactly `36` files (`app.py`, `.streamlit/config.toml`, `requirements.txt`, `6` UI modules, `7` inference/schema modules, `4` model/schema JSON & `.cbm` artifacts, and `16` read-only report JSON/PNG display files). On startup, `src/model_loader.py` verifies the SHA-256 digest of `models/catboost_model.cbm` (`30186883…22AA905`) before caching the model in memory.

### 17.2 Production Verification Status (Honest Record)
- **Verified Cloud Render Evidence:** The project owner confirmed public deployment at `https://lankaauto-ai.streamlit.app/` and provided screenshots confirming that all four cloud-hosted pages (`Overview`, `Price Estimator`, `Model Performance`, and `Dataset & Methodology`) render cleanly on Streamlit Community Cloud.
- **Unperformed Automated Live-Browser Checks:** Automated live-browser inspection via Chrome DevTools could not execute in the local development environment because Chrome remote debugging was unavailable (`DevToolsActivePort` ENOENT). Accordingly, live-cloud interactive clicks (incognito check, live form submit, and `1440×900` / `390×844` responsive viewport verification) are recorded honestly as unchecked in `reports/production_verification_checklist.md` rather than fabricated.

---

## 18. Testing and Validation

Quality assurance spanned unit testing, Streamlit UI integration testing (`AppTest`), CLI inference smoke testing, dependency auditing, and isolated clean-bundle simulation (Table 13).

**Table 13: Automated Verification and Validation Summary**

| Verification Check | Command / Scope | Verified Result |
|---|---|---|
| **Full Automated Test Suite** | `python -m pytest -v` (`10` test modules) | **`36 passed, 3 warnings in 36.14s`** (Python `3.12.7`) |
| **Dependency Compatibility** | `python -m pip check` (`requirements.txt`, `10` direct packages) | **`No broken requirements found.`** (zero Windows-only packages) |
| **Inference CLI Smoke Test** | `python -m src.inference --demo` (`4` test cases) | **`4 / 4 passed`** (Common `TOYOTA VITZ` 2016 → `78.6916` / `common`, `284` recs; Unseen `TOYOTA YARIS CROSS HYBRID GR` 2022 → `148.3632` / `unseen` warning; `engine_cc = -500.0` → `ValueError`; missing `.cbm` → `FileNotFoundError`) |
| **Isolated Deployment Simulation** | Clean `36`-file bundle with **zero `data/` folder** | **Passed** (`AppTest` across all 4 pages, real LKR/Lakhs prediction `LKR 7,869,160` / `78.69 Lakhs`, disclosures, and corrupt-model SHA-256 rejection) |
| **Cryptographic Integrity** | SHA-256 check across raw/cleaned CSVs and 4 runtime artifacts | **All `6 / 6` checksums verified unchanged** |

The `36` automated `pytest` tests cover: data quality auditing (`test_data_audit.py`: `5`), preprocessing reconciliation & determinism (`test_preprocessing.py`: `5`), aggregate EDA & PNG generation (`test_eda.py`: `3`), feature schema & deterministic vehicle grouping (`test_feature_engineering.py`: `3`), zero-overlap group & chronological splits (`test_data_split.py`: `2`), baseline/CatBoost training & reload equivalence (`test_model_training.py`: `3`), regression metrics & subgroup isolation (`test_model_evaluation.py`: `3`), strict 11-feature input validation (`test_input_validation.py`: `3`), SHA-256 loader & coverage warnings (`test_inference.py`: `3`), and end-to-end Streamlit `AppTest` navigation, dependent selectors, LKR/Lakhs formatting, caching, and error handling (`test_app.py`: `6`).

---

## 19. Ethical Considerations and Limitations

1. **Historical Asking Prices vs. Current Market Prices:** Source listings span only `64` days (`2024-12-03` to `2025-02-05`) and capture seller-posted asking prices rather than confirmed transaction prices or current market valuations. Macroeconomic shifts, import-policy revisions, or exchange-rate fluctuations render historical predictions unsuitable as certified financial appraisals.
2. **Unverified Currency Unit Assumption:** Because the Kaggle publisher did not explicitly confirm the unit of `price`, LKR formatting (`prediction × 100,000`) and Lakhs labeling remain a documented working assumption transparently disclosed on every prediction screen and report.
3. **Absence of Genuine Odometer Mileage and Condition Grades:** Excluding synthetic `Millage(KM)` prevented exact collinearity, but left the model without true odometer readings, accident/service records, ownership counts, or physical condition grades—key real-world price determinants that explain part of the residual variance.
4. **Long-Tail Sparsity and Representation Bias:** Marketplace supply is heavily skewed toward `TOYOTA` (`31.91%`) and `SUZUKI` (`25.40%`), while `1,346` of `1,514` models have fewer than `10` records. Predictions for rare (`MAE 10.20`) and unseen (`MAE 11.51`) trims carry substantially higher uncertainty than common models (`MAE 4.41`), mitigated ethically via transparent `Rare`/`Unseen` badges rather than uncalibrated confidence claims.
5. **Data Governance, Licensing Uncertainty, and Non-Republication:** Although the Kaggle upload declares an MIT license, upstream marketplace terms from Ikman.lk (Saltside Technologies AB) restrict unauthorized copying or redistribution and Riyasewana.com permissions remain unverified. No third-party legal clearance has been obtained or claimed. Accordingly, **the cleaned dataset has not been independently republished**, and all raw, cleaned, and split CSVs remain excluded from Git. The project owner elected to include only the derived CatBoost model weights (`5.37 MiB`) and aggregate category counts (`80.9 KiB`, containing zero row-level records, prices, or PII) for academic Streamlit Community Cloud deployment while documenting this licensing uncertainty transparently.

---

## 20. Conclusion

LankaAuto AI demonstrates a complete, disciplined machine learning lifecycle applied to a real Sri Lankan tabular pricing problem. Rigorous auditing prevented severe methodological pitfalls—most notably identifying and removing deterministic synthetic mileage (`r = -1.0`) and preventing relisting leakage via deterministic 7-attribute group-aware splitting (`0` group overlap across `8,256` vehicle groups). On the untouched `1,427`-row held-out test set, the tuned CatBoost Regressor (`T09_raw_d8_lr005_i800_l25`) substantially outperformed the `log1p` Linear Regression baseline, lowering MAE by **`13.60%`** (`6.1654` vs. `7.1357`), reducing RMSE by **`37.46%`** (`12.6881` vs. `20.2873`), raising R² to **`0.9262`** (vs. `0.8113`), and cutting error on unseen `brand_model` combinations by more than half (`11.5133` vs. `24.2759`).

Packaged into a CSV-independent inference service backed by SHA-256 verification, strict input validation, `36` passing automated tests, and transparent ethical/governance disclosures, the system is publicly accessible at https://lankaauto-ai.streamlit.app/. Future work—contingent on authorized data collection—would benefit most from incorporating verified odometer readings, vehicle condition grades, confirmed transaction prices, and periodic temporal retraining to track post-2025 market shifts.

---

## 21. References

1. Nirmal, P. *SriLankan Vehicle(Car) Price Dataset*. Kaggle. Available at: https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset (Accessed: 6 December 2026).
2. Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased Boosting with Categorical Features. *Advances in Neural Information Processing Systems (NeurIPS 2018)*, Vol. 31.
3. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference (SciPy 2010)*, 56–61.
5. Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., Gérard-Marchant, P., Sheppard, K., Reddy, T., Weckesser, W., Abbasi, H., Gohlke, C., & Oliphant, T. E. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
6. Streamlit Inc. *Streamlit Documentation*. Available at: https://docs.streamlit.io/ (Software version 1.68.0).
7. Saltside Technologies AB (Ikman.lk). *Terms and Conditions*. Available at: https://ikman.lk/en/terms (Accessed: 6 December 2026).
8. Riyasewana Lanka (Pvt) Ltd. *Riyasewana.com Online Classifieds Portal*. Available at: https://riyasewana.com/ (Accessed: 6 December 2026).

---

## 22. Project Links

| Resource | Link / Repository Path | Status |
|---|---|---|
| **Live Web Application (Streamlit Community Cloud)** | https://lankaauto-ai.streamlit.app/ | Live (`main` @ `1e1eaa7`) |
| **GitHub Repository** | https://github.com/savindumenake/LankaAuto-AI | Public |
| **Original Kaggle Dataset** | https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset | External Source (Prasad Nirmal) |
| **Academic Data Card** | `data/DATA_CARD.md` | Tracked in Repository |
| **License & Governance Notice** | `data/LICENSE_NOTICE.md` | Tracked in Repository |
| **Submission Evidence Summary** | `reports/submission_evidence.md` | Tracked in Repository |
| **Production Verification Checklist** | `reports/production_verification_checklist.md` | Tracked in Repository |
| **Cleaned Dataset Republication** | *Not independently republished* | Intentionally withheld pending upstream marketplace clearance |
