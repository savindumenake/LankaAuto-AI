# Exploratory Data Analysis (EDA) Report — Task 05

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Script:** `src/eda.py` (`python -m src.eda`)  
**Dataset:** `data/processed/vehicles_cleaned.csv` (`9,273` rows × `13` columns, SHA-256: `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`)

> **Scope & Interpretation Notice:** This EDA is strictly descriptive on historical seller-posted asking prices (`2024-12-03` to `2025-02-05`) for `USED`, `No Leasing` vehicles. The `price` unit remains unverified and unconverted (`original dataset units`). Associations described below are not causal claims, and full-dataset EDA findings must not be used to leak test information into model tuning.

---

## 1. Numerical Descriptive Statistics

| Feature | Mean | Std | Min | Q1 | Median | Q3 | P95 | P99 | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `manufacture_year` | 2006.78 | 9.8525 | 1956.0 | 2001.0 | 2009.0 | 2015.0 | 2018.0 | 2019.0 | 2024.0 | -1.0634 |
| `engine_cc` | 1259.2479 | 405.0606 | 600.0 | 1000.0 | 1300.0 | 1500.0 | 1997.0 | 2352.8 | 4800.0 | 0.517 |
| `price` | 53.6996 | 43.366 | 2.65 | 26.5 | 43.5 | 69.8111 | 125.0 | 223.42 | 790.0 | 3.438 |

- **`log1p(price)` Skewness:** `-0.2325` (down from `3.438` on the raw scale, indicating a log-target transform is worth evaluating for the Linear Regression baseline in later tasks).
- **Manufacture Year Eras:** `{'<=1989': 730, '1990-1999': 1198, '2000-2009': 2725, '2010-2019': 4573, '2020-2024': 47}`
- **Engine Capacity Brackets:** `{'<=1000 cc': 3582, '1001-1500 cc': 4541, '1501-2000 cc': 1001, '>2000 cc': 149}`

---

## 2. Categorical & Equipment Distributions

- **Brand & Model Diversity:** `47` unique brands, `1,514` unique models (`1,530` `(brand, model)` pairs), `1,346` rare models (`n < 10`). Top 10 brands account for `90.21%` of all listings.

### Fuel Type Distribution

| Fuel Type | Count | Share % | Median Price | Mean Price | Q1–Q3 | Median Year |
|---|---:|---:|---:|---:|---|---:|
| `Petrol` | 7,447 | 80.31% | 38.7739 | 49.95 | 25.5–64.0 | 2008.0 |
| `Hybrid` | 1,185 | 12.78% | 73.75 | 82.9766 | 65.75–89.7 | 2015.0 |
| `Diesel` | 577 | 6.22% | 25.0 | 40.7859 | 16.5–35.0 | 1996.0 |
| `Electric` | 64 | 0.69% | 53.5 | 64.342 | 48.35–64.7875 | 2014.0 |

### Transmission Distribution

| Transmission | Count | Share % | Median Price | Mean Price | Q1–Q3 | Median Year |
|---|---:|---:|---:|---:|---|---:|
| `Automatic` | 6,014 | 64.85% | 61.5 | 69.6906 | 43.0–79.75 | 2012.0 |
| `Manual` | 3,259 | 35.15% | 22.95 | 24.1906 | 14.75–32.0 | 2003.0 |

### Binary Equipment Availability

| Equipment Feature | Available (1) | Share % | Not Available (0) | Median Price (1) | Median Price (0) |
|---|---:|---:|---:|---:|---:|
| `air_condition` | 9,088 | 98.00% | 185 | 44.675 | 13.0 |
| `power_steering` | 8,456 | 91.19% | 817 | 49.5 | 15.5 |
| `power_mirror` | 6,904 | 74.45% | 2,369 | 56.5 | 22.0 |
| `power_window` | 7,579 | 81.73% | 1,694 | 53.9 | 17.5211 |

---

## 3. Visualizations and Analytical Interpretations

### 3.1 Price Distribution Histogram (`reports/figures/price_distribution.png`)
- **What it represents:** Frequency distribution of `price` (in original unconverted dataset units) across all `9,273` cleaned listings, with vertical median and mean markers.
- **Observed patterns:** Strongly right-skewed distribution (skewness `3.438`) with mean `53.6996` exceeding median `43.5` (IQR `26.5`–`69.8111`, P95 `125.0`, max `790.0`).
- **Modeling implications:** Heavy right skew can cause ordinary least squares (Linear Regression) to be sensitive to high-priced tail listings; evaluating a log-transformed target (`log1p(price)`) and reporting both RMSE and MAE is strongly motivated. CatBoost handles skewed targets more naturally via tree splits.
- **Limitations:** Prices are historical asking prices in unverified units, not confirmed sale prices.

### 3.2 Top 10 Vehicle Brands (`reports/figures/top_vehicle_brands.png`)
- **What it represents:** Horizontal bar chart of the 10 most frequent brands by listing volume and share of the dataset.
- **Observed patterns:** Listing supply is concentrated in Japanese/regional makes led by `TOYOTA` (`2,959`, `31.91%`) and `SUZUKI` (`2,355`, `25.4%`), with the top 10 brands covering `90.21%` of all records across `47` total brands.
- **Modeling implications:** High concentration in top brands alongside long-tail brands and `1,514` unique models favors CatBoost's native categorical handling, while Linear Regression will need careful one-hot encoding with `handle_unknown='ignore'` and rare-category regularization.
- **Limitations:** Brand frequency reflects marketplace supply during Dec 2024–Feb 2025 rather than total national vehicle registrations.

### 3.3 Manufacture Year vs. Listing Price (`reports/figures/year_vs_price.png`)
- **What it represents:** Aggregate 2D hexbin density (`n >= 3` per cell) overlaid with yearly median listing price markers (`n >= 10` per year).
- **Observed patterns:** Clear positive, nonlinear association between `manufacture_year` and `price` (Pearson `r = 0.5048`, Spearman `rho = 0.6524`), with steeper median price increases among post-2010 vehicles and wider dispersion in newer years.
- **Modeling implications:** Nonlinear depreciation curves favor tree-based models (CatBoost) over purely linear terms, and deriving vehicle age relative to listing year (or nonlinear/polynomial terms for Linear Regression) should be evaluated in Task 06.
- **Limitations:** Genuine odometer mileage is absent (excluded in Task 04), so `manufacture_year` carries combined age and usage effects; older classic/collector models can also sit above the typical depreciation trend.

### 3.4 Engine Capacity vs. Listing Price (`reports/figures/engine_vs_price.png`)
- **What it represents:** Aggregate 2D hexbin density (`n >= 3` per cell) overlaid with 250 cc binned median listing price markers (`n >= 10` per bin).
- **Observed patterns:** Moderate positive association overall (Pearson `r = 0.2001`, Spearman `rho = 0.0949`), with dense clustering around compact Sri Lankan commuter sizes (`<= 1000 cc` and `1001–1500 cc`) and higher median prices in larger-displacement brackets (`> 2000 cc`).
- **Modeling implications:** Engine displacement provides complementary signal to `manufacture_year` (their Pearson correlation is `-0.4044`), especially for separating kei/compact hatchbacks from sedans and SUVs.
- **Limitations:** Displacement interacts strongly with `brand`, `fuel_type` (e.g., hybrids and EVs), and Sri Lankan import tax tiers; higher `engine_cc` alone does not cause higher price across different vehicle ages.

### 3.5 Fuel Type vs. Listing Price (`reports/figures/fuel_type_vs_price.png`)
- **What it represents:** Box plot of aggregate price quartiles (whiskers at `1.5x IQR`, individual fliers hidden) across fuel categories with sample sizes.
- **Observed patterns:** Median prices differ substantially across categories — `Hybrid` (`n=1,185`, median `73.75`) and `Electric` (`n=64`, median `53.5`) sit above `Petrol` (`n=7,447`, median `38.7739`), whereas `Diesel` (`n=577`, median `25.0`) has the lowest median price.
- **Modeling implications:** `fuel_type` is an informative categorical predictor, but small categories (`Electric`) require careful fold representation and regularization.
- **Limitations:** Differences are strongly confounded by vehicle age and body class (median `manufacture_year` is `2015.0` for `Hybrid` and `2014.0` for `Electric`, vs. `2008.0` for `Petrol` and `1996.0` for `Diesel`). Do not interpret these group medians as causal fuel premiums.

### 3.6 Transmission Type vs. Listing Price (`reports/figures/transmission_vs_price.png`)
- **What it represents:** Box plot of aggregate price quartiles (whiskers at `1.5x IQR`, fliers hidden) comparing `Automatic` and `Manual` listings.
- **Observed patterns:** `Automatic` listings (`n=6,014`, median `61.5`, median year `2012.0`) exhibit substantially higher median listing prices than `Manual` listings (`n=3,259`, median `22.95`, median year `2003.0`).
- **Modeling implications:** `transmission` is a clean binary/categorical feature useful for both Linear Regression and CatBoost.
- **Limitations:** Confounded by `manufacture_year`, `brand`, and `model` (newer and higher-tier Sri Lankan imports are predominantly automatic).

### 3.7 Numerical Feature Correlation Heatmap (`reports/figures/numerical_correlation.png`)
- **What it represents:** Pairwise Pearson correlation matrix across `manufacture_year`, `engine_cc`, the four binary equipment indicators, and `price`.
- **Observed patterns:** `manufacture_year` (`r = 0.5048`) and `engine_cc` (`r = 0.2001`) show the strongest linear associations with `price`. Binary equipment indicators (`air_condition`, `power_steering`, `power_mirror`, `power_window`) are positively inter-correlated with one another and with `manufacture_year` (`r = 0.3349` for `power_mirror`).
- **Modeling implications:** Moderate collinearity among binary equipment features and `manufacture_year` is manageable (especially with Ridge/regularized linear checks or CatBoost), and no exact collinearity (`|r| = 1.0`) remains after dropping deterministic `Millage(KM)` in Task 04.
- **Limitations:** Pearson correlation captures only linear relationships and excludes high-cardinality categorical predictors (`brand`, `model`, `town`).

---

## 4. Recommendations for Task 06 (Feature Engineering & Data Splitting)

1. **Group-Aware Splitting (Essential):** Because Task 04 confirmed `1,017` extra rows sharing the 7-column core vehicle key (`brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`), Task 06 should use **group-aware splitting** (`GroupShuffleSplit` / `GroupKFold`) so relisted vehicles never span train and test sets.
2. **Temporal Validation Check:** Keep `listing_date` as metadata to evaluate whether a chronological holdout behaves consistently with the group-aware split.
3. **Leakage-Free Pipelines:** Fit all encoders, scalers, and optional target transformations strictly inside training folds.
