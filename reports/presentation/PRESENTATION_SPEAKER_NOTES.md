# LankaAuto AI — Five-Minute Presentation Speaker Notes (CM3720)

**Target Duration:** `5 minutes 00 seconds` (`300 seconds`, ~`650` spoken words at ~`130 words/min`)  
**Speaking Style:** Simple, clear, natural spoken English suitable for a live academic viva/assessment.

---

## Master Timing Schedule

| Slide | Section Title | Time Window | Duration | Target Words |
|---|---|---|---:|---:|
| **Slide 1** | Project Title and Introduction | `0:00 – 0:30` | `30s` | ~65 |
| **Slide 2** | Problem Statement and Objectives | `0:30 – 1:00` | `30s` | ~65 |
| **Slide 3** | Dataset and Data Preprocessing | `1:00 – 1:40` | `40s` | ~85 |
| **Slide 4** | Exploratory Data Analysis and Feature Engineering | `1:40 – 2:15` | `35s` | ~75 |
| **Slide 5** | Machine Learning Methodology and Model Selection | `2:15 – 2:55` | `40s` | ~85 |
| **Slide 6** | Model Evaluation and Comparative Results | `2:55 – 3:40` | `45s` | ~95 |
| **Slide 7** | Live Application Demonstration | `3:40 – 4:25` | `45s` | ~95 |
| **Slide 8** | Limitations and Conclusion | `4:25 – 5:00` | `35s` | ~75 |
| **Total** | **Complete Presentation** | **`0:00 – 5:00`** | **`300s`** | **~640** |

---

## Slide-by-Slide Verbatim Spoken Script

### Slide 1: Project Title and Introduction (`0:00 – 0:30` | `30s`)
> `[Show Slide 1 — point to the title and three KPI summary cards]`
>
> Good afternoon. Today I am presenting **LankaAuto AI**, my individual machine learning project for CM3720. The goal of this project is to predict historical used vehicle listing prices in Sri Lanka and deliver those predictions through a live, public web application on Streamlit Community Cloud.
>
> Starting from nearly ten thousand vehicle listings, I built a clean, leakage-free pipeline using **9,273** records, verified everything with **36** automated tests, and deployed a tuned CatBoost model that explains **92.62%** of listing price variance.

---

### Slide 2: Problem Statement and Objectives (`0:30 – 1:00` | `30s`)
> `[Advance to Slide 2 — gesture between Problem column and Objectives column]`
>
> Estimating used car prices in Sri Lanka is difficult because online classifieds contain **47** brands and over **1,500** different vehicle models. Prices also depend on nonlinear interactions between manufacture year, engine size, fuel type, and transmission, while rare models have very few listings.
>
> My four objectives were: first, audit and clean the data strictly to used, non-leased vehicles; second, prevent relisting leakage across splits; third, compare a Linear Regression baseline against CatBoost; and fourth, deploy a transparent web app with honest warnings.

---

### Slide 3: Dataset and Data Preprocessing (`1:00 – 1:40` | `40s`)
> `[Advance to Slide 3 — trace the preprocessing pipeline diagram left to right]`
>
> The dataset comes from Kaggle, compiled by Prasad Nirmal from **Ikman.lk** and **Riyasewana.com**, covering a 64-day historical window from **December 2024 to February 2025**. It begins with **9,788** rows and **17** columns.
>
> During data auditing, I found two critical issues. First, ongoing-lease ads often list down-payments instead of full prices, so I removed **18** exact duplicates, **94** brand-new cars, and **403** ongoing-lease listings—leaving **9,273** clean rows. Second, the mileage column followed an exact formula from the year of manufacture, with correlation **-1.0**. Because it was synthetic rather than real odometer data, I dropped it. For licensing reasons, all CSVs stay local and the cleaned dataset has not been republished.

---

### Slide 4: Exploratory Data Analysis and Feature Engineering (`1:40 – 2:15` | `35s`)
> `[Advance to Slide 4 — point to the histogram and Year vs. Price hexbin plot]`
>
> Exploratory analysis showed that listing prices are strongly right-skewed, with a median of **43.5** in original dataset units. Brand supply is concentrated—the top ten brands make up **90.21%** of listings, led by Toyota and Suzuki. As seen on the right, manufacture year has a clear nonlinear relationship with price, while fuel and transmission differences are partly confounded by vehicle age.
>
> For modeling, I locked **11** clean input features: **5** categorical (`brand`, `model`, `transmission`, `fuel_type`, `town`), **2** numeric (`manufacture_year` and `engine_cc`), and **4** binary equipment indicators, without adding redundant age features.

---

### Slide 5: Machine Learning Methodology and Model Selection (`2:15 – 2:55` | `40s`)
> `[Advance to Slide 5 — trace the ML workflow diagram left to right]`
>
> Many vehicles appear multiple times with identical specifications across dates. To prevent relisting leakage, I grouped rows by seven core attributes using a SHA-256 hash—creating **8,256** unique vehicle groups—and ran `GroupShuffleSplit` into **6,440** training, **1,406** validation, and **1,427** untouched held-out test rows, with zero group overlap. A secondary chronological split also confirmed temporal stability.
>
> I compared a `log1p` Linear Regression baseline against `CatBoostRegressor`, chosen because CatBoost handles high-cardinality categories natively via ordered target statistics. After **10** deterministic tuning trials on the validation set, Trial **T09** performed best and was refit once on the **7,846** combined train-and-validation rows.

---

### Slide 6: Model Evaluation and Comparative Results (`2:55 – 3:40` | `45s`)
> `[Advance to Slide 6 — point to the MAE/RMSE bar chart, R² chart, and summary table]`
>
> Here are the final results on the **1,427** untouched held-out test vehicles. Compared to the Linear Regression baseline, tuned CatBoost reduced Mean Absolute Error by **13.60%**—from **7.1357** down to **6.1654**—and reduced RMSE by **37.46%**—from **20.2873** down to **12.6881**.
>
> CatBoost achieved a test **R²** of **0.9262** compared to **0.8113** for the baseline, meaning it explains 92.62% of the variance in listing prices—not classification accuracy—with an unconverted **MAPE** of **13.88%**. Importantly, on unseen brand-model pairs—over **10%** of the test set—CatBoost cut prediction error by more than half, from **24.28** down to **11.51**.

---

### Slide 7: Live Application Demonstration (`3:40 – 4:25` | `45s`)
> `[Advance to Slide 7 — switch browser tab to https://lankaauto-ai.streamlit.app/ if online]`
>
> The model is live at **lankaauto-ai.streamlit.app** on Streamlit Community Cloud. The app uses a minimal **36**-file bundle with zero CSV files, verifies the CatBoost model checksum on startup, and passes all **36** automated `pytest` tests.
>
> On the **Price Estimator** page, selecting a **2016 Toyota Vitz**, 1000cc, Automatic, Petrol in Colombo gives **LKR 7,869,160** prominently, with **78.69 Lakhs** underneath and a **Common** coverage badge based on **284** training records. If a user enters an unseen model, the app warns them explicitly. Every prediction displays two clear notices: prices are **historical asking prices** from December 2024 to February 2025, and the LKR conversion assumes original units represent **LKR lakhs**.

---

### Slide 8: Limitations and Conclusion (`4:25 – 5:00` | `35s`)
> `[Advance to Slide 8 — point to Limitations on the left and Conclusion/Links on the right]`
>
> To conclude honestly, three limitations remain. First, these are historical asking prices rather than current 2026 market prices, and the LKR lakh unit remains a working assumption. Second, true odometer mileage and vehicle condition are missing from the source data, and rare trims still carry higher error. Third, because Ikman.lk and Riyasewana.com redistribution rights are unverified, the cleaned dataset has not been independently republished.
>
> Even with those constraints, LankaAuto AI delivers a reproducible, leak-free ML workflow, strong test performance with **0.9262** R², **36** passing tests, and a clean public web app. Thank you—I am happy to answer any questions.

---

## Live Demo Fallback Plan (Slide 7)
If internet connectivity in the presentation room is unavailable or slow when switching to `https://lankaauto-ai.streamlit.app/`:
1. Open the captured **cloud screenshots** confirming all four deployed pages render on Streamlit Community Cloud (`Overview`, `Price Estimator`, `Model Performance`, `Dataset & Methodology`), or run the identical local app via `streamlit run app.py` (which uses the exact same `models/catboost_model.cbm` artifact).
2. Read the verified demonstration figures directly from Slide 7 (`TOYOTA VITZ`, 2016 → **`LKR 7,869,160`** / **`78.69 Lakhs`**, `Common`, `284` training records).

---

## Optional Q&A Quick Reference *(Outside 5-Minute Script)*
- **Why drop `Millage(KM)`?** Task 03 proved `Millage(KM) = (2025 - YOM) × 11,000` (`r = -1.0`) across all `9,788` rows; keeping it creates exact multicollinearity without adding real mileage signal.
- **Why raw target for CatBoost (`T09`) but `log1p` for Linear Regression?** Raw OLS produced `15` negative predictions (`Val MAE 8.35` → `6.30` with `log1p`). CatBoost handles skew via tree splits and avoided `expm1` retransformation bias (`Val MAE 5.81`, `RMSE 11.07` vs. `13.07+` on `log1p` trials).
- **Why not convert R² or MAPE to LKR?** Both `R²` (`0.9262`, dimensionless variance explained) and `MAPE` (`13.88%`, relative percentage error) are scale-invariant and must remain unconverted.
- **Why wasn't the cleaned dataset uploaded publicly?** Kaggle declares MIT, but Ikman.lk explicitly prohibits redistribution without written permission and Riyasewana.com terms remain unverified; withholding CSVs while sharing reproducible preprocessing code follows responsible research governance.
