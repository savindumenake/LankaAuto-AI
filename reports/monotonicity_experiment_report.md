# Manufacture Year Prediction Consistency Experiment Report

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 — Machine Learning  
**Production Model Preserved (Unchanged):** `models/catboost_model.cbm` (SHA-256: `301868837DCC9369FE39B375D7A55F5606A4F2894375D1B34401119CB22AA905`)  
**Experimental Constrained Artifact:** `models/catboost_monotone_experiment.cbm` (SHA-256: `9668EB9384303E46A64B4DD9EF8FC09D710FB211CBC6814A6E5DF5E6387A4ECD`)

> **Scientific Integrity & Governance Notice:** All metrics are evaluated on original unconverted dataset units (historical asking prices from `2024-12-03` to `2025-02-05`). UI display converts values under the documented LKR lakhs working assumption (`1 dataset unit = 1 LKR Lakh = LKR 100,000`), while `R²` (proportion of variance explained, not classification accuracy) and `MAPE` remain unconverted. No predictions were manually clamped or edited to hide reversals, and `models/catboost_model.cbm` remains untouched.

---

## 1. Diagnosis of the Existing Unconstrained Production Model

The deployed CatBoostRegressor (`T09_raw_d8_lr005_i800_l25`, refit on `7,846` train+val rows) was evaluated by holding all 10 non-year features fixed (`town = Colombo`, representative `engine_cc`, `transmission`, `fuel_type`, and binary equipment) and sweeping `manufacture_year` in 1-year increments:

- **Representative 9-Vehicle Panel:** **`9 / 9` (`100.00%`)** vehicles exhibited at least one price decrease as `manufacture_year` increased, across **`27 / 131` (`20.61%`)** adjacent year transitions (maximum single-year drop: **`19.8730`** units; mean drop: `5.7127` units).
- **Broad Validation-Profile Benchmark (`250` unique non-year specs from `validation.csv`):** **`123 / 250` (`49.20%`)** specs exhibited at least one reversal across **`247 / 2240` (`11.03%`)** adjacent year steps (maximum single-year drop: **`21.9413`** units).

### 1.1 Per-Vehicle Reversals vs. Observed Training Data (`train + val`, `n = 7,846`)

| Vehicle (Bucket) | Sweep Years | Train+Val Count | Obs. Year Span | Obs. Yearly Median Drops | Prod. Reversal Steps | Max Prod. Drop (Orig. / LKR*) | Exact Prod. Reversals |
|---|---|---:|---|---:|---:|---:|---|
| `TOYOTA VITZ` (common) | 2005–2024 | 284 | 1999–2019 | 3 | 4 / 19 | 13.6569 (LKR 1,365,690) | 2019→2020 (98.84→95.83, -3.01); 2020→2021 (95.83→93.20, -2.63); 2021→2022 (93.20→79.60, -13.60) (+1 more) |
| `SUZUKI ALTO` (common) | 2005–2024 | 299 | 1997–2019 | 7 | 4 / 19 | 19.8730 (LKR 1,987,300) | 2018→2019 (40.12→38.71, -1.41); 2019→2020 (38.71→37.04, -1.67); 2020→2021 (37.04→36.40, -0.64) (+1 more) |
| `TOYOTA AQUA` (common) | 2011–2024 | 134 | 2012–2018 | 1 | 5 / 13 | 9.7676 (LKR 976,760) | 2011→2012 (70.53→70.22, -0.31); 2019→2020 (124.44→123.46, -0.98); 2020→2021 (123.46→122.46, -1.00) (+2 more) |
| `SUZUKI WAGON R` (common) | 2008–2024 | 159 | 2002–2020 | 5 | 3 / 16 | 19.7240 (LKR 1,972,400) | 2019→2020 (71.52→68.65, -2.87); 2020→2021 (68.65→66.82, -1.83); 2021→2022 (66.82→47.09, -19.72) |
| `DAIHATSU MOVE` (rare) | 2006–2022 | 8 | 2006–2017 | 1 | 3 / 16 | 18.2103 (LKR 1,821,030) | 2019→2020 (71.67→70.43, -1.24); 2020→2021 (70.43→69.79, -0.64); 2021→2022 (69.79→51.58, -18.21) |
| `MICRO PANDA LC 1.0` (rare) | 2010–2022 | 8 | 2012–2018 | 0 | 2 / 12 | 18.9243 (LKR 1,892,430) | 2019→2020 (35.33→32.06, -3.27); 2021→2022 (32.23→13.31, -18.92) |
| `NISSAN CEFIRO` (rare) | 1998–2015 | 8 | 1999–2007 | 1 | 1 / 17 | 0.0256 (LKR 2,560) | 2011→2012 (75.85→75.82, -0.03) |
| `TOYOTA YARIS CROSS HYBRID GR` (unseen) | 2015–2024 | 0 | None | 0 | 3 / 9 | 10.1006 (LKR 1,010,060) | 2020→2021 (159.59→158.46, -1.13); 2021→2022 (158.46→148.36, -10.10); 2022→2023 (148.36→147.12, -1.25) |
| `AUDI A1 RS` (unseen) | 2011–2021 | 0 | None | 0 | 2 / 10 | 4.5615 (LKR 456,150) | 2019→2020 (176.04→175.37, -0.67); 2020→2021 (175.37→170.81, -4.56) |

*Table 1 note: LKR equivalents apply the documented working assumption (`1 dataset unit = LKR 100,000`).*

### 1.2 Plausible Market Behavior vs. Unsupported Model Inconsistencies

1. **Plausible Real-World Market Non-Monotonicity (Observed Data):** In raw classifieds, consecutive model years can genuinely show non-monotonic yearly medians—for instance when generation transitions change trim mix, when newer years contain very few observations (`n = 1`–`3`), or when classic/enthusiast model years command collector premiums. Table 1 records every year transition where observed `train + val` medians themselves dip (`Obs. Yearly Median Drops`).
2. **Unsupported Model Extrapolation & Tree-Split Artifacts:** Across all `9,273` cleaned records, only `47` listings exist in `2020–2024` combined (post-2019 Sri Lankan import restriction era). In unconstrained depth-8 symmetric trees, isolated noisy listings or boundary splits cause sharp zigzag drops (e.g., on unseen `brand_model` combinations or sparsely populated year intervals) even when all other 10 features—including model trim, engine capacity, and equipment—are held strictly identical. Users adjusting only the manufacture year slider/input reasonably expect an identical car specification not to lose predicted value simply by becoming one year newer.

---

## 2. Experimental Constrained Model Setup

- **Model Architecture:** Separate `CatBoostRegressor` trained on **CPU** (`allow_writing_files=False`).
- **Monotonicity Constraint:** `monotone_constraints={"manufacture_year": 1}` (non-decreasing price constraint on `manufacture_year`; all other 10 features unconstrained `0`).
- **Hyperparameters (Exact Locked `T09_raw_d8_lr005_i800_l25`):** `loss_function="RMSE"`, `target_transform="raw"`, `depth=8`, `learning_rate=0.05`, `iterations=800`, `l2_leaf_reg=5.0`, `random_strength=1.0`, `random_seed=42`, `early_stopping_rounds=50` on `train` (`6,440`) → `validation` (`1,406`).
- **Effective Trees:** Unconstrained `T09` stopped at `778` trees (16.08s); Constrained `T09 (+1)` stopped at `719` trees (29.32s).
- **Refit Model:** Refit on `train + validation` (`7,846` rows, `0` group overlap with test) for `719` trees and saved to `models/catboost_monotone_experiment.cbm` (reload verified: `True`).

---

## 3. Validation Comparison (`train` 6,440 → `validation` 1,406)

| Model (Validation Split, `n = 1,406`) | Val MAE | Val RMSE | Val R² | Val MAPE (%) | Median AE | Bias | Profile Violation Rate | Step Reversal Rate | Max Drop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unconstrained (`T09` Baseline) | 5.8117 | 11.0710 | 0.9297 | 15.43% | 3.2796 | 0.0988 | 49.20% (123/250) | 11.88% (266/2240) | 12.9159 |
| **Constrained (`monotone_constraints={"manufacture_year": 1}`)** | **6.1279** | **11.3723** | **0.9258** | **15.30%** | **3.5533** | **-1.5769** | **9.60% (24/250)** | **1.65% (37/2240)** | **1.2919** |

### 3.1 Validation Performance by Training Frequency Subgroup (Common / Rare / Unseen)

| Validation Subgroup | `n` | Share (%) | Unconstrained MAE | Constrained MAE | Unconstrained RMSE | Constrained RMSE | Unconstrained Step Rev. % | Constrained Step Rev. % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Common (`freq >= 10`) | 939 | 66.79% | 4.3463 | 4.6443 | 6.9455 | 7.3095 | 14.08% | 2.93% |
| Rare (`1 <= freq <= 9`) | 315 | 22.40% | 7.9148 | 8.2829 | 15.8189 | 15.8555 | 10.05% | 0.40% |
| Unseen (`freq == 0`) | 152 | 10.81% | 10.5064 | 10.8274 | 17.8086 | 18.5808 | 9.25% | 0.50% |

### 3.2 Visual Comparison

![Representative Vehicle Year-vs-Price Curves](figures/monotonicity_representative_curves.png)

*Figure 1: Predicted listing price across manufacture years for 9 representative common, rare, and unseen vehicles (10 other features held constant). Red dots mark exact reversal transitions in the unconstrained production model; solid navy lines show the constrained experimental model (`monotone_constraints={"manufacture_year": 1}`), which eliminates severe post-2019 drops while leaving minor residual `OnlineCtr`-combination dips `<= 0.50` units (`Rev steps` shown in panel headers).*

![Validation and Monotonicity Comparison Summary](figures/monotonicity_model_comparison.png)

*Figure 2: Overall validation MAE/RMSE, subgroup validation MAE (`common`, `rare`, `unseen`), and broad validation-profile year monotonicity violation rates.*

### 3.3 Root Cause of Minor Residual Reversals in Constrained CatBoost

- **Severity Reduction:** Across the 9 representative vehicles, maximum single-year drop plunged by **`97.49%`** (from `19.8730` down to `0.4998` units); across the 250-spec broad validation panel, max refit drop fell from `21.9413` to `0.8431` units.
- **Mechanistic Finding (`OnlineCtr` Combinations):** Direct tree inspection of `models/catboost_monotone_experiment.cbm` showed that `monotone_constraints` constrains direct `FloatFeature` splits (`manufacture_year > threshold`), but CatBoost's default `max_ctr_complexity=4` builds `OnlineCtr` categorical+numeric combinations containing binarized `manufacture_year` splits (e.g., `{fuel_type, engine_cc, manufacture_year}`). Those CTR combination splits are unconstrained and produce small residual dips (e.g., `-0.0085` at `2021→2022`, up to `-0.8431` on `HYUNDAI EON` at `2018→2019`).
- **Confirmatory Ablation (`max_ctr_complexity=1`):** Disabling mixed CTR combinations alongside `monotone_constraints={"manufacture_year": 1}` eliminated reversals completely on the 9-vehicle panel (`0` reversals, `0` / `2240` broad steps), confirming the root cause—but degraded validation MAE sharply to **`6.8394`** (RMSE `12.4160`, R² `0.9115`), demonstrating why disabling CTR combinations is unacceptable.

---

## 4. Refit Comparison & Secondary Post-Inspection Test Check (`n = 1,427`)

> **Methodological Disclosure:** Held-out `test.csv` metrics from Task 10 were previously inspected and reported. The comparison below is a **single secondary verification** executed strictly after validation assessment; `test.csv` was not used for hyperparameter search or early stopping.

| Refit Model (`train + val = 7,846` → `test = 1,427`) | Test MAE | Test RMSE | Test R² | Test MAPE (%) | Common MAE (`n=1,027`) | Rare MAE (`n=254`) | Unseen MAE (`n=146`) | Rep. 9-Vehicle Violation % | Broad Panel Violation % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unconstrained Prod (`models/catboost_model.cbm`) | 6.1654 | 12.6881 | 0.9262 | 13.88% | 4.4067 | 10.2023 | 11.5133 | 100.00% | 49.20% |
| **Constrained Exp (`catboost_monotone_experiment.cbm`)** | **6.3239** | **13.2019** | **0.9201** | **14.34%** | **4.4579** | **10.3781** | **12.3968** | **77.78%** | **22.00%** |

---

## 5. Evidence-Based Recommendation

- **Recommendation Verdict:** `KEEP_UNCONSTRAINED_OR_REVIEW_TRADEOFF` — Trade-off observed — review predictive metric shift carefully before deciding whether to replace the unconstrained production model.
- **Validation Accuracy Impact:** Validation MAE changed by **`+0.3162`** units (`+5.44%`), RMSE changed by **`+0.3013`** units (`+2.72%`), R² changed by **`-0.0039`**, and MAPE changed by **`-0.12` percentage points**.
- **Consistency Impact:** Profile-level monotonicity violations dropped by **`39.60` percentage points** (down to **`9.60%`**), and step-level reversals dropped by **`10.23` percentage points** (down to **`1.65%`**).
- **Action Status:** Per experiment governance, the production artifact `models/catboost_model.cbm` and live application were **not** replaced automatically. Any future production swap would require explicit owner sign-off, updating `models/model_metadata.json` checksums, and keeping the existing `CatBoostRegressor` documentation/UI synchronized.
