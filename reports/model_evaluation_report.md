# Final Model Evaluation & Comparison Report — Task 10

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Locked Refit Population:** `train + validation` (`7,846` rows; `0` group overlap with held-out test)  
**Held-Out Test Set:** `data/processed/test.csv` (`1,427` rows; untouched during model selection/tuning)

> **Metric & Scope Notice:** All error metrics are in **original unconverted dataset units** (historical asking prices from `2024-12-03` to `2025-02-05`). `R²` measures variance explained in regression and is **not** a classification accuracy percentage. MAPE is computed only on positive targets and can over-weight low-priced vehicles.

---

## 1. Held-Out Test Set Comparison (`n = 1,427`)

| Model | Target Transform | MAE | RMSE | R² | Median AE | MAPE % | Mean Actual | Mean Pred | Bias | Pred Range | Refit (s) | Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Baseline (`linear_regression_log1p`) | `log1p` | 7.1357 | 20.2873 | 0.8113 | 2.6385 | 14.9748 | 56.0214 | 53.7628 | -2.2586 | 3.1068–372.5406 | 0.4369 | 0.025 |
| CatBoost (`T09_raw_d8_lr005_i800_l25`) | `raw` | 6.1654 | 12.6881 | 0.9262 | 3.0768 | 13.8841 | 56.0214 | 55.1103 | -0.9111 | 4.7177–394.4957 | 13.8598 | 0.0126 |

- **Relative Change (CatBoost vs. Baseline):** MAE `13.6%`, RMSE `37.46%`, R² delta `+0.1149`.
- **Recommended Deployment Model (Locked from Validation):** `catboost` (`catboost_outperforms_baseline_on_test_mae = True`).
- **Prediction Policy:** All model predictions are evaluated on the original target scale. Raw predictions below 0.0 are floor-clamped to 0.0 (np.maximum(pred, 0.0)), and the exact count of raw negative predictions is logged without dropping any test rows.

---

## 2. Seen vs. Unseen Brand-Model Robustness (`test.csv` vs. `7,846`-row Refit Population)

'seen_brand_model' (freq >= 1) and 'unseen_brand_model' (freq == 0) partition the test set cleanly; 'seen_brand_model' further partitions into 'seen_rare_brand_model_1_to_9' and 'seen_common_brand_model_ge_10'. 'rare_or_unseen_lt_10_overlapping' combines freq == 0 and 1 <= freq < 10.

| Subgroup | n | Share % | Baseline MAE | Baseline RMSE | CatBoost MAE | CatBoost RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `seen_brand_model` | 1,281 | 89.77% | 5.1821 | 13.9633 | 5.5559 | 11.3696 |
| `unseen_brand_model` | 146 | 10.23% | 24.2759 | 48.0837 | 11.5133 | 20.9597 |
| `seen_common_brand_model_ge_10` | 1,027 | 71.97% | 3.8895 | 6.7098 | 4.4067 | 7.115 |
| `seen_rare_brand_model_1_to_9` | 254 | 17.80% | 10.4086 | 28.3067 | 10.2023 | 21.1484 |
| `rare_or_unseen_lt_10_overlapping` | 400 | 28.03% | 15.4702 | 36.7791 | 10.6808 | 21.0797 |

---

## 3. Secondary Chronological Evaluation (`chrono_train` -> `chrono_test`)

- **Caveat:** Secondary historical robustness check using separate evaluation-only models fit on chrono_train.csv and evaluated on chrono_test.csv (3-day window 2025-02-03 to 2025-02-05). Partially overlaps the primary experiment population; not an independent external dataset.
- **Chronological Train:** `7,360` rows (`2024-12-03` to `2025-02-02`)
- **Chronological Test:** `1,585` rows (`2025-02-03` to `2025-02-05`)

| Model (Evaluation-Only Chronological Refit) | MAE | RMSE | R² | Median AE | MAPE % |
|---|---:|---:|---:|---:|---:|
| Baseline (`linear_regression_log1p`) | 6.8362 | 21.4208 | 0.7361 | 2.7958 | 14.9835 |
| CatBoost (`T09_raw_d8_lr005_i800_l25`) | 6.1314 | 14.0003 | 0.8873 | 3.1916 | 15.1279 |

---

## 4. CatBoost Global Feature Importance (Non-Causal)

| Feature | Relative Importance (%) |
|---|---:|
| `manufacture_year` | 32.72% |
| `brand` | 28.06% |
| `engine_cc` | 19.36% |
| `transmission` | 7.42% |
| `fuel_type` | 6.10% |
| `model` | 3.69% |
| `town` | 1.52% |
| `power_mirror` | 0.89% |
| `power_window` | 0.16% |
| `power_steering` | 0.07% |
| `air_condition` | 0.01% |

---

## 5. Persisted Artifacts & Generated Figures

- **Baseline Pipeline (Local-Only, Ignored by Git):** `models/baseline_linear_pipeline.joblib` (SHA-256: `712F8EC614B93720C01C28AE94E2E9F1EF479002DB4F4A12FE172D11401D5363`, reload verified: `True`)
- **CatBoost Model (Local-Only, Ignored by Git):** `models/catboost_model.cbm` (SHA-256: `301868837DCC9369FE39B375D7A55F5606A4F2894375D1B34401119CB22AA905`, reload verified: `True`)
- **Tracked Metadata:** `models/model_metadata.json`
- **Evaluation Figures:**
  - `model_error_comparison`: `reports/figures/model_error_comparison.png`
  - `model_r2_comparison`: `reports/figures/model_r2_comparison.png`
  - `actual_vs_predicted_aggregated`: `reports/figures/actual_vs_predicted_aggregated.png`
  - `residual_distribution`: `reports/figures/residual_distribution.png`
  - `catboost_feature_importance`: `reports/figures/catboost_feature_importance.png`

---

## 6. Post-Evaluation Manufacture Year Consistency Investigation

A post-deployment diagnostic (`python -m src.monotonicity_experiment`, full details in `reports/monotonicity_experiment_report.md` and `reports/monotonicity_metrics.json`) identified manufacture-year price reversals when holding all other 10 features fixed—particularly in sparsely represented post-2019 years (only `47` listings in `2020–2024` across the `9,273`-row cleaned dataset, corresponding to `40` listings in the `7,846`-row final `train + validation` refit population).

### Accuracy-versus-Consistency Trade-off (`train` 6,440 → `validation` 1,406)

| Variant | Val MAE | Val RMSE | Val R² | Year-Step Reversal Rate (250 Specs) | Notes |
|---|---:|---:|---:|---:|---|
| **Existing Unconstrained (`T09`, Retained)** | **`5.8117`** | **`11.0710`** | **`0.9297`** | `11.88%` | Best overall predictive accuracy. |
| Constrained (`monotone_constraints={"manufacture_year": 1}`) | `6.1279` | `11.3723` | `0.9258` | `1.65%` | Cuts severe drops, but leaves minor `OnlineCtr`-combination reversals (`<= 0.84` units) and increases MAE by `+5.44%`. |
| Strict Variant (`monotone_constraints={"manufacture_year": 1}`, `max_ctr_complexity=1`) | `6.8394` | `12.4160` | `0.9115` | `0%` *(evaluated benchmark)* | Eliminates reversals on the evaluated finite benchmark (not a claim of universal monotonicity), but degrades MAE by `+17.68%` by disabling mixed CTR interactions. |

> **Methodological Disclosure:** Held-out test results (`n = 1,427`) from Section 1 had already been inspected prior to this investigation; therefore, candidate assessment relied strictly on the validation split, with any secondary test check (`6.1654` vs. `6.3239` MAE) treated as post-inspection confirmation rather than model selection.

### Final Reliability Decision
- **Retain Existing Production Model:** Keep `models/catboost_model.cbm` (`T09_raw_d8_lr005_i800_l25`) unchanged with no manual prediction smoothing or clamping, because it achieves superior overall predictive performance (`5.8117` val MAE vs. `6.1279` constrained and `6.8394` strict variant).
- **Mitigation via Coverage Warnings:** Extend `src/coverage_metadata.py`, `src/inference.py`, and `ui/price_estimator.py` to emit explicit reliability warnings when `manufacture_year` (`< 25` records, explicitly distinguishing `40` final training vs. `47` cleaned `2020–2024` listings) or `(brand, model, manufacture_year)` (`< 5` records or outside the brand-model's observed training year span) has sparse representation.
