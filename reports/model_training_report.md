# Model Training & Hyperparameter Tuning Report — Tasks 07–09

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Entry Point:** `python -m src.train_models`  
**Selection Rule:** Validation MAE on original dataset price scale (primary test set kept untouched during training and tuning).

---

## 1. Task 07 — Linear Regression Baseline (Validation Results)

Linear Regression provides an interpretable, fast linear reference model using `ColumnTransformer` (`OneHotEncoder(handle_unknown='ignore')`, `StandardScaler`, binary passthrough) fit strictly on the 6,440-row training split.

| Configuration | Target Transform | Val MAE | Val RMSE | Val R² | Val Median AE | Val MAPE % | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `linear_regression_raw` | `raw` | 8.3504 | 18.0572 | 0.8129 | 4.0115 | 22.8095 | 0.3458 |
| `linear_regression_log1p` | `log1p` | 6.2977 | 14.9156 | 0.8723 | 2.692 | 15.243 | 0.3152 |
| `ridge_regression_log1p` | `log1p` | 5.9846 | 13.4831 | 0.8957 | 2.9314 | 13.8943 | 0.0688 |

- **Selection Rationale:** Selected genuine LinearRegression baseline 'linear_regression_log1p' (val MAE=6.2977, RMSE=14.9156, R2=0.8723).

---

## 2. Task 08 — Default CatBoost Regressor (Validation Results)

CatBoostRegressor handles high-cardinality categoricals (`brand`, `model`, `town`) natively via ordered target statistics and captures nonlinear age/engine interactions without sparse one-hot explosion.

| Configuration | Target Transform | Effective Trees | Val MAE | Val RMSE | Val R² | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `catboost_default_raw` | `raw` | 500 | 6.5375 | 11.6919 | 0.9216 | 5.9908 |
| `catboost_default_log1p` | `log1p` | 500 | 6.3316 | 13.5892 | 0.894 | 6.6736 |

---

## 3. Task 09 — Bounded CatBoost Hyperparameter Tuning (Validation Results)

- **Strategy:** Bounded deterministic manual search (10 diverse configurations) on train -> validation with early stopping
- **Trials:** `10` succeeded / `10` attempted (`0` failed)

| Trial ID | Target | Depth | LR | Max Iter | L2 | Rand Str | Eff. Trees | Val MAE | Val RMSE | Val R² | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T01_log1p_d6_lr005_i500_l23` | `log1p` | 6 | 0.05 | 500 | 3.0 | 1.0 | 500 | 6.3316 | 13.5892 | 0.894 | 5.9806 |
| `T02_log1p_d6_lr005_i800_l23` | `log1p` | 6 | 0.05 | 800 | 3.0 | 1.0 | 800 | 6.0646 | 13.4801 | 0.8957 | 8.89 |
| `T03_log1p_d8_lr005_i800_l25` | `log1p` | 8 | 0.05 | 800 | 5.0 | 1.0 | 529 | 6.1073 | 14.0753 | 0.8863 | 10.0433 |
| `T04_log1p_d8_lr003_i800_l23` | `log1p` | 8 | 0.03 | 800 | 3.0 | 0.5 | 800 | 6.0568 | 14.1633 | 0.8849 | 13.6833 |
| `T05_log1p_d6_lr010_i500_l25` | `log1p` | 6 | 0.1 | 500 | 5.0 | 1.0 | 489 | 5.9188 | 13.0671 | 0.902 | 5.5558 |
| `T06_log1p_d4_lr010_i800_l23` | `log1p` | 4 | 0.1 | 800 | 3.0 | 1.0 | 784 | 6.2204 | 13.9999 | 0.8875 | 5.7211 |
| `T07_log1p_d6_lr005_i800_l210` | `log1p` | 6 | 0.05 | 800 | 10.0 | 2.0 | 774 | 6.3516 | 13.4389 | 0.8964 | 8.8483 |
| `T08_raw_d6_lr005_i800_l23` | `raw` | 6 | 0.05 | 800 | 3.0 | 1.0 | 799 | 6.1377 | 11.3336 | 0.9263 | 9.4008 |
| `T09_raw_d8_lr005_i800_l25` | `raw` | 8 | 0.05 | 800 | 5.0 | 1.0 | 778 | 5.8117 | 11.071 | 0.9297 | 13.7178 |
| `T10_raw_d4_lr010_i300_l210` | `raw` | 4 | 0.1 | 300 | 10.0 | 2.0 | 299 | 7.4097 | 12.4014 | 0.9117 | 2.0522 |

- **Selected Tuned CatBoost Configuration:** `T09_raw_d8_lr005_i800_l25` (`target_transform=raw`, `effective_iterations=778`, `params={'depth': 8, 'learning_rate': 0.05, 'iterations': 800, 'l2_leaf_reg': 5.0, 'random_strength': 1.0}`, Val MAE=`5.8117`, Val RMSE=`11.071`, Val R²=`0.9297`).
