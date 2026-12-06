

# Project Status — LankaAuto AI

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Last Updated:** 2026-12-06  
**Current Phase:** Tasks 01–19 Complete (Live on Streamlit Community Cloud at https://lankaauto-ai.streamlit.app/; Submission Documentation Finalized)

---

## 1. Completed Work

### Task 01: Project Initialization and Development Environment Setup
- Inspected workspace (`c:\Users\USER\Desktop\LankaAuto-AI`), installed Python runtimes (`3.12.7` and `3.14.4`), and Git (`2.53.0.windows.1`).
- Initialized a dedicated local Git repository in `c:\Users\USER\Desktop\LankaAuto-AI` (isolating the project from an unrelated `.git` directory found in a parent user directory).
- Created a Python `3.12.7` virtual environment at `.venv/`.
- Created the minimal modular directory structure:
  - `data/raw/` (`.gitkeep`)
  - `data/processed/` (`.gitkeep`)
  - `notebooks/` (`.gitkeep`)
  - `src/` (`__init__.py`)
  - `models/` (`.gitkeep`)
  - `reports/figures/` (`.gitkeep`)
  - `tests/` (`__init__.py`)
  - `.streamlit/` (`.gitkeep`)
- Created `requirements.txt` with only the 10 required direct dependencies and installed them into `.venv/`.
- Created `.gitignore` excluding `.venv/`, Python caches, secrets (`.env`, `.streamlit/secrets.toml`), raw datasets (`data/raw/*`), unverified processed datasets (`data/processed/*`), trained model binaries (`models/*`), and CatBoost temporary directories (`catboost_info/`).
- Created a minimal placeholder Streamlit application (`app.py`) presenting the project name and honest initial development status without generating fake predictions.
- Created `README.md` and `PROJECT_STATUS.md`.
- Verified dependency compatibility, Python imports, `AppTest` execution, and a live Streamlit server health check.

### Task 02: Dataset Acquisition and License Documentation
- Verified the local Kaggle dataset (`car_price_dataset.csv`) and Kaggle license screenshot (`KaggleLicenseImage.png`) provided by the project owner.
- Relocated `car_price_dataset.csv` untouched from the project root into `data/raw/car_price_dataset.csv`, confirming an identical SHA-256 checksum before and after relocation (`4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`).
- Verified CSV readability using `pandas 3.1.2` inside `.venv` and recorded actual dimensions (`9,788` rows × `17` columns), file size (`1,401,533` bytes), and exact original column names without modifying or cleaning the data.
- Created `data/DATA_CARD.md`, `data/SOURCES.md`, `data/LICENSE_NOTICE.md`, `data/dataset_metadata.json`, and `reports/dataset_acquisition.md`.
- Verified `.gitignore` excludes `data/raw/car_price_dataset.csv` and `data/processed/*` while allowing all documentation and metadata files to be tracked.
- Updated `README.md` and `PROJECT_STATUS.md`.

### Task 03: Dataset Quality Audit
- Implemented reproducible, read-only audit script `src/data_audit.py` (runnable via `python -m src.data_audit` using `pathlib`).
- Added focused unit tests in `tests/test_data_audit.py` covering missing/placeholder detection, domain invalid-value checks, duplicate detection (excluding `Unnamed: 0`), condition scope, and exact collinearity detection.
- Executed the audit on `data/raw/car_price_dataset.csv` and generated `reports/dataset_quality_metrics.json` and `reports/dataset_quality_audit.md`.
- Key verified findings:
  - Zero null cells, zero empty/whitespace strings, zero placeholder tokens, and zero invalid dates.
  - `Unnamed: 0` is an exported index artifact (`9,788` unique values, `0..9788`); `18` confirmed extra duplicate rows exist when excluding `Unnamed: 0`, plus `1,099` possible duplicate rows sharing core vehicle attributes.
  - `Condition` contains `USED` (`9,694`, `99.04%`) and `NEW` (`94`, `0.96%`), with no `Reconditioned` records.
  - Listing dates span `2024-12-03` to `2025-02-05` (`64` days; historical snapshot, not current market data), with zero rows where `YOM > listing_year`.
  - **Critical finding:** `Millage(KM)` is an exact deterministic linear function of `YOM` (`Millage(KM) = (2025 - YOM) * 11,000`, Pearson `r = -1.0`) across all `9,788` rows.
  - `Price` (`float64`) ranges from `2.65` to `790.0` (mean `53.4643`, median `43.0`, Q1 `26.25`, Q3 `69.75`, `383` above upper IQR fence `135.0`); unit remains **unverified** and no conversion was applied.
- Updated `PROJECT_STATUS.md`, `data/DATA_CARD.md`, and `README.md`.

### Task 04: Data Cleaning and Preprocessing
- Implemented reproducible preprocessing pipeline in `src/preprocessing.py` (`python -m src.preprocessing`) with modular, validated cleaning functions and `pathlib`.
- Added focused unit tests in `tests/test_preprocessing.py` covering schema validation, index/duplicate removal, USED/No Leasing filtering, binary mapping + unknown-value rejection, target price preservation, row-count reconciliation, and determinism.
- Executed preprocessing on `data/raw/car_price_dataset.csv` (`9,788 × 17`) to produce `data/processed/vehicles_cleaned.csv` (`9,273 × 13`, `744,085` bytes, SHA-256 `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`):
  - Removed `18` confirmed duplicates (excluding `Unnamed: 0`), `94` `NEW` vehicles, and `403` `Ongoing Lease` listings (`515` total removed; `94.74%` retained; reconciled with zero double-counting).
  - Dropped `Unnamed: 0`, deterministic `Millage(KM)`, and now-constant `Condition` and `Leasing`; standardized 13 snake_case columns; mapped binary equipment features to `0`/`1`; preserved original `price` scale (`2.65`–`790.0`, median `43.5`) and `listing_date` metadata (`2024-12-03` to `2025-02-05`).
- Verified processed CSV reload integrity, unchanged raw SHA-256, and `.gitignore` exclusion of both raw and processed CSVs.
- Generated `reports/preprocessing_metrics.json` and `reports/preprocessing_report.md`, and updated `PROJECT_STATUS.md`, `README.md`, and `data/DATA_CARD.md`.

### Task 05: Exploratory Data Analysis (EDA)
- Implemented reproducible, aggregate-only EDA script in `src/eda.py` (`python -m src.eda`) on branch `feat/exploratory-data-analysis` (branched from `develop`).
- Verified `data/processed/vehicles_cleaned.csv` (`9,273 × 13`) against its recorded Task 04 SHA-256 checksum without modifying raw or processed data.
- Generated seven static academic-quality PNG charts in `reports/figures/`: `price_distribution.png`, `top_vehicle_brands.png`, `year_vs_price.png`, `engine_vs_price.png`, `fuel_type_vs_price.png`, `transmission_vs_price.png`, and `numerical_correlation.png`.
- Generated factual aggregate reports in `reports/eda_metrics.json` and `reports/eda_report.md` with chart interpretations, confounding caveats, and modeling implications.
- Key verified EDA findings:
  - `price` (unverified original units) is strongly right-skewed (skewness `3.438`, mean `53.6996`, median `43.5`, IQR `26.5`–`69.8111`, max `790.0`); `log1p(price)` reduces skewness to `-0.2325`.
  - Top 10 brands cover `90.21%` of listings, led by `TOYOTA` (`2,959`, `31.91%`) and `SUZUKI` (`2,355`, `25.40%`), alongside `1,514` unique models (`1,346` with `n < 10`).
  - `manufacture_year` shows the strongest numeric association with `price` (Pearson `r = 0.5048`, Spearman `rho = 0.6524`), followed by `engine_cc` (Pearson `r = 0.2001`, Spearman `rho = 0.0949`).
  - Category price differences (`Hybrid` median `73.75` vs `Petrol` `38.77` vs `Diesel` `25.0`; `Automatic` `61.5` vs `Manual` `22.95`) are strongly confounded by vehicle age (e.g., median year `2015` for `Hybrid` vs `1996` for `Diesel`).
- Added focused unit tests in `tests/test_eda.py` and verified all `13` tests pass.

### Task 06: Feature Engineering and Leakage-Aware Data Splitting
- Implemented authoritative 11-feature schema and deterministic 7-attribute SHA-256 vehicle grouping (`veh_<16-hex>`) in `src/feature_engineering.py`, saving `models/feature_schema.json` (added `!models/feature_schema.json` to `.gitignore` so schema is tracked while model binaries remain excluded).
- Implemented reproducible group-aware splitting (`GroupShuffleSplit`, `random_state=42`) and secondary chronological ~80/20 evaluation protocol with group purging in `src/data_split.py` (`python -m src.data_split`).
- Verified primary splits across `8,256` unique vehicle groups (`9,273` rows):
  - `train`: `6,440` rows (`69.45%`, `5,779` groups), `validation`: `1,406` rows (`15.16%`, `1,238` groups), `test`: `1,427` rows (`15.39%`, `1,239` groups).
  - Confirmed `0` group overlap, `0` row overlap, `9,273/9,273` rows accounted for, original `price` scale preserved, and deterministic reproducibility.
- Verified secondary chronological protocol (`cutoff=2025-02-03`): `7,360` purged train rows (`2024-12-03` to `2025-02-02`, after purging `328` rows across `196` overlapping groups) and `1,585` test rows (`2025-02-03` to `2025-02-05`).
- Recorded training-set feature coverage (`brand`: `97.87%`, `brand_model`: `81.44%`, `fuel_type`: `100.00%`, `transmission`: `100.00%`, `town`: `99.07%`) and documented inference warning guidance for unseen `brand_model` combinations (`10.81%` val rows, `11.07%` test rows).
- Saved local-only split CSVs (`train.csv`, `validation.csv`, `test.csv`, `split_manifest.csv`, `chrono_train.csv`, `chrono_test.csv`) under `data/processed/` (ignored by `.gitignore`) and wrote `reports/data_split_metrics.json` and `reports/data_split_report.md`.
- Added focused unit tests in `tests/test_feature_engineering.py` and `tests/test_data_split.py`; full `pytest` suite passed (`18 passed`).

### Tasks 07–10: Model Training, Hyperparameter Tuning, and Final Evaluation
- Implemented shared training/evaluation/persistence utilities (`src/training_utils.py`), baseline linear pipelines (`src/train_baseline.py`), CatBoost training (`src/train_catboost.py`), bounded 10-trial tuning (`src/tune_model.py`), final evaluation/charts/persistence (`src/evaluate_models.py`), and single reproducible CLI entry point (`python -m src.train_models` in `src/train_models.py`).
- **Task 07 (Baseline Validation, `n=1,406`):** Compared `linear_regression_raw` (MAE `8.3504`, RMSE `18.0572`, R² `0.8129`), `linear_regression_log1p` (MAE `6.2977`, RMSE `14.9156`, R² `0.8723`), and separately labeled `ridge_regression_log1p` (MAE `5.9846`, RMSE `13.4831`, R² `0.8957`); selected genuine `linear_regression_log1p` as baseline.
- **Task 08 (Default CatBoost Validation, `n=1,406`):** `catboost_default_raw` (MAE `6.5375`, RMSE `11.6919`, R² `0.9216`) vs `catboost_default_log1p` (MAE `6.3316`, RMSE `13.5892`, R² `0.8940`).
- **Task 09 (Bounded Tuning, 10 trials on `train -> val`, 0 failed):** Selected `T09_raw_d8_lr005_i800_l25` (`target_transform=raw`, `depth=8`, `learning_rate=0.05`, `l2_leaf_reg=5.0`, `random_strength=1.0`, `effective_iterations=778`) with validation MAE `5.8117`, RMSE `11.0710`, R² `0.9297`.
- **Task 10 (Locked Refit on `train + val` `7,846` rows, Held-Out Test `n=1,427`):**
  - Baseline (`linear_regression_log1p`): MAE `7.1357`, RMSE `20.2873`, R² `0.8113`, Median AE `2.6385`, MAPE `14.97%`.
  - Tuned CatBoost (`T09_raw_d8_lr005_i800_l25`): MAE `6.1654` (`-13.60%`), RMSE `12.6881` (`-37.46%`), R² `0.9262` (`+0.1149`), Median AE `3.0768`, MAPE `13.88%`.
  - Unseen `brand_model` subgroup (`n=146`, `10.23%`): CatBoost MAE `11.5133` vs Baseline `24.2759`.
  - Secondary chronological check (`chrono_train` `7,360` → `chrono_test` `1,585`, 3-day window `2025-02-03` to `2025-02-05`): CatBoost MAE `6.1314`, RMSE `14.0003`, R² `0.8873` vs Baseline MAE `6.8362`, RMSE `21.4208`, R² `0.7361`.
- Persisted local-only `models/baseline_linear_pipeline.joblib` and `models/catboost_model.cbm` (reload equivalence verified; excluded from Git), wrote tracked `models/model_metadata.json`, `reports/tuning_results.json`, `reports/model_metrics.json`, `reports/model_training_report.md`, `reports/model_evaluation_report.md`, and 5 evaluation PNG charts in `reports/figures/`.
- Added unit tests in `tests/test_model_training.py` and `tests/test_model_evaluation.py`; full `pytest` suite passed (`24 passed`).

### Task 11: Model Persistence and Inference Pipeline Integration
- Implemented portable, cached native CatBoost loader (`src/model_loader.py`) verifying file existence, SHA-256 checksum against `models/model_metadata.json`, and canonical 11-feature ordering against `models/feature_schema.json` and `model.feature_names_`.
- Implemented strict 11-feature prediction input contract (`src/input_validation.py`) rejecting missing/unexpected fields (including `price`, `listing_date`, IDs), invalid numeric/binary/controlled-categorical values, while accepting valid unseen `brand`, `model`, and `town` strings for warning-backed inference.
- Generated local-only aggregate training coverage metadata (`models/training_coverage.json` via `src/coverage_metadata.py`) strictly from the `7,846`-row `train + validation` refit population (`46` brands, `1,389` brand-model pairs, `106` towns; zero row-level records or prices; `test.csv` excluded).
- Implemented reusable inference service and 4-case CLI smoke test (`src/inference.py`, `python -m src.inference --demo`) with zero runtime dependency on raw or processed CSVs, preserving raw target scale (no `expm1`) and nonnegative floor policy:
  - Common (`TOYOTA VITZ`, 2016): `predicted_price = 78.6916` (`common`, `284` training records).
  - Unseen (`TOYOTA YARIS CROSS HYBRID GR`, 2022): `predicted_price = 148.3632` (`unseen`, explicit warning emitted).
  - Invalid numerical input (`engine_cc = -500.0`) rejected with `ValueError`; missing model rejected with `FileNotFoundError`.
- Authored `reports/inference_report.md` and `reports/deployment_readiness.md` (documenting `5.37 MiB` CatBoost artifact, minimal deployment bundle, Streamlit Community Cloud artifact distribution options, and governance blockers).
- Added focused unit & integration tests in `tests/test_input_validation.py` and `tests/test_inference.py`; full `pytest` suite passed (`30 passed`).

### Tasks 12–15: Streamlit Application Development, Integration, and Testing
- Configured restrained navy/white/neutral theme in `.streamlit/config.toml` and implemented modular Streamlit UI (`app.py`, `ui/components.py`, `ui/overview.py`, `ui/price_estimator.py`, `ui/model_performance.py`, `ui/dataset_methodology.py`).
- Integrated all 11 canonical prediction features with dependent brand→model selection, custom/unseen entry support, explicit `"Estimate Listing Price"` action calling `src.inference.predict_vehicle_price()`, training coverage banners (`Common`/`Rare`/`Unseen`), and mandatory historical & unverified-unit disclaimers.
- Built Model Performance Dashboard from verified `reports/model_metrics.json`, `reports/tuning_results.json`, and 5 evaluation PNG charts, including seen/rare/unseen subgroup metrics and secondary chronological evaluation caveats.
- Built Dataset & Methodology page documenting provenance, cleaning reconciliation, removed deterministic mileage, 11-feature schema, group-aware splits (`6,440` / `1,406` / `1,427`), and 4 aggregate EDA charts (zero row-level exposure).
- Added 6 Streamlit `AppTest` & currency-formatting tests in `tests/test_app.py`; full `pytest` suite passed (`36 passed`) and live HTTP smoke test returned `200 ok`.
- Updated UI display formatting to show Sri Lankan Rupees (`prediction × 100,000`, e.g., `LKR 7,869,160`) prominently with equivalent `Lakhs` (`78.69 Lakhs`) underneath and the disclosure `"Currency conversion assumes the source dataset expresses prices in LKR lakhs."`, while preserving original model outputs, datasets, R², and MAPE unchanged.

### Task 16: Dataset Publishing Preparation and Governance Review
- Conducted source, license, and upstream marketplace terms verification (accessed `2026-12-06`):
  - Verified Kaggle source (`https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset`, Publisher: Prasad Nirmal, declared MIT license via `KaggleLicenseImage.png`).
  - Verified Ikman.lk (Saltside Technologies AB) Terms & Conditions explicitly prohibit copying, reproducing, or redistributing site material without written permission; Riyasewana.com (Riyasewana Lanka (Pvt) Ltd) does not grant third-party scraping or public redistribution rights.
  - Confirmed `Price` currency unit is not explicitly documented by the publisher (LKR lakhs remains a documented working assumption).
- Upgraded `data/DATA_CARD.md` to a full academic Data Card and updated `data/LICENSE_NOTICE.md` with verified upstream findings.
- Authored `reports/dataset_publication_review.md`, `reports/dataset_publication_checklist.md`, and copy-ready `data/PUBLICATION_DESCRIPTION.md` (zero fake URLs).
- Recommended **Option C** (reproducible dataset preparation package without CSV redistribution, pending lecturer confirmation) and **reviewed repository inclusion** of `models/catboost_model.cbm` (`5.37 MiB`) + `models/training_coverage.json` (`80.9 KiB`) for Streamlit Community Cloud once explicitly approved.
- Updated `reports/deployment_readiness.md`, `README.md`, and `PROJECT_STATUS.md`. No datasets or model binaries were published or committed.

### Tasks 17–18: Streamlit Community Cloud Deployment & Production Verification
- Verified runtime dependencies (`python -m pip check`: `No broken requirements found.`), Python `3.12.7` compatibility, and zero Windows-specific dependencies in `requirements.txt`.
- Recorded exact sizes and SHA-256 checksums for all 4 runtime model/schema artifacts (`models/catboost_model.cbm`: `5.37 MiB`; `models/training_coverage.json`: `80.9 KiB`, SHA-256 `1DD91096A07BF59BFAA145021B0FE288F32B0F00326F3C5CABF739E2FFBFB8A3`).
- Executed an isolated 36-file clean deployment simulation with zero `data/` directory, verifying all 4 pages via `AppTest`, real CatBoost prediction (`LKR 7,869,160` / `78.69 Lakhs`), LKR & historical disclaimers, and corrupt-model SHA-256 rejection.
- Updated `.gitignore` (`!models/catboost_model.cbm`, `!models/training_coverage.json`) and added `.gitattributes` (`*.cbm binary`) per the project owner's documented decision (`2026-12-06`) to proceed with academic Streamlit Community Cloud deployment while acknowledging unverified upstream marketplace rights (no third-party legal clearance claimed; raw/processed CSVs and baseline `.joblib` remain strictly excluded from Git).
- Merged and pushed `main` (`1e1eaa7`) to `https://github.com/savindumenake/LankaAuto-AI` and deployed publicly to **https://lankaauto-ai.streamlit.app/**.
- **Production Verification Evidence (`reports/production_verification_checklist.md`):**
  - Project owner screenshots confirm that all four cloud-hosted pages (`Overview`, `Price Estimator`, `Model Performance`, `Dataset & Methodology`) render successfully on Streamlit Community Cloud.
  - Automated live-browser inspection via Chrome DevTools could not execute in this environment (`DevToolsActivePort` unavailable); unperformed live interactive/mobile checks are explicitly left unchecked rather than fabricated.

### Task 19: Technical Documentation & Academic Submission Evidence
- Finalized `README.md` with project introduction, problem statement, 4-page application features, live application link (`https://lankaauto-ai.streamlit.app/`), GitHub repository link, Kaggle dataset link, Data Card link, system architecture, installation/execution instructions, ML methodology, actual evaluation results, project structure, limitations, and attribution.
- Authored `reports/submission_evidence.md` consolidating verified dataset statistics, preprocessing reconciliation, modeling & tuning results, held-out & chronological evaluation, deployment/repository URLs, governance limitations, and automated test results.
- Updated `PROJECT_STATUS.md`, `reports/deployment_readiness.md`, `reports/deployment_guide.md`, and `reports/production_verification_checklist.md`.

### Post-Submission Reliability Improvement: Manufacture-Year Consistency Experiment & Coverage Warnings
- Diagnosed manufacture-year price reversals in the deployed CatBoost model (`reports/monotonicity_experiment_report.md`, `reports/monotonicity_metrics.json`, `src/monotonicity_experiment.py`), comparing against `monotone_constraints={"manufacture_year": 1}` and a strict `max_ctr_complexity=1` variant on `train` (`6,440`) → `validation` (`1,406`):
  - Existing unconstrained `T09`: Validation MAE `5.8117`, year-step reversal rate `11.88%` (250 validation specs).
  - Constrained `monotone_constraints={"manufacture_year": 1}`: Validation MAE `6.1279`, reversal rate `1.65%` (residual dips caused by unconstrained `OnlineCtr` feature combinations).
  - Strict variant (`max_ctr_complexity=1`): Validation MAE `6.8394`, reversal rate `0%` on the finite evaluated benchmark (not a claim of universal monotonicity).
  - Held-out test metrics (`n = 1,427`) had previously been inspected, so validation accuracy governed selection.
- **Final Decision:** Retained the existing unconstrained production model (`models/catboost_model.cbm`, unchanged SHA-256 `301868837DCC9369FE39B375D7A55F5606A4F2894375D1B34401119CB22AA905`) without manual prediction smoothing or clamping.
- **Implemented Reliability Warnings (`src/coverage_metadata.py`, `src/inference.py`, `ui/price_estimator.py`):** Regenerated `models/training_coverage.json` (`301,788` bytes, SHA-256 `A3D8053B62C7A5EB82EF667B394FB7D88078BCECB9EDF221D6446534596AB7A0`) with aggregate `manufacture_year_counts`, `brand_model_year_counts`, and `brand_model_year_ranges` from the `7,846`-row training set, clearly distinguishing the `47` cleaned-dataset `2020–2024` records from the `40` final training-set `2020–2024` records. Added consistency and coverage tests in `tests/test_monotonicity.py` (skipping cleanly when ignored experimental `.cbm` is absent), `tests/test_inference.py`, and `tests/test_app.py`.

---

## 2. Technical Decisions

1. **Python 3.12.7 Selected Over Python 3.14.4:** Although `py` defaulted to Python `3.14.4`, Python `3.12.7` was found installed locally and selected for `.venv` to guarantee stable prebuilt binary wheel support for `catboost`, `scikit-learn`, `pandas`, `numpy`, and `streamlit` (and compatibility with Streamlit Community Cloud).
2. **Local Git Initialization:** Initial inspection showed `git status` traversing up to an unrelated `.git` in `C:\Users\USER\`. Running `git init` directly inside `LankaAuto-AI` establishes a clean, isolated repository without modifying any parent history.
3. **Strict Data & Secrets Exclusion:** Because the local dataset and its redistribution license have not yet been verified, `data/raw/*` and `data/processed/*` (except `.gitkeep`) are excluded in `.gitignore` to prevent accidental commits of unverified data.
4. **Minimal Dependency Surface:** `requirements.txt` contains only the 10 specified direct dependencies (`pandas`, `numpy`, `scikit-learn`, `catboost`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `joblib`, `pytest`), avoiding unnecessary abstractions or extra packages.
5. **Non-Destructive Raw Data Preservation:** `car_price_dataset.csv` was moved into `data/raw/car_price_dataset.csv` without altering a single byte (verified via SHA-256). No cleaning, filtering, or unit conversion was performed during Task 02.
6. **Honest License Governance:** Documented the declared Kaggle MIT license separately from unverified upstream redistribution rights (Ikman.lk and Riyasewana.com), keeping raw and processed CSV files excluded from Git.

---

## 3. Validation Results

| Check | Result | Details |
|---|---|---|
| Virtual Environment | Passed | `.venv\Scripts\python.exe` reports `Python 3.12.7` |
| Dependency Compatibility (`pip check`) | Passed | `No broken requirements found.` |
| Package Imports | Passed | `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `catboost 1.2.10`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `plotly 7.2.0`, `streamlit 1.68.0`, `joblib 1.6.0`, `pytest 9.2.0` |
| Streamlit `AppTest` | Passed | `AppTest.from_file('app.py').run()` completed with zero exceptions; rendered title `LankaAuto AI` and honest status banner |
| Streamlit Server Smoke Test | Passed | `streamlit run app.py --server.headless true --server.port 8502` returned HTTP `200 ok` on `/_stcore/health` and shut down cleanly |
| Dataset Integrity & Load (Task 02) | Passed | `data/raw/car_price_dataset.csv` (`1,401,533` bytes) loaded via `pandas 3.1.2` with shape `(9788, 17)` and unchanged SHA-256 `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB` |
| Metadata JSON & Git Exclusion (Task 02) | Passed | `data/dataset_metadata.json` parsed as valid JSON; `data/raw/car_price_dataset.csv` confirmed ignored by `.gitignore` while documentation files remain trackable |
| Dataset Quality Audit (Task 03) | Passed | `python -m src.data_audit` completed cleanly; SHA-256 verified unchanged; generated valid `reports/dataset_quality_metrics.json` and `reports/dataset_quality_audit.md` |
| Unit Tests (`pytest`, Task 03) | Passed | `5 passed in 1.84s` (`tests/test_data_audit.py`) |
| Preprocessing Pipeline (Task 04) | Passed | `python -m src.preprocessing` produced `data/processed/vehicles_cleaned.csv` (`9,273 × 13`, SHA-256 `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`), passed reload verification, and kept raw SHA-256 unchanged |
| Full Test Suite (`pytest`, Task 04) | Passed | `10 passed in 2.31s` (`tests/test_data_audit.py` + `tests/test_preprocessing.py`) |
| Exploratory Data Analysis (Task 05) | Passed | `python -m src.eda` verified processed SHA-256, generated 7 valid non-empty PNGs in `reports/figures/`, and wrote valid `reports/eda_metrics.json` and `reports/eda_report.md` |
| Full Test Suite (`pytest`, Task 05) | Passed | `13 passed` (`tests/test_data_audit.py`, `tests/test_preprocessing.py`, `tests/test_eda.py`) |
| Feature Schema & Leakage-Aware Splits (Task 06) | Passed | `python -m src.data_split` verified cleaned SHA-256, saved `models/feature_schema.json`, created deterministic 70/15/15 group splits (`0` group/row overlap) and purged 80/20 chronological splits, and wrote valid `reports/data_split_metrics.json` and `reports/data_split_report.md` |
| Full Test Suite (`pytest`, Task 06) | Passed | `18 passed in 10.40s` (`test_data_audit`, `test_preprocessing`, `test_eda`, `test_feature_engineering`, `test_data_split`) |
| Training, Tuning & Evaluation Milestone (Tasks 07–10) | Passed | `python -m src.train_models` completed in `132.45s`; Tuned CatBoost Test MAE `6.1654`, RMSE `12.6881`, R² `0.9262` vs Baseline MAE `7.1357`, RMSE `20.2873`, R² `0.8113`; both persisted models verified on reload |
| Full Test Suite (`pytest`, Tasks 07–10) | Passed | `24 passed in 11.74s` across all 7 test modules |
| Inference Pipeline & CLI Smoke Test (Task 11) | Passed | `python -m src.coverage_metadata` & `python -m src.inference --demo` passed all 4 checks; predictions verified equivalent to direct CatBoost load; zero CSV runtime dependency |
| Full Test Suite (`pytest`, Task 11) | Passed | `30 passed` across all 9 test modules |
| Streamlit Application Integration (`AppTest` + HTTP, Tasks 12–15) | Passed | `tests/test_app.py` (5/5 `AppTest` cases passed: 4 pages, CTA, dependent selectors, real prediction, cache reuse, unseen/invalid/missing-model handling); live HTTP `/_stcore/health` and `/` returned `200` |
| Full Test Suite (`pytest`, Tasks 12–15) | Passed | `35 passed in 22.19s` across all 10 test modules |
| Governance Review & Full Test Suite (Task 16) | Passed | `36 passed`; raw/cleaned CSVs and trained model SHA-256 checksums unchanged; zero CSVs or model binaries tracked by Git |
| Clean Deployment Simulation & Readiness (Task 17) | Passed | Isolated 36-file bundle (no `data/` folder) passed `AppTest` across all 4 pages, real LKR/Lakhs prediction, and corrupt-model SHA-256 rejection; `pip check`, `inference --demo`, and `36` pytest tests passed |
| Public Cloud Deployment & Verification (Tasks 18–19) | Deployed / Partial Automated Browser Check | Live at `https://lankaauto-ai.streamlit.app/` (`main` @ `1e1eaa7`); owner screenshots confirm all 4 cloud-hosted pages render cleanly; automated Chrome DevTools browser verification unavailable (`DevToolsActivePort` ENOENT) and left unchecked without fabrication |
| Manufacture-Year Consistency & Coverage Warnings (`feat/year-coverage-warnings`) | Passed | Retained `models/catboost_model.cbm` unchanged; extended `models/training_coverage.json` (`301,788` bytes) with year & brand-model-year reliability warnings; documented experiment trade-off (`5.8117` vs `6.1279` vs `6.8394` val MAE); full `pytest` suite passed |

---

## 4. Pending Work and Unresolved Issues

### Unresolved Issues
- **Upstream Redistribution Rights:** Original marketplaces (Ikman.lk and Riyasewana.com) redistribution permissions have not been independently verified; both raw and processed CSV files remain local-only and excluded from Git.
- **Unverified Price Unit:** `price` in the cleaned dataset ranges from `2.65` to `790.0` (median `43.5`), numerically consistent with LKR lakhs (`100,000 LKR`), but unconfirmed by the publisher; no currency conversion has been performed.
- **Possible Relisted Duplicates:** `231` extra rows share all cleaned columns except `listing_date`, and `1,017` extra rows share the core vehicle group key (`brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`); Task 06 must use group-aware splitting to prevent train/test leakage.
- **Absence of Genuine Odometer Mileage:** `Millage(KM)` was dropped because it was deterministically derived from `YOM`; models will rely on `manufacture_year` and vehicle specs without true mileage.
- **Historical Listing Scope:** Listings cover `2024-12-03` to `2025-02-05` (`64` days) and represent seller-posted asking prices rather than current transaction prices.

### Pending Work
- Optional manual spot-check of live interactive prediction and mobile viewport (`390×844`) in an incognito browser on `https://lankaauto-ai.streamlit.app/` to tick the remaining unchecked items in `reports/production_verification_checklist.md`.
- Independent dataset republication remains intentionally unperformed due to unverified upstream marketplace redistribution rights (Option C reproducible pipeline remains the documented approach).
- Commit and push these finalized Task 18–19 documentation updates on `main`.

---

## 5. Next Task

**Submission Ready:** Review the updated documentation (`README.md`, `PROJECT_STATUS.md`, `reports/submission_evidence.md`, `reports/production_verification_checklist.md`), commit and push to `origin/main`, and include `https://lankaauto-ai.streamlit.app/` and `https://github.com/savindumenake/LankaAuto-AI` in the CM3720 submission package.
