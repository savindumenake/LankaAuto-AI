# Dataset Publication & Governance Review — Task 16

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Review Date:** 2026-12-06  
**Branch:** `feat/dataset-publishing`

---

## 1. Evidence & Verification Summary

| Check | Evidence & Findings | Status |
|---|---|---|
| **Kaggle Source & Publisher** | URL `https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset`, Publisher: Prasad Nirmal, Title: *SriLankan Vehicle(Car) Price Dataset* (`KaggleLicenseImage.png` + web index accessed `2026-12-06`). | Verified |
| **Declared Kaggle License** | **MIT** (shown in `KaggleLicenseImage.png`, Usability `6.47`, Expected update frequency `Not specified`). | Verified (Declared Only) |
| **Upstream Marketplace Terms (Ikman.lk)** | Ikman.lk (Saltside Technologies AB) Terms & Conditions explicitly prohibit copying, reproducing, republishing, storing, or distributing material without written permission (accessed `2026-12-06`). | **Restricted / No Permission** |
| **Upstream Marketplace Terms (Riyasewana.com)** | Riyasewana.com (Riyasewana Lanka (Pvt) Ltd) protects site compilation/database and does not grant third-party scraping or public redistribution rights without written permission (accessed `2026-12-06`). | **Unverified / No Permission** |
| **Target `Price` Unit** | Neither `KaggleLicenseImage.png`, CSV headers, nor indexed Kaggle descriptions explicitly confirm whether `Price` is scaled in LKR lakhs. LKR lakhs (`× 100,000`) remains a documented working assumption. | **Unverified** |

---

## 2. Evaluation of Dataset Publishing Options

| Option | Description | Pros | Risks & Limitations | Recommendation |
|---|---|---|---|---|
| **Option A: Publish Cleaned CSV on Kaggle** | Upload `vehicles_cleaned.csv` (`9,273 × 13`) as a public Kaggle dataset citing Prasad Nirmal (MIT) and upstream marketplaces. | Directly satisfies a public dataset URL requirement if permitted; familiar academic workflow. | **Redistribution blocker:** Ikman.lk's terms explicitly prohibit unauthorized reproduction/redistribution; Kaggle's MIT tag does not verify upstream rights. | **Do not execute** unless written upstream permission or explicit lecturer/institutional clearance is granted. |
| **Option B: Publish Cleaned CSV on Hugging Face Datasets** | Upload `vehicles_cleaned.csv` with `DATA_CARD.md` to Hugging Face Hub. | Strong Data Card integration and versioning. | **Same legal/governance blocker as Option A** — hosting platform does not resolve upstream scraping/redistribution restrictions. | **Do not execute** without explicit permission/clearance. |
| **Option C: Reproducible Dataset Preparation Package (No CSV Redistribution)** | Publish `data/DATA_CARD.md`, `data/SOURCES.md`, `data/LICENSE_NOTICE.md`, `data/dataset_metadata.json`, `src/preprocessing.py`, `src/data_split.py`, SHA-256 checksums, and aggregate reports in the project repository with link to original Kaggle source. | **Fully legally defensible**; respects Ikman.lk & Riyasewana.com terms; 100% reproducible from the original Kaggle link; zero row-level redistribution. | **Rubric caveat:** May not independently satisfy an assignment rubric requiring a newly published public dataset CSV/URL without lecturer approval. | **Recommended defensible default** (request lecturer sign-off if a new public CSV URL is required). |

---

## 3. Deployment Artifact Prerequisites (`Streamlit Community Cloud`)

Runtime inference requires four files under `models/` (zero dependency on `data/raw/*` or `data/processed/*`):

| File | Size | Contains Row-Level Data or PII? | Current Git Status |
|---|---:|---|---|
| `models/catboost_model.cbm` | `5,626,500` bytes (~5.37 MiB) | No (learned decision-tree parameters only) | Ignored (`models/*`) |
| `models/training_coverage.json` | `82,816` bytes (~80.9 KiB) | No (aggregate brand/model/town counts & min/max ranges) | Ignored (`models/*`) |
| `models/feature_schema.json` | `6,669` bytes (~6.5 KiB) | No (column schema & constraints) | Tracked |
| `models/model_metadata.json` | `3,964` bytes (~3.9 KiB) | No (checksums, hyperparams, aggregate metrics) | Tracked |

### Governance Assessment of Derived Artifacts
- Derived artifacts (`catboost_model.cbm` and `training_coverage.json`) are **not automatically exempt** from upstream website terms of service, and private cloud storage does **not** resolve licensing obligations.
- However, neither file contains individual listings, prices, dates, or personal data.
- **Recommended Minimal Deployment Approach (Once Approved by Project Owner / Lecturer):** Combined size is only **~5.45 MiB** (far below GitHub's 100 MB limit). Once deployment distribution of these two derived artifacts is explicitly approved, add `!models/catboost_model.cbm` and `!models/training_coverage.json` to `.gitignore` and deploy directly from GitHub to Streamlit Community Cloud — avoiding unnecessary external object storage infrastructure.
