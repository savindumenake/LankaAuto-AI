# Dataset Acquisition and Verification Report — Task 02

**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  
**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  
**Date:** 2026-12-05  
**Task:** Task 02 – Dataset Acquisition and License Documentation

---

## 1. Acquisition Summary

The local dataset (`car_price_dataset.csv`) from the Kaggle dataset **SriLankan Vehicle(Car) Price Dataset** (published by Prasad Nirmal, sourced from Ikman.lk and Riyasewana.com) was acquired locally by the project owner alongside a screenshot of the Kaggle dataset page (`KaggleLicenseImage.png`) confirming the declared **MIT** license.

During initial workspace inspection, `car_price_dataset.csv` was found in the project root directory rather than `data/raw/`. To align with the project structure and `.gitignore` exclusion rules without altering the file contents:

1. Its SHA-256 checksum was computed prior to relocation.
2. The file was moved intact to `data/raw/car_price_dataset.csv`.
3. Its SHA-256 checksum was recomputed after relocation and confirmed to be an exact byte-for-byte match.

No cleaning, row filtering, column renaming, duplicate removal, or unit conversion was performed.

---

## 2. File Integrity and Structural Verification

Verification was performed inside the project's Python `3.12.7` virtual environment (`.venv`) using `pandas 3.1.2`:

- **Local Path:** `data/raw/car_price_dataset.csv`
- **File Size:** `1,401,533` bytes (~1.34 MiB)
- **SHA-256 Checksum:** `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`
- **CSV Load Status:** Loaded successfully with `pandas.read_csv()` without errors
- **Actual Dimensions:** `9,788` rows × `17` columns
- **Original Column Names:**
  `Unnamed: 0`, `Brand`, `Model`, `YOM`, `Engine (cc)`, `Gear`, `Fuel Type`, `Millage(KM)`, `Town`, `Date`, `Leasing`, `Condition`, `AIR CONDITION`, `POWER STEERING`, `POWER MIRROR`, `POWER WINDOW`, `Price`

---

## 3. Licensing and Governance Verification

- **Kaggle Declared License:** `MIT`, visually confirmed in the project owner's Kaggle dataset page screenshot (`KaggleLicenseImage.png`).
- **Upstream Marketplace Rights:** **Unverified.** The Kaggle page states the listings were scraped from `ikman.lk` and `Riyasewana.com`. Redistribution permissions from those original websites have not been independently verified.
- **Git Exclusion Check:** Confirmed that `.gitignore` excludes `data/raw/car_price_dataset.csv` and `data/processed/*` (preserving `.gitkeep` files), while allowing `data/DATA_CARD.md`, `data/SOURCES.md`, `data/LICENSE_NOTICE.md`, `data/dataset_metadata.json`, and `reports/dataset_acquisition.md` to be tracked.

---

## 4. Key Observations and Scope Questions for Task 03

1. **Listing Price Semantics:** `Price` represents marketplace listing prices, not confirmed transaction or selling prices.
2. **Unverified Price Unit:** Observed sample values in `Price` (e.g., `100.0`, `97.0`, `98.5`, `107.0`, `99.5`) suggest a scaled unit rather than raw Sri Lankan Rupees. Unit verification is required in Task 03 before any modeling or transformation.
3. **Vehicle Condition Scope:** Observed values in `Condition` include `'USED'` and `'NEW'` (and the Kaggle description mentions Used, Reconditioned, and Brand New). Determining the exact distribution and whether non-used vehicles should be filtered out is deferred to **Task 03 – Dataset Quality Audit**.
4. **Index Column and Naming Artifacts:** `Unnamed: 0` appears to be an exported index column, and `Millage(KM)` uses non-standard spelling. Both are preserved untouched in the raw file and flagged for audit in Task 03.

---

## 5. Artifacts Produced

- `data/DATA_CARD.md`
- `data/SOURCES.md`
- `data/LICENSE_NOTICE.md`
- `data/dataset_metadata.json`
- `reports/dataset_acquisition.md`
