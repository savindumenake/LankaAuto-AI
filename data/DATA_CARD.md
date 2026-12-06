# Data Card — SriLankan Vehicle(Car) Price Dataset (LankaAuto AI)

## 1. Dataset Title & Description

- **Dataset Title:** SriLankan Vehicle(Car) Price Dataset
- **Project Curated Derivative:** `vehicles_cleaned.csv` (LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System)
- **Original Publisher:** Prasad Nirmal (Kaggle)
- **Original Source URL:** https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset
- **Upstream Collection Sources:** Scraped vehicle listings from **Ikman.lk** and **Riyasewana.com** (Sri Lankan online classified vehicle marketplaces)
- **Collection Period:** `2024-12-03` to `2025-02-05` (`64` days — historical listing snapshot)
- **Intended Academic Use:** Supervised regression modeling and evaluation for the **CM3720 Machine Learning Individual Continuous Assessment** (predicting historical used vehicle asking prices in Sri Lanka). Not intended for real-world financial appraisal, commercial valuation, or unauthorized public redistribution.

---

## 2. Raw & Cleaned Dataset Dimensions and Checksums

| Artifact | Local Path (Ignored by Git) | Dimensions | File Size | SHA-256 Checksum |
|---|---|---|---:|---|
| Raw Source CSV | `data/raw/car_price_dataset.csv` | `9,788` rows × `17` cols | `1,401,533` bytes | `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB` |
| Cleaned Base CSV | `data/processed/vehicles_cleaned.csv` | `9,273` rows × `13` cols | `744,085` bytes | `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2` |

---

## 3. Feature Descriptions & Data Types (Cleaned Schema — 13 Columns)

| # | Column Name | Role | Dtype | Description & Constraints |
|---|---|---|---|---|
| 1 | `brand` | Categorical Feature | `str` | Vehicle manufacturer (`47` unique brands in cleaned data; `46` in final training population). |
| 2 | `model` | Categorical Feature | `str` | Specific vehicle model/trim (`1,514` unique models; `1,530` `(brand, model)` pairs). |
| 3 | `transmission` | Categorical Feature | `str` | Transmission type (`Automatic`, `Manual`). |
| 4 | `fuel_type` | Categorical Feature | `str` | Powertrain category (`Petrol`, `Hybrid`, `Diesel`, `Electric`). |
| 5 | `town` | Categorical Feature | `str` | Sri Lankan listing town/city (`107` unique towns). |
| 6 | `manufacture_year` | Numerical Feature | `int64` | Vehicle year of manufacture (`1956`–`2024`). |
| 7 | `engine_cc` | Numerical Feature | `float64` | Engine capacity in cubic centimeters (`600.0`–`4,800.0` cc). |
| 8 | `air_condition` | Binary Feature | `int64` | Air conditioning availability (`1` = Available, `0` = Not_Available). |
| 9 | `power_steering` | Binary Feature | `int64` | Power steering availability (`1` = Available, `0` = Not_Available). |
| 10 | `power_mirror` | Binary Feature | `int64` | Power mirror availability (`1` = Available, `0` = Not_Available). |
| 11 | `power_window` | Binary Feature | `int64` | Power window availability (`1` = Available, `0` = Not_Available). |
| 12 | `listing_date` | Metadata (Excluded from X) | `str` | ISO posting date (`YYYY-MM-DD`, `2024-12-03` to `2025-02-05`); used only for temporal checks. |
| 13 | `price` | **Target Variable** | `float64` | **Historical vehicle listing price** (`2.65`–`790.0`, median `43.5`, mean `53.70`). |

---

## 4. Target Definition & Unverified Currency Scale

- **Semantic Meaning:** `price` represents seller-posted **asking (listing) prices**, not confirmed transaction or final selling prices.
- **Unverified Currency Scale:** Neither the CSV header nor the Kaggle dataset page explicitly specifies the exact unit. Observed numeric magnitudes (e.g., `43.5` median, `78.69` for a 2016 Toyota Vitz) are consistent with **LKR lakhs** (`1 Lakh = LKR 100,000`), which is adopted solely as a **documented working assumption** for UI display (`prediction × 100,000`) while keeping all raw/cleaned CSV values and model outputs unconverted.

---

## 5. Data Cleaning Methodology & Removed Columns

Reproducible pipeline (`python -m src.preprocessing`) applies deterministic sequential filtering (`9,788` → `9,273` rows, `515` removed, zero double-counting):

1. **Removed `Unnamed: 0`:** Exported CSV index artifact (`9,788` unique values) posing row-ordering leakage risk.
2. **Removed Confirmed Duplicates (`18` rows):** Exact duplicates across all 16 original non-index columns (`keep='first'`).
3. **Filtered to `USED` Vehicles (`94` `'NEW'` rows removed):** Aligns strictly with the used-vehicle scope; constant `Condition` column then dropped.
4. **Filtered to `No Leasing` (`403` `'Ongoing Lease'` rows removed):** Prevents mixing hand/down-payment lease prices with full vehicle asking prices; constant `Leasing` column then dropped.
5. **Removed Deterministic Mileage (`Millage(KM)`):** Task 03 auditing proved `Millage(KM) = (2025 - YOM) × 11,000` (Pearson `r = -1.0`) across all `9,788` raw rows. Because it is a synthetic formula rather than observed odometer mileage, it was excluded to prevent exact multicollinearity.

---

## 6. Potential Relistings & Leakage-Aware Splitting

- **Grouping:** `9,273` cleaned rows map to `8,256` unique 7-attribute core vehicle groups (`brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`; `685` multi-row groups containing `1,702` rows).
- **Important Distinction:** Multi-row groups represent *possible relistings or identical-specification vehicles*, not confirmed identical physical vehicles.
- **Splits (`python -m src.data_split`, `GroupShuffleSplit`, `seed=42`):** `train` (`6,440` rows, `5,779` groups), `validation` (`1,406` rows, `1,238` groups), `test` (`1,427` rows, `1,239` groups) — zero group overlap and zero row overlap.

---

## 7. Limitations, Representation Bias & Ethical Considerations

- **Historical Snapshot Bias:** Captures only `64` days (`Dec 2024 – Feb 2025`) during Sri Lanka's post-import-restriction market; does not reflect current 2026 market prices.
- **Marketplace Supply Bias:** Top 10 brands (`TOYOTA`, `SUZUKI`, `NISSAN`, etc.) account for `90.21%` of cleaned listings, reflecting online classifieds supply rather than national vehicle registrations.
- **Long-Tail Sparsity:** `1,346` of `1,514` models have `< 10` records (`10.23%` of test rows have unseen `brand_model` pairs), increasing prediction error on rare trims.
- **Missing Key Determinants:** True odometer mileage, accident/service history, physical condition grade, and ownership count are absent.
- **Ethical & Responsible Use:** The dataset contains no personal seller names, phone numbers, or addresses in its 17 columns. However, upstream scraping terms must be respected: do not redistribute row-level CSVs publicly without verified permission, and never present historical asking-price estimates as certified appraisals or current market valuations.

---

## 8. Licensing, Attribution & Publication Eligibility Status

- **Declared Kaggle License:** **MIT** (confirmed via `KaggleLicenseImage.png` for Prasad Nirmal's upload).
- **Upstream Redistribution Verification (Accessed `2026-12-06`):** **Not Permitted / Unverified.** Ikman.lk's Terms & Conditions (Saltside Technologies AB) explicitly prohibit copying, reproducing, or redistributing site material without written permission; Riyasewana.com does not grant third-party scraping or public redistribution rights.
- **Publication Eligibility Status:** **Blocked for direct public CSV redistribution** without written upstream permission or explicit institutional/lecturer exception. Recommended path: publish a **reproducible dataset preparation package** (Option C: code, Data Card, checksums, aggregate reports, and original Kaggle link) pending lecturer guidance. See `reports/dataset_publication_review.md` and `data/LICENSE_NOTICE.md`.

---

## 9. Local Reproduction Instructions

1. Download `car_price_dataset.csv` from https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset and place it at `data/raw/car_price_dataset.csv`.
2. Verify SHA-256 (`4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`) and run:
   ```powershell
   python -m src.data_audit
   python -m src.preprocessing
   python -m src.data_split
   ```
