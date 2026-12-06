# Data Card — SriLankan Vehicle(Car) Price Dataset

## 1. Dataset Overview

- **Dataset Title:** SriLankan Vehicle(Car) Price Dataset
- **Publisher:** Prasad Nirmal
- **Platform:** Kaggle
- **Original Source URL:** https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset
- **Data Collection Sources:** Scraped vehicle listings from **Ikman.lk** and **Riyasewana.com** (Sri Lankan online vehicle marketplaces)
- **Local File Path:** `data/raw/car_price_dataset.csv` (excluded from Git tracking)
- **File Size:** `1,401,533` bytes (~1.34 MiB)
- **SHA-256 Checksum:** `4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`
- **Actual Dimensions:** `9,788` records (rows) × `17` columns

---

## 2. Schema and Column Descriptions

The table below reflects the exact original column names, pandas-inferred data types, and evidence observed from `data/raw/car_price_dataset.csv` and the Kaggle dataset page screenshot. No data cleaning, renaming, or type conversion has been performed.

| # | Original Column Name | Pandas Dtype | Evidence-Based Description | Observed Sample Values |
|---|---|---|---|---|
| 1 | `Unnamed: 0` | `int64` | Appears to be an exported sequential row index from prior preprocessing. | `0`, `1`, `2`, `3`, `4` |
| 2 | `Brand` | `str` | Vehicle manufacturer / make. | `'AUDI'`, `'AUSTIN'`, `'BAJAJ'`, `'BMW'`, `'BYD'` |
| 3 | `Model` | `str` | Specific vehicle model name or trim variant. | `'A1'`, `'A1 RS'`, `'A3'`, `'A3 S LINE'`, `'A3 S-LINE'` |
| 4 | `YOM` | `int64` | Year of Manufacture of the vehicle. | `2016`, `2017`, `2018`, `2015`, `2001` |
| 5 | `Engine (cc)` | `float64` | Engine capacity in cubic centimeters (cc). | `990.0`, `1000.0`, `1500.0`, `1750.0`, `999.0` |
| 6 | `Gear` | `str` | Transmission type. | `'Automatic'`, `'Manual'` |
| 7 | `Fuel Type` | `str` | Fuel or powertrain category. | `'Petrol'`, `'Diesel'`, `'Hybrid'`, `'Electric'` |
| 8 | `Millage(KM)` | `float64` | **Audit finding (Task 03):** Exact deterministic function `(2025 - YOM) * 11,000` (`r = -1.0`) across all `9,788` rows rather than independent odometer readings. | `99000.0`, `88000.0`, `77000.0`, `110000.0`, `264000.0` |
| 9 | `Town` | `str` | Sri Lankan town or city listed for the vehicle. | `'Gampaha'`, `'Colombo'`, `'Dehiwala-Mount-Lavinia'`, `'Negombo'`, `'Matara'` |
| 10 | `Date` | `str` | Date the listing was posted on the marketplace (ISO-like date strings observed). | `'2025-02-05'`, `'2025-01-14'`, `'2025-01-23'`, `'2024-12-21'` |
| 11 | `Leasing` | `str` | Leasing status associated with the listing (note: Kaggle description mentions Yes/No, whereas CSV contains descriptive labels). | `'No Leasing'`, `'Ongoing Lease'` |
| 12 | `Condition` | `str` | Stated vehicle condition. Audit confirmed only `'USED'` (`9,694`) and `'NEW'` (`94`); no `'Reconditioned'` records present. | `'USED'`, `'NEW'` |
| 13 | `AIR CONDITION` | `str` | Availability of air conditioning. | `'Available'`, `'Not_Available'` |
| 14 | `POWER STEERING` | `str` | Availability of power steering. | `'Available'`, `'Not_Available'` |
| 15 | `POWER MIRROR` | `str` | Availability of power mirrors. | `'Available'`, `'Not_Available'` |
| 16 | `POWER WINDOW` | `str` | Availability of power windows. | `'Available'`, `'Not_Available'` |
| 17 | `Price` | `float64` | **Target variable:** Vehicle listing price. Exact currency/scaling unit is not explicitly specified in the header or Kaggle snippet and requires verification. | `100.0`, `97.0`, `98.5`, `107.0`, `99.5` |

---

## 3. Processed Dataset Summary (Task 04 — Distinct from Raw CSV)

The raw dataset above (`data/raw/car_price_dataset.csv`) remains completely unmodified. A cleaned, modeling-ready base table is generated reproducibly via `python -m src.preprocessing`:

- **Local Processed File:** `data/processed/vehicles_cleaned.csv` (excluded from Git tracking)
- **File Size:** `744,085` bytes
- **SHA-256 Checksum:** `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`
- **Cleaned Dimensions:** `9,273` records × `13` columns (`515` rows removed: `18` confirmed duplicates, `94` `'NEW'` vehicles, `403` `'Ongoing Lease'` listings)
- **Removed Columns (4):** `Unnamed: 0` (exported index), `Millage(KM)` (deterministic function of `YOM`), `Condition` (constant `'USED'`), `Leasing` (constant `'No Leasing'`)
- **Standardized Columns (13):** `brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`, `listing_date` (ISO `YYYY-MM-DD`, retained as split metadata only), `air_condition`, `power_steering`, `power_mirror`, `power_window` (binary `0`/`1`), `price` (original unconverted numeric scale: `2.65`–`790.0`, median `43.5`)
- **Cardinality:** `47` brands, `1,514` models, `1,530` `(brand, model)` pairs, `107` towns; `0` missing values; `0` exact 13-column duplicates (`1,017` extra rows sharing the 7-column core vehicle group key retained for Task 06 group-aware splitting).

---

## 4. Intended Use

- **Primary Use:** Academic supervised regression modeling for the **CM3720 Machine Learning Individual Continuous Assessment** (**LankaAuto AI** — Sri Lankan Used Vehicle Price Prediction System).
- **Target Variable:** `Price`, representing the **vehicle listing price** posted on online marketplaces. It must **not** be interpreted or described as a confirmed final transaction or selling price.
- **Out-of-Scope Uses:** Real-world financial appraisal, commercial resale valuation, or public dataset redistribution without independent verification of upstream licensing permissions.

---

## 5. Declared License and Legal Status

- **Declared Kaggle License:** MIT (confirmed via the Kaggle dataset page screenshot provided by the project owner).
- **Upstream Redistribution Status:** **Unverified.** The dataset is compiled from scraped listings on Ikman.lk and Riyasewana.com. Original website terms of service and redistribution permissions have not been independently verified. See [LICENSE_NOTICE.md](LICENSE_NOTICE.md) and [SOURCES.md](SOURCES.md) for full details.

---

## 6. Known Limitations

1. **Listing Prices vs. Transaction Prices:** `Price` reflects seller-posted asking prices rather than verified sale prices, which may include negotiation margins, negotiable placeholders, or listing errors.
2. **Unverified Price Unit / Scale:** `Price` ranges from `2.65` to `790.0` (median `43.0`, IQR `26.25`–`69.75`). While numerically consistent with LKR lakhs (`100,000 LKR`), the exact unit has not been confirmed by the publisher and must not be converted without confirmation.
3. **Deterministic / Synthetic Mileage Column:** Task 03 auditing proved that `Millage(KM)` equals `(2025 - YOM) * 11,000` for all `9,788` rows (`r = -1.0`), meaning genuine odometer mileage is unavailable in this dataset and `Millage(KM)` must be excluded from modeling to prevent exact multicollinearity.
4. **Short Historical Collection Window:** All `9,788` listing dates fall between `2024-12-03` and `2025-02-05` (`64` days). This is a short historical snapshot and must not be described as current market data.
5. **Duplicates and Mixed Vehicle Conditions:** Excluding `Unnamed: 0`, there are `18` confirmed exact duplicate rows and `1,099` additional possible duplicate rows sharing core vehicle attributes. The dataset also contains `94` `'NEW'` records alongside `9,694` `'USED'` records.
6. **Unverified Upstream Rights:** Raw and unverified processed datasets cannot be committed to Git or redistributed publicly until upstream permissions are resolved.

---

## 7. Unresolved Questions (For Task 05+ and Governance)

1. **Price Unit Confirmation:** Confirm directly with the Kaggle publisher or original listings whether `price` is scaled in LKR lakhs (`100,000 LKR`).
2. **Possible Relisted Duplicates:** In the cleaned dataset, `1,017` extra rows share the core vehicle group key (`brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`); Task 06 must use group-aware splitting to prevent train/test leakage.
3. **High-Cardinality `model` and Rare Categories:** `model` has `1,514` unique values in the cleaned dataset; rare categories are intentionally retained for CatBoost/pipeline handling inside training folds.
4. **Upstream Redistribution Permissions:** Can any derivative or subset of the dataset be redistributed, or must the repository remain strictly code-only with local-only raw and processed CSVs?
