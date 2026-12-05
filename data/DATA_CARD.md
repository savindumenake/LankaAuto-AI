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
| 8 | `Millage(KM)` | `float64` | Vehicle odometer reading in kilometers (original column spelling retained). | `99000.0`, `88000.0`, `77000.0`, `110000.0`, `264000.0` |
| 9 | `Town` | `str` | Sri Lankan town or city listed for the vehicle. | `'Gampaha'`, `'Colombo'`, `'Dehiwala-Mount-Lavinia'`, `'Negombo'`, `'Matara'` |
| 10 | `Date` | `str` | Date the listing was posted on the marketplace (ISO-like date strings observed). | `'2025-02-05'`, `'2025-01-14'`, `'2025-01-23'`, `'2024-12-21'` |
| 11 | `Leasing` | `str` | Leasing status associated with the listing (note: Kaggle description mentions Yes/No, whereas CSV contains descriptive labels). | `'No Leasing'`, `'Ongoing Lease'` |
| 12 | `Condition` | `str` | Stated vehicle condition. Kaggle description mentions Used, Reconditioned, Brand New; sample values include `'USED'` and `'NEW'`. | `'USED'`, `'NEW'` |
| 13 | `AIR CONDITION` | `str` | Availability of air conditioning. | `'Available'`, `'Not_Available'` |
| 14 | `POWER STEERING` | `str` | Availability of power steering. | `'Available'`, `'Not_Available'` |
| 15 | `POWER MIRROR` | `str` | Availability of power mirrors. | `'Available'`, `'Not_Available'` |
| 16 | `POWER WINDOW` | `str` | Availability of power windows. | `'Available'`, `'Not_Available'` |
| 17 | `Price` | `float64` | **Target variable:** Vehicle listing price. Exact currency/scaling unit is not explicitly specified in the header or Kaggle snippet and requires verification. | `100.0`, `97.0`, `98.5`, `107.0`, `99.5` |

---

## 3. Intended Use

- **Primary Use:** Academic supervised regression modeling for the **CM3720 Machine Learning Individual Continuous Assessment** (**LankaAuto AI** — Sri Lankan Used Vehicle Price Prediction System).
- **Target Variable:** `Price`, representing the **vehicle listing price** posted on online marketplaces. It must **not** be interpreted or described as a confirmed final transaction or selling price.
- **Out-of-Scope Uses:** Real-world financial appraisal, commercial resale valuation, or public dataset redistribution without independent verification of upstream licensing permissions.

---

## 4. Declared License and Legal Status

- **Declared Kaggle License:** MIT (confirmed via the Kaggle dataset page screenshot provided by the project owner).
- **Upstream Redistribution Status:** **Unverified.** The dataset is compiled from scraped listings on Ikman.lk and Riyasewana.com. Original website terms of service and redistribution permissions have not been independently verified. See [LICENSE_NOTICE.md](LICENSE_NOTICE.md) and [SOURCES.md](SOURCES.md) for full details.

---

## 5. Known Limitations

1. **Listing Prices vs. Transaction Prices:** `Price` reflects seller-posted asking prices rather than verified sale prices, which may include negotiation margins, negotiable placeholders, or listing errors.
2. **Unverified Price Unit / Scale:** Sample `Price` values (e.g., `97.0`, `98.5`, `100.0`, `107.0`) are small floating-point numbers rather than full Sri Lankan Rupee (LKR) amounts. The exact unit/scaling factor has not yet been confirmed and must not be assumed without evidence.
3. **Prior Undocumented Preprocessing:** The Kaggle description states the data was preprocessed for consistency, and the file includes an `Unnamed: 0` column, but the exact scraping and preprocessing scripts are not provided.
4. **Mixed Vehicle Conditions:** The dataset may contain `USED`, `NEW`, or other condition categories (the Kaggle page references Used, Reconditioned, and Brand New).
5. **Unverified Upstream Rights:** Raw and unverified processed datasets cannot be committed to Git or redistributed publicly until upstream permissions are resolved.

---

## 6. Unresolved Questions (Deferred to Task 03 and Later)

1. **Price Unit Verification:** What exact monetary unit and scaling factor does `Price` represent, and is that unit consistent across all `9,788` rows?
2. **Project Scope (`Condition` Column):** What are all distinct values and counts in `Condition`, and should non-used records (e.g., `NEW` or Reconditioned vehicles) be retained, flagged, or excluded to match the "Used Vehicle Price Prediction" project scope?
3. **Data Quality Profile:** What is the exact extent of missing values, duplicate listings (including cross-platform duplicates between Ikman.lk and Riyasewana.com), invalid ranges, and outliers? (To be audited in **Task 03 – Dataset Quality Audit**.)
4. **Temporal Coverage:** What is the exact date range in `Date`, and does market inflation or temporal drift require time-aware splitting?
5. **Upstream Redistribution Permissions:** Can any derivative or subset of the dataset be redistributed, or must the repository remain strictly code-only with local-only raw data?
