# License and Redistribution Notice — LankaAuto AI

**Last Governance Review:** 2026-12-06

---

## 1. Declared Kaggle Dataset License

- **Dataset:** SriLankan Vehicle(Car) Price Dataset
- **Kaggle Publisher:** Prasad Nirmal
- **Source URL:** https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset
- **Declared License on Kaggle:** **MIT** (confirmed via `KaggleLicenseImage.png` provided by the project owner on 2026-12-05).

Under the MIT License, the Kaggle publisher grants broad rights to use, copy, modify, and distribute the publisher's own contribution subject to retaining the license and copyright notice.

---

## 2. Verified Upstream Marketplace Terms (Accessed 2026-12-06)

According to the Kaggle dataset description, the dataset consists of scraped car listings from **Ikman.lk** and **Riyasewana.com**:

1. **Ikman.lk (Saltside Technologies AB):** Published Terms and Conditions explicitly state that *"No material on this site may be copied, reproduced, republished, installed, posted, transmitted, stored or distributed without written permission from Saltside Technologies AB"* and prohibit unauthorized harvesting/scraping.
2. **Riyasewana.com (Riyasewana Lanka (Pvt) Ltd):** Published terms and copyright notices protect the site's compilation and do not grant third-party scraping or public redistribution rights without written permission (`info@riyasewana.com`).

- **Governance Conclusion:** A publisher's MIT declaration on Kaggle does **not** override or resolve upstream website terms of service. Upstream redistribution permissions are **not verified**, and Ikman.lk's published terms explicitly restrict unauthorized redistribution.
- This notice does **not** assert copyright ownership on behalf of any party and does **not** claim that upstream redistribution permissions have been granted.

---

## 3. Project Handling & Derived Artifact Policy

1. **Academic Local Use Only:** `data/raw/car_price_dataset.csv` and `data/processed/*.csv` are stored locally solely for CM3720 coursework and are excluded from Git via `.gitignore`.
2. **No Unauthorized Public CSV Redistribution:** Neither raw nor cleaned CSV files will be uploaded to GitHub, Kaggle, or Hugging Face without verified upstream permission or explicit institutional/lecturer authorization.
3. **Derived Artifacts Review (`models/catboost_model.cbm`, `models/training_coverage.json`):** Trained model weights (`5.37 MiB`) and aggregate category counts (`80.9 KiB`) contain zero row-level records, prices, or PII, but are **not automatically exempt** from upstream terms-of-service review, nor does private hosting resolve licensing obligations. They remain ignored by Git pending explicit project owner / lecturer deployment approval.
4. **Transparent Disclosure:** All documentation, reports, and UI pages honestly distinguish the declared Kaggle MIT license from unverified upstream marketplace rights.
