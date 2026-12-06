# Dataset Publication & Deployment Approval Checklist — Task 16

Use this checklist before executing any manual dataset publication or public Streamlit Community Cloud deployment.

---

## A. Pre-Publication Governance Gate

- [x] Raw dataset SHA-256 verified unchanged (`4208D2673CF4D9C8D3D6042DC8A1B97004671812441975F5879550059FBCE1AB`).
- [x] Cleaned dataset SHA-256 verified unchanged (`6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2`).
- [x] Academic Data Card (`data/DATA_CARD.md`), Sources (`data/SOURCES.md`), License Notice (`data/LICENSE_NOTICE.md`), and copy-ready description (`data/PUBLICATION_DESCRIPTION.md`) prepared.
- [x] Upstream marketplace terms reviewed (Ikman.lk restricts unauthorized reproduction/redistribution; Riyasewana.com rights unverified).
- [ ] **Decision Required (Owner / Lecturer):** Confirm whether **Option C** (reproducible preparation package + original Kaggle link, no CSV redistribution) satisfies the CM3720 rubric, OR confirm written permission/approval before executing manual CSV upload (Option A/B).
- [ ] **Optional Confirmation:** Contact Kaggle publisher Prasad Nirmal to confirm whether `Price` is officially scaled in LKR lakhs (`100,000 LKR`).

---

## B. Manual Dataset Publication Steps (ONLY If Permitted / Approved)

> Do **not** execute these steps unless upstream permission or explicit institutional/lecturer clearance is confirmed.

1. Confirm `data/processed/vehicles_cleaned.csv` matches SHA-256 `6CD66020CE020EA6CB141A66F415E09928BDE18387521DE40F2142D4128889E2` (`9,273` rows × `13` columns).
2. Choose target platform (**Kaggle** or **Hugging Face Datasets**).
3. Create a new dataset titled: `LankaAuto AI — Cleaned Sri Lankan Used Vehicle Listings (CM3720)`.
4. Upload `data/processed/vehicles_cleaned.csv` and `data/DATA_CARD.md`.
5. Paste the copy-ready text from `data/PUBLICATION_DESCRIPTION.md` into the dataset description (preserving attribution to Prasad Nirmal, original Kaggle URL, Ikman.lk, Riyasewana.com, historical date window `2024-12-03` to `2025-02-05`, and unverified price unit notice).
6. Record the real published URL in `README.md` and `PROJECT_STATUS.md` after publication (never insert placeholder URLs).

---

## C. Pre-Deployment Model Artifact Gate (For Tasks 17–18)

- [x] Verified `models/catboost_model.cbm` (`5.37 MiB`, SHA-256 `301868837DCC9369FE39B375D7A55F5606A4F2894375D1B34401119CB22AA905`) and `models/training_coverage.json` (`80.9 KiB`, SHA-256 `1DD91096A07BF59BFAA145021B0FE288F32B0F00326F3C5CABF739E2FFBFB8A3`) contain zero row-level records or PII.
- [x] Verified `app.py` requires zero raw or processed CSVs at runtime (`36/36` pytest tests passing).
- [x] **Owner Deployment Decision Recorded (2026-12-06):** Project owner elected to proceed with academic Streamlit Community Cloud deployment tracking `models/catboost_model.cbm` and `models/training_coverage.json` via `.gitignore` exceptions, while explicitly acknowledging that upstream marketplace (Ikman.lk / Riyasewana.com) redistribution rights remain unverified and no third-party legal clearance has been obtained. Raw and processed CSV files remain strictly excluded from Git.
