# FD001 Unverified Items

**Repository:** Aviation MRO Predictive Intelligence Platform
**Generated:** 2026-11-22

This document lists items that could NOT be independently verified from available evidence. These are gaps, assumptions, or items requiring external data/manual confirmation. They do not indicate defects — they are honest limitations of what can be confirmed from the repository alone.

---

## 1. Raw Data Files Not in Git

| Item | Status | Reason |
|------|--------|--------|
| `data/raw/fd001/train_FD001.txt` | Not verified | Excluded from Git (.gitignore); not present in working tree |
| `data/raw/fd001/test_FD001.txt` | Not verified | Excluded from Git (.gitignore); not present in working tree |
| `data/raw/fd001/RUL_FD001.txt` | Not verified | Excluded from Git (.gitignore); not present in working tree |

**Impact:** Row counts, column counts, and data shapes cited in this report are inferred from source code constants and model card fingerprints, not from direct file inspection. The code expects these files at `data/raw/fd001/` but they are not tracked.

**Verification needed:** Download the NASA C-MAPSS FD001 dataset from the official PCoE repository and place files under `data/raw/fd001/`. Then run `python -m pytest` to confirm ingestion tests pass against real data.

---

## 2. Trained Model Artifacts Not in Git

| Item | Status | Reason |
|------|--------|--------|
| `models/baseline_rul_model.pkl` | Not verified | Excluded from Git (.gitignore); not present in working tree |
| `models/baseline_rul_model_v2.pkl` | Not verified | Referenced in dashboard but not confirmed present |

**Impact:** Model card `reports/model_card_baseline_v2.json` exists and contains metrics, but the underlying `.pkl` artifact cannot be confirmed from Git. The dashboard references `baseline_rul_model_v2.pkl` (v2 suffix) while baseline.py saves `baseline_rul_model.pkl` — naming mismatch is unverified.

**Verification needed:** Run `python src/aviation_mro/models/baseline.py` to train and regenerate the model artifact. Confirm the dashboard loads the correct artifact name.

---

## 3. Dashboard Runtime Not Verified

| Item | Status | Reason |
|------|--------|--------|
| `streamlit run src/dashboard/app.py` | Not verified | Requires all artefacts (reports, parquet, model cards) present; smoke tests exist but full runtime not executed in this session |

**Impact:** All 9 dashboard pages are implemented and unit-tested, but end-to-end rendering with real data was not executed.

**Verification needed:** Ensure artefacts exist, then run `streamlit run src/dashboard/app.py` and navigate each page.

---

## 4. SHAP Explainability

| Item | Status | Reason |
|------|--------|--------|
| SHAP integration | Not verified | `shap==0.54.1` is a dependency; dashboard has an explainability page; actual SHAP values/plots not confirmed generated |

**Impact:** Explainability module exists but SHAP output was not observed.

**Verification needed:** Run the explainability pipeline and confirm SHAP summary/force plots generate without error.

---

## 5. Synthetic MRO Data

| Item | Status | Reason |
|------|--------|--------|
| Synthetic MRO generator output | Not verified | Code exists; data not in Git; row counts and schema not directly inspected |

**Impact:** Financial and inventory modules depend on synthetic MRO data (seed=42). Outputs are labelled synthetic but actual values not confirmed.

**Verification needed:** Run the synthetic data generator and inspect row counts, schemas, and key KPIs.

---

## 6. BTS TranStats and OurAirports Data

| Item | Status | Reason |
|------|--------|--------|
| BTS TranStats operational data | Not referenced in code | Listed in DEVELOPER_HANDOFF as optional; no ingestion code found |
| OurAirports reference data | Not referenced in code | Listed as optional; no ingestion code found |

**Impact:** These are optional sources per the handoff. Their absence is not a defect, but they are unverified as "not needed" vs "not yet implemented."

---

## 7. GitHub Release

| Item | Status | Reason |
|------|--------|--------|
| Public GitHub release/tag | Not verified | Repo pushed to `main` branch; no release tag or GitHub Release observed |

**Impact:** Code is on GitHub but no formal release exists.

**Verification needed:** Create a GitHub release tag if formal distribution is required.

---

## 8. XGBoost Model

| Item | Status | Reason |
|------|--------|--------|
| XGBoostRegressor in model comparison | Conditional | `HAS_XGB` flag; only included if xgboost installed at runtime |

**Impact:** Model card shows 6 models (no XGBoost), suggesting xgboost was not installed during the training run that produced the card.

**Verification needed:** Install xgboost and retrain to confirm XGBoost appears in comparison.

---

## 9. MLflow Experiment Tracking

| Item | Status | Reason |
|------|--------|--------|
| mlflow integration | Optional dependency | Listed in pyproject optional deps; no usage observed in source |

**Impact:** Not a defect — mlflow is optional per the dependency strategy.

---

## 10. Notebooks and Scripts

| Item | Status | Reason |
|------|--------|--------|
| `notebooks/` directory | Excluded from lint/format | Per ruff config: "Notebooks are for exploration" |
| `scripts/` directory | Excluded from lint/format | Per ruff config: scratch/experimental scripts |

**Impact:** These directories are intentionally excluded from quality gates. No notebooks or scripts were observed to verify.

---

## 11. Cross-Dataset Generalization

| Item | Status | Reason |
|------|--------|--------|
| FD002, FD003, FD004 | Not implemented | Model card limitations state: "Model trained on FD001 only — may not generalize to other operating conditions" |

**Impact:** Known limitation, documented in model card. Not a defect.

---

## 12. Production Deployment

| Item | Status | Reason |
|------|--------|--------|
| Dockerfile | Not found | No Dockerfile observed in repository |
| CI/CD pipeline | Not found | No GitHub Actions or CI config observed |
| Cloud deployment | Not applicable | Local-first design; no cloud services required |

**Impact:** Repository is local-first by design. Deployment artifacts are out of scope per SRS.

---

## Summary Table

| # | Unverified Item | Verification Method | Blocker? |
|---|----------------|---------------------|----------|
| 1 | Raw FD001 data files | Download + place in `data/raw/fd001/` | Yes (for full pipeline) |
| 2 | Trained model `.pkl` | Run `baseline.py` training | Yes (for dashboard) |
| 3 | Dashboard runtime | Run `streamlit run` | No (unit tests pass) |
| 4 | SHAP explainability | Run explainability pipeline | No |
| 5 | Synthetic MRO data | Run synthetic generator | No |
| 6 | BTS/OurAirports | Optional; confirm not needed | No |
| 7 | GitHub release | Create release tag | No |
| 8 | XGBoost model | Install xgboost + retrain | No |
| 9 | MLflow | Optional; not required | No |
| 10 | Notebooks/scripts | Excluded from scope | No |
| 11 | FD002-FD004 | Documented limitation | No |
| 12 | Deployment | Local-first by design | No |

---

*End of Unverified Items*