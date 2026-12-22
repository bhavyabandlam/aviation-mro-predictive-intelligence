# FD001 Verification Status and Remaining Unverified Items

**Updated:** 2026-12-21

This note separates facts observed on the current checkout from items that
remain optional or unverified. Local artifact presence does not imply that the
artifact is tracked in Git or that a full application workflow was rerun.

## Verified on disk or in Git

| Area | Verified status |
|---|---|
| FD001 raw data | `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` are present under `data/raw/fd001/`; these files are not tracked by Git. |
| RUL v2 artifacts | `models/baseline_rul_model_v2.pkl` and `reports/model_card_baseline_v2.json` are present. `src/aviation_mro/models/baseline.py` now writes the matching v2 filenames. |
| Anomaly model | The current `models/anomaly_model.pkl` and `reports/anomaly_model_card.json` were regenerated with the near-constant `sensor_6` excluded from default anomaly features. The card reports 170 features and a validation anomaly rate of 0.010020974131903984; no `sensor_6` feature or attribution remains. |
| SHAP output | `reports/explainability/rul_shap_summary.json` exists on disk. Its presence does not establish that the current environment can regenerate it. |
| v1.0.0 release | The `v1.0.0` tag is present on `origin`; it points to commit `8e3ff7c98c57d2e7664df80c22f424e7b0a0bc58`. |
| FD002 implementation | FD002 model modules `fd002_baseline.py`, `fd002_candidates.py`, and `fd002_anomaly.py` exist under `src/aviation_mro/models/`. This confirms implementation files are present, not that FD002 evaluation was rerun here. |
| CI configuration | `.github/workflows/ci.yml` exists. The status of the latest GitHub Actions run was not checked for this update. |

## Remaining unverified or optional items

| Item | Status and limitation |
|---|---|
| FD001 outer archive checksum | The documented outer ZIP is absent locally, so its hash cannot be independently verified from this checkout. The individual FD001 files are present. |
| Full dashboard runtime | No end-to-end browser review of all pages was performed for this update. |
| SHAP regeneration | A SHAP summary file exists, but regenerating the explanation pipeline was not part of this verification. |
| XGBoost | Inclusion in model comparison is conditional on XGBoost being available; whether it is installed or used for a current training run is unverified. |
| MLflow | Experiment tracking remains optional; use and configuration were not verified. |
| BTS TranStats / OurAirports | Optional external data integrations remain deferred/unverified; no ingestion or data validation was performed here. |
| FD003 / FD004 generalization | No FD003/FD004 model training or cross-dataset generalization check was performed. |
| GitHub Actions result | The workflow file is present, but no current CI run result is claimed. |
| Deployment | No Docker/cloud deployment configuration or deployment run was assessed in this update. |

## Verification scope

This update verifies filesystem presence and selected Git references only. It
does not claim full dashboard acceptance, CI success, optional-data integration,
cross-dataset generalization, or production deployment.
