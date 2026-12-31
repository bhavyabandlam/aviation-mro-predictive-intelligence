# Model Card — FD002 Preprocessing and Normalization

## Intended use
FD002 (NASA C-MAPSS) preprocessing, normalization and feature engineering for RUL research. Not a certified maintenance tool.

## Dataset
- Source: NASA C-MAPSS DS-02 (see docs/DATA_SOURCES.md)
- Train: 53,759 rows, 260 engines; Test: 33,991 rows, 259 engines
- 6 operating conditions recovered via KMeans.

## Normalization artifact
- `models/fd002_condnorm_v1.pkl` (versioned under `data/processed/fd002/versions/<run_id>/`)
- KMeans(n_clusters=6, random_state=42, n_init=10) on setting_1/2/3
- Per-cluster StandardScaler on 21 sensors; zero-variance scales set to 1.0
- Fitted on training engines only; test transformed without refit

## Features
- 105 engineered features (lag1, diff1, rollmean5, rollstd5, slope5) per sensor
- Causal, per-engine, trailing windows

## RUL targets
- Train: max_cycle − cycle (uncapped)
- Test: official labels aligned to final observed cycle (259 targets)

## Leakage safeguards
- Engine-level separation; no future cycles in rolling features
- Normalization fit on train only
- Test RUL not manufactured for earlier cycles

## Artifact versioning/provenance
- Versioned Parquet outputs + CURRENT pointer
- Metadata with SHA-256 checksums, row counts, schema version

## Validation/test evidence
- 53,759×133 train, 33,991×132 test, 259×3 targets
- FD002 test suite: 53+ passed (ingestion, validation, RUL, features, normalization, parquet, integration, leakage, publication)
- Lint (ruff) clean on FD002 modules; mypy clean on fixed modules

## Known limitations
- Sensor physical units unspecified by NASA
- Uncapped RUL (may be capped later as modelling choice)
- Performance warnings from feature loop (non-correctness)
- No predictive model trained yet

## Current predictive model status
No RUL predictive model has been trained or evaluated. This card documents preprocessing/normalization only.

## FD003 RUL Model

- **Dataset:** NASA C-MAPSS FD003, a simulated single-operating-condition benchmark.
- **Selected model:** RandomForest; no scaling; `sensor_10` excluded from the
  selected RUL feature set.
- **Grouped cross-validation:** RMSE **15.348 cycles**.
- **Official test:** 100 final-cycle engines; MAE **13.803 cycles**, RMSE
  **18.694 cycles**, R² **0.7961**. No NASA asymmetric score is reported.
- **Artifact:** `models/fd003_rul_selected_v1.joblib`. FD003 has no CondNorm
  artifact.

The saved explanation is
`reports/explainability/fd003_rul_shap_summary.json`. Its global attributions
differ from the Phase 3 reference by at most **3.55e-15**; the saved SHAP
additivity check passed with maximum absolute error **1.88e-13**. SHAP values
describe model associations, not causation.

## FD003 Anomaly Candidate Scoring

- **Model:** IsolationForest; artifact `models/fd003_anomaly_v1.joblib`.
- **Validation only:** 1,132 candidates (**24.04%**) with `engine_age`, versus
  766 (**16.27%**) for the sensor-only ablation. These are unsupervised
  candidate scores, not confirmed anomalies. No confirmed labels or
  precision/recall are established, and the official test set was not
  evaluated for anomaly detection.
- **Sensor-context provenance:** Both reports count top-3 robust-scaled
  deviation feature-slot occurrences across flagged rows, without
  deduplicating by row. The Phase 2 model card records `sensor_04` **232** and
  `sensor_11` **186** (`reports/model_card_fd003_anomaly.json`), using raw
  engineered validation features transformed by the early-life-fitted model
  preprocessor. The Phase 3 replay records **235** and **187**, respectively
  (`reports/fd003_diagnostics/fd003_diagnostics.json` and
  `docs/DIAGNOSTICS_FD003.md`), using the versioned Parquet features, whose
  imputer was fitted on all training engines per that version's `metadata.json`.
  These are different imputation scopes; retain each figure with its source
  rather than treating the counts as interchangeable.

The registry entry `fd003_anomaly_v1` stores `top_sensor_context` as a list
inside `entry.metrics` in `src/aviation_mro/services/model_registry.py`.
