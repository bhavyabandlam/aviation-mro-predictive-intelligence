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
