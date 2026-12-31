# Changelog

All notable changes to the Aviation MRO Predictive Intelligence Platform are
documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Completed the FD003 benchmark through Phases 1–6: EDA (PR #14), feature
  engineering and RUL/anomaly baselines (PR #15), frozen-model diagnostics,
  anomaly ablation, and wording clarification (PRs #16 and #17), registry,
  SHAP publication, and guardrail tests (PR #18), dashboard integration and
  the combined 9/9 top-bar artifact-count test (PR #19), and this documentation
  and CI/dependency review.
- Added FD003 documentation for its versioned Parquet outputs, `.joblib`
  artifacts, model metrics, dashboard selector, and evaluation boundaries.
- Confirmed CI's `pytest -q` collects FD003 tests and the existing dependency
  pins cover the FD003 stack; no workflow or requirements change was needed.

### Known Issues

- Eight local setup errors remain in `tests/test_explainability.py` at
  `src/aviation_mro/explainability/rul_explainer.py:267`: SHAP sum `13.133493`
  versus model output `13.639426`. This is an untouched FD001 follow-up.
- One pre-existing `mypy src` error remains at
  `src/aviation_mro/models/baseline.py:422` (`stats.probplot`).

## [1.2.0] - 2026-12-25

### Changed

- Redesigned the responsive FD001/FD002 failure cockpit dashboard (PR #11,
  `54a0e14`).

### Fixed

- Pinned `pandas-stubs==3.1.2.261202` and `scipy-stubs==1.18.1.3` in
  `requirements.txt` and resolved mypy type errors for local/CI parity (PR #12,
  `b420020`).

### Notes

- Recorded the v1.2.0 verification note in `.streamlit/config.toml` (`4830c25`).
- Layout variances: `config/` contains `business_rules.yaml`,
  `data_sources.yaml`, and `model_config.yaml` (no `config/settings.yaml`);
  dashboard modules live under `src/dashboard/`.
- `FeatureConfig.lags` defaults to `(1, 2)` in
  `src/aviation_mro/features/rul_features.py`, while the preserved FD001
  baseline v2 artefact uses `lags=()` (152 features).
- A local rebuild under scikit-learn 1.9.1 / NumPy 2.5.3 reproduces all four
  dummy/linear validation RMSE scores; tree-ensemble scores drift slightly:
  RandomForest `19.9208` → `19.9146`, GradientBoosting `19.6761` → `19.6822`.
  Test metrics are MAE `13.33`, RMSE `18.07`, and R² `0.8109`.
- The preserved `models/anomaly_model.pkl` uses 200 trees and threshold
  `-0.06355867416425616`; its SHA-256 remained unchanged during this task.
- Verified 828 tests across unit and integration runs: 816 passed and 12 skipped by default; all 23 tests in `tests/test_anomaly_train.py` and `tests/test_baseline.py` passed with `--run-integration`.

## [1.1.0] - 2026-12-22

### Added

- FD002 dashboard integration across executive, EDA, RUL, anomaly,
  explainability, and provenance views (`src/dashboard/views/`,
  `src/dashboard/components.py`, `src/dashboard/data_loader.py`,
  `src/dashboard/app.py`).
- FD002 RUL and anomaly model registry entries in
  `src/aviation_mro/services/model_registry.py` with tests in
  `tests/test_model_registry_service.py`.
- Dashboard AppTest coverage for FD001 default behaviour and FD002 views
  (`tests/test_dashboard_fd002.py`).

### Fixed

- Aligned FD001 RUL v2 paths, removed `sensor_6` from anomaly features, and
  updated anomaly thresholds and `reports/anomaly_model_card.json` (PR #8).
- Satisfied Ruff lint/format and Mypy checks across dashboard and service
  modules, and added skip guards in `tests/conftest.py` for FD002 registry
  tests when gitignored `.pkl` artefacts are absent.

## [1.0.0] - 2026-12-18

### Added

- FD002 Phase 2 (EDA and statistics, per `docs/SRS.md`): reusable EDA module
  (`src/aviation_mro/analytics/fd002_eda.py`), reproducible runner
  (`scripts/run_fd002_eda.py`), executed notebook
  (`notebooks/02_eda_fd002.ipynb`), reports/charts under
  `reports/eda_fd002/`, documentation (`docs/EDA_FD002.md`), and 35 tests
  (`tests/test_fd002_eda.py`). Project Phase 2 is EDA/statistics. FD002 RUL
  and anomaly predictive-model work was merged in a later milestone; the
  implementations are in `src/aviation_mro/models/fd002_baseline.py`,
  `fd002_candidates.py`, and `fd002_anomaly.py`, with artifacts under `models/`.

### Fixed

- Reconciled the synthetic MRO generator and SQLite schema with SRS fields,
  including `is_synthetic`, synthetic `SYN-AIRFRAME-####` aircraft IDs, and
  executable SQLite foreign-key enforcement.
- Reconciled all 10 SRS KPI definitions with the actual SQLite schema and
  calculation tests (`db0fd06`).
- Completed full 64-character SHA-256 provenance for `DS-01`, registered
  `SYN-MRO-BIZ`, and documented honest licensing/retrieval metadata
  (`218062e`).
- Replaced abbreviated DS-05/06/07 Parquet fingerprints with verified
  SHA-256 hashes and corrected stale README status and roadmap claims
  (`fe36b97`).

### Deferred to v2.0 (Change Control)

The following optional datasets and export capability are deferred from v1.0:

- NASA N-CMAPSS (`DS-02` in `config/data_sources.yaml`).
- BTS Airline On-Time Performance (`DS-03` in `config/data_sources.yaml`).
- OurAirports reference data (`DS-04` in `config/data_sources.yaml`; cross-referenced
  as `DS-06` in `docs/SRS.md`).
- Optional PDF report export (SRS); CSV, PNG, and HTML exports are implemented
  for v1.0.

## [0.1.0] - 2026-11-18

### Added

- Repository, package and tooling scaffold (Python 3.13, Ruff, mypy, pytest).
- NASA C-MAPSS FD001 ingestion (whitespace parser), profiling and EDA reports.
- Synthetic MRO business-data generator with deterministic seed and manifest.
- Typed configuration loaders and business-rule parameters.
- SQLite persistence layer (schema + `MRODatabase`) and Parquet exports.
- Data validation layer (schema / referential-integrity / quality checks).
- RUL regression pipeline (engine-level split, leakage-safe) and model cards.
- IsolationForest anomaly detection with contamination sweep and attribution.
- SHAP explainability report for the RUL model.
- Maintenance forecasting baselines with chronological backtesting and
  prediction intervals.
- Inventory analytics (ROP, safety stock, stockout risk, EOQ recommendations).
- Financial analytics (labour/parts/downtime/holding/stockout costs, scenarios).
- Nine-page Streamlit dashboard with provenance badges.
- Licensing (`LICENSE`), changelog, dependency documentation and CI workflow.

### Notes

- NASA C-MAPSS FD001 remains the primary external dataset; synthetic MRO data is
  the business-analytics dataset. N-CMAPSS is optional; BTS and OurAirports are
  deferred. See `docs/DATA_SOURCES.md`.
- Third-party datasets are not covered by the repository `LICENSE`; see
  `docs/DATA_SOURCES.md` and `docs/DEPENDENCIES.md`.