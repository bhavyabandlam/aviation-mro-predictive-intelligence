# Changelog

All notable changes to the Aviation MRO Predictive Intelligence Platform are
documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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