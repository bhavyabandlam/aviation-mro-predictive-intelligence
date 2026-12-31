# Aviation MRO Predictive Intelligence Platform

A local-first, reproducible analytics platform for aviation **M**aintenance,
**R**epair and **O**verhaul (MRO). It blends the **NASA C-MAPSS FD001** and **FD002**
simulated turbofan degradation benchmarks with **synthetic MRO business data** to
deliver exploratory analysis, remaining-useful-life (RUL) prediction, anomaly
detection, demand forecasting, inventory analytics, financial analytics and
explainability — all surfaced through a Streamlit dashboard.

> **Data notice:** NASA FD001, FD002 and FD003 are *simulations*; all MRO
> business data is *synthetic* (generated with seed=42). This project is for
> development and demonstration, not production decision-making.

## Business Problem

Aircraft maintenance decisions have significant safety, operational, and financial
implications. Unplanned downtime costs airlines millions annually, while overly
conservative maintenance wastes resources. Predictive intelligence enables:

- **Proactive maintenance planning** — predicting component failures before they occur
- **Resource optimization** — scheduling maintenance during planned downtime windows
- **Inventory management** — ensuring parts availability while minimizing holding costs
- **Financial planning** — forecasting maintenance expenditures and identifying cost savings

This platform demonstrates how sensor data from turbofan engines (NASA C-MAPSS)
can be transformed into actionable maintenance intelligence.

## Project Architecture

### FD001 Pipeline (Implemented)

Complete analytics platform built on NASA FD001 (single operating condition):

| Component | Implementation |
|-----------|----------------|
| EDA & Profiling | `src/profile_fd001.py`, `docs/PROFILING_FD001.md` |
| RUL Model | GradientBoostingRegressor (182 features) |
| Anomaly Detection | IsolationForest (unsupervised) |
| Demand Forecasting | Seasonal-naive baselines |
| Inventory Analytics | 150 parts, safety stock, reorder points |
| Financial Analytics | Cost modeling, scenario analysis |
| Explainability | SHAP TreeExplainer |
| Dashboard | Streamlit (9 pages) |

### FD002 Phase 1 (Implemented)

Data engineering pipeline for NASA FD002 (six operating conditions):

| Component | Implementation |
|-----------|----------------|
| Ingestion | `src/aviation_mro/ingestion/fd002.py` — raw NASA text files |
| Assessment | `src/aviation_mro/preprocessing/fd002_assessment.py` — data quality checks |
| Validation | `src/aviation_mro/validation/fd002.py` — Pandera schemas |
| Normalization | `src/aviation_mro/preprocessing/fd002_normalization.py` — condition-aware KMeans (6 clusters) + per-cluster scaling |
| Features | `src/aviation_mro/features/fd002_features.py` — 105 engineered features (lag, diff, rolling, slope) |
| RUL Targets | `src/aviation_mro/targets/fd002_rul.py` — train cycles-to-failure, test final-cycle targets |
| Persistence | `src/aviation_mro/persistence/fd002_parquet.py` — versioned Parquet with atomic publication |
| CLI | `src/profile_fd002.py` — dataset profiling |

### FD002 Phase 2 — EDA and Statistics (Implemented)

Project Phase 2 per `docs/SRS.md` (FR-03/FR-04): exploratory analysis of raw
FD002 sensor values, operating conditions, correlations, degradation trends
and assumption-gated hypothesis tests. (FD002 predictive modelling is a
later dataset milestone, not project Phase 2 — see Future Roadmap.)

| Component | Implementation |
|-----------|----------------|
| EDA module | `src/aviation_mro/analytics/fd002_eda.py` — profiling, descriptives, quality, IQR outliers, correlations, per-engine trends, hypothesis tests (Holm-corrected, effect sizes) |
| Runner | `scripts/run_fd002_eda.py` — `reports/eda_fd002/` JSON/Markdown/CSV reports + 8 charts, seed 42 |
| Notebook | `notebooks/02_eda_fd002.ipynb` — executed companion calling the EDA module |
| Documentation | `docs/EDA_FD002.md`, `reports/eda_fd002/EDA_FD002_REPORT.md` |
| Tests | `tests/test_fd002_eda.py` — 35 tests (module + runner smoke/reproducibility) |

**FD002 Dataset Dimensions:**
- Train: 53,759 rows × 133 columns (260 engines, full run-to-failure)
- Test: 33,991 rows × 132 columns (259 engines, truncated)
- Test RUL Targets: 259 rows × 3 columns
- Engineered features: 105 (5 per sensor × 21 sensors)

### FD003 Phases 1–6 (Implemented)

FD003 is a simulated, single-operating-condition benchmark with two fault
modes. Phases 1–6 cover EDA, feature engineering and RUL/anomaly baselines,
post-hoc diagnostics, model registry and SHAP publication, dashboard
integration, and documentation/CI closure.

- Raw dimensions: 24,720 training rows and 16,596 test rows, 100 engines per
  split. Five constant sensors are dropped; `sensor_10` has zero IQR and is
  excluded from the selected RUL model.
- Processed Parquet is versioned: `data/processed/fd003/CURRENT` points to
  `data/processed/fd003/versions/<run_id>/`. Model artifacts are
  `models/fd003_rul_selected_v1.joblib` and
  `models/fd003_anomaly_v1.joblib`; FD003 has no CondNorm artifact.
- RUL: selected `RandomForest`, no scaling; grouped-CV RMSE **15.348** cycles;
  official final-cycle test RMSE **18.694** and R² **0.7961**. No NASA
  asymmetric score is reported.
- Anomaly: unsupervised validation candidates only—**1,132 / 24.04%** with
  `engine_age`, compared with **766 / 16.27%** for the sensor-only ablation.
  There are no confirmed anomaly labels, precision/recall is not established,
  and the official test set was not evaluated for anomaly detection.
- The four late-life slope groups (silhouette **0.402**) are exploratory and
  descriptive, not validated fault-mode labels.

## Technology Stack

| Category | Technology |
|----------|------------|
| **Language** | Python 3.13 |
| **Data Processing** | pandas 3.0.6, numpy 2.5.3, pyarrow 26.0.1 |
| **Validation** | Pandera (schema validation) |
| **ML/Stats** | scikit-learn 1.9.1, scipy 1.18.1, statsmodels 0.14.4 |
| **Visualization** | matplotlib 3.11.2, shap 0.54.1 |
| **Dashboard** | Streamlit 1.67.0 |
| **Testing** | pytest 9.2.0 |
| **Linting/Formatting** | ruff 0.17.4 |
| **Type Checking** | mypy |
| **Serialization** | joblib 1.4.2, PyYAML 6.0.3 |

## Dataset Information

### NASA C-MAPSS FD001

| File | Description|
|------|------------|
| `train_FD001.txt` | 20,631 rows, 100 engines, run-to-failure |
| `test_FD001.txt` | 13,096 rows, 100 engines, truncated |
| `RUL_FD001.txt` | 100 RUL values |

Single operating condition, 26 columns (unit, cycle, 3 settings, 21 sensors).

### NASA C-MAPSS FD003

| File | Description |
|------|-------------|
| `train_FD003.txt` | 24,720 rows, 100 engines, run-to-failure |
| `test_FD003.txt` | 16,596 rows, 100 engines, truncated |
| `RUL_FD003.txt` | 100 official RUL values |

Single operating condition, two simulated fault modes, and 26 raw columns
(unit, cycle, 3 settings, 21 sensors).

### NASA C-MAPSS FD002

| File | Description |
|------|-------------|
| `train_FD002.txt` | 53,759 rows, 260 engines, run-to-failure |
| `test_FD002.txt` | 33,991 rows, 259 engines, truncated |
| `RUL_FD002.txt` | 259 RUL values |

Six operating conditions (altitude, Mach, throttle resolver angles), 26 columns.

**SHA256 (FD002 raw files, verified immutable):**
- `train_FD002.txt`: `dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f`
- `test_FD002.txt`: `de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02`
- `RUL_FD002.txt`: `c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b`

### Synthetic MRO Business Data

| Dataset | Description |
|---------|-------------|
| `synthetic_mro_v1` | Maintenance demand, labor hours (seed=42) |
| `synthetic_inventory_v1` | Parts inventory, lead times (seed=42) |
| `synthetic_financial_v1` | Maintenance costs, scenarios (seed=42) |

## Key Results

| Area | Result |
|---|---|
| **FD001 RUL prediction** (GradientBoosting) | Test **MAE 13.49**, **RMSE 18.25**, **R² 0.807** |
| **FD001 Anomaly detection** (IsolationForest) | Unsupervised; 182 features; default threshold −0.0796 |
| **FD002 Data Pipeline** | 71/71 tests passing; condition-aware normalization; 105 features |
| **FD003 RUL prediction** (RandomForest) | Grouped-CV RMSE **15.348**; official test RMSE **18.694**, R² **0.7961**; no scaling |
| **FD003 Anomaly scoring** (IsolationForest) | Validation candidates only: **1,132 / 24.04%** with `engine_age`; **766 / 16.27%** sensor-only ablation |
| Demand forecasting (seasonal-naive) | Test MAE 2.77, WAPE 0.55 (period 52) |
| Inventory analytics | 150 parts; 421 replenishment recommendations |
| Financial analytics | Baseline ≈ **$897.9M/yr**; best scenario saves ≈ **$187.5M** |
| Explainability (SHAP) | TreeExplainer; additivity max error ≈ 1.85e-06 |

## Installation

```bash
# 1. Create environment (Python 3.13)
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
#   or: pip install -e .
#   with dev tools: pip install -e ".[dev]"
```

**Requirements:** Python 3.13+, pandas, numpy, pyarrow, scikit-learn, pandera, pytest, ruff, mypy.

## Quick Start

### Dashboard (FD001 default; FD002 and FD003 selectable)

```bash
streamlit run src/dashboard/app.py
```

The dashboard opens at `http://localhost:8501` with 9 pages covering EDA, RUL
prediction, anomaly detection, forecasting, inventory, financial analytics, and
explainability. The dataset selector keeps FD001 as its default and also
supports FD002 and FD003.

FD003 reports and model cards are optional saved inputs; missing EDA PNG plots
under `reports/eda_fd003/plots/` are handled as an empty state. The dashboard
does not retrain models.

### FD002 Data Pipeline

```bash
# Profile FD002 dataset
python src/profile_fd002.py

# Build processed Parquet datasets (versioned, atomic)
python -c "from aviation_mro.persistence.fd002_parquet import build_and_save; \
  from pathlib import Path; \
  build_and_save(Path('data/raw/fd002'), Path('data/processed/fd002'))"
```

**Outputs:**
- `data/processed/fd002/train_processed.parquet` (53,759 × 133)
- `data/processed/fd002/test_processed.parquet` (33,991 × 132)
- `data/processed/fd002/test_rul_targets.parquet` (259 × 3)
- `data/processed/fd002/versions/<run_id>/` (versioned snapshots)
- `data/processed/fd002/CURRENT` (points to active version)

## Dashboard Pages (9)

1. **Executive Overview** — headline KPIs across all sections (mixed sources)
2. **Data Quality & EDA** — NASA FD001 profiling and sensor analysis
3. **RUL Prediction & Explainability** — GradientBoosting performance + SHAP summary
4. **Anomaly Detection** — IsolationForest scores, thresholds, attributions
5. **Maintenance Forecasting** — seasonal-naive baselines + demand explorer
6. **Inventory Analytics** — reorder points, safety stock, stockout risk, recommendations
7. **Financial Analytics** — cost breakdown, KPIs, scenarios
8. **Explainability (SHAP)** — global importance + per-engine explanations
9. **Data Provenance & Sources** — sources, seeds, fingerprints, artefact status

Each page reads saved artefacts only; missing files produce a non-fatal warning.

## Project Structure

```
src/aviation_mro/        Core package (analytics, features, models, explainability)
  ingestion/             FD002 data loading
  preprocessing/         FD002 normalization (condition-aware)
  features/              FD002 feature engineering (105 features)
  targets/               FD002 RUL target construction
  persistence/           FD002 versioned Parquet storage
  validation/            FD002 Pandera schemas
src/dashboard/           Streamlit app (app.py + views/ for the 9 pages)
src/profile_fd001.py     FD001 profiling CLI
src/profile_fd002.py     FD002 profiling CLI
data/raw/fd001/          NASA FD001 raw data
data/raw/fd002/          NASA FD002 raw data
data/raw/fd003/          NASA FD003 raw data
data/processed/          Parquet datasets (gitignored)
models/                  Saved model artefacts (gitignored)
reports/                 JSON/Markdown reports and plots
tests/                   Pytest suites (71 FD002 tests + FD001 suites)
docs/                    DATA_SOURCES.md, PROFILING_FD001.md, EXPLAINABILITY.md
SRS.md                   Software Requirements Specification (v1.0, as-built)
DEVELOPER_HANDOFF.md     Developer handoff (v1.0, as-built)
```

## Regenerating Analytics

### FD001

| Section | Command |
|---|---|
| EDA | `python -m aviation_mro.analytics.eda` |
| RUL model | `python -m aviation_mro.models.baseline` |
| Anomaly model | `python -m aviation_mro.models.anomaly_train` |
| Forecasting | `python -m aviation_mro.analytics.forecasting.train` |
| Inventory | `python -m aviation_mro.analytics.inventory.pipeline` |
| Financial | `python -m aviation_mro.analytics.financial.pipeline` |
| SHAP explanations | `python -m aviation_mro.explainability.rul_explainer` |

### FD002

| Section | Command |
|---|---|
| Profile | `python src/profile_fd002.py` |
| Build datasets | `python -c "from aviation_mro.persistence.fd002_parquet import build_and_save; from pathlib import Path; build_and_save(Path('data/raw/fd002'), Path('data/processed/fd002'))"` |

The SHAP step and the dashboard **never retrain** models.

## Testing & Quality

### FD002 Tests (71 tests)

```bash
# Fast tests (~10s)
pytest tests/test_fd002_assessment.py tests/test_fd002_features.py \
  tests/test_fd002_ingestion.py tests/test_fd002_leakage.py \
  tests/test_fd002_parquet.py tests/test_fd002_rul.py \
  tests/test_fd002_validation.py -v

# Integration tests (~100s)
pytest tests/test_fd002_integration.py tests/test_fd002_normalization.py -v

# Publication tests (~20 min, run full pipeline)
pytest tests/test_fd002_publication.py -v
```

**FD002 verified:** 71/71 tests passing.

### Full Test Suite

```bash
pytest -q                              # full suite (FD001 + FD002 + FD003)
pytest tests/test_explainability.py -v # focused SHAP tests
pytest tests/test_dashboard.py -v      # Streamlit smoke (all 9 pages)
```

### Quality Gates

```bash
ruff check src/aviation_mro/ tests/    # lint (FD002 core + tests)
ruff format --check src/aviation_mro/ tests/  # formatting
mypy src/aviation_mro/                 # type checks (69 files)
```

**Verified quality gates:**
- ✅ Ruff lint: 0 errors (core pipeline + tests)
- ✅ Ruff format: 136 files formatted
- ✅ Mypy: 0 issues in 69 source files
- ✅ FD002 tests: 71/71 passing
- ✅ Raw data integrity: SHA256 verified
- ✅ No data leakage (causal features, train-only normalization)
- ✅ Reproducible pipeline (identical checksums)
- ✅ Atomic publication with corruption detection

**Note:** Experimental scripts in `src/run_fd002_*.py` have lint warnings but are not
imported by the core pipeline. They are development utilities, not production code.

## Data Sources

- **NASA C-MAPSS FD001** — simulated turbofan run-to-failure, single condition (EDA, RUL, Anomaly).
- **NASA C-MAPSS FD002** — simulated turbofan run-to-failure, six operating conditions (Phase 1 data engineering).
- **NASA C-MAPSS FD003** — simulated turbofan run-to-failure, single operating condition and two fault modes (Phases 1–6; exploratory groups are not fault labels).
- **Synthetic MRO demand** (`synthetic_mro_v1`, seed=42) — forecasting, inventory.
- **Synthetic inventory** (`synthetic_inventory_v1`, seed=42) — inventory, financial.
- **Synthetic financial** (`synthetic_financial_v1`, seed=42) — financial.

Full detail (checksums, schemas, limitations): `docs/DATA_SOURCES.md`.

## Explainability

SHAP `TreeExplainer` explains the existing RUL `GradientBoostingRegressor` without
retraining. Explanations are precomputed offline to
`reports/explainability/rul_shap_summary.json` and displayed in the dashboard.
Methodology, validation and regeneration: `docs/EXPLAINABILITY.md`.

> SHAP contributions reflect **correlation, not causation**.

## Limitations & Technical Debt

### NASA Datasets
- FD001, FD002 and FD003 are **simulated**; MRO/financial data is **synthetic** — not real airline records.
- FD002 Phase 1 covers data engineering and Phase 2 covers EDA/statistics. FD002 RUL
  and anomaly predictive models were implemented in a later milestone (`fd002_baseline.py`,
  `fd002_candidates.py`, and `fd002_anomaly.py`).
- FD003 anomaly scores are unconfirmed validation candidates; precision/recall is
  not established and no anomaly evaluation was performed on the official test set.

### FD001 Models
- SHAP values are in the **scaled** model-input space, not original sensor units.
- Local SHAP explanations cover 12 representative engines, not all 100.
- Not intended for production or safety-critical decisions.

### FD002 Pipeline
- Publication tests take 2-4 minutes each (full pipeline execution); consider fixture caching for CI.
- Experimental scripts (`src/run_fd002_*.py`) have lint warnings; not imported by core pipeline.

### Infrastructure
- SQLite persistence is implemented for MRO business data (`MRODatabase` and the
  SQLite schema).
- CSV, PNG, and HTML exports are implemented; only optional PDF report export is
  deferred to v2.0. NASA N-CMAPSS, BTS, and OurAirports are also deferred to v2.0.

## Future Roadmap

1. **FD004** — Additional operating conditions and fault modes
2. **NASA N-CMAPSS (DS-02)** — Advanced engine simulation dataset
3. **BTS (DS-03)** — Independent operational-performance data
4. **OurAirports reference data (DS-04; DS-06 in `docs/SRS.md`)** — Optional airport-level analysis
5. **PDF report export** — Optional SRS capability, deferred to v2.0
6. **Model comparison** — FD001 vs FD002 performance benchmarking
7. **Dashboard integration** — FD002 condition-cluster and normalization diagnostics
8. **CI/CD optimization** — Test caching, parallel execution, artifact management
9. **Documentation** — FD002 technical report, API documentation

## Documentation

- **`docs/SRS.md`** — authoritative Software Requirements Specification (**v1.1**)
- **`docs/DEVELOPER_HANDOFF.md`** — authoritative developer handoff (**v1.1**)
- `docs/RECONCILIATION_REPORT.md` — gap analysis of this repo vs SRS v1.1
- `docs/TECHNICAL_REPORT.md` — technical explanation of every implemented component
- `docs/BEGINNERS_GUIDE.md` — beginner-friendly, step-by-step implementation manual
- `docs/DATA_SOURCES.md` — data provenance
- `docs/EDA_FD002.md` — FD002 EDA and statistics (Phase 2) findings
- `docs/EDA_FD003.md`, `docs/MODELING_FD003.md`, and `docs/DIAGNOSTICS_FD003.md` — FD003 analysis and model evidence
- `docs/MODEL_CARD.md` and `docs/DATA_DICTIONARY.md` — model and processed-data references
- `docs/EXPLAINABILITY.md` — SHAP methodology
- `docs/PROFILING_FD001.md` — FD001 profiling

> **Specification authority:** The governing specification is **SRS v1.1** and
> **DEVELOPER_HANDOFF v1.1** in `docs/`. The root `SRS.md` and
> `DEVELOPER_HANDOFF.md` are a **non-authoritative as-built reconstruction (v1.0)**
> kept for traceability. See `docs/RECONCILIATION_REPORT.md` for the current
> compliance status against v1.1 (this build covers the analytics/ML core;
> SQLite persistence and CSV/PNG/HTML exports are implemented. Deferred items
> include NASA N-CMAPSS, BTS, OurAirports, optional PDF export, and the full
> statistical-test suite; see the v2.0 change-control deferrals above).