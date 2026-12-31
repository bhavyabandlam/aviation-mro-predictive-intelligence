# Data Dictionary — FD002 Processed Dataset

## 1. Overview

Processed FD002 data is stored under `data/processed/fd002/`.

- Train: 53,759 rows × 133 columns
- Test: 33,991 rows × 132 columns
- Official test targets: 259 rows × 3 columns

## 2. Original 26 columns

| Column | Type | Definition |
|---|---|---|
| unit_id | int64 | Engine identifier |
| cycle | int64 | Operating cycle (positive integer) |
| setting_1 | float64 | Operational setting 1 |
| setting_2 | float64 | Operational setting 2 |
| setting_3 | float64 | Operational setting 3 |
| sensor_01..sensor_21 | mixed | 21 sensor channels (sensor_17, sensor_18 are int64; others float64) |

Physical units are not specified in NASA documentation available here.

## 3. op_cluster

Integer 0–5 representing one of six operating regimes derived by KMeans (k=6, random_state=42, n_init=10) fitted on training `setting_1`, `setting_2`, `setting_3`. Test rows are assigned using the trained clusterer (no refit).

## 4. RUL target

- Training: `rul = max_cycle_for_unit - cycle` (uncapped).
- Test: official labels aligned to final observed cycle only; one row per engine in `test_rul_targets.parquet` (columns: unit_id, cycle, rul).

## 5. Engineered features (105)

For each sensor `sensor_XX`:
- `sensor_XX_lag1`: previous cycle value (NaN at first cycle).
- `sensor_XX_diff1`: current − lag1 (NaN at first cycle).
- `sensor_XX_rollmean5`: trailing 5-cycle mean (min_periods=1).
- `sensor_XX_rollstd5`: trailing 5-cycle std (min_periods=1; NaN for first cycle).
- `sensor_XX_slope5`: linear slope over up to 5 cycles (min_periods=2; NaN for first cycle).

All features are computed per engine, ordered by cycle, using only current and previous cycles.

## 6. Early-cycle NaNs

First-cycle lag/diff/std/slope are NaN because no prior history exists. These are preserved intentionally and not imputed.

## 7. Raw vs processed sensors

Raw sensor values are overwritten in processed Parquet by condition-normalized values (per-cluster StandardScaler). Original raw files remain unchanged under `data/raw/fd002/`.

## 8. Train vs test schema

- Train has `rul`; test does not.
- Test targets stored separately.
- Both share 26 raw columns + op_cluster + 105 features.

## 9. Validation rules

- No missing values in raw numeric columns.
- Positive unit_id and cycle.
- No duplicate (unit_id, cycle).
- No non-finite values.
- Continuous cycles per engine.

## 10. Paths and provenance

- Raw: `data/raw/fd002/`
- Processed: `data/processed/fd002/`
- Normalization artifact: `models/fd002_condnorm_v1.pkl`
- Metadata: `data/processed/fd002/metadata.json` (checksums, row counts, schema version)
- Source: NASA C-MAPSS DS-08 (see `docs/DATA_SOURCES.md`, `config/data_sources.yaml`)

## 11. Documentation gaps

- Sensor physical units not specified by NASA in available documentation.
- RUL capping strategy not documented (currently uncapped).
- Scaling parameters stored in pickle; format may change in future.

## 12. FD003 Dataset and Processed Features

FD003 is the simulated NASA C-MAPSS benchmark with one operating condition and
two fault modes. Its raw schema has 26 columns: `unit_id`, `cycle`, three
operating settings, and `sensor_01` through `sensor_21`. The source report
records 24,720 training rows and 16,596 test rows, with 100 engines in each
split.

### Versioned processed layout

- Root: `data/processed/fd003/`
- `CURRENT` contains the active run identifier and points to
  `versions/<run_id>/`.
- Each version contains `train_processed.parquet`, `test_processed.parquet`,
  `test_rul_targets.parquet`, `metadata.json`, `feature_manifest.json`, and
  `preprocessor.joblib`.
- The current metadata identifies 24,720 train rows, 16,596 test rows, and
  100 test RUL targets. Processed train/test schemas contain 85/83 columns,
  respectively; the target file has 100 rows and 3 columns. This exported
  feature preprocessor uses no scaling; its imputer is fitted on all FD003
  training engines.

### Feature and sensor handling

- Five constant sensors are dropped: `sensor_01`, `sensor_05`, `sensor_16`,
  `sensor_18`, and `sensor_19`.
- `sensor_10` has zero IQR (near-constant) and is dropped in the selected RUL
  model; it is not one of the five exactly constant channels.
- The engineered temporal features are per-engine trailing-history features:
  `lag1`, `diff1`, rolling mean, rolling standard deviation, and slope over
  the trailing five cycles.
- Four late-life slope groups have silhouette **0.4017** (about **0.402**);
  these are exploratory/descriptive groupings, not validated fault-mode
  labels.

### FD003 anomaly sensor-context counts

Both reports use top-3 robust-scaled deviation feature-slot occurrences across
flagged rows, not deduplicated sensor counts per row. Their input imputation
scopes differ:

- Phase 2's `reports/model_card_fd003_anomaly.json` reports `sensor_04` **232**
  and `sensor_11` **186** from raw engineered validation features transformed
  by the model preprocessor fitted on the early-life fit rows.
- Phase 3's `reports/fd003_diagnostics/fd003_diagnostics.json` and
  `docs/DIAGNOSTICS_FD003.md` report **235** and **187**, respectively, from
  versioned Parquet features whose export imputer was fitted on all training
  engines (`metadata.json`); the diagnostic then applies the frozen anomaly
  model's robust scaling.

These source-specific counts are descriptive candidate context, not feature
importance, causal attribution, or confirmed fault labels. Do not combine or
substitute one report's figures for the other.
