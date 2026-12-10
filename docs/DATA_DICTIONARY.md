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
