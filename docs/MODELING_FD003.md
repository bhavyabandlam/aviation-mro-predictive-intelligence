# FD003 Phase 2 — preprocessing and baseline modeling

This report records the FD003 preprocessing, grouped-CV RUL comparison, one
official final-cycle evaluation, and unsupervised anomaly baseline. It extends
the read-only Phase 1 evidence in [EDA_FD003.md](./EDA_FD003.md); it does not
revise the exploratory groups into fault-mode labels.

## Inputs and reproducibility

The source tables are the locally provisioned FD003 subset of the official
NASA C-MAPSS archive. Phase 1 validation and the Parquet runner verified:

| Input | Shape / count | SHA-256 |
|---|---:|---|
| Train | 24,720 rows, 100 engines | `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` |
| Test | 16,596 rows, 100 engines | `299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790` |
| Official test RUL | 100 labels | `df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb` |

## Preprocessing and exported features

The feature pipeline uses `engine_age` plus lag-1, first difference, trailing
5-cycle mean, trailing 5-cycle standard deviation, and trailing 5-cycle slope
for each selected sensor. Windows are engine-local and use current/past
observations only. Leading lag/difference/slope/standard-deviation NaNs are
median-imputed by a transformer fitted on the applicable training partition.
There are no non-finite numeric cells in the published train, test, or
final-cycle target Parquet files.

The train-fitted constant filter removed `sensor_01`, `sensor_05`,
`sensor_16`, `sensor_18`, and `sensor_19`; the other 16 sensors were retained
in the export. The processed train table is **24,720 × 85**, test is
**16,596 × 83**, and final-cycle target table is **100 × 3**. Test rows contain
no manufactured row-level RUL. The Parquet export is unscaled; the CV
preprocessors independently fit filtering, imputation, and optional scaling
inside each training fold.

The RUL target is `max_cycle(unit) - cycle`, clipped at **125 cycles** for
training. This matches the FD002 modeling convention and is a modeling cap,
not uncapped ground truth. The scaler ablation compares no scaling against
train-fitted median/IQR scaling. The safe robust scaler replaces zero or
invalid IQR with scale 1, so `sensor_10`'s zero-IQR values cannot cause
division by zero or non-finite model inputs. Each CV fold selects constant
sensors using only its training engines; the `sensor_10` retain/drop choice is
compared without using official test data or RUL labels.

## RUL grouped cross-validation

Selection used seeded **5-fold `GroupKFold`** (`seed=42`, groups=`unit_id`).
Each fold kept all rows from an engine together. The compared models were
DummyMean, DummyMedian, LinearRegression, Ridge, RandomForest,
GradientBoosting, and HistGradientBoosting. Variant/model selection used mean
fold row-level RMSE on the capped training target. Values below are mean
across folds; `±` is the sample standard deviation across the five fold
metrics.

| Model | Best variant | CV RMSE | CV MAE | CV R² |
|---|---|---:|---:|---:|
| RandomForest | No scaling; drop `sensor_10` | 15.348 ± 1.952 | 9.684 | 0.854 |
| HistGradientBoosting | Robust; drop `sensor_10` | 16.108 ± 1.594 | 12.547 | 0.840 |
| LinearRegression | Robust; keep `sensor_10` | 18.709 ± 0.727 | 14.353 | 0.787 |
| Ridge | Robust; keep `sensor_10` | 18.927 ± 0.828 | 14.850 | 0.782 |
| GradientBoosting | No scaling; drop `sensor_10` | 19.904 ± 0.700 | 16.977 | 0.759 |
| DummyMean | No scaling; drop `sensor_10` | 40.761 ± 0.828 | 35.573 | -0.009 |
| DummyMedian | No scaling; drop `sensor_10` | 50.617 ± 4.419 | 32.408 | -0.558 |

The selected configuration was **RandomForest, no scaling, drop
`sensor_10`**. With this model and variant, keeping `sensor_10` changed mean
CV RMSE from 15.348 to 15.354 without scaling, and from 15.427 to 15.430 with
robust scaling; the observed differences are small. Selected-configuration
per-engine CV RMSE was mean **14.426**, median **12.459**, maximum **37.567**
over 100 validation engines. The candidate family uses bounded CPU
parameters; the exact model parameters and all fold results are in the
FD003-specific JSON/CSV reports.

The FD002 code does not report the NASA asymmetric score, so this comparison
does not claim it. The final holdout consists of the separate official FD003
test trajectories and is not used for model, sensor, or scaling selection.

## Official test — final observed cycle only

After CV selection and freezing the selected pipeline, one prediction was
made for each of the 100 test engines at its final observed cycle and compared
with its supplied official RUL label. Those labels remain uncapped; predictions
are on the capped-training target scale.

| Metric | Selected RandomForest | DummyMean baseline |
|---|---:|---:|
| MAE | 13.803 | 38.003 |
| RMSE | 18.694 | 45.070 |
| R² | 0.7961 | -0.1854 |

Selected-model bias was **+1.745 cycles**, median absolute error **8.472**,
and maximum absolute error **56.043**. The evaluation report stores per-engine
predictions/errors and the test/RUL fingerprints. A report-exists guard
refuses a second official test evaluation into the same reports directory.

## Unsupervised anomaly baseline

IsolationForest was fitted on 80 engine-disjoint training engines, using only
the first `ceil(20%)` of each engine's observed cycles (at least one cycle),
with seed 42 and the documented 0.05 contamination assumption. This is an
explicit **healthy early-life assumption**, not an FD002 behavior or a
confirmed health label. Validation scored the full trajectories of the other
20 training engines. Neither the official test file nor official RUL labels
were loaded.

The early-life fit contained **4,036 rows**; validation contained **4,708
rows**. The train-fitted constant filter dropped the same five constant
channels listed above, including flat `sensor_16`; `sensor_10` remained in the
feature set and was handled by the safe scaler. In the current run the
decision-score threshold was **0.0**, with **1,132 / 4,708 (24.04%)**
validation observations flagged as anomaly candidates. This validation rate
is notably above the 5% training contamination assumption; it is a descriptive
rate, not a precision/recall result or a confirmed-failure rate. The same
threshold flagged **202 / 4,036 (5.00%)** training early-life observations.
The difference indicates the threshold does not transfer to validation at the
assumed rate; it merits follow-up as a distribution/score-shift diagnostic.

Among flagged validation observations, top robust-scaled feature context
counts included `engine_age` (846), `sensor_12_rollmean5` (603), and
`sensor_12_lag1` (397). Top sensor context counts were `sensor_12` (1,004),
`sensor_07` (348), `sensor_04` (232), `sensor_09` (228), and `sensor_11`
(186). These are descriptive context counts, not model feature importance or
causal contributions.

FD002's existing anomaly card most often lists `sensor_16` and `sensor_10`
context features; FD003 drops flat `sensor_16` and its highest context counts
are led by `sensor_12`. This comparison is qualitative only: FD002 trains on
all cycles from its training-engine split and ranks raw-sensor z-score
context, whereas this FD003 baseline uses the declared early-life window and
robust-scaled engineered features.

## Limitations and outputs

- C-MAPSS is simulated data, not physical engine telemetry; no output supports
  maintenance instructions or airworthiness decisions.
- FD003 provides no validated per-engine fault-mode labels. Phase 1 slope
  clusters remain exploratory and are not model targets.
- The anomaly healthy-window and contamination choices are baseline
  assumptions; there are no official anomaly labels and no precision/recall
  claims.
- Feature context is associative/descriptive, not causal attribution.
- SHAP/explainability and dashboard/registry integration are outside this
  phase.

Reproduction entry points:

```powershell
python scripts/run_fd003_parquet.py
python scripts/run_fd003_rul.py
python scripts/run_fd003_anomaly.py
```

FD003-specific model cards, comparisons, and per-engine reports are written
under `reports/`; model binaries are distinct FD003 artifacts under `models/`.
Processed Parquet is written under `data/processed/fd003/`.
