# FD003 Phase 3 Diagnostics and Explainability

## Scope and guardrails

This phase adds post-hoc diagnostics for the frozen Phase 2 FD003 models. It
does not retrain or overwrite either Phase 2 artifact, repeat model selection,
or run an official test evaluation. The official-test analysis below reads only
the existing `reports/fd003_rul_official_test_per_engine.csv`; it does not load
`test_FD003.txt` or `RUL_FD003.txt`.

The anomaly baseline uses the frozen seed-42, engine-disjoint 80/20 split,
5% contamination assumption, and first `ceil(20%)` cycles of each of the 80 fit
engines (4,036 rows). A separate sensor-only IsolationForest was fit using that
same fit subset and kept in memory; no Phase 2 model was replaced. Its input
uses the already-fitted, early-training-only robust scaler and excludes
`engine_age`.

## Anomaly candidate lifecycle breakdown

The frozen model's replay reproduced all 1,132 persisted validation candidate
keys across 20 held-out training engines (4,708 rows). The rates below are
descriptive candidate rates, not false-positive rates: FD003 has no anomaly
ground-truth labels. In particular, an early-life candidate rate near the 5%
contamination assumption does not measure a confirmed FPR.

| Variant | Early 0–20% | Mid >20–60% | Late >60–100% | Total candidates |
|---|---:|---:|---:|---:|
| With `engine_age` (frozen Phase 2 model) | 34/949 (3.58%) | 65/1,875 (3.47%) | 1,033/1,884 (54.83%) | 1,132/4,708 (24.04%) |
| Sensor-only ablation | 38/949 (4.00%) | 46/1,875 (2.45%) | 682/1,884 (36.20%) | 766/4,708 (16.27%) |

Early and mid-life rates are below the 5% fit contamination assumption in both
variants; the candidate rate increases substantially in late life. This is
consistent with a lifecycle-related score response, but without labels it
cannot establish detection quality. The sensor-only variant reduces late-life
and overall candidate rates on this same validation split. It is a useful
candidate for a future labelled or otherwise validated comparison, not enough
evidence to declare it superior or to infer missed/true failures.

The leading descriptive sensor contexts (top-3 robust-scaled deviation
feature-slot occurrences across flagged rows relative to the early-fit
mean — not deduplicated by row, so multiple derived features of the same
sensor can each count once within a single row) were:

| Rank | With `engine_age` | Sensor-only |
|---:|---|---|
| 1 | `sensor_12` (1,004) | `sensor_12` (1,025) |
| 2 | `sensor_07` (348) | `sensor_07` (588) |
| 3 | `sensor_04` (235) | `sensor_09` (142) |
| 4 | `sensor_09` (228) | `sensor_08` (120) |
| 5 | `sensor_11` (187) | `sensor_13` (112) |

These are descriptive deviation contexts, not model feature importance or
causal sensor attribution. Flat `sensor_16` is absent because Phase 2's
training-fitted preprocessor drops it.

## RUL cross-validation error slices

The selected Phase 2 pipeline remains RandomForest, no scaling, with
`sensor_10` dropped. The saved per-engine CV file provides one aggregate
per-engine error record per engine (100 engines). Across those records, mean
engine RMSE was 14.426 cycles, mean engine MAE was 10.229, and mean bias
(`prediction - truth`) was +0.912 cycles (58 engines overpredicted; 42
underpredicted).

The persisted CV file does not contain per-cycle out-of-fold predictions or
residuals. Therefore it cannot support truthful CV error-by-true-RUL bands.
No CV models were refit to create those values. The training RUL row exposure
below is provided as context only; it is not an error breakdown.

| Capped training RUL band | Rows | Engines represented |
|---|---:|---:|
| `<=30` | 3,100 | 100 |
| `31–75` | 4,500 | 100 |
| `76–124` | 5,000 | 100 |
| `>=125` | 12,120 | 100 |

### Exploratory Phase 1 engine groups

These late-life slope groupings are exploratory only (sizes 45, 14, 11, and
30; silhouette 0.4017); they are not validated fault-mode labels.

| Exploratory group | Engines | Mean engine RMSE | Mean bias | Under / overpredicted |
|---:|---:|---:|---:|---:|
| 0 | 45 | 17.008 | +0.771 | 18 / 27 |
| 1 | 14 | 18.262 | +9.878 | 1 / 13 |
| 2 | 11 | 8.675 | +1.306 | 4 / 7 |
| 3 | 30 | 10.870 | −3.206 | 19 / 11 |

Group 1 has the highest average engine RMSE and clear overprediction bias in
this CV summary; group 3 trends toward underprediction. These observations
describe associations with exploratory groups, not distinct failure modes.

### Engine-lifetime quartiles and largest CV errors

| Lifetime quartile | Engines | Mean lifetime (cycles) | Mean engine RMSE | Mean bias | Under / overpredicted |
|---|---:|---:|---:|---:|---:|
| Q1 shortest | 25 | 169.08 | 15.295 | +8.828 | 3 / 22 |
| Q2 | 25 | 201.40 | 14.584 | +4.024 | 9 / 16 |
| Q3 | 25 | 246.52 | 16.163 | −4.707 | 12 / 13 |
| Q4 longest | 25 | 371.80 | 11.660 | −4.499 | 18 / 7 |

The shorter-lifetime quartiles tend toward overprediction and the longer
quartiles toward underprediction, though the Q3 mean RMSE is the highest.
Largest engine-level CV RMSEs were engines 4 (37.567; bias −29.301), 8
(35.161; −26.254), 6 (33.295; −25.302), and 67 (30.071; −20.928); all four
belong to Q3 and exploratory group 0. Engine 80 (28.157; bias +22.425) is a
short-lifetime overprediction example.

## Official test error breakdown (post-hoc only)

This section summarizes only the already-saved 100-row final-cycle report. It
was not used for tuning, ablation choice, or model selection. Bias is
`prediction - true RUL`.

| Official true RUL band | Engines | MAE | RMSE | Mean bias | Under / overpredicted |
|---|---:|---:|---:|---:|---:|
| `<=30` | 20 | 6.012 | 9.927 | +4.798 | 5 / 15 |
| `31–75` | 29 | 15.775 | 20.951 | +12.842 | 8 / 21 |
| `76–125` | 36 | 13.510 | 17.657 | +0.621 | 17 / 19 |
| `>125` | 15 | 21.080 | 24.524 | −21.080 | 15 / 0 |

All 15 engines with true RUL above the 125-cycle training cap were
underpredicted. The training cap is a modelling choice and compresses the
learned target in this region; it is a relevant limitation, though it does not
by itself explain every individual error.

The largest absolute error is engine 83: final observed cycle 168, official
RUL 145, prediction 88.957, residual −56.043 cycles. Its true RUL is above the
training cap, while its observed trajectory length is not in the shortest
quartile (the four final-cycle quartile means are 75.48, 125.28, 176.40, and
286.68). The next largest is engine 93: final cycle 158, true RUL 67,
prediction 114.423, residual +47.423; this shows substantial overprediction
also occurs below the cap. Engine 58 (true RUL 40, residual +39.781) is another
nearer-failure overprediction. Thus errors are not confined to capped high-RUL
engines.

## Frozen-model feature explainability

The Phase 2 RandomForest was loaded read-only. Native impurity importance,
permutation importance, and SHAP TreeExplainer attributions were calculated
from a deterministic sample of 2,500 rows from the training Parquet;
TreeExplainer used 512 sampled training rows. SHAP 0.54.1 was already available
in the environment. The available persisted CV artifact has engine-level
errors only, not OOF feature rows; consequently, permutation and SHAP values
here are explicitly **in-sample descriptive**, not held-out importance.

The top global attributions were:

| Feature | Native impurity importance | In-sample permutation RMSE increase | Mean absolute SHAP |
|---|---:|---:|---:|
| `sensor_11_rollmean5` | 0.7391 | 25.465 | 22.055 |
| `sensor_09_rollmean5` | 0.1332 | 10.770 | 8.133 |
| `engine_age` | 0.0532 | 7.141 | 5.383 |
| `sensor_14_rollmean5` | 0.0173 | 1.912 | 1.874 |
| `sensor_06_rollmean5` | 0.0128 | 2.810 | 1.811 |
| `sensor_04_rollmean5` | 0.0113 | 1.038 | 1.169 |
| `sensor_07_rollmean5` | 0.0059 | 0.749 | 0.643 |
| `sensor_12_rollmean5` | 0.0041 | 0.419 | 0.454 |

`sensor_11` and `sensor_09` trailing means dominate the RUL model's feature
attributions. `engine_age` also contributes. The anomaly candidate context
instead emphasizes `sensor_12` and `sensor_07`; these are different analyses
with different objectives. Importance and SHAP quantify model reliance or
association, not causal degradation mechanisms. In particular, the lower RUL
attribution for `sensor_12` does not contradict its prominence as an anomaly
candidate context.

## Limitations and next steps

- FD003 is simulated benchmark data; these results are not fleet validation,
  maintenance advice, or airworthiness determinations.
- No confirmed fault/anomaly labels are available, so anomaly rates cannot be
  called FPR, precision, or recall.
- Exploratory slope groups are not validated fault classes.
- Per-engine CV aggregates do not provide CV true-RUL-band residual slices;
  no retraining was performed to synthesize them.
- Feature importance and SHAP are in-sample, correlational summaries; they do
  not establish causal drivers or held-out generalization.
- The high-RUL test bias beyond the 125-cycle target cap merits a future
  pre-registered modeling investigation using training/CV evidence only.
- Compare age-inclusive and sensor-only anomaly variants in a future
  label-informed or independently validated study before preferring one.
