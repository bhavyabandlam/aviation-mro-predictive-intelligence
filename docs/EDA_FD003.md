# FD003 Ingestion, Assessment, and Exploratory Data Analysis

FD003 Phase 1 evidence for the NASA C-MAPSS simulated engine dataset. Raw
inputs remain unchanged under `data/raw/fd003/`; all generated results are
under `reports/eda_fd003/`. This work covers ingestion, validation, empirical
assessment, and EDA only. It does not train models, engineer features, export
Parquet, evaluate official test RUL, or make maintenance or airworthiness
decisions.

## 1. Provenance and inputs

FD003 was extracted on 2026-12-29 from the existing local copy of the official
NASA PCoE archive. No new download was made. The outer archive SHA-256 is
`c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2`;
the archive and nested `CMAPSSData.zip` passed integrity checks. The included
README describes 100 training engines, 100 test engines, one operating
condition, and two fault modes.

| Input | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| `train_FD003.txt` | 24,720 | 26 | `2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2` |
| `test_FD003.txt` | 16,596 | 26 | `299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790` |
| `RUL_FD003.txt` | 100 | 1 | `df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb` |

The parser treats files as headerless whitespace-delimited text and assigns
`unit_id`, `cycle`, `setting_1..3`, and `sensor_01..21`. Trailing whitespace is
accepted. Source hashes are recomputed and compared against these fingerprints
by the validation runner.

## 2. Ingestion and validation

`src/aviation_mro/ingestion/fd003.py` loads local directory inputs or named
members from a ZIP. `src/aviation_mro/validation/fd003.py` checks the ordered
26-column schema, positive integer engine IDs and cycles, finite numeric
values, missing cells, duplicate `(unit_id, cycle)` keys, strictly increasing
and continuous per-engine cycles, non-negative RUL values, test-engine/RUL
count alignment, and the three SHA-256 values.

Observed validation: **PASS**. Train is 24,720 × 26 with 100 engines; test is
16,596 × 26 with 100 engines; the RUL vector has 100 entries. Train and test
have zero missing cells, duplicate rows, or duplicate engine-cycle keys.
All three input hashes match. Cycle sequences are continuous and increasing
within each engine.

## 3. Cycle and operating-setting assessment

Observed engine lifetimes (`max(cycle) - min(cycle) + 1`):

| Split | Rows | Engines | Lifetime min / median / max (cycles) | Observed cycle min / max |
|---|---:|---:|---:|---:|
| Train | 24,720 | 100 | 145 / 220.5 / 525 | 1 / 525 |
| Test | 16,596 | 100 | 38 / 148 / 475 | 1 / 475 |

The included dataset README identifies one operating condition. Raw settings
are consistent with a nominal single condition but are not exactly constant:
in train, `setting_1` has 160 unique values (range -0.0086 to 0.0086; median
within-engine range 0.01215), and `setting_2` has 14 unique values (range
-0.0006 to 0.0007; median within-engine range 0.001). `setting_3` is constant
at 100.0. Test shows the same pattern: 150 unique `setting_1` values, 13
`setting_2` values, and constant `setting_3`. There are 1,479 exact joint
setting combinations in train and 1,364 in test; the most frequent exact
combination accounts for only 0.275% and 0.265% of rows, respectively.
These small setting variations are reported as jitter/variation; the EDA
assigns no regime labels or inferred regime count.

**Phase 2 preprocessing recommendation:** do not apply FD002's six-cluster
normalization to FD003 based on dataset naming or setting jitter. Compare no
scaling with global scaling fitted on training data only. Consider
condition-aware normalization only if later analysis demonstrates a
reproducible, separated regime structure.

## 4. Constant and informative sensors

Classification is computed independently on raw train and test values.
“Constant” means one distinct value (or standard deviation at/below `1e-12`);
“near-constant” here means nonconstant with IQR exactly zero. This descriptive
rule does not automatically remove any sensor.

- Constant in both splits: `sensor_01`, `sensor_05`, `sensor_16`,
  `sensor_18`, `sensor_19`.
- Nonconstant, zero-IQR in both splits: `sensor_10` (four unique train values,
  standard deviation 0.003485, range 1.29–1.32).
- The other 15 sensor channels vary in both splits.

This is measured directly from FD003 and is not copied from the FD001 drop
list. Any Phase 2 sensor selection should be based on train-fitted evidence
and recorded separately from raw input.

## 5. Train/test distribution comparison

Two-sample Kolmogorov–Smirnov tests compare pooled raw train and test values
for each sensor. Holm adjustment is applied across the 21 sensor tests; the KS
statistic `D` is reported as the descriptive effect size. **16/21** adjusted
p-values are below 0.05. The largest difference is `sensor_09` (`D=0.191`),
followed by `sensor_14` (`D=0.177`) and `sensor_11` (`D=0.169`). The median
`D` is 0.088. These are distributional differences, not evidence of a cause
or model performance; large row counts and within-engine dependence limit
interpretation of p-values.

## 6. Training-only degradation trends and fault-mode exploration

Per-engine linear sensor slopes over the final 20% of each trajectory and
first/last 20%-of-life mean changes use the 100 training engines only. No
test RUL values are used, and no test cycle-level RUL targets are created.
The strongest median late-life slopes are `sensor_09` (+0.673 recorded
units/cycle; 82% positive), `sensor_14` (+0.498; 77% positive),
`sensor_04` (+0.350; 100% positive), and `sensor_03` (+0.220; 100% positive).
Median early-to-late changes are +41.97 for `sensor_09`, +32.82 for
`sensor_14`, +18.29 for `sensor_04`, and +11.72 for `sensor_03`.

As an exploratory check for divergent trajectories, per-engine late-life
slopes on varying train sensors were standardized and grouped with KMeans.
The best silhouette among candidate cluster counts 2–5 was 0.402 for four
groups of 45, 14, 11, and 30 engines. Group median late-life slopes vary most
for `sensor_09` (range +0.101 to +2.120) and `sensor_14` (range -0.034 to
+1.605 recorded units/cycle). This is evidence of heterogeneous training
trajectories worth investigating, not a validated assignment to the two
fault modes described in the README:
the source supplies no per-engine fault-mode labels, the clustering is
exploratory, and no independent validation or confirmatory test was performed.

## 7. Assumptions and limitations

- C-MAPSS is simulated run-to-failure data, not physical engine telemetry.
- The included README does not specify sensor physical units or label each
  engine with a fault mode.
- Exact setting combinations and KMeans groups are analytical diagnostics,
  not manufacturer-labelled regimes or fault annotations.
- Train/test KS comparisons are descriptive; engine observations are
  repeated, and p-values must be read alongside `D`.
- Degradation slopes and early/late changes are associations, not causal
  findings. None of these analyses supports an airworthiness decision.
- Test RUL is used only for input-count validation and is excluded from
  degradation and fault-grouping analyses.

## 8. Reproducibility and outputs

```powershell
python scripts/run_fd003_validation.py
python scripts/run_fd003_assessment.py
python scripts/run_fd003_eda.py
```

Generated files are stored in `reports/eda_fd003/`: source validation and
assessment JSON; `eda_fd003_report.json`; CSV summaries for dataset sizes,
settings, sensor characteristics, train/test shifts, degradation trends,
per-engine slopes, and exploratory groups; and PNG plots under `plots/`.
These are descriptive outputs only; no model artifacts or processed data are
created.
