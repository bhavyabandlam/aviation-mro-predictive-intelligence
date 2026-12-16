# FD002 Exploratory Data Analysis and Statistics

Phase 2 (EDA and statistics) documentation for NASA C-MAPSS FD002,
following the authoritative `docs/SRS.md` (FR-03, FR-04, FR-13, section 13)
and `docs/DEVELOPER_HANDOFF.md` sections 9.1 and Phase 2. All findings below
are computed from the actual FD002 outputs in `reports/eda_fd002/`; no values
are illustrative.

**Terminology note.** The authoritative SRS/handoff define project Phase 2 as
"EDA and statistics". Earlier README text also called FD002 predictive
modelling "FD002 Phase 2"; that dataset-milestone label conflicted with the
project phase numbering and has been corrected in `README.md`. FD002
predictive modelling is a later dataset milestone, not project Phase 2.
No FD002 predictive model has been trained in Phase 2.

## 1. Dataset and source

- Source: NASA C-MAPSS turbofan engine degradation simulation, subset FD002
  (six operating conditions), via `data/raw/fd002/` (`train_FD002.txt`,
  `test_FD002.txt`, `RUL_FD002.txt`).
- Train: 53,759 rows x 26 columns, 260 engines run to failure.
  Test: 33,991 rows x 26 columns, 259 truncated engines.
  Official test RUL labels: 259 (final-cycle values only).
- Columns: `unit_id`, `cycle`, `setting_1..3`, `sensor_01..sensor_21`.
  Sensor physical units are not specified in the available NASA
  documentation; values are reported in recorded units.
- Input SHA-256 (verified immutable, reproduced in the JSON report):
  train `dac6c4db…788f`, test `de7b5bf7…4e02`, RUL `c851dd96…2906b`
  (full hashes in `README.md` and `eda_fd002_report.json`).

### Raw vs normalized vs processed data

- **Primary EDA population: raw sensor values** from the NASA text files.
- **Processed data** (`data/processed/fd002/*.parquet`, Phase 1) contains
  condition-normalized sensors (raw values are overwritten there by
  per-cluster scaled values, see `docs/DATA_DICTIONARY.md` section 7) plus
  105 engineered features. It was **not** used for descriptive EDA.
  Operating-condition clusters in this EDA are derived in memory with the
  existing Phase 1 normalizer purely as a grouping label; raw values are
  never overwritten.
- **Synthetic MRO business data**, where present in this repository, is an
  unrelated business-analytics dataset and was not used here.

## 2. Six operating conditions

FD002 settings (`setting_1..3`, recorded operating settings including
altitude/Mach/throttle-resolver-angle quantities) vary continuously across
six regimes. In the raw train data `setting_1` takes 536 distinct values
(mean 24.0), `setting_2` 105 (mean 0.572) and `setting_3` 2 (mean 94.0);
there are 9,824 distinct joint setting combinations in train (8,469 in
test), so regimes cannot be read off exact combinations. The existing
Phase 1 KMeans(6) normalizer (train-fitted, seed 42) assigns clusters:
train sizes 13,458 / 8,122 / 8,002 / 8,044 / 8,096 / 8,037 and test sizes
8,483 / 5,063 / 5,042 / 5,148 / 5,107 / 5,148. One cluster is roughly
1.7x the others; the remaining five are near-equal. Clusters are an
analytical grouping, not manufacturer-labelled regimes (`operating_conditions.csv`,
`plots/operating_conditions.png`).

## 3. Methodology

Reusable module `src/aviation_mro/analytics/fd002_eda.py` (Checkpoints 1-2),
runner `scripts/run_fd002_eda.py` (seed 42), notebook
`notebooks/02_eda_fd002.ipynb`, tests `tests/test_fd002_eda.py`.
Descriptive statistics, missing/duplicate/constant/outlier analysis,
operating-condition summaries, Pearson/Spearman correlations (pooled,
by cluster, vs training RUL, vs engine life), per-engine degradation
slopes and early/late changes, and assumption-gated hypothesis tests
reusing `src/aviation_mro/analytics/statistics.py` with Holm correction
per sensor-level family. All tests are **exploratory** (no
pre-registered confirmatory hypotheses).

## 4. Descriptive statistics and data quality

No missing cells and no duplicate rows or `(unit_id, cycle)` keys in raw
train or test. No constant sensors in raw train; one near-constant sensor
by the IQR=0 rule: `sensor_19` (2 distinct values, IQR 0, 85.1% of values
at the mode, CV 0.055). `sensor_16` is also effectively binary (2 distinct
values, mean 0.0233). Full per-column statistics (including skew/kurtosis)
are in `descriptive_statistics.csv`; quality counts in
`data_quality_summary.csv`. IQR outlier flags are analytical only (nothing
deleted): `sensor_13` flags 17.9% of train observations, largely because
its IQR is extremely small (q25 2387.90, median 2388.08, q75 2388.17) — see
`outlier_rates.csv` and `plots/outlier_rates.png`. An IQR flag is not a
confirmed engine fault.

## 5. Sensor correlation findings

Near-perfect pooled Pearson pairs (n=53,759) indicate redundant channels:
`sensor_08`/`sensor_18` r=1.000000, `sensor_13`/`sensor_19` r=0.999998,
`sensor_07`/`sensor_12` r=0.999993, `sensor_20`/`sensor_21` r=0.999898
(`sensor_correlations.csv`, `plots/sensor_correlation_heatmap.png`).
These pooled values mix within-engine degradation with between-condition
variation; per-cluster correlations are available via
`eda.correlations_by_cluster`.

Sensor-RUL association (genuine derived training RUL, pooled rows) is
weak throughout: the strongest is `sensor_16` with Pearson r=-0.071,
Spearman rho=-0.078 (n=53,759) (`sensor_rul_correlations.csv`,
`plots/sensor_rul_correlation_ranking.png`). Pooled rows confound
within-engine trends with between-engine life differences, so this is an
exploratory association ranking, not a causal or predictive claim.
One-row-per-engine final-cycle vs total-life associations are in the JSON
report. No row-level test RUL labels were manufactured at any point.

## 6. Engine degradation trends

Per-engine slopes (260 train engines, engines never pooled; 260 valid
slopes for the leading sensors): largest median trend is `sensor_09` at
+0.141 recorded-units/cycle (60.8% of engines positive), followed by
`sensor_04` (+0.087, 71.9% positive) and `sensor_03` (+0.059)
(`degradation_trends.csv`, `early_late_summary.csv`, `trend_comparison.csv`,
`plots/engine_degradation_trajectories.png` with a seed-fixed sample of 8
engines). Trends describe how sensors drift over simulated engine life;
a trend is not proof that the sensor causes, or is caused by, degradation.

## 7. Train/test distribution comparison and hypothesis tests

Normality passed for 0/21 sensors (seeded subsample), so non-parametric
methods dominate. Two-sample KS tests (Holm-corrected): 17 of 21 sensors
are Holm-significant, but the largest effect is small — `sensor_13`
D=0.096, then `sensor_04` D=0.054 and `sensor_11` D=0.054
(`distribution_shift_tests.csv`, `plots/distribution_shift.png`). With
53,759/33,991 rows, significance is easy to obtain; D is the practical
effect size and these shifts are small in magnitude.

Sensor-by-operating-condition tests (ANOVA only where normality and
Levene homogeneity pass on seeded subsamples, otherwise Kruskal-Wallis):
all 21 sensors are Holm-significant across the six clusters, confirming
that operating condition strongly structures sensor values — the reason
Phase 1 applies condition-aware normalization before modelling
(`hypothesis_tests.csv`, `normality_diagnostics.csv`). Engine-life
Mann-Whitney and median-split chi-square results are exploratory and in
the same files.

## 8. Effect sizes and practical significance

Every test family reports an effect size (KS D, Cohen's d, eta-squared,
Cramer's V, correlation coefficients) and sample sizes alongside
p-values. The headline lesson of this EDA is the significance/effect gap:
17/21 sensors are "significant" on train/test shift yet the largest
distributional effect (D=0.096, i.e. at most a 9.6 percentage-point ECDF
gap) is small, and the strongest sensor-RUL association explains under
1% of pooled variance (r=-0.071). Conversely, the by-condition effects
(21/21 Holm-significant) are the practically large structure in FD002.

## 9. Assumptions and limitations

- Exploratory only; Holm correction within families; no causal claims.
- Normality assessed on deterministic subsamples (seed 42, max 5,000);
  very large samples make normality/shift tests reject trivially.
- Clusters are KMeans-derived groupings (k=6 assumed from the FD002
  design, as in Phase 1), not ground-truth regime labels.
- Training RUL is derived and uncapped; test RUL exists only at final
  cycle. Pooled correlations are confounded as noted above.
- Sensor units unspecified; NASA data are simulations — findings do not
  support airworthiness or maintenance decisions.
- IQR flags are not fault labels. Full list: `assumptions_limitations`
  in `eda_fd002_report.json` and section 10 of `EDA_FD002_REPORT.md`.

## 10. Reproducibility

```bash
python scripts/run_fd002_eda.py --input-dir data/raw/fd002 --output-dir reports/eda_fd002 --seed 42
python -m pytest tests/test_fd002_eda.py tests/test_statistical_analysis.py -q
```

Two consecutive runner executions on the actual data produced
byte-identical CSVs and JSON identical excluding `generated_at`
(KMeans centroids are rounded to 8 decimals in JSON to absorb 1e-14
parallel-summation noise). Notebook `notebooks/02_eda_fd002.ipynb`
recomputes the headline results from the same module and verifies input
checksums against the report. Charts: `reports/eda_fd002/plots/*.png`
(8 charts); full tables: `reports/eda_fd002/*.csv`; structured results:
`reports/eda_fd002/eda_fd002_report.json`; narrative report:
`reports/eda_fd002/EDA_FD002_REPORT.md`.
