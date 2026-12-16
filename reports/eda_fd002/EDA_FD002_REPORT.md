# FD002 Exploratory Data Analysis Report

Generated: 2026-12-13T06:16:22.211090+00:00 | Schema: `fd002-eda-v1` | Seed: 42

## 1. Executive summary

Exploratory (not confirmatory) analysis of raw NASA C-MAPSS FD002 data. All hypothesis tests are exploratory, Holm-corrected within each sensor-level family, and reported with effect sizes. Correlations and trends are associations in simulated data — not causal relationships and not airworthiness conclusions.

- Strongest sensor-RUL association (pooled training rows): sensor_16 with Pearson r=-0.07135, Spearman rho=-0.07784 (n=53759); association only, not causation.
- Strongest sensor-sensor pair: sensor_08 / sensor_18 with Pearson r=1 (n=53759).
- 17 of 21 sensors show Holm-significant train/test KS shift; largest effect is sensor_13 with D=0.09573 (judge practical importance by D, not the p-value alone).
- Highest IQR outlier rate (train): sensor_13 at 17.93% of observations flagged (flags only; no rows removed).
- Constant sensors in raw train data: 0; near-constant (IQR=0): 1 of 21 sensors.
- Largest median per-engine trend: sensor_09 with median slope 0.1408 recorded-units/cycle across 260 engines (descriptive trend, not proof of cause).

## 2. Dataset overview

- Train: 53759 rows x 26 columns, 260 engines.
- Test: 33991 rows x 26 columns, 259 engines.
- Official test RUL labels: 259 (used for count validation only; no row-level test RUL was manufactured).
- Primary population: **raw** NASA simulated sensor values. Processed-Parquet **condition-normalized** sensors were not used for descriptive analysis; operating-condition clusters are derived in memory for grouping only. Synthetic MRO business data is unrelated and was not used.
- Sensor physical units are unspecified in the available NASA documentation; values are in recorded units.

## 3. Data-quality findings

- Train missing cells: 0; duplicate rows: 0; duplicate (unit_id, cycle): 0.
- Test missing cells: 0; duplicate rows: 0; duplicate (unit_id, cycle): 0.
- Constant / near-constant sensor classification is in `constant_sensors_train` (JSON) and the report tables; IQR outlier flag rates are in `outliers_train` (flags only — nothing deleted). See the outlier and shift charts below.

## 4. Operating-condition analysis

- Cluster grouping available: True.
- Method: KMeans(n_clusters=6, random_state=seed) on train setting_1..3 (existing Phase 1 fd002_normalization), applied without refit
- Train cluster sizes: {'0': 13458, '1': 8122, '2': 8002, '3': 8044, '4': 8096, '5': 8037}
- Test cluster sizes: {'0': 8483, '1': 5063, '2': 5042, '3': 5148, '4': 5107, '5': 5148}
- Per-setting distributions and joint combinations: `operating_conditions.csv`.

## 5. Sensor statistics

Per-column descriptive statistics (count, missing, unique, min/max, mean, std, median, quartiles, IQR, skew, kurtosis) for train and test are in `descriptive_statistics.csv` (`split` column). Key extremes are reflected in the findings above and the distribution charts.

## 6. Correlation findings

Sensor-sensor Pearson/Spearman pairs are in `sensor_correlations.csv` (with `method` column; strong pairs are also in the JSON report). Sensor-RUL correlations use genuine training RUL only (`sensor_rul_correlations.csv`); pooled rows mix within-engine and between-engine variation. Sensor-engine-life correlations (final-cycle vs total life, one row per engine) are in the JSON report.

## 7. Engine degradation analysis

Per-engine slopes (engines never pooled) are summarised in `degradation_trends.csv`; early-vs-late-life changes and train-vs-test slope comparisons are in the JSON report and `early_late_summary.csv` / `trend_comparison.csv`. Trajectory chart uses a deterministic seed-fixed sample of engines.

## 8. Train/test distribution comparison

KS tests per sensor are in `distribution_shift_tests.csv` with Holm-adjusted p-values and D effect sizes. Judge practical shift by D: with ~54k/34k rows, p-values alone overstate importance.

## 9. Hypothesis-test results

- Normality diagnostics (seeded subsample): `normality_diagnostics.csv`.
- Sensor-by-operating-condition tests: one-way ANOVA only when normality and Levene homogeneity pass for all groups, otherwise Kruskal-Wallis (`hypothesis_tests.csv`).
- Engine-life group Mann-Whitney tests and the categorical chi-square test are in `hypothesis_tests.csv` / the JSON report. All are exploratory.

## 10. Statistical assumptions and limitations

- Primary population is raw NASA C-MAPSS FD002 sensor values; processed-Parquet condition-normalized sensors were not used for descriptive analysis.
- Operating-condition clusters are derived in memory (KMeans k=6 on train settings, seed 42, via the existing Phase 1 normalizer); they are an analytical grouping, not manufacturer-labelled regimes.
- Sensor physical units are not specified in the available NASA documentation; values are reported in recorded units.
- Training RUL is the derived uncapped max_cycle - cycle target. No row-level test RUL labels were manufactured; official test RUL was used only to validate engine counts.
- All hypothesis tests are exploratory (no pre-registered confirmatory hypotheses). Holm correction is applied within each sensor-level test family.
- With ~54k training rows, normality and shift tests can reject for trivial effects; effect sizes (KS D, Cohen's d, eta-squared, Cramer's V, correlations) must be read alongside p-values. Statistical significance is not practical importance.
- Correlations and degradation trends are associations over simulated data; they do not establish causation or airworthiness conclusions.
- IQR outliers are analytical flags only; no rows were deleted or altered.
- Synthetic MRO business data (if any) is unrelated to this NASA simulated dataset and was not used.

## 11. Key findings (numerical evidence)

1. Strongest sensor-RUL association (pooled training rows): sensor_16 with Pearson r=-0.07135, Spearman rho=-0.07784 (n=53759); association only, not causation.
2. Strongest sensor-sensor pair: sensor_08 / sensor_18 with Pearson r=1 (n=53759).
3. 17 of 21 sensors show Holm-significant train/test KS shift; largest effect is sensor_13 with D=0.09573 (judge practical importance by D, not the p-value alone).
4. Highest IQR outlier rate (train): sensor_13 at 17.93% of observations flagged (flags only; no rows removed).
5. Constant sensors in raw train data: 0; near-constant (IQR=0): 1 of 21 sensors.
6. Largest median per-engine trend: sensor_09 with median slope 0.1408 recorded-units/cycle across 260 engines (descriptive trend, not proof of cause).

## 12. Charts

- `plots/distribution_shift.png`
- `plots/engine_degradation_trajectories.png`
- `plots/operating_conditions.png`
- `plots/outlier_rates.png`
- `plots/sensor_correlation_heatmap.png`
- `plots/sensor_distributions.png`
- `plots/sensor_rul_correlation_ranking.png`
- `plots/train_test_sensor_boxplots.png`

## 13. Reproduction instructions

```bash
python scripts/run_fd002_eda.py --input-dir data/raw/fd002 --output-dir reports/eda_fd002 --seed 42
```

Analytical outputs are deterministic for a fixed seed and inputs; only the `generated_at` timestamp varies between runs. Input SHA-256 checksums are in the JSON report (`inputs`).
