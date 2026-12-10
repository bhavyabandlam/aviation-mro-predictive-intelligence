# Exploratory Data Analysis Report — NASA C-MAPSS FD001

Generated: 2026-11-21 22:36:25

## 1. Data Overview

- **Train set**: 20631 rows × 26 columns
- **Test set**: 13096 rows × 26 columns
- **RUL truth**: 10 entries

## 2. Schema Validation

- Columns: 26 (unit_id, cycle, 3 op_settings, 21 sensors) — PASS
- Train engines: 100 — PASS
- Test engines: 100 — PASS
- RUL entries: 100 — PASS
- Missing values: 0 — PASS
- Duplicate rows: 0 — PASS

## 3. Constant / Near-Constant Columns

**Constant (zero variance)**: op_setting_3, sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19

**Near-constant (std < 1e-10)**: None

**Informative sensors**: sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21

## 4. Distribution Analysis

### Normality Tests (Shapiro-Wilk, α=0.05)

| Sensor | Train | Test |
|--------|-------|------|
| sensor_2 | ✗ | ✗ |
| sensor_3 | ✗ | ✓ |
| sensor_4 | ✗ | ✗ |
| sensor_6 | ✗ | ✗ |
| sensor_7 | ✗ | ✗ |
| sensor_8 | ✗ | ✗ |
| sensor_9 | ✗ | ✗ |
| sensor_11 | ✗ | ✗ |
| sensor_12 | ✗ | ✗ |
| sensor_13 | ✗ | ✗ |
| sensor_14 | ✗ | ✗ |
| sensor_15 | ✗ | ✗ |
| sensor_17 | ✗ | ✗ |
| sensor_20 | ✗ | ✗ |
| sensor_21 | ✗ | ✗ |

### Train vs Test Distribution Shift (KS test, α=0.05)

| Sensor | Same Distribution | p-value |
|--------|-------------------|---------|
| sensor_2 | ✗ | 0.0000 |
| sensor_3 | ✗ | 0.0000 |
| sensor_4 | ✗ | 0.0000 |
| sensor_6 | ✓ | 0.3662 |
| sensor_7 | ✗ | 0.0000 |
| sensor_8 | ✗ | 0.0000 |
| sensor_9 | ✗ | 0.0000 |
| sensor_11 | ✗ | 0.0000 |
| sensor_12 | ✗ | 0.0000 |
| sensor_13 | ✗ | 0.0000 |
| sensor_14 | ✗ | 0.0000 |
| sensor_15 | ✗ | 0.0000 |
| sensor_17 | ✗ | 0.0000 |
| sensor_20 | ✗ | 0.0000 |
| sensor_21 | ✗ | 0.0000 |

## 5. Effect Sizes and Uncertainty

### Sensor Degradation Trend Comparison (Train vs Test)

| Sensor | Train Slope | Test Slope | Cohen's d | Effect Size | p-value | Significant |
|--------|-------------|------------|-----------|-------------|---------|-------------|
| sensor_2 | 0.005488 | 0.002563 | 1.460 | large | 0.0000 | Yes |
| sensor_3 | 0.065143 | 0.030623 | 1.704 | large | 0.0000 | Yes |
| sensor_4 | 0.110918 | 0.052040 | 1.850 | large | 0.0000 | Yes |
| sensor_6 | 0.000003 | 0.000003 | -0.024 | negligible | 0.8662 | No |
| sensor_7 | -0.010548 | -0.005144 | -1.673 | large | 0.0000 | Yes |
| sensor_8 | 0.000727 | 0.000376 | 0.942 | large | 0.0000 | Yes |
| sensor_9 | 0.156795 | 0.046249 | 0.706 | medium | 0.0000 | Yes |
| sensor_11 | 0.003376 | 0.001593 | 1.854 | large | 0.0000 | Yes |
| sensor_12 | -0.009034 | -0.004279 | -1.646 | large | 0.0000 | Yes |
| sensor_13 | 0.000739 | 0.000373 | 1.003 | large | 0.0000 | Yes |
| sensor_14 | 0.106328 | 0.026735 | 0.560 | medium | 0.0001 | Yes |
| sensor_15 | 0.000438 | 0.000211 | 1.731 | large | 0.0000 | Yes |
| sensor_17 | 0.017017 | 0.007779 | 1.671 | large | 0.0000 | Yes |
| sensor_20 | -0.002084 | -0.000993 | -1.664 | large | 0.0000 | Yes |
| sensor_21 | -0.001249 | -0.000572 | -1.745 | large | 0.0000 | Yes |

### RUL Statistics

- **Mean**: 75.52 cycles
- **Median**: 86.00 cycles
- **Std**: 41.76 cycles
- **Range**: [7, 145] cycles
- **95% CI for Mean**: [67.27, 82.92] cycles
- **95% CI for Median (bootstrap)**: [66.00, 94.50] cycles
- **CI method**: bootstrap

### Correlation Analysis (Pearson + Spearman, α=0.05)

Sensor correlations with RUL (train set, final-cycle readings per engine). Pearson measures linear association; Spearman measures monotonic association (robust to non-normality).

| Sensor | Pearson r | Pearson p | Spearman ρ | Spearman p | n |
|--------|-----------|-----------|------------|------------|---|
| sensor_1 | nan | nan | nan | nan | 100 |
| sensor_4 | 0.2347 | 0.01874 | 0.2413 | 0.01556 | 100 |
| sensor_2 | -0.2093 | 0.03661 | -0.2229 | 0.0258 | 100 |
| sensor_5 | nan | nan | nan | nan | 100 |
| sensor_6 | nan | nan | nan | nan | 100 |
| sensor_10 | nan | nan | nan | nan | 100 |
| sensor_13 | 0.1362 | 0.1766 | 0.119 | 0.2383 | 100 |
| sensor_11 | -0.1362 | 0.1768 | -0.1287 | 0.2018 | 100 |
| sensor_7 | 0.1243 | 0.218 | 0.1292 | 0.2 | 100 |
| sensor_8 | 0.04757 | 0.6383 | 0.055 | 0.5868 | 100 |

### Chi-Square Test of Independence (α=0.05)

Tests association between sensor category (high/low at median) and RUL category (high/low at median). Small expected counts may make the chi-square approximation unreliable.

- **Sensor**: sensor_11
- **Chi-square statistic**: 2.56
- **p-value**: 0.10959858339911568
- **Significant**: No
- **Assumption met**: Yes
- **Assumption detail**: min expected count=25.00; adequate expected counts
- **Cramér's V**: 0.1251285053740468
- **Interpretation**: chi2=2.56, p=0.1096, dof=1 vs alpha=0.05. No statistically significant association between variables (Chi-square). Effect size: small (Cramér's V=0.1251). min expected count=25.00; adequate expected counts.

### Mann--Whitney U Test (α=0.05)

Compares final-cycle sensor values between engines with high vs low RUL (median split). Non-parametric; no normality assumption required.

- **Sensor**: sensor_11
- **RUL median split**: 86.0 cycles
- **High RUL group (n=50)**: median sensor = 48.16
- **Low RUL group (n=50)**: median sensor = 48.2
- **U statistic**: 1034.0
- **p-value**: 0.13710284655329658
- **Significant**: No
- **Assumption met**: Yes
- **Assumption detail**: non-parametric; no normality assumption required
- **Effect size (Cohen's d)**: -0.32424018216986145
- **Interpretation**: U=1034, p=0.1371 vs alpha=0.05. No statistically significant difference between groups (Mann--Whitney U). Effect size: small (Cohen's d=-0.3242).

### One-Way ANOVA (α=0.05)

Compares final-cycle sensor values across engine groups defined by cycle-length terciles. Gated on normality (Shapiro--Wilk) and homogeneity of variances (Levene). If assumptions are violated, the p-value should be treated with caution.

- **Sensor**: sensor_11
- **Number of groups**: 3
- **Group sizes**: 32, 32, 36
- **F statistic**: 0.4938591800334274
- **p-value**: 0.6117927371162611
- **Significant**: No
- **Assumptions met**: Yes
- **Assumption detail**: group_1: shapiro_wilk p=0.2604 vs alpha=0.05 -> normal; group_2: shapiro_wilk p=0.7621 vs alpha=0.05 -> normal; group_0: shapiro_wilk p=0.1783 vs alpha=0.05 -> normal; Levene p=0.1894 vs alpha=0.05 -> homogeneous
- **Effect size (eta-squared)**: 0.01008002203334994
- **Interpretation**: F=0.4939, p=0.6118 vs alpha=0.05 (one-way ANOVA, 3 groups). No statistically significant differences among groups. Effect size: small (eta-squared=0.01008). Assumptions met; group_1: shapiro_wilk p=0.2604 vs alpha=0.05 -> normal; group_2: shapiro_wilk p=0.7621 vs alpha=0.05 -> normal; group_0: shapiro_wilk p=0.1783 vs alpha=0.05 -> normal; Levene p=0.1894 vs alpha=0.05 -> homogeneous.

## 6. Findings Classification

### Exploratory Findings (Hypothesis-Generating)

1. Train set contains 20631 rows across 100 engines
2. Test set contains 13096 rows across 100 engines
3. RUL values range from 7.0 to 145.0 cycles (mean=75.5)
4. Constant sensors (zero variance): op_setting_3, sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19
5. Near-constant sensors (std < 1e-10): 
6. Informative sensors showing degradation trends: sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9, sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21
7. Operational setting 3 is constant at 100.0 (Sea Level condition)
8. Operational settings 1 and 2 show small variations around zero
9. Sensor distributions are predominantly non-normal (Shapiro-Wilk p < 0.05)
10. Train and test distributions differ for several sensors (KS test p < 0.05)
11. Variances are heterogeneous across engines for most sensors
12. Sensor trajectories are non-stationary (degradation trends present)
13. Degradation rates (slopes) differ between train and test for some sensors

### Confirmatory Findings (Validated Against Requirements)

1. No missing values in any column (validated)
2. No duplicate rows in train or test sets (validated)
3. Schema matches expected 26 columns (validated)
4. 100 engines in train, 100 in test, 100 RUL entries (validated)
5. Test trajectories are truncated before failure (by design)
6. RUL truth values provided for all test engines

## 7. Generated Plots

### Distribution Plots

- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_2_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_3_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_4_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_6_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_7_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_8_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_9_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_11_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_12_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_13_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_14_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_15_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_17_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_20_distribution.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_21_distribution.png`

### Trajectory Plots

- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_2_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_3_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_4_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_6_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_7_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_8_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_9_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_11_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_12_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_13_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_14_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_15_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_17_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_20_trajectories.png`
- `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\sensor_21_trajectories.png`

### Other Plots

- Train correlation: `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\train_correlation_heatmap.png`
- Test correlation: `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\test_correlation_heatmap.png`
- RUL distribution: `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\rul_distribution.png`
- Cycles per unit: `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence\reports\eda\plots\cycles_per_unit.png`

---

*End of EDA Report*