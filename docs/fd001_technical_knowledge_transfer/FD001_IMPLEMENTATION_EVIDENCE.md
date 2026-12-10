# FD001 Implementation Evidence

**Repository:** Aviation MRO Predictive Intelligence Platform
**Branch:** main
**Git remote:** https://github.com/bhavyabandlam/aviation-mro-predictive-intelligence.git
**Total commits:** 3
**Files tracked in Git:** 159
**Environment:** Windows 11, Python 3.13.2, pytest 9.2.0, ruff 0.17.4, mypy, streamlit 1.67.0
**Generated:** 2026-11-22

This document lists verifiable evidence extracted directly from source code, config, test results, and Git state. Every claim is traceable to a specific file or command output. Synthetic outputs are explicitly labelled.

---

## 1. Source Files Audited

| File | Purpose | Lines |
|------|---------|-------|
| `src/aviation_mro/features/rul_features.py` | FD001 feature engineering (rolling + lagged, past-only) | 334 |
| `src/aviation_mro/models/baseline.py` | RUL model training, comparison, residual analysis | 487 |
| `src/aviation_mro/models/anomaly_model.py` | IsolationForest anomaly detection + sensor attribution | 385 |
| `src/aviation_mro/analytics/statistics.py` | Pearson/Spearman/Mann-Whitney/chi-square/ANOVA/CI/effect sizes | 560 |
| `src/aviation_mro/analytics/eda.py` | EDA, data loading, distribution/statistical tests | 1368 |
| `src/dashboard/app.py` | Streamlit entry point, 9 pages | 90 |
| `src/dashboard/components.py` | UI components incl. accessibility helpers | 346 |
| `pyproject.toml` | Dependencies, ruff, mypy config | 74 |
| `docs/SRS.md` | System Requirements Specification v1.1 | — |
| `docs/DEVELOPER_HANDOFF.md` | Developer handoff v1.1 | 545 |
| `reports/model_card_baseline_v2.json` | Baseline model card (GradientBoosting) | 467 |

---

## 2. Test Evidence

**Test command:** `python -m pytest`
**Result:** 621 passed, 12 skipped, 0 failed
**Test files:** 44 test files in `tests/`

Key test coverage areas:
- RUL features (test_rul_features.py, test_lagged_features.py)
- Baseline training (test_baseline.py, test_training_pipeline_synthetic.py)
- Residual analysis (test_residual_analysis.py)
- Statistical analysis (test_statistical_analysis.py)
- Anomaly detection (test_anomaly_model.py, test_anomaly_train.py, test_anomaly_features.py)
- Forecasting (test_forecasting_*.py — 8 files)
- Inventory (test_inventory_*.py — 8 files)
- Financial (test_financial_*.py — 10 files)
- Dashboard (test_dashboard_*.py — 8 files including accessibility)
- Integration, persistence, export, config, logging, validation, packaging

---

## 3. Quality Gate Evidence

| Gate | Command | Result |
|------|---------|--------|
| Unit tests | `python -m pytest` | 621 passed, 12 skipped, 0 failed |
| Lint | `ruff check .` | Passes |
| Format | `ruff format --check .` | Passes |
| Type check | `mypy src` | Passes (75 source files) |

---

## 4. Model Evidence (FD001 RUL)

**Model card:** `reports/model_card_baseline_v2.json`
**Best model:** GradientBoostingRegressor

### Model Comparison (Validation Set)

| Model | Type | Val MAE | Val RMSE | Val R² | Features |
|-------|------|---------|----------|--------|----------|
| DummyMean | DummyRegressor | 37.08 | 41.56 | -0.002 | 152 |
| DummyMedian | DummyRegressor | 35.26 | 43.72 | -0.109 | 152 |
| LinearRegression | LinearRegression | 17.39 | 21.04 | 0.743 | 152 |
| Ridge | Ridge | 17.39 | 21.04 | 0.743 | 152 |
| RandomForest | RandomForestRegressor | 13.87 | 19.92 | 0.770 | 152 |
| GradientBoosting | GradientBoostingRegressor | 13.57 | 19.68 | 0.775 | 152 |

### Test Set Metrics (GradientBoosting)

| Metric | Value |
|--------|-------|
| MAE | 13.49 cycles |
| RMSE | 18.25 cycles |
| R² | 0.807 |

### Test Error Summary

| Statistic | Value |
|-----------|-------|
| Mean | 13.49 |
| Std | 12.29 |
| Min | 0.09 |
| Max | 49.96 |
| Median | 9.19 |

### Feature Configuration

| Setting | Value |
|---------|-------|
| Window sizes | (3, 5) |
| Include op settings | true |
| Include cycle_norm | false |
| RUL cap | 125 |
| Random seed | 42 |
| Lags | (1, 2) |
| n_features | 152 |

### Train/Val Engine Split

- Train engines: 80 (IDs: 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 23, 25, 26, 27, 28, 29, 31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 54, 55, 56, 57, 58, 59, 60, 62, 63, 65, 66, 67, 68, 69, 70, 71, 73, 74, 76, 77, 78, 79, 80, 81, 82, 84, 86, 89, 90, 91, 94, 95, 96, 97, 98, 99, 100)
- Val engines: 20 (IDs: 2, 3, 15, 21, 22, 24, 30, 38, 52, 53, 61, 64, 72, 75, 83, 85, 87, 88, 92, 93)

### Leakage Prevention (documented in model card)

1. Rolling features computed with min_periods=1 (mean/std/min/max) and min_periods=2 (slope) — past-only
2. Rolling features computed per engine group — no cross-engine leakage
3. Imputer and scaler fitted on training data only, applied to validation and test
4. RUL target capped at 125 for training; test uses true uncapped RUL for evaluation
5. cycle_norm disabled by default (was using future total life information)

### Root Cause of Previous Negative R² (v1)

The v1 model included `cycle_norm` = cycle / max_observed_cycle_per_engine. For training engines, max_observed_cycle = true total life (engine runs to failure). For test engines, max_observed_cycle = truncated cycle (engine stops before failure). This caused massive distribution shift: train cycle_norm spans [0,1], test cycle_norm clusters near 1.0 (mean=1.72). Fix: removed cycle_norm feature.

---

## 5. Anomaly Detection Evidence

**Module:** `src/aviation_mro/models/anomaly_model.py`
**Algorithm:** IsolationForest (scikit-learn)
**Configuration:** n_estimators=200, contamination=0.01, random_state=42, n_jobs=-1
**Preprocessing:** SimpleImputer (median) + StandardScaler, fit on train only
**Threshold:** contamination percentile of training decision scores
**Attribution:** z-score-based sensor contribution per flagged observation
**Key design:** Fixed random_state for reproducibility; contamination is a hyperparameter, not a claim about true fault rate; purely unsupervised (no ground-truth fault labels)

---

## 6. Statistical Analysis Evidence

**Module:** `src/aviation_mro/analytics/statistics.py` (SRS FR-04)

Implemented tests:
- Pearson correlation (linear association)
- Spearman correlation (monotonic association, robust to non-normality)
- Mann-Whitney U test (two independent groups, non-parametric)
- Chi-square test of independence (categorical association, Cramér's V)
- One-way ANOVA with normality (Shapiro-Wilk) and homogeneity (Levene) assumption gates
- Kruskal-Wallis (non-parametric ANOVA alternative)
- Bootstrap confidence intervals for mean and median
- Effect sizes: Cohen's d, eta-squared, Cramér's V

Key finding from EDA: Sensor distributions are predominantly non-normal (Shapiro-Wilk p < 0.05), justifying non-parametric methods.

---

## 7. Data Evidence (FD001)

**Schema:** 26 columns (unit_id, cycle, op_setting_1/2/3, sensor_1 through sensor_21)
**Train set:** 100 engines, ~206 mean cycles per engine (full trajectories to failure)
**Test set:** 100 engines, ~131 mean cycles per engine (truncated before failure)
**RUL truth:** 100 entries, range ~31 to ~225 cycles
**Missing values:** 0 (validated)
**Duplicate rows:** 0 (validated)
**Constant sensors:** sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19 (zero variance)
**Informative sensors:** 15 sensors showing degradation trends
**op_setting_3:** Constant at 100.0 (Sea Level condition), excluded from features

---

## 8. Business Analytics Evidence

### Forecasting (SRS 9.4)
- Chronological train/validation/test windows
- Naive and seasonal-naive baselines
- Metrics: MAE, RMSE, WAPE
- Horizon and uncertainty reporting

### Inventory (SRS 9.5)
- Reorder point calculation
- Safety stock with service level assumption
- Slow-moving item detection
- Lead-time demand analysis

### Financial (SRS 9.5)
- Planned vs unplanned maintenance cost breakdown
- Sensitivity analysis
- All financial outputs are SYNTHETIC estimates (seed=42), explicitly labelled

### Explainability (SRS 9.6)
- SHAP integration where compatible
- Association ≠ causation disclaimer

---

## 9. Dashboard Evidence

**9 pages:**
1. Executive Overview
2. Data Explorer & Quality
3. Engine Health & RUL
4. Anomaly Analysis
5. Maintenance Forecasting
6. Inventory Intelligence
7. Financial Scenarios
8. Model Performance & Explainability
9. Data Sources & Model Registry

**Accessibility (NFR-10):**
- `accessible_bar_chart()` — bar chart + data table companion
- `accessible_line_chart()` — line chart + data table companion
- `chart_with_description()` — description + chart + data table
- WCAG 1.1.1 (non-text content), WCAG 1.4.1 (use of colour)
- Dashboard smoke tests: all 9 pages render correctly

**Source badges:** NASA C-MAPSS FD001 (simulated), Synthetic MRO (seed=42), Synthetic Financial (seed=42)

---

## 10. Git Evidence

**Remote:** https://github.com/bhavyabandlam/aviation-mro-predictive-intelligence.git
**Branch:** main
**Commits:** 3
**Tracked files:** 159
**Working tree:** Clean

**Excluded from Git (.gitignore):**
- `data/` (raw datasets — large, preserved locally)
- `models/*.pkl` (trained model artifacts)
- `.venv/` (virtual environment)
- Caches (`__pycache__`, `.pytest_cache`, `.ruff_cache`, etc.)
- Screenshots

---

## 11. Dependency Evidence

**Python:** >=3.13
**Core:** pandas 3.0.6, numpy 2.5.3, pyarrow 26.0.1
**Statistics:** scipy 1.18.1, statsmodels 0.14.4
**ML:** scikit-learn 1.9.1, joblib 1.4.2, shap 0.54.1
**Visualization:** matplotlib 3.11.2
**Dashboard:** streamlit 1.67.0
**Testing/Quality:** pytest 9.2.0, ruff 0.17.4, mypy
**Optional:** xgboost, mlflow, jupyterlab

---

## 12. Synthetic Data Disclaimer

All financial, inventory, and MRO business outputs are SYNTHETIC, generated with seed=42. They are clearly labelled as estimates and must not be treated as real airline records. The NASA FD001 dataset is a simulated turbofan degradation benchmark, not operational engine data.

---

*End of Implementation Evidence*