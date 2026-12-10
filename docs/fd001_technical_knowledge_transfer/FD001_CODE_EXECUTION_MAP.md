# FD001 CODE EXECUTION MAP

Aviation MRO Predictive Intelligence Platform — Stage 1 Repository Audit
Complete file-to-function-to-data-flow map for the FD001 phase.

**Project root:** `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence`
**Authoritative docs:** `docs/SRS.md` v1.1, `docs/DEVELOPER_HANDOFF.md` v1.1
**Branch:** `main` (3 commits, 159 files tracked)
**Excluded from Git:** `data/`, `models/*.pkl`, `.venv/`, caches, screenshots

---

## TABLE OF CONTENTS

1. [Project Overview & Data Flow Architecture](#1-project-overview)
2. [Module Inventory (alphabetical by package)](#2-module-inventory)
3. [FD001 (NASA C-MAPSS) Pipeline — Step by Step](#3-fd001-pipeline)
4. [Synthetic MRO Business Pipeline — Step by Step](#4-synthetic-mro-pipeline)
5. [Cross-Cutting Services](#5-cross-cutting-services)
6. [Dashboard Layer](#6-dashboard-layer)
7. [Data Flow Summary Diagrams](#7-data-flow-summary)
8. [Tests Mapping](#8-tests-mapping)

---

## 1. PROJECT OVERVIEW

The platform has two logical pipelines:

| Pipeline | Purpose | Data Source | Key Modules |
|----------|---------|-------------|-------------|
| **FD001 Engine Health** | RUL prediction + anomaly detection on NASA C-MAPSS FD001 simulated turbofan data | `data/raw/fd001/` (train/test .txt) | `features/rul_features.py`, `models/baseline.py`, `models/anomaly_model.py`, `analytics/eda.py`, `analytics/statistics.py` |
| **Synthetic MRO Business** | Demand forecasting, inventory optimization, financial analytics | Generated in-memory (seed=42) | `analytics/forecasting/*`, `analytics/inventory/*`, `analytics/financial/*`, `ingestion/synthetic_generator.py` |

Both pipelines share: persistence (SQLite), services (logging/caching/model registry/KPI registry), reporting/exporter, dashboard (Streamlit).

---

## 2. MODULE INVENTORY

### 2.1 Package: `aviation_mro.analytics.eda`

**File:** `src/aviation_mro/analytics/eda.py`

| Function/Class | Purpose | Inputs | Outputs |
|---|---|---|---|
| `load_raw_data(split)` | Load FD001 train/test .txt files into DataFrame | `data/raw/fd001/train_FD001.txt` | `pd.DataFrame` with 26 columns (unit_id, cycle, op_settings 1-3, sensors 1-21) |
| `generate_eda_report(df)` | Produce EDA summary report | DataFrame | dict with summary statistics |

**Data flow:** Raw FD001 .txt → DataFrame → EDA report

---

### 2.2 Package: `aviation_mro.analytics.statistics`

**File:** `src/aviation_mro/analytics/statistics.py`

| Function/Class | Purpose | Inputs | Outputs |
|---|---|---|---|
| Statistical tests | Pearson/Spearman/Mann-Whitney U/chi-square/ANOVA/CI/effect sizes | Data arrays | test results with p-values, effect sizes |

---

### 2.3 Package: `aviation_mro.analytics.forecasting`

| File | Purpose |
|---|---|
| `data_prep.py` | Synthetic weekly maintenance demand generation (170 weeks, 5 shops × 3 families), chronological train/val/test split, dataset fingerprinting |
| `baselines.py` | `NaiveForecaster`, `SeasonalNaiveForecaster` classes; `ForecastResult` dataclass |
| `evaluation.py` | MAE/RMSE/WAPE metrics; rolling-origin backtesting |
| `train.py` | Forecasting pipeline orchestration |
| `uncertainty.py` | Validation-calibrated prediction intervals (empirical quantiles from validation residuals) |
| `plot.py` | Forecast visualization helpers |

**Key data flow:**

```
generate_synthetic_demand() → DataFrame (170 weeks × 15 series × 3 targets)
    → split_chronologically() → ChronologicalSplit (train/val/test/future_buffer)
    → baselines.predict(horizon) → ForecastResult
    → evaluation.metrics() → MAE/RMSE/WAPE
    → uncertainty.calibrate_intervals() → IntervalCalibration (prediction intervals)
```

**Split boundaries:** train = weeks 1-104, validation = weeks 105-130, test = weeks 131-156, future buffer = weeks 157-170. Forecast horizon = 12 weeks. Validation origins = weeks 104, 110, 116, 122.

---

### 2.4 Package: `aviation_mro.analytics.inventory`

| File | Purpose | Key Classes/Functions |
|---|---|---|
| `data_prep.py` | Synthetic inventory data generator (150 parts across 5 shops × 3 families) | `generate_synthetic_inventory()`, `save_inventory_data()`, `load_inventory_data()` |
| `data_validation.py` | Inventory data quality validation | `InventoryDataValidator`, `validate_inventory_data()`, `ValidationResult` |
| `demand_analysis.py` | Parts demand pattern classification (smooth/erratic/intermittent/lumpy via Syntetos-Boylan) | `PartsDemandAnalyzer`, `DemandStatistics` |
| `slow_moving.py` | Slow-moving / non-moving inventory identification | `SlowMovingAnalyzer`, `SlowMovingResult` |
| `stockout_risk.py` | Stockout probability & fill rate analysis (normal LTD distribution) | `StockoutRiskAnalyzer`, `StockoutRiskResult` |
| `inventory_valuation.py` | Inventory value & turnover calculations | `InventoryValuationCalculator`, `InventoryValuationResult` |
| `inventory_scenarios.py` | Service-level scenario comparison (baseline 95% / high 99% / low 90%) | `InventoryScenarioAnalyzer`, `ScenarioResult` |
| `recommendations.py` | Inventory recommendations engine (ROP, safety stock, EOQ adjustments) | `InventoryRecommendationEngine`, `InventoryRecommendation` |
| `lead_time_demand.py` | Lead-time demand estimation (normal constant/variable LT, lognormal) | `LeadTimeDemandEstimator`, `LeadTimeDemandResult` |
| `reorder_point.py` | ReorderPointCalculator (ROP = LTD + safety stock, 4 SS methods) | `ReorderPointCalculator` |
| `safety_stock.py` | SafetyStockCalculator (4 methods: normal constant LT, variable LT, etc.) | `SafetyStockCalculator` |
| `pipeline.py` | Inventory analytics pipeline orchestration (13 sub-modules) | `run_inventory_pipeline()` |

**Key data flow:**

```
generate_synthetic_inventory() → inventory_data.parquet
    → validate_inventory_data() → ValidationResult
    → estimate_lead_time_demand() → LTD mean/std per part
    → calculate_safety_stock() → safety stock per part (4 methods)
    → calculate_reorder_points() → ROP = LTD + SS per part
    → analyze_stockout_risk() → stockout probability, fill rate
    → analyze_slow_moving_inventory() → classification (normal/slow/non-moving)
    → calculate_inventory_valuation() → inventory value, turnover
    → run_scenario_comparison() → service-level tradeoffs
    → generate_inventory_recommendations() → prioritized action items
```

---

### 2.5 Package: `aviation_mro.analytics.financial`

| File | Purpose | Key Classes/Functions |
|---|---|---|
| `data_prep.py` | Synthetic financial data generator (shop labor, fleet, maintenance labor, downtime costs, inventory cost params) | `generate_all_financial_data()`, `save_financial_data()` |
| `cost_per_unit.py` | Cost per work order & per engine | `CostPerUnitCalculator`, `CostPerUnitResult` |
| `downtime_costs.py` | Downtime cost scenarios (fleet × part family) | `DowntimeCostCalculator`, `DowntimeCostResult`, `DowntimeScenarioResult` |
| `holding_costs.py` | Inventory holding cost calculations (EOQ, cycle/safety stock) | `HoldingCostCalculator`, `HoldingCostResult` |
| `labor_costs.py` | Maintenance labor cost calculations | `LaborCostCalculator`, `LaborCostResult`, `ShopLaborSummary` |
| `parts_costs.py` | Spare parts procurement & inventory costs (EOQ-based) | `PartsCostCalculator`, `PartsCostResult` |
| `stockout_costs.py` | Stockout-related cost calculations | `StockoutCostCalculator`, `StockoutCostResult` |
| `kpis.py` | Financial KPIs (cost per flight hour, maintenance % revenue, inventory turnover, stockout rate, labor utilization, predictive maintenance avoidance/ROI) | `FinancialKPICalculator`, `FinancialKPIResult` |
| `planned_unplanned.py` | Planned vs unplanned cost split by part family | `PlannedUnplannedAnalyzer`, `PlannedUnplannedResult` |
| `scenarios.py` | Financial scenario analysis (predictive maintenance, inventory optimization, fleet growth, labor efficiency, supplier cost change, combined optimization) | `ScenarioAnalyzer`, `ScenarioResult` |
| `sensitivity.py` | One-at-a-time sensitivity analysis (±30% on 5 parameters) | `SensitivityAnalyzer`, `SensitivityResult` |
| `pipeline.py` | Financial analytics pipeline (12 steps end-to-end) | `run_financial_pipeline()` |

**Key data flow:**

```
generate_all_financial_data() → financial_*.parquet files
    → calculate_labor_costs() → labor costs by shop-family
    → calculate_parts_costs() → parts costs by part
    → calculate_downtime_costs() → downtime costs by fleet-family
    → calculate_holding_costs() → holding costs by part
    → calculate_stockout_costs() → stockout costs by part
    → calculate_financial_kpis() → aggregate KPIs
    → run_scenario_analysis() → 8 scenarios (baseline + 7 variants)
    → analyze_planned_unplanned() → cost split
    → calculate_cost_per_unit() → cost per WO / per engine
    → run_sensitivity_analysis() → parameter sensitivity
    → save_results() + generate_financial_report() → JSON + Markdown
```

---

### 2.6 Package: `aviation_mro.features`

| File | Purpose | Key Classes/Functions |
|---|---|---|
| `rul_features.py` | FD001 feature engineering (rolling stats per engine, constant vs informative sensors) | `FeatureConfig`, `CONSTANT_SENSORS`, `INFORMATIVE_SENSORS`, `OP_SETTINGS`, `EXCLUDE_COLS`, `compute_rolling_features()`, `split_by_engine()` |
| `anomaly_features.py` | Anomaly detection feature engineering (rolling features + residual deviations, no RUL labels) | `AnomalyFeatureConfig`, `engineer_anomaly_features()`, `get_anomaly_feature_columns()`, `load_and_prepare_anomaly_data()`, `prepare_inference_data()` |

**Key data flow (FD001 features):**

```
load_raw_data("train") → DataFrame
    → compute_rolling_features(group, sensor_cols, window_sizes) per engine
    → (anomaly path) engineer_anomaly_features() → rolling stats + residuals (sensor - rolling_mean)
    → drop constant columns (op_setting_3, CONSTANT_SENSORS)
    → split_by_engine() → 80/20 engine-level split (seed=42)
    → feature_cols = rolling stats + residuals (excludes raw sensors, IDs, RUL)
```

---

### 2.7 Package: `aviation_mro.models`

| File | Purpose | Key Classes/Functions |
|---|---|---|
| `baseline.py` | RUL model training (DummyRegressor/Ridge/RandomForest/GradientBoosting) | `train_baseline_models()`, engine-level 80/20 split, leakage prevention |
| `anomaly_model.py` | IsolationForest wrapper for anomaly detection | `AnomalyDetector`, contamination threshold, sensor attribution |
| `anomaly_train.py` | Anomaly training artifacts (contamination sweep training) | `AnomalyTrainingArtifacts` |

**Key data flow (FD001 models):**

```
train/test FD001 → feature engineering → 80/20 engine split
    → train_baseline_models() → Dummy/Ridge/RF/GB models
    → GradientBoosting selected as production model (baseline_rul_model_v2)
    → model card: reports/model_card_baseline_v2.json
    → AnomalyDetector(IsolationForest) → anomaly scores + sensor attribution
```

---

### 2.8 Package: `aviation_mro.explainability`

| File | Purpose | Key Classes/Functions |
|---|---|---|
| `rul_explainer.py` | SHAP TreeExplainer for GradientBoosting RUL model | SHAP value computation, feature importance |

---

### 2.9 Package: `aviation_mro.ingestion`

| File | Purpose | Key Classes/Functions |
|---|---|---|
| `synthetic_generator.py` | Synthetic MRO business tables generator (technicians, aircraft, engines, inventory parts, maintenance orders, inventory transactions, downtime events) | `SyntheticGenerator`, `SyntheticConfig`, `generate_all()`, `manifest()`, `build_business_database()`, `register_data_sources()`, `record_ingestion_run()` |

**Tables generated (7):**

| Table | Rows | Key Columns |
|---|---|---|
| technicians | 15 (5 shops × 3 techs) | technician_id, shop_id, role, hourly_rate |
| aircraft | 30 | aircraft_id, registration, fleet_type, year_built |
| engines | ~45 | engine_id, aircraft_id, shop_id, part_family, install_date |
| inventory_parts | 30 (5 shops × 3 families × 2) | part_id, part_number, part_family, shop_id, unit_cost, lead_time_days, current_stock, is_synthetic |
| maintenance_orders | 200 | order_id, aircraft_id, engine_id, technician_id, part_id, order_date, order_type, status, labor_hours, downtime_hours |
| inventory_transactions | ~260 | txn_id, part_id, order_id, txn_date, quantity, unit_cost, txn_type |
| downtime_events | ~variable | event_id, aircraft_id, order_id, start_time, end_time, downtime_hours, cost_per_hour |

---

### 2.10 Package: `aviation_mro.persistence`

| File | Purpose | Key Classes/Functions |
|---|---|---|
| `database.py` | MRODatabase SQLite wrapper (13 tables, PRAGMA foreign_keys) | `MRODatabase`, `DEFAULT_DB_PATH`, `create_schema()`, `insert_dataframe()`, `export_all_parquet()`, `close()` |
| `schema.py` | TABLE_NAMES (13 tables) + TABLE_DDL CREATE statements | `TABLE_NAMES`, `TABLE_DDL` |

**13 database tables:**

| # | Table Name | Purpose |
|---|---|---|
| 1 | engines | FD001 engine records |
| 2 | engine_predictions | RUL predictions per engine |
| 3 | anomaly_results | Anomaly scores per engine-cycle |
| 4 | anomaly_sensor_attribution | Per-sensor anomaly contribution |
| 5 | forecasting_results | Demand forecast results |
| 6 | inventory_parts | Part master data |
| 7 | inventory_transactions | Stock movements |
| 8 | maintenance_orders | Work orders |
| 9 | downtime_events | Aircraft downtime events |
| 10 | technicians | Shop technicians |
| 11 | aircraft | Fleet aircraft |
| 12 | data_sources | Data lineage registry |
| 13 | ingestion_runs | Ingestion audit log |

---

### 2.11 Package: `aviation_mro.reporting`

| File | Purpose | Key Functions |
|---|---|---|
| `exporter.py` | Export to CSV, HTML, PNG (FR-13) with synthetic warning | `export_dataframe_csv()`, `export_dataframe_html()`, `export_figure_png()`, `export_report()` |

---

### 2.12 Package: `aviation_mro.services`

| File | Purpose | Key Classes/Functions |
|---|---|---|
| `caching.py` | TTL cache with file-mtime invalidation (NFR-08) | `ttl_cache` decorator, `cache_stats()`, `clear_all_caches()` |
| `logging.py` | Structured logging with secret redaction (NFR-07) | `setup_logging()`, `get_logger()` |
| `model_registry.py` | Model registry (FR-14 model tracking) | `ModelRegistryService`, `ModelRegistryEntry`, `register_saved_artefacts()`, `get_model_by_id_version()`, `list_registered_models()` |
| `kpi_registry.py` | Central KPI registry (§11) — 12 KPIs registered | `KPIRegistry`, `KPIDefinition`, `register_all_kpis()`, `get_kpi()`, `list_kpis()` |

**12 registered KPIs:** total_engines, high_risk_engines, mean_predicted_rul, maintenance_expenditure, completion_rate, downtime_hours, inventory_value, stockout_risk, technician_utilisation, inventory_turnover, cost_per_flight_hour, maintenance_cost_pct_revenue

---

### 2.13 Package: `aviation_mro.validation`

| File | Purpose | Key Contents |
|---|---|---|
| `validators.py` | Data validation schemas | `EXPECTED_SCHEMAS`, `PRIMARY_KEYS` |

---

### 2.14 Package: `aviation_mro.config`

| File | Purpose | Key Functions |
|---|---|---|
| `__init__.py` | Typed YAML config loading (data_sources, model_config, business_rules) | `load_data_sources()`, `load_model_config()`, `load_business_rules()`, `get()` |

---

## 3. FD001 (NASA C-MAPSS) PIPELINE — STEP BY STEP

```
Step 1: Load raw data
  analytics/eda.py:load_raw_data("train" | "test")
    → Reads data/raw/fd001/train_FD001.txt or test_FD001.txt
    → 26 columns: unit_id, cycle, op_setting_{1,2,3}, sensor_{1..21}
    → Output: pd.DataFrame

Step 2: Feature engineering
  features/rul_features.py:compute_rolling_features()
    → Per engine (unit_id), rolling mean/std/min/max over window_sizes
    → Sensors: INFORMATIVE_SENSORS only (excludes CONSTANT_SENSORS)
    → Output: feature DataFrame per engine

  features/anomaly_features.py:engineer_anomaly_features()
    → Reuses compute_rolling_features()
    → Adds residuals: sensor - rolling_mean (windows 3, 5)
    → Drops op_setting_3 + CONSTANT_SENSORS
    → No RUL labels, all cycles (not just last cycle)

Step 3: Train/validation split (engine-level, no leakage)
  features/rul_features.py:split_by_engine()
    → 80% train engines / 20% val engines, seed=42
    → Split by unit_id, not by row (prevents engine leakage)

Step 4: Model training
  models/baseline.py:train_baseline_models()
    → DummyRegressor, Ridge, RandomForest, GradientBoostingRegressor
    → GradientBoosting selected (best validation MAE/RMSE)
    → Model card: reports/model_card_baseline_v2.json

Step 5: Anomaly detection
  models/anomaly_model.py:AnomalyDetector
    → IsolationForest with contamination threshold
    → Sensor attribution for top contributing sensors

Step 6: Explainability
  explainability/rul_explainer.py
    → SHAP TreeExplainer on GradientBoosting model
    → Feature importance per prediction

Step 7: Persistence
  persistence/database.py:MRODatabase
    → 13 tables including engines, engine_predictions, anomaly_results
  persistence/schema.py:TABLE_DDL
    → CREATE TABLE statements for all 13 tables
```

---

## 4. SYNTHETIC MRO BUSINESS PIPELINE — STEP BY STEP

### 4.1 Data Generation

```
Step A1: Synthetic business tables
  ingestion/synthetic_generator.py:SyntheticGenerator.generate_all()
    → technicians, aircraft, engines, inventory_parts, maintenance_orders,
      inventory_transactions, downtime_events
    → Deterministic seed=42
    → is_synthetic flag on all parts
  → build_business_database() → SQLite + Parquet exports

Step A2: Synthetic maintenance demand (forecasting)
  analytics/forecasting/data_prep.py:generate_synthetic_demand()
    → 170 weeks × 5 shops × 3 families × 3 targets (demand_count, labour_hours, maintenance_expenditure)
    → Poisson demand with trend + annual/quarterly seasonality + holiday effects
    → Chronological split: train(1-104) / val(105-130) / test(131-156) / future(157-170)

Step A3: Synthetic inventory data
  analytics/inventory/data_prep.py:generate_synthetic_inventory()
    → 150 parts, demand params, lead times, unit costs, criticality (A/B/C), service levels

Step A4: Synthetic financial data
  analytics/financial/data_prep.py:generate_all_financial_data()
    → shop_labor, fleet, maintenance_labor, downtime_costs, inventory_cost_params
```

### 4.2 Inventory Analytics Pipeline

```
Step B1: validate_inventory_data() → ValidationResult
Step B2: estimate_lead_time_demand() → LTD mean/std per part (normal + lognormal)
Step B3: calculate_safety_stock() → safety stock (4 methods)
Step B4: calculate_reorder_points() → ROP = LTD + SS
Step B5: analyze_stockout_risk() → stockout probability, fill rate, risk category
Step B6: analyze_slow_moving_inventory() → normal/slow/non-moving classification
Step B7: calculate_inventory_valuation() → inventory value, turnover, days of inventory
Step B8: run_scenario_comparison() → baseline(95%)/high(99%)/low(90%) service levels
Step B9: generate_inventory_recommendations() → prioritized ROP/SS/EOQ/risk recommendations
```

### 4.3 Financial Analytics Pipeline

```
Step C1: calculate_labor_costs() → labor cost by shop-family
Step C2: calculate_parts_costs() → parts cost by part (EOQ-based)
Step C3: calculate_downtime_costs() → downtime cost by fleet-family + 4 scenarios
Step C4: calculate_holding_costs() → holding cost by part
Step C5: calculate_stockout_costs() → stockout cost by part
Step C6: calculate_financial_kpis() → 6 KPIs + cost breakdown + predictive maintenance ROI
Step C7: run_scenario_analysis() → 8 financial scenarios
Step C8: analyze_planned_unplanned() → planned/unplanned cost split by family
Step C9: calculate_cost_per_unit() → cost per work order + per engine
Step C10: run_sensitivity_analysis() → ±30% on 5 parameters
Step C11: save_results() → financial_analysis.json
Step C12: generate_financial_report() → FINANCIAL_REPORT.md
```

---

## 5. CROSS-CUTTING SERVICES

| Service | File | Purpose | NFR/FR Reference |
|---|---|---|---|
| Logging | `services/logging.py` | Structured logging, secret redaction | NFR-07 |
| Caching | `services/caching.py` | TTL cache with file-mtime invalidation | NFR-08 |
| Model Registry | `services/model_registry.py` | Model tracking, versioning, artefact registration | FR-14 |
| KPI Registry | `services/kpi_registry.py` | 12 KPIs with formulas, sources, synthetic disclosures | §11 |
| Persistence | `persistence/database.py` + `schema.py` | SQLite wrapper, 13 tables, Parquet export | §10 |
| Reporting | `reporting/exporter.py` | CSV/HTML/PNG export with synthetic warnings | FR-13 |
| Config | `config/__init__.py` | YAML config loading (data_sources, model_config, business_rules) | §5.4 |

---

## 6. DASHBOARD LAYER

**File:** `src/dashboard/app.py` — Streamlit entry point, 9 pages registered

| View | File | Purpose |
|---|---|---|
| Executive | `views/executive.py` | Executive summary dashboard |
| EDA | `views/eda.py` | FD001 exploratory data analysis |
| RUL | `views/rul.py` | RUL prediction results |
| Anomaly | `views/anomaly.py` | Anomaly detection results |
| Forecasting | `views/forecasting.py` | Demand forecasting results |
| Inventory | `views/inventory.py` | Inventory analytics |
| Financial | `views/financial.py` | Financial analytics |
| Explainability | `views/explainability.py` | SHAP explanations |
| Provenance | `views/provenance.py` | Data lineage & provenance |

**Supporting files:**
- `data_loader.py` — Safe artefact loaders with graceful degradation
- `components.py` — UI components, accessibility helpers (NFR-10)

---

## 7. DATA FLOW SUMMARY DIAGRAMS

### 7.1 FD001 Engine Health Pipeline

```
data/raw/fd001/*.txt
    │
    ▼
analytics/eda.py:load_raw_data()
    │
    ▼
features/rul_features.py:compute_rolling_features()  [per engine rolling stats]
    │
    ├─► features/anomaly_features.py:engineer_anomaly_features()  [+ residuals]
    │       │
    │       ▼
    │   models/anomaly_model.py:AnomalyDetector(IsolationForest)
    │       │
    │       ▼
    │   persistence: anomaly_results, anomaly_sensor_attribution tables
    │
    ▼
features/rul_features.py:split_by_engine()  [80/20 by unit_id, seed=42]
    │
    ▼
models/baseline.py:train_baseline_models()  [Dummy/Ridge/RF/GB]
    │
    ▼
explainability/rul_explainer.py:SHAP TreeExplainer
    │
    ▼
persistence: engine_predictions table
    │
    ▼
dashboard/views/rul.py + views/anomaly.py
```

### 7.2 Synthetic MRO Business Pipeline

```
ingestion/synthetic_generator.py
    │
    ▼
SQLite (13 tables) + data/synthetic/*.parquet
    │
    ├─► analytics/forecasting/data_prep.py:generate_synthetic_demand()
    │       │
    │       ▼
    │   analytics/forecasting/baselines.py → evaluation.py → uncertainty.py
    │       │
    │       ▼
    │   dashboard/views/forecasting.py
    │
    ├─► analytics/inventory/data_prep.py:generate_synthetic_inventory()
    │       │
    │       ▼
    │   data_validation → lead_time_demand → safety_stock → reorder_point
    │   → stockout_risk → slow_moving → inventory_valuation → scenarios
    │   → recommendations
    │   │
    │   ▼
    │   dashboard/views/inventory.py
    │
    ├─► analytics/financial/data_prep.py:generate_all_financial_data()
    │       │
    │       ▼
    │   labor_costs → parts_costs → downtime_costs → holding_costs → stockout_costs
    │   → kpis → scenarios → planned_unplanned → cost_per_unit → sensitivity
    │   │
    │   ▼
    │   dashboard/views/financial.py
    │
    ▼
reporting/exporter.py: export_report() → CSV/HTML/PNG + metadata
```

---

## 8. TESTS MAPPING

**Total: 44 test files** in `tests/`

| Test File | Covers |
|---|---|
| `test_rul_features.py` | FD001 feature engineering |
| `test_baseline.py` | RUL baseline model training |
| `test_anomaly_model.py` | Anomaly detection model |
| `test_anomaly_features.py` | Anomaly feature engineering |
| `test_anomaly_train.py` | Anomaly training artifacts |
| `test_statistical_analysis.py` | Statistical tests (statistics.py) |
| `test_forecasting_data.py` | Forecasting data generation/splitting |
| `test_forecasting_baselines.py` | Forecasting baseline models |
| `test_forecasting_evaluation.py` | Forecasting evaluation metrics |
| `test_forecasting_inventory_fr09.py` | FR-09 forecasting-inventory integration |
| `test_forecasting_multi_target.py` | Multi-target forecasting |
| `test_forecasting_split.py` | Chronological split validation |
| `test_forecasting_uncertainty.py` | Prediction interval calibration |
| `test_inventory_data_prep.py` | Inventory data generation |
| `test_inventory_data_validation.py` | Inventory data validation |
| `test_inventory_demand_analysis.py` | Demand pattern analysis |
| `test_inventory_lead_time_demand.py` | Lead-time demand estimation |
| `test_inventory_pipeline.py` | Inventory pipeline orchestration |
| `test_inventory_recommendations.py` | Recommendations engine |
| `test_inventory_reorder_point.py` | Reorder point calculation |
| `test_inventory_safety_stock.py` | Safety stock calculation |
| `test_inventory_stockout_risk.py` | Stockout risk analysis |
| `test_financial_data_prep.py` | Financial data generation |
| `test_financial_cost_per_unit.py` | Cost per unit |
| `test_financial_downtime_costs.py` | Downtime costs |
| `test_financial_holding_costs.py` | Holding costs |
| `test_financial_labor_costs.py` | Labor costs |
| `test_financial_parts_costs.py` | Parts costs |
| `test_financial_stockout_costs.py` | Stockout costs |
| `test_financial_kpis.py` | Financial KPIs |
| `test_financial_scenarios.py` | Financial scenarios |
| `test_financial_planned_unplanned.py` | Planned/unplanned split |
| `test_financial_sensitivity.py` | Sensitivity analysis |
| `test_financial_pipeline.py` | Financial pipeline orchestration |
| `test_persistence.py` | Database persistence |
| `test_validation.py` | Data validators |
| `test_caching.py` | TTL caching |
| `test_logging.py` | Logging setup |
| `test_model_registry_service.py` | Model registry |
| `test_kpi_registry.py` | KPI registry |
| `test_config.py` | Config loading |
| `test_dashboard.py` | Dashboard app |
| `test_dashboard_accessibility.py` | Accessibility (NFR-10) |
| `test_dashboard_export.py` | Dashboard export |
| `test_dashboard_filters.py` | Dashboard filters |
| `test_dashboard_freshness.py` | Dashboard freshness |
| `test_dashboard_navigation.py` | Dashboard navigation |
| `test_explainability.py` | SHAP explainability |
| `test_export.py` | Report exporter |
| `test_ingestion.py` | Synthetic data ingestion |
| `test_integration.py` | End-to-end integration |
| `test_packaging.py` | Packaging checks |
| `test_b4_edge_cases.py` | Edge cases |
| `test_lagged_features.py` | Lagged feature tests |
| `conftest.py` | Test fixtures |

**Quality gate:** 621 passed, 12 skipped, 0 failed; ruff check/format passes; mypy passes (75 source files).

---

*End of FD001 Code Execution Map*
