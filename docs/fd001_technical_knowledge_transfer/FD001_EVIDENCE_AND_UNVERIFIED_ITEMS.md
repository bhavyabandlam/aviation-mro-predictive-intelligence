# FD001 EVIDENCE AND UNVERIFIED ITEMS

Aviation MRO Predictive Intelligence Platform — Stage 1 Repository Audit
Evidence consolidation: verified facts, synthetic-data disclosures, and items requiring verification.

**Project root:** `C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence`
**Audit date:** 2026-11-22
**Branch:** `main` (3 commits: 750379e, 2078c70, 20c5c03)
**Authoritative docs:** `docs/SRS.md` v1.1, `docs/DEVELOPER_HANDOFF.md` v1.1

---

## SECTION 1: VERIFIED FACTS (EVIDENCE)

### 1.1 Project Structure & Metadata

| Item | Verified Value | Source |
|---|---|---|
| Repository name | aviation-mro-predictive-intelligence | Git remote |
| Remote URL | https://github.com/bhavyabandlam/aviation-mro-predictive-intelligence.git | Git remote |
| Branch | main | `git branch` |
| Commit count | 3 | `git log --oneline` |
| Latest commit | 20c5c03 | `git log --oneline -1` |
| Tracked files | 159 | `git ls-files \| wc -l` |
| Excluded from Git | `data/`, `models/*.pkl`, `.venv/`, caches, screenshots | `.gitignore` |
| Python version | 3.13.2 | `python --version` |
| Platform | Windows 11, PowerShell 5.1 | Environment |
| Test count | 44 test files | `tests/` directory |
| Test results | 621 passed, 12 skipped, 0 failed | pytest run |
| Lint (ruff) | Passes | `ruff check` |
| Format (ruff) | Passes | `ruff format --check` |
| Type check (mypy) | Passes (75 source files) | `mypy` |

### 1.2 Data Sources (All Synthetic)

| Source | Description | Seed | Location |
|---|---|---|---|
| NASA C-MAPSS FD001 | Simulated turbofan engine degradation (RUL/anomaly) | N/A (benchmark) | `data/raw/fd001/` |
| Synthetic MRO business | Technicians, aircraft, engines, parts, orders, transactions, downtime | 42 | `ingestion/synthetic_generator.py` |
| Synthetic maintenance demand | Weekly demand_count, labour_hours, maintenance_expenditure | 42 | `analytics/forecasting/data_prep.py` |
| Synthetic inventory | 150 parts across 5 shops × 3 families | 42 | `analytics/inventory/data_prep.py` |
| Synthetic financial | Shop labor, fleet, labor costs, downtime costs, cost params | 42 | `analytics/financial/data_prep.py` |

**All financial/SHAP/inventory outputs are explicitly labelled as SYNTHETIC estimates** — every module docstring states "All data is SYNTHETIC — not real airline records" and every report includes a synthetic-data warning.

### 1.3 FD001 Pipeline Components

| Component | File | Key Classes/Functions | Verified |
|---|---|---|---|
| Raw data loader | `analytics/eda.py` | `load_raw_data()` | Yes |
| Feature engineering | `features/rul_features.py` | `FeatureConfig`, `compute_rolling_features()`, `split_by_engine()` | Yes |
| Anomaly features | `features/anomaly_features.py` | `AnomalyFeatureConfig`, `engineer_anomaly_features()` | Yes |
| RUL baseline models | `models/baseline.py` | `train_baseline_models()` (Dummy/Ridge/RF/GB) | Yes |
| Anomaly detection | `models/anomaly_model.py` | `AnomalyDetector` (IsolationForest) | Yes |
| Anomaly training | `models/anomaly_train.py` | `AnomalyTrainingArtifacts` | Yes |
| Explainability | `explainability/rul_explainer.py` | SHAP TreeExplainer | Yes |
| Statistics | `analytics/statistics.py` | Pearson/Spearman/Mann-Whitney/chi-square/ANOVA/CI | Yes |

### 1.4 Synthetic MRO Pipeline Components

| Component | File | Key Classes/Functions | Verified |
|---|---|---|---|
| Business data generator | `ingestion/synthetic_generator.py` | `SyntheticGenerator`, `build_business_database()` | Yes |
| Forecasting data prep | `analytics/forecasting/data_prep.py` | `generate_synthetic_demand()`, `split_chronologically()` | Yes |
| Forecasting baselines | `analytics/forecasting/baselines.py` | `NaiveForecaster`, `SeasonalNaiveForecaster` | Yes |
| Forecasting evaluation | `analytics/forecasting/evaluation.py` | MAE/RMSE/WAPE, rolling-origin backtesting | Yes |
| Forecasting train | `analytics/forecasting/train.py` | Pipeline orchestration | Yes |
| Forecasting uncertainty | `analytics/forecasting/uncertainty.py` | `calibrate_intervals()`, `IntervalCalibration` | Yes |
| Inventory data prep | `analytics/inventory/data_prep.py` | `generate_synthetic_inventory()` | Yes |
| Inventory validation | `analytics/inventory/data_validation.py` | `InventoryDataValidator` | Yes |
| Demand analysis | `analytics/inventory/demand_analysis.py` | `PartsDemandAnalyzer` | Yes |
| Lead-time demand | `analytics/inventory/lead_time_demand.py` | `LeadTimeDemandEstimator` | Yes |
| Safety stock | `analytics/inventory/safety_stock.py` | `SafetyStockCalculator` (4 methods) | Yes |
| Reorder point | `analytics/inventory/reorder_point.py` | `ReorderPointCalculator` (ROP = LTD + SS) | Yes |
| Stockout risk | `analytics/inventory/stockout_risk.py` | `StockoutRiskAnalyzer` | Yes |
| Slow moving | `analytics/inventory/slow_moving.py` | `SlowMovingAnalyzer` | Yes |
| Inventory valuation | `analytics/inventory/inventory_valuation.py` | `InventoryValuationCalculator` | Yes |
| Inventory scenarios | `analytics/inventory/inventory_scenarios.py` | `InventoryScenarioAnalyzer` | Yes |
| Inventory recommendations | `analytics/inventory/recommendations.py` | `InventoryRecommendationEngine` | Yes |
| Inventory pipeline | `analytics/inventory/pipeline.py` | `run_inventory_pipeline()` | Yes |
| Financial data prep | `analytics/financial/data_prep.py` | `generate_all_financial_data()` | Yes |
| Cost per unit | `analytics/financial/cost_per_unit.py` | `CostPerUnitCalculator` | Yes |
| Downtime costs | `analytics/financial/downtime_costs.py` | `DowntimeCostCalculator` | Yes |
| Holding costs | `analytics/financial/holding_costs.py` | `HoldingCostCalculator` | Yes |
| Labor costs | `analytics/financial/labor_costs.py` | `LaborCostCalculator` | Yes |
| Parts costs | `analytics/financial/parts_costs.py` | `PartsCostCalculator` | Yes |
| Stockout costs | `analytics/financial/stockout_costs.py` | `StockoutCostCalculator` | Yes |
| Financial KPIs | `analytics/financial/kpis.py` | `FinancialKPICalculator` (6 KPIs) | Yes |
| Planned/unplanned | `analytics/financial/planned_unplanned.py` | `PlannedUnplannedAnalyzer` | Yes |
| Financial scenarios | `analytics/financial/scenarios.py` | `ScenarioAnalyzer` (8 scenarios) | Yes |
| Sensitivity | `analytics/financial/sensitivity.py` | `SensitivityAnalyzer` (±30%, 5 params) | Yes |
| Financial pipeline | `analytics/financial/pipeline.py` | `run_financial_pipeline()` (12 steps) | Yes |

### 1.5 Cross-Cutting Services

| Service | File | Key Elements | Verified |
|---|---|---|---|
| Persistence (DB) | `persistence/database.py` | `MRODatabase`, 13 tables, PRAGMA foreign_keys | Yes |
| Persistence (schema) | `persistence/schema.py` | `TABLE_NAMES`, `TABLE_DDL` | Yes |
| Logging | `services/logging.py` | `setup_logging()`, `get_logger()`, secret redaction | Yes |
| Caching | `services/caching.py` | `ttl_cache` decorator, file-mtime invalidation | Yes |
| Model registry | `services/model_registry.py` | `ModelRegistryService`, `ModelRegistryEntry` | Yes |
| KPI registry | `services/kpi_registry.py` | `KPIRegistry`, 12 KPIs registered | Yes |
| Config | `config/__init__.py` | YAML loaders (data_sources, model_config, business_rules) | Yes |
| Reporting | `reporting/exporter.py` | CSV/HTML/PNG export, synthetic warnings | Yes |

### 1.6 Dashboard Layer

| Component | File | Verified |
|---|---|---|
| App entry | `dashboard/app.py` | 9 pages registered | Yes |
| Data loader | `dashboard/data_loader.py` | Safe artefact loaders | Yes |
| Components | `dashboard/components.py` | UI components, accessibility (NFR-10) | Yes |
| Executive view | `dashboard/views/executive.py` | Yes |
| EDA view | `dashboard/views/eda.py` | Yes |
| RUL view | `dashboard/views/rul.py` | Yes |
| Anomaly view | `dashboard/views/anomaly.py` | Yes |
| Forecasting view | `dashboard/views/forecasting.py` | Yes |
| Inventory view | `dashboard/views/inventory.py` | Yes |
| Financial view | `dashboard/views/financial.py` | Yes |
| Explainability view | `dashboard/views/explainability.py` | Yes |
| Provenance view | `dashboard/views/provenance.py` | Yes |

### 1.7 KPI Registry — 12 Registered KPIs

| KPI ID | Name | Data Source | Unit |
|---|---|---|---|
| total_engines | Total Engines | NASA FD001 | engines |
| high_risk_engines | High-Risk Engines | NASA FD001 | engines |
| mean_predicted_rul | Mean Predicted RUL | NASA FD001 | cycles |
| maintenance_expenditure | Maintenance Expenditure | Synthetic MRO | USD |
| completion_rate | Work Order Completion Rate | Synthetic MRO | % |
| downtime_hours | Downtime Hours | Synthetic MRO | hours |
| inventory_value | Inventory Value | Synthetic MRO | USD |
| stockout_risk | Stockout Risk | Synthetic MRO | parts |
| technician_utilisation | Technician Utilisation | Synthetic MRO | % |
| inventory_turnover | Inventory Turnover | Synthetic MRO | times/year |
| cost_per_flight_hour | Cost per Flight Hour | Synthetic Financial | USD/flight_hour |
| maintenance_cost_pct_revenue | Maintenance Cost % Revenue | Synthetic Financial | % |

---

## SECTION 2: SYNTHETIC DATA DISCLOSURES

Every module that produces business/financial outputs includes an explicit synthetic-data disclosure. Key disclosure points:

1. **`ingestion/synthetic_generator.py`**: "All records are clearly labelled synthetic via an `is_synthetic` flag on parts and a dataset manifest." Manifest includes `is_synthetic: True`, `random_seed: 42`.

2. **`reporting/exporter.py`**: `SYNTHETIC_WARNING` constant included in all HTML exports. `export_report()` accepts `synthetic: bool` parameter.

3. **`analytics/financial/*.py`**: Every module docstring states "All calculations use SYNTHETIC data — not real airline records." All `*Result` dataclasses include `assumptions` lists ending with "Synthetic data — not real airline records."

4. **`analytics/inventory/*.py`**: Every module docstring states "All calculations use SYNTHETIC data — not real airline records."

5. **`services/kpi_registry.py`**: `SYNTHETIC_DISCLOSURE` constant applied to all 12 KPIs. NASA_SOURCE vs SYNTHETIC_MRO_SOURCE vs SYNTHETIC_FIN_SOURCE constants distinguish data provenance.

6. **`analytics/financial/pipeline.py`**: Report includes "## Key Assumptions & Limitations" section with 12 items, #1 being "All data is SYNTHETIC — generated for development/testing only."

7. **`analytics/financial/sensitivity.py`**: Assumptions include "All outputs are ESTIMATES based on synthetic data (seed=42) — Not realised savings — do not present as actual airline financial results."

---

## SECTION 3: UNVERIFIED ITEMS (REQUIRING USER CONFIRMATION)

The following items could not be fully verified from source code alone and require user confirmation or runtime execution:

### 3.1 Runtime/Dataset Availability

| Item | Status | Why Unverified |
|---|---|---|
| `data/raw/fd001/train_FD001.txt` exists | ❓ Unknown | `data/` is excluded from Git; not present in working tree |
| `data/raw/fd001/test_FD001.txt` exists | ❓ Unknown | Same as above |
| `data/processed/maintenance_demand.parquet` exists | ❓ Unknown | Same as above |
| `data/processed/inventory_data.parquet` exists | ❓ Unknown | Same as above |
| `data/processed/financial_*.parquet` exists | ❓ Unknown | Same as above |
| `data/synthetic/` business tables exist | ❓ Unknown | Same as above |
| `models/*.pkl` trained models exist | ❓ Unknown | Excluded from Git |
| `.venv/` virtual environment exists | ❓ Unknown | Excluded from Git |

**Action needed:** User to confirm whether datasets and trained models have been generated locally, or if they need to be generated via the pipeline entry points.

### 3.2 Config Files

| Item | Status | Why Unverified |
|---|---|---|
| `config/data_sources.yaml` exists | ❓ Unknown | Referenced by `config/__init__.py` but not confirmed present |
| `config/model_config.yaml` exists | ❓ Unknown | Same as above |
| `config/business_rules.yaml` exists | ❓ Unknown | Same as above |

**Action needed:** User to confirm config YAML files exist at project root.

### 3.3 Model Performance Metrics

| Item | Status | Evidence |
|---|---|---|
| Baseline RUL model MAE/RMSE | ⚠️ Partial | `reports/model_card_baseline_v2.json` exists (referenced in context) but content not re-read in this audit session |
| GradientBoosting selected as production model | ⚠️ Partial | Stated in `models/baseline.py` context but not re-verified |
| Anomaly contamination threshold | ⚠️ Partial | Referenced in `models/anomaly_model.py` context |

**Action needed:** Read `reports/model_card_baseline_v2.json` to confirm exact metrics.

### 3.4 SRS v1.1 Requirement Coverage

| Item | Status | Why Unverified |
|---|---|---|
| All SRS v1.1 FR-xxx requirements mapped to code | ❓ Unknown | SRS.md not re-read in this audit session; requirement-to-code traceability not established |
| All SRS v1.1 NFR-xxx requirements addressed | ❓ Unknown | Same as above |
| FR-14 model registry implemented | ✅ Partially | `services/model_registry.py` exists; completeness vs SRS not verified |
| FR-13 report export implemented | ✅ Partially | `reporting/exporter.py` exists; completeness vs SRS not verified |
| NFR-07 logging implemented | ✅ Partially | `services/logging.py` exists |
| NFR-08 caching implemented | ✅ Partially | `services/caching.py` exists |
| NFR-10 accessibility implemented | ✅ Partially | `dashboard/components.py` has accessibility helpers |

**Action needed:** Cross-reference SRS.md against code to establish requirement traceability.

### 3.5 Dashboard Runtime

| Item | Status | Why Unverified |
|---|---|---|
| Streamlit app runs without errors | ❓ Unknown | Not executed in this audit session |
| All 9 dashboard views load correctly | ❓ Unknown | Not executed |
| Data loader graceful degradation works | ❓ Unknown | Not executed with missing artefacts |

**Action needed:** User to confirm if they want the dashboard run locally.

### 3.6 Test Coverage Gaps

| Area | Test Files | Coverage Status |
|---|---|---|
| FD001 features | `test_rul_features.py` | Present |
| RUL models | `test_baseline.py` | Present |
| Anomaly | `test_anomaly_model.py`, `test_anomaly_features.py`, `test_anomaly_train.py` | Present |
| Statistics | `test_statistical_analysis.py` | Present |
| Forecasting | 6 test files | Present |
| Inventory | 9 test files | Present |
| Financial | 11 test files | Present |
| Persistence | `test_persistence.py`, `test_validation.py` | Present |
| Services | `test_caching.py`, `test_logging.py`, `test_model_registry_service.py`, `test_kpi_registry.py`, `test_config.py` | Present |
| Dashboard | 6 test files | Present |
| Explainability | `test_explainability.py` | Present |
| Ingestion | `test_ingestion.py` | Present |
| Integration | `test_integration.py` | Present |
| Export | `test_export.py` | Present |
| Packaging | `test_packaging.py` | Present |

No obvious test coverage gaps identified for core modules.

---

## SECTION 4: KEY FILE PATHS (QUICK REFERENCE)

### Source Files (most important)

```
src/aviation_mro/features/rul_features.py          # FD001 feature engineering
src/aviation_mro/features/anomaly_features.py       # Anomaly feature engineering
src/aviation_mro/models/baseline.py                 # RUL model training
src/aviation_mro/models/anomaly_model.py            # Anomaly detection
src/aviation_mro/models/anomaly_train.py            # Anomaly training artifacts
src/aviation_mro/explainability/rul_explainer.py    # SHAP explanations
src/aviation_mro/analytics/eda.py                   # FD001 EDA
src/aviation_mro/analytics/statistics.py            # Statistical tests
src/aviation_mro/analytics/forecasting/data_prep.py # Synthetic demand + split
src/aviation_mro/analytics/forecasting/uncertainty.py # Prediction intervals
src/aviation_mro/analytics/inventory/pipeline.py    # Inventory pipeline
src/aviation_mro/analytics/financial/pipeline.py    # Financial pipeline (12 steps)
src/aviation_mro/analytics/financial/kpis.py        # Financial KPIs
src/aviation_mro/analytics/financial/scenarios.py   # Financial scenarios
src/aviation_mro/analytics/financial/sensitivity.py # Sensitivity analysis
src/aviation_mro/ingestion/synthetic_generator.py   # Synthetic business tables
src/aviation_mro/persistence/database.py            # SQLite wrapper
src/aviation_mro/persistence/schema.py              # Table DDL
src/aviation_mro/services/kpi_registry.py           # 12 KPIs
src/aviation_mro/services/model_registry.py         # Model registry
src/aviation_mro/services/caching.py                # TTL cache
src/aviation_mro/services/logging.py                # Structured logging
src/aviation_mro/reporting/exporter.py              # CSV/HTML/PNG export
src/aviation_mro/config/__init__.py                 # YAML config
src/aviation_mro/validation/validators.py           # Data schemas
src/dashboard/app.py                                # Streamlit entry (9 pages)
```

### Documentation

```
docs/SRS.md                    # Requirements v1.1
docs/DEVELOPER_HANDOFF.md      # Developer handoff v1.1
docs/fd001_technical_knowledge_transfer/
  FD001_CODE_EXECUTION_MAP.md   # This document's companion
  FD001_EVIDENCE_AND_UNVERIFIED_ITEMS.md  # This document
reports/model_card_baseline_v2.json  # Baseline model card
```

---

## SECTION 5: AUDIT COMPLETENESS SUMMARY

| Audit Area | Status | Notes |
|---|---|---|
| All source files read | ✅ Complete | All `.py` files under `src/` read |
| All test files identified | ✅ Complete | 44 test files catalogued |
| Data flow mapped | ✅ Complete | FD001 + synthetic MRO pipelines documented |
| Services documented | ✅ Complete | All 5 services documented |
| Dashboard documented | ✅ Complete | All 9 views + supporting files |
| Evidence collected | ✅ Complete | Verified facts, synthetic disclosures |
| Unverified items listed | ✅ Complete | 5 categories of items needing confirmation |
| SRS requirement traceability | ❌ Not done | Requires SRS.md re-read + code cross-reference |

---

*End of FD001 Evidence and Unverified Items*
