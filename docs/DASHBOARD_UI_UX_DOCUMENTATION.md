# AEROCORE OS — Dashboard UI/UX Handover

**Scope:** Temporary handover for Streamlit dashboard presentation work only.
**Repository:** `bhavyabandlam/aviation-mro-predictive-intelligence`
**Inspected:** 2026-12-14
**Authority:** Read [SRS.md](SRS.md) and [DEVELOPER_HANDOFF.md](DEVELOPER_HANDOFF.md) in `docs/`. These are the authoritative v1.1 documents; the similarly named root-level files identify themselves as reconstructed, non-authoritative copies.

## 1. Application architecture

The dashboard is the Streamlit presentation layer of a local-first Python application. It reads saved JSON reports, Parquet data, model cards and model artefacts; business logic, analytics and model training belong in `src/aviation_mro/`, not in page rendering code.

- Entry point: `src/dashboard/app.py`; run from the repository root.
- `app.py` adds `src/` to `sys.path`, configures structured logging, sets Streamlit page configuration, applies the theme, renders shared branding/status, declares the nine pages with `st.Page`, groups them with `st.navigation`, and runs the selected page.
- Each page is a `render()` function under `src/dashboard/views/`.
- `src/dashboard/data_loader.py` centralizes report, dataset, model-artifact and freshness loading. JSON/Parquet/joblib artifacts are read from `reports/`, `data/processed/` and `models/`; the maintenance-demand, inventory and future-buffer Parquet loaders use the application TTL cache.
- `aviation_mro.reporting` supports CSV/HTML/report and PNG exports. Page and shared-component code should continue to use these existing helpers rather than introduce new business calculations.
- Missing saved artefacts generally produce page-level warnings or empty states. The dashboard should not retrain models as part of normal rendering.

## 2. Nine pages and exact module paths

| # | Registered page title | URL path | View module |
|---|---|---|---|
| 1 | Executive Overview | `home` | `src/dashboard/views/executive.py` |
| 2 | Data Explorer & Quality | `eda` | `src/dashboard/views/eda.py` |
| 3 | Engine Health & RUL | `rul` | `src/dashboard/views/rul.py` |
| 4 | Anomaly Analysis | `anomaly` | `src/dashboard/views/anomaly.py` |
| 5 | Maintenance Forecasting | `forecasting` | `src/dashboard/views/forecasting.py` |
| 6 | Inventory Intelligence | `inventory` | `src/dashboard/views/inventory.py` |
| 7 | Financial Scenarios | `financial` | `src/dashboard/views/financial.py` |
| 8 | Model Performance & Explainability | `explainability` | `src/dashboard/views/explainability.py` |
| 9 | Data Sources & Model Registry | `provenance` | `src/dashboard/views/provenance.py` |

These are the current registered titles and routes in `src/dashboard/app.py`; retain all nine and keep route uniqueness. The sidebar navigation groups are **Overview**, **Engine Health**, **Planning & Cost**, and **Governance**.

## 3. Shared UI files and dependencies

| File | Current responsibility and notable dependencies |
|---|---|
| `src/dashboard/app.py` | Streamlit bootstrap and navigation. Uses `streamlit`, `aviation_mro.services.logging.setup_logging`, `dashboard.theme.apply_theme`, shared sidebar/top-bar components, and imports all nine view modules. |
| `src/dashboard/theme.py` | AEROCORE OS color tokens and scoped CSS for project-owned `.aero-*` / `.mro-*` classes; also provides `apply_theme()`, `accent_line()` and sidebar branding. Uses Streamlit. The active Streamlit-native base theme is separately configured in `.streamlit/config.toml`. |
| `src/dashboard/components.py` | Shared source/freshness badges, headers, KPI cards, tables, chart descriptions, empty/error states, filters, provenance footer and exports. Uses Streamlit, pandas, `dashboard.theme.CYAN`, and `aviation_mro.reporting` (`EXPORTS_DIR`, `export_figure_png`, `export_report`); PNG export uses Matplotlib. It contains both generic/legacy helpers and AEROCORE-prefixed components—check call sites before removing or renaming either set. |
| `src/dashboard/charts.py` | Presentation-only Plotly figure builders (`bar_chart`, `diverging_bar_chart`, `line_chart`) plus `render()`. Uses Plotly and Streamlit; receives already-loaded values and must not invent or recalculate business metrics. |
| `src/dashboard/data_loader.py` | Shared JSON, Parquet, model-card and pickle loaders; source labels, artefact status and uncached file freshness. Uses pandas, `aviation_mro.services.caching.ttl_cache`, and model loading code in `aviation_mro.models`. |

Other presentation resources currently present are `.streamlit/config.toml` and `src/dashboard/assets/aerocore_hero.svg`. `components.py` also imports shared reporting/export code, so changing export behavior is not just a visual edit.

## 4. Page data and backend dependencies

All pages use `dashboard.components` for presentation and `dashboard.data_loader` for saved outputs. The loader's service dependencies are `aviation_mro.services.caching.ttl_cache` and model classes/loaders in `aviation_mro.models`; shared export controls call `aviation_mro.reporting`. The provenance page is the exception with direct registry/database work.

| Page | Current loader calls / inputs | Backend work during page render |
|---|---|---|
| Executive Overview | FD001/FD002/FD003 RUL and anomaly model cards; saved evaluation reports; default forecast results; inventory and financial analysis reports; model artefact status. | Summarizes saved artefacts for the selected dataset; no training call. |
| Data Explorer & Quality | Dataset-specific EDA report and companion CSVs; optional saved plots under `reports/eda*/plots/`. | FD003 plots are optional; a missing `reports/eda_fd003/plots/` directory does not fail the page. |
| Engine Health & RUL | Dataset-specific RUL model card, official-test evaluation and CV comparison; FD001/FD003 SHAP summaries. | Loads saved evaluation and explanation artefacts; no retraining. |
| Anomaly Analysis | Dataset-specific anomaly model card and per-engine evidence. | FD003 outputs are unsupervised validation candidates only; there are no confirmed anomaly labels or established precision/recall. |
| Maintenance Forecasting | Forecast-results JSON for the selected target and `load_maintenance_demand()` Parquet. | Displays saved baseline/backtest outputs and filters weekly data; no forecast training. |
| Inventory Intelligence | `load_inventory_analysis()` JSON. | Displays saved inventory analysis/recommendations; filters are presentation-level. |
| Financial Scenarios | `load_financial_analysis()` JSON. | Displays saved synthetic financial analysis and scenario outputs. |
| Model Performance & Explainability | Dataset-specific saved SHAP JSON and model evaluation. | Displays saved FD001/FD003 SHAP output; regeneration is an offline command shown on the page. |
| Data Sources & Model Registry | Data-source documentation, saved model/report metadata and artefact status for all supported datasets. | Calls `MRODatabase.create_schema()` and `aviation_mro.services.model_registry.register_saved_artefacts()` when rendering the registry. Preserve this existing boundary; do not replace registry behavior with UI-only data. |

## 5. Data, model artifacts, metrics and provenance

- **NASA C-MAPSS FD001:** simulated turbofan benchmark; the dashboard uses it for EDA, RUL and anomaly analysis. It is not real fleet telemetry. Source metadata, schema, checksums and limitations are in `docs/DATA_SOURCES.md`; raw files are under `data/raw/fd001/`.
- **NASA C-MAPSS FD003:** simulated, single-operating-condition benchmark with two fault modes; dashboard reports and models are optional local artifacts. Processed Parquet uses `data/processed/fd003/CURRENT` → `versions/<run_id>/`; RUL and anomaly models are `.joblib` artifacts. No CondNorm artifact is registered.
- **Synthetic MRO demand:** weekly demand for 5 shops × 3 part families, 156 weeks (2022-01-03–2024-12-23), seed 42. Dashboard input: `data/processed/maintenance_demand.parquet`; forecast outputs: `reports/forecasting/`.
- **Synthetic inventory:** 150-part inventory data, seed 42; input `data/processed/inventory_data.parquet`; report `reports/inventory/inventory_analysis.json`.
- **Synthetic financial data:** labour, fleet, downtime and cost assumptions, seed 42; source files under `data/processed/financial_*.parquet`; report `reports/financial/financial_analysis.json`. These are scenario estimates, not actual airline costs or realized savings.
- Saved model/report artefacts include `models/baseline_rul_model_v2.pkl`, `models/anomaly_model.pkl`, `reports/model_card_baseline_v2.json`, `reports/anomaly_model_card.json`, `reports/forecasting/forecast_results*.json`, and `reports/explainability/rul_shap_summary.json`. Loader code also has a legacy RUL-model-card/artifact fallback.
- FD003 artifacts include `models/fd003_rul_selected_v1.joblib` and `models/fd003_anomaly_v1.joblib`. The shared top-bar count increased from 7 to 9 artifacts across FD001, FD002 and FD003; FD003 contributes these two artifacts and has no CondNorm entry.
- The project SRS records the FD001 RUL result as **MAE 13.49 cycles, RMSE 18.25 cycles, R² 0.807**. The UI must display values from the saved model card rather than hardcode these values.
- Forecasting reports saved baseline/backtest metrics (including MAE, RMSE and WAPE); anomaly reports thresholds/rates but have no defensible precision/recall labels; inventory and finance display saved pipeline calculations. Do not imply more certainty than the source reports support.
- SHAP includes global/local contributions and a consistency check; the project acceptance target is maximum absolute additivity error `< 1e-3`. Label SHAP contributions as correlation/association, not causation.
- Provenance must stay visible: NASA simulated vs. synthetic business data, units, relevant period, freshness, and clear missing/error states. Do not present synthetic business results as operational airline records.
- The dataset selector supports **FD001** (default), **FD002** and **FD003**. Three-way dispatch is implemented across Executive Overview, Data Explorer & Quality, Engine Health & RUL, Anomaly Analysis, Model Performance & Explainability, and Data Sources & Model Registry. FD002 and FD003 keep their distinct processing and evaluation boundaries.

## 6. Current UI/UX status, previous changes and known visual issues

The current worktree contains an in-progress AEROCORE OS dark command-center redesign: themed application shell, grouped sidebar navigation, shared top bar/status, page headers, KPI/chart panels, provenance and freshness indicators, and dashboard-wide changes across the nine views. The implementation uses Streamlit-native navigation and theme configuration with project-owned scoped CSS and Plotly chart helpers.

The current branch's latest dashboard-path commit is `f05522d` (“Agent host session … - baseline checkpoint”); the active redesign is **uncommitted**. The current uncommitted work includes the shared theme/chart layer and substantial page/component edits (details in §12). Do not assume the previous owner’s work is disposable or replace files wholesale.

**Known/verified visual risks (not a completed browser defect audit):**

1. Theme color values are not fully centralized: `theme.py` uses `#06101F` / `#00D9F5`, `.streamlit/config.toml` uses `#0B1220` / `#22D3EE`, `charts.py` defines its own colorway, and `components.py` retains several inline/legacy colors. Inspect rendered contrast and consistency before consolidating tokens.
2. `components.py` has both older generic helpers and newer AEROCORE components. Confirm actual page call sites before deleting or restyling a helper.
3. There is no captured, verified screenshot of the running current worktree in this handover. AppTest passing verifies script execution and structure, not visual fidelity, viewport behavior or browser accessibility.
4. The reference images include illustrative values and controls that are not backed by this application. These are reference-only and must not be presented as real functionality (details in §9).

No separate, reproducible list of confirmed visual defects was found in the inspected repository. Treat the above as items to validate, not proof of a runtime defect.

## 7. Manager reference screenshot requirements

Reference files:

- Manager-provided concept: `docs/design-reference/manager-gemini-reference.webp`
- Supplementary AEROCORE concept: `docs/design-reference/aerocore-final.webp`

Use the **dashboard area** of the manager reference as visual guidance: dark aviation-console shell, strong brand/sidebar hierarchy, clear active navigation, prominent page title and context, legible grouped metric cards, and bordered chart/content panels. The manager image is embedded in a Gemini/browser screenshot; do not reproduce the browser chrome.

The references are not product requirements for live operations and are not sources of truth for data. Do **not** copy their sample values, “telemetry stream active” status, anomaly/watchlist counts, fleet counts, cost/savings claims, or “Refresh Telemetry” / “Deploy Snapshot” controls. Do not add a plane/engine image or external asset unless it already exists locally and is appropriate. Keep the actual nine pages, actual artefact-driven values, provenance disclaimers, accessible text/table equivalents and responsive layout. Take genuine screenshots from the running app for review; state viewport and page in the handback.

## 8. Existing Streamlit AppTest and dashboard regression tests

Dashboard test files:

- `tests/test_dashboard.py`: loader/component checks; `streamlit.testing.v1.AppTest` smoke test for the app; invokes each of the nine `render()` functions and checks its heading; checks default page and callable views.
- `tests/test_dashboard_navigation.py`: view imports/render callables, nine registered title expectations, unique routes, `st.navigation` and sidebar position.
- `tests/test_dashboard_accessibility.py`: text alternatives, chart captions/data tables, units, empty states, actionable missing/error messages and provenance labels.
- `tests/test_dashboard_filters.py`: inventory/forecast filter matching and empty filter results.
- `tests/test_dashboard_freshness.py`: freshness timestamps and missing-file handling.
- `tests/test_dashboard_export.py`: CSV/PNG/HTML export controls, export metadata and end-to-end report file output.

**Baseline run in this worktree:**
`python -m pytest -q tests\test_dashboard.py tests\test_dashboard_navigation.py tests\test_dashboard_accessibility.py tests\test_dashboard_export.py tests\test_dashboard_filters.py tests\test_dashboard_freshness.py`
Result: **60 passed**, 148 NumPy/joblib deprecation warnings, in 37.62 seconds. These warnings were emitted from the installed joblib/NumPy combination; the tests passed. Re-run after UI changes and report the actual result.

## 9. Run and verify all nine pages

From the repository root in the project’s Python 3.13 environment:

```powershell
python -m streamlit run src/dashboard/app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`) and visit all nine routes: `/home`, `/eda`, `/rul`, `/anomaly`, `/forecasting`, `/inventory`, `/financial`, `/explainability`, `/provenance`. Check desktop and narrow viewport behavior, visible units/source badges, missing-artifact states, chart/table readability, and browser console/runtime errors. Do not use any refresh/deploy controls unless they exist and are backed by implemented behavior.

Run the full focused dashboard smoke/regression set (also exercises all nine page render functions through AppTest):

```powershell
python -m pytest -q tests\test_dashboard.py tests\test_dashboard_navigation.py tests\test_dashboard_accessibility.py tests\test_dashboard_export.py tests\test_dashboard_filters.py tests\test_dashboard_freshness.py
```

For a narrower app/page smoke check:

```powershell
python -m pytest -q tests\test_dashboard.py
```

## 10. Files Copilot may safely modify

Keep the change scoped to presentation:

- `src/dashboard/app.py` — only shell/layout/navigation presentation; retain all nine pages and their routes.
- `src/dashboard/theme.py`, `src/dashboard/components.py`, `src/dashboard/charts.py`.
- `src/dashboard/views/*.py` — only page presentation and UI interactions; keep service/data boundaries intact.
- `.streamlit/config.toml` and existing `src/dashboard/assets/` only for theme/local visual assets.
- Relevant tests under `tests/test_dashboard*.py` when needed to protect the UI behavior or accessibility requirements.

These files already contain uncommitted owner work. Inspect their diffs first and make additive, narrow edits. Do not format or rewrite unrelated files.

## 11. Files and behavior Copilot must not modify

- **Do not change FD001 or FD002**, their raw/processed data, source records, feature pipelines, training/evaluation, model outputs or model cards.
- Do not alter backend services, analytics, business rules, ingestion, persistence, model training, predictions or explainability implementation under `src/aviation_mro/`.
- Do not change `models/`, `reports/` generated/model artefacts, or `data/` inputs/outputs/database.
- Do not change dependency manifests (`pyproject.toml`, `requirements.txt`) without explicit approval; no new dependencies are expected for a visual redesign.
- Do not change authoritative requirements/provenance documentation (`docs/SRS.md`, `docs/DEVELOPER_HANDOFF.md`, `docs/DATA_SOURCES.md`) or the manager reference files.
- Do not modify, delete, move or overwrite existing `backup/`, `backup_frontend/`, `src/dashboard/assets/` contents, or other in-progress work unrelated to the approved UI task.
- Do not introduce fabricated KPIs, operational claims, fake live statuses/actions, or code that silently substitutes invented data when an artefact is absent.

## 12. Git branch and existing worktree changes

At inspection, the current branch is **`restructure`** and the worktree is dirty. Do not discard, stage, commit, merge, push or deploy these changes. Observed modified tracked files:

```text
pyproject.toml
requirements.txt
src/dashboard/app.py
src/dashboard/components.py
src/dashboard/views/anomaly.py
src/dashboard/views/eda.py
src/dashboard/views/executive.py
src/dashboard/views/explainability.py
src/dashboard/views/financial.py
src/dashboard/views/forecasting.py
src/dashboard/views/inventory.py
src/dashboard/views/provenance.py
src/dashboard/views/rul.py
tests/test_dashboard.py
```

Observed untracked paths:

```text
.streamlit/
backup/
backup_frontend/
docs/design-reference/
src/dashboard/assets/
src/dashboard/charts.py
src/dashboard/theme.py
```

The requested `docs/COPILOT_UI_HANDOVER.md` is also new. These paths reflect the inspection snapshot; re-check `git status --short` before and after any later work. Git reported line-ending conversion warnings for some modified files; do not normalize unrelated files.

## 13. Return-to-Kilo-Code instructions

When UI work is complete, stop and hand it back to Kilo Code for project-level integration/review. Provide:

1. A concise summary of UI/UX changes and the exact changed files.
2. The focused test command and its actual pass/fail count, including warnings or skipped checks.
3. Confirmation that all nine routes/pages render and any visual/browser checks performed; attach genuine screenshots and identify viewport/page.
4. Any unresolved visual issues, missing artefacts, accessibility concerns or changes requested outside the approved UI scope.
5. A fresh `git status --short` and diff summary so Kilo Code can distinguish pre-existing dirty changes from the UI handover.

Do not commit, merge, push, deploy, alter FD001/FD002, or proceed into backend/data/model work. Leave integration decisions and all remaining project responsibilities with Kilo Code.
