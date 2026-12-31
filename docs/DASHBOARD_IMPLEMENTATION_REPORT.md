# AEROCORE OS Streamlit UI/UX Handback

## Latest refinement: interactive analytics

This update makes the existing nine-page dashboard more useful for data
exploration while preserving the Streamlit architecture, dark theme, saved
metrics, backend services, model logic, datasets, and provenance. Controls
change the displayed saved data or comparison; no future forecasts, live
telemetry, anomaly diagnoses, or paired RUL predictions were added.

- **Shared charts and formatting:** standardized chart margins; added observed
  train/test sensor distributions and saved anomaly-threshold overlays; render
  missing/non-finite values as `N/A`; and format p-values in scientific
  notation.
- **Data Explorer & Quality:** select a sensor and switch between observed
  train/test distributions and cycle-mean analysis. Existing statistical
  evidence remains available with the sensor selector and formatted context.
- **Executive Overview:** filter the saved per-engine RUL error range and the
  anomaly-score dataset splits in the two-column analytical workspace.
- **Engine Health & RUL:** adjust error-histogram bins, inspect a selected
  engine's saved MAE, and choose the validation metric used for model
  comparison. No per-cycle prediction/truth plot is implied.
- **Anomaly Analysis:** select the score-distribution splits and see the saved
  decision threshold; flagged records remain explicitly unconfirmed review
  candidates.
- **Maintenance Forecasting:** select a saved forecast target and sort/limit
  per-series metrics. The historical chart and PNG export do not fabricate
  forecast curves.
- **Inventory Intelligence:** select the saved family valuation/turnover
  measure and export the detailed inventory records as CSV.
- **Financial Scenarios:** select among saved scenario measures and inspect
  the selected scenario's saved assumptions; the cost-breakdown CSV remains
  available.
- **Model Performance & Explainability:** select a validation metric for model
  comparison and limit the displayed feature-importance ranking.
- **Data Sources & Model Registry:** filter artifacts by availability and
  inspect report freshness and technical metadata.

### Latest visual and interaction QA

The fresh local preview at `http://localhost:8506` returned `HTTP 200 ok`.
Playwright/Chromium produced **72 screenshots** in
`reports/demo_screenshots/ui-interactive-refinement/`: top viewport, main
workspace, technical-detail, and stitched full-content captures for all nine
pages at **1536×864** and **1280×800**. The full-content captures account for
Streamlit's scrollable main container. Visual review covered both viewports
and representative Executive, EDA, RUL, explainability, and registry
workspace/technical views; the RUL comparison selector was also checked in
the fresh process after an older preview was found serving stale code.

All **18 page/viewport** combinations had **0 px** document and main-container
horizontal overflow. Playwright recorded no browser page errors. Nine
interaction checks passed: EDA sensor/analysis selection, RUL and
explainability metric selectors, anomaly split filtering, forecast-target
selection, inventory measure selection, financial scenario selection and
`cost_breakdown.csv` download, artifact-status filtering, and historical
demand PNG export.

### Latest quality gates

- Dashboard tests and AppTest selection: **68 passed**; 148 existing NumPy /
  joblib deprecation warnings.
- Ruff on `src/dashboard` and the six dashboard test modules: **passed**.
- Mypy on `src/dashboard`: **passed**, 16 source files.
- `git diff --check`: **passed**.

## FD003 Phase 5 dataset integration

The dashboard dataset selector supports FD001 (default), FD002 and FD003.
Explicit three-way dispatch covers Executive Overview, Data Explorer & Quality,
Engine Health & RUL, Anomaly Analysis, Model Performance & Explainability, and
Data Sources & Model Registry. FD003 adds two `.joblib` model artifacts; the
shared top-bar count increased from **7 to 9** across the supported datasets,
with no CondNorm entry for FD003.

The FD003 EDA view reads its saved report and companion tables. PNG plots under
`reports/eda_fd003/plots/` are optional; if that directory is absent, the view
continues without plots. FD003 anomaly output is presented as unsupervised
validation candidate scoring only, with no confirmed labels or established
precision/recall.

Files changed for this interactive refinement:

- `src/dashboard/charts.py`
- `src/dashboard/components.py`
- `src/dashboard/data_loader.py`
- `src/dashboard/views/executive.py`
- `src/dashboard/views/eda.py`
- `src/dashboard/views/rul.py`
- `src/dashboard/views/anomaly.py`
- `src/dashboard/views/forecasting.py`
- `src/dashboard/views/inventory.py`
- `src/dashboard/views/financial.py`
- `src/dashboard/views/explainability.py`
- `src/dashboard/views/provenance.py`
- `tests/test_dashboard.py`
- `tests/test_dashboard_accessibility.py`

Branch remains `restructure`; the worktree is dirty and includes prior,
unrelated changes. No commit, merge, push, or deployment was made. See the Git
status and historical pass notes below when returning the work to Kilo Code.

## Scope and implementation

This handback covers a presentation-only redesign of the existing nine-page
Streamlit dashboard, using
[`manager-gemini-reference.webp`](design-reference/manager-gemini-reference.webp)
as the visual guide. The dashboard now has a consistent dark-navy palette,
compact typography and spacing, branded sidebar, grouped navigation with
readable labels, a factual artifact-status bar, standardized KPI/chart/table
panels, and responsive page layouts. The current Executive Overview presents
three non-duplicated indicators with a dominant held-out error chart and
supporting artifact-derived summaries. The RUL and anomaly distributions
retain their underlying values and exports.

The reference's illustrative live telemetry and Refresh/Deploy controls were
not copied. The application reports its actual saved-artifact status and does
not claim live telemetry. No backend services, model logic, datasets,
pipelines, metrics, filters, exports, provenance, or ML artifacts were
intentionally changed. FD001 and FD002 work was not touched. No commit, merge,
push, or deployment was made.

## Current product UX / information-architecture pass

The latest pass reorganizes the nine views around a decision summary, a
primary analytical workspace, and secondary evidence. It preserves the
existing Python/Streamlit architecture and saved-data boundaries:

- **Executive Overview:** three distinct indicators, one dominant held-out
  RUL-error distribution, two supporting operational estimates, and detailed
  artifact provenance in an expander. Repeated model metrics and the prior
  plain insight list are not part of the primary view.
- **Data Explorer & Quality:** dataset/quality summary, then tabs for sensor
  comparison, dataset quality, statistical evidence, and findings/plots.
  Sensor selection drives the saved train/test comparison; detailed sensor
  lists and statistical tables are secondary.
- **Engine Health & RUL:** concise held-out metrics, an error-analysis
  workspace with engine drill-down, candidate-model comparison, and
  engineering notes/metadata in secondary tabs and expanders. Only saved
  per-engine error values are presented; no per-cycle predictions are
  inferred.
- **Anomaly Analysis:** threshold/candidate summary, then score distribution,
  flagged-observation explorer, per-engine rates, and threshold evidence in
  tabs. The score chart now shows saved medians and interquartile ranges.
  Candidates are explicitly not confirmed faults; attribution evidence and
  CSV export remain available.
- **Maintenance Forecasting:** target-specific MAE/RMSE/WAPE summary and
  historical-demand workspace with shop, family, and date controls. Baseline,
  per-series, and method details are secondary. WAPE ratios display in
  percent units; no future curve is fabricated.
- **Inventory Intelligence:** value/composition summary and family filter,
  with stock/reorder, slow-moving, and detailed evidence separated into tabs
  and expanders.
- **Financial Scenarios:** three non-duplicated summary indicators, with
  scenario comparison first and cost, operational detail, assumptions, and
  available sensitivity evidence separated. No sensitivity results are
  inferred when the saved report omits them.
- **Model Performance & Explainability:** saved test metrics first, with model
  comparison, global/local explanations, and technical metadata in tabs.
- **Data Sources & Model Registry:** source/artifact/report availability
  summary followed by source catalog, artifact registry, and reproducibility
  tabs. Fingerprints and model metadata remain accessible in supporting
  detail.

Shared Plotly presentation keeps the toolbar hidden until hover while
retaining interaction, and standardizes responsive chart sizing. The anomaly
median/IQR builder is presentation-only and consumes saved quantiles.

### Information-architecture pass QA (historical)

Chromium screenshots were recaptured after charts and registry tables finished
rendering. The screenshot directory is
`reports/demo_screenshots/ui-information-architecture/final/`. It contains
top-viewport, main-workspace, technical-detail, and main-content captures for
all nine pages at **1536×864** and **1280×800** (72 page captures total), plus
a registry-tab viewport capture at each size, six review contact sheets, and
`executive--1536x864--ia-before-after.png` comparing the prior four-KPI /
two-workspace layout with the current three-indicator / single-workspace view.
The Executive technical capture
opens its supporting-evidence expander; each other technical capture selects
the corresponding evidence/method/technical tab. Contact sheets provide a
quick visual review at both sizes. `visual-qa.json`,
`provenance-visual-qa.json`, and `interaction-qa.json` record route/render and
interaction checks.

All 18 route/viewport combinations returned HTTP 200, mounted the expected
workspace chart (or provenance tab), recorded no browser page errors, and
measured **0 px** document and main-container horizontal overflow. The
screenshots were inspected at top, workspace, and technical-detail views. The
forecast target, shop, and part-family controls updated the displayed
workspace; the Financial Scenarios cost-breakdown control downloaded
`cost_breakdown.csv`. Long content remains available in the full-content
captures and secondary sections.

### Information-architecture pass quality gates (historical)

- Dashboard/AppTest regression selection: **65 passed**; 148 existing NumPy /
  joblib deprecation warnings.
- Ruff on `src/dashboard` and the six dashboard test modules: **passed**.
- Mypy on `src/dashboard`: **passed**, 16 source files.
- `git diff --check`: **passed**.

This pass changed presentation in the nine `src/dashboard/views/*.py` pages
and `src/dashboard/charts.py`, and updated
`tests/test_dashboard_accessibility.py` for the reorganized Executive summary
and shared quantile chart behavior. No backend services, model logic,
training/inference pipelines, datasets, or ML artifacts were intentionally
modified.

Current IA-pass files:

- `src/dashboard/charts.py`
- `src/dashboard/views/executive.py`
- `src/dashboard/views/eda.py`
- `src/dashboard/views/rul.py`
- `src/dashboard/views/anomaly.py`
- `src/dashboard/views/forecasting.py`
- `src/dashboard/views/inventory.py`
- `src/dashboard/views/financial.py`
- `src/dashboard/views/explainability.py`
- `src/dashboard/views/provenance.py`
- `tests/test_dashboard_accessibility.py`
- `docs/COPILOT_UI_HANDBACK.md`

## Prior product-level visual pass (historical)

The latest pass preserved the existing AEROCORE design system and added
business-oriented workspace layouts rather than introducing a replacement
framework or visual architecture:

- **Executive Overview:** kept the portfolio KPIs and compact status surface,
  replaced the crowded planning section with two engine-health panels,
  `RUL test error across engines`, and `Anomaly score by split`, then
  standardized inventory, financial, insight, and provenance sections.
- **Data Explorer & Quality:** retained every saved EDA finding and sensor
  category; promoted compact KPIs and quality checks, grouped sensor chips,
  and moved dense distribution, trend, correlation, statistical-test,
  interactive-sensor, and saved-plot details into organized expandable evidence
  panels.
- **Engine Health & RUL:** made test metrics, candidate-model comparison,
  per-engine error inspection, saved artifact metadata, and model-card notes
  the primary workspace hierarchy while keeping the complete engine table and
  CSV export.
- **Anomaly Analysis:** standardized the threshold/KPI summary, added a mean
  score chart by split, retained the full per-engine distribution, and
  compacted flagged-observation sensor attributions behind a useful engine
  filter and table export.
- **Maintenance Forecasting:** separated backtest metrics from historical
  series, added the missing date-range control, and explicitly states that the
  saved report contains backtest scores rather than future forecast points.
- **Inventory Intelligence:** consolidated overview, valuation, stockout risk,
  slow-moving inventory, replenishment filters, and scenario detail into
  clearer chart, tab, and metadata surfaces.
- **Financial Scenarios:** promoted the total annual estimate and cost-family
  KPIs, grouped cost breakdown, operations detail, scenarios, and model/KPI
  assumptions into tabs, and retained CSV/HTML exports.
- **Model Performance & Explainability:** added model-evaluation KPIs and
  candidate-model comparison above the SHAP methodology, global importance,
  and selected-engine contribution evidence.
- **Data Sources & Model Registry:** converted provenance content into compact
  source cards and metadata, and presented model artifact status and registry
  details without wide repeated text blocks.

The redesign continues to use only existing JSON reports, Parquet datasets,
model artifacts, and saved charts. No new forecast points or future telemetry
were invented. Anomaly flags remain unsupervised candidates, SHAP remains
association-based, and all synthetic financial and MRO values remain labeled.

## Previous visual-quality pass (historical)

This pass refined the existing design system without replacing the dashboard
architecture:

- **Data Explorer & Quality:** condensed dataset/quality status into scannable
  KPI and validation cards; grouped informative, constant, and near-constant
  sensors as chips; organized the distribution-shift, statistical-test, and
  exploratory findings; and arranged saved plots in a two-column layout.
  Findings and full statistical interpretations remain available.
- **Executive Overview:** replaced the plain insight list with
  artifact-derived insight cards; presented freshness/provenance in compact
  panels; and widened the forecasting, inventory, and financial summaries.
  Existing saved values and model details remain unchanged.
- **Other views:** standardized freshness spacing across all nine pages;
  presented the anomaly test-engine summary as cards; kept financial
  calculation formulas available in an expander; showed repository-relative
  model paths while retaining full paths in exports; and spaced CamelCase
  model names in compact UI labels.
- **Shared UI:** added reusable insight, sensor-group, quality-check, and
  finding components and their matching theme styles.

Playwright/Chromium verified all nine routes at **1536×864** and **1280×800**.
Each route returned HTTP 200, expected charts mounted, no browser page errors
were recorded, and document-level horizontal overflow was **0 px**. Full-page
captures were reviewed from top through bottom. Forecast-target filtering
updated the metrics and per-series table to Labour-Hour Demand. The financial
CSV export downloaded `cost_breakdown.csv` (193 bytes).

The latest product-level browser pass added **1920×1080** evidence. A 108-image
set was captured locally in
`reports/demo_screenshots/ui-product-redesign/after/`, with four views per page
per viewport: `viewport`, `middle`, `bottom`, and `fullpage`. All nine routes
returned HTTP 200 at 1536×864, 1280×800, and 1920×1080. Document-level
horizontal overflow was 0 px in the completed viewport measurements. The
top, middle, and bottom captures were produced for long pages, and Streamlit's
nested main-area scrolling was respected rather than assumed to be document
scrolling.

The final screenshot set contains viewport and full-page captures for every
page at both target sizes (36 PNGs total). Files are in
`reports/demo_screenshots/ui-final-quality/after/` and use this pattern:
`<page>--<width>x<height>--<viewport|fullpage>.png`, where `<page>` is
`executive`, `eda`, `rul`, `anomaly`, `forecasting`, `inventory`, `financial`,
`explainability`, or `provenance`. The reliable Executive Overview comparison
is `reports/demo_screenshots/ui-redesign/executive-before-final-redesign-1536x864.png`
before and `reports/demo_screenshots/ui-final-quality/after/executive--1536x864--viewport.png`
after. PNGs are ignored by Git and remain local to this workspace.

At 1280 px, wide native Streamlit dataframes (notably the model registry) can
require horizontal scrolling inside the table; their full values remain
available, but Streamlit does not automatically wrap all columns to the
viewport width. Document-level horizontal overflow remains zero.

Final quality gates:

- Dashboard tests: **63 passed**; 148 existing NumPy/joblib deprecation
  warnings.
- Ruff: passed on the dashboard and related dashboard-test files.
- Mypy: passed on `src/dashboard` (16 source files).
- `git diff --check`: passed.

The browser preview used for this QA is `http://127.0.0.1:8504`; the
pre-existing `8503` process was left untouched.

The final refinement touched `src/dashboard/components.py`,
`src/dashboard/theme.py`, all nine files in `src/dashboard/views/`, and
`tests/test_dashboard_accessibility.py`. This handback was updated with the
results. The existing worktree remains dirty; review the Git status below
before integrating.

## Application pages

The existing page architecture remains in `src/dashboard/app.py`, which
registers and navigates to these views:

| Dashboard page | Implementation |
| --- | --- |
| Executive Overview | `src/dashboard/views/executive.py` |
| Data Explorer & Quality | `src/dashboard/views/eda.py` |
| Engine Health & RUL | `src/dashboard/views/rul.py` |
| Anomaly Analysis | `src/dashboard/views/anomaly.py` |
| Maintenance Forecasting | `src/dashboard/views/forecasting.py` |
| Inventory Intelligence | `src/dashboard/views/inventory.py` |
| Financial Scenarios | `src/dashboard/views/financial.py` |
| Model Performance & Explainability | `src/dashboard/views/explainability.py` |
| Data Sources & Model Registry | `src/dashboard/views/provenance.py` |

Shared presentation responsibilities:

- `src/dashboard/theme.py` defines the CSS, colors, typography, spacing, and
  responsive rules.
- `src/dashboard/components.py` provides shared page headers, status/source
  badges, KPI cards, tables, chart panels, and provenance notices.
- `src/dashboard/charts.py` applies shared Plotly styling and provides chart
  builders, including distribution histograms.
- The page views continue to call the existing dashboard services and read
  existing local data/model artifacts. This work changed chart/layout
  presentation only; check each page's existing service calls for its
  authoritative data and provenance.

## Initial redesign visual acceptance (historical; see final pass above)

The redesign was checked against the manager reference at 1536×864, with the
Executive Overview also checked at 1280×800 and 1920×1080.

| Acceptance item | Result |
| --- | --- |
| AEROCORE OS branding appears at the top of the sidebar | Pass |
| Navigation has readable full labels and all nine pages are reachable | Pass |
| Compact top status uses actual saved-artifact status, not fabricated live metrics | Pass |
| Shared dark-navy styling, KPI cards, chart panels, tables, and filters | Pass |
| Executive Overview avoids decorative hero imagery and crowded engine-level plots | Pass |
| All nine pages navigate and render without Streamlit page exceptions | Pass |
| No horizontal overflow on all pages at 1536×864; Executive at 1280×800 and 1920×1080 | Pass |
| Forecast target filter interaction | Pass; selected Labour-Hour Demand |
| CSV export interaction | Pass; downloaded `cost_breakdown.csv` |

Screenshots are in `reports/demo_screenshots/ui-redesign/`:

| Page / comparison | Screenshot |
| --- | --- |
| Executive Overview — before, 1536×864 | `executive-before-final-redesign-1536x864.png` |
| Executive Overview — after, 1536×864 | `executive-after-final-redesign-1536x864.png` |
| Executive Overview — after, 1280×800 | `executive-after-final-redesign-1280x800.png` |
| Executive Overview — after, 1920×1080 | `executive-after-final-redesign-1920x1080.png` |
| Data Explorer & Quality, 1536×864 | `eda-after-final-redesign-1536x864.png` |
| Engine Health & RUL, 1536×864 | `rul-after-final-redesign-1536x864.png` |
| Anomaly Analysis, 1536×864 | `anomaly-after-final-redesign-1536x864.png` |
| Maintenance Forecasting, 1536×864 | `forecasting-after-final-redesign-1536x864.png` |
| Inventory Intelligence, 1536×864 | `inventory-after-final-redesign-1536x864.png` |
| Financial Scenarios, 1536×864 | `financial-after-final-redesign-1536x864.png` |
| Model Performance & Explainability, 1536×864 | `explainability-after-final-redesign-1536x864.png` |
| Data Sources & Model Registry, 1536×864 | `provenance-after-final-redesign-1536x864.png` |

PNG files are ignored by the repository's `*.png` rule. The screenshots are
available in this workspace but are not tracked by Git.

## Files changed in the initial visual redesign (historical)

- `.streamlit/config.toml`
- `src/dashboard/app.py`
- `src/dashboard/theme.py`
- `src/dashboard/components.py`
- `src/dashboard/charts.py`
- `src/dashboard/views/executive.py`
- `src/dashboard/views/eda.py`
- `src/dashboard/views/anomaly.py`
- `src/dashboard/views/rul.py`
- `tests/test_dashboard_accessibility.py`
- `tests/test_dashboard_navigation.py`
- `docs/COPILOT_UI_HANDBACK.md`

The worktree was already dirty before this redesign. The status includes
pre-existing changes to other dashboard views, tests, project manifests, and
untracked materials. The list above describes the UI files touched for this
redesign, not a clean-branch diff; inspect the actual Git diff before
integrating.

## Previous verification record (historical)

- Dashboard tests: **62 passed**; 148 existing NumPy/joblib deprecation
  warnings.
- Ruff on the changed dashboard and related test files: **passed**.
- Mypy on `src/dashboard`: **passed**.
- `git diff --check`: **passed**.
- Playwright/Chromium: nine routes captured at 1536×864; Executive Overview
  captured at 1280×800 and 1920×1080; no page errors or horizontal overflow;
  filter and CSV-export smoke tests passed.

From the repository root, run:

```powershell
python -m streamlit run src/dashboard/app.py --server.port 8501
python -m pytest -q tests/test_dashboard.py tests/test_dashboard_navigation.py tests/test_dashboard_accessibility.py tests/test_dashboard_export.py tests/test_dashboard_filters.py tests/test_dashboard_freshness.py
python -m ruff check src/dashboard tests/test_dashboard.py tests/test_dashboard_navigation.py tests/test_dashboard_accessibility.py tests/test_dashboard_export.py tests/test_dashboard_filters.py tests/test_dashboard_freshness.py
python -m mypy src/dashboard
```

## UI-only follow-up boundaries

For further UI work, limit edits to dashboard presentation: the shared theme,
components, chart styling, navigation presentation, and page layout. Preserve
each view's data/service calls, calculations, filter behavior, downloads,
metrics, and provenance.

Do not change backend services, model/training/inference logic, pipelines,
datasets or model artifacts; do not touch FD001/FD002 worktrees; and do not
replace unrelated dirty files or alter project dependencies as part of a
visual-only change.

## Git state and return to Kilo Code

- Branch: `restructure`, tracking `origin/restructure`.
- No commit, merge, push, or deployment was made.
- The worktree remains dirty. Review `git status --short --branch` and the
  complete diff before integration; preserve all pre-existing worktree
  changes.

Status snapshot at handback:

```text
## restructure...origin/restructure
 M pyproject.toml
 M requirements.txt
 M src/dashboard/app.py
 M src/dashboard/components.py
 M src/dashboard/views/anomaly.py
 M src/dashboard/views/eda.py
 M src/dashboard/views/executive.py
 M src/dashboard/views/explainability.py
 M src/dashboard/views/financial.py
 M src/dashboard/views/forecasting.py
 M src/dashboard/views/inventory.py
 M src/dashboard/views/provenance.py
 M src/dashboard/views/rul.py
 M tests/test_dashboard_accessibility.py
 M tests/test_dashboard_navigation.py
?? .streamlit/
?? backup/
?? backup_frontend/
?? docs/COPILOT_UI_HANDBACK.md
?? docs/COPILOT_UI_HANDOVER.md
?? docs/design-reference/
?? reports/demo_screenshots/
?? src/dashboard/assets/
?? src/dashboard/charts.py
?? src/dashboard/theme.py
```

The project manifests, app/shared components, navigation tests, Streamlit
configuration, backup folders, assets, and earlier handover/design materials
were already dirty before this IA pass. Preserve those existing changes and
review them separately; do not clean or revert them as part of handback.

Return this workspace to Kilo Code with this document and the local screenshot
directory. Ask Kilo Code to review and integrate only the intended dashboard
presentation changes, preserve unrelated working changes, rerun the listed
checks, and leave Git history and deployment actions untouched unless
separately authorized.

## Remaining limitations

- Streamlit's layout primitives and native controls cannot exactly reproduce
  every pixel and interaction in the custom manager mockup.
- Wide native dataframe tables retain their internal horizontal scroll at
  1280 px; Streamlit controls column sizing and wrapping.
- Data is based on the existing saved artifacts; there is no live telemetry.
- Streamlit lazy-mounting and nested scrolling can make some full-page or
  cold-load screenshots temporarily omit a lower chart until the page has
  settled; capture scripts wait for Plotly mounting and recheck stable main-
  area height.
- Plotly components took about four seconds to mount on a cold Chromium page
  load in this environment. Screenshots were captured only after the chart
  components appeared; no browser page errors were observed.
- The existing dashboard tests emit NumPy/joblib deprecation warnings; they
  did not fail the run.
