"""Maintenance Forecasting page (synthetic MRO demand).

Renders the seasonal-naive baseline results for three forecast targets:
demand_count (work-order counts), labour_hours, and maintenance_expenditure.
Lets the user inspect the synthetic weekly data for a chosen shop/family series.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard import components as ui
from dashboard import data_loader as dl

TARGET_LABELS = {
    "demand_count": "Work-Order Counts",
    "labour_hours": "Labour-Hour Demand",
    "maintenance_expenditure": "Maintenance Expenditure",
}

TARGET_UNITS = {
    "demand_count": "work orders / week",
    "labour_hours": "labour hours / week",
    "maintenance_expenditure": "currency / week",
}


def _render_metrics(res: dict[str, Any], target_column: str) -> None:
    label = TARGET_LABELS.get(target_column, target_column)
    test = res.get("test_aggregate", {}) or {}
    seasonal = test.get("seasonal_naive", {}) or {}
    unit = TARGET_UNITS.get(target_column, "")
    ui.kpi_row(
        [
            {
                "label": f"Test MAE ({unit})",
                "value": ui.fmt_num(seasonal.get("mae", 0.0), 2),
            },
            {
                "label": f"Test RMSE ({unit})",
                "value": ui.fmt_num(seasonal.get("rmse", 0.0), 2),
            },
            {
                "label": "Test WAPE (%)",
                "value": ui.fmt_pct(float(seasonal.get("wape", 0.0) or 0.0) * 100, 1),
            },
        ]
    )
    st.caption(
        f"Seasonal-naive baseline · Period (weeks): "
        f"{res.get('selected_seasonal_period', '—')} · {label}"
    )


def _render_seasonal_candidates(res: dict[str, Any]) -> None:
    cands = res.get("seasonal_candidates", {}) or {}
    if not cands:
        return
    ui.section("Seasonal Period Selection")
    rows = [
        {
            "Period": period,
            "MAE": round(c.get("mae", 0.0), 3),
            "RMSE": round(c.get("rmse", 0.0), 3),
            "WAPE (%)": round(c.get("wape", 0.0) * 100, 1),
            "Better than Naive": "Yes" if c.get("better_than_naive") else "No",
            "Selected": "Yes" if str(period) == str(res.get("selected_seasonal_period")) else "",
        }
        for period, c in cands.items()
        if isinstance(c, dict)
    ]
    ui.data_table(rows)


def _render_per_series(res: dict[str, Any], target_column: str) -> None:
    per = res.get("per_series_test_results", {}) or {}
    if not per:
        return
    ui.section(f"Per-Series Test Results — {TARGET_LABELS.get(target_column, target_column)}")
    rows = []
    for series, models in per.items():
        seasonal = models.get("seasonal_naive", {}) or {}
        naive = models.get("naive", {}) or {}
        rows.append(
            {
                "Series": series,
                "Seasonal MAE": round(seasonal.get("mae", 0.0), 2),
                "Seasonal WAPE (%)": round(seasonal.get("wape", 0.0) * 100, 1),
                "Naive MAE": round(naive.get("mae", 0.0), 2),
                "Coverage": round(seasonal.get("empirical_coverage", 0.0), 3),
            }
        )
    metric_names = [
        "Seasonal MAE",
        "Seasonal WAPE (%)",
        "Naive MAE",
        "Coverage",
    ]
    selected_metric = st.selectbox(
        "Rank series by",
        metric_names,
        key=f"fc_series_metric_{target_column}",
    )
    display_count = st.slider(
        "Series to display",
        min_value=5,
        max_value=max(5, min(30, len(rows))),
        value=min(12, max(5, len(rows))),
        key=f"fc_series_count_{target_column}",
    )
    sorted_rows = sorted(
        rows,
        key=lambda row: float(row[selected_metric]),
        reverse=selected_metric == "Coverage",
    )
    ui.data_table(sorted_rows[:display_count])
    if rows:
        import pandas as pd

        df = pd.DataFrame(sorted_rows)
        safe_name = target_column.replace(" ", "_")
        ui.csv_export_button(df, f"per_series_forecast_{safe_name}.csv")
        ui.export_section(
            {f"per_series_forecast_{safe_name}": df},
            f"forecasting_per_series_{safe_name}",
            source_lineage="Synthetic MRO weekly demand (seed=42)",
            synthetic=True,
            label=f"Export per-series forecast ({target_column})",
        )


def _render_demand_chart(target_column: str) -> None:
    ui.section(f"Weekly history · {TARGET_LABELS.get(target_column, target_column)} · synthetic")
    df = dl.load_maintenance_demand()
    if df is None or df.empty:
        st.info("maintenance_demand.parquet not available.")
        return
    if target_column not in df.columns:
        st.warning(f"Column '{target_column}' not found in demand dataset.")
        return
    shops = sorted(df["shop_id"].unique())
    families = sorted(df["part_family"].unique())
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    with ui.AeroFilterBar():
        col_shop, col_fam, col_dates = st.columns([1, 1, 1.6])
        with col_shop:
            shop = st.selectbox("Shop", shops, key=f"fc_shop_{target_column}")
        with col_fam:
            family = st.selectbox("Part family", families, key=f"fc_fam_{target_column}")
        with col_dates:
            selected_dates = st.date_input(
                "Date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key=f"fc_dates_{target_column}",
            )
    sub = df[(df["shop_id"] == shop) & (df["part_family"] == family)].copy()
    sub = sub.sort_values("date")
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
        sub = sub[
            (sub["date"] >= pd.Timestamp(start_date)) & (sub["date"] <= pd.Timestamp(end_date))
        ]
    else:
        ui.AeroEmptyState("Select both a start and end date to display this series.")
        return
    if sub.empty:
        ui.AeroEmptyState("No weekly observations match the selected filters.")
        return
    unit = TARGET_UNITS.get(target_column, "")
    st.caption(
        f"{shop} / {family} · {len(sub)} observed weeks · "
        f"mean {sub[target_column].mean():,.2f} {unit} · "
        f"peak {sub[target_column].max():,.2f} {unit}"
    )
    ui.AeroChartPanel(
        title=f"Observed weekly series · {shop} / {family}",
        description=(
            f"Historical {TARGET_LABELS.get(target_column, target_column).lower()} "
            "from the selected synthetic series."
        ),
        render_fn=lambda d: charts.render(
            charts.line_chart(
                f"Historical {TARGET_LABELS.get(target_column, target_column)} — {shop} / {family}",
                d["date"].tolist(),
                [float(v) for v in d[target_column].tolist()],
                x_title="Date",
                y_title=unit,
                height=380,
            )
        ),
        df=sub,
        caption=(
            f"Each point shows observed {target_column} for one week. Unit: {unit}. "
            "Forecast-point values are not included in the saved results."
        ),
        show_table=False,
    )

    # PNG export for the demand chart.
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot(sub["date"], sub[target_column], marker="o")
        ax.set_xlabel("Date")
        ax.set_ylabel(target_column.replace("_", " ").title())
        ax.set_title(
            f"Weekly {TARGET_LABELS.get(target_column, target_column)} — {shop} / {family}"
        )
        fig.autofmt_xdate()
        ui.png_export_button(
            fig,
            f"demand_chart_{target_column}_{shop}_{family}.png",
            label="Export demand chart PNG",
        )
        plt.close(fig)
    except Exception as exc:
        st.warning(f"PNG chart export is unavailable: {exc}")


def render() -> None:
    """Render the Maintenance Forecasting page."""
    ui.AeroCommandHeader(
        title="Maintenance Forecasting",
        subtitle="Seasonal-naive baselines for synthetic weekly maintenance workload",
        source_kinds=["synthetic_mro"],
        status="Dataset status: Synthetic MRO (seed=42)",
    )

    with ui.AeroFilterBar():
        target_column = st.selectbox(
            "Forecast target",
            options=list(TARGET_LABELS.keys()),
            format_func=lambda c: TARGET_LABELS[c],
            key="fc_target",
        )

    res = dl.load_forecast_results(target_column=target_column)
    if res is None:
        ui.missing_artifact(
            "forecast results",
            f"reports/forecasting/forecast_results_{target_column}.json",
        )
        return

    _render_metrics(res, target_column)
    split = res.get("split", {}) or {}
    st.caption(
        f"{res.get('n_series', '—')} saved shop/family series · "
        f"{res.get('forecast_horizon', '—')}-week backtest horizon"
    )
    st.caption(
        "Historical observations only: saved backtests contain scores, not future "
        "point predictions. No forecast curve is inferred."
    )
    history_tab, evidence_tab, method_tab = st.tabs(
        ["Historical demand", "Baseline & series evidence", "Method and limitations"]
    )
    with history_tab:
        _render_demand_chart(target_column)
    with evidence_tab:
        _render_seasonal_candidates(res)
        _render_per_series(res, target_column)
        validation = res.get("validation_aggregate", {}) or {}
        if validation:
            with st.expander("Validation-set baseline comparison", expanded=False):
                ui.data_table(
                    [
                        {
                            "Model": name,
                            "MAE": round(metrics.get("mae", 0.0), 3),
                            "RMSE": round(metrics.get("rmse", 0.0), 3),
                            "WAPE (%)": round(metrics.get("wape", 0.0) * 100, 1),
                        }
                        for name, metrics in validation.items()
                        if isinstance(metrics, dict)
                    ]
                )
    with method_tab:
        ui.AeroMetadataGrid(
            [
                {
                    "label": "Forecast horizon",
                    "value": res.get("forecast_horizon", "—"),
                    "detail": "Weeks",
                },
                {
                    "label": "Test window",
                    "value": split.get("test_weeks", "—"),
                    "detail": "Weekly index in the backtest",
                },
                {
                    "label": "Validation window",
                    "value": split.get("validation_weeks", "—"),
                    "detail": "Weekly index in the backtest",
                },
                {
                    "label": "Selected period",
                    "value": res.get("selected_seasonal_period", "—"),
                    "detail": "Seasonal-naive weeks",
                },
            ],
            columns=4,
        )
        ui.freshness_badge(
            dl.REPORTS_DIR / "forecasting" / f"forecast_results_{target_column}.json",
            f"Forecast results freshness ({target_column})",
        )
        ui.limitations_box(res.get("limitations", []) or [])
    ui.AeroProvenanceFooter(
        [
            "Sources: NASA C-MAPSS FD001 (simulated) + Synthetic MRO (seed=42)",
            "All business figures are synthetic and not real airline records.",
        ]
    )
