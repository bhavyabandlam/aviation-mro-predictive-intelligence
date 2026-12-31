"""Executive Overview view for the AEROCORE OS analytics workspace.

Aggregates headline results from Sections 9.1-9.6 into a single landing
screen. All figures are read from saved artefacts; missing artefacts are
reported rather than estimated.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from dashboard import charts, cockpit
from dashboard import components as ui
from dashboard import data_loader as dl


def _build_rul_summary(card: dict[str, Any] | None) -> dict[str, Any]:
    if not card:
        return {"available": False}
    test = card.get("test_metrics", {}) or {}
    return {
        "available": True,
        "best_model": card.get("best_model", "n/a"),
        "n_features": card.get("n_features"),
        "test_mae": test.get("mae"),
        "test_rmse": test.get("rmse"),
        "test_r2": test.get("r2"),
        "per_engine_mae": card.get("test_per_engine_errors", {}) or {},
    }


def _build_anomaly_summary(card: dict[str, Any] | None) -> dict[str, Any]:
    if not card:
        return {"available": False}
    test = card.get("test_flagged_summary", {}) or {}
    dist = card.get("score_distributions", {}) or {}
    return {
        "available": True,
        "test_rate": test.get("anomaly_rate"),
        "test_flagged": test.get("n_flagged"),
        "test_total": test.get("n_total"),
        "score_dist": dist,
    }


def _build_forecast_summary(res: dict[str, Any] | None) -> dict[str, Any]:
    if not res:
        return {"available": False}
    test = res.get("test_aggregate", {}) or {}
    seasonal = test.get("seasonal_naive", {}) or {}
    return {
        "available": True,
        "selected_period": res.get("selected_seasonal_period"),
        "n_series": res.get("n_series"),
        "test_mae": seasonal.get("mae"),
        "test_rmse": seasonal.get("rmse"),
        "test_wape": seasonal.get("wape"),
    }


def _build_inventory_summary(inv: dict[str, Any] | None) -> dict[str, Any]:
    if not inv:
        return {"available": False}
    valuation = inv.get("valuation_summary", {}) or {}
    by_family = valuation.get("by_family", []) or []
    return {
        "available": True,
        "n_parts": (inv.get("metadata", {}) or {}).get("n_parts"),
        "total_value": valuation.get("total_inventory_value"),
        "by_family": by_family,
    }


def _build_financial_summary(fin: dict[str, Any] | None) -> dict[str, Any]:
    if not fin:
        return {"available": False}
    kpis = fin.get("financial_kpis", {}) or {}
    cb = kpis.get("cost_breakdown", {}) or {}
    return {
        "available": True,
        "total_cost": cb.get("total_maintenance_cost"),
        "breakdown": {
            k: cb.get(k)
            for k in ("labor_cost", "parts_cost", "downtime_cost", "holding_cost", "stockout_cost")
            if cb.get(k) is not None
        },
    }


def _render_fd003_portfolio() -> None:
    """Render FD003 held-out RUL results and validation-only anomaly candidates."""
    rul_card = dl.load_fd003_rul_model_card()
    test_eval = dl.load_fd003_official_test_eval()
    anomaly_card = dl.load_fd003_anomaly_model_card()
    anomaly_per_engine = dl.load_fd003_anomaly_per_engine()

    test_evaluation = test_eval or {}
    metrics = test_evaluation.get("selected_model_metrics", {}) or {}
    if metrics:
        ui.kpi_row(
            [
                {
                    "label": "Official test MAE",
                    "value": f"{ui.fmt_num(metrics.get('mae'), 2)} cycles",
                },
                {
                    "label": "Official test RMSE",
                    "value": f"{ui.fmt_num(metrics.get('rmse'), 2)} cycles",
                },
                {"label": "Official test R²", "value": ui.fmt_num(metrics.get("r2"), 3)},
                {
                    "label": "Test engines",
                    "value": str(test_evaluation.get("n_test_engines", "—")),
                },
            ]
        )
    else:
        ui.AeroEmptyState("FD003 official test metrics are unavailable.")

    ui.section("FD003 RUL validation comparison")
    comparison = (rul_card or {}).get("cv_summary", []) or []
    if comparison:
        ui.data_table(
            [
                {
                    "Model": item.get("model", "—"),
                    "Scaling": item.get("scaling", "—"),
                    "sensor_10 included": item.get("include_sensor_10", "—"),
                    "CV RMSE": ui.fmt_num(item.get("mean_cv_rmse"), 3),
                    "CV MAE": ui.fmt_num(item.get("mean_cv_mae"), 3),
                    "CV R²": ui.fmt_num(item.get("mean_cv_r2"), 3),
                }
                for item in comparison
                if isinstance(item, dict)
            ]
        )
        st.caption(
            "Grouped engine-level CV; selected RandomForest configuration: no scaling, "
            "sensor_10 dropped."
        )
    else:
        ui.AeroEmptyState("FD003 grouped-CV comparison is unavailable.")

    ui.section("Validation-only anomaly candidates")
    validation = anomaly_card or {}
    candidate_count = validation.get("validation_candidates")
    validation_rows = validation.get("validation_rows")
    candidate_rate = validation.get("validation_candidate_rate")
    if candidate_count is not None and validation_rows:
        ui.kpi_row(
            [
                {
                    "label": "Validation candidates",
                    "value": (
                        f"{ui.fmt_num(candidate_count, 0)} / {ui.fmt_num(validation_rows, 0)}"
                    ),
                    "helper": (
                        f"{ui.fmt_pct(float(candidate_rate or 0) * 100, 2)} of validation rows"
                    ),
                }
            ]
        )
    else:
        ui.AeroEmptyState("FD003 validation anomaly candidate metrics are unavailable.")
    if anomaly_per_engine is not None and not anomaly_per_engine.empty:
        ui.data_table(
            [
                {str(key): value for key, value in row.items()}
                for row in anomaly_per_engine.to_dict(orient="records")
            ]
        )
    else:
        st.info("FD003 per-engine validation candidate rates are unavailable.")
    st.caption(
        "Unsupervised validation candidates only; there are no confirmed anomaly labels, "
        "precision/recall is not established, and anomaly detection was not evaluated "
        "on the official test set."
    )

    with st.expander("FD003 evidence freshness & evaluation boundaries", expanded=False):
        freshness_items = [
            (dl.REPORTS_DIR / "model_card_fd003_rul.json", "FD003 RUL model card"),
            (
                dl.REPORTS_DIR / "fd003_rul_official_test_evaluation.json",
                "FD003 official test evaluation",
            ),
            (
                dl.REPORTS_DIR / "model_card_fd003_anomaly.json",
                "FD003 anomaly model card",
            ),
        ]
        ui.AeroMetadataGrid(
            [
                {
                    "label": label,
                    "value": dl.artefact_freshness(path) or "Unknown",
                    "detail": "Saved report modification time · UTC",
                }
                for path, label in freshness_items
            ],
            columns=3,
        )
        ui.limitations_box(
            [
                (
                    "FD003 is a simulated, single-operating-condition benchmark with two fault "
                    "modes; slope clusters are exploratory descriptions, not confirmed fault-mode "
                    "labels."
                ),
                "The selected RUL model is a RandomForest with no scaling and sensor_10 dropped.",
                "The NASA asymmetric score is not reported for FD003.",
                (
                    "Anomaly scores are unsupervised validation candidates only; no confirmed "
                    "labels or precision/recall are available, and the official test set was not "
                    "evaluated for anomaly detection."
                ),
                (
                    "These results are saved analytics, not live telemetry or an airworthiness "
                    "determination."
                ),
            ],
            title="FD003 evaluation boundaries",
        )


def _render_fd002_portfolio() -> None:
    """Render saved FD002 portfolio metrics and supporting evidence."""
    rul_card = dl.load_fd002_rul_model_card()
    test_eval = dl.load_fd002_official_test_eval()
    anom_card = dl.load_fd002_anomaly_model_card()
    anom_per_engine = dl.load_fd002_anomaly_per_engine()
    forecast = _build_forecast_summary(dl.load_forecast_results())
    inventory = _build_inventory_summary(dl.load_inventory_analysis())
    financial = _build_financial_summary(dl.load_financial_analysis())

    summary_facts: list[dict[str, Any]] = []
    if test_eval:
        summary_facts.append(
            {
                "label": "RUL official test MAE",
                "value": f"{ui.fmt_num(test_eval.get('mae', 0.0), 2)} cycles",
                "helper": (
                    f"RMSE {ui.fmt_num(test_eval.get('rmse', 0.0), 2)} · "
                    f"R² {ui.fmt_num(test_eval.get('r2', 0.0), 3)} · "
                    f"{test_eval.get('n_test_engines', '—')} engines"
                ),
            }
        )
    if anom_card:
        val_stats = anom_card.get("validation_stats", {}) or {}
        summary_facts.append(
            {
                "label": "Anomaly candidates (val)",
                "value": (
                    f"{val_stats.get('n_anomaly_candidates', 0):,} / {val_stats.get('n_rows', 0):,}"
                ),
                "helper": (
                    f"{ui.fmt_pct((val_stats.get('anomaly_rate') or 0) * 100, 2)} "
                    "of validation rows (test not evaluated)"
                ),
            }
        )
    if forecast["available"]:
        summary_facts.append(
            {
                "label": "Forecast test WAPE",
                "value": ui.fmt_pct(float(forecast["test_wape"] or 0.0) * 100, 1),
                "helper": f"Seasonal-naive · {forecast['n_series']} synthetic series",
            }
        )
    if summary_facts:
        ui.kpi_row(summary_facts)
    else:
        ui.AeroEmptyState("No saved FD002 executive summary metrics are available.")

    ui.section("Executive analytics")
    performance_col, anomaly_col = st.columns([1.15, 1], gap="medium")
    with performance_col:
        comparison = (rul_card or {}).get("model_comparison", []) or []
        if comparison:
            comp_df = pd.DataFrame(
                [
                    {
                        "Model": ui.fmt_model_name(item.get("name", "")),
                        "Val RMSE (cycles)": round(float(item.get("val_rmse", 0.0)), 3),
                        "Val MAE (cycles)": round(float(item.get("val_mae", 0.0)), 3),
                        "Val R²": round(float(item.get("val_r2", 0.0)), 3),
                    }
                    for item in comparison
                ]
            )
            ui.AeroChartPanel(
                title="FD002 candidate model validation RMSE",
                description=(
                    "Candidate models compared on the 52-engine validation split; lower is better."
                ),
                render_fn=lambda data: charts.render(
                    charts.bar_chart(
                        "FD002 validation RMSE by model",
                        data["Model"].tolist(),
                        data["Val RMSE (cycles)"].tolist(),
                        x_title="Model",
                        y_title="Validation RMSE (cycles)",
                        color=charts.CYAN,
                        height=320,
                    )
                ),
                df=comp_df,
                caption=(
                    f"Selected: {ui.fmt_model_name((rul_card or {}).get('selected_model', '—'))} · "
                    "official test evaluated once (see KPI above)."
                ),
                show_table=False,
            )
        else:
            ui.AeroEmptyState("FD002 model comparison metrics are unavailable.")

    with anomaly_col:
        if anom_per_engine is not None and not anom_per_engine.empty:
            rate_df = anom_per_engine.copy()
            rate_df["Anomaly Rate (%)"] = rate_df["anomaly_rate"].astype(float) * 100.0
            ui.AeroChartPanel(
                title="Validation anomaly rate per engine",
                description=(
                    "IsolationForest anomaly candidate rate across the 52 FD002 validation engines."
                ),
                render_fn=lambda data: charts.render(
                    charts.histogram_chart(
                        "FD002 validation anomaly rate",
                        data["Anomaly Rate (%)"].tolist(),
                        x_title="Engine anomaly rate (%)",
                        y_title="Engine count",
                        bins=14,
                        height=320,
                    )
                ),
                df=rate_df[["unit_id", "n_flagged", "n_cycles", "Anomaly Rate (%)"]],
                caption=(
                    "Validation split only (official test not evaluated; contamination=0.05). "
                    "Note: sensor_01/05/18/19 flat, sensor_10 cluster-4 step spike, "
                    "sensor_16 cluster-1 sparse."
                ),
                show_table=False,
            )
        else:
            ui.AeroEmptyState("FD002 per-engine validation anomaly rates are unavailable.")

    operations = st.columns(2)
    if inventory["available"]:
        with operations[0]:
            st.metric(
                "Inventory value",
                ui.fmt_money(inventory["total_value"]),
                f"{inventory['n_parts']} synthetic parts",
            )
    if financial["available"]:
        with operations[1]:
            st.metric(
                "Annual maintenance cost",
                ui.fmt_money(financial["total_cost"]),
                "Synthetic planning estimate",
            )

    with st.expander("Supporting evidence & provenance", expanded=False):
        st.caption(
            "NASA C-MAPSS FD002 is simulated 6-regime benchmark data. MRO, inventory, and "
            "financial figures are synthetic (seed=42). This application shows saved "
            "analytics, not live telemetry; anomaly candidates are not confirmed faults."
        )
        freshness_items = [
            (dl.REPORTS_DIR / "model_card_fd002_cp2.json", "FD002 RUL card"),
            (dl.REPORTS_DIR / "fd002_official_test_evaluation_v1.json", "FD002 official test"),
            (dl.REPORTS_DIR / "model_card_fd002_anomaly.json", "FD002 anomaly card"),
            (dl.REPORTS_DIR / "forecasting" / "forecast_results.json", "Forecast"),
            (dl.REPORTS_DIR / "inventory" / "inventory_analysis.json", "Inventory"),
            (dl.REPORTS_DIR / "financial" / "financial_analysis.json", "Financial"),
        ]
        ui.AeroMetadataGrid(
            [
                {
                    "label": label,
                    "value": dl.artefact_freshness(path) or "Unknown",
                    "detail": "Saved report modification time · UTC",
                }
                for path, label in freshness_items
            ],
            columns=3,
        )
        ui.limitations_box(
            [
                "FD002 values come from NASA C-MAPSS simulated 6-regime degradation data.",
                (
                    "FD002 anomaly outputs are validation-only candidates "
                    "(not evaluated on official test)."
                ),
                (
                    "sensor_01/05/18/19 are flat across all 6 regimes, "
                    "sensor_10 spikes up to -51.9σ in Cluster 4, "
                    "and sensor_16 varies only in Cluster 1."
                ),
                "MRO demand, inventory, and financial values are synthetic.",
                "Predicted RUL is an analytics estimate, not an airworthiness determination.",
            ]
        )


def _render_fd001_portfolio() -> None:
    """Render saved FD001 portfolio metrics and supporting evidence."""
    rul = _build_rul_summary(dl.load_rul_model_card())
    anomaly = _build_anomaly_summary(dl.load_anomaly_model_card())
    forecast = _build_forecast_summary(dl.load_forecast_results())
    inventory = _build_inventory_summary(dl.load_inventory_analysis())
    financial = _build_financial_summary(dl.load_financial_analysis())

    summary_facts: list[dict[str, Any]] = []
    if rul["available"]:
        summary_facts.append(
            {"label": "RUL test MAE", "value": f"{ui.fmt_num(rul['test_mae'], 2)} cycles"}
        )
    if anomaly["available"]:
        summary_facts.append(
            {
                "label": "Anomaly candidates",
                "value": f"{anomaly['test_flagged']:,} / {anomaly['test_total']:,}",
                "helper": (
                    f"{ui.fmt_pct((anomaly['test_rate'] or 0) * 100, 2)} of test observations"
                ),
            }
        )
    if forecast["available"]:
        summary_facts.append(
            {
                "label": "Forecast test WAPE",
                "value": ui.fmt_pct(float(forecast["test_wape"] or 0.0) * 100, 1),
                "helper": f"Seasonal-naive · {forecast['n_series']} synthetic series",
            }
        )
    if summary_facts:
        ui.kpi_row(summary_facts)
    else:
        ui.AeroEmptyState("No saved executive summary metrics are available.")

    ui.section("Executive analytics")
    engine_errors_df: pd.DataFrame | None = None
    performance_col, anomaly_col = st.columns([1.15, 1], gap="medium")
    with performance_col:
        if rul["available"] and rul["per_engine_mae"]:
            errors = rul["per_engine_mae"]
            engine_errors_df = pd.DataFrame(
                {
                    "Engine": list(errors.keys()),
                    "MAE (cycles)": [round(float(value), 3) for value in errors.values()],
                }
            )
            minimum = float(engine_errors_df["MAE (cycles)"].min())
            maximum = float(engine_errors_df["MAE (cycles)"].max())
            if minimum < maximum:
                error_range = st.slider(
                    "Per-engine MAE range (cycles)",
                    min_value=minimum,
                    max_value=maximum,
                    value=(minimum, maximum),
                    key="executive_rul_error_range",
                )
                visible_errors = engine_errors_df[
                    engine_errors_df["MAE (cycles)"].between(*error_range)
                ]
            else:
                visible_errors = engine_errors_df
            ui.AeroChartPanel(
                title="Held-out RUL error distribution",
                description=("Filter saved per-engine mean absolute error; lower is better."),
                render_fn=lambda data: charts.render(
                    charts.histogram_chart(
                        "Per-engine RUL test error",
                        data["MAE (cycles)"].tolist(),
                        x_title="Per-engine MAE (cycles)",
                        y_title="Engine count",
                        bins=16,
                        height=320,
                    )
                ),
                df=visible_errors,
                caption=(
                    f"{len(visible_errors)} of {len(engine_errors_df)} held-out engines · "
                    f"{ui.fmt_model_name(rul['best_model'])}. "
                    "Prediction error, not live engine health."
                ),
                show_table=False,
            )
        else:
            ui.AeroEmptyState("Per-engine RUL errors are not present in the saved model card.")
    with anomaly_col:
        score_dist = anomaly.get("score_dist", {}) or {}
        splits = [split for split in ("train", "val", "test") if score_dist.get(split)]
        labels = [split.title() for split in splits]
        selected_dist = [score_dist[split] for split in splits]
        empty_message = "Saved anomaly score distributions are unavailable."
        if selected_dist:
            selected_splits = st.multiselect(
                "Anomaly score splits",
                options=labels,
                default=labels,
                key="executive_anomaly_splits",
            )
            selected_indexes = [labels.index(split) for split in selected_splits]
            if not selected_indexes:
                empty_message = "Select at least one split to compare anomaly scores."
                selected_dist = []
        if selected_dist:
            selected_dist = [selected_dist[index] for index in selected_indexes]
            labels = [labels[index] for index in selected_indexes]
            medians = [
                float((item.get("percentiles") or {}).get("50%", item.get("mean", 0.0)))
                for item in selected_dist
            ]
            q1 = [
                float((item.get("percentiles") or {}).get("25%", item.get("mean", 0.0)))
                for item in selected_dist
            ]
            q3 = [
                float((item.get("percentiles") or {}).get("75%", item.get("mean", 0.0)))
                for item in selected_dist
            ]
            ui.AeroChartPanel(
                title="Anomaly score by split",
                description="Saved score medians with their interquartile ranges.",
                render_fn=lambda: charts.render(
                    charts.quantile_range_chart(
                        "Anomaly score by split",
                        labels,
                        medians,
                        q1,
                        q3,
                        y_title="Decision score",
                        height=320,
                    )
                ),
                caption="Anomaly scores are review candidates, not confirmed faults.",
                show_table=False,
            )
        else:
            ui.AeroEmptyState(empty_message)

    ui.section("Operational intelligence · synthetic estimates")
    operations = st.columns(2)
    if inventory["available"]:
        with operations[0]:
            st.metric(
                "Inventory value",
                ui.fmt_money(inventory["total_value"]),
                f"{inventory['n_parts']} synthetic parts",
            )
    if financial["available"]:
        with operations[1]:
            st.metric(
                "Annual maintenance cost",
                ui.fmt_money(financial["total_cost"]),
                "Synthetic planning estimate",
            )

    with st.expander("Supporting evidence & provenance", expanded=False):
        st.caption(
            "NASA C-MAPSS FD001 is simulated benchmark data. MRO, inventory, and "
            "financial figures are synthetic (seed=42). This application shows saved "
            "analytics, not live telemetry; anomaly candidates are not confirmed faults."
        )
        if rul["available"] and engine_errors_df is not None:
            with st.expander("Per-engine RUL test errors"):
                ui.data_table(
                    [
                        {"Engine": str(engine), "MAE (cycles)": float(value)}
                        for engine, value in rul["per_engine_mae"].items()
                    ],
                    max_rows=100,
                )
                ui.csv_export_button(
                    engine_errors_df,
                    "executive_per_engine_rul_errors.csv",
                )
        if anomaly["available"] and anomaly["score_dist"]:
            score_rows = [
                {
                    "Split": split,
                    "Mean score": values.get("mean"),
                    "Median score": (values.get("percentiles") or {}).get("50%"),
                    "Observations": values.get("n"),
                }
                for split, values in anomaly["score_dist"].items()
            ]
            ui.section("Anomaly score summary")
            ui.data_table(score_rows)
        if inventory["available"] and inventory["by_family"]:
            ui.section("Inventory value by family")
            ui.data_table(inventory["by_family"])
        if financial["available"] and financial["breakdown"]:
            ui.section("Annual cost breakdown")
            ui.data_table(
                [
                    {
                        "Category": key.replace("_cost", "").replace("_", " ").title(),
                        "Cost (USD)": value,
                    }
                    for key, value in financial["breakdown"].items()
                ]
            )
        if forecast["available"]:
            ui.section("Forecast backtest context")
            st.caption(
                "Saved forecast results contain baseline scores, not future point "
                "predictions. No future forecast curve is displayed."
            )
        freshness_items = [
            (dl.REPORTS_DIR / "model_card_baseline_v2.json", "RUL model card"),
            (dl.REPORTS_DIR / "anomaly_model_card.json", "Anomaly card"),
            (dl.REPORTS_DIR / "forecasting" / "forecast_results.json", "Forecast"),
            (dl.REPORTS_DIR / "inventory" / "inventory_analysis.json", "Inventory"),
            (dl.REPORTS_DIR / "financial" / "financial_analysis.json", "Financial"),
        ]
        ui.AeroMetadataGrid(
            [
                {
                    "label": label,
                    "value": dl.artefact_freshness(path) or "Unknown",
                    "detail": "Saved report modification time · UTC",
                }
                for path, label in freshness_items
            ],
            columns=3,
        )
        ui.limitations_box(
            [
                "FD001 values come from NASA C-MAPSS simulated degradation data.",
                "MRO demand, inventory, and financial values are synthetic.",
                "Predicted RUL is an analytics estimate, not an airworthiness determination.",
            ]
        )


def render() -> None:
    """Render the executive cockpit first, then secondary portfolio metrics."""
    dataset = ui.get_active_dataset()
    options = cockpit.engine_options(dataset, "executive")
    engine_id = ui.AeroCommandHeader(
        title="Executive Overview",
        subtitle="Saved engine-health evidence · portfolio decision support",
        source_kinds=[{"FD001": "nasa", "FD002": "nasa_fd002", "FD003": "nasa_fd003"}[dataset]],
        eyebrow="COMMAND CONSOLE / EXECUTIVE",
        engine_options=options,
        engine_key=f"aero_engine_{dataset.lower()}_executive",
    )
    selected_view = st.segmented_control(
        "Executive view",
        ["Failure Cockpit", "Portfolio Metrics"],
        default="Failure Cockpit",
        key="aero_executive_view",
        label_visibility="collapsed",
        width="stretch",
    )
    if selected_view == "Portfolio Metrics":
        if dataset == "FD003":
            _render_fd003_portfolio()
        elif dataset == "FD002":
            _render_fd002_portfolio()
        else:
            _render_fd001_portfolio()
    else:
        cockpit.render_engine_cockpit(
            cockpit.build_engine_evidence(dataset, engine_id, "executive")
        )
