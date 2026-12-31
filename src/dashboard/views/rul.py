"""Engine Health & RUL page (NASA C-MAPSS FD001).

Renders the RUL model card: model comparison, test metrics, per-engine error
distribution, and the documented root-cause/findings. Optionally connects to
the saved ``baseline_rul_model_v2.pkl`` artefact to report its metadata.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard import charts, cockpit
from dashboard import components as ui
from dashboard import data_loader as dl


def _render_metrics(card: dict[str, Any]) -> None:
    test = card.get("test_metrics", {}) or {}
    ui.kpi_row(
        [
            {"label": "Test MAE (cycles)", "value": ui.fmt_num(test.get("mae", 0.0), 2)},
            {"label": "Test RMSE (cycles)", "value": ui.fmt_num(test.get("rmse", 0.0), 2)},
            {"label": "Test R2 (dimensionless)", "value": ui.fmt_num(test.get("r2", 0.0), 3)},
        ]
    )
    st.caption(
        f"Selected model: {ui.fmt_model_name(card.get('best_model', 'n/a'))} · "
        f"{card.get('n_features')} saved features · NASA FD001 held-out test"
    )


def _render_comparison(card: dict[str, Any]) -> None:
    comparison = card.get("model_comparison", []) or []
    if not comparison:
        st.info("No model comparison recorded in the model card.")
        return
    labels = [ui.fmt_model_name(m.get("name", "")) for m in comparison]
    metrics = {
        "Validation R²": ("val_r2", "Validation R²", charts.SKY),
        "Validation MAE (cycles)": ("val_mae", "Validation MAE (cycles)", charts.CYAN),
        "Validation RMSE (cycles)": (
            "val_rmse",
            "Validation RMSE (cycles)",
            charts.VIOLET,
        ),
    }
    selected_metric = st.selectbox(
        "Compare candidates by",
        list(metrics),
        key="rul_comparison_metric",
    )
    metric_key, axis_title, color = metrics[selected_metric]
    values = [round(float(model.get(metric_key, 0.0)), 4) for model in comparison]
    ui.AeroChartPanel(
        title=f"Candidate model comparison · {selected_metric}",
        description="Select a saved validation metric to compare the evaluated models.",
        render_fn=lambda: charts.render(
            charts.bar_chart(
                f"{selected_metric} by model",
                labels,
                values,
                x_title="Model",
                y_title=axis_title,
                color=color,
                height=300,
            )
        ),
    )
    st.caption(
        "Bar chart: model name on the x-axis and the selected validation metric on the y-axis. "
        "Lower MAE/RMSE and higher R² are preferred."
    )
    rows = [
        {
            "Model": m.get("name"),
            "Type": m.get("model_type"),
            "Val MAE": round(m.get("val_mae", 0.0), 3),
            "Val RMSE": round(m.get("val_rmse", 0.0), 3),
            "Val R2": round(m.get("val_r2", 0.0), 3),
        }
        for m in comparison
    ]
    with st.expander("Validation metrics by candidate model"):
        ui.data_table(rows)


def _render_per_engine(card: dict[str, Any]) -> None:
    errors = card.get("test_per_engine_errors", {}) or {}
    summary = card.get("test_error_summary", {}) or {}
    if errors:
        import pandas as pd

        df = pd.DataFrame(
            {
                "Engine": list(errors.keys()),
                "MAE": [round(v, 3) for v in errors.values()],
            }
        )
        ranked = sorted(errors.items(), key=lambda item: float(item[1]), reverse=True)
        engine_ids = [str(engine) for engine, _ in ranked]
        chart_col, detail_col = st.columns([1.6, 1], gap="large")
        with chart_col:
            bins = st.slider(
                "Error histogram bins",
                min_value=8,
                max_value=40,
                value=20,
                key="rul_error_bins",
            )
            ui.AeroChartPanel(
                title="Test MAE distribution by engine",
                description=(
                    "Distribution of per-engine test mean absolute error, measured in cycles."
                ),
                render_fn=lambda d: charts.render(
                    charts.histogram_chart(
                        "Test MAE distribution by engine",
                        d["MAE"].tolist(),
                        x_title="Per-engine MAE (cycles)",
                        y_title="Engine count",
                        bins=bins,
                        height=340,
                    )
                ),
                df=df,
                caption=f"Each observation is one engine's test MAE across {len(df)} engines.",
                show_table=False,
            )
        with detail_col:
            selected_engine = st.selectbox(
                "Inspect engine test error",
                engine_ids,
                format_func=lambda engine: f"Engine {engine}",
                key="rul_engine",
            )
            selected_error = float(errors[selected_engine])
            selected_rank = next(
                index + 1
                for index, (engine, _) in enumerate(ranked)
                if str(engine) == selected_engine
            )
            st.metric("Selected engine MAE", f"{ui.fmt_num(selected_error, 2)} cycles")
            st.caption(
                f"Engine {selected_engine} · rank {selected_rank} of {len(ranked)} "
                "by per-engine test MAE."
            )
            st.caption("The saved model card contains errors, not per-cycle predictions.")
            st.caption(
                f"Across engines: mean {ui.fmt_num(summary.get('mean', 0.0), 2)} · "
                f"median {ui.fmt_num(summary.get('median', 0.0), 2)} cycles."
            )
        with st.expander("Per-engine test MAE values", expanded=False):
            st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info("No per-engine errors recorded.")

    # CSV export for per-engine errors
    if errors:
        export_df = df.rename(columns={"MAE": "MAE (cycles)"})
        ui.csv_export_button(export_df, "per_engine_errors.csv")


def _render_artefact() -> None:
    with st.expander("Technical details · saved RUL artefact", expanded=False):
        artifact = dl.load_rul_artifact()
        if artifact is None:
            st.warning(
                "The RUL model artefact could not be loaded in this context. "
                "Metrics above are read from the saved model card."
            )
            return
        st.success(
            f"Loaded `baseline_rul_model_v2.pkl` - best model "
            f"**{getattr(artifact, 'best_model_name', 'n/a')}** with "
            f"{len(getattr(artifact, 'feature_names', []))} features."
        )
        cfg = getattr(artifact, "feature_config", {}) or {}
        if cfg:
            st.json(cfg)


def _render_fd002_diagnostics() -> None:
    official = dl.load_fd002_official_test_eval()
    card = dl.load_fd002_rul_model_card()
    if official is None:
        st.warning("Official FD002 test evaluation is unavailable.")
    else:
        ui.section("One-time Official Test Evaluation")
        ui.kpi_row(
            [
                {"label": "Test MAE", "value": f"{ui.fmt_num(official.get('mae'), 2)} cycles"},
                {"label": "Test RMSE", "value": f"{ui.fmt_num(official.get('rmse'), 2)} cycles"},
                {"label": "Test R²", "value": ui.fmt_num(official.get("r2"), 3)},
                {"label": "Test bias", "value": f"{ui.fmt_num(official.get('bias'), 2)} cycles"},
                {
                    "label": "Median abs error",
                    "value": f"{ui.fmt_num(official.get('abs_error_median'), 2)} cycles",
                },
                {
                    "label": "Max abs error",
                    "value": f"{ui.fmt_num(official.get('abs_error_max'), 2)} cycles",
                },
            ]
        )
        st.caption(
            f"{official.get('n_test_engines', 259)} engines · "
            f"RUL cap {official.get('rul_cap', 125)} · "
            f"Selected model: {ui.fmt_model_name(official.get('selected_model', 'n/a'))}. "
            "Evaluated exactly once after model selection."
        )
    if card is None:
        ui.missing_artifact("FD002 RUL model card", "reports/model_card_fd002_cp2.json")
        return

    ui.section("Validation Model Comparison")
    st.caption(
        f"Selected model: {ui.fmt_model_name(card.get('selected_model', 'n/a'))} · "
        "105 saved features · validation-only model selection."
    )
    comparison = card.get("model_comparison", []) or []
    metric = st.selectbox(
        "Compare candidates by validation metric",
        ["val_rmse", "val_mae", "val_r2"],
        format_func={
            "val_rmse": "Validation RMSE",
            "val_mae": "Validation MAE",
            "val_r2": "Validation R²",
        }.__getitem__,
        key="fd002_rul_comparison_metric",
    )
    labels = [ui.fmt_model_name(m.get("name", "")) for m in comparison]
    values = [round(float(m.get(metric, 0.0)), 4) for m in comparison]
    ui.AeroChartPanel(
        title=f"FD002 candidate models · {metric}",
        description="Validation split only; this comparison did not use the official test set.",
        render_fn=lambda: charts.render(
            charts.bar_chart(metric, labels, values, x_title="Model", y_title=metric, height=320)
        ),
        show_table=False,
    )
    ui.data_table(
        [
            {
                "Model": ui.fmt_model_name(m.get("name", "")),
                "Val MAE": round(m.get("val_mae", 0.0), 3),
                "Val RMSE": round(m.get("val_rmse", 0.0), 3),
                "Val R²": round(m.get("val_r2", 0.0), 3),
                "Engine RMSE mean": round(m.get("val_engine_rmse_mean", 0.0), 3),
                "Truncated RMSE": round(m.get("val_truncated_rmse", 0.0), 3),
            }
            for m in comparison
        ]
    )

    ui.section("Validation Residual Analysis")
    residual = card.get("residual_analysis_selected_validation", {}) or {}
    ui.kpi_row(
        [
            {"label": "Residual mean", "value": ui.fmt_num(residual.get("residual_mean"), 3)},
            {"label": "Residual std", "value": ui.fmt_num(residual.get("residual_std"), 3)},
            {"label": "Residual min", "value": ui.fmt_num(residual.get("residual_min"), 3)},
            {"label": "Residual max", "value": ui.fmt_num(residual.get("residual_max"), 3)},
        ]
    )
    buckets = residual.get("by_true_rul_bucket", {}) or {}
    ui.data_table(
        [
            {
                "True RUL bucket": name,
                "N": row.get("n"),
                "Bias": round(row.get("bias", 0), 3),
                "MAE": round(row.get("mae", 0), 3),
            }
            for name, row in buckets.items()
        ]
    )
    ui.limitations_box(
        [
            (
                "The official test metrics are a one-time result; "
                "no test per-engine error rows are fabricated."
            ),
            "Candidate model and residual metrics are validation-only.",
            (
                f"Training/validation rows: {card.get('n_train_rows', 'n/a')} / "
                f"{card.get('n_val_rows', 'n/a')}."
            ),
            f"RUL cap: {card.get('rul_cap', 'n/a')} cycles.",
        ],
        title="FD002 RUL evaluation boundaries",
    )
    ui.freshness_badge(
        dl.REPORTS_DIR / "model_card_fd002_cp2.json", "FD002 RUL model card freshness"
    )
    ui.freshness_badge(
        dl.REPORTS_DIR / "fd002_official_test_evaluation_v1.json", "Official test freshness"
    )


def _render_fd003_diagnostics() -> None:
    official = dl.load_fd003_official_test_eval()
    card = dl.load_fd003_rul_model_card()
    if official is None:
        st.warning("FD003 official test evaluation is unavailable.")
    else:
        metrics = official.get("selected_model_metrics", {}) or {}
        ui.section("FD003 Official Test Evaluation")
        ui.kpi_row(
            [
                {"label": "Test MAE", "value": f"{ui.fmt_num(metrics.get('mae'), 2)} cycles"},
                {"label": "Test RMSE", "value": f"{ui.fmt_num(metrics.get('rmse'), 2)} cycles"},
                {"label": "Test R²", "value": ui.fmt_num(metrics.get("r2"), 3)},
                {"label": "Test bias", "value": f"{ui.fmt_num(official.get('bias'), 2)} cycles"},
                {
                    "label": "Median absolute error",
                    "value": f"{ui.fmt_num(official.get('median_absolute_error'), 2)} cycles",
                },
                {
                    "label": "Maximum absolute error",
                    "value": f"{ui.fmt_num(official.get('max_absolute_error'), 2)} cycles",
                },
            ]
        )
        st.caption(
            f"{official.get('n_test_engines', '—')} final-cycle engine evaluations · "
            f"{ui.fmt_model_name(official.get('selected_model', 'RandomForest'))} · "
            f"scaling: {official.get('selected_scaling', 'none')}."
        )

    if card is None:
        ui.missing_artifact("FD003 RUL model card", "reports/model_card_fd003_rul.json")
        return

    ui.section("Grouped cross-validation comparison")
    cv_summary = card.get("cv_summary", []) or []
    metric = st.selectbox(
        "FD003 CV comparison metric",
        ["mean_cv_rmse", "mean_cv_mae", "mean_cv_r2"],
        format_func={
            "mean_cv_rmse": "Mean CV RMSE",
            "mean_cv_mae": "Mean CV MAE",
            "mean_cv_r2": "Mean CV R²",
        }.__getitem__,
        key="fd003_rul_cv_metric",
    )
    rows = [item for item in cv_summary if isinstance(item, dict)]
    if rows:
        ui.data_table(
            [
                {
                    "Model": item.get("model", "—"),
                    "Scaling": item.get("scaling", "—"),
                    "sensor_10 included": item.get("include_sensor_10", "—"),
                    "Mean CV RMSE": ui.fmt_num(item.get("mean_cv_rmse"), 3),
                    "Mean CV MAE": ui.fmt_num(item.get("mean_cv_mae"), 3),
                    "Mean CV R²": ui.fmt_num(item.get("mean_cv_r2"), 3),
                }
                for item in rows
            ]
        )
        ranked = sorted(
            rows,
            key=lambda item: float(item.get(metric, float("-inf"))),
            reverse=metric == "mean_cv_r2",
        )[:8]
        labels = [
            f"{item.get('model')} · {item.get('scaling')} · "
            f"{'keep' if item.get('include_sensor_10') else 'drop'} sensor_10"
            for item in ranked
        ]
        values = [float(item.get(metric, 0.0)) for item in ranked]
        ui.AeroChartPanel(
            title=f"FD003 top CV configurations · {metric}",
            description=(
                "Grouped engine-level cross-validation; official test data was not used for "
                "selection."
            ),
            render_fn=lambda: charts.render(
                charts.bar_chart(
                    metric,
                    labels,
                    values,
                    x_title="Configuration",
                    y_title=metric,
                    height=350,
                )
            ),
            show_table=False,
        )
    else:
        st.info("FD003 grouped-CV comparison is unavailable in the model card.")

    ui.limitations_box(
        [
            "FD003 has one operating condition; it is not a six-regime dataset.",
            "The selected model is RandomForest with no scaling and sensor_10 dropped.",
            "The NASA asymmetric score is not reported for FD003.",
            (
                "Official test RUL labels are used only for this final-cycle evaluation, not for "
                "model selection."
            ),
            "Reported predictions are analytics estimates, not airworthiness determinations.",
        ],
        title="FD003 RUL evaluation boundaries",
    )
    ui.freshness_badge(
        dl.REPORTS_DIR / "model_card_fd003_rul.json",
        "FD003 RUL model card freshness",
    )
    ui.freshness_badge(
        dl.REPORTS_DIR / "fd003_rul_official_test_evaluation.json",
        "FD003 official test freshness",
    )


def _render_fd001_diagnostics() -> None:
    card = dl.load_rul_model_card()
    if card is None:
        ui.missing_artifact("RUL model card", "reports/model_card_baseline_v2.json")
        return

    _render_metrics(card)
    findings = card.get("findings", {}) or {}
    error_tab, model_tab, technical_tab = st.tabs(
        ["Error analysis", "Model comparison", "Engineering notes"]
    )
    with error_tab:
        _render_per_engine(card)
    with model_tab:
        _render_comparison(card)
    with technical_tab:
        ui.freshness_badge(
            dl.REPORTS_DIR / "model_card_baseline_v2.json",
            "RUL model card freshness",
        )
        _render_artefact()
        with st.expander("Model card notes, fixes & limitations", expanded=False):
            if findings.get("previous_negative_r2_root_cause"):
                st.markdown(f"**Root cause:** {findings['previous_negative_r2_root_cause']}")
            fixes = findings.get("fixes_applied", []) or []
            if fixes:
                st.markdown("**Documented fixes:**")
                for fix in fixes:
                    st.markdown(f"- {fix}")
            for limitation in findings.get("limitations", []) or []:
                st.markdown(f"- {limitation}")
            st.caption(
                "The saved test results contain per-engine error aggregates, not "
                "per-cycle predictions or live fleet telemetry."
            )


def render() -> None:
    """Render engine triage first, then saved RUL evaluation details."""
    dataset = ui.get_active_dataset()
    engine_id = ui.AeroCommandHeader(
        title="Engine Health & RUL",
        subtitle="Saved engine-cycle evidence and remaining-life evaluation",
        source_kinds=[{"FD001": "nasa", "FD002": "nasa_fd002", "FD003": "nasa_fd003"}[dataset]],
        eyebrow="COMMAND CONSOLE / ENGINE HEALTH",
        engine_options=cockpit.engine_options(dataset, "rul"),
        engine_key=f"aero_engine_{dataset.lower()}_rul",
    )
    failure_tab, metrics_tab = st.tabs(["Failure Cockpit", "Model Diagnostics"])
    with failure_tab:
        cockpit.render_engine_cockpit(cockpit.build_engine_evidence(dataset, engine_id, "rul"))
    with metrics_tab:
        if dataset == "FD003":
            _render_fd003_diagnostics()
        elif dataset == "FD002":
            _render_fd002_diagnostics()
        else:
            _render_fd001_diagnostics()
