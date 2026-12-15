"""Engine Health & RUL page (NASA C-MAPSS FD001).

Renders the RUL model card: model comparison, test metrics, per-engine error
distribution, and the documented root-cause/findings. Optionally connects to
the saved ``baseline_rul_model_v2.pkl`` artefact to report its metadata.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard import charts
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
            st.caption(
                "The saved model card contains errors, not per-cycle predictions."
            )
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


def render() -> None:
    """Render the RUL Prediction & Explainability page."""
    ui.AeroCommandHeader(
        title="Engine Health & RUL",
        subtitle="Held-out RUL model performance and engine-level test-error inspection",
        source_kinds=["nasa"],
        status="Dataset status: NASA C-MAPSS FD001 simulated",
    )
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
