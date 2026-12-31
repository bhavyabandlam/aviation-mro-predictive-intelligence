"""Model Performance & Explainability page.

Full SHAP explanation view for the Section 9.2 RUL model. Reads the
precomputed ``reports/explainability/rul_shap_summary.json`` (generated
offline) and presents:

- methodology and model compatibility summary,
- global feature importance (mean |SHAP|),
- an individual-prediction explorer (per-engine top contributions),
- feature-space and causation caveats,
- how to regenerate the explanations.

No SHAP values are computed in the dashboard and none are fabricated.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard import components as ui
from dashboard import data_loader as dl

SOURCE_LINEAGE = "NASA C-MAPSS FD001 (simulated benchmark)"
SOURCE_LINEAGE_FD002 = "NASA C-MAPSS FD002 (simulated 6-regime benchmark)"
SOURCE_LINEAGE_FD003 = "NASA C-MAPSS FD003 (simulated 1-condition, 2-fault benchmark)"


def _source_lineage(dataset: str | None = None) -> str:
    active = dataset or ui.get_active_dataset()
    try:
        return {
            "FD001": SOURCE_LINEAGE,
            "FD002": SOURCE_LINEAGE_FD002,
            "FD003": SOURCE_LINEAGE_FD003,
        }[active]
    except KeyError as exc:
        raise ValueError(f"Unsupported C-MAPSS dataset: {active}") from exc


def _explanation_lineage(expl: dict[str, Any], selection: str, dataset: str | None = None) -> str:
    """Describe the saved source/model and the selected export scope."""
    parts = [_source_lineage(dataset)]
    for key, label in (
        ("model_version", "model_version"),
        ("model_algorithm", "model_algorithm"),
    ):
        value = expl.get(key)
        if value is not None:
            parts.append(f"{label}={value}")
    fingerprint = expl.get("dataset_fingerprint")
    if fingerprint is not None:
        parts.append(f"dataset_fingerprint={json.dumps(fingerprint, sort_keys=True)}")
    parts.append(selection)
    return "; ".join(parts)


def _with_explanation_metadata(
    frame: pd.DataFrame, expl: dict[str, Any], dataset: str | None = None
) -> pd.DataFrame:
    """Add available provenance fields to an export without inventing metadata."""
    result = frame.copy()
    result["Source"] = _source_lineage(dataset)
    for column, key in (
        ("Model version", "model_version"),
        ("Model algorithm", "model_algorithm"),
    ):
        if expl.get(key) is not None:
            result[column] = expl[key]
    fingerprint = expl.get("dataset_fingerprint")
    if fingerprint is not None:
        result["Dataset fingerprint"] = json.dumps(fingerprint, sort_keys=True)
    return result


def _metric_value(model: dict[str, Any], key: str) -> float | None:
    value = model.get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return round(float(value), 3)


def _bar_figure(
    title: str,
    labels: list[str],
    values: list[float],
    value_label: str,
    horizontal: bool = True,
) -> Any:
    """Build a PNG-exportable chart from already-saved application values."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, max(3, len(labels) * 0.35)))
    axis = fig.subplots()
    if horizontal:
        axis.barh(labels, values)
        axis.set_xlabel(value_label)
        axis.set_ylabel("Feature")
    else:
        axis.bar(labels, values)
        axis.set_xlabel("Model")
        axis.set_ylabel(value_label)
        axis.tick_params(axis="x", labelrotation=25)
    axis.set_title(title)
    fig.tight_layout()
    return fig


def _render_methodology(expl: dict[str, Any]) -> None:
    ui.section("Methodology & Compatibility")
    consistency = expl.get("consistency", {}) or {}
    ui.kpi_row(
        [
            {"label": "SHAP Version", "value": expl.get("shap_version", "n/a")},
            {"label": "Explainer", "value": expl.get("explainer_type", "n/a")},
            {"label": "Model", "value": ui.fmt_model_name(expl.get("model_algorithm", "n/a"))},
            {
                "label": "Consistency",
                "value": "Passed" if consistency.get("passed") else "Failed",
                "helper": f"max abs err {consistency.get('max_abs_error')}",
            },
        ]
    )
    ui.AeroMetadataGrid(
        [
            {
                "label": "Model version",
                "value": expl.get("model_version", "—"),
                "detail": "Reused; not retrained for explanations",
            },
            {
                "label": "Features explained",
                "value": expl.get("n_features", "—"),
                "detail": "Saved training order",
            },
            {
                "label": "Background samples",
                "value": expl.get("background_size", "—"),
                "detail": "SHAP explanation artifact",
            },
            {
                "label": "Additivity tolerance",
                "value": consistency.get("tolerance", "—"),
                "detail": "Saved consistency validation",
            },
        ],
        columns=4,
    )


def _render_model_evaluation(card: dict[str, Any] | None) -> None:
    if not card:
        ui.missing_artifact("RUL model card", "reports/model_card_baseline_v2.json")
        return
    ui.section("Validation model comparison")
    st.caption(
        f"Selected model: {ui.fmt_model_name(card.get('best_model', '—'))} · "
        "candidate models are compared on the validation split."
    )
    comparison = card.get("model_comparison", []) or []
    if comparison:
        metrics = {
            "Validation R²": ("val_r2", "Validation R²", charts.SKY),
            "Validation MAE (cycles)": (
                "val_mae",
                "Validation MAE (cycles)",
                charts.CYAN,
            ),
            "Validation RMSE (cycles)": (
                "val_rmse",
                "Validation RMSE (cycles)",
                charts.VIOLET,
            ),
        }
        selected_metric = st.selectbox(
            "Compare candidates by",
            list(metrics),
            key="xai_model_metric",
        )
        metric_key, axis_title, color = metrics[selected_metric]
        rows = [
            {
                "Model": ui.fmt_model_name(model.get("name", "")),
                "Type": model.get("model_type", "—"),
                "Validation MAE (cycles)": _metric_value(model, "val_mae"),
                "Validation RMSE (cycles)": _metric_value(model, "val_rmse"),
                "Validation R²": _metric_value(model, "val_r2"),
            }
            for model in comparison
        ]
        chart_models = [
            (str(row["Model"]), metric)
            for row, model in zip(rows, comparison, strict=True)
            if (metric := _metric_value(model, metric_key)) is not None
        ]
        export_frame = pd.DataFrame(rows)
        export_frame["Source"] = SOURCE_LINEAGE
        ui.export_section(
            {"validation_model_metrics": export_frame},
            "explainability_validation_model_metrics",
            source_lineage=(
                f"{SOURCE_LINEAGE}; saved validation model comparison; metric={selected_metric}"
            ),
            label="Export validation model metrics (CSV + HTML)",
        )
        if chart_models:
            ui.AeroChartPanel(
                title=f"Candidate models · {selected_metric}",
                description="Select a saved validation metric for model comparison.",
                render_fn=lambda _data: charts.render(
                    charts.bar_chart(
                        f"Candidate models · {selected_metric}",
                        [model_name for model_name, _ in chart_models],
                        [metric for _, metric in chart_models],
                        x_title="Model",
                        y_title=axis_title,
                        color=color,
                        height=300,
                    )
                ),
                df=pd.DataFrame(rows),
                caption=(
                    "Model comparison uses the validation split; test metrics above are held out."
                ),
                show_table=False,
            )
            ui.png_export_button(
                _bar_figure(
                    f"Candidate models · {selected_metric}",
                    [model_name for model_name, _ in chart_models],
                    [metric for _, metric in chart_models],
                    axis_title,
                    horizontal=False,
                ),
                f"explainability_model_comparison_{metric_key}.png",
                label="Export model comparison PNG",
            )
        else:
            st.info(f"No {selected_metric} values are available to chart.")
            ui.data_table(rows)
        with st.expander("Validation model metrics", expanded=False):
            ui.data_table(rows)


def _render_global(expl: dict[str, Any]) -> None:
    importance = expl.get("global_importance", []) or []
    if not importance:
        st.info("No global importance recorded.")
        return
    max_features = min(20, len(importance))
    count = st.slider(
        "Features to display",
        min_value=1,
        max_value=max_features,
        value=min(10, max_features),
        key="xai_global_feature_count",
    )
    top = importance[:count]
    ui.AeroChartPanel(
        title="Global feature importance (mean |SHAP|)",
        description="Mean |SHAP| across all test engines.",
        render_fn=lambda: charts.render(
            charts.bar_chart(
                "Global feature importance (mean |SHAP|)",
                [g["feature"] for g in top][::-1],
                [float(g["mean_abs_shap"]) for g in top][::-1],
                x_title="Mean |SHAP|",
                y_title="Feature",
                horizontal=True,
                height=360,
            )
        ),
    )
    export_rows = [
        {
            "Rank": item["rank"],
            "Feature": item["feature"],
            "Mean |SHAP|": item["mean_abs_shap"],
        }
        for item in top
    ]
    export_frame = _with_explanation_metadata(pd.DataFrame(export_rows), expl)
    ui.export_section(
        {"global_importance": export_frame},
        "explainability_global_importance",
        source_lineage=_explanation_lineage(expl, f"top {count} features"),
        label="Export global importance (CSV + HTML)",
    )
    ui.png_export_button(
        _bar_figure(
            "Global feature importance (mean |SHAP|)",
            [str(item["feature"]) for item in top][::-1],
            [float(item["mean_abs_shap"]) for item in top][::-1],
            "Mean |SHAP|",
        ),
        "explainability_global_importance.png",
        label="Export global importance PNG",
    )
    with st.expander("Global feature-importance values", expanded=False):
        ui.data_table(
            [
                {"Rank": g["rank"], "Feature": g["feature"], "Mean |SHAP|": g["mean_abs_shap"]}
                for g in top
            ]
        )


def _render_local(expl: dict[str, Any]) -> None:
    ui.section("Individual Prediction Explorer")
    locals_ = expl.get("local_explanations", []) or []
    if not locals_:
        st.info("No per-engine explanations recorded.")
        return
    options = {
        f"Engine {le['unit_id']} (cycle {le['cycle']}, pred {le['prediction']:.1f}, "
        f"|err| {le['absolute_error']:.2f})": idx
        for idx, le in enumerate(locals_)
    }
    choice = st.selectbox("Select an engine to explain", list(options.keys()), key="xai_engine")
    le = locals_[options[choice]]
    ui.kpi_row(
        [
            {"label": "Predicted RUL", "value": ui.fmt_num(le["prediction"], 2)},
            {"label": "Base Value (mean)", "value": ui.fmt_num(le["base_value"], 2)},
            {"label": "Absolute Error", "value": ui.fmt_num(le["absolute_error"], 3)},
        ]
    )
    contributions = le.get("top_contributions", []) or []
    if contributions:
        count = st.slider(
            "Contributions to display",
            min_value=1,
            max_value=len(contributions),
            value=min(8, len(contributions)),
            key="xai_local_feature_count",
        )
        top = contributions[:count]
        ui.AeroChartPanel(
            title="SHAP contributions by feature",
            description="SHAP contributions for one engine's top features.",
            render_fn=lambda: charts.render(
                charts.diverging_bar_chart(
                    "SHAP contributions by feature",
                    [t["feature"] for t in top][::-1],
                    [float(t["shap_value"]) for t in top][::-1],
                    height=340,
                )
            ),
        )
        with st.expander("Feature values and contributions", expanded=False):
            scaled_values = le.get("feature_values_scaled") or {}
            raw_values = le.get("feature_values_raw") or {}
            ui.data_table(
                [
                    {
                        "Feature": t["feature"],
                        "SHAP value": round(t["shap_value"], 4),
                        "Effect": (
                            "Increases RUL (+)" if t["shap_value"] >= 0 else "Decreases RUL (-)"
                        ),
                        "Scaled value": round(scaled_values[t["feature"]], 4)
                        if t["feature"] in scaled_values
                        else None,
                        "Raw value": round(raw_values[t["feature"]], 4)
                        if t["feature"] in raw_values
                        else None,
                    }
                    for t in top
                ]
            )
        export_rows = []
        for contribution in top:
            feature = contribution["feature"]
            row = {
                "Engine ID": le["unit_id"],
                "Cycle": le["cycle"],
                "Prediction (cycles)": le["prediction"],
                "Base value (cycles)": le["base_value"],
                "Absolute error (cycles)": le["absolute_error"],
                "Feature": feature,
                "SHAP value": contribution["shap_value"],
                "Effect": (
                    "Increases RUL (+)" if contribution["shap_value"] >= 0 else "Decreases RUL (-)"
                ),
                "Additivity check error": le["consistency_max_abs_error"],
            }
            if feature in scaled_values:
                row["Scaled feature value"] = scaled_values[feature]
            if feature in raw_values:
                row["Raw feature value"] = raw_values[feature]
            export_rows.append(row)
        export_frame = _with_explanation_metadata(pd.DataFrame(export_rows), expl)
        ui.export_section(
            {"local_explanation": export_frame},
            "explainability_local_explanation",
            source_lineage=_explanation_lineage(
                expl,
                f"engine={le['unit_id']}; cycle={le['cycle']}; top {count} contributions",
            ),
            label="Export selected explanation (CSV + HTML)",
        )
        ui.png_export_button(
            _bar_figure(
                f"SHAP contributions · Engine {le['unit_id']} · cycle {le['cycle']}",
                [str(item["feature"]) for item in top][::-1],
                [float(item["shap_value"]) for item in top][::-1],
                "SHAP value",
            ),
            f"explainability_engine_{le['unit_id']}_contributions.png",
            label="Export selected explanation PNG",
        )
        st.caption(
            f"Additivity check error: {le['consistency_max_abs_error']:.2e} · "
            "saved local explanation"
        )
    st.info(
        f"How to read: baseline prediction {le['base_value']:.1f} cycles. "
        f"Each SHAP value pushes the prediction up (+) or down (-) to reach "
        f"{le['prediction']:.1f}. Green = increases RUL, red = decreases RUL."
    )


def _render_regeneration() -> None:
    with st.expander("How to regenerate these explanations", expanded=False):
        st.code("python -m aviation_mro.explainability.rul_explainer")
        st.caption(
            "Requires shap==0.54.1. Writes reports/explainability/rul_shap_summary.json. "
            "Reuses the existing RUL model artefact; does not retrain."
        )


def _render_fd002() -> None:
    ui.AeroCommandHeader(
        title="Model Performance & Explainability",
        subtitle="FD002 official RUL test, validation model comparison, and SHAP attributions",
        source_kinds=["nasa_fd002"],
        status="Dataset status: NASA C-MAPSS FD002 simulated 6-regime",
    )
    card = dl.load_fd002_rul_model_card()
    official = dl.load_fd002_official_test_eval()
    expl = dl.load_fd002_rul_explanation()
    if official is not None:
        ui.section("Official One-time Test Evaluation")
        ui.kpi_row(
            [
                {"label": "Test MAE", "value": f"{ui.fmt_num(official.get('mae'), 2)} cycles"},
                {"label": "Test RMSE", "value": f"{ui.fmt_num(official.get('rmse'), 2)} cycles"},
                {"label": "Test R²", "value": ui.fmt_num(official.get("r2"), 3)},
                {"label": "Test engines", "value": f"{official.get('n_test_engines', 259):,}"},
            ]
        )
        st.caption(
            f"Selected model: {ui.fmt_model_name(official.get('selected_model', 'n/a'))}. "
            "259 engines · evaluated once; RUL cap 125 cycles."
        )
    elif card is not None:
        selected_name = card.get("selected_model", "—")
        selected_row: dict[str, Any] = next(
            (m for m in (card.get("model_comparison") or []) if m.get("name") == selected_name),
            {},
        )
        ui.section("Validation model metrics (official test unavailable)")
        st.warning("Official test metrics are unavailable; showing validation metrics only.")
        ui.kpi_row(
            [
                {
                    "label": "Validation MAE",
                    "value": f"{ui.fmt_num(selected_row.get('val_mae'), 2)} cycles",
                },
                {
                    "label": "Validation RMSE",
                    "value": f"{ui.fmt_num(selected_row.get('val_rmse'), 2)} cycles",
                },
                {"label": "Validation R²", "value": ui.fmt_num(selected_row.get("val_r2"), 3)},
            ]
        )
    if card is not None:
        comparison = card.get("model_comparison", []) or []
        rows = [
            {
                "Model": ui.fmt_model_name(m.get("name", "")),
                "Validation MAE": round(m.get("val_mae", 0.0), 3),
                "Validation RMSE": round(m.get("val_rmse", 0.0), 3),
                "Validation R²": round(m.get("val_r2", 0.0), 3),
                "Engine RMSE mean": round(m.get("val_engine_rmse_mean", 0.0), 3),
            }
            for m in comparison
        ]
        ui.section("Validation Candidate Model Comparison")
        ui.data_table(rows)
    if expl is None:
        ui.missing_artifact(
            "FD002 SHAP summary", "reports/explainability/fd002_rul_shap_summary.json"
        )
    else:
        ui.section("SHAP Explainability")
        importance = expl.get("global_importance", []) or []
        if importance:
            count = st.slider(
                "FD002 features to display",
                min_value=1,
                max_value=min(20, len(importance)),
                value=min(10, len(importance)),
                key="fd002_xai_global_feature_count",
            )
            top = importance[:count]
            ui.AeroChartPanel(
                title="FD002 global feature importance (mean |SHAP|)",
                description="Saved SHAP attributions for the frozen FD002 RUL model.",
                render_fn=lambda: charts.render(
                    charts.bar_chart(
                        "FD002 mean |SHAP|",
                        [str(item["feature"]) for item in top][::-1],
                        [float(item["mean_abs_shap"]) for item in top][::-1],
                        x_title="Mean |SHAP|",
                        y_title="Feature",
                        horizontal=True,
                        height=360,
                    )
                ),
                show_table=False,
            )
        st.warning(
            "SHAP associations describe the FD002 model; they do not establish causation "
            "and are not an airworthiness determination."
        )
        ui.limitations_box(
            expl.get("limitations", []) or [], title="FD002 explainability limitations"
        )
    ui.freshness_badge(
        dl.REPORTS_DIR / "fd002_official_test_evaluation_v1.json", "FD002 official test freshness"
    )
    ui.freshness_badge(
        dl.REPORTS_DIR / "model_card_fd002_cp2.json", "FD002 RUL model card freshness"
    )
    ui.freshness_badge(
        dl.REPORTS_DIR / "explainability" / "fd002_rul_shap_summary.json", "FD002 SHAP freshness"
    )


def _render_fd003() -> None:
    ui.AeroCommandHeader(
        title="Model Performance & Explainability",
        subtitle="FD003 official RUL test and saved SHAP attributions",
        source_kinds=["nasa_fd003"],
        status="Dataset status: NASA C-MAPSS FD003 simulated 1-condition, 2-fault benchmark",
    )
    card = dl.load_fd003_rul_model_card()
    official = dl.load_fd003_official_test_eval()
    explanation = dl.load_fd003_rul_explanation()

    if official is not None:
        metrics = official.get("selected_model_metrics", {}) or {}
        ui.section("Official one-time test evaluation")
        ui.kpi_row(
            [
                {"label": "Test MAE", "value": f"{ui.fmt_num(metrics.get('mae'), 2)} cycles"},
                {"label": "Test RMSE", "value": f"{ui.fmt_num(metrics.get('rmse'), 2)} cycles"},
                {"label": "Test R²", "value": ui.fmt_num(metrics.get("r2"), 3)},
                {"label": "Test engines", "value": str(official.get("n_test_engines", "—"))},
            ]
        )
    else:
        st.warning("FD003 official test evaluation is unavailable.")

    if card is None:
        ui.missing_artifact("FD003 RUL model card", "reports/model_card_fd003_rul.json")
    else:
        ui.section("Selected FD003 RUL model")
        ui.AeroMetadataGrid(
            [
                {
                    "label": "Algorithm",
                    "value": "RandomForest",
                    "detail": "Frozen FD003 RUL model",
                },
                {
                    "label": "Scaling",
                    "value": str(card.get("selected_scaling", "none")),
                    "detail": "No feature scaling",
                },
                {
                    "label": "sensor_10",
                    "value": "Dropped",
                    "detail": "Not included in the selected model",
                },
            ],
            columns=3,
        )

    if explanation is None:
        ui.missing_artifact(
            "FD003 SHAP summary",
            "reports/explainability/fd003_rul_shap_summary.json",
        )
    else:
        importance = explanation.get("global_importance", []) or []
        ui.section("FD003 global SHAP importance")
        if importance:
            count = st.slider(
                "FD003 features to display",
                min_value=1,
                max_value=min(20, len(importance)),
                value=min(10, len(importance)),
                key="fd003_xai_global_feature_count",
            )
            top = importance[:count]
            ui.AeroChartPanel(
                title="FD003 global feature importance (mean |SHAP|)",
                description="Saved SHAP attributions for the frozen RandomForest RUL model.",
                render_fn=lambda: charts.render(
                    charts.bar_chart(
                        "FD003 mean |SHAP|",
                        [str(item.get("feature", "")) for item in top][::-1],
                        [float(item.get("mean_abs_shap", 0.0)) for item in top][::-1],
                        x_title="Mean |SHAP|",
                        y_title="Feature",
                        horizontal=True,
                        height=360,
                    )
                ),
                show_table=False,
            )
        st.warning(
            explanation.get(
                "causation_disclaimer",
                "SHAP attributions show model associations, not causation.",
            )
        )
        if explanation.get("feature_space_note"):
            st.caption(str(explanation["feature_space_note"]))
        ui.limitations_box(
            [str(item) for item in explanation.get("limitations", []) or []],
            title="FD003 explainability limitations",
        )

    for path, label in (
        (
            dl.REPORTS_DIR / "fd003_rul_official_test_evaluation.json",
            "FD003 official test freshness",
        ),
        (dl.REPORTS_DIR / "model_card_fd003_rul.json", "FD003 RUL model card freshness"),
        (
            dl.REPORTS_DIR / "explainability" / "fd003_rul_shap_summary.json",
            "FD003 SHAP freshness",
        ),
    ):
        ui.freshness_badge(path, label)


def render() -> None:
    """Render the Explainability (SHAP) page."""
    dataset = ui.get_active_dataset()
    if dataset == "FD003":
        _render_fd003()
        return
    if dataset == "FD002":
        _render_fd002()
        return
    ui.AeroCommandHeader(
        title="Model Performance & Explainability",
        subtitle="Global and per-prediction feature attributions for the RUL model",
        source_kinds=["nasa"],
        status="Dataset status: NASA C-MAPSS FD001 simulated",
    )
    card = dl.load_rul_model_card()
    if card:
        test = card.get("test_metrics", {}) or {}
        ui.kpi_row(
            [
                {"label": "Test MAE", "value": f"{ui.fmt_num(test.get('mae', 0.0), 2)} cycles"},
                {"label": "Test RMSE", "value": f"{ui.fmt_num(test.get('rmse', 0.0), 2)} cycles"},
                {"label": "Test R²", "value": ui.fmt_num(test.get("r2", 0.0), 3)},
            ]
        )
        st.caption(
            f"Selected model: {ui.fmt_model_name(card.get('best_model', '—'))} · "
            "NASA FD001 held-out test"
        )
    expl = dl.load_rul_explanation()
    if expl is None:
        ui.missing_artifact("SHAP summary", "reports/explainability/rul_shap_summary.json")
        comparison_tab, technical_tab = st.tabs(["Model comparison", "Technical details"])
        with comparison_tab:
            _render_model_evaluation(card)
        with technical_tab:
            ui.freshness_badge(
                dl.REPORTS_DIR / "model_card_baseline_v2.json",
                "RUL model card freshness",
            )
            _render_regeneration()
    else:
        global_tab, local_tab, comparison_tab, technical_tab = st.tabs(
            ["Global importance", "Local explanation", "Model comparison", "Technical details"]
        )
        with global_tab:
            _render_global(expl)
        with local_tab:
            _render_local(expl)
        with comparison_tab:
            _render_model_evaluation(card)
        with technical_tab:
            ui.freshness_badge(
                dl.REPORTS_DIR / "model_card_baseline_v2.json",
                "RUL model card freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "explainability" / "rul_shap_summary.json",
                "SHAP explanation freshness",
            )
            _render_methodology(expl)
            st.warning(
                "SHAP contributions describe feature associations in simulated FD001 data; "
                "they do not establish causation."
            )
            st.caption(expl.get("feature_space_note", ""))
            ui.limitations_box(
                expl.get("limitations", []) or [],
                title="Explainability limitations",
            )
            _render_regeneration()
