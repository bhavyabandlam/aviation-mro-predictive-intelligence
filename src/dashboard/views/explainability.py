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

from typing import Any

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard import components as ui
from dashboard import data_loader as dl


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
                "Validation MAE (cycles)": round(model.get("val_mae", 0.0), 3),
                "Validation RMSE (cycles)": round(model.get("val_rmse", 0.0), 3),
                "Validation R²": round(model.get("val_r2", 0.0), 3),
            }
            for model in comparison
        ]
        ui.AeroChartPanel(
            title=f"Candidate models · {selected_metric}",
            description="Select a saved validation metric for model comparison.",
            render_fn=lambda d: charts.render(
                charts.bar_chart(
                    f"Candidate models · {selected_metric}",
                    d["Model"].tolist(),
                    [float(model.get(metric_key, 0.0)) for model in comparison],
                    x_title="Model",
                    y_title=axis_title,
                    color=color,
                    height=300,
                )
            ),
            df=pd.DataFrame(rows),
            caption="Model comparison uses the validation split; test metrics above are held out.",
            show_table=False,
        )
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
            ui.data_table(
                [
                    {
                        "Feature": t["feature"],
                        "SHAP value": round(t["shap_value"], 4),
                        "Effect": (
                            "Increases RUL (+)" if t["shap_value"] >= 0 else "Decreases RUL (-)"
                        ),
                        "Scaled value": round(
                            le["feature_values_scaled"].get(t["feature"], 0.0), 4
                        ),
                        "Raw value": round(le["feature_values_raw"].get(t["feature"], 0.0), 4),
                    }
                    for t in top
                ]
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


def render() -> None:
    """Render the Explainability (SHAP) page."""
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
