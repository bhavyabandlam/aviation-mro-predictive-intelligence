"""Anomaly Analysis page (NASA C-MAPSS FD001).

Renders the IsolationForest anomaly model card: threshold, contamination
sweep, score distributions, per-engine anomaly rates and sensor attributions.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard import charts
from dashboard import components as ui
from dashboard import data_loader as dl


def _render_threshold(card: dict[str, Any]) -> None:
    test = card.get("test_flagged_summary", {}) or {}
    ui.kpi_row(
        [
            {
                "label": "Threshold (score)",
                "value": ui.fmt_num(card.get("default_threshold", 0.0), 4),
                "helper": "Saved decision cutoff",
            },
            {
                "label": "Test candidates",
                "value": f"{test.get('n_flagged', 0):,} / {test.get('n_total', 0):,}",
                "helper": "Observations above the saved cutoff",
            },
            {
                "label": "Test Anomaly Rate (%)",
                "value": ui.fmt_pct((test.get("anomaly_rate") or 0) * 100, 2),
                "helper": "Unsupervised review candidates",
            },
        ]
    )


def _render_score_dist(card: dict[str, Any]) -> None:
    dist = card.get("score_distributions", {}) or {}
    rows = []
    labels: list[str] = []
    q1: list[float] = []
    medians: list[float] = []
    q3: list[float] = []
    for split in ("train", "val", "test"):
        d = dist.get(split, {}) or {}
        if not d:
            continue
        pct = d.get("percentiles", {}) or {}
        labels.append(split.title())
        q1.append(float(pct.get("25%", 0.0)))
        medians.append(float(pct.get("50%", 0.0)))
        q3.append(float(pct.get("75%", 0.0)))
        rows.append(
            {
                "Split": split,
                "Mean": round(d.get("mean", 0.0), 4),
                "Std": round(d.get("std", 0.0), 4),
                "Min": round(d.get("min", 0.0), 4),
                "p1": round(pct.get("1%", 0.0), 4),
                "p25": round(pct.get("25%", 0.0), 4),
                "p50": round(pct.get("50%", 0.0), 4),
                "p75": round(pct.get("75%", 0.0), 4),
                "p99": round(pct.get("99%", 0.0), 4),
                "Max": round(d.get("max", 0.0), 4),
            }
        )
    if rows:
        selected_splits = st.multiselect(
            "Compare data splits",
            options=labels,
            default=labels,
            key="anomaly_score_splits",
        )
        visible_indices = [labels.index(split) for split in selected_splits]
        if not visible_indices:
            st.info("Select at least one split to compare anomaly scores.")
            return
        threshold = card.get("default_threshold")
        ui.AeroChartPanel(
            title="Anomaly score distribution by split",
            description="Saved median anomaly score with the 25th–75th percentile range.",
            render_fn=lambda: charts.render(
                charts.quantile_range_chart(
                    "Anomaly score distribution by split",
                    [labels[index] for index in visible_indices],
                    [medians[index] for index in visible_indices],
                    [q1[index] for index in visible_indices],
                    [q3[index] for index in visible_indices],
                    y_title="Anomaly decision score",
                    height=340,
                    threshold=float(threshold) if threshold is not None else None,
                )
            ),
            caption=(
                "Bars show the saved median and whiskers the interquartile range. "
                "The dashed line is the saved decision threshold. Scores are not "
                "confirmed fault labels."
            ),
            show_table=False,
        )
        with st.expander("Full score distribution statistics", expanded=False):
            ui.data_table(rows)
    else:
        st.info("No score distributions recorded.")


def _render_per_engine(card: dict[str, Any]) -> None:
    per_engine = (card.get("test_flagged_summary", {}) or {}).get("per_engine", {}) or {}
    if per_engine:
        import pandas as pd

        df = pd.DataFrame(
            {
                "Engine": list(per_engine.keys()),
                "Anomaly Rate": [round(v * 100, 3) for v in per_engine.values()],
            }
        )
        df = df.sort_values("Anomaly Rate", ascending=False)
        ui.AeroChartPanel(
            title="Test anomaly-rate distribution",
            description="Distribution of per-engine test anomaly rates, expressed as a percentage.",
            render_fn=lambda d: charts.render(
                charts.histogram_chart(
                    "Test anomaly-rate distribution",
                    d["Anomaly Rate"].tolist(),
                    x_title="Anomaly rate per engine (%)",
                    y_title="Engine count",
                    bins=20,
                    color=charts.AMBER,
                    height=340,
                )
            ),
            df=df,
            caption=(
                f"Distribution covers {len(df)} test engines. "
                "Highest-rate engines are listed below; "
                "the complete values are available in the CSV export."
            ),
            show_table=False,
        )
    # CSV export for per-engine anomaly rates
    if per_engine:
        import pandas as pd

        df = pd.DataFrame(
            {
                "Engine": list(per_engine.keys()),
                "Anomaly Rate (%)": [round(v * 100, 3) for v in per_engine.values()],
            }
        )
        with st.expander("Per-engine anomaly-rate evidence", expanded=False):
            st.dataframe(
                df.sort_values("Anomaly Rate (%)", ascending=False),
                width="stretch",
                hide_index=True,
            )
        ui.csv_export_button(df, "per_engine_anomaly_rates.csv")
    else:
        st.info("No per-engine anomaly rates recorded.")


def _render_attributions(card: dict[str, Any]) -> None:
    ui.section("Sensor Attributions (Flagged Observations)")
    attributions = card.get("sensor_attributions_test", []) or []
    source_label = "test"
    if not attributions:
        attributions = card.get("sensor_attributions_val", []) or []
        source_label = "validation"
    if not attributions:
        st.info("No sensor attributions recorded.")
        return
    if source_label == "validation":
        st.caption(
            "No test observations crossed the saved cutoff; "
            "showing flagged validation rows."
        )
    rows = []
    for item in attributions:
        top = item.get("top_sensors", []) or []
        top_str = ", ".join(f"{name} ({contrib:.1f})" for name, contrib in top)
        rows.append(
            {
                "Unit": item.get("unit_id"),
                "Cycle": item.get("cycle"),
                "Anomaly Score": round(item.get("anomaly_score", 0.0), 4),
                "Top Sensors": top_str,
            }
        )
    units = sorted({str(row["Unit"]) for row in rows if row["Unit"] is not None})
    selected_unit = st.selectbox(
        "Filter sensor attributions by engine",
        ["All engines", *units],
        key="anomaly_attribution_unit",
    )
    visible_rows = (
        rows
        if selected_unit == "All engines"
        else [row for row in rows if str(row["Unit"]) == selected_unit]
    )
    st.caption(
        f"Showing {min(len(visible_rows), 10)} of {len(visible_rows)} matching records "
        f"({len(rows)} saved total)."
    )
    ui.data_table(visible_rows[:10], max_rows=10)
    if rows:
        import pandas as pd

        df = pd.DataFrame(rows)
        with st.expander("Complete sensor attribution evidence", expanded=False):
            st.dataframe(
                df,
                width="stretch",
                hide_index=True,
            )
        ui.csv_export_button(df, "sensor_attributions.csv")


def _render_sweep(card: dict[str, Any]) -> None:
    sweep = card.get("contamination_sweep", {}) or {}
    if not sweep:
        return
    ui.section("Contamination Sweep (threshold sensitivity)")
    rows = []
    for cont, r in sweep.items():
        if not isinstance(r, dict):
            continue
        rows.append(
            {
                "Contamination": cont,
                "Threshold": round(r.get("threshold", 0.0), 4),
                "Train Rate": round(r.get("train_anomaly_rate", 0.0), 4),
                "Val Rate": round(r.get("val_anomaly_rate", 0.0), 4),
                "Test Rate": round(r.get("test_anomaly_rate", 0.0), 4),
            }
        )
    if rows:
        ui.data_table(rows)


def render() -> None:
    """Render the Anomaly Detection page."""
    ui.AeroCommandHeader(
        title="Anomaly Analysis",
        subtitle="Unsupervised IsolationForest scoring of engine sensor data",
        source_kinds=["nasa"],
        status="Dataset status: NASA C-MAPSS FD001 simulated",
    )
    card = dl.load_anomaly_model_card()
    if card is None:
        ui.missing_artifact("anomaly model card", "reports/anomaly_model_card.json")
        return

    st.caption(
        "Anomaly flags are unsupervised review candidates from simulated FD001 data; "
        "they are not verified failures or maintenance findings."
    )
    _render_threshold(card)
    score_tab, flagged_tab, engine_tab, threshold_tab = st.tabs(
        ["Score analysis", "Flagged observations", "Engine rates", "Threshold evidence"]
    )
    with score_tab:
        _render_score_dist(card)
    with flagged_tab:
        _render_attributions(card)
    with engine_tab:
        _render_per_engine(card)
    with threshold_tab:
        ui.section("Threshold sensitivity")
        val = card.get("val_flagged_summary", {}) or {}
        ui.AeroMetadataGrid(
            [
                {
                    "label": "Train Contamination (fraction)",
                    "value": ui.fmt_num(card.get("default_contamination", 0.0), 4),
                    "detail": "Saved training fraction",
                },
                {
                    "label": "Val Anomaly Rate (%)",
                    "value": ui.fmt_pct((val.get("anomaly_rate") or 0) * 100, 2),
                    "detail": f"{val.get('n_flagged', 0)} flagged observations",
                },
                {
                    "label": "Model card freshness",
                    "value": dl.artefact_freshness(dl.REPORTS_DIR / "anomaly_model_card.json")
                    or "Unknown",
                    "detail": "Saved report modification time · UTC",
                },
            ],
            columns=3,
        )
        _render_sweep(card)
        ui.section("Saved model artifact")
        detector = dl.load_anomaly_detector()
        if detector is None:
            st.warning("anomaly_model.pkl present but could not be loaded.")
        else:
            st.success(
                f"Loaded IsolationForest with {len(detector.feature_names)} features "
                f"and threshold {detector.threshold_:.4f}."
            )
    ui.AeroProvenanceFooter(
        [
            "Sources: NASA C-MAPSS FD001 (simulated) + Synthetic MRO (seed=42)",
            "All business figures are synthetic and not real airline records.",
        ]
    )
