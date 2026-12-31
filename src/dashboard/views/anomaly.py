"""Anomaly Analysis page (NASA C-MAPSS FD001).

Renders the IsolationForest anomaly model card: threshold, contamination
sweep, score distributions, per-engine anomaly rates and sensor attributions.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard import charts, cockpit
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
            "No test observations crossed the saved cutoff; showing flagged validation rows."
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


def _render_fd002_diagnostics() -> None:
    card = dl.load_fd002_anomaly_model_card()
    if card is None:
        ui.missing_artifact("FD002 anomaly model card", "reports/model_card_fd002_anomaly.json")
        return
    st.warning(
        "Validation-only view: outputs are anomaly candidates, not confirmed faults. "
        "The official FD002 test set was not evaluated for anomaly detection."
    )
    train = card.get("train_stats", {}) or {}
    val = card.get("validation_stats", {}) or {}
    contamination = card.get("contamination", (card.get("config") or {}).get("contamination", 0.05))
    ui.kpi_row(
        [
            {
                "label": "Train rows",
                "value": f"{train.get('n_rows', 0):,}",
                "helper": f"{train.get('n_engines', 0)} engines",
            },
            {
                "label": "Validation rows",
                "value": f"{val.get('n_rows', 0):,}",
                "helper": f"{val.get('n_engines', 0)} engines",
            },
            {
                "label": "Validation candidates",
                "value": f"{val.get('n_anomaly_candidates', 0):,}",
                "helper": f"of {val.get('n_rows', 0):,} validation rows",
            },
            {
                "label": "Contamination",
                "value": ui.fmt_num(contamination, 3),
                "helper": "Documented baseline",
            },
            {
                "label": "Threshold",
                "value": (
                    f"{card['threshold']:.2e}"
                    if isinstance(card.get("threshold"), (int, float))
                    and 0 < abs(card["threshold"]) < 1e-4
                    else ui.fmt_num(card.get("threshold"), 4)
                ),
            },
            {
                "label": "Validation anomaly rate",
                "value": ui.fmt_pct((val.get("anomaly_rate") or 0) * 100, 2),
            },
        ]
    )
    per_engine = dl.load_fd002_anomaly_per_engine()
    if per_engine is None:
        st.info("FD002 per-engine validation anomaly CSV is unavailable.")
    else:
        df = per_engine.copy()
        df["Anomaly Rate (%)"] = (df["anomaly_rate"] * 100).round(3)
        ui.AeroChartPanel(
            title="Validation anomaly-rate distribution",
            description="Per-engine descriptive anomaly rates across 52 validation engines.",
            render_fn=lambda d: charts.render(
                charts.histogram_chart(
                    "Validation anomaly-rate distribution",
                    d["Anomaly Rate (%)"].tolist(),
                    x_title="Anomaly rate (%)",
                    y_title="Engine count",
                    bins=20,
                    color=charts.AMBER,
                    height=340,
                )
            ),
            df=df,
            show_table=False,
        )
        with st.expander("Per-engine validation anomaly evidence", expanded=False):
            st.dataframe(
                df.sort_values("Anomaly Rate (%)", ascending=False),
                width="stretch",
                hide_index=True,
            )
        ui.csv_export_button(df, "fd002_per_engine_validation_anomaly_rates.csv")
    context = card.get("sensor_context", {}) or {}
    top = context.get("top_sensors_among_flagged", {}) or {}
    ui.section("Descriptive Sensor Context")
    ui.data_table(
        [
            {"Sensor/feature": name, "Flagged-row count": count}
            for name, count in sorted(top.items(), key=lambda item: item[1], reverse=True)
        ]
    )
    st.caption(context.get("note", ""))
    ui.limitations_box(
        [
            "Outputs are anomaly candidates (not confirmed faults).",
            "The official FD002 test set was not evaluated.",
            "No precision/recall claimed; no contamination sweep performed.",
            (
                "sensor_01, sensor_05, sensor_18, and sensor_19 are flat "
                "across all 6 operating regimes."
            ),
            "sensor_10 has discrete step artifacts with a z-score spike up to -51.9σ in Cluster 4.",
            (
                "sensor_16 varies only in Cluster 1; this can heavily influence "
                "sensor_16_lag1/diff1 and sensor_10_diff1 flags."
            ),
            *(card.get("limitations", []) or []),
        ],
        title="FD002 anomaly caveats",
    )
    ui.freshness_badge(
        dl.REPORTS_DIR / "model_card_fd002_anomaly.json", "FD002 anomaly model card freshness"
    )


def _render_fd003_diagnostics() -> None:
    card = dl.load_fd003_anomaly_model_card()
    if card is None:
        ui.missing_artifact("FD003 anomaly model card", "reports/model_card_fd003_anomaly.json")
        return

    st.warning(
        "FD003 outputs are unsupervised candidate scores only. There are no confirmed "
        "anomaly labels, precision/recall is not established, and the official test set "
        "was not evaluated for anomaly detection."
    )
    context = card.get("candidate_sensor_context", {}) or {}
    ui.kpi_row(
        [
            {
                "label": "Validation candidates",
                "value": f"{card.get('validation_candidates', 0):,}",
                "helper": f"of {card.get('validation_rows', 0):,} validation rows",
            },
            {
                "label": "Validation candidate rate",
                "value": ui.fmt_pct((card.get("validation_candidate_rate") or 0) * 100, 2),
            },
            {
                "label": "Training early-life candidate rate",
                "value": ui.fmt_pct((card.get("training_early_candidate_rate") or 0) * 100, 2),
                "helper": "Early-life training assumption",
            },
            {
                "label": "Contamination assumption",
                "value": ui.fmt_num(card.get("contamination_assumption"), 3),
            },
        ]
    )

    per_engine = dl.load_fd003_anomaly_per_engine()
    ui.section("Validation candidates by engine")
    if per_engine is None:
        st.info("FD003 per-engine validation anomaly CSV is unavailable.")
    else:
        ui.data_table(
            [
                {str(key): value for key, value in row.items()}
                for row in per_engine.to_dict(orient="records")
            ]
        )
        ui.csv_export_button(per_engine, "fd003_per_engine_validation_candidate_rates.csv")

    ui.section("Descriptive candidate sensor context")
    features = context.get("top_features", []) or []
    if features:
        ui.data_table(
            [
                {
                    "Feature slot": item.get("feature", "—"),
                    "Occurrence count": item.get("count", "—"),
                }
                for item in features
                if isinstance(item, dict)
            ]
        )
        st.caption(
            "Counts are top-3 robust-scaled deviation feature-slot occurrences across "
            "flagged rows; they are not deduplicated by row and are not causal attributions."
        )
    else:
        st.info("FD003 candidate sensor-context counts are unavailable.")

    ui.limitations_box(
        [str(item) for item in card.get("limitations", []) or []],
        title="FD003 anomaly evaluation boundaries",
    )
    ui.freshness_badge(
        dl.REPORTS_DIR / "model_card_fd003_anomaly.json",
        "FD003 anomaly model card freshness",
    )


def _render_fd001_diagnostics() -> None:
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


def render() -> None:
    """Render engine triage first, then saved anomaly diagnostics."""
    dataset = ui.get_active_dataset()
    engine_id = ui.AeroCommandHeader(
        title="Anomaly Analysis",
        subtitle="Saved anomaly review evidence · candidates are not confirmed faults",
        source_kinds=[{"FD001": "nasa", "FD002": "nasa_fd002", "FD003": "nasa_fd003"}[dataset]],
        eyebrow="COMMAND CONSOLE / ANOMALY REVIEW",
        engine_options=cockpit.engine_options(dataset, "anomaly"),
        engine_key=f"aero_engine_{dataset.lower()}_anomaly",
    )
    failure_tab, diagnostics_tab = st.tabs(["Failure Cockpit", "Model Diagnostics"])
    with failure_tab:
        cockpit.render_engine_cockpit(cockpit.build_engine_evidence(dataset, engine_id, "anomaly"))
    with diagnostics_tab:
        if dataset == "FD003":
            _render_fd003_diagnostics()
        elif dataset == "FD002":
            _render_fd002_diagnostics()
        else:
            _render_fd001_diagnostics()
