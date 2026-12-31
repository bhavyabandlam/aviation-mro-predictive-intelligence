"""Data Explorer & Quality page (NASA C-MAPSS FD001).

Visualises ``reports/eda/eda_report.json`` and the saved matplotlib plots in
``reports/eda/plots``. Shows data quality checks, sensor informativeness and
the train/test distribution-shift analysis.
"""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard import components as ui
from dashboard import data_loader as dl


def _fd003_table(filename: str, fallback: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path = dl.REPORTS_DIR / "eda_fd003" / filename
    if path.is_file():
        try:
            records = pd.read_csv(path).to_dict(orient="records")
            return [{str(key): value for key, value in item.items()} for item in records]
        except (OSError, ValueError, pd.errors.ParserError):
            pass
    return [item for item in fallback if isinstance(item, dict)]


def _sensor_names(report: dict[str, Any]) -> list[str]:
    """Collect every sensor name mentioned anywhere in the report."""
    names: list[str] = []
    for key in ("informative_sensors", "constant_sensors", "near_constant_sensors"):
        for name in report.get(key, []) or []:
            if isinstance(name, str) and name not in names:
                names.append(name)
    for section in ("shift_results", "trend_comparison", "correlation_results"):
        for name in report.get(section, {}) or {}:
            if name not in names:
                names.append(name)
    return names


def _render_kpi_cards(report: dict[str, Any]) -> None:
    """Show the compact dataset profile used to orient the analysis."""
    train = report.get("train_profile", {}) or {}
    test = report.get("test_profile", {}) or {}
    train_units = (train.get("unit_stats", {}) or {}).get("n_units", 0)
    test_units = (test.get("unit_stats", {}) or {}).get("n_units", 0)
    items = [
        {
            "label": "Train rows",
            "value": ui.fmt_num((train.get("shape", [0, 0]) or [0, 0])[0], 0),
            "helper": f"{train_units} engines",
        },
        {
            "label": "Test rows",
            "value": ui.fmt_num((test.get("shape", [0, 0]) or [0, 0])[0], 0),
            "helper": f"{test_units} engines (truncated)",
        },
        {
            "label": "Sensor quality",
            "value": (
                f"{len(report.get('informative_sensors', []) or [])} / "
                f"{len(report.get('constant_sensors', []) or [])}"
            ),
            "helper": "Informative / constant channels",
        },
    ]
    ui.kpi_row(items)


def _render_quality(report: dict[str, Any]) -> None:
    """Render the saved validation checks as a compact quality checklist."""
    ui.section("Data Quality Summary")
    findings: list[str] = []
    for profile in (
        report,
        report.get("train_profile", {}) or {},
        report.get("test_profile", {}) or {},
    ):
        for finding in profile.get("confirmatory_findings", []) or []:
            if str(finding) not in findings:
                findings.append(str(finding))
    if findings:
        columns = st.columns(2)
        for index, finding in enumerate(findings):
            with columns[index % len(columns)]:
                ui.AeroQualityCheck(finding)
    else:
        st.info("No confirmatory quality findings are recorded in the EDA report.")


def _render_sensors(report: dict[str, Any]) -> None:
    ui.section("Sensor Analysis")
    informative = report.get("informative_sensors", []) or []
    constant = report.get("constant_sensors", []) or []
    near_constant = report.get("near_constant_sensors", []) or []
    with st.expander("Sensor categories and full channel lists", expanded=False):
        col_informative, col_excluded = st.columns(2)
        with col_informative:
            ui.AeroSensorGroup("Informative sensors", informative)
            ui.AeroSensorGroup("Near-constant sensors", near_constant, accent="#9578E8")
        with col_excluded:
            ui.AeroSensorGroup("Constant / excluded sensors", constant, accent="#E7AE62")

    shift = report.get("shift_results", {}) or {}
    shifted = sum(
        1 for v in shift.values() if isinstance(v, dict) and not v.get("same_distribution", True)
    )
    total = len(shift)
    if total:
        ui.AeroStatusBadge(
            f"Train/test distribution shift: {shifted} of {total} sensors "
            "(Kolmogorov–Smirnov test, alpha=0.05)",
            "warn" if shifted else "ok",
        )


def _render_shift_details(report: dict[str, Any]) -> None:
    shift = report.get("shift_results", {}) or {}
    if not shift:
        ui.AeroEmptyState("No train/test distribution-shift results are available.")
        return
    rows = [
        {
            "Sensor": name,
            "KS statistic": round(result.get("statistic", 0.0), 4),
            "p-value": ui.fmt_pvalue(result.get("p_value")),
            "Same distribution": "Yes" if result.get("same_distribution") else "No",
        }
        for name, result in shift.items()
        if isinstance(result, dict)
    ]
    ui.data_table(rows)
    import pandas as pd

    ui.csv_export_button(pd.DataFrame(rows), "sensor_distribution_shift.csv")


def _render_trend_comparison(report: dict[str, Any]) -> None:
    trend = report.get("trend_comparison", {}) or {}
    if trend:
        rows = [
            {
                "Sensor": name,
                "Train slope": round(v.get("train_slope_mean", 0.0), 5),
                "Test slope": round(v.get("test_slope_mean", 0.0), 5),
                "Cohen's d": ui.fmt_num(v.get("cohen_d"), 3),
                "Effect": v.get("effect_size_interpretation", ""),
                "Significant": "Yes" if v.get("significant_difference") else "No",
            }
            for name, v in trend.items()
            if isinstance(v, dict)
        ]
        ui.section("Degradation-Rate Comparison (Train vs Test)")
        st.caption("Saved per-sensor slope comparison, including effect size and significance.")
        ui.data_table(rows)
        if rows:
            import pandas as pd

            df = pd.DataFrame(rows)
            ui.csv_export_button(df, "sensor_trend_comparison.csv")


def _render_rul(report: dict[str, Any]) -> None:
    rul = report.get("rul_stats", {}) or {}
    if not rul:
        return
    ui.section("Remaining Useful Life (RUL) Distribution")
    ui.kpi_row(
        [
            {"label": "Mean RUL", "value": ui.fmt_num(rul.get("mean", 0.0), 1)},
            {"label": "Median RUL", "value": ui.fmt_num(rul.get("median", 0.0), 1)},
            {"label": "Std Dev", "value": ui.fmt_num(rul.get("std", 0.0), 1)},
            {
                "label": "Range",
                "value": f"{rul.get('min')} - {rul.get('max')}",
            },
            {
                "label": "95% CI Mean",
                "value": f"{rul.get('ci95_lower', 0):.1f} - {rul.get('ci95_upper', 0):.1f}",
            },
            {
                "label": "95% CI Median",
                "value": (
                    f"{rul.get('ci95_median_lower', 0):.1f} - {rul.get('ci95_median_upper', 0):.1f}"
                ),
            },
        ]
    )


def _render_correlations(report: dict[str, Any]) -> None:
    """Render FR-04 Pearson/Spearman correlation results."""
    corr = report.get("correlation_results", {}) or {}
    if not corr:
        return
    ui.section("Correlation Analysis (Pearson + Spearman)")
    st.write(
        "Sensor correlations with RUL (train set, final-cycle readings per engine). "
        "Pearson measures linear association; Spearman measures monotonic association "
        "(robust to non-normality)."
    )
    rows = []
    for name, res in corr.items():
        p = res.get("pearson", {})
        s = res.get("spearman", {})
        rows.append(
            {
                "Sensor": name,
                "Pearson r": ui.fmt_num(p.get("statistic"), 4),
                "Pearson p": ui.fmt_pvalue(p.get("p_value")),
                "Spearman ρ": ui.fmt_num(s.get("statistic"), 4),
                "Spearman p": ui.fmt_pvalue(s.get("p_value")),
                "n": p.get("n") if p.get("n") is not None else "N/A",
            }
        )
    if rows:
        ui.data_table(rows)
        import pandas as pd

        df = pd.DataFrame(rows)
        ui.csv_export_button(df, "sensor_rul_correlation.csv")


def _render_stat_test(
    title: str,
    description: str,
    statistic_label: str,
    statistic: Any,
    p_value: Any,
    significant: bool,
    assumption_passed: bool,
    effect_label: str,
    effect_size: Any,
    effect_interpretation: str,
    interpretation: str,
    assumption_detail: str,
) -> None:
    """Render a concise statistical test summary with expandable detail."""
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(description)
        stat_col, p_col = st.columns(2)
        with stat_col:
            st.metric(statistic_label, ui.fmt_num(statistic, 4))
        with p_col:
            st.metric("p-value", ui.fmt_pvalue(p_value))
        result = "Statistically significant" if significant else "Not statistically significant"
        assumption = "Assumptions met" if assumption_passed else "Assumptions not met"
        st.caption(f"{result} · {assumption}")
        st.caption(f"{effect_label}: {ui.fmt_num(effect_size, 4)} ({effect_interpretation})")
        with st.expander("Interpretation and assumption details"):
            st.write(interpretation)
            if assumption_detail:
                st.write(assumption_detail)


def _render_statistical_tests(report: dict[str, Any]) -> None:
    """Present all saved confirmatory tests in a consistent, compact layout."""
    chi_square = report.get("chi_square_result", {}) or {}
    mann_whitney = report.get("mann_whitney_result", {}) or {}
    anova = report.get("anova_result", {}) or {}
    if not any(result and "error" not in result for result in (chi_square, mann_whitney, anova)):
        return

    ui.section("Statistical Tests")
    first_row = st.columns(2)
    if chi_square and "error" not in chi_square:
        with first_row[0]:
            _render_stat_test(
                "Chi-Square Test of Independence",
                (
                    f"{chi_square.get('sensor', 'sensor')} category and RUL category "
                    "(both split at their medians)."
                ),
                "Chi-square",
                chi_square.get("chi2_statistic", 0.0),
                chi_square.get("chi2_p_value", 0.0),
                bool(chi_square.get("significant")),
                bool(chi_square.get("assumption_passed")),
                "Cramér's V",
                chi_square.get("effect_size", 0.0),
                str(chi_square.get("effect_size_interpretation", "")),
                str(chi_square.get("interpretation", "")),
                str(chi_square.get("assumption_detail", "")),
            )
    if mann_whitney and "error" not in mann_whitney:
        with first_row[1]:
            _render_stat_test(
                "Mann–Whitney U Test",
                (
                    f"Final-cycle {mann_whitney.get('sensor', 'sensor')} values for "
                    "high- vs low-RUL engines (median split; non-parametric). "
                    f"High-RUL median: {ui.fmt_num(mann_whitney.get('high_rul_median', 0.0), 2)} · "
                    f"Low-RUL median: {ui.fmt_num(mann_whitney.get('low_rul_median', 0.0), 2)}."
                ),
                "U statistic",
                mann_whitney.get("statistic", 0.0),
                mann_whitney.get("p_value", 0.0),
                bool(mann_whitney.get("significant")),
                bool(mann_whitney.get("assumption_passed")),
                "Effect size",
                mann_whitney.get("effect_size", 0.0),
                str(mann_whitney.get("effect_size_interpretation", "")),
                str(mann_whitney.get("interpretation", "")),
                str(mann_whitney.get("assumption_detail", "")),
            )
    if anova and "error" not in anova:
        _render_stat_test(
            "One-Way ANOVA",
            (
                f"Final-cycle {anova.get('sensor', 'sensor')} values across engine "
                "cycle-length terciles."
            ),
            "F statistic",
            anova.get("statistic", 0.0),
            anova.get("p_value", 0.0),
            bool(anova.get("significant")),
            bool(anova.get("assumption_passed")),
            "Eta-squared",
            anova.get("effect_size", 0.0),
            str(anova.get("effect_size_interpretation", "")),
            str(anova.get("interpretation", "")),
            str(anova.get("assumption_detail", "")),
        )


def _render_correlation_heatmap(report: dict[str, Any]) -> None:
    """Sensor correlation heatmap built from the report correlation matrix."""
    cm = (report.get("train_profile", {}) or {}).get("correlation_matrix") or []
    if not cm or not cm[0]:
        ui.AeroEmptyState("No sensor correlation matrix available in the EDA report.")
        return
    columns = list(cm[0].keys())
    index = {name: i for i, name in enumerate(columns)}
    sensor_names = [c for c in columns if c.startswith("sensor_")]
    if len(sensor_names) < 2:
        ui.AeroEmptyState("At least two sensor columns are required for a correlation heatmap.")
        return
    z: list[list[float]] = []
    for si in sensor_names:
        row: list[float] = []
        for sj in sensor_names:
            if si == sj:
                row.append(1.0)
                continue
            val = cm[index[si]].get(sj)
            if val is None or val != val:
                val = float("nan")
            row.append(float(val))
        z.append(row)

    import plotly.graph_objects as go

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=sensor_names,
            y=sensor_names,
            colorscale="Viridis",
            colorbar={"title": "Pearson r"},
        )
    )

    ui.AeroChartPanel(
        title="Sensor Correlation Heatmap",
        description="Pearson correlation between numeric sensor signals (train set).",
        render_fn=lambda: charts.render(fig),
        show_table=False,
    )


def _render_missing_raw_data_error() -> None:
    st.error("Raw NASA FD001 data is unavailable; interactive sensor exploration cannot continue.")
    st.caption(
        "Provide the local data/raw/fd001/train_FD001.txt and "
        "data/raw/fd001/test_FD001.txt files. Synthetic data is not substituted."
    )


def _render_interactive_explorer(report: dict[str, Any]) -> None:
    """Explore observed FD001 sensor distributions and cycle-level means."""
    ui.section("Sensor exploration")
    names = _sensor_names(report)
    if not names:
        ui.AeroEmptyState("No sensor metadata available for interactive filtering.")
        return
    sensor = st.selectbox("Sensor", names, key="eda_sensor")
    analysis = st.radio(
        "Analysis",
        ["Train/test distribution", "Mean by cycle"],
        horizontal=True,
        key="eda_analysis",
    )
    shift = (report.get("shift_results", {}) or {}).get(sensor)
    trend = (report.get("trend_comparison", {}) or {}).get(sensor)
    corr = (report.get("correlation_results", {}) or {}).get(sensor)
    norm = (report.get("normality_results", {}) or {}).get(sensor)
    if analysis == "Train/test distribution":
        try:
            train = dl.load_fd001_split("train")
            test = dl.load_fd001_split("test")
        except FileNotFoundError:
            _render_missing_raw_data_error()
            return
        ui.AeroChartPanel(
            title=f"{sensor} observed distribution",
            description="Observed raw readings across the train and test splits.",
            render_fn=lambda: charts.render(
                charts.box_comparison_chart(
                    f"{sensor} train/test distribution",
                    {"Train": train[sensor].tolist(), "Test": test[sensor].tolist()},
                    x_title="Dataset",
                    y_title=sensor,
                    height=320,
                )
            ),
            caption=(
                "Box plots summarize observed sensor values; test trajectories are "
                "truncated by design."
            ),
            show_table=False,
        )
    else:
        split = st.selectbox("Dataset split", ["Train", "Test"], key="eda_cycle_split")
        try:
            observed = dl.load_fd001_split(split.lower())
        except FileNotFoundError:
            _render_missing_raw_data_error()
            return
        cycle_means = observed.groupby("cycle")[sensor].mean().reset_index(name="Mean sensor value")
        ui.AeroChartPanel(
            title=f"{sensor} mean by cycle · {split}",
            description="Mean observed sensor value across engines at each cycle.",
            render_fn=lambda data: charts.render(
                charts.line_chart(
                    f"{sensor} mean by cycle · {split}",
                    data["cycle"].tolist(),
                    data["Mean sensor value"].tolist(),
                    x_title="Cycle",
                    y_title=sensor,
                    height=320,
                )
            ),
            df=cycle_means,
            caption=(
                f"Mean across engines for each observed {split.lower()} cycle; "
                "this is descriptive, not a fault indicator."
            ),
            show_table=False,
        )
        ui.csv_export_button(cycle_means, f"{sensor}_{split.lower()}_cycle_means.csv")
    with st.expander(f"{sensor} statistical context", expanded=False):
        columns = st.columns(2)
        if isinstance(shift, dict):
            with columns[0]:
                st.markdown("**Train/test distribution**")
                st.caption(
                    f"KS statistic: {ui.fmt_num(shift.get('statistic'), 4)} · "
                    f"p-value: {ui.fmt_pvalue(shift.get('p_value'))} "
                    f"· same distribution: {shift.get('same_distribution')}"
                )
        if isinstance(trend, dict):
            with columns[1]:
                st.markdown("**Degradation-rate comparison**")
                st.caption(
                    f"Train slope: {ui.fmt_num(trend.get('train_slope_mean'), 5)} · "
                    f"test slope: {ui.fmt_num(trend.get('test_slope_mean'), 5)} · "
                    f"Cohen's d: {ui.fmt_num(trend.get('cohen_d'), 3)}"
                )
        if isinstance(corr, dict):
            p = corr.get("pearson", {}) or {}
            s = corr.get("spearman", {}) or {}
            with columns[0]:
                st.markdown("**Association with RUL**")
                st.caption(
                    f"Pearson r: {ui.fmt_num(p.get('statistic'), 4)} · "
                    f"Spearman ρ: {ui.fmt_num(s.get('statistic'), 4)}"
                )
        if isinstance(norm, dict):
            train_n = norm.get("train", {}) or {}
            test_n = norm.get("test", {}) or {}
            with columns[1]:
                st.markdown("**Normality (Shapiro p-value)**")
                st.caption(
                    f"Train: {ui.fmt_pvalue(train_n.get('shapiro_p_value'))} · "
                    f"Test: {ui.fmt_pvalue(test_n.get('shapiro_p_value'))}"
                )


def _render_plots(report: dict[str, Any]) -> None:
    ui.section("Saved EDA Plots")
    plots = report.get("plots", {}) or {}

    candidates = [
        ("rul", plots.get("rul")),
        ("cycles_per_unit", plots.get("cycles_per_unit")),
        ("train_correlation", plots.get("train_correlation")),
        ("test_correlation", plots.get("test_correlation")),
    ]
    from pathlib import Path

    columns = st.columns(2)
    shown = 0
    for name, path in candidates:
        if not path:
            continue
        p = Path(path)
        if not p.exists():
            continue
        caption = name.replace("_", " ").title()

        def _show_plot(p: Path = p, caption: str = caption) -> None:
            st.image(str(p), caption=caption, width="stretch")

        with columns[shown % len(columns)]:
            ui.AeroChartPanel(
                title=f"EDA Plot: {caption}",
                description="Saved matplotlib figure from the EDA report.",
                render_fn=_show_plot,
            )
        shown += 1
    if shown == 0:
        st.info("No saved EDA plots found in reports/eda/plots.")


def _render_fd002() -> None:
    ui.AeroCommandHeader(
        title="Data Explorer & Quality",
        subtitle="Exploratory analysis of the NASA C-MAPSS FD002 6-regime benchmark",
        source_kinds=["nasa_fd002"],
        status="Dataset status: NASA C-MAPSS FD002 simulated 6-regime",
    )
    report = dl.load_fd002_eda_report()
    if report is None:
        ui.missing_artifact("FD002 EDA report", "reports/eda_fd002/eda_fd002_report.json")
        return
    profiles = report.get("dataset_profiles", {}) or {}
    train_profile = profiles.get("train", {}) or {}
    test_profile = profiles.get("test", {}) or {}
    train_columns = train_profile.get("columns", []) or []
    test_columns = test_profile.get("columns", []) or []
    ui.kpi_row(
        [
            {
                "label": "Train rows",
                "value": format(
                    report.get("data_quality", {})
                    .get("train", {})
                    .get("n_rows", len(train_columns) and 53759),
                    ",",
                ),
                "helper": "260 engines",
            },
            {
                "label": "Test rows",
                "value": format(
                    report.get("data_quality", {})
                    .get("test", {})
                    .get("n_rows", len(test_columns) and 33991),
                    ",",
                ),
                "helper": "259 engines",
            },
            {"label": "Operating regimes", "value": "6", "helper": "KMeans analytical clusters"},
            {"label": "Sensor channels", "value": "21", "helper": "Recorded units"},
        ]
    )

    clusters = report.get("operating_condition_clusters", {}) or {}
    ui.section("Operating-Condition Clusters")
    train_sizes = clusters.get("train_sizes", {}) or {}
    test_sizes = clusters.get("test_sizes", {}) or {}
    centroids = clusters.get("centroids", []) or []
    rows = []
    for cluster_id in range(6):
        centroid = centroids[cluster_id] if cluster_id < len(centroids) else []
        rows.append(
            {
                "Cluster": cluster_id,
                "Train rows": train_sizes.get(str(cluster_id), "—"),
                "Test rows": test_sizes.get(str(cluster_id), "—"),
                "Setting 1": centroid[0] if len(centroid) > 0 else "—",
                "Setting 2": centroid[1] if len(centroid) > 1 else "—",
                "Setting 3": centroid[2] if len(centroid) > 2 else "—",
            }
        )
    ui.data_table(rows)
    st.caption(clusters.get("method", ""))

    ui.section("Sensor Classification")
    classifications = (
        report.get("constant_sensors_train", []) or report.get("constant_sensors_test", []) or []
    )
    informative = [r["sensor"] for r in classifications if r.get("classification") == "informative"]
    near_constant = [
        r["sensor"] for r in classifications if r.get("classification") == "near-constant"
    ]
    constant = [r["sensor"] for r in classifications if r.get("classification") == "constant"]
    col1, col2 = st.columns(2)
    with col1:
        ui.AeroSensorGroup("Informative sensors", informative)
        ui.AeroSensorGroup("Near-constant sensors", near_constant, accent="#9578E8")
    with col2:
        ui.AeroSensorGroup("Constant sensors", constant, accent="#E7AE62")
    st.warning(
        "Sensor caveats: sensor_01, sensor_05, sensor_18, and sensor_19 are flat "
        "across all 6 regimes; "
        "sensor_10 has discrete step artifacts and a -51.9σ spike in Cluster 4; "
        "sensor_16 varies only in Cluster 1."
    )

    ui.section("Exploratory Findings")
    for finding in report.get("findings", []) or []:
        st.markdown(f"- {escape(str(finding))}")
    for finding in report.get("assumptions_limitations", []) or []:
        st.caption(f"- {escape(str(finding))}")

    ui.section("Saved EDA Plots")
    plots = report.get("plots", []) or []
    shown = 0
    cols = st.columns(2)
    for index, filename in enumerate(plots):
        if not isinstance(filename, str):
            continue
        path = dl.FD002_EDA_PLOTS_DIR / filename
        if path.exists():
            with cols[index % 2]:
                st.image(str(path), caption=filename, width="stretch")
            shown += 1
    if shown == 0:
        st.info("No saved FD002 EDA plots were found.")
    ui.freshness_badge(
        dl.REPORTS_DIR / "eda_fd002" / "eda_fd002_report.json", "FD002 EDA report freshness"
    )


def _render_fd003() -> None:
    ui.AeroCommandHeader(
        title="Data Explorer & Quality",
        subtitle="Exploratory analysis of the NASA C-MAPSS FD003 single-condition benchmark",
        source_kinds=["nasa_fd003"],
        status="Dataset status: NASA C-MAPSS FD003 simulated 1-condition, 2-fault benchmark",
    )
    report = dl.load_fd003_eda_report()
    if report is None:
        ui.missing_artifact("FD003 EDA report", "reports/eda_fd003/eda_fd003_report.json")
        return

    datasets = report.get("datasets", []) or []
    ui.section("Dataset profile")
    ui.data_table(
        [
            {
                "Split": item.get("split", "—"),
                "Rows": item.get("rows", "—"),
                "Engines": item.get("engines", "—"),
                "Cycles": f"{item.get('cycle_min', '—')}–{item.get('cycle_max', '—')}",
                "Missing cells": item.get("missing_cells", "—"),
                "Duplicate rows": item.get("duplicate_rows", "—"),
            }
            for item in datasets
            if isinstance(item, dict)
        ]
    )

    assessment = report.get("assessment", {}) or {}
    conditions = assessment.get("operating_conditions", {}) or {}
    grouping = assessment.get("fault_mode_grouping", {}) or {}
    ui.section("Operating conditions and exploratory slope groups")
    ui.AeroMetadataGrid(
        [
            {
                "label": "Operating condition",
                "value": str(conditions.get("regime_count_inferred", "Single condition")),
                "detail": str(conditions.get("interpretation", "Single operating condition")),
            },
            {
                "label": "Exploratory slope groups",
                "value": str(grouping.get("selected_cluster_count", "Unavailable")),
                "detail": f"Silhouette {ui.fmt_num(grouping.get('silhouette_score'), 3)}",
            },
        ],
        columns=2,
    )
    st.caption(
        "Four-group late-life slope clustering is exploratory and descriptive only; "
        "these groups are not confirmed fault-mode labels."
    )

    sensor_records = report.get("sensor_characteristics", []) or []
    train_sensors = [
        item for item in sensor_records if isinstance(item, dict) and item.get("split") == "train"
    ]
    flat_sensors: list[str] = []
    for item in train_sensors:
        sensor = item.get("sensor")
        if item.get("classification") == "constant" and isinstance(sensor, str):
            flat_sensors.append(sensor)
    ui.section("Sensor characteristics")
    if train_sensors:
        ui.data_table(
            [
                {
                    "Sensor": item.get("sensor", "—"),
                    "Classification": item.get("classification", "—"),
                    "IQR": ui.fmt_num(item.get("iqr"), 4),
                    "Standard deviation": ui.fmt_num(item.get("std"), 4),
                }
                for item in train_sensors
            ]
        )
        if flat_sensors:
            st.caption(f"Constant training sensors: {', '.join(flat_sensors)}.")
        st.caption(
            "sensor_10 has zero IQR and is dropped from the selected RUL model; "
            "it is not one of the five fully constant channels."
        )
    else:
        st.info("FD003 sensor-characteristic records are unavailable.")

    ui.section("Operating settings")
    settings = _fd003_table(
        "fd003_settings_assessment.csv",
        report.get("settings", []) or [],
    )
    if settings:
        ui.data_table(settings)
    else:
        st.info("FD003 operating-settings records are unavailable.")

    ui.section("Exploratory engine slope groups")
    groups = _fd003_table(
        "fd003_exploratory_groups.csv",
        (assessment.get("fault_mode_grouping", {}) or {}).get("groups", []) or [],
    )
    if groups:
        ui.data_table(groups)
    else:
        st.info("FD003 exploratory slope-group records are unavailable.")
    st.caption(
        "The four slope groups are descriptive exploratory clusters only, not confirmed "
        "fault-mode labels."
    )

    for report_key, title, filename in (
        (
            "train_test_distribution_shift",
            "Train/test distribution shift",
            "fd003_distribution_shift.csv",
        ),
        ("degradation_trends", "Descriptive degradation trends", "fd003_degradation_trends.csv"),
    ):
        records = _fd003_table(filename, report.get(report_key, []) or [])
        ui.section(title)
        if records:
            ui.data_table([item for item in records if isinstance(item, dict)])
            ui.csv_export_button(pd.DataFrame(records), filename)
        else:
            st.info(f"{title} are unavailable.")

    limitations = report.get("limitations", []) or []
    if limitations:
        ui.limitations_box(
            [str(item) for item in limitations],
            title="FD003 EDA boundaries",
        )

    ui.section("Saved EDA plots")
    plot_dir = dl.FD003_EDA_PLOTS_DIR
    plots = report.get("plots", []) or []
    shown = 0
    if plot_dir.is_dir():
        columns = st.columns(2)
        for index, filename in enumerate(plots):
            if not isinstance(filename, str):
                continue
            path = plot_dir / filename
            if path.is_file():
                with columns[index % 2]:
                    st.image(str(path), caption=filename, width="stretch")
                shown += 1
    if shown == 0:
        st.info("No saved FD003 EDA PNG plots were found; report tables remain available.")
    ui.freshness_badge(
        dl.REPORTS_DIR / "eda_fd003" / "eda_fd003_report.json",
        "FD003 EDA report freshness",
    )


def render() -> None:
    """Render the Data Quality & EDA page."""
    dataset = ui.get_active_dataset()
    if dataset == "FD003":
        _render_fd003()
        return
    if dataset == "FD002":
        _render_fd002()
        return
    ui.AeroCommandHeader(
        title="Data Explorer & Quality",
        subtitle="Exploratory analysis of the NASA C-MAPSS FD001 benchmark",
        source_kinds=["nasa"],
        status="Dataset status: NASA C-MAPSS FD001 simulated",
    )
    report = dl.load_eda_report()
    if report is None:
        ui.missing_artifact("EDA report", "reports/eda/eda_report.json")
        return

    _render_kpi_cards(report)
    train = report.get("train_profile", {}) or {}
    test = report.get("test_profile", {}) or {}
    st.caption(
        f"Training duplicates: {(train.get('n_duplicates') or 0):,} · "
        f"test duplicates: {(test.get('n_duplicates') or 0):,} · "
        "test trajectories are truncated by design."
    )
    sensor_tab, quality_tab, evidence_tab, findings_tab = st.tabs(
        ["Sensor comparison", "Dataset quality", "Statistical evidence", "Findings & plots"]
    )
    with sensor_tab:
        _render_interactive_explorer(report)
    with quality_tab:
        _render_quality(report)
        _render_sensors(report)
    with evidence_tab:
        with st.expander("Train/test distribution shifts", expanded=False):
            _render_shift_details(report)
        with st.expander("Degradation-rate comparisons", expanded=False):
            _render_trend_comparison(report)
        with st.expander("Sensor correlations", expanded=False):
            _render_correlations(report)
        with st.expander("Confirmatory statistical tests", expanded=False):
            _render_statistical_tests(report)
        with st.expander("Training-set RUL profile", expanded=False):
            _render_rul(report)
        with st.expander("Training sensor-correlation heatmap", expanded=False):
            _render_correlation_heatmap(report)
    with findings_tab:
        ui.section("Exploratory findings")
        for finding in report.get("exploratory_findings", []) or []:
            text = str(finding)
            if text.startswith("Constant sensors (zero variance):"):
                text = (
                    "Constant sensors have zero variance; full channel list is in Sensor Analysis."
                )
            elif text.startswith("Informative sensors showing degradation trends:"):
                text = (
                    "Informative sensors show degradation trends; "
                    "full channel list is in Sensor Analysis."
                )
            elif text.startswith("Near-constant sensors (std < 1e-10):"):
                text = "No near-constant sensors were identified (std < 1e-10)."
            st.markdown(f"- {escape(text)}")
        _render_plots(report)
        ui.freshness_badge(
            dl.REPORTS_DIR / "eda" / "eda_report.json",
            "EDA report freshness",
        )
