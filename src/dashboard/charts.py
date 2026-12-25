"""Plotly chart builders for the dashboard (presentation only).

All figures share one dark aviation template and are built purely from
caller-supplied values read from saved artefacts — nothing is computed or
fabricated here. Every chart is paired by callers with a text caption and a
data-table companion so meaning never depends on colour alone (NFR-10).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.theme import (
    BLUE,
    CRITICAL,
    CYAN,
    PRIMARY_TEXT,
    SECONDARY_TEXT,
    SUCCESS,
    SUNKEN_BG,
    VIOLET,
    WARNING,
)

SKY = BLUE
AMBER = WARNING
GREEN = SUCCESS
ROSE = CRITICAL
TEXT_MAIN = PRIMARY_TEXT
TEXT_MUTED = SECONDARY_TEXT
GRID = "rgba(148,163,184,0.08)"
COLORWAY = [SKY, AMBER, ROSE, CYAN, VIOLET, GREEN]


def _style(fig: go.Figure, *, title: str, x_title: str, y_title: str, height: int) -> go.Figure:
    has_legend = bool(fig.layout.showlegend)
    fig.update_layout(
        title=None,
        meta={"chart_title": title},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SUNKEN_BG,
        font={"color": TEXT_MUTED, "family": "Segoe UI, sans-serif", "size": 10.5},
        colorway=COLORWAY,
        height=height,
        margin={"l": 78, "r": 32, "t": 68 if has_legend else 38, "b": 68},
        showlegend=has_legend,
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1.16,
            "xanchor": "left",
            "yanchor": "bottom",
            "font": {"color": TEXT_MUTED, "size": 11},
            "bgcolor": "rgba(0,0,0,0)",
        },
        xaxis={
            "title": {"text": x_title},
            "showgrid": False,
            "color": TEXT_MUTED,
            "zerolinecolor": GRID,
            "automargin": True,
            "tickfont": {"size": 10.5, "color": TEXT_MUTED},
            "title_font": {"size": 10.5, "color": TEXT_MUTED},
        },
        yaxis={
            "title": {"text": y_title},
            "gridcolor": GRID,
            "color": TEXT_MUTED,
            "zerolinecolor": GRID,
            "automargin": True,
            "tickfont": {"size": 10.5, "color": TEXT_MUTED},
            "title_font": {"size": 10.5, "color": TEXT_MUTED},
        },
        hoverlabel={
            "bgcolor": "#0C1422",
            "bordercolor": "rgba(148,163,184,0.14)",
            "font": {"color": TEXT_MAIN, "family": "Segoe UI, sans-serif", "size": 10.5},
        },
        hovermode="closest",
        autosize=True,
    )
    return fig


def bar_chart(
    title: str,
    labels: Sequence[Any],
    values: Sequence[float],
    *,
    x_title: str = "",
    y_title: str = "",
    color: str = SKY,
    horizontal: bool = False,
    height: int = 360,
) -> go.Figure:
    """Build a single-series bar figure (vertical or horizontal)."""
    marker = {"color": color, "line": {"color": color, "width": 1}}
    fig = go.Figure()
    if horizontal:
        fig.add_trace(
            go.Bar(
                x=list(values),
                y=[str(label) for label in labels],
                orientation="h",
                marker=marker,
                hovertemplate="%{y}: %{x:,.3f}<extra></extra>",
            )
        )
        fig.update_layout(yaxis={"autorange": "reversed"})
        return _style(
            fig,
            title=title,
            x_title=x_title or y_title,
            y_title=y_title or x_title,
            height=height,
        )
    fig.add_trace(
        go.Bar(
            x=[str(label) for label in labels],
            y=list(values),
            marker=marker,
            hovertemplate="%{x}: %{y:,.3f}<extra></extra>",
        )
    )
    return _style(fig, title=title, x_title=x_title, y_title=y_title, height=height)


def diverging_bar_chart(
    title: str,
    labels: Sequence[Any],
    values: Sequence[float],
    *,
    x_title: str = "SHAP value",
    height: int = 340,
) -> go.Figure:
    """Horizontal diverging bar figure: positives vs negatives by colour."""
    vals = list(values)
    colors = [SKY if v >= 0 else ROSE for v in vals]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=vals,
            y=[str(label) for label in labels],
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            hovertemplate="%{y}: %{x:+.4f}<extra></extra>",
        )
    )
    fig.update_layout(yaxis={"autorange": "reversed"})
    return _style(fig, title=title, x_title=x_title, y_title="", height=height)


def line_chart(
    title: str,
    x_values: Sequence[Any],
    y_values: Sequence[float],
    *,
    x_title: str = "",
    y_title: str = "",
    color: str = BLUE,
    height: int = 360,
) -> go.Figure:
    """Build a single-series line figure with markers."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(x_values),
            y=list(y_values),
            mode="lines+markers",
            marker={"color": color, "size": 5},
            line={"color": color, "width": 2.5},
            hovertemplate="%{x}<br>%{y}<extra></extra>",
        )
    )
    return _style(fig, title=title, x_title=x_title, y_title=y_title, height=height)


def histogram_chart(
    title: str,
    values: Sequence[float],
    *,
    x_title: str,
    y_title: str = "Count",
    bins: int = 20,
    color: str = BLUE,
    height: int = 360,
) -> go.Figure:
    """Build a compact histogram for an observed numeric distribution."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=[float(value) for value in values],
            nbinsx=bins,
            marker={"color": color, "line": {"color": "#16263B", "width": 1}},
            hovertemplate=f"{x_title}: %{{x}}<br>{y_title}: %{{y:,.3f}}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.08)
    return _style(fig, title=title, x_title=x_title, y_title=y_title, height=height)


def box_comparison_chart(
    title: str,
    groups: dict[str, Sequence[float]],
    *,
    x_title: str,
    y_title: str,
    height: int = 320,
) -> go.Figure:
    """Compare observed numeric distributions across named groups."""
    fig = go.Figure()
    for label, values in groups.items():
        observations = [float(value) for value in values]
        if observations:
            fig.add_trace(
                go.Box(
                    y=observations,
                    name=label,
                    boxpoints=False,
                    hovertemplate=(f"{label}<br>{y_title}: %{{y:,.4f}}<extra></extra>"),
                )
            )
    fig.update_layout(showlegend=len(fig.data) > 1, boxmode="group")
    return _style(fig, title=title, x_title=x_title, y_title=y_title, height=height)


def quantile_range_chart(
    title: str,
    labels: Sequence[str],
    median: Sequence[float],
    q1: Sequence[float],
    q3: Sequence[float],
    *,
    y_title: str,
    height: int = 340,
    threshold: float | None = None,
) -> go.Figure:
    """Compare saved medians and interquartile ranges without raw observations."""
    medians = [float(value) for value in median]
    lower = [float(value) for value in q1]
    upper = [float(value) for value in q3]
    fig = go.Figure(
        data=go.Bar(
            x=[str(label) for label in labels],
            y=medians,
            marker={"color": SKY},
            error_y={
                "type": "data",
                "array": [high - middle for high, middle in zip(upper, medians, strict=True)],
                "arrayminus": [middle - low for middle, low in zip(medians, lower, strict=True)],
                "visible": True,
                "thickness": 2,
                "width": 7,
            },
            customdata=[[low, high] for low, high in zip(lower, upper, strict=True)],
            hovertemplate=(
                "%{x}<br>Median: %{y:.4f}<br>25th: %{customdata[0]:.4f}"
                "<br>75th: %{customdata[1]:.4f}<extra></extra>"
            ),
        )
    )
    if threshold is not None:
        fig.add_hline(
            y=float(threshold),
            line_color=AMBER,
            line_dash="dash",
            annotation_text=f"Saved cutoff {threshold:.4f}",
            annotation_position="bottom right",
        )
    return _style(fig, title=title, x_title="Dataset split", y_title=y_title, height=height)


def rul_horizon_chart(
    elapsed_cycles: int,
    predicted_rul: float,
    observed_rul: float | None,
    *,
    max_cycle: int | None = None,
    height: int = 112,
) -> go.Figure:
    """Compare elapsed cycles with saved predicted and observed remaining RUL."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Elapsed",
            x=[max(0, int(elapsed_cycles))],
            y=["Engine horizon"],
            orientation="h",
            marker={"color": "#33465E"},
            text=[f"{max(0, int(elapsed_cycles)):,}"],
            textposition="inside",
            insidetextanchor="middle",
            textfont={"color": TEXT_MAIN, "size": 10},
            hovertemplate="Elapsed: %{x:,.0f} cycles<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Predicted",
            x=[max(0.0, float(predicted_rul))],
            y=["Engine horizon"],
            orientation="h",
            marker={"color": SKY},
            text=[f"{max(0.0, float(predicted_rul)):.1f}"],
            textposition="inside",
            insidetextanchor="middle",
            textfont={"color": TEXT_MAIN, "size": 10},
            hovertemplate="Predicted RUL: %{x:,.1f} cycles<extra></extra>",
        )
    )
    if observed_rul is not None:
        observed_end = max(0, int(elapsed_cycles)) + float(observed_rul)
        fig.add_shape(
            type="line",
            x0=observed_end,
            x1=observed_end,
            y0=0,
            y1=1,
            yref="paper",
            line={"color": AMBER, "width": 2.5, "dash": "solid"},
        )
        fig.add_annotation(
            x=observed_end,
            y=1.08,
            yref="paper",
            text=f"Obs {observed_end:.0f}",
            xanchor="right",
            yanchor="bottom",
            showarrow=False,
            font={"color": AMBER, "size": 10},
        )
    cycle_limit = max(0, int(max_cycle if max_cycle is not None else elapsed_cycles))
    axis_max = max(cycle_limit * 1.12, 100)
    fig.update_layout(
        barmode="stack",
        showlegend=False,
        xaxis={
            "range": [0, axis_max],
            "rangemode": "tozero",
            "tickformat": ",d",
            "title": {"text": "Cycles", "font": {"size": 10.5}, "standoff": 10},
            "nticks": 4,
            "showticklabels": True,
            "ticks": "outside",
            "showgrid": False,
            "zeroline": False,
            "automargin": True,
        },
        yaxis={"showticklabels": False, "showgrid": False, "automargin": True},
    )
    styled = _style(
        fig,
        title="Saved remaining-life estimate",
        x_title="Cycle count",
        y_title="",
        height=height,
    )
    styled.update_layout(
        margin={"l": 12, "r": 20, "t": 28, "b": 40},
        xaxis={
            "range": [0, axis_max],
            "title": {"text": "Cycles", "font": {"size": 10.5}, "standoff": 10},
            "automargin": True,
        },
    )
    return styled


def degradation_state_chart(
    cycles: Sequence[int],
    rul_values: Sequence[float],
    *,
    height: int = 220,
) -> go.Figure:
    """Plot saved or explicitly derived remaining-RUL observations by cycle.

    The saved reports do not define health-state thresholds, so this chart
    intentionally shows the numeric RUL evidence without inventing categories.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[int(cycle) for cycle in cycles],
            y=[float(value) for value in rul_values],
            mode="lines",
            line={"color": SKY, "width": 2, "shape": "hv"},
            hovertemplate="Cycle %{x:,.0f}<br>Remaining RUL %{y:,.1f} cycles<extra></extra>",
            name="Saved / derived RUL",
        )
    )
    return _style(
        fig,
        title="Remaining RUL evidence by cycle",
        x_title="Cycle",
        y_title="Remaining RUL (cycles)",
        height=height,
    )


def sensor_trajectory_stack(
    selected: Any,
    baseline: Any,
    sensor_columns: Sequence[str],
    anomaly_cycles: Sequence[int],
    *,
    height: int = 300,
) -> go.Figure:
    """Stack up to three saved sensor trajectories against train averages."""
    columns = [column for column in sensor_columns if column in getattr(selected, "columns", ())][
        :3
    ]
    fig = make_subplots(
        rows=max(1, len(columns)),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.13,
    )
    cycle_values = selected["cycle"].tolist() if "cycle" in selected else []
    for row, column in enumerate(columns, start=1):
        values = selected[column].tolist()
        fig.add_trace(
            go.Scatter(
                x=cycle_values,
                y=values,
                mode="lines",
                name="Selected",
                legendgroup="selected",
                showlegend=row == 1,
                line={"color": SKY, "width": 1.7},
                hovertemplate="Cycle %{x:,.0f}<br>Observed %{y:.4f}<extra></extra>",
            ),
            row=row,
            col=1,
        )
        baseline_mean = None
        if column in getattr(baseline, "columns", ()):
            numeric = baseline[column]
            baseline_mean = numeric.mean()
        if baseline_mean is not None and math.isfinite(float(baseline_mean)):
            fig.add_trace(
                go.Scatter(
                    x=cycle_values,
                    y=[float(baseline_mean)] * len(cycle_values),
                    mode="lines",
                    name="Baseline avg",
                    legendgroup="baseline",
                    showlegend=row == 1,
                    line={"color": SECONDARY_TEXT, "width": 1.1, "dash": "dash"},
                    hovertemplate="Training average %{y:.4f}<extra></extra>",
                ),
                row=row,
                col=1,
            )
        marked = [
            (cycle, value)
            for cycle, value in zip(cycle_values, values, strict=False)
            if cycle in anomaly_cycles
        ]
        if marked:
            fig.add_trace(
                go.Scatter(
                    x=[cycle for cycle, _ in marked],
                    y=[value for _, value in marked],
                    mode="markers",
                    name="Flagged",
                    legendgroup="attribution",
                    showlegend=row == 1,
                    marker={"color": ROSE, "size": 8, "symbol": "diamond"},
                    hovertemplate="Saved attribution · cycle %{x:,.0f}"
                    "<br>Observed %{y:.4f}<extra></extra>",
                ),
                row=row,
                col=1,
            )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(148,163,184,0.08)",
            zerolinecolor=GRID,
            automargin=False,
            nticks=3,
            row=row,
            col=1,
        )
        y_axis = fig.layout["yaxis" if row == 1 else f"yaxis{row}"]
        x_domain = fig.layout.xaxis.domain
        y_domain = y_axis.domain
        fig.add_annotation(
            text=column,
            x=x_domain[0],
            y=y_domain[1],
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="bottom",
            yshift=1,
            showarrow=False,
            font={"color": TEXT_MAIN, "size": 11},
        )
    fig.update_xaxes(
        tickformat="d",
        showgrid=False,
        automargin=True,
    )
    for row in range(1, max(1, len(columns))):
        fig.update_xaxes(showticklabels=False, row=row, col=1)
    fig.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "x": 1,
            "y": 1.08,
            "xanchor": "right",
            "yanchor": "bottom",
            "font": {"color": TEXT_MUTED, "size": 9},
            "bgcolor": "rgba(0,0,0,0)",
        },
        hovermode="x",
    )
    styled = _style(
        fig,
        title="Selected engine sensors vs training average",
        x_title="",
        y_title="",
        height=height,
    )
    styled.update_layout(
        margin={"l": 56, "r": 12, "t": 24, "b": 34},
        showlegend=False,
    )
    for row in range(1, max(1, len(columns)) + 1):
        styled.update_yaxes(
            gridcolor="rgba(148,163,184,0.08)",
            automargin=False,
            nticks=3,
            row=row,
            col=1,
        )
    styled.update_xaxes(
        title_text="Cycle",
        title_font={"size": 11},
        row=max(1, len(columns)),
        col=1,
    )
    return styled


def _apply_shared_theme(fig: go.Figure) -> None:
    """Apply shared offline-safe typography, surfaces, axes, and hover styling."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SUNKEN_BG,
        font={"color": TEXT_MUTED, "family": "Segoe UI, sans-serif", "size": 10.5},
        hoverlabel={
            "bgcolor": "#0C1422",
            "bordercolor": "rgba(148,163,184,0.14)",
            "font": {"color": TEXT_MAIN, "family": "Segoe UI, sans-serif", "size": 10.5},
        },
    )
    margin = fig.layout.margin
    fig.update_layout(
        margin={
            "l": 64 if margin.l is None else margin.l,
            "r": 24 if margin.r is None else margin.r,
            "t": 36 if margin.t is None else margin.t,
            "b": 40 if margin.b is None else margin.b,
        }
    )
    for axis_name in fig.layout:
        if not axis_name.startswith(("xaxis", "yaxis")):
            continue
        axis = fig.layout[axis_name]
        axis.update(
            tickfont={"color": TEXT_MUTED, "size": 10.5},
            gridcolor=GRID,
            zerolinecolor=GRID,
        )
        if axis.title.text:
            axis.title.font = {"color": TEXT_MUTED, "size": 10.5}
        if axis.automargin is None:
            axis.automargin = True
        if axis.showgrid is None:
            axis.showgrid = True
    if fig.layout.showlegend:
        fig.update_layout(legend={"font": {"color": TEXT_MUTED, "size": 10.5}})


def render(fig: go.Figure, *, display_modebar: bool | str = False) -> None:
    """Render a responsive Plotly figure with the shared AeroCore chart theme."""
    _apply_shared_theme(fig)
    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displaylogo": False,
            "displayModeBar": display_modebar,
            "responsive": True,
        },
    )
