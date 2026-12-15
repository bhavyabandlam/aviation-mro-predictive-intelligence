"""Plotly chart builders for the dashboard (presentation only).

All figures share one dark aviation template and are built purely from
caller-supplied values read from saved artefacts — nothing is computed or
fabricated here. Every chart is paired by callers with a text caption and a
data-table companion so meaning never depends on colour alone (NFR-10).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import (
    BLUE,
    CYAN,
    PRIMARY_TEXT,
    SECONDARY_TEXT,
    SUCCESS,
    VIOLET,
    WARNING,
)

SKY = BLUE
AMBER = WARNING
GREEN = SUCCESS
ROSE = "#FB7185"
TEXT_MAIN = PRIMARY_TEXT
TEXT_MUTED = SECONDARY_TEXT
GRID = "rgba(145, 162, 184, 0.14)"
COLORWAY = [CYAN, SKY, VIOLET, AMBER, GREEN, ROSE]


def _style(fig: go.Figure, *, title: str, x_title: str, y_title: str, height: int) -> go.Figure:
    fig.update_layout(
        title=None,
        meta={"chart_title": title},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_MAIN, "family": "Segoe UI, sans-serif", "size": 12},
        colorway=COLORWAY,
        height=height,
        margin={"l": 12, "r": 12, "t": 34, "b": 12},
        showlegend=False,
        xaxis={
            "title": {"text": x_title},
            "gridcolor": GRID,
            "color": TEXT_MUTED,
            "zerolinecolor": GRID,
        },
        yaxis={
            "title": {"text": y_title},
            "gridcolor": GRID,
            "color": TEXT_MUTED,
            "zerolinecolor": GRID,
        },
        hoverlabel={
            "bgcolor": "#111F33",
            "bordercolor": "#26384D",
            "font": {"color": TEXT_MAIN},
        },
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
                hovertemplate="%{y}: %{x}<extra></extra>",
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
            hovertemplate="%{x}: %{y}<extra></extra>",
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
    color: str = CYAN,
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
    color: str = CYAN,
    height: int = 360,
) -> go.Figure:
    """Build a compact histogram for an observed numeric distribution."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=[float(value) for value in values],
            nbinsx=bins,
            marker={"color": color, "line": {"color": "#16263B", "width": 1}},
            hovertemplate=f"{x_title}: %{{x}}<br>{y_title}: %{{y}}<extra></extra>",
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
                    hovertemplate=(
                        f"{label}<br>{y_title}: %{{y:.4f}}<extra></extra>"
                    ),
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
                "arrayminus": [
                    middle - low for middle, low in zip(medians, lower, strict=True)
                ],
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


def render(fig: go.Figure) -> None:
    """Render a responsive Plotly figure with chart controls available on hover."""
    st.plotly_chart(
        fig,
        width="stretch",
        config={"displaylogo": False, "displayModeBar": "hover", "responsive": True},
    )
