"""Reusable Streamlit UI components for the MRO dashboard.

All components are presentation-only helpers. They never compute analytics
and never invent values: callers pass in numbers read from saved artefacts.
"""

from __future__ import annotations

import base64
import logging
import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from textwrap import dedent
from typing import Any, cast

import pandas as pd
import streamlit as st

from aviation_mro.reporting import (
    EXPORTS_DIR,
    export_figure_png,
    export_report,
)
from dashboard.theme import BLUE, CRITICAL, CYAN, WARNING

NASA_COLOUR = BLUE
SYNTH_COLOUR = BLUE
WARN_COLOUR = WARNING
LOGGER = logging.getLogger(__name__)

__all__ = [
    "accessible_bar_chart",
    "accessible_line_chart",
    "chart_with_description",
    "plotly_chart_with_description",
    "source_badge",
    "freshness_badge",
    "csv_export_button",
    "png_export_button",
    "export_section",
    "page_header",
    "section",
    "kpi",
    "kpi_row",
    "page_hero",
    "status_strip",
    "kpi_cards",
    "taxonomy_chip",
    "panel",
    "missing_artifact",
    "error_message",
    "fmt_money",
    "fmt_pct",
    "fmt_num",
    "fmt_pvalue",
    "fmt_model_name",
    "limitations_box",
    "data_table",
    "aerocore_hero",
    "aerocore_page_header",
    "AeroSidebar",
    "AeroCommandHeader",
    "AeroHero",
    "AeroKPICard",
    "AeroKPICardRow",
    "AeroInsightCard",
    "AeroMetadataGrid",
    "AeroSensorGroup",
    "AeroQualityCheck",
    "AeroFindingCard",
    "AeroChartPanel",
    "AeroSectionHeader",
    "AeroStatusBadge",
    "AeroSensorDriverCard",
    "AeroTriageCard",
    "AeroRulLegend",
    "AeroTurbofanCutaway",
    "AeroDataTable",
    "AeroProvenanceNotice",
    "AeroProvenanceFooter",
    "AeroEmptyState",
    "AeroFilterBar",
    "AeroSidebarStatus",
]


def source_badge(kind: str) -> None:
    """Render a coloured provenance badge.

    ``kind`` must be a registered NASA, synthetic, or mixed-source tag.
    """
    meta = {
        "nasa": ("NASA C-MAPSS FD001", "Simulated benchmark data"),
        "nasa_fd002": ("NASA C-MAPSS FD002", "Simulated 6-regime benchmark"),
        "nasa_fd003": (
            "NASA C-MAPSS FD003",
            "Simulated 1-condition, 2-fault benchmark",
        ),
        "synthetic_mro": ("Synthetic MRO", "Business data · seed=42"),
        "synthetic_fin": ("Synthetic Financial", "Cost data · seed=42"),
        "mixed": (
            "Mixed sources",
            "NASA FD001 simulation + Synthetic MRO data",
        ),
        "mixed_fd002": (
            "Mixed sources",
            "NASA FD002 simulation + Synthetic MRO data",
        ),
        "mixed_fd003": (
            "Mixed sources",
            "NASA FD003 simulation + Synthetic MRO data",
        ),
    }.get(kind)
    if meta is None:
        st.caption(f"Unknown source kind: {kind}")
        return
    label, detail = meta
    css_kind = {
        "nasa_fd002": "nasa",
        "mixed_fd002": "mixed",
        "nasa_fd003": "nasa",
        "mixed_fd003": "mixed",
    }.get(kind, kind)
    st.markdown(
        f'<span class="aero-source-badge {css_kind}" aria-label="{escape(label)}: '
        f'{escape(detail)}"><span>{escape(label)}</span><small>{escape(detail)}</small></span>',
        unsafe_allow_html=True,
    )


def freshness_badge(path: Path | str | None, label: str = "Data freshness") -> None:
    """Render a data-freshness badge from a file's modification time.

    Shows the ISO-8601 UTC modification time of *path*. If the file is
    missing or unreadable, shows "unknown". Never cached — always reads
    the live mtime so stale data is visible.
    """
    if path is None:
        value = "unknown"
    else:
        p = Path(path)
        try:
            ts = p.stat().st_mtime
            value = datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
        except OSError:
            value = "unknown (file not readable)"
    st.caption(
        f'<span class="aero-freshness">{escape(label)}: {escape(value)}</span>',
        unsafe_allow_html=True,
    )


def csv_export_button(df: pd.DataFrame, filename: str, label: str = "Export CSV") -> None:
    """Render a CSV download button for a dataframe.

    Only the first 200 rows are exported to keep payloads small. The button
    is disabled when the dataframe is empty.
    """
    if df is None or df.empty:
        st.button(label, disabled=True, help="No data to export")
        return
    export_df = df.head(200)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        help=f"Download up to 200 rows as {filename}",
    )


def png_export_button(fig: Any, filename: str, label: str = "Export PNG") -> None:
    """Render a PNG download button for a matplotlib figure.

    The figure is written to ``data/exports/`` and offered as a download.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    path = EXPORTS_DIR / filename
    try:
        export_figure_png(fig, path)
        data = path.read_bytes()
        st.download_button(
            label=label,
            data=data,
            file_name=filename,
            mime="image/png",
            help=f"Download chart as {filename}",
        )
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.exception("Could not export dashboard PNG: %s", filename)
        st.button(label, disabled=True, help=f"PNG export unavailable: {exc}")


def export_section(
    frames: dict[str, pd.DataFrame],
    report_name: str,
    source_lineage: str | None = None,
    synthetic: bool = False,
    label: str = "Export this page (CSV + HTML)",
) -> None:
    """Render an export section bundling CSV, HTML and metadata sidecar.

    Writes artefacts to ``data/exports/`` (FR-13) with a UTC timestamp,
    source lineage and synthetic-data warning, then offers each file as a
    Streamlit download.
    """
    if not frames:
        st.info("No data available to export.")
        return

    key = f"export_written_{report_name}"
    if st.button(label, key=f"export_btn_{report_name}"):
        result = export_report(
            report_name,
            frames,
            source_lineage=source_lineage,
            synthetic=synthetic,
        )
        st.session_state[key] = result

    written = cast(dict[str, Path] | None, st.session_state.get(key))
    if written:
        st.success(f"Exported ``{report_name}`` to ``data/exports/``.")
        for export_key, path in written.items():
            if export_key == "metadata":
                continue
            p = Path(path)
            if not p.exists():
                continue
            data = p.read_bytes()
            mime = "text/csv" if p.suffix == ".csv" else "text/html"
            st.download_button(
                label=f"Download {export_key.upper()}: {p.name}",
                data=data,
                file_name=p.name,
                mime=mime,
                key=f"dl_{report_name}_{export_key}",
            )
        meta_path = written.get("metadata")
        if meta_path and Path(meta_path).exists():
            import json

            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            st.caption(f"Generated: {meta.get('generated_utc')}")
            if meta.get("source_lineage"):
                st.caption(f"Source lineage: {meta['source_lineage']}")
            if meta.get("synthetic"):
                st.caption(
                    "⚠️ This report contains synthetic MRO business data "
                    "(seed=42). Not real airline records."
                )


def accessible_bar_chart(
    df: pd.DataFrame, value_col: str, label_col: str, height: int = 360
) -> None:
    """Render a bar chart with explicit text labels alongside colour.

    Ensures colour is never the sole means of conveying meaning (NFR-10).
    Also renders a data table below the chart so values are readable without
    relying on colour.
    """
    if df is None or df.empty:
        st.info("No data to chart.")
        return
    chart_df = df[[label_col, value_col]].copy()
    try:
        from dashboard import charts as _charts

        _charts.render(
            _charts.bar_chart(
                f"{value_col} by {label_col}",
                chart_df[label_col].tolist(),
                [float(v) for v in chart_df[value_col].tolist()],
                x_title=label_col,
                y_title=value_col,
                height=height,
            )
        )
    except Exception as exc:
        LOGGER.exception("Plotly bar chart failed; using Streamlit fallback.")
        st.warning(f"Plotly chart unavailable; showing a table-based chart instead. {exc}")
        st.bar_chart(chart_df.set_index(label_col), height=height)
    st.caption(f"Bar chart: {label_col} on the x-axis, {value_col} on the y-axis.")
    st.dataframe(df.head(50), width="stretch")
    csv_export_button(df, f"{value_col.lower().replace(' ', '_')}_export.csv")


def accessible_line_chart(
    df: pd.DataFrame, value_col: str, label_col: str, height: int = 360
) -> None:
    """Render a line chart with a data-table companion for accessibility.

    Streamlit's ``st.line_chart`` renders an SVG/canvas element without alt
    text, so a data table is rendered alongside so the same values are
    perceivable without relying on the chart alone (WCAG 1.1.1).
    """
    if df is None or df.empty:
        st.info("No data to chart.")
        return
    chart_df = df[[label_col, value_col]].copy()
    try:
        from dashboard import charts as _charts

        _charts.render(
            _charts.line_chart(
                f"{value_col} by {label_col}",
                chart_df[label_col].tolist(),
                [float(v) for v in chart_df[value_col].tolist()],
                x_title=label_col,
                y_title=value_col,
                height=height,
            )
        )
    except Exception as exc:
        LOGGER.exception("Plotly line chart failed; using Streamlit fallback.")
        st.warning(f"Plotly chart unavailable; showing a table-based chart instead. {exc}")
        st.line_chart(chart_df.set_index(label_col), height=height)
    st.caption(f"Line chart: {label_col} on the x-axis, {value_col} on the y-axis.")
    st.dataframe(df.head(50), width="stretch")
    csv_export_button(df, f"{value_col.lower().replace(' ', '_')}_export.csv")


def chart_with_description(
    render_fn: Any,
    df: pd.DataFrame,
    description: str,
    caption: str,
    height: int = 360,
) -> None:
    """Render any chart callable with a text description and data table.

    Wraps a Streamlit chart call (e.g. ``st.bar_chart``, ``st.line_chart``)
    so that a human-readable description precedes the chart and a data table
    follows it, ensuring the chart's information is available in text form
    (WCAG 1.1.1 non-text content, WCAG 1.4.1 use of colour).
    """
    if df is None or df.empty:
        st.info("No data to chart.")
        return
    st.markdown(f"**{description}**")
    try:  # noqa: SIM105 - defensive: chart rendering must never crash the page
        render_fn(df, height=height)
    except Exception as exc:
        LOGGER.exception("Could not render described dashboard chart.")
        st.error(f"Could not render chart: {exc}")
    st.caption(caption)
    st.dataframe(df.head(50), width="stretch")


def plotly_chart_with_description(
    fig: Any,
    df: pd.DataFrame,
    description: str,
    caption: str,
) -> None:
    """Render a Plotly figure with description, caption and data-table companion.

    Plotly equivalent of :func:`chart_with_description`: same markdown
    description, caption text and table companion, so chart information
    remains available in text form (WCAG 1.1.1 / 1.4.1).
    """
    if df is None or df.empty:
        st.info("No data to chart.")
        return
    st.markdown(f"**{description}**")
    try:
        from dashboard import charts as _charts

        _charts.render(fig)
    except Exception as exc:
        LOGGER.exception("Could not render described Plotly chart.")
        st.error(f"Could not render chart: {exc}")
    st.caption(caption)
    st.dataframe(df.head(50), width="stretch")


def page_header(title: str, subtitle: str, source_kind: str) -> None:
    """Standard page header with a provenance badge."""
    from dashboard.theme import accent_line

    accent_line()
    AeroCommandHeader(title, subtitle, source_kinds=[source_kind])
    st.divider()


def section(title: str) -> None:
    """Render a section heading (AEROCORE section header)."""
    AeroSectionHeader(title)


def kpi(label: str, value: Any, helper: str | None = None) -> None:
    """Render a single KPI metric card."""
    st.metric(label=label, value=value, help=helper)


def kpi_row(items: list[dict[str, Any]]) -> None:
    """Render a row of up to four KPI cards from a list of dicts."""
    AeroKPICardRow(items)


def taxonomy_chip(label: str, kind: str = "neutral") -> None:
    """Render a small provenance/status pill (no Streamlit-internal selectors)."""
    colours = {
        "nasa": NASA_COLOUR,
        "synthetic_mro": SYNTH_COLOUR,
        "synthetic_fin": SYNTH_COLOUR,
        "mixed": "#A079FF",
        "neutral": "#697D94",
        "warn": WARN_COLOUR,
        "ok": SYNTH_COLOUR,
        "bad": CRITICAL,
    }
    colour = colours.get(kind, colours["neutral"])
    st.markdown(
        f"<span style='background:{colour};color:#ffffff;padding:2px 10px;"
        f"border-radius:999px;font-size:0.72rem;font-weight:600;'>{label}</span>",
        unsafe_allow_html=True,
    )


def status_strip(items: list[dict[str, str]]) -> None:
    """Render a compact horizontal strip of labelled status chips.

    Each item is ``{"label": str, "kind": str}``. Chips are separated by a
    muted dot. Safe on narrow sidebars because it uses plain markdown.
    """
    if not items:
        return
    parts = []
    for item in items:
        parts.append(f"<span style='color:#94A3B8;font-size:0.78rem;'>{item['label']}</span>")
    st.markdown(
        "&nbsp;<span style='color:#475569'>·</span>&nbsp;".join(parts), unsafe_allow_html=True
    )


def panel() -> Any:
    """Return a bordered content panel for callers to nest inside a ``with`` block.

    Rendered via ``st.container(border=True)`` so it degrades gracefully and
    never targets Streamlit internals.
    """
    return st.container(border=True)


def AeroFilterBar() -> Any:
    """Return a low-chrome container for grouping related filters.

    Usage: ``with ui.AeroFilterBar():`` around filter widgets.
    """
    return st.container()


def page_hero(title: str, subtitle: str, source_kinds: list[str], disclaimer: str) -> None:
    """Render a command-console page header.

    Shows a large title, a short subtitle, provenance chips for each source
    kind, and a compact disclaimer card. No plain-text timestamp dominance.
    """
    from dashboard.theme import accent_line

    accent_line()
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    if source_kinds:
        cols = st.columns(min(len(source_kinds), 4))
        for col, kind in zip(cols, source_kinds, strict=False):
            with col:
                source_badge(kind)
    st.markdown(f'<div class="aero-disclaimer">{disclaimer}</div>', unsafe_allow_html=True)
    st.divider()


def kpi_cards(items: list[dict[str, Any]], per_row: int = 4) -> None:
    """Render bordered metric cards (value, label, helper, optional source chip).

    Each item: ``{"label": str, "value": str|number, "helper": str, "kind": str}``.
    ``kind`` drives the small source/provenance chip (nasa, synthetic_mro,
    synthetic_fin, mixed). No deltas are ever invented — only artefact values.
    """
    items = items[: per_row * 4] if items else []
    if not items:
        return
    for start in range(0, len(items), per_row):
        chunk = items[start : start + per_row]
        cols = st.columns(len(chunk))
        for col, item in zip(cols, chunk, strict=False):
            with col:
                value = item["value"]
                if not isinstance(value, str):
                    value = str(value)
                AeroKPICard(
                    label=item["label"],
                    value=value,
                    helper=item.get("helper"),
                    accent=item.get("accent", CYAN),
                    icon=item.get("icon", ""),
                )
                if item.get("kind"):
                    taxonomy_chip(_kind_label(item["kind"]), item["kind"])


def _kind_label(kind: str) -> str:
    return {
        "nasa": "NASA FD001 · simulated",
        "nasa_fd002": "NASA FD002 · simulated (6 regimes)",
        "nasa_fd003": "NASA FD003 · simulated (1 condition, 2 faults)",
        "synthetic_mro": "Synthetic MRO · seed=42",
        "synthetic_fin": "Synthetic financial · seed=42",
        "mixed": "Mixed sources",
        "mixed_fd002": "Mixed sources · FD002 + synthetic",
        "mixed_fd003": "Mixed sources · FD003 + synthetic",
    }.get(kind, kind)


def missing_artifact(what: str, path_hint: str = "") -> None:
    """Render a clear, non-fatal missing-artifact warning."""
    msg = f"Missing artefact: {what}"
    if path_hint:
        msg += f" (`{path_hint}`)"
    st.warning(msg + ". Regenerate the relevant pipeline to populate this page.")


def error_message(what: str, detail: str = "") -> None:
    """Render a non-fatal error message."""
    st.error(f"Could not load {what}." + (f" Details: {detail}" if detail else ""))


def fmt_money(value: Any) -> str:
    """Format a number as whole-dollar currency."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A" if value is None else str(value)
    if not math.isfinite(numeric):
        return "N/A"
    return f"${numeric:,.0f}"


def fmt_pct(value: Any, digits: int = 1) -> str:
    """Format a fraction/percentage value with a % suffix."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A" if value is None else str(value)
    if not math.isfinite(numeric):
        return "N/A"
    return f"{numeric:.{digits}f}%"


def fmt_num(value: Any, digits: int = 2) -> str:
    """Format a number with thousands separators."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A" if value is None else str(value)
    if not math.isfinite(numeric):
        return "N/A"
    return f"{numeric:,.{digits}f}"


def fmt_pvalue(value: Any) -> str:
    """Format a reported p-value in scientific notation; preserve missingness."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A" if value is None else str(value)
    if not math.isfinite(numeric):
        return "N/A"
    return f"{numeric:.2e}"


def fmt_model_name(value: Any) -> str:
    """Add word spacing to CamelCase model names for compact cards and charts."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(value))


def limitations_box(items: list[str], title: str = "Assumptions & limitations") -> None:
    """Render an expander listing model/data limitations verbatim."""
    if not items:
        return
    with st.expander(title, expanded=False):
        for item in items:
            st.markdown(f"- {item}")


def data_table(records: list[dict[str, Any]], max_rows: int = 200) -> None:
    """Render a dataframe from a list of dicts (empty-safe)."""
    if not records:
        st.info("No records to display.")
        return
    import pandas as pd

    df = pd.DataFrame(records)
    st.dataframe(df.head(max_rows), width="stretch", hide_index=True)


def aerocore_hero(title: str, subtitle: str, source_kinds: tuple[str, ...]) -> None:
    """Render the AEROCORE aircraft hero banner.

    Uses a local gradient banner (no external asset required) with
    compact provenance badges. Never fabricates metrics.
    """
    st.markdown(
        '<div style="border:1px solid #294460;border-radius:1rem;'
        "padding:0.8rem 1rem;margin-bottom:0.5rem;"
        "background:linear-gradient(135deg,#0A182B,#132A45 55%,#10243C),"
        "repeating-linear-gradient(90deg,transparent 0 46px,rgba(0,217,245,.08) 46px 48px);"
        'display:flex;align-items:center;gap:1rem;">'
        '<div style="font-size:2rem;color:#00D9F5;">FD001</div>'
        "<div>"
        f'<div style="font-weight:800;color:#F4F8FF;font-size:1.25rem;">{title}</div>'
        f'<div style="color:#9DB2CC;font-size:0.9rem;">{subtitle}</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(source_kinds)) if source_kinds else []
    for col, kind in zip(cols, source_kinds, strict=False):
        with col:
            source_badge(kind)


def aerocore_page_header(title: str, subtitle: str = "", source_kind: str = "nasa") -> None:
    """AEROCORE page header: title, subtitle, and provenance badge."""
    AeroCommandHeader(title, subtitle, source_kinds=[source_kind])


# ---------------------------------------------------------------------------
# AEROCORE OS shared design-system components
# ---------------------------------------------------------------------------


def AeroSidebar() -> None:
    """Render the AEROCORE OS brand block inside the sidebar.

    Call once before rendering custom sidebar page links so the branding
    appears above the navigation.
    """
    from dashboard.theme import render_sidebar_brand

    render_sidebar_brand()


def AeroSidebarStatus() -> None:
    """Render compact dataset/model status near the bottom of the sidebar."""
    from dashboard import data_loader as dl

    status = {
        **dl.model_artifact_status(),
        **dl.fd002_artifact_status(),
        **dl.fd003_artifact_status(),
    }
    present = sum(1 for info in status.values() if info.get("exists"))
    with st.sidebar:
        st.markdown(
            '<div class="aero-sidebar-status" '
            'style="font-size:0.72rem;color:#9AAEC7;margin-top:0.6rem;">'
            f"Model registry: {present}/{len(status)} artefact(s) present</div>",
            unsafe_allow_html=True,
        )


def AeroCommandHeader(
    title: str,
    subtitle: str = "",
    source_kinds: list[str] | tuple[str, ...] | None = None,
    meta: str = "",
    status: str = "",
    eyebrow: str = "AEROCORE OS / ANALYTICS WORKSPACE",
    engine_options: Sequence[str] | None = None,
    engine_key: str = "aerocore_engine_id",
) -> str | None:
    """Consistent page title, brief context and provenance badges.

    Always calls ``st.title`` so the page title is registered for
    accessibility/tests.
    """
    is_dataset_view = bool(
        source_kinds
        and any(
            kind
            in {
                "nasa",
                "nasa_fd002",
                "nasa_fd003",
                "mixed",
                "mixed_fd002",
                "mixed_fd003",
            }
            for kind in source_kinds
        )
    )
    selected_engine: str | None = None
    active_dataset = get_active_dataset() if is_dataset_view else None
    dataset_widget_key = (
        f"aerocore_dataset_selector_{re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')}"
    )
    if is_dataset_view:
        with st.container(key="aero-command-header"):
            title_col, controls_col = st.columns([1.25, 1], gap="medium")
            with title_col:
                if eyebrow:
                    st.markdown(
                        f'<div class="aero-page-eyebrow">{escape(eyebrow)}</div>',
                        unsafe_allow_html=True,
                    )
                st.title(title)
                if subtitle:
                    st.caption(f"NASA C-MAPSS {active_dataset} · {subtitle}")
            with controls_col:
                control_columns = st.columns(3 if engine_options else 2, gap="small")
                with control_columns[0]:
                    active_dataset = AeroDatasetSelector(dataset_widget_key)
                regime = {
                    "FD001": "FD001 · 1 Regime",
                    "FD002": "FD002 · 6 Regimes · CondNorm",
                    "FD003": "FD003 · 1 Condition · 2 Faults · No CondNorm",
                }[active_dataset]
                with control_columns[1]:
                    st.markdown(
                        f'<div class="aero-regime-badge {active_dataset.lower()}" '
                        'role="status" aria-label="Operating regime">'
                        f"{escape(regime)}</div>",
                        unsafe_allow_html=True,
                    )
                if engine_options:
                    options = [str(option) for option in engine_options]
                    current = str(st.session_state.get(engine_key, options[0]))
                    if current not in options:
                        st.session_state[engine_key] = options[0]
                    with control_columns[2]:
                        selected_engine = st.selectbox(
                            "Engine ID",
                            options,
                            format_func=lambda value: f"Engine {value}",
                            key=engine_key,
                            label_visibility="collapsed",
                        )
    elif source_kinds:
        title_col, source_col = st.columns([2.5, 1.5], gap="medium")
        with title_col:
            if eyebrow:
                st.markdown(
                    f'<div class="aero-page-eyebrow">{escape(eyebrow)}</div>',
                    unsafe_allow_html=True,
                )
            st.title(title)
            if subtitle:
                st.caption(subtitle)
        with source_col:
            for kind in source_kinds:
                source_badge(kind)
    else:
        if eyebrow:
            st.markdown(
                f'<div class="aero-page-eyebrow">{escape(eyebrow)}</div>',
                unsafe_allow_html=True,
            )
        st.title(title)
        if subtitle:
            st.caption(subtitle)
    if meta:
        st.caption(meta)
    if status and not status.lower().startswith("dataset status:"):
        st.caption(status)
    return selected_engine


def AeroHero(
    title: str = "",
    subtitle: str = "",
    source_kinds: list[str] | tuple[str, ...] | None = None,
    tagline: str = "",
    image_path: str | None = None,
) -> None:
    """Premium aircraft-themed hero banner.

    When ``image_path`` is given the local aviation illustration is shown
    beside the text; when ``title`` is empty the hero does not repeat the
    page title (avoiding duplicate headings).
    """
    if image_path and Path(image_path).exists():
        with st.container(border=True):
            col_img, col_txt = st.columns([2, 1], gap="small")
            with col_img:
                st.image(image_path, width="stretch")
            with col_txt:
                if title:
                    st.markdown(
                        f'<div class="aero-hero-title">{title}</div>',
                        unsafe_allow_html=True,
                    )
                if subtitle:
                    st.caption(subtitle)
                if tagline:
                    st.caption(f"*{tagline}*")
    else:
        parts: list[str] = ['<div class="aero-hero">']
        if title:
            parts.append(f'<div class="aero-hero-title">{title}</div>')
        if subtitle:
            parts.append(f'<div class="aero-hero-sub">{subtitle}</div>')
        if tagline:
            parts.append(f'<div class="aero-hero-tag">{tagline}</div>')
        parts.append("</div>")
        st.markdown("".join(parts), unsafe_allow_html=True)
    if source_kinds:
        cols = st.columns(min(len(source_kinds), 4))
        for col, kind in zip(cols, source_kinds, strict=False):
            with col:
                source_badge(kind)


def AeroKPICard(
    label: str,
    value: Any,
    helper: str | None = None,
    accent: str = CYAN,
    icon: str = "",
) -> None:
    """Render a compact KPI card with a shared surface and semantic accent."""
    accent_css = accent if accent.startswith("#") else CYAN
    parts = [f'<div class="aero-kpi-card" style="--aero-accent:{accent_css}">']
    if icon:
        parts.append(f'<span class="aero-kpi-icon">{icon}</span>')
    parts.append(f'<div class="aero-kpi-label">{escape(str(label))}</div>')
    parts.append(f'<div class="aero-kpi-value">{escape(str(value))}</div>')
    if helper:
        parts.append(f'<div class="aero-kpi-helper">{escape(str(helper))}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def AeroKPICardRow(items: list[dict[str, Any]], per_row: int = 4) -> None:
    """Render a row of up to ``per_row`` AeroKPICard items."""
    if len(items) == 5:
        per_row = 5
    elif len(items) == 6:
        per_row = 3
    for start in range(0, len(items), per_row):
        chunk = items[start : start + per_row]
        cols = st.columns(len(chunk))
        for col, item in zip(cols, chunk, strict=False):
            with col:
                AeroKPICard(
                    label=item.get("label", ""),
                    value=item.get("value", ""),
                    helper=item.get("helper"),
                    accent=item.get("accent", CYAN),
                    icon=item.get("icon", ""),
                )


def AeroInsightCard(label: str, value: str, detail: str, accent: str = CYAN) -> None:
    """Render a concise, artifact-derived executive insight."""
    accent_css = accent if accent.startswith("#") else CYAN
    st.markdown(
        f'<div class="aero-insight-card" style="--aero-accent:{accent_css}">'
        f'<div class="aero-insight-label">{escape(label)}</div>'
        f'<div class="aero-insight-value">{escape(value)}</div>'
        f'<div class="aero-insight-detail">{escape(detail)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def AeroSensorGroup(title: str, items: list[str], accent: str = CYAN) -> None:
    """Render sensor names as wrapped, accessible chips."""
    accent_css = accent if accent.startswith("#") else CYAN
    chips = "".join(
        f'<span class="aero-sensor-chip" role="listitem">{escape(name)}</span>' for name in items
    )
    content = (
        f'<div class="aero-sensor-chip-list" role="list">{chips}</div>'
        if items
        else '<div class="aero-sensor-empty">None identified</div>'
    )
    st.markdown(
        f'<div class="aero-sensor-group" style="--aero-accent:{accent_css}">'
        '<div class="aero-sensor-group-header">'
        f'<span>{escape(title)}</span><span class="aero-sensor-count">{len(items)}</span>'
        "</div>"
        f"{content}</div>",
        unsafe_allow_html=True,
    )


def AeroSensorDriverCard(
    channel: str,
    feature: str,
    importance: float,
    baseline_average: float | None,
    selected_average: float | None,
    normalized: bool = False,
    rank: int = 1,
    share_percent: float | None = None,
    training_low: float | None = None,
    training_high: float | None = None,
    range_label: str = "Training p5–p95",
) -> None:
    """Render a saved SHAP driver with train-range-scaled observations."""
    baseline_text = "—" if baseline_average is None else f"{baseline_average:,.3f}"
    selected_text = "—" if selected_average is None else f"{selected_average:,.3f}"
    delta: float | None = None
    baseline_height = selected_height = 0.0
    if baseline_average is not None and selected_average is not None:
        displayed_baseline = float(baseline_text.replace(",", ""))
        displayed_selected = float(selected_text.replace(",", ""))
        delta = round(displayed_selected - displayed_baseline, 3)
        if training_low is not None and training_high is not None and training_high > training_low:
            domain_width = training_high - training_low
            baseline_height = min(
                100.0, max(0.0, (displayed_baseline - training_low) / domain_width * 100)
            )
            selected_height = min(
                100.0, max(0.0, (displayed_selected - training_low) / domain_width * 100)
            )
    delta_text = "Unavailable" if delta is None else f"{delta:+,.3f}"
    accent = "#F26D5B" if rank == 1 else "#F5B041" if rank == 2 else "#4D9BFF"
    share_value = (
        min(100.0, max(0.0, share_percent))
        if share_percent is not None and math.isfinite(share_percent)
        else None
    )
    ring_length = 2 * math.pi * 15
    ring_progress = ring_length * (share_value or 0.0) / 100.0
    share_text = "—" if share_value is None else f"{share_value:.1f}%"
    low_text = "—" if training_low is None else f"{training_low:,.3f}"
    high_text = "—" if training_high is None else f"{training_high:,.3f}"
    baseline_bar = (
        f'<i style="height:{baseline_height:.1f}%" '
        f'title="Baseline average {escape(baseline_text)}"></i>'
        if baseline_average is not None and training_low is not None and training_high is not None
        else '<i class="unavailable" aria-label="Baseline range unavailable"></i>'
    )
    selected_bar = (
        f'<i style="height:{selected_height:.1f}%" '
        f'title="Selected average {escape(selected_text)}"></i>'
        if selected_average is not None and training_low is not None and training_high is not None
        else '<i class="unavailable" aria-label="Selected range unavailable"></i>'
    )
    st.markdown(
        dedent(
            f"""
            <div class="ac-driver-card" style="--aero-accent:{accent}">
              <div class="ac-driver-heading">
                <div><strong>{escape(channel)}</strong><small>{escape(feature)}</small></div>
                <span class="ac-driver-rank">#{rank}</span>
              </div>
              <div class="ac-driver-visuals">
                <div class="ac-shap-share" role="img" aria-label="SHAP share {escape(share_text)}">
                  <svg viewBox="0 0 40 40" aria-hidden="true">
                    <circle class="track" cx="20" cy="20" r="15"></circle>
                    <circle class="value" cx="20" cy="20" r="15"
                      stroke-dasharray="{ring_progress:.2f} {ring_length:.2f}"></circle>
                  </svg><b>{escape(share_text)}</b><small>SHAP</small>
                </div>
                <div class="ac-driver-bars" role="img" aria-label="Baseline average
                  {escape(baseline_text)}, selected average {escape(selected_text)}">
                  <div class="ac-driver-bar">
                    <b>{escape(baseline_text)}</b><span>{baseline_bar}</span><small>Baseline</small>
                  </div>
                  <div class="ac-driver-bar">
                    <b>{escape(selected_text)}</b><span>{selected_bar}</span><small>Selected</small>
                  </div>
                </div>
              </div>
              <div class="ac-driver-footer">
                <span>{escape(range_label)} · {escape(low_text)}–{escape(high_text)}</span>
                <b>{escape(delta_text)}</b>
              </div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )


def AeroTriageCard(
    label: str,
    value: str,
    status: str,
    detail: str,
    progress: float | None = None,
    accent: str = "#4D9BFF",
    progress_label: str | None = None,
    metrics: Sequence[tuple[str, str]] | None = None,
    observed_delta: float | None = None,
) -> None:
    """Render an artifact-backed engine triage headline."""
    accent_css = accent if accent.startswith("#") else "#4D9BFF"
    rul_progress = (
        min(1.0, max(0.0, progress))
        if progress is not None and math.isfinite(progress) and progress_label == "Elapsed progress"
        else None
    )
    gauge_markup = ""
    if rul_progress is not None:
        arc_length = math.pi * 46
        dash_length = arc_length * rul_progress
        delta_markup = (
            f'<small class="ac-rul-delta">Δ observed {observed_delta:+.1f} cycles</small>'
            if observed_delta is not None and math.isfinite(observed_delta)
            else ""
        )
        gauge_markup = (
            '<div class="ac-rul-hero-main">'
            '<svg class="ac-life-gauge" viewBox="0 0 100 58" role="img" '
            f'aria-label="Elapsed life {rul_progress * 100:.1f}%">'
            '<path class="track" d="M 4 54 A 46 46 0 0 1 96 54"/>'
            f'<path class="progress" d="M 4 54 A 46 46 0 0 1 96 54" '
            f'stroke-dasharray="{dash_length:.2f} {arc_length:.2f}"/>'
            "</svg>"
            f'<div class="ac-rul-hero-value">{escape(value)}</div>'
            f'<span class="ac-rul-status">'
            f"{escape(status if status else 'Saved predicted RUL')}</span>"
            f"{delta_markup}</div>"
        )
    else:
        progress_markup = ""
        if progress is not None and math.isfinite(progress):
            percentage = min(100.0, max(0.0, progress * 100.0))
            progress_markup = (
                '<div class="aero-triage-progress-meta">'
                f"<span>{escape(progress_label or label)}</span>"
                f"<b>{percentage:.1f}%</b></div>"
                '<div class="aero-triage-progress" role="progressbar" '
                f'aria-label="{escape(label)}" aria-valuemin="0" aria-valuemax="100" '
                f'aria-valuenow="{percentage:.1f}" '
                f'aria-valuetext="{escape(progress_label or label)}">'
                f'<span style="width:{percentage:.1f}%"></span></div>'
            )
        gauge_markup = (
            '<div class="ac-rul-hero-main ac-rul-hero-no-gauge">'
            f'<div class="ac-rul-hero-value">{escape(value)}</div>'
            f'<span class="ac-rul-status">{escape(status)}</span></div>'
            f"{progress_markup}"
        )
    metrics_markup = ""
    if metrics:
        metrics_markup = '<div class="aero-triage-metrics">'
        metrics_markup += "".join(
            '<div class="aero-triage-metric">'
            f"<span>{escape(metric_label)}</span><b>{escape(metric_value)}</b></div>"
            for metric_label, metric_value in metrics
        )
        metrics_markup += "</div>"
    st.markdown(
        f'<div class="aero-triage-card" style="--aero-accent:{accent_css}">'
        f'<div class="aero-triage-label">{escape(label)}</div>'
        f"{gauge_markup}"
        f"{metrics_markup}"
        f'<div class="aero-triage-detail" title="{escape(detail)}">{escape(detail)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def AeroRulLegend(observed: bool) -> None:
    """Render the compact key for the saved cycle-horizon bar."""
    observed_item = (
        '<span class="aero-rul-legend-item">'
        '<i class="observed" aria-hidden="true"></i>Observed EoL</span>'
        if observed
        else ""
    )
    st.markdown(
        '<div class="aero-rul-legend" role="group" aria-label="RUL horizon legend">'
        '<span class="aero-rul-legend-item">'
        '<i class="elapsed" aria-hidden="true"></i>Elapsed</span>'
        '<span class="aero-rul-legend-item">'
        '<i class="predicted" aria-hidden="true"></i>Predicted RUL</span>'
        f"{observed_item}</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cutaway_data_uri(image_path: Path) -> str | None:
    """Read and encode the optional local cutaway image for offline rendering."""
    try:
        if not image_path.is_file():
            return None
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:image/webp;base64,{encoded}"
    except OSError as exc:
        LOGGER.warning("Could not read turbofan cutaway %s: %s", image_path, exc)
        return None


def AeroTurbofanCutaway(channels: Sequence[str]) -> None:
    """Render a replaceable local cutaway image or an offline SVG reference."""
    image_path = Path(__file__).parent / "assets" / "turbofan_cutaway.webp"
    image_uri = _cutaway_data_uri(image_path)
    if image_uri is not None:
        graphic = (
            f'<img class="ac-cutaway-image" src="{image_uri}" '
            'alt="C-MAPSS reference turbofan cutaway">'
        )
        caption = "C-MAPSS reference cutaway · not live CAD"
    else:
        positions = [(190, 170, 140), (370, 140, 370), (550, 170, 610)]
        accents = ("#F26D5B", "#F5B041", "#4D9BFF")
        callouts = zip(channels[:3], positions, accents, strict=False)
        pins = "".join(
            f'<g class="aero-cutaway-pin" style="color:{accent}">'
            f'<path d="M{x1} 66 L{x1} {y1} L{x2} {y1}" />'
            f'<circle cx="{x1}" cy="{y1}" r="4" filter="url(#aero-pin-glow)" />'
            "</g>"
            for _channel, (x1, y1, x2), accent in callouts
        )
        svg = (
            '<svg class="ac-cutaway-svg aero-cutaway" viewBox="0 0 760 310" role="img" '
            'aria-label="Representative technical turbofan cutaway schematic" '
            'xmlns="http://www.w3.org/2000/svg">'
            "<defs>"
            '<linearGradient id="aero-metal" x1="0" x2="0" y1="0" y2="1">'
            '<stop offset="0" stop-color="#21334A"/><stop offset="1" stop-color="#111E30"/>'
            "</linearGradient>"
            '<linearGradient id="aero-core" x1="0" x2="1">'
            '<stop offset="0" stop-color="#17263A"/><stop offset=".55" stop-color="#253B52"/>'
            '<stop offset="1" stop-color="#101A29"/></linearGradient>'
            '<pattern id="aero-grid" width="24" height="24" patternUnits="userSpaceOnUse">'
            '<path d="M24 0H0V24" fill="none" stroke="#71839A" stroke-opacity=".08" '
            'stroke-width=".7"/></pattern>'
            '<filter id="aero-pin-glow" x="-100%" y="-100%" width="300%" height="300%">'
            '<feGaussianBlur stdDeviation="2" result="glow"/>'
            '<feMerge><feMergeNode in="glow"/><feMergeNode in="SourceGraphic"/></feMerge>'
            "</filter>"
            "</defs>"
            '<rect width="760" height="310" rx="14" fill="#080E19"/>'
            '<rect width="760" height="310" rx="14" fill="url(#aero-grid)"/>'
            '<path d="M62 112 Q95 86 147 91 L599 104 Q651 112 700 150 L700 178 '
            'Q650 207 599 214 L147 226 Q92 230 62 202 Z" fill="url(#aero-metal)" '
            'stroke="#60748D" stroke-opacity=".7" stroke-width="1.5"/>'
            '<path d="M76 128 Q116 109 155 112 L600 121 Q640 127 675 151 L675 176 '
            'Q640 196 600 201 L155 210 Q112 213 76 189 Z" fill="none" '
            'stroke="#4D9BFF" stroke-opacity=".55" stroke-width="2"/>'
            '<path d="M90 151 H674" stroke="#8293A8" stroke-opacity=".25" '
            'stroke-dasharray="4 7"/>'
            '<circle cx="142" cy="164" r="52" fill="#0B1421" stroke="#8EA0B5" '
            'stroke-opacity=".8" stroke-width="2"/>'
            '<circle cx="142" cy="164" r="8" fill="#91A2B8"/>'
            '<path d="M142 111 Q155 134 147 157 M193 164 Q169 174 150 168 '
            "M142 216 Q130 191 138 171 M91 164 Q116 154 134 160 M106 128 Q132 142 138 158 "
            'M178 127 Q155 145 148 158 M178 201 Q154 185 147 170 M105 200 Q128 183 136 169" '
            'fill="none" stroke="#B6C5D6" stroke-width="4" stroke-linecap="round"/>'
            '<path d="M224 124 L244 139 L224 151 L244 164 L224 177 L244 190 L224 204" '
            'fill="none" stroke="#91A2B8" stroke-width="3"/>'
            '<path d="M267 124 L287 139 L267 151 L287 164 L267 177 L287 190 L267 204" '
            'fill="none" stroke="#91A2B8" stroke-width="3"/>'
            '<path d="M310 124 L330 139 L310 151 L330 164 L310 177 L330 190 L310 204" '
            'fill="none" stroke="#91A2B8" stroke-width="3"/>'
            '<path d="M357 130 Q393 112 430 130 L440 164 L430 198 Q393 216 357 198 '
            'L347 164 Z" fill="url(#aero-core)" stroke="#F5B041" stroke-opacity=".65" '
            'stroke-width="2"/>'
            '<path d="M367 144 Q393 129 421 144 L429 164 L421 184 Q393 199 367 184 '
            'L359 164 Z" fill="#351F20" stroke="#F26D5B" stroke-opacity=".8"/>'
            '<path d="M386 151 L402 164 L386 177" fill="none" stroke="#F5B041" '
            'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
            '<path d="M465 125 L482 143 L465 157 L482 171 L465 187 L482 203" '
            'fill="none" stroke="#A7B6C7" stroke-width="3"/>'
            '<path d="M505 125 L522 143 L505 157 L522 171 L505 187 L522 203" '
            'fill="none" stroke="#A7B6C7" stroke-width="3"/>'
            '<path d="M542 136 L569 147 L547 158 L573 169 L542 185" fill="none" '
            'stroke="#91A2B8" stroke-width="2.5"/>'
            '<path d="M601 128 L644 150 L601 157 M601 200 L644 178 L601 171" fill="none" '
            'stroke="#91A2B8" stroke-width="2"/>'
            f"{pins}</svg>"
        )
        graphic = svg
        caption = "Representative inline schematic · not live CAD"
    st.markdown(
        dedent(
            f"""
            <div class="ac-cutaway-well">
              {graphic}
              <div class="ac-cutaway-caption">{escape(caption)}</div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )


def AeroQualityCheck(text: str) -> None:
    """Render one confirmatory EDA finding as a scannable checklist item."""
    st.markdown(
        '<div class="aero-quality-check"><span class="aero-quality-mark" '
        'aria-hidden="true">✓</span>'
        f"<span>{escape(text)}</span></div>",
        unsafe_allow_html=True,
    )


def AeroFindingCard(text: str) -> None:
    """Render one exploratory finding without implying it is a validation."""
    st.markdown(
        f'<div class="aero-finding-card">{escape(text)}</div>',
        unsafe_allow_html=True,
    )


def AeroChartPanel(
    title: str,
    description: str,
    render_fn: Any,
    df: pd.DataFrame | None = None,
    caption: str | None = None,
    show_table: bool = True,
    table_max_rows: int = 50,
) -> None:
    """Render a chart and accessible context in one restrained panel.

    ``render_fn`` is called with the dataframe (or nothing). Rendering
    failures are logged and surfaced instead of being hidden.
    """
    with st.container(border=True):
        st.markdown(
            f'<div class="aero-panel-title">{escape(title)}</div>',
            unsafe_allow_html=True,
        )
        if description and description.strip().lower() != title.strip().lower():
            st.markdown(
                f'<div class="aero-chart-description">{escape(description)}</div>',
                unsafe_allow_html=True,
            )
        try:
            if df is not None:
                render_fn(df)
            else:
                render_fn()
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception("Could not render dashboard chart: %s", title)
            st.error(f"Could not render chart '{title}': {exc}")
        if caption:
            st.caption(caption)
        if df is not None and show_table:
            st.dataframe(df.head(table_max_rows), width="stretch", hide_index=True)


def AeroSectionHeader(title: str, subtitle: str | None = None) -> None:
    """Render a section header with a cyan accent rule."""
    st.markdown(
        f'<div class="aero-section-header" role="heading" aria-level="2">{escape(title)}</div>',
        unsafe_allow_html=True,
    )
    if subtitle:
        st.caption(subtitle)


def AeroMetadataGrid(items: list[dict[str, Any]], columns: int = 4) -> None:
    """Render compact label/value metadata without a wide dataframe."""
    if not items:
        return
    per_row = max(1, min(columns, 4))
    for start in range(0, len(items), per_row):
        row = items[start : start + per_row]
        grid = st.columns(len(row))
        for column, item in zip(grid, row, strict=False):
            with column:
                st.markdown(
                    '<div class="aero-metadata-item">'
                    f'<div class="aero-metadata-label">{escape(str(item.get("label", "")))}</div>'
                    f'<div class="aero-metadata-value">{escape(str(item.get("value", "")))}</div>'
                    f'<div class="aero-metadata-detail">{escape(str(item.get("detail", "")))}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )


def AeroStatusBadge(label: str, kind: str = "ok") -> None:
    """Render a small status pill (ok / warn / bad / neutral)."""
    kind_class = {"ok": "ok", "warn": "warn", "bad": "bad"}.get(kind, "neutral")
    st.markdown(
        f'<span class="aero-status-badge {kind_class}">{escape(label)}</span>',
        unsafe_allow_html=True,
    )


def AeroDataTable(records: list[dict[str, Any]], max_rows: int = 200) -> None:
    """Render a data table via the standard (accessible) helper."""
    data_table(records, max_rows=max_rows)


def AeroProvenanceFooter(lines: list[str]) -> None:
    """Render a compact provenance footer."""
    st.markdown(
        '<div class="aero-provenance-footer">'
        + "<br>".join(escape(line) for line in lines)
        + "</div>",
        unsafe_allow_html=True,
    )


def AeroProvenanceNotice(message: str) -> None:
    """Render a prominent but compact statement about the dashboard's data."""
    st.markdown(
        '<div class="aero-provenance-notice"><strong>DATA SCOPE</strong>'
        f" &nbsp; {escape(message)}</div>",
        unsafe_allow_html=True,
    )


def AeroEmptyState(message: str) -> None:
    """Render an explicit empty state (no chart, no table)."""
    st.markdown(
        '<div class="aero-empty" role="status">'
        '<svg aria-hidden="true" viewBox="0 0 20 20" width="18" height="18" '
        'fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="10" cy="10" r="7.25" stroke="currentColor" stroke-width="1.5"/>'
        '<path d="M10 6.5v4M10 13.5h.01" stroke="currentColor" '
        'stroke-width="1.5" stroke-linecap="round"/></svg>'
        f"<span>{escape(message)}</span></div>",
        unsafe_allow_html=True,
    )


def AeroTopBar() -> None:
    """Render compact app identity and saved artefact status.

    The status describes local artefacts only; it is not live telemetry.
    """
    from dashboard import data_loader as dl

    status = {
        **dl.model_artifact_status(),
        **dl.fd002_artifact_status(),
        **dl.fd003_artifact_status(),
    }
    present = sum(1 for info in status.values() if info.get("exists"))
    st.markdown(
        '<div class="aero-topbar">'
        '<span class="aero-topbar-brand">AEROCORE OS <span aria-hidden="true">/</span> '
        "MRO INTELLIGENCE</span>"
        '<span class="aero-topbar-meta">'
        '<span class="aero-topbar-item"><i class="aero-status-dot"></i>LOCAL ARTEFACTS</span>'
        '<span class="aero-topbar-item">NO LIVE TELEMETRY</span>'
        f'<span class="aero-topbar-item">SAVED MODELS {present}/{len(status)}</span>'
        "</span>"
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Dataset selection state (FD001 default)
# ---------------------------------------------------------------------------
DATASET_STATE_KEY = "aerocore_dataset"
SUPPORTED_DATASETS = ("FD001", "FD002", "FD003")


def get_active_dataset() -> str:
    """Return the active C-MAPSS dataset.

    Defaults to 'FD001' and degrades cleanly when called outside a
    Streamlit runtime (for example in unit tests).
    """
    try:
        value = str(st.session_state.get(DATASET_STATE_KEY, "FD001")).upper()
    except Exception:
        return "FD001"
    return value if value in SUPPORTED_DATASETS else "FD001"


def _persist_dataset_selection(widget_key: str) -> None:
    selected = str(st.session_state.get(widget_key, "")).upper()
    if selected in SUPPORTED_DATASETS:
        st.session_state[DATASET_STATE_KEY] = selected


def AeroDatasetSelector(widget_key: str = "aerocore_dataset_selector") -> str:
    """Render the shared, accessible FD001 / FD002 / FD003 dataset control."""
    current = get_active_dataset()
    if st.session_state.get(widget_key) != current:
        st.session_state[widget_key] = current
    selected = st.segmented_control(
        "Benchmark dataset",
        options=list(SUPPORTED_DATASETS),
        key=widget_key,
        on_change=_persist_dataset_selection,
        args=(widget_key,),
        label_visibility="collapsed",
        help=(
            "Switches between the FD001, FD002, and FD003 NASA C-MAPSS benchmarks. "
            "Synthetic MRO planning views are unchanged."
        ),
        width="stretch",
    )
    if selected in SUPPORTED_DATASETS:
        st.session_state[DATASET_STATE_KEY] = selected
        return selected
    return current
