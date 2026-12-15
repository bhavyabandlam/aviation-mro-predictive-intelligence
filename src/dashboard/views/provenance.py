"""Data Sources & Model Registry page.

Renders data-source provenance for the whole platform: the sources documented
in ``docs/DATA_SOURCES.md`` (summarised here), the provenance legend, saved
model artefacts and their dataset fingerprints, and per-report reproducibility
metadata (random seed + fingerprint). Read-only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from dashboard import components as ui
from dashboard import data_loader as dl

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_SOURCES_MD = PROJECT_ROOT / "docs" / "DATA_SOURCES.md"


def _display_path(raw_path: str) -> str:
    path = Path(raw_path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (OSError, ValueError):
        return str(path)


def _render_legend() -> None:
    ui.section("Provenance Legend")
    sources = [
        (
            "NASA C-MAPSS FD001",
            "Simulated NASA PCoE benchmark",
            "Run-to-failure turbofan simulation published by NASA PCoE. Used by EDA, "
            "RUL and anomaly analysis; not real fleet data.",
            "#4B8DFF",
        ),
        (
            "Synthetic MRO",
            "Seeded synthetic operations",
            "Locally generated weekly demand, inventory and shop parameters (seed=42).",
            "#32C59B",
        ),
        (
            "Synthetic Financial",
            "Seeded synthetic cost data",
            "Locally generated labour, downtime, holding and stockout cost parameters "
            "(seed=42).",
            "#32C59B",
        ),
        (
            "Mixed portfolio",
            "Simulated + synthetic",
            "The executive view combines the NASA simulation and synthetic MRO sources.",
            "#9578E8",
        ),
    ]
    columns = st.columns(2)
    for index, (title, kind, detail, accent) in enumerate(sources):
        with columns[index % 2]:
            ui.AeroInsightCard(title, kind, detail, accent=accent)


def _render_sources_table() -> None:
    ui.section("Documented Data Sources")
    rows = [
        {
            "ID": "nasa_cmapss_fd001",
            "Title": "NASA C-MAPSS FD001 Turbofan Degradation (simulated)",
            "Type": "NASA simulated benchmark",
            "Used by": "EDA, RUL, Anomaly",
        },
        {
            "ID": "synthetic_mro_v1",
            "Title": "Synthetic Weekly Maintenance Demand",
            "Type": "Synthetic (seed=42)",
            "Used by": "Forecasting, Inventory",
        },
        {
            "ID": "synthetic_inventory_v1",
            "Title": "Synthetic Inventory Part Master (150 parts)",
            "Type": "Synthetic (seed=42)",
            "Used by": "Inventory, Financial",
        },
        {
            "ID": "synthetic_financial_v1",
            "Title": "Synthetic MRO Cost Parameters",
            "Type": "Synthetic (seed=42)",
            "Used by": "Financial",
        },
    ]
    ui.data_table(rows)
    if DATA_SOURCES_MD.exists():
        st.caption("Full onboarding detail (checksums, citations, schemas): docs/DATA_SOURCES.md")
    else:
        st.caption("docs/DATA_SOURCES.md not found.")


def _render_reproducibility() -> None:
    ui.section("Reproducibility (seeds & fingerprints)")
    reports = {
        "RUL model card": dl.load_rul_model_card(),
        "Anomaly model card": dl.load_anomaly_model_card(),
        "Forecasting": dl.load_forecast_results(),
        "Inventory": dl.load_inventory_analysis(),
        "Financial": dl.load_financial_analysis(),
        "Explainability (SHAP)": dl.load_rul_explanation(),
    }

    def _extract(report: dict[str, Any] | None) -> dict[str, str]:
        if not report:
            return {"status": "missing"}
        seed = (
            report.get("random_seed")
            or (report.get("feature_config") or {}).get("random_seed")
            or (report.get("metadata") or {}).get("random_seed")
        )
        meta = report.get("metadata") or {}
        fp = (
            report.get("dataset_fingerprint")
            or meta.get("data_fingerprint")
            or meta.get("inventory_fingerprint")
        )
        if isinstance(fp, dict):
            fp = next(iter(fp.values()), None)
        return {
            "random_seed": str(seed) if seed is not None else "—",
            "fingerprint": str(fp) if fp is not None else "—",
        }

    rows = []
    for name, report in reports.items():
        info = _extract(report)
        rows.append(
            {
                "Report": name,
                "Random seed": info.get("random_seed", "—"),
                "Data fingerprint": info.get("fingerprint", "—"),
                "Status": "present" if report else "missing",
            }
        )
    ui.data_table(rows)
    selected_report = st.selectbox(
        "Inspect report metadata",
        list(reports),
        key="provenance_report_metadata",
    )
    selected = reports[selected_report]
    if selected:
        metadata = selected.get("metadata") or {}
        technical = {
            key: value
            for key, value in {
                "source": selected.get("source") or metadata.get("source"),
                "random_seed": (
                    selected.get("random_seed")
                    or (selected.get("feature_config") or {}).get("random_seed")
                    or metadata.get("random_seed")
                ),
                "dataset_fingerprint": (
                    selected.get("dataset_fingerprint")
                    or metadata.get("data_fingerprint")
                    or metadata.get("inventory_fingerprint")
                ),
                "model_version": selected.get("model_version"),
                "feature_config": selected.get("feature_config"),
            }.items()
            if value is not None
        }
        with st.expander(f"{selected_report} technical metadata", expanded=False):
            st.json(technical or {"status": "No technical metadata saved."})
    else:
        st.info(f"{selected_report} report is unavailable.")
    st.caption(
        "All synthetic generators use seed=42 for reproducibility. Fingerprints are "
        "short SHA-256 hashes of the underlying data."
    )


def _render_artifacts() -> None:
    ui.section("Saved Model Artefacts")
    status = dl.model_artifact_status()
    rows = [
        {
            "Artifact": name,
            "Status": "Present" if info["exists"] else "Missing",
            "Size": f"{info['size_kb']:,.1f} KB" if info["exists"] else "—",
            "Last modified (UTC)": (
                dl.artefact_freshness(info["path"]) if info["exists"] else None
            )
            or "—",
            "Path": _display_path(str(info["path"])),
        }
        for name, info in status.items()
    ]
    status_filter = st.selectbox(
        "Filter artifacts",
        ["All", "Present", "Missing"],
        key="provenance_artifact_status",
    )
    visible_rows = (
        rows
        if status_filter == "All"
        else [row for row in rows if row["Status"] == status_filter]
    )
    ui.data_table(visible_rows)
    st.caption("Presence and file sizes describe local saved artifacts, not live service health.")


def _render_sources_md() -> None:
    if not DATA_SOURCES_MD.exists():
        return
    with st.expander("docs/DATA_SOURCES.md (raw)", expanded=False):
        text = DATA_SOURCES_MD.read_text(encoding="utf-8")
        # Show section headers only, to keep it navigable.
        headers = [ln for ln in text.splitlines() if ln.startswith("## ")]
        st.markdown("\n".join(headers) if headers else "_No section headers found._")


def _render_model_registry() -> None:
    """Render model registry entries from saved artefacts."""
    ui.section("Model Registry (FR-14)")
    try:
        from aviation_mro.persistence.database import MRODatabase
        from aviation_mro.services.model_registry import register_saved_artefacts

        db = MRODatabase()
        db.create_schema()
        entries = register_saved_artefacts(db)
        if entries:
            rows = []
            for entry in entries:
                rows.append(
                    {
                        "Model ID": entry.model_id,
                        "Model Name": entry.model_name,
                        "Version": entry.version,
                        "Algorithm": entry.algorithm,
                        "Artifact Path": entry.artifact_path,
                        "Training Date": entry.training_date or "—",
                        "Random Seed": entry.random_seed,
                    }
                )
            import pandas as pd

            df = pd.DataFrame(rows)
            ui.data_table(
                [
                    {**row, "Artifact Path": _display_path(str(row["Artifact Path"]))}
                    for row in rows
                ]
            )
            ui.csv_export_button(df, "model_registry.csv")
            ui.export_section(
                {"model_registry": df},
                "provenance_model_registry",
                source_lineage="NASA FD001 + synthetic MRO business data",
                synthetic=True,
                label="Export model registry (CSV + HTML)",
            )
        else:
            st.info("No model registry entries found.")
    except Exception as exc:  # pragma: no cover - defensive
        st.warning(f"Model registry unavailable: {exc}")


def render() -> None:
    """Render the Data Provenance & Sources page."""
    ui.AeroCommandHeader(
        title="Data Sources & Model Registry",
        subtitle="Where every dataset and model artefact comes from, and how it is reproduced",
        source_kinds=["mixed"],
        status="Dataset status: Mixed sources",
    )
    model_status = dl.model_artifact_status()
    present = sum(1 for artifact in model_status.values() if artifact.get("exists"))
    report_paths = [
        dl.REPORTS_DIR / "model_card_baseline_v2.json",
        dl.REPORTS_DIR / "anomaly_model_card.json",
        dl.REPORTS_DIR / "forecasting" / "forecast_results.json",
        dl.REPORTS_DIR / "inventory" / "inventory_analysis.json",
        dl.REPORTS_DIR / "financial" / "financial_analysis.json",
        dl.REPORTS_DIR / "explainability" / "rul_shap_summary.json",
    ]
    present_reports = sum(path.exists() for path in report_paths)
    summary = st.columns(3)
    with summary[0]:
        st.metric("Documented sources", "4", "NASA simulation + synthetic data")
    with summary[1]:
        st.metric(
            "Saved model artifacts",
            f"{present}/{len(model_status)}",
            "Local file availability",
        )
    with summary[2]:
        st.metric("Saved analysis reports", f"{present_reports}/{len(report_paths)}")

    source_tab, artifact_tab, reproducibility_tab = st.tabs(
        ["Source catalog", "Artifact registry", "Reproducibility"]
    )
    with source_tab:
        _render_sources_table()
        with st.expander("Source definitions and scope", expanded=False):
            _render_legend()
            _render_sources_md()
    with artifact_tab:
        _render_artifacts()
        _render_model_registry()
        with st.expander("Model card freshness", expanded=False):
            ui.freshness_badge(
                dl.REPORTS_DIR / "model_card_baseline_v2.json",
                "Model registry freshness",
            )
    with reproducibility_tab:
        _render_reproducibility()
