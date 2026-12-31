"""Data Sources & Model Registry page.

Renders data-source provenance for the whole platform: the sources documented
in ``docs/DATA_SOURCES.md`` (summarised here), the provenance legend, saved
model artefacts and their dataset fingerprints, and per-report reproducibility
metadata (random seed + fingerprint). Read-only.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import streamlit as st
import yaml

from aviation_mro.config import load_data_sources
from dashboard import components as ui
from dashboard import data_loader as dl

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_SOURCES_MD = PROJECT_ROOT / "docs" / "DATA_SOURCES.md"
LOGGER = logging.getLogger(__name__)


def _load_source_catalog() -> dict[str, dict[str, Any]] | None:
    """Load the registered source catalog, returning None when it is unavailable."""
    try:
        sources = load_data_sources().get("sources")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        LOGGER.warning("Could not load data source registry: %s", exc)
        return None
    if not isinstance(sources, dict) or any(
        not isinstance(source, dict) for source in sources.values()
    ):
        LOGGER.warning("Data source registry must contain a sources mapping of source records.")
        return None
    return sources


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
            "NASA C-MAPSS FD003",
            "Simulated one-condition benchmark",
            (
                "Single operating condition and two fault modes; exploratory slope groups are "
                "not confirmed fault-mode labels."
            ),
            "#9578E8",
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
            "Locally generated labour, downtime, holding and stockout cost parameters (seed=42).",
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


def _render_sources_table(sources: dict[str, dict[str, Any]] | None) -> None:
    ui.section("Documented Data Sources")
    if sources is None:
        st.warning("The source registry is unavailable; source details cannot be displayed.")
        return
    if not sources:
        st.info("No data sources are registered.")
        return
    rows = []
    for source_id, source in sources.items():
        used_by = source.get("used_by") or []
        rows.append(
            {
                "ID": source_id,
                "Title": source.get("title", "—"),
                "Publisher": source.get("publisher", "—"),
                "Type": source.get("type", "—"),
                "Status": source.get("status", "—"),
                "Used by": ", ".join(str(item) for item in used_by)
                if isinstance(used_by, list)
                else str(used_by),
                "Local path": source.get("local_path") or "—",
            }
        )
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
        "FD002 EDA report": dl.load_fd002_eda_report(),
        "FD002 RUL model card": dl.load_fd002_rul_model_card(),
        "FD002 Official test evaluation": dl.load_fd002_official_test_eval(),
        "FD002 Anomaly model card": dl.load_fd002_anomaly_model_card(),
        "FD002 Explainability (SHAP)": dl.load_fd002_rul_explanation(),
        "FD003 EDA report": dl.load_fd003_eda_report(),
        "FD003 RUL model card": dl.load_fd003_rul_model_card(),
        "FD003 Official test evaluation": dl.load_fd003_official_test_eval(),
        "FD003 Anomaly model card": dl.load_fd003_anomaly_model_card(),
        "FD003 Explainability (SHAP)": dl.load_fd003_rul_explanation(),
    }

    def _extract(report: dict[str, Any] | None) -> dict[str, str]:
        if not report:
            return {"status": "missing"}
        seed = (
            report.get("random_seed")
            if report.get("random_seed") is not None
            else report.get("seed")
        )
        seed = (
            seed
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
            "Last modified (UTC)": (dl.artefact_freshness(info["path"]) if info["exists"] else None)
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
        rows if status_filter == "All" else [row for row in rows if row["Status"] == status_filter]
    )
    ui.data_table(visible_rows)
    fd002_status = dl.fd002_artifact_status()
    fd002_rows = [
        {
            "Artifact": name,
            "Status": "Present" if info["exists"] else "Missing",
            "Size": f"{info['size_kb']:,.1f} KB" if info["exists"] else "—",
            "Last modified (UTC)": (dl.artefact_freshness(info["path"]) if info["exists"] else None)
            or "—",
            "Path": _display_path(str(info["path"])),
        }
        for name, info in fd002_status.items()
    ]
    st.markdown("**FD002 Model Artefacts (6-regime benchmark)**")
    ui.data_table(fd002_rows)
    fd003_status = dl.fd003_artifact_status()
    fd003_rows = [
        {
            "Artifact": name,
            "Status": "Present" if info["exists"] else "Missing",
            "Size": f"{info['size_kb']:,.1f} KB" if info["exists"] else "—",
            "Last modified (UTC)": (dl.artefact_freshness(info["path"]) if info["exists"] else None)
            or "—",
            "Path": _display_path(str(info["path"])),
        }
        for name, info in fd003_status.items()
    ]
    st.markdown("**FD003 Model Artefacts (single-condition benchmark)**")
    ui.data_table(fd003_rows)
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
                [{**row, "Artifact Path": _display_path(str(row["Artifact Path"]))} for row in rows]
            )
            ui.csv_export_button(df, "model_registry.csv")
            ui.export_section(
                {"model_registry": df},
                "provenance_model_registry",
                source_lineage="NASA FD001, FD002 & FD003 + synthetic MRO business data",
                synthetic=True,
                label="Export model registry (CSV + HTML)",
            )
        else:
            st.info("No model registry entries found.")
    except Exception as exc:  # pragma: no cover - defensive
        st.warning(f"Model registry unavailable: {exc}")


def render() -> None:
    """Render the Data Provenance & Sources page."""
    active_dataset = ui.get_active_dataset()
    dataset_descriptions = {
        "FD001": "FD001 single-regime + synthetic MRO sources",
        "FD002": "FD002 six-regime + synthetic MRO sources",
        "FD003": "FD003 single-condition + synthetic MRO sources",
    }
    ui.AeroCommandHeader(
        title="Data Sources & Model Registry",
        subtitle=dataset_descriptions[active_dataset],
        source_kinds=[
            {
                "FD001": "mixed",
                "FD002": "mixed_fd002",
                "FD003": "mixed_fd003",
            }[active_dataset]
        ],
        status="Dataset status: Mixed sources",
    )
    source_catalog = _load_source_catalog()
    model_status = dl.model_artifact_status()
    present = sum(1 for artifact in model_status.values() if artifact.get("exists"))
    report_paths = [
        dl.REPORTS_DIR / "model_card_baseline_v2.json",
        dl.REPORTS_DIR / "anomaly_model_card.json",
        dl.REPORTS_DIR / "forecasting" / "forecast_results.json",
        dl.REPORTS_DIR / "inventory" / "inventory_analysis.json",
        dl.REPORTS_DIR / "financial" / "financial_analysis.json",
        dl.REPORTS_DIR / "explainability" / "rul_shap_summary.json",
        dl.REPORTS_DIR / "eda_fd003" / "eda_fd003_report.json",
        dl.REPORTS_DIR / "model_card_fd003_rul.json",
        dl.REPORTS_DIR / "fd003_rul_official_test_evaluation.json",
        dl.REPORTS_DIR / "model_card_fd003_anomaly.json",
        dl.REPORTS_DIR / "explainability" / "fd003_rul_shap_summary.json",
    ]
    present_reports = sum(path.exists() for path in report_paths)
    summary = st.columns(3)
    with summary[0]:
        source_count = str(len(source_catalog)) if source_catalog is not None else "Unavailable"
        active_count = (
            sum(source.get("status") == "active" for source in source_catalog.values())
            if source_catalog is not None
            else 0
        )
        st.metric(
            "Registered data sources",
            source_count,
            f"{active_count} active" if source_catalog is not None else "Registry unavailable",
        )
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
        _render_sources_table(source_catalog)
        with st.expander("Source definitions and scope", expanded=False):
            _render_legend()
            _render_sources_md()
    with artifact_tab:
        _render_artifacts()
        _render_model_registry()
        with st.expander("Model card freshness", expanded=False):
            ui.freshness_badge(
                dl.REPORTS_DIR / "model_card_baseline_v2.json",
                "FD001 RUL model card freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "model_card_fd002_cp2.json",
                "FD002 RUL model card freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "fd002_official_test_evaluation_v1.json",
                "FD002 official test eval freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "model_card_fd002_anomaly.json",
                "FD002 anomaly model card freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "explainability" / "fd002_rul_shap_summary.json",
                "FD002 SHAP summary freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "eda_fd003" / "eda_fd003_report.json",
                "FD003 EDA report freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "model_card_fd003_rul.json",
                "FD003 RUL model card freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "fd003_rul_official_test_evaluation.json",
                "FD003 official test eval freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "model_card_fd003_anomaly.json",
                "FD003 anomaly model card freshness",
            )
            ui.freshness_badge(
                dl.REPORTS_DIR / "explainability" / "fd003_rul_shap_summary.json",
                "FD003 SHAP summary freshness",
            )
    with reproducibility_tab:
        _render_reproducibility()
