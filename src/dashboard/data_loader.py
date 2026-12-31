"""Safe loaders for dashboard artefacts.

Every loader degrades gracefully: if an artefact is missing or cannot be
parsed the loader returns ``None`` (or an empty result) instead of raising,
so a page can render a warning rather than crashing the whole app.

Data provenance is explicit. The NASA C-MAPSS FD001 benchmark powers the
EDA, RUL prediction and anomaly-detection pages; all MRO business data
(forecasting, inventory, financial) is synthetic and clearly labelled.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from aviation_mro.services.caching import ttl_cache

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
EDA_PLOTS_DIR = REPORTS_DIR / "eda" / "plots"

# ---------------------------------------------------------------------------
# Provenance metadata
# ---------------------------------------------------------------------------
SOURCE_NASA = "NASA C-MAPSS FD001 (simulated benchmark)"
SOURCE_NASA_FD003 = "NASA C-MAPSS FD003 (simulated 1-condition, 2-fault benchmark)"
SOURCE_SYNTHETIC_MRO = "Synthetic MRO business data"
SOURCE_SYNTHETIC_FIN = "Synthetic MRO financial data"

SOURCE_LEGEND = {
    "nasa": {
        "label": "NASA FD001",
        "detail": SOURCE_NASA,
        "description": (
            "Turbofan engine run-to-failure simulation published by NASA PCoE. "
            "Simulated benchmark data, not real fleet records."
        ),
    },
    "synthetic_mro": {
        "label": "Synthetic MRO",
        "detail": SOURCE_SYNTHETIC_MRO,
        "description": (
            "Synthetic weekly maintenance demand, inventory and shop parameters "
            "generated locally (seed=42). Not real airline records."
        ),
    },
    "synthetic_fin": {
        "label": "Synthetic Financial",
        "detail": SOURCE_SYNTHETIC_FIN,
        "description": (
            "Synthetic labour, downtime, holding and stockout cost parameters "
            "generated locally (seed=42). Not real airline financials."
        ),
    },
}


def artefact_freshness(path: Path | str | None) -> str | None:
    """Return the ISO-8601 UTC modification time of *path*, or ``None``.

    Always reads the live filesystem mtime (never cached) so stale data
    is visible in freshness badges.
    """
    if path is None:
        return None
    p = Path(path)
    try:
        ts = p.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
@ttl_cache(ttl_seconds=60, max_size=32)
def load_json(path: Path) -> dict[str, Any] | None:
    """Load a JSON file, returning ``None`` if missing or unparsable."""
    try:
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as fh:
            return dict(json.load(fh))
    except (OSError, json.JSONDecodeError):
        return None


def load_parquet(path: Path) -> pd.DataFrame | None:
    """Load a Parquet file, returning ``None`` if missing or unreadable."""
    try:
        if not path.exists():
            return None
        return pd.read_parquet(path)
    except (OSError, ValueError):
        return None


@st.cache_data(ttl=300, show_spinner=False)
def load_fd001_split(split: str) -> pd.DataFrame:
    """Load a cached raw FD001 split for observational dashboard exploration."""
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported FD001 split: {split}")
    from aviation_mro.analytics.eda import load_raw_data

    return load_raw_data(split)


def artifact_exists(path: Path) -> bool:
    """Return whether a file exists on disk."""
    try:
        return path.exists() and path.stat().st_size > 0
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Report loaders (JSON)
# ---------------------------------------------------------------------------
def load_eda_report() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "eda" / "eda_report.json")


def load_rul_model_card() -> dict[str, Any] | None:
    # Prefer the v2 card (leak-free model); fall back to the v1 card.
    card = load_json(REPORTS_DIR / "model_card_baseline_v2.json")
    if card is None:
        card = load_json(REPORTS_DIR / "model_card_baseline.json")
    return card


def load_anomaly_model_card() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "anomaly_model_card.json")


def load_forecast_results(target_column: str = "demand_count") -> dict[str, Any] | None:
    """Load forecast results for a given target column.

    Args:
        target_column: Target column name (demand_count, labour_hours, maintenance_expenditure)

    Returns:
        Forecast results dict, or None if not available
    """
    if target_column == "demand_count":
        return load_json(REPORTS_DIR / "forecasting" / "forecast_results.json")
    return load_json(REPORTS_DIR / "forecasting" / f"forecast_results_{target_column}.json")


def load_inventory_analysis() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "inventory" / "inventory_analysis.json")


def load_financial_analysis() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "financial" / "financial_analysis.json")


def load_rul_explanation() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "explainability" / "rul_shap_summary.json")


# ---------------------------------------------------------------------------
# Dataset loaders (Parquet)
# ---------------------------------------------------------------------------
@ttl_cache(ttl_seconds=300, max_size=32)
def load_maintenance_demand() -> pd.DataFrame | None:
    return load_parquet(DATA_DIR / "maintenance_demand.parquet")


@ttl_cache(ttl_seconds=300, max_size=32)
def load_inventory_data() -> pd.DataFrame | None:
    return load_parquet(DATA_DIR / "inventory_data.parquet")


@ttl_cache(ttl_seconds=300, max_size=32)
def load_future_buffer() -> pd.DataFrame | None:
    return load_parquet(DATA_DIR / "future_buffer.parquet")


# ---------------------------------------------------------------------------
# Model artefact loaders
# ---------------------------------------------------------------------------
@st.cache_resource(ttl=300, show_spinner=False)
def load_rul_artifact() -> Any | None:
    """Load the RUL ``TrainingArtifacts`` bundle.

    The v2 artefact was pickled from a ``__main__`` context during training,
    so we alias the dataclasses onto ``__main__`` before unpickling. If the
    shim or unpickling fails we return ``None`` and callers fall back to the
    model-card JSON (which contains all reported metrics).
    """
    path = MODELS_DIR / "baseline_rul_model_v2.pkl"
    if not artifact_exists(path):
        return None
    try:
        import joblib

        import __main__

        try:
            from aviation_mro.models import baseline as baseline_module
        except Exception:
            return None
        for name in ("TrainingArtifacts", "ModelResult"):
            cls = getattr(baseline_module, name, None)
            if cls is not None and not hasattr(__main__, name):
                setattr(__main__, name, cls)
        return joblib.load(path)
    except Exception:
        return None


@st.cache_resource(ttl=300, show_spinner=False)
def load_anomaly_detector() -> Any | None:
    """Load the fitted IsolationForest anomaly detector, or ``None``."""
    path = MODELS_DIR / "anomaly_model.pkl"
    if not artifact_exists(path):
        return None
    try:
        from aviation_mro.models.anomaly_model import (
            IsolationForestAnomalyDetector,
        )

        return IsolationForestAnomalyDetector.load(path)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Model artefact status (for the executive overview health check)
# ---------------------------------------------------------------------------
def model_artifact_status() -> dict[str, dict[str, Any]]:
    """Report existence and size of each saved model artefact."""
    artefacts = {
        "RUL model (GradientBoosting)": MODELS_DIR / "baseline_rul_model_v2.pkl",
        "Anomaly model (IsolationForest)": MODELS_DIR / "anomaly_model.pkl",
        "Seasonal-naive baseline": REPORTS_DIR
        / "forecasting"
        / "models"
        / "seasonal_naive_m52_baseline.pkl",
        "Naive baseline": REPORTS_DIR / "forecasting" / "models" / "naive_baseline.pkl",
    }
    status: dict[str, dict[str, Any]] = {}
    for name, path in artefacts.items():
        exists = artifact_exists(path)
        status[name] = {
            "exists": exists,
            "path": str(path),
            "size_kb": round(path.stat().st_size / 1024, 1) if exists else 0.0,
        }
    return status


# ---------------------------------------------------------------------------
# NASA C-MAPSS FD002 provenance & dataset-aware loaders (additive)
# ---------------------------------------------------------------------------
SOURCE_NASA_FD002 = "NASA C-MAPSS FD002 (simulated 6-regime benchmark)"
FD002_DATA_DIR = DATA_DIR / "fd002"
FD002_EDA_PLOTS_DIR = REPORTS_DIR / "eda_fd002" / "plots"


@st.cache_data(ttl=300, show_spinner=False)
def load_fd002_split(split: str) -> pd.DataFrame | None:
    """Load processed FD002 train or test parquet without modifying FD001."""
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported FD002 split: {split}")
    return load_parquet(FD002_DATA_DIR / f"{split}_processed.parquet")


@ttl_cache(ttl_seconds=300, max_size=2)
def load_fd002_test_rul_targets() -> pd.DataFrame | None:
    """Load official final-cycle RUL targets for FD002 test engines."""
    return load_parquet(FD002_DATA_DIR / "test_rul_targets.parquet")


def load_fd002_eda_report() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "eda_fd002" / "eda_fd002_report.json")


def load_fd002_rul_model_card() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "model_card_fd002_cp2.json")


def load_fd002_official_test_eval() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "fd002_official_test_evaluation_v1.json")


def load_fd002_anomaly_model_card() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "model_card_fd002_anomaly.json")


@ttl_cache(ttl_seconds=300, max_size=4)
def load_fd002_anomaly_per_engine() -> pd.DataFrame | None:
    path = REPORTS_DIR / "fd002_anomaly_per_engine.csv"
    if not artifact_exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_fd002_rul_explanation() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "explainability" / "fd002_rul_shap_summary.json")


@st.cache_resource(ttl=300, show_spinner=False)
def load_fd002_rul_artifact() -> Any | None:
    """Load the frozen FD002 CP2 RUL bundle (includes condnorm/imputer/scaler)."""
    path = MODELS_DIR / "fd002_rul_cp2_selected_v1.pkl"
    if not artifact_exists(path):
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


@st.cache_resource(ttl=300, show_spinner=False)
def load_fd002_anomaly_artifact() -> Any | None:
    """Load the frozen FD002 IsolationForest bundle (includes condnorm/imputer/scaler)."""
    path = MODELS_DIR / "fd002_anomaly_v1.pkl"
    if not artifact_exists(path):
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


def fd002_artifact_status() -> dict[str, dict[str, Any]]:
    """Report existence and size of each saved FD002 model artefact."""
    artefacts = {
        "FD002 CondNorm (6 regimes)": MODELS_DIR / "fd002_condnorm_v1.pkl",
        "FD002 RUL model (HistGradientBoosting)": MODELS_DIR / "fd002_rul_cp2_selected_v1.pkl",
        "FD002 Anomaly model (IsolationForest)": MODELS_DIR / "fd002_anomaly_v1.pkl",
    }
    status: dict[str, dict[str, Any]] = {}
    for name, path in artefacts.items():
        exists = artifact_exists(path)
        status[name] = {
            "exists": exists,
            "path": str(path),
            "size_kb": round(path.stat().st_size / 1024, 1) if exists else 0.0,
        }
    return status


# ---------------------------------------------------------------------------
# NASA C-MAPSS FD003 provenance & dataset-aware loaders
# ---------------------------------------------------------------------------
FD003_DATA_DIR = DATA_DIR / "fd003"
FD003_EDA_PLOTS_DIR = REPORTS_DIR / "eda_fd003" / "plots"


def _fd003_version_dir() -> Path | None:
    """Resolve the published FD003 Parquet version selected by CURRENT."""
    current = FD003_DATA_DIR / "CURRENT"
    try:
        version = current.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not version or Path(version).name != version:
        return None
    version_dir = FD003_DATA_DIR / "versions" / version
    return version_dir if version_dir.is_dir() else None


@st.cache_data(ttl=300, show_spinner=False)
def load_fd003_split(split: str) -> pd.DataFrame | None:
    """Load a processed FD003 split from the version referenced by CURRENT."""
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported FD003 split: {split}")
    version_dir = _fd003_version_dir()
    return load_parquet(version_dir / f"{split}_processed.parquet") if version_dir else None


@ttl_cache(ttl_seconds=300, max_size=2)
def load_fd003_test_rul_targets() -> pd.DataFrame | None:
    """Load the official FD003 final-cycle RUL targets from CURRENT's version."""
    version_dir = _fd003_version_dir()
    return load_parquet(version_dir / "test_rul_targets.parquet") if version_dir else None


def load_fd003_eda_report() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "eda_fd003" / "eda_fd003_report.json")


def load_fd003_rul_model_card() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "model_card_fd003_rul.json")


def load_fd003_official_test_eval() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "fd003_rul_official_test_evaluation.json")


def load_fd003_anomaly_model_card() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "model_card_fd003_anomaly.json")


@ttl_cache(ttl_seconds=300, max_size=4)
def load_fd003_anomaly_per_engine() -> pd.DataFrame | None:
    path = REPORTS_DIR / "fd003_anomaly_per_engine.csv"
    if not artifact_exists(path):
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def load_fd003_rul_explanation() -> dict[str, Any] | None:
    return load_json(REPORTS_DIR / "explainability" / "fd003_rul_shap_summary.json")


@st.cache_resource(ttl=300, show_spinner=False)
def load_fd003_rul_artifact() -> Any | None:
    """Load the frozen FD003 RUL model, or return None when unavailable."""
    path = MODELS_DIR / "fd003_rul_selected_v1.joblib"
    if not artifact_exists(path):
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


@st.cache_resource(ttl=300, show_spinner=False)
def load_fd003_anomaly_artifact() -> Any | None:
    """Load the frozen FD003 anomaly model, or return None when unavailable."""
    path = MODELS_DIR / "fd003_anomaly_v1.joblib"
    if not artifact_exists(path):
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


def fd003_artifact_status() -> dict[str, dict[str, Any]]:
    """Report only the saved FD003 RUL and anomaly model artifacts."""
    artefacts = {
        "FD003 RUL model (RandomForest)": MODELS_DIR / "fd003_rul_selected_v1.joblib",
        "FD003 Anomaly model (IsolationForest)": MODELS_DIR / "fd003_anomaly_v1.joblib",
    }
    status: dict[str, dict[str, Any]] = {}
    for name, path in artefacts.items():
        exists = artifact_exists(path)
        status[name] = {
            "exists": exists,
            "path": str(path),
            "size_kb": round(path.stat().st_size / 1024, 1) if exists else 0.0,
        }
    return status
