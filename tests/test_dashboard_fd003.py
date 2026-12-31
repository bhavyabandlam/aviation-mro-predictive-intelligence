"""Isolated FD003 dashboard integration and evidence-framing tests."""

from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import cockpit, components
from dashboard import data_loader as dl


def _run_view(
    module_name: str,
    *,
    dataset: str = "FD003",
    missing_artifacts: bool = False,
    executive_section: str | None = None,
) -> AppTest:
    setup = f'st.session_state["aerocore_dataset"] = {dataset!r}\n'
    if executive_section is not None:
        setup += f'st.session_state["aero_executive_view"] = {executive_section!r}\n'
    if missing_artifacts:
        setup += (
            "from dashboard import data_loader as _dl\n"
            "_fd003_loader_names = (\n"
            "    'load_fd003_eda_report', 'load_fd003_rul_model_card',\n"
            "    'load_fd003_official_test_eval', 'load_fd003_anomaly_model_card',\n"
            "    'load_fd003_anomaly_per_engine', 'load_fd003_rul_explanation',\n"
            ")\n"
            "_fd003_original_loaders = {\n"
            "    _name: getattr(_dl, _name) for _name in _fd003_loader_names\n"
            "}\n"
            "for _name in _fd003_loader_names:\n"
            "    setattr(_dl, _name, lambda: None)\n"
        )
    if module_name == "provenance":
        setup += (
            "from dashboard.views import provenance as _provenance\n"
            "_original_registry_renderer = _provenance._render_model_registry\n"
            "_provenance._render_model_registry = lambda: None\n"
        )
    code = f"""
import sys
sys.path.insert(0, "src")
import streamlit as st
{setup}from dashboard.views import {module_name}
try:
    {module_name}.render()
finally:
    if {missing_artifacts!r}:
        for _name, _loader in _fd003_original_loaders.items():
            setattr(_dl, _name, _loader)
    if {module_name == "provenance"!r}:
        _provenance._render_model_registry = _original_registry_renderer
"""
    return AppTest.from_string(code, default_timeout=30).run()


def _all_text(at: AppTest) -> str:
    parts: list[str] = []
    for attr in (
        "title",
        "header",
        "subheader",
        "markdown",
        "caption",
        "warning",
        "info",
        "error",
        "text",
    ):
        for element in getattr(at, attr):
            parts.append(str(getattr(element, "value", "")))
    for metric in at.metric:
        parts.append(f"{metric.label} {metric.value}")
    return "\n".join(parts)


def test_fd003_loaders_resolve_current_version_and_fail_gracefully(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version_dir = tmp_path / "versions" / "published-v1"
    version_dir.mkdir(parents=True)
    (tmp_path / "CURRENT").write_text("published-v1\n", encoding="utf-8")
    monkeypatch.setattr(dl, "FD003_DATA_DIR", tmp_path)
    loaded_paths = []

    def _load(path):
        loaded_paths.append(path)
        return pd.DataFrame({"source": [path.name]})

    monkeypatch.setattr(dl, "load_parquet", _load)
    dl.load_fd003_split.clear()
    dl.load_fd003_test_rul_targets.clear()
    assert dl.load_fd003_split("train")["source"].tolist() == ["train_processed.parquet"]
    assert dl.load_fd003_test_rul_targets()["source"].tolist() == ["test_rul_targets.parquet"]
    assert loaded_paths == [
        version_dir / "train_processed.parquet",
        version_dir / "test_rul_targets.parquet",
    ]

    (tmp_path / "CURRENT").write_text("../outside", encoding="utf-8")
    dl.load_fd003_split.clear()
    dl.load_fd003_test_rul_targets.clear()
    assert dl.load_fd003_split("test") is None
    assert dl.load_fd003_test_rul_targets() is None
    with pytest.raises(ValueError, match="Unsupported FD003 split"):
        dl.load_fd003_split("validation")


def test_fd003_missing_report_csv_and_model_artifacts(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dl, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(dl, "MODELS_DIR", tmp_path / "models")
    assert dl.load_fd003_eda_report() is None
    assert dl.load_fd003_rul_model_card() is None
    assert dl.load_fd003_official_test_eval() is None
    assert dl.load_fd003_anomaly_model_card() is None
    assert dl.load_fd003_anomaly_per_engine() is None
    assert dl.load_fd003_rul_explanation() is None
    assert dl.load_fd003_rul_artifact() is None
    assert dl.load_fd003_anomaly_artifact() is None
    assert len(dl.fd003_artifact_status()) == 2
    assert not any("CondNorm" in name for name in dl.fd003_artifact_status())


def test_dataset_selection_defaults_and_fd003_provenance() -> None:
    assert components.SUPPORTED_DATASETS == ("FD001", "FD002", "FD003")
    assert components.get_active_dataset() == "FD001"
    at = AppTest.from_string(
        """
import sys
sys.path.insert(0, "src")
import streamlit as st
from dashboard import components
st.session_state["aerocore_dataset"] = "FD003"
components.source_badge("nasa_fd003")
components.source_badge("mixed_fd003")
components.AeroCommandHeader(
    "FD003 test header", source_kinds=["nasa_fd003", "mixed_fd003"]
)
"""
    ).run()
    assert not at.exception
    text = _all_text(at)
    assert "FD003 · 1 Condition · 2 Faults · No CondNorm" in text
    assert "NASA C-MAPSS FD003" in text


def test_cockpit_fd003_dispatch_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"unit_id": [1], "cycle": [1]})
    monkeypatch.setattr(dl, "load_fd003_split", lambda split: frame)
    monkeypatch.setattr(
        dl,
        "load_fd001_split",
        lambda split: pytest.fail("FD003 must not dispatch to FD001"),
    )
    monkeypatch.setattr(
        dl,
        "load_fd002_split",
        lambda split: pytest.fail("FD003 must not dispatch to FD002"),
    )
    assert cockpit._frame("FD003", "train").equals(frame)
    assert cockpit._frame("FD003", "test").equals(frame)
    monkeypatch.setattr(dl, "load_fd003_rul_explanation", lambda: {"marker": "FD003"})
    assert cockpit._explanation("FD003") == {"marker": "FD003"}
    with pytest.raises(ValueError, match="Unsupported C-MAPSS dataset"):
        cockpit.build_engine_evidence("FD999", "1", "rul")


@pytest.mark.parametrize(
    "view",
    ["executive", "eda", "rul", "anomaly", "explainability", "provenance"],
)
def test_fd003_views_render_without_exceptions(view: str) -> None:
    at = _run_view(view)
    assert not at.exception
    assert "NASA C-MAPSS FD003" in _all_text(at)


@pytest.mark.parametrize(
    "view",
    ["executive", "eda", "rul", "anomaly", "explainability", "provenance"],
)
def test_fd003_views_render_with_missing_reports(view: str) -> None:
    at = _run_view(view, missing_artifacts=True)
    assert not at.exception


def test_fd003_executive_portfolio_and_model_boundaries() -> None:
    at = _run_view("executive", executive_section="Portfolio Metrics")
    assert not at.exception
    text = _all_text(at)
    assert "FD003 RUL validation comparison" in text
    assert "Official test RMSE" in text
    assert "Validation-only anomaly candidates" in text
    assert "NASA asymmetric score is not reported" in text


def test_fd003_anomaly_and_rul_views_use_honest_framing() -> None:
    anomaly = _run_view("anomaly")
    assert not anomaly.exception
    anomaly_text = _all_text(anomaly).lower()
    assert "unsupervised candidate scores only" in anomaly_text
    assert "precision/recall is not established" in anomaly_text
    assert "confirmed failure" not in anomaly_text

    rul = _run_view("rul")
    assert not rul.exception
    rul_text = _all_text(rul)
    assert "NASA asymmetric score is not reported" in rul_text
    assert "sensor_10" in rul_text


def test_fd003_has_no_condnorm_artifact_label() -> None:
    at = _run_view("provenance")
    assert not at.exception
    text = _all_text(at)
    assert "FD003 Model Artefacts" in text
    assert "FD003 CondNorm (" not in text
