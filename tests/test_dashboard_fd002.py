"""AppTest coverage for FD001 default behaviour and FD002 dashboard views."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest


def _run_view(
    module_name: str,
    dataset: str | None = None,
    patch_official_none: bool = False,
    executive_section: str | None = None,
) -> AppTest:
    setup = ""
    if dataset is not None:
        setup += f'st.session_state["aerocore_dataset"] = {dataset!r}\n'
    if executive_section is not None:
        setup += f'st.session_state["aero_executive_view"] = {executive_section!r}\n'
    if patch_official_none:
        setup += (
            "from dashboard import data_loader as _dl\n"
            "_dl.load_fd002_official_test_eval = lambda: None\n"
        )
    if module_name == "provenance":
        setup += (
            "from dashboard.views import provenance as _provenance\n"
            "_provenance._render_model_registry = lambda: None\n"
        )
    code = f"""
import sys
sys.path.insert(0, "src")
import streamlit as st
{setup}from dashboard.views import {module_name}
{module_name}.render()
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
        for el in getattr(at, attr):
            parts.append(str(getattr(el, "value", "")))
    for m in at.metric:
        parts.append(f"{m.label} {m.value}")
    return "\n".join(parts)


@pytest.mark.parametrize(
    "view", ["executive", "eda", "rul", "anomaly", "explainability", "provenance"]
)
def test_fd001_default_views_render_cleanly(view: str) -> None:
    at = _run_view(view)
    assert not at.exception
    if view != "provenance":
        assert "NASA C-MAPSS FD002" not in _all_text(at)
        if view in {"executive", "eda", "rul", "anomaly", "explainability"}:
            assert "FD001 · 1 Regime" in _all_text(at)


def test_fd002_executive_renders_metrics_and_caveats() -> None:
    at = _run_view(
        "executive",
        dataset="FD002",
        executive_section="Portfolio Metrics",
    )
    assert not at.exception
    text = _all_text(at)
    assert "NASA C-MAPSS FD002" in text
    assert "FD002 · 6 Regimes · CondNorm" in text
    assert "19.52" in text
    assert "sensor_10" in text
    assert "sensor_16" in text
    assert "not evaluated" in text.lower()


def test_fd002_eda_renders_clusters_and_caveats() -> None:
    at = _run_view("eda", dataset="FD002")
    assert not at.exception
    text = _all_text(at)
    assert "NASA C-MAPSS FD002" in text
    assert "sensor_01" in text
    assert "sensor_10" in text
    assert "sensor_16" in text


def test_fd002_rul_separates_official_test_and_validation() -> None:
    at = _run_view("rul", dataset="FD002")
    assert not at.exception
    text = _all_text(at)
    assert "NASA C-MAPSS FD002" in text
    assert "One-time Official Test Evaluation" in text
    assert "19.52" in text
    assert "28.54" in text
    assert "0.718" in text
    assert "Validation Residual Analysis" in text


def test_fd002_anomaly_is_validation_only_with_caveats() -> None:
    at = _run_view("anomaly", dataset="FD002")
    assert not at.exception
    assert not at.error
    warnings = " ".join(str(w.value) for w in at.warning)
    assert "Validation-only" in warnings
    assert "not evaluated" in warnings
    text = _all_text(at)
    assert "NASA C-MAPSS FD002" in text
    assert "sensor_01" in text
    assert "sensor_10" in text
    assert "-51.9" in text
    assert "sensor_16" in text
    assert "2.21e-17" in text


def test_fd002_explainability_and_missing_official_fallback() -> None:
    at = _run_view("explainability", dataset="FD002")
    assert not at.exception
    text = _all_text(at)
    assert "NASA C-MAPSS FD002" in text
    assert "19.52" in text
    assert "do not establish causation" in text

    fallback = _run_view("explainability", dataset="FD002", patch_official_none=True)
    assert not fallback.exception
    fb_text = _all_text(fallback)
    assert "12.84" in fb_text


def test_fd002_provenance_shows_separate_fd002_artifacts() -> None:
    at = _run_view("provenance", dataset="FD002")
    assert not at.exception
    text = _all_text(at)
    assert "FD002 Model Artefacts" in text
