"""Focused tests for saved-evidence engine cockpit helpers."""

from __future__ import annotations

import pandas as pd

from dashboard import charts, cockpit, components
from dashboard.views import executive


def test_engine_evidence_uses_saved_cycle_rul_and_sensor_channels(monkeypatch) -> None:
    train = pd.DataFrame(
        {
            "unit_id": [1, 1, 1],
            "cycle": [1, 2, 3],
            "rul": [10, 9, 8],
            "sensor_11": [1.0, 2.0, 3.0],
        }
    )
    monkeypatch.setattr(
        cockpit,
        "_frame",
        lambda _dataset, split: train if split == "train" else pd.DataFrame(),
    )
    monkeypatch.setattr(
        cockpit,
        "_explanation",
        lambda _dataset: {
            "local_explanations": [{"unit_id": 1, "cycle": 2, "prediction": 9.0}],
            "global_importance": [{"feature": "sensor_11_<script>", "mean_abs_shap": 0.25}],
        },
    )
    monkeypatch.setattr(cockpit.dl, "load_anomaly_model_card", lambda: {})

    evidence = cockpit.build_engine_evidence("FD001", "1", "executive")

    assert evidence.prediction == 9.0
    assert evidence.observed_rul == 9.0
    assert evidence.current_cycle == 2
    assert evidence.rul_values == [10.0, 9.0, 8.0]
    assert evidence.drivers[0].column == "sensor_11"
    assert evidence.drivers[0].selected_average == 2.0
    assert evidence.drivers[0].share_percent == 100.0
    assert evidence.drivers[0].training_low == 1.1
    assert evidence.drivers[0].training_high == 2.9
    row2 = cockpit._row2_markup(evidence)
    assert row2.count('class="ac-row2-card') == 4
    assert 'class="ac-row2-grid"' in row2
    assert "SHAP 100.0%" in row2
    assert "sensor_11_&lt;script&gt;" in row2
    assert "<script>" not in row2
    assert "Baseline" in row2 and "Selected" in row2
    assert "p5–p95" in row2


def test_sensor_trajectory_labels_axes_once_and_marks_saved_attribution_cycles() -> None:
    selected = pd.DataFrame({"cycle": [1, 2, 3], "sensor_11": [10.0, 12.0, 11.0]})
    baseline = pd.DataFrame({"sensor_11": [8.0, 10.0]})

    figure = charts.sensor_trajectory_stack(
        selected,
        baseline,
        ["sensor_11"],
        [2],
    )

    attribution = next(trace for trace in figure.data if trace.name == "Flagged")
    assert list(attribution.x) == [2]
    assert list(attribution.y) == [12.0]
    assert any(trace.name == "Baseline avg" for trace in figure.data)
    assert figure.layout.xaxis.title.text == "Cycle"
    assert figure.layout.yaxis.title.text in ("", None)
    assert figure.layout.height == 300
    assert figure.layout.showlegend is False
    assert figure.layout.margin.l == 56
    assert figure.layout.margin.r == 12
    assert figure.layout.margin.t == 24
    assert figure.layout.margin.b == 34


def test_sensor_trajectory_has_one_cycle_axis_and_compact_legend() -> None:
    selected = pd.DataFrame(
        {
            "cycle": [1, 2, 3],
            "sensor_4": [10.0, 12.0, 11.0],
            "sensor_9": [20.0, 22.0, 21.0],
            "sensor_11": [30.0, 32.0, 31.0],
        }
    )
    figure = charts.sensor_trajectory_stack(
        selected,
        pd.DataFrame({"sensor_4": [9.0], "sensor_9": [19.0], "sensor_11": [29.0]}),
        ["sensor_4", "sensor_9", "sensor_11"],
        [],
    )

    assert figure.layout.xaxis.title.text in ("", None)
    assert figure.layout.xaxis2.title.text in ("", None)
    assert figure.layout.xaxis3.title.text == "Cycle"
    assert [item.text for item in figure.layout.annotations] == [
        "sensor_4",
        "sensor_9",
        "sensor_11",
    ]
    assert figure.layout.showlegend is False
    assert {trace.name for trace in figure.data if trace.showlegend} == {
        "Selected",
        "Baseline avg",
    }
    assert figure.layout.yaxis.nticks == 3
    assert figure.layout.yaxis3.nticks == 3
    assert figure.layout.yaxis.gridcolor == "rgba(148,163,184,0.08)"
    assert figure.layout.showlegend is False
    assert figure.layout.margin.l == 56
    assert figure.layout.margin.r == 12
    assert figure.layout.margin.t == 24
    assert figure.layout.margin.b == 34


def test_rul_horizon_and_cycle_plot_do_not_invent_health_thresholds() -> None:
    horizon = charts.rul_horizon_chart(30, 12.5, 14.0, max_cycle=500)
    history = charts.degradation_state_chart([1, 2], [20.0, 19.0])

    assert [trace.name for trace in horizon.data] == ["Elapsed", "Predicted"]
    assert horizon.layout.height == 112
    assert horizon.layout.showlegend is False
    assert horizon.layout.margin.l == 12
    assert horizon.layout.margin.r == 20
    assert horizon.layout.margin.t == 28
    assert horizon.layout.margin.b == 40
    assert list(horizon.layout.xaxis.range) == [0, 560.0]
    assert horizon.layout.xaxis.title.standoff == 10
    assert horizon.data[0].text == ("30",)
    assert horizon.layout.xaxis.title.text == "Cycles"
    assert len(horizon.layout.shapes) == 1
    assert horizon.layout.shapes[0].line.width == 2.5
    assert horizon.layout.shapes[0].line.dash == "solid"
    assert horizon.layout.annotations[0].text == "Obs 44"
    assert list(history.data[0].y) == [20.0, 19.0]
    assert not history.layout.shapes


def test_driver_card_delta_uses_rounded_displayed_averages_and_rank_accent(monkeypatch) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **_kwargs: rendered.append(body))

    components.AeroSensorDriverCard(
        "Sensor 04",
        "sensor_4_mean_5",
        5.19,
        baseline_average=1408.9864,
        selected_average=1404.5204,
        rank=2,
        share_percent=15.4,
        training_low=1200.0,
        training_high=1500.0,
    )

    html = rendered[0]
    assert "Sensor 04" in html
    assert "SHAP" in html and "15.4%" in html
    assert "Training p5–p95" in html
    assert "-4.466" in html
    assert "1,408.986" in html and "1,404.520" in html
    assert "--aero-accent:#F5B041" in html
    assert 'class="ac-driver-bars"' in html
    assert "<small>Baseline</small>" in html and "<small>Selected</small>" in html


def test_driver_card_escapes_saved_labels(monkeypatch) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **_kwargs: rendered.append(body))

    components.AeroSensorDriverCard(
        "<img src=x>",
        "sensor_11_<script>",
        1.0,
        baseline_average=1.0,
        selected_average=2.0,
        share_percent=100.0,
        training_low=0.0,
        training_high=3.0,
    )

    assert "&lt;img src=x&gt;" in rendered[0]
    assert "&lt;script&gt;" in rendered[0]
    assert "<img src=x>" not in rendered[0]


def test_cutaway_labels_only_saved_channels(monkeypatch) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **_kwargs: rendered.append(body))
    monkeypatch.setattr(components, "_cutaway_data_uri", lambda _path: None)

    components.AeroTurbofanCutaway(["Sensor 11", "Sensor 04"])

    svg = rendered[0]
    assert "Sensor 11" not in svg and "Sensor 04" not in svg
    assert "Signal group" not in svg
    assert "technical turbofan cutaway schematic" in svg
    assert "#F26D5B" in svg and "#F5B041" in svg
    assert "aero-pin-glow" in svg
    assert "<text" not in svg
    assert "Representative inline schematic · not live CAD" in svg


def test_cutaway_uses_cached_local_data_uri_when_available(monkeypatch) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **_kwargs: rendered.append(body))
    monkeypatch.setattr(
        components,
        "_cutaway_data_uri",
        lambda _path: "data:image/webp;base64,ZmFrZQ==",
    )

    components.AeroTurbofanCutaway([])

    assert '<img class="ac-cutaway-image"' in rendered[0]
    assert "data:image/webp;base64,ZmFrZQ==" in rendered[0]
    assert "C-MAPSS reference cutaway · not live CAD" in rendered[0]
    assert "<svg" not in rendered[0]


def test_rul_horizon_legend_includes_observation_only_when_saved(monkeypatch) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **_kwargs: rendered.append(body))

    components.AeroRulLegend(observed=True)
    components.AeroRulLegend(observed=False)

    assert "Observed" in rendered[0]
    assert "Observed" not in rendered[1]
    assert all("Elapsed" in html and "Predicted" in html for html in rendered)


def test_shared_plotly_render_uses_dark_theme_and_hides_modebar(monkeypatch) -> None:
    import plotly.graph_objects as go

    captured: list[tuple[go.Figure, dict[str, object]]] = []
    monkeypatch.setattr(
        charts.st,
        "plotly_chart",
        lambda figure, **kwargs: captured.append((figure, kwargs)),
    )

    charts.render(go.Figure())

    figure, options = captured[0]
    assert figure.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert figure.layout.plot_bgcolor == charts.SUNKEN_BG
    assert figure.layout.font.size == 10.5
    assert figure.layout.hoverlabel.bgcolor == "#0C1422"
    assert figure.layout.margin.l == 64
    assert options["config"]["displayModeBar"] is False


def test_rul_hero_renders_elapsed_arc_and_observed_delta(monkeypatch) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(components.st, "markdown", lambda body, **_kwargs: rendered.append(body))

    components.AeroTriageCard(
        label="Saved RUL estimate",
        value="20.0 cycles",
        status="Official test prediction",
        detail="FD001 · Engine 1 · Cycle 10",
        progress=1 / 3,
        progress_label="Elapsed progress",
        metrics=[
            ("Elapsed", "10 cycles"),
            ("Predicted", "20.0 cycles"),
            ("Observed", "18.0 cycles"),
        ],
        observed_delta=2.0,
    )

    assert 'class="ac-life-gauge"' in rendered[0]
    assert "Δ observed +2.0 cycles" in rendered[0]
    assert "Observed" in rendered[0]


def test_dataset_selection_survives_page_specific_widget_keys() -> None:
    from streamlit.testing.v1 import AppTest

    script = """
import streamlit as st
from dashboard.components import AeroDatasetSelector, get_active_dataset
page = st.session_state.get("test_page", "one")
AeroDatasetSelector(f"dataset_{page}")
st.text(f"active-dataset={get_active_dataset()}")
"""
    at = AppTest.from_string(script).run()
    at.session_state["aerocore_dataset"] = "FD002"
    at.session_state["test_page"] = "two"
    at.run()

    assert not at.exception
    assert any("active-dataset=FD002" in str(item.value) for item in at.text)


def test_executive_view_renders_only_the_selected_section(monkeypatch) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(executive.ui, "get_active_dataset", lambda: "FD001")
    monkeypatch.setattr(executive.cockpit, "engine_options", lambda *_args: [])
    monkeypatch.setattr(executive.ui, "AeroCommandHeader", lambda **_kwargs: "11")
    monkeypatch.setattr(executive.cockpit, "build_engine_evidence", lambda *_args: object())
    monkeypatch.setattr(
        executive.cockpit,
        "render_engine_cockpit",
        lambda _evidence: rendered.append("cockpit"),
    )
    monkeypatch.setattr(executive, "_render_fd001_portfolio", lambda: rendered.append("portfolio"))
    monkeypatch.setattr(
        executive.st,
        "segmented_control",
        lambda *_args, **_kwargs: "Failure Cockpit",
    )

    executive.render()
    assert rendered == ["cockpit"]

    rendered.clear()
    monkeypatch.setattr(
        executive.st,
        "segmented_control",
        lambda *_args, **_kwargs: "Portfolio Metrics",
    )
    executive.render()
    assert rendered == ["portfolio"]
