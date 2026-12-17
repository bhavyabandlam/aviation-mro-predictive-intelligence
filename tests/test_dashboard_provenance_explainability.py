"""Focused tests for provenance counts and explainability report exports."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from dashboard import components as ui
from dashboard.views import provenance


def _render_provenance(monkeypatch, source_loader, source_catalog_script):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(provenance, "load_data_sources", source_loader)
    monkeypatch.setattr(provenance.dl, "model_artifact_status", lambda: {})
    monkeypatch.setattr(provenance, "_render_artifacts", lambda: None)
    monkeypatch.setattr(provenance, "_render_model_registry", lambda: None)
    monkeypatch.setattr(provenance, "_render_reproducibility", lambda: None)
    monkeypatch.setattr(provenance, "_render_legend", lambda: None)
    monkeypatch.setattr(provenance, "_render_sources_md", lambda: None)
    at = AppTest.from_string(source_catalog_script)
    at.run()
    return at


class TestProvenanceSourceCount:
    def test_registered_source_count_comes_from_catalog(self, monkeypatch) -> None:
        catalog = {
            "DS-01": {"title": "NASA FD001", "status": "active"},
            "DS-02": {"title": "BTS", "status": "not_loaded"},
        }
        source_rows = []
        monkeypatch.setattr(
            provenance.ui, "data_table", lambda rows, **_kwargs: source_rows.extend(rows)
        )
        at = _render_provenance(
            monkeypatch,
            lambda: {"sources": catalog},
            "from dashboard.views.provenance import render\nrender()",
        )

        assert not at.exception
        metrics = {metric.label: metric.value for metric in at.metric}
        assert metrics["Registered data sources"] == "2"
        assert [row["ID"] for row in source_rows] == ["DS-01", "DS-02"]
        assert source_rows[0]["Publisher"] == "—"
        assert source_rows[0]["Title"] == "NASA FD001"

    def test_empty_and_unavailable_catalogs_are_reported(self, monkeypatch) -> None:
        empty = _render_provenance(
            monkeypatch,
            lambda: {"sources": {}},
            "from dashboard.views.provenance import render\nrender()",
        )
        assert not empty.exception
        assert {metric.label: metric.value for metric in empty.metric}[
            "Registered data sources"
        ] == "0"
        assert any("No data sources are registered." in str(info.value) for info in empty.info)

        def unavailable():
            raise FileNotFoundError("source registry missing")

        missing = _render_provenance(
            monkeypatch,
            unavailable,
            "from dashboard.views.provenance import render\nrender()",
        )
        assert not missing.exception
        assert {metric.label: metric.value for metric in missing.metric}[
            "Registered data sources"
        ] == "Unavailable"
        assert any(
            "source registry is unavailable" in str(warning.value) for warning in missing.warning
        )


@pytest.fixture
def saved_explanation() -> dict:
    return {
        "model_version": "test-rul-v1",
        "model_algorithm": "GradientBoostingRegressor",
        "dataset_fingerprint": {"train_FD001.txt": "fingerprint-123"},
        "global_importance": [
            {"rank": 1, "feature": "sensor_2_mean_3", "mean_abs_shap": 1.25},
            {"rank": 2, "feature": "sensor_3_slope_5", "mean_abs_shap": 0.75},
        ],
        "local_explanations": [
            {
                "unit_id": 7,
                "cycle": 42,
                "prediction": 12.5,
                "base_value": 15.0,
                "absolute_error": 1.5,
                "consistency_max_abs_error": 1e-8,
                "feature_values_scaled": {"sensor_2_mean_3": 0.5},
                "feature_values_raw": {"sensor_2_mean_3": 613.2},
                "top_contributions": [
                    {"feature": "sensor_2_mean_3", "shap_value": 1.25},
                    {"feature": "sensor_3_slope_5", "shap_value": -0.5},
                ],
            }
        ],
        "consistency": {"passed": True, "max_abs_error": 1e-8, "tolerance": 1e-6},
        "n_features": 2,
        "background_size": 20,
        "shap_version": "test",
        "explainer_type": "test fixture",
    }


class TestExplainabilityExports:
    def test_saved_results_export_to_isolated_csv_html_and_png(
        self, monkeypatch, tmp_path, saved_explanation
    ) -> None:
        from streamlit.testing.v1 import AppTest

        from aviation_mro.reporting.exporter import export_report
        from dashboard import data_loader as dl

        card = {
            "best_model": "GradientBoosting",
            "model_comparison": [
                {
                    "name": "GradientBoosting",
                    "model_type": "GradientBoostingRegressor",
                    "val_mae": 2.5,
                    "val_rmse": 3.2,
                    "val_r2": 0.91,
                }
            ],
            "test_metrics": {"mae": 3.1, "rmse": 4.2, "r2": 0.88},
        }
        monkeypatch.setattr(dl, "load_rul_explanation", lambda: saved_explanation)
        monkeypatch.setattr(dl, "load_rul_model_card", lambda: card)
        monkeypatch.setattr(ui, "EXPORTS_DIR", tmp_path)

        def export_to_tmp(report_name, frames, source_lineage=None, synthetic=False):
            return export_report(
                report_name,
                frames,
                out_dir=tmp_path,
                source_lineage=source_lineage,
                synthetic=synthetic,
            )

        monkeypatch.setattr(ui, "export_report", export_to_tmp)
        at = AppTest.from_string(
            "from dashboard.views.explainability import render\nrender()",
            default_timeout=120,
        )
        at.run()

        assert not at.exception
        pngs = list(tmp_path.glob("explainability_*.png"))
        assert len(pngs) == 3
        assert all(path.read_bytes().startswith(b"\x89PNG") for path in pngs)

        global_export = next(
            button
            for button in at.button
            if button.key == "export_btn_explainability_global_importance"
        )
        global_export.click()
        at.run()

        csv_path = tmp_path / "explainability_global_importance_global_importance.csv"
        html_path = tmp_path / "explainability_global_importance_global_importance.html"
        metadata_path = tmp_path / "explainability_global_importance_metadata.json"
        assert csv_path.exists()
        assert html_path.exists()
        assert metadata_path.exists()
        exported = pd.read_csv(csv_path)
        assert exported["Feature"].tolist() == ["sensor_2_mean_3", "sensor_3_slope_5"]
        assert exported["Model version"].unique().tolist() == ["test-rul-v1"]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["generated_utc"].endswith("Z")
        assert metadata["synthetic"] is False
        assert "NASA C-MAPSS FD001" in metadata["source_lineage"]
        assert "model_version=test-rul-v1" in metadata["source_lineage"]
        assert "top 2 features" in metadata["source_lineage"]
        assert "NASA C-MAPSS FD001" in html_path.read_text(encoding="utf-8")

        local_export = next(
            button
            for button in at.button
            if button.key == "export_btn_explainability_local_explanation"
        )
        local_export.click()
        at.run()
        local_csv = tmp_path / "explainability_local_explanation_local_explanation.csv"
        local_metadata = tmp_path / "explainability_local_explanation_metadata.json"
        assert pd.read_csv(local_csv)["SHAP value"].tolist() == [1.25, -0.5]
        local_lineage = json.loads(local_metadata.read_text(encoding="utf-8"))["source_lineage"]
        assert "engine=7; cycle=42; top 2 contributions" in local_lineage

        comparison_export = next(
            button
            for button in at.button
            if button.key == "export_btn_explainability_validation_model_metrics"
        )
        comparison_export.click()
        at.run()
        comparison_csv = (
            tmp_path / "explainability_validation_model_metrics_validation_model_metrics.csv"
        )
        comparison = pd.read_csv(comparison_csv)
        assert comparison["Model"].tolist() == ["Gradient Boosting"]
        assert comparison["Validation MAE (cycles)"].tolist() == [2.5]
        assert comparison["Source"].tolist() == ["NASA C-MAPSS FD001 (simulated benchmark)"]

    @pytest.mark.parametrize("explanation", [None, {}])
    def test_missing_or_empty_explanations_show_states_without_exports(
        self, monkeypatch, tmp_path, explanation
    ) -> None:
        from streamlit.testing.v1 import AppTest

        from dashboard import data_loader as dl

        monkeypatch.setattr(dl, "load_rul_explanation", lambda: explanation)
        monkeypatch.setattr(dl, "load_rul_model_card", lambda: None)
        monkeypatch.setattr(ui, "EXPORTS_DIR", tmp_path)
        at = AppTest.from_string(
            "from dashboard.views.explainability import render\nrender()",
            default_timeout=120,
        )
        at.run()

        assert not at.exception
        if explanation is None:
            assert any(
                "Missing artefact: SHAP summary" in str(warning.value) for warning in at.warning
            )
        else:
            messages = [str(info.value) for info in at.info]
            assert any("No global importance recorded." in message for message in messages)
            assert any("No per-engine explanations recorded." in message for message in messages)
        assert not list(tmp_path.iterdir())
        assert not any(button.key.startswith("export_btn_explainability_") for button in at.button)
