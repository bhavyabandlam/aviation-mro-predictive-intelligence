"""Tests for FD002 Phase 3 CP4 SHAP explainability (no retraining, no test set)."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.explainability import fd002_rul_explainer as fe  # noqa: E402


class TestShapAvailability:
    def test_shap_available_and_version(self) -> None:
        assert fe.shap_available() is True
        version = fe.shap_version()
        assert version != "not-installed"
        assert version.count(".") >= 1


class TestArtifactIntegrity:
    def test_selected_artifact_loads_and_is_tree_model(self) -> None:
        artifact = fe._load_fd002_selected_artifact()
        assert hasattr(artifact, "selected_model")
        assert hasattr(artifact, "feature_names")
        assert hasattr(artifact, "imputer")
        assert hasattr(artifact, "scaler")
        assert len(artifact.feature_names) == 105
        assert artifact.selected_model is not None
        # Fresh-process-compatible importable module (not __main__).
        assert type(artifact).__module__ == "aviation_mro.models.fd002_candidates"
        model_name = type(artifact.selected_model).__name__
        assert model_name == "HistGradientBoostingRegressor"

    def test_artifact_in_tmp_reloads(self, tmp_path: Path) -> None:
        real = PROJECT_ROOT / "models" / fe.SELECTED_MODEL_ARTIFACT
        assert real.exists()
        tmp_models = tmp_path / "models"
        tmp_models.mkdir()
        import shutil

        shutil.copy(real, tmp_models / fe.SELECTED_MODEL_ARTIFACT)
        loaded = joblib.load(tmp_models / fe.SELECTED_MODEL_ARTIFACT)
        assert loaded.selected_model is not None
        assert len(loaded.feature_names) == 105


@pytest.fixture(scope="session")
def explanation_result() -> fe.Fd002ExplanationResult:
    """One real SHAP run shared by the shape/consistency/alignment tests."""
    return fe.run()


class TestExplanationRun:
    def test_run_shapes_finite_consistency_and_alignment(
        self, explanation_result: fe.Fd002ExplanationResult
    ) -> None:
        result = explanation_result

        # Model + explainer identity.
        assert result.model_version == "fd002_rul_cp2_selected_v1"
        assert result.model_algorithm == "HistGradientBoostingRegressor"
        assert result.explainer_type == "TreeExplainer"
        assert result.model_output == "raw"
        assert result.shap_version == fe.shap_version()

        # Feature alignment with the artefact.
        artifact = fe._load_fd002_selected_artifact()
        assert result.feature_names == list(artifact.feature_names)
        assert result.n_features == len(result.feature_names) == 105

        # Global importance: one entry per feature, sorted desc, finite.
        assert len(result.global_importance) == result.n_features
        ranks = [g["rank"] for g in result.global_importance]
        assert ranks == list(range(1, result.n_features + 1))
        abs_vals = [g["mean_abs_shap"] for g in result.global_importance]
        assert all(np.isfinite(v) for v in abs_vals)
        assert abs_vals == sorted(abs_vals, reverse=True)

        # Local explanations present and well-formed.
        n_local = fe.Fd002ExplainerConfig().n_local_per_group
        assert 1 <= len(result.local_explanations) <= 2 * n_local
        for local in result.local_explanations:
            assert set(local.shap_values.keys()) == set(result.feature_names)
            assert set(local.feature_values_scaled.keys()) == set(result.feature_names)
            assert set(local.feature_values_raw.keys()) == set(result.feature_names)
            assert all(np.isfinite(v) for v in local.shap_values.values())
            assert all(np.isfinite(v) for v in local.feature_values_scaled.values())
            assert np.isfinite(local.prediction)
            assert np.isfinite(local.base_value)
            assert np.isfinite(local.absolute_error)
            assert np.isfinite(local.consistency_max_abs_error)
            assert len(local.top_contributions) <= 10
            for c in local.top_contributions:
                assert c["direction"] in ("increases", "decreases")

        # Consistency: base_value + sum(shap) == prediction within tolerance.
        assert result.consistency["method"] == "base_value + sum(shap_values) == prediction"
        assert result.consistency["tolerance"] == 1e-3
        assert result.consistency["n_checked"] == len(result.local_explanations)
        assert result.consistency["passed"] is True
        assert np.isfinite(result.consistency["max_abs_error"])
        assert result.consistency["max_abs_error"] < 1e-3

        # Sample metadata.
        assert result.background_size == fe.Fd002ExplainerConfig().background_size
        assert result.n_validation_rows > 0
        assert result.n_validation_engines > 0
        assert result.n_validation_engines <= 52

    def test_local_base_plus_shap_equals_prediction(
        self, explanation_result: fe.Fd002ExplanationResult
    ) -> None:
        result = explanation_result
        for local in result.local_explanations:
            reconstructed = local.base_value + sum(local.shap_values.values())
            assert abs(reconstructed - local.prediction) < 1e-3

    def test_card_limitations_and_disclaimer(
        self, explanation_result: fe.Fd002ExplanationResult
    ) -> None:
        result = explanation_result
        assert "do not establish causation" in result.causation_disclaimer.lower()
        assert any("never used for explanation" in lim for lim in result.limitations)
        assert any("no official anomaly/fault labels" in lim for lim in result.limitations)

    def test_reproducibility_deterministic(self) -> None:
        cfg = fe.Fd002ExplainerConfig()
        first = fe.run(cfg)
        second = fe.run(cfg)
        assert first.model_version == second.model_version
        assert first.local_explanations[0].base_value == second.local_explanations[0].base_value
        assert first.global_importance[0]["feature"] == second.global_importance[0]["feature"]
        assert (
            first.global_importance[0]["mean_abs_shap"]
            == second.global_importance[0]["mean_abs_shap"]
        )
        assert first.consistency["passed"] is True
        assert second.consistency["passed"] is True
