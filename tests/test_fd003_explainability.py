"""Isolated FD003 RUL explainer API and output tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aviation_mro.explainability import fd003_rul_explainer as explainer
from tests.fd003_phase4_test_utils import create_fd003_explainer_fixture

pytestmark = pytest.mark.skipif(
    not explainer.shap_available(),
    reason="requires the declared optional SHAP dependency",
)


def test_training_only_explanation_schema_and_consistency(tmp_path) -> None:
    fixture = create_fd003_explainer_fixture(tmp_path)
    config = explainer.FD003ExplainerConfig(
        models_dir=fixture["models_dir"],
        reports_dir=fixture["reports_dir"],
        processed_dir=fixture["processed_dir"],
        sample_size=48,
        n_shap_rows=24,
        n_local_per_group=2,
        random_seed=42,
    )

    result = explainer.run(config)
    output_path = tmp_path / "isolated" / "fd003_rul_shap_summary.json"
    assert explainer.save(result, output_path) == output_path
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert result.model_version == "fd003_rul_selected_v1"
    assert result.model_algorithm == "RandomForestRegressor"
    assert result.feature_names == fixture["artifact"].feature_names
    assert "sensor_10_lag1" not in result.feature_names
    assert result.n_global_rows_explained == 24
    assert result.n_training_engines == 12
    assert result.background_size == 0
    assert result.consistency["passed"] is True
    assert result.consistency["max_abs_error"] < 1e-3
    assert len(result.global_importance) == result.n_features
    assert [item["rank"] for item in result.global_importance] == list(
        range(1, result.n_features + 1)
    )
    assert all(np.isfinite(item["mean_abs_shap"]) for item in result.global_importance)
    assert len(result.local_explanations) <= 4
    assert all(
        abs(local.base_value + sum(local.shap_values.values()) - local.prediction) < 1e-3
        for local in result.local_explanations
    )
    assert "causal" in result.causation_disclaimer.lower()
    assert payload["generated_by"] == "aviation_mro.explainability.fd003_rul_explainer"
    assert explainer.load(output_path) == payload
    assert not (fixture["reports_dir"] / "explainability").exists()


def test_rejects_artifact_card_feature_mismatch(tmp_path) -> None:
    fixture = create_fd003_explainer_fixture(tmp_path)
    card_path = fixture["reports_dir"] / "model_card_fd003_rul.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["selected_features"] = ["wrong_feature"]
    card_path.write_text(json.dumps(card), encoding="utf-8")

    config = explainer.FD003ExplainerConfig(
        models_dir=fixture["models_dir"],
        reports_dir=fixture["reports_dir"],
        processed_dir=fixture["processed_dir"],
        sample_size=24,
        n_shap_rows=12,
        n_local_per_group=1,
    )
    with pytest.raises(ValueError, match="feature order"):
        explainer.run(config)
