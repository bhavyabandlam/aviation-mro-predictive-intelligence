"""Tests for FD002 Phase 3 CP2 candidates/selection/freeze/test-eval."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.models import fd002_baseline as fb  # noqa: E402
from aviation_mro.models import fd002_candidates as fc  # noqa: E402

EXPECTED_MODELS = {
    "DummyMean",
    "DummyMedian",
    "LinearRegression",
    "Ridge",
    "RandomForest",
    "GradientBoosting",
    "HistGradientBoosting",
}


def _write_synthetic_fd002(input_dir: Path, n_units: int = 24, cycles: int = 24) -> None:
    rng = np.random.default_rng(42)
    combos = [(float(i), float(i * 10), float(100 - i)) for i in range(6)]

    def frame_text(units: int, cyc: int) -> str:
        lines = []
        for unit in range(1, units + 1):
            for cycle in range(1, cyc + 1):
                s1, s2, s3 = combos[(cycle + unit) % 6]
                drift = cycle * 0.05
                sensors = [
                    round(10.0 + i + drift * (i % 5) + rng.normal(0, 0.1), 6) for i in range(21)
                ]
                row = [unit, cycle, s1, s2, s3, *sensors]
                lines.append(" ".join(str(v) for v in row))
        return "\n".join(lines) + "\n"

    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "train_FD002.txt").write_text(frame_text(n_units, cycles), encoding="utf-8")
    (input_dir / "test_FD002.txt").write_text(frame_text(5, 10), encoding="utf-8")
    (input_dir / "RUL_FD002.txt").write_text("5\n4\n3\n2\n1\n", encoding="utf-8")


class TestCandidateComparison:
    def test_all_candidates_compared_identical_features(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        artifacts, official = fc.run_fd002_cp2(
            raw_dir=raw,
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            evaluate_official=False,
        )
        assert official is None
        assert {r.name for r in artifacts.model_results} == EXPECTED_MODELS
        assert all(r.n_features == 105 for r in artifacts.model_results)
        assert len(artifacts.feature_names) == 105
        for r in artifacts.model_results:
            assert np.isfinite(r.val_rmse)
            assert np.isfinite(r.val_engine_rmse_mean)
        # Identical CP1 split preserved.
        assert not (set(artifacts.train_engine_ids) & set(artifacts.val_engine_ids))
        cp1_data = fb.prepare_fd002_model_data(raw, fb.FD002BaselineConfig())
        assert artifacts.train_engine_ids == cp1_data["train_engine_ids"]
        assert artifacts.val_engine_ids == cp1_data["val_engine_ids"]
        assert artifacts.rul_cap == 125
        assert artifacts.seed == 42

    def test_selection_by_primary_and_macro(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        artifacts, _ = fc.run_fd002_cp2(
            raw_dir=raw,
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            evaluate_official=False,
        )
        assert (
            artifacts.selected_model_name
            == min(artifacts.model_results, key=lambda r: r.val_rmse).name
        )
        assert (
            artifacts.selected_model_by_macro_engine_rmse
            == min(artifacts.model_results, key=lambda r: r.val_engine_rmse_mean).name
        )
        assert artifacts.frozen is True

    def test_no_xgboost(self) -> None:
        models = fc.get_candidate_models(seed=42)
        assert set(models) == EXPECTED_MODELS
        assert not any("xgb" in name.lower() for name in models)

    def test_leakage_gate_detects_overlap(self) -> None:
        data = {
            "train_engine_ids": [1, 2, 3],
            "val_engine_ids": [3, 4],
            "normalizer_bundle": {"version": "x"},
        }
        gates = fc._leakage_gates(data, [])
        assert gates["engine_disjoint_split"] is False


class TestCardAndFreeze:
    def test_card_records_required_metadata(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        models_dir = tmp_path / "models"
        reports_dir = tmp_path / "reports"
        artifacts, _ = fc.run_fd002_cp2(
            raw_dir=raw, models_dir=models_dir, reports_dir=reports_dir, evaluate_official=False
        )
        card = json.loads((reports_dir / fc.CARD_NAME).read_text())
        assert card["selected_model"] == artifacts.selected_model_name
        assert card["primary_metric"].startswith("val_rmse")
        assert card["robustness_metric"].startswith("val_engine_rmse_mean")
        assert card["xgboost_used"] is False
        assert card["normalization"]["fit_scope"].startswith("training-split")
        assert card["train_engine_ids"] == artifacts.train_engine_ids
        assert card["feature_names"] == artifacts.feature_names
        assert all(len(v) == 64 for v in card["dataset_fingerprint"].values())
        for name in ("RandomForest", "GradientBoosting", "HistGradientBoosting"):
            assert name in card["hyperparameters"]
            assert card["hyperparameters"][name]["random_state"] == 42
        assert all(card["leakage_gates"].values())
        assert (models_dir / fc.SELECTED_ARTIFACT_NAME).exists()
        # Reports generated.
        assert (reports_dir / fc.COMPARISON_CSV_NAME).exists()
        assert (reports_dir / fc.PER_ENGINE_CSV_NAME).exists()
        assert (reports_dir / fc.RESIDUALS_CSV_NAME).exists()
        assert (reports_dir / fc.REPORT_MD_NAME).exists()
        assert not (reports_dir / fc.OFFICIAL_EVAL_NAME).exists()

    def test_cp1_artifact_not_overwritten(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        sentinel = models_dir / "fd002_rul_baseline_v1.pkl"
        sentinel.write_bytes(b"CP1-SENTINEL")
        fc.run_fd002_cp2(
            raw_dir=raw,
            models_dir=models_dir,
            reports_dir=tmp_path / "reports",
            evaluate_official=False,
        )
        assert sentinel.read_bytes() == b"CP1-SENTINEL"
        assert (models_dir / fc.SELECTED_ARTIFACT_NAME).exists()


class TestOfficialTestExactlyOnce:
    def test_official_eval_after_train_and_only_once(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        requested: list[str] = []
        orig_table_fb = fb.load_fd002_table
        orig_table_fc = fc.load_fd002_table
        orig_rul = fc.load_fd002_rul

        def cap_fb(source: Any, filename: str) -> Any:
            requested.append(filename)
            return orig_table_fb(source, filename)

        def cap_fc(source: Any, filename: str) -> Any:
            requested.append(filename)
            return orig_table_fc(source, filename)

        def cap_rul(source: Any) -> Any:
            requested.append("RUL_FD002.txt")
            return orig_rul(source)

        monkeypatch.setattr(fb, "load_fd002_table", cap_fb)
        monkeypatch.setattr(fc, "load_fd002_table", cap_fc)
        monkeypatch.setattr(fc, "load_fd002_rul", cap_rul)

        models_dir = tmp_path / "models"
        reports_dir = tmp_path / "reports"
        artifacts, official = fc.run_fd002_cp2(
            raw_dir=raw, models_dir=models_dir, reports_dir=reports_dir, evaluate_official=True
        )
        assert official is not None
        assert official["selected_model"] == artifacts.selected_model_name
        assert official["n_test_engines"] == 5
        assert np.isfinite(official["mae"])
        assert np.isfinite(official["rmse"])
        # Train loaded first; official test files only afterwards.
        assert requested[0] == "train_FD002.txt"
        assert requested.index("test_FD002.txt") > 0
        assert (reports_dir / fc.OFFICIAL_PER_ENGINE_CSV_NAME).exists()
        # Second evaluation refused.
        with pytest.raises(RuntimeError, match="already evaluated"):
            fc.run_fd002_cp2(
                raw_dir=raw,
                models_dir=models_dir,
                reports_dir=reports_dir,
                evaluate_official=True,
            )


class TestReproSerialization:
    def test_reproducible_metrics(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        first, _ = fc.run_fd002_cp2(
            raw_dir=raw,
            models_dir=tmp_path / "m1",
            reports_dir=tmp_path / "r1",
            evaluate_official=False,
        )
        second, _ = fc.run_fd002_cp2(
            raw_dir=raw,
            models_dir=tmp_path / "m2",
            reports_dir=tmp_path / "r2",
            evaluate_official=False,
        )
        assert first.selected_model_name == second.selected_model_name
        assert first.train_engine_ids == second.train_engine_ids
        for a, b in zip(first.model_results, second.model_results, strict=True):
            assert a.name == b.name
            # RandomForest (n_jobs=-1) averages trees in parallel; reduction
            # order can vary run-to-run at ~1e-16 level. Reproducibility is
            # therefore asserted to tight relative tolerance, not bitwise.
            assert a.val_rmse == pytest.approx(b.val_rmse, rel=1e-9)
            assert a.val_engine_rmse_mean == pytest.approx(b.val_engine_rmse_mean, rel=1e-9)

    def test_artifact_reloads_in_fresh_process(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        models_dir = tmp_path / "models"
        fc.run_fd002_cp2(
            raw_dir=raw,
            models_dir=models_dir,
            reports_dir=tmp_path / "reports",
            evaluate_official=False,
        )
        probe = tmp_path / "probe.py"
        probe.write_text(
            "import joblib, numpy as np\n"
            f"art = joblib.load(r'{models_dir / fc.SELECTED_ARTIFACT_NAME}')\n"
            "print(type(art).__module__)\n"
            "pred = art.selected_model.predict(np.zeros((2, len(art.feature_names))))\n"
            "print(art.selected_model_name, pred.shape)\n",
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "PYTHONPATH": str(SRC),
            "LOKY_MAX_CPU_COUNT": str(os.cpu_count() or 1),
        }
        result = subprocess.run(
            [sys.executable, str(probe)],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert result.returncode == 0, (
            f"stdout={result.stdout[-2000:]!r} stderr={result.stderr[-2000:]!r}"
        )
        assert "aviation_mro.models.fd002_candidates" in result.stdout, (
            f"stdout={result.stdout[-2000:]!r} stderr={result.stderr[-2000:]!r}"
        )

    def test_loaded_artifact_matches(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        models_dir = tmp_path / "models"
        artifacts, _ = fc.run_fd002_cp2(
            raw_dir=raw,
            models_dir=models_dir,
            reports_dir=tmp_path / "reports",
            evaluate_official=False,
        )
        loaded = joblib.load(models_dir / fc.SELECTED_ARTIFACT_NAME)
        assert loaded.selected_model_name == artifacts.selected_model_name
        assert loaded.feature_names == artifacts.feature_names
        assert hasattr(loaded.selected_model, "predict")
