"""Tests for FD002 Phase 3 CP1 baseline training (synthetic FD002-shaped data)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.models import fd002_baseline as fb  # noqa: E402


def _write_synthetic_fd002(input_dir: Path, n_units: int = 30, cycles: int = 30) -> None:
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


class TestEngineSplit:
    def test_split_sizes_disjoint_deterministic(self) -> None:
        ids = list(range(1, 261))
        train_ids, val_ids = fb.split_engines(np.array(ids), val_fraction=0.2, seed=42)
        assert len(train_ids) == 208
        assert len(val_ids) == 52
        assert not (set(train_ids) & set(val_ids))
        assert sorted(train_ids + val_ids) == ids
        again = fb.split_engines(np.array(ids), val_fraction=0.2, seed=42)
        assert (train_ids, val_ids) == again

    def test_split_rejects_bad_fraction_and_single_engine(self) -> None:
        with pytest.raises(ValueError, match="val_fraction"):
            fb.split_engines(np.array([1, 2]), val_fraction=0.0)
        with pytest.raises(ValueError, match="at least 2"):
            fb.split_engines(np.array([1, 1]), val_fraction=0.5)


class TestPerEngineErrors:
    def test_macro_rmse_weights_engines_equally(self) -> None:
        df = pd.DataFrame({"unit_id": [1, 1, 1, 2]})
        y_true = np.array([10.0, 10.0, 10.0, 10.0])
        y_pred = np.array([10.0, 10.0, 13.0, 6.0])  # e1 errs 0,0,3; e2 err -4
        mae, rmse = fb._per_engine_errors(df, y_true, y_pred)
        assert mae[1] == pytest.approx(1.0)
        assert mae[2] == pytest.approx(4.0)
        assert rmse[1] == pytest.approx(np.sqrt(3.0))
        assert rmse[2] == pytest.approx(4.0)
        # Macro mean weights engines equally (not pooled by row count).
        assert float(np.mean(list(rmse.values()))) == pytest.approx((np.sqrt(3.0) + 4.0) / 2.0)


class TestPrepareData:
    def test_normalizer_fit_on_train_split_only(self, tmp_path: Path, monkeypatch: Any) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw, n_units=30, cycles=20)
        seen: dict[str, Any] = {}
        original = fb.fit_condition_normalizer

        def capturing_fit(train: pd.DataFrame, **kwargs: Any) -> Any:
            seen["unit_ids"] = sorted(train["unit_id"].unique().tolist())
            return original(train, **kwargs)

        monkeypatch.setattr(fb, "fit_condition_normalizer", capturing_fit)
        data = fb.prepare_fd002_model_data(raw, fb.FD002BaselineConfig())
        assert seen["unit_ids"] == data["train_engine_ids"]
        assert not (set(seen["unit_ids"]) & set(data["val_engine_ids"]))
        assert len(data["feature_cols"]) == 105
        assert set(data["val_df"]["unit_id"].unique()) == set(data["val_engine_ids"])

    def test_rul_cap_applied(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw, n_units=12, cycles=200)
        data = fb.prepare_fd002_model_data(raw, fb.FD002BaselineConfig(rul_cap=125))
        assert data["train_df"]["rul"].max() > 125
        assert data["train_df"]["rul_capped"].max() == 125
        assert data["val_df"]["rul_capped"].max() <= 125

    def test_test_files_never_loaded(self, tmp_path: Path, monkeypatch: Any) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw, n_units=12, cycles=10)
        requested: list[str] = []
        original = fb.load_fd002_table

        def capturing_load(source: Any, filename: str) -> pd.DataFrame:
            requested.append(filename)
            return original(source, filename)

        monkeypatch.setattr(fb, "load_fd002_table", capturing_load)
        fb.prepare_fd002_model_data(raw, fb.FD002BaselineConfig())
        assert requested == ["train_FD002.txt"]


class TestBaselineTraining:
    def test_run_saves_reloadable_artifacts_and_card(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw, n_units=30, cycles=30)
        models_dir = tmp_path / "models"
        reports_dir = tmp_path / "reports"
        artifacts = fb.run_fd002_baseline_training(
            raw_dir=raw, models_dir=models_dir, reports_dir=reports_dir
        )
        assert artifacts.rul_cap == 125
        assert artifacts.seed == 42
        assert len(artifacts.feature_names) == 105
        assert not (set(artifacts.train_engine_ids) & set(artifacts.val_engine_ids))
        assert {r.name for r in artifacts.model_results} == {
            "DummyMean",
            "DummyMedian",
            "LinearRegression",
            "Ridge",
        }
        for result in artifacts.model_results:
            assert np.isfinite(result.val_mae)
            assert np.isfinite(result.val_rmse)
            assert np.isfinite(result.val_engine_rmse_mean)
            assert np.isfinite(result.val_engine_rmse_median)
            assert np.isfinite(result.val_engine_rmse_max)
            assert np.isfinite(result.val_final_cycle_rmse)
        # Primary selection is row-level RMSE; robustness is macro RMSE.
        expected_best = min(artifacts.model_results, key=lambda r: r.val_rmse)
        assert artifacts.best_model_name == expected_best.name
        expected_macro = min(artifacts.model_results, key=lambda r: r.val_engine_rmse_mean)
        assert artifacts.best_model_by_macro_engine_rmse == expected_macro.name
        assert artifacts.best_model_name in {r.name for r in artifacts.model_results}

        loaded = joblib.load(models_dir / "fd002_rul_baseline_v1.pkl")
        assert loaded.feature_names == artifacts.feature_names
        assert hasattr(loaded.best_model, "predict")

        card = json.loads((reports_dir / "model_card_fd002_baseline.json").read_text())
        assert card["rul_cap"] == 125
        assert card["seed"] == 42
        assert card["normalizer_version"]
        assert all(len(v) == 64 for v in card["dataset_fingerprint"].values())
        assert "test_metrics" not in card
        # Corrected CP1 metric policy: row RMSE primary, macro RMSE robustness.
        assert card["primary_metric"].startswith("val_rmse")
        assert card["robustness_metric"].startswith("val_engine_rmse_mean")
        assert card["best_model"] == artifacts.best_model_name
        assert card["best_model_by_macro_engine_rmse"] == (
            artifacts.best_model_by_macro_engine_rmse
        )

    def test_artifact_reloads_in_fresh_process(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw, n_units=30, cycles=30)
        models_dir = tmp_path / "models"
        reports_dir = tmp_path / "reports"
        fb.run_fd002_baseline_training(raw_dir=raw, models_dir=models_dir, reports_dir=reports_dir)
        probe = tmp_path / "probe.py"
        probe.write_text(
            "import joblib\n"
            f"art = joblib.load(r'{models_dir / 'fd002_rul_baseline_v1.pkl'}')\n"
            "print(type(art).__module__)\n"
            "print(len(art.feature_names), art.best_model_name)\n",
            encoding="utf-8",
        )
        # LOKY_MAX_CPU_COUNT skips loky's `wmic` subprocess probe in the
        # child (wmic is absent on this host; the probe is the only
        # external process spawn joblib/sklearn may attempt during load).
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
            timeout=300,
        )
        assert result.returncode == 0, (
            f"stdout={result.stdout[-2000:]!r} stderr={result.stderr[-2000:]!r}"
        )
        assert "aviation_mro.models.fd002_baseline" in result.stdout, (
            f"stdout={result.stdout[-2000:]!r} stderr={result.stderr[-2000:]!r}"
        )
        assert "105" in result.stdout, (
            f"stdout={result.stdout[-2000:]!r} stderr={result.stderr[-2000:]!r}"
        )

    def test_reproducible_metrics(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw, n_units=30, cycles=30)
        first = fb.run_fd002_baseline_training(
            raw_dir=raw, models_dir=tmp_path / "m1", reports_dir=tmp_path / "r1"
        )
        second = fb.run_fd002_baseline_training(
            raw_dir=raw, models_dir=tmp_path / "m2", reports_dir=tmp_path / "r2"
        )
        assert first.train_engine_ids == second.train_engine_ids
        assert first.val_engine_ids == second.val_engine_ids
        for a, b in zip(first.model_results, second.model_results, strict=True):
            assert a.name == b.name
            assert a.val_mae == b.val_mae
            assert a.val_rmse == b.val_rmse
            assert a.val_engine_rmse_mean == b.val_engine_rmse_mean
            assert a.val_final_cycle_rmse == b.val_final_cycle_rmse
