"""Tests for FD002 Phase 3 CP3 anomaly detection (IsolationForest)."""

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

from aviation_mro.models import fd002_anomaly as fa  # noqa: E402
from aviation_mro.models import fd002_baseline as fb  # noqa: E402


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


class TestAnomalyPipeline:
    def test_train_only_split_and_stats(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        artifacts = fa.run_fd002_anomaly(
            raw_dir=raw,
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        # Config recorded.
        assert artifacts.config["contamination"] == fa.DEFAULT_CONTAMINATION
        assert artifacts.seed == 42
        # Split integrity identical to CP1.
        assert not (set(artifacts.train_engine_ids) & set(artifacts.val_engine_ids))
        cp1_data = fb.prepare_fd002_model_data(raw, fb.FD002BaselineConfig())
        assert artifacts.train_engine_ids == cp1_data["train_engine_ids"]
        assert artifacts.val_engine_ids == cp1_data["val_engine_ids"]
        # Feature reuse: same causal 105 features.
        assert len(artifacts.feature_names) == 105
        assert artifacts.n_train_rows > 0 and artifacts.n_val_rows > 0
        # Stats present and finite.
        for stats in (artifacts.train_stats, artifacts.val_stats):
            assert np.isfinite(stats.threshold)
            assert np.isfinite(stats.decision_score_mean)
            assert stats.n_rows > 0
        # Train anomaly rate approximately equals contamination (by quantile construction).
        assert artifacts.train_stats.anomaly_rate == pytest.approx(
            fa.DEFAULT_CONTAMINATION, abs=0.02
        )
        # Card artifacts written.
        assert (tmp_path / "models" / fa.SELECTED_ARTIFACT_NAME).exists()
        assert (tmp_path / "reports" / fa.CARD_NAME).exists()
        assert (tmp_path / "reports" / fa.PER_ENGINE_CSV_NAME).exists()
        assert (tmp_path / "reports" / fa.REPORT_MD_NAME).exists()

    def test_no_official_test_access(self, tmp_path: Path, monkeypatch: Any) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        requested: list[str] = []
        orig_table_fb = fb.load_fd002_table
        orig_table_fa = fa.load_fd002_table

        def cap_fb(source: Any, filename: str) -> Any:
            requested.append(filename)
            return orig_table_fb(source, filename)

        def cap_fa(source: Any, filename: str) -> Any:
            requested.append(filename)
            return orig_table_fa(source, filename)

        monkeypatch.setattr(fb, "load_fd002_table", cap_fb)
        monkeypatch.setattr(fa, "load_fd002_table", cap_fa)
        fa.run_fd002_anomaly(
            raw_dir=raw,
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        # Only the train file is ever loaded; official test/RUL untouched.
        assert requested[0] == "train_FD002.txt"
        assert "test_FD002.txt" not in requested
        assert "RUL_FD002.txt" not in requested

    def test_no_precision_recall_or_confirmed_fault_claims(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        artifacts = fa.run_fd002_anomaly(
            raw_dir=raw,
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        card = json.loads((tmp_path / "reports" / fa.CARD_NAME).read_text())
        text = json.dumps(card)
        assert "are confirmed faults" not in text.lower()
        assert "described as confirmed" not in text.lower()
        assert "candidates, not confirmed faults" in text
        # No precision/recall metric values are reported (only the documented
        # limitation that they are not claimed).
        stats_keys = set(artifacts.train_stats.__dataclass_fields__) | set(
            artifacts.val_stats.__dataclass_fields__
        )
        assert not any(k in ("precision", "recall", "f1") for k in stats_keys)
        assert card["contamination"] == 0.05
        assert any(
            "No precision/recall is claimed" in limitation for limitation in card["limitations"]
        )
        assert any(
            "no official anomaly/fault labels" in limitation for limitation in card["limitations"]
        )


class TestSerializationRepro:
    def test_artifact_reloads_in_fresh_process(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        models_dir = tmp_path / "models"
        fa.run_fd002_anomaly(
            raw_dir=raw,
            models_dir=models_dir,
            reports_dir=tmp_path / "reports",
        )
        probe = tmp_path / "probe.py"
        probe.write_text(
            "import joblib, numpy as np\n"
            f"art = joblib.load(r'{models_dir / fa.SELECTED_ARTIFACT_NAME}')\n"
            "print(type(art).__module__)\n"
            "scores = art.model.decision_function(np.zeros((2, len(art.feature_names))))\n"
            "print(art.threshold, scores.shape)\n",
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
        assert "aviation_mro.models.fd002_anomaly" in result.stdout, (
            f"stdout={result.stdout[-2000:]!r} stderr={result.stderr[-2000:]!r}"
        )

    def test_loaded_artifact_matches(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        models_dir = tmp_path / "models"
        artifacts = fa.run_fd002_anomaly(
            raw_dir=raw,
            models_dir=models_dir,
            reports_dir=tmp_path / "reports",
        )
        loaded = joblib.load(models_dir / fa.SELECTED_ARTIFACT_NAME)
        assert loaded.threshold == artifacts.threshold
        assert loaded.feature_names == artifacts.feature_names
        assert loaded.seed == 42
        assert hasattr(loaded.model, "decision_function")

    def test_reproducible_threshold_and_stats(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw"
        _write_synthetic_fd002(raw)
        first, _ = (
            fa.run_fd002_anomaly(
                raw_dir=raw,
                models_dir=tmp_path / "m1",
                reports_dir=tmp_path / "r1",
            ),
            None,
        )
        second = fa.run_fd002_anomaly(
            raw_dir=raw,
            models_dir=tmp_path / "m2",
            reports_dir=tmp_path / "r2",
        )
        assert first.config["contamination"] == second.config["contamination"] == 0.05
        # IsolationForest is stochastic; compare threshold/rate at tolerance.
        assert first.threshold == pytest.approx(second.threshold, rel=1e-6)
        assert first.train_stats.anomaly_rate == pytest.approx(
            second.train_stats.anomaly_rate, abs=1e-3
        )
        assert first.val_stats.anomaly_rate == pytest.approx(
            second.val_stats.anomaly_rate, abs=1e-3
        )
