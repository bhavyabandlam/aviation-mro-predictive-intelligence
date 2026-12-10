"""FD002 integration tests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from aviation_mro.persistence.fd002_parquet import current_version_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.features.fd002_features import add_sensor_features  # noqa: E402
from aviation_mro.ingestion.fd002 import load_fd002  # noqa: E402
from aviation_mro.persistence.fd002_parquet import build_and_save  # noqa: E402

SRC_DIR = PROJECT_ROOT / "data" / "raw" / "fd002"

try:
    OUT_DIR = current_version_dir(PROJECT_ROOT / "data" / "processed" / "fd002")
except FileNotFoundError:
    OUT_DIR = None

pytestmark = pytest.mark.skipif(
    OUT_DIR is None or not (SRC_DIR / "train_FD002.txt").exists(),
    reason="requires raw + published FD002 data (gitignored); provision locally",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_end_to_end_counts():
    tr = pd.read_parquet(OUT_DIR / "train_processed.parquet")
    te = pd.read_parquet(OUT_DIR / "test_processed.parquet")
    tg = pd.read_parquet(OUT_DIR / "test_rul_targets.parquet")
    assert tr.shape == (53759, 133)
    assert te.shape == (33991, 132)
    assert tg.shape == (259, 3)
    assert tr["unit_id"].nunique() == 260
    assert te["unit_id"].nunique() == 259


def test_train_only_normalization(monkeypatch):
    import sklearn.cluster
    import sklearn.preprocessing

    fit_calls = {"km": 0, "sc": 0}

    orig_km_fit = sklearn.cluster.KMeans.fit
    orig_sc_fit = sklearn.preprocessing.StandardScaler.fit

    def km_fit(self, X, *a, **k):
        fit_calls["km"] += 1
        return orig_km_fit(self, X, *a, **k)

    def sc_fit(self, X, *a, **k):
        fit_calls["sc"] += 1
        return orig_sc_fit(self, X, *a, **k)

    monkeypatch.setattr(sklearn.cluster.KMeans, "fit", km_fit)
    monkeypatch.setattr(sklearn.preprocessing.StandardScaler, "fit", sc_fit)

    from aviation_mro.preprocessing.fd002_normalization import (
        apply_condition_normalization,
        fit_condition_normalizer,
    )

    tables = load_fd002(SRC_DIR)
    bundle = fit_condition_normalizer(tables["train"])
    assert fit_calls["km"] == 1
    assert fit_calls["sc"] >= 1
    # apply must not fit
    before = dict(fit_calls)
    apply_condition_normalization(tables["test"], bundle)
    assert fit_calls == before


def test_engine_boundary_rolling():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 2],
            "cycle": [1, 2, 1],
            "sensor_01": [10.0, 12.0, 100.0],
        }
    )
    out = add_sensor_features(df)
    # engine 2 first cycle lag must be NaN (no mixing)
    assert pd.isna(out.loc[(out.unit_id == 2) & (out.cycle == 1), "sensor_01_lag1"].iloc[0])


def test_causal_no_future():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 1, 1],
            "cycle": [1, 2, 3, 4, 5],
            "sensor_01": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    base = add_sensor_features(df)
    # change future value (cycle 5) and recompute
    df2 = df.copy()
    df2.loc[4, "sensor_01"] = 999.0
    out2 = add_sensor_features(df2)
    # earlier feature values (cycles 1-4) must be unchanged
    cols = [
        "sensor_01_lag1",
        "sensor_01_diff1",
        "sensor_01_rollmean5",
        "sensor_01_rollstd5",
        "sensor_01_slope5",
    ]
    for c in cols:
        pd.testing.assert_series_equal(
            base.loc[base.cycle <= 4, c].reset_index(drop=True),
            out2.loc[out2.cycle <= 4, c].reset_index(drop=True),
        )


def test_test_rul_alignment():
    te = pd.read_parquet(OUT_DIR / "test_processed.parquet")
    tg = pd.read_parquet(OUT_DIR / "test_rul_targets.parquet")
    assert len(tg) == 259
    assert tg["unit_id"].is_unique
    last = te.groupby("unit_id")["cycle"].max()
    for _, row in tg.iterrows():
        assert int(row["cycle"]) == int(last.loc[row["unit_id"]])
    assert (tg["rul"] >= 0).all()


def test_reproducibility_checksums(tmp_path):
    out1 = tmp_path / "out1"
    meta1 = build_and_save(SRC_DIR, out1)
    out2 = tmp_path / "out2"
    meta2 = build_and_save(SRC_DIR, out2)
    # same row counts and columns
    assert meta1["train_rows"] == meta2["train_rows"]
    assert meta1["test_rows"] == meta2["test_rows"]
    assert meta1["train_columns"] == meta2["train_columns"]
    # checksums of outputs should match across identical inputs
    assert meta1["files"]["train"]["sha256"] == meta2["files"]["train"]["sha256"]
    assert meta1["files"]["test"]["sha256"] == meta2["files"]["test"]["sha256"]


def test_metadata_consistency():
    meta = json.loads((OUT_DIR / "metadata.json").read_text())
    vdir = current_version_dir(OUT_DIR) if False else OUT_DIR
    # resolve via current version dir
    vdir = current_version_dir(PROJECT_ROOT / "data" / "processed" / "fd002")
    for _key, info in meta["files"].items():
        p = vdir / info["path"]
        assert p.exists()
        assert _sha256(p) == info["sha256"]
    art = vdir / meta["normalization_artifact"]
    assert art.exists()
    assert _sha256(art) == meta["normalization_artifact_sha256"]
    assert meta["train_rows"] == 53759
    assert meta["test_rows"] == 33991
    assert meta["test_targets"] == 259
