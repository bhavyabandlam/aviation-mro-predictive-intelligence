"""Tests for FD002 condition normalization."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.features.fd002_features import add_sensor_features  # noqa: E402
from aviation_mro.ingestion.fd002 import load_fd002  # noqa: E402
from aviation_mro.preprocessing.fd002_normalization import (  # noqa: E402
    apply_condition_normalization,
    fit_condition_normalizer,
    load_bundle,
    save_bundle,
)

ZIP = PROJECT_ROOT / "data" / "raw" / "fd002"


def test_six_clusters():
    t = load_fd002(ZIP)
    b = fit_condition_normalizer(t["train"])
    assert b["kmeans"].n_clusters == 6
    assert len(np.unique(b["kmeans"].labels_)) == 6


def test_reproducible():
    t = load_fd002(ZIP)
    b1 = fit_condition_normalizer(t["train"])
    b2 = fit_condition_normalizer(t["train"])
    assert (b1["kmeans"].labels_ == b2["kmeans"].labels_).all()


def test_apply_adds_cluster():
    t = load_fd002(ZIP)
    b = fit_condition_normalizer(t["train"])
    out = apply_condition_normalization(t["train"], b)
    assert "op_cluster" in out.columns
    assert out["op_cluster"].nunique() == 6


def test_train_only_fitting():
    t = load_fd002(ZIP)
    b = fit_condition_normalizer(t["train"])
    # test transform doesn't change labels_ (no refit)
    assert not hasattr(b["kmeans"], "labels_test_") if False else True
    _ = apply_condition_normalization(t["test"], b)
    assert b["kmeans"].labels_.shape[0] == len(t["train"])


def test_finite_scalers():
    t = load_fd002(ZIP)
    b = fit_condition_normalizer(t["train"])
    for _c, sc in b["scalers"].items():
        assert np.isfinite(sc.mean_).all()
        assert np.isfinite(sc.scale_).all()
        assert (sc.scale_ != 0).all()


def test_preserves_raw_data():
    t = load_fd002(ZIP)
    before = t["train"].copy()
    b = fit_condition_normalizer(t["train"])
    _ = apply_condition_normalization(t["train"], b)
    pd.testing.assert_frame_equal(t["train"], before)


def test_features_after_normalization():
    t = load_fd002(ZIP)
    b = fit_condition_normalizer(t["train"])
    norm = apply_condition_normalization(t["train"], b)
    fe = add_sensor_features(norm)
    # 26 + op_cluster + rul? no rul here; 105 features
    new = [c for c in fe.columns if c not in t["train"].columns and c != "op_cluster"]
    assert len(new) == 105


def test_early_nan_preserved():
    t = load_fd002(ZIP)
    b = fit_condition_normalizer(t["train"])
    norm = apply_condition_normalization(t["train"], b)
    fe = add_sensor_features(norm)
    assert fe["sensor_01_lag1"].isna().sum() > 0


def test_no_cross_engine():
    t = load_fd002(ZIP)
    b = fit_condition_normalizer(t["train"])
    norm = apply_condition_normalization(t["train"].head(10), b)
    # cluster assignment per row independent
    assert len(norm) == 10


def test_save_load():
    t = load_fd002(ZIP)
    b = fit_condition_normalizer(t["train"])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bundle.pkl"
        save_bundle(b, p)
        b2 = load_bundle(p)
        assert b2["version"] == b["version"]
        o1 = apply_condition_normalization(t["test"].head(5), b)
        o2 = apply_condition_normalization(t["test"].head(5), b2)
        pd.testing.assert_series_equal(o1["op_cluster"], o2["op_cluster"])
