"""FD003 train-only preprocessing, grouped-CV, and anomaly fit guardrails."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from aviation_mro.models import fd003_anomaly, fd003_rul
from aviation_mro.preprocessing.fd003_preprocessing import fit_fd003_preprocessor
from tests.fd003_test_utils import write_fd003_dataset


def test_rul_cv_is_engine_disjoint_and_never_loads_test_or_official_rul(
    tmp_path, monkeypatch
) -> None:
    raw_dir = tmp_path / "raw"
    write_fd003_dataset(raw_dir, n_train=15, train_cycles=6, include_test=False)
    original_fit = fd003_rul.fit_fd003_preprocessor
    fit_engine_sets: list[set[int]] = []

    def tracking_fit(frame, **kwargs):
        fit_engine_sets.append(set(frame["unit_id"].astype(int).unique()))
        return original_fit(frame, **kwargs)

    monkeypatch.setattr(fd003_rul, "fit_fd003_preprocessor", tracking_fit)
    monkeypatch.setattr(
        fd003_rul,
        "get_fd003_candidates",
        lambda seed: {"DummyMean": DummyRegressor(strategy="mean")},
    )
    monkeypatch.setattr(
        fd003_rul,
        "load_fd003_rul",
        lambda *_args: (_ for _ in ()).throw(AssertionError("official RUL loaded")),
    )
    original_loader = fd003_rul.load_fd003_table

    def guarded_loader(directory, filename):
        assert filename == "train_FD003.txt"
        return original_loader(directory, filename)

    monkeypatch.setattr(fd003_rul, "load_fd003_table", guarded_loader)
    artifact, official = fd003_rul.run_fd003_rul(
        raw_dir=raw_dir,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        evaluate_official=False,
    )

    assert official is None
    all_engines = set(artifact.train_engine_ids)
    fold_sets = fit_engine_sets[:5]
    assert len(fold_sets) == 5
    assert all(len(ids) == 12 for ids in fold_sets)
    validation_sets = [all_engines - ids for ids in fold_sets]
    assert all(len(ids) == 3 for ids in validation_sets)
    assert sum(len(ids) for ids in validation_sets) == len(all_engines)
    assert all(
        train_ids.isdisjoint(val_ids)
        for train_ids, val_ids in zip(fold_sets, validation_sets, strict=True)
    )
    assert set.union(*validation_sets) == all_engines
    cv_errors = pd.read_csv(tmp_path / "reports" / "fd003_rul_cv_per_engine_errors.csv")
    by_variant = cv_errors.groupby("variant")
    assert all(group.groupby("unit_id")["fold"].nunique().eq(1).all() for _, group in by_variant)
    assert not any("rul" in name.lower() for name in artifact.feature_names)
    assert not (tmp_path / "reports" / fd003_rul.OFFICIAL_EVAL_NAME).exists()


def test_preprocessor_and_anomaly_fit_only_on_training_early_rows(tmp_path, monkeypatch) -> None:
    raw_dir = tmp_path / "raw"
    write_fd003_dataset(raw_dir, n_train=15, train_cycles=10, include_test=False)
    original_loader = fd003_anomaly.load_fd003_table
    loads: list[str] = []
    loaded_train: list[pd.DataFrame] = []

    def guarded_loader(directory, filename):
        loads.append(filename)
        assert filename == "train_FD003.txt"
        frame = original_loader(directory, filename)
        loaded_train.append(frame)
        return frame

    original_fit = fd003_anomaly.fit_fd003_preprocessor
    fitted: list[pd.DataFrame] = []

    def tracking_fit(frame, **kwargs):
        fitted.append(frame[["unit_id", "cycle"]].copy())
        return original_fit(frame, **kwargs)

    monkeypatch.setattr(fd003_anomaly, "load_fd003_table", guarded_loader)
    monkeypatch.setattr(fd003_anomaly, "fit_fd003_preprocessor", tracking_fit)
    artifact = fd003_anomaly.run_fd003_anomaly(
        raw_dir=raw_dir,
        models_dir=tmp_path / "anomaly_models",
        reports_dir=tmp_path / "anomaly_reports",
    )

    assert loads == ["train_FD003.txt"]
    assert set(artifact.train_engine_ids).isdisjoint(artifact.validation_engine_ids)
    assert len(fitted) == 1
    early_fit = fitted[0]
    assert set(early_fit["unit_id"].unique()).issubset(artifact.train_engine_ids)
    assert set(early_fit["unit_id"].unique()).isdisjoint(artifact.validation_engine_ids)
    assert len(early_fit) == artifact.n_early_training_rows == 12 * 2
    assert early_fit.groupby("unit_id")["cycle"].max().eq(2).all()
    early_features = loaded_train[0].merge(early_fit, on=["unit_id", "cycle"])
    assert np.isfinite(artifact.preprocessor.transform(early_features)).all()


def test_held_out_values_do_not_change_training_fitted_preprocessor(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    write_fd003_dataset(raw_dir, n_train=8, train_cycles=5, include_test=False)
    train = fd003_rul.load_fd003_table(raw_dir, "train_FD003.txt")
    fitted = fit_fd003_preprocessor(train, include_sensor_10=True, scaling="robust")
    assert fitted.scaler is not None
    center_before = fitted.scaler.center_.copy()
    held_out = train.copy()
    held_out.loc[:, "sensor_10"] = np.arange(len(held_out), dtype=float) * 1000
    assert not np.array_equal(held_out["sensor_10"].to_numpy(), train["sensor_10"].to_numpy())
    assert np.array_equal(fitted.scaler.center_, center_before)
