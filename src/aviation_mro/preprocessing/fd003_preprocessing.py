"""Training-fitted FD003 sensor selection, imputation and optional robust scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from aviation_mro.features.fd003_features import (
    FD003_SENSORS,
    add_fd003_features,
    fd003_feature_columns,
)

ScalingMode = Literal["none", "robust"]


class SafeRobustScaler:
    """Median/IQR scaling with unit scale for zero or invalid IQR columns."""

    center_: np.ndarray
    scale_: np.ndarray

    def fit(self, values: np.ndarray) -> SafeRobustScaler:
        matrix = np.asarray(values, dtype=float)
        self.center_ = np.median(matrix, axis=0)
        raw_scale = np.percentile(matrix, 75, axis=0) - np.percentile(matrix, 25, axis=0)
        self.scale_ = np.where(np.isfinite(raw_scale) & (raw_scale > 0.0), raw_scale, 1.0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not hasattr(self, "center_") or not hasattr(self, "scale_"):
            raise RuntimeError("SafeRobustScaler must be fitted before transform")
        transformed = (np.asarray(values, dtype=float) - self.center_) / self.scale_
        if not np.isfinite(transformed).all():
            raise ValueError("FD003 scaling produced non-finite values")
        return cast(np.ndarray, transformed)


@dataclass
class FD003Preprocessor:
    feature_names: list[str]
    selected_sensors: list[str]
    dropped_constant_sensors: list[str]
    include_sensor_10: bool
    scaling: ScalingMode
    imputer: SimpleImputer
    scaler: SafeRobustScaler | None

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        expected = set(self.feature_names)
        feature_frame = (
            frame
            if expected.issubset(frame.columns)
            else add_fd003_features(frame, self.selected_sensors)
        )
        missing = [name for name in self.feature_names if name not in feature_frame.columns]
        if missing:
            raise ValueError(f"FD003 transform frame is missing features: {missing}")
        imputed = np.asarray(self.imputer.transform(feature_frame[self.feature_names]), dtype=float)
        transformed = self.scaler.transform(imputed) if self.scaler is not None else imputed
        if not np.isfinite(transformed).all():
            raise ValueError("FD003 preprocessing produced non-finite values")
        return cast(np.ndarray, np.asarray(transformed, dtype=float))


def fit_fd003_preprocessor(
    train_frame: pd.DataFrame,
    *,
    include_sensor_10: bool,
    scaling: ScalingMode,
) -> FD003Preprocessor:
    """Fit constant filtering, median imputation and scaling on train rows only."""
    if scaling not in ("none", "robust"):
        raise ValueError(f"unsupported FD003 scaling mode: {scaling}")
    absent = [sensor for sensor in FD003_SENSORS if sensor not in train_frame.columns]
    if absent:
        raise ValueError(f"FD003 training frame is missing sensors: {absent}")

    dropped = [sensor for sensor in FD003_SENSORS if train_frame[sensor].nunique(dropna=True) <= 1]
    selected = [sensor for sensor in FD003_SENSORS if sensor not in dropped]
    if not include_sensor_10:
        selected = [sensor for sensor in selected if sensor != "sensor_10"]
    if not selected:
        raise ValueError("FD003 training data has no varying sensors to model")

    feature_names = fd003_feature_columns(selected)
    features = (
        train_frame
        if set(feature_names).issubset(train_frame.columns)
        else add_fd003_features(train_frame, selected)
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = imputer.fit_transform(features[feature_names])
    scaler = SafeRobustScaler().fit(imputed) if scaling == "robust" else None
    preprocessor = FD003Preprocessor(
        feature_names=feature_names,
        selected_sensors=selected,
        dropped_constant_sensors=dropped,
        include_sensor_10=include_sensor_10,
        scaling=scaling,
        imputer=imputer,
        scaler=scaler,
    )
    preprocessor.transform(train_frame)
    return preprocessor
