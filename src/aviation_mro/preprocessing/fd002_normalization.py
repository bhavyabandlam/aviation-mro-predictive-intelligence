"""FD002 operating-condition-aware normalization."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SENSORS = [f"sensor_{i:02d}" for i in range(1, 22)]
SETTINGS = ["setting_1", "setting_2", "setting_3"]


def fit_condition_normalizer(
    train: pd.DataFrame, n_clusters: int = 6, random_state: int = 42
) -> dict:
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    km.fit(train[SETTINGS])
    # per-cluster scalers for sensors
    scalers = {}
    for c in range(n_clusters):
        mask = km.labels_ == c
        sc = StandardScaler()
        block = train.loc[mask, SENSORS]
        # handle zero-variance columns: StandardScaler scale_ 0 -> set to 1
        sc.fit(block)
        # fix zero scales
        scales = np.where(sc.scale_ == 0, 1.0, sc.scale_)
        sc.scale_ = scales
        sc.var_ = scales**2
        scalers[c] = sc
    bundle = {
        "version": "fd002-condnorm-v1",
        "kmeans": km,
        "scalers": scalers,
        "settings": SETTINGS,
        "sensors": SENSORS,
        "n_clusters": n_clusters,
        "random_state": random_state,
    }
    return bundle


def apply_condition_normalization(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    out = df.copy()
    km = bundle["kmeans"]
    scalers = bundle["scalers"]
    clusters = km.predict(df[SETTINGS])
    out["op_cluster"] = clusters
    # normalize sensors per row's cluster
    norm = np.empty((len(df), len(SENSORS)), dtype=float)
    for c, sc in scalers.items():
        mask = clusters == c
        if not mask.any():
            continue
        vals = df.loc[mask, SENSORS].to_numpy(dtype=float)
        # transform with zero-scale safety
        scaled = (vals - sc.mean_) / np.where(sc.scale_ == 0, 1.0, sc.scale_)
        norm[mask] = scaled
    for i, s in enumerate(SENSORS):
        out[s] = norm[:, i]
    return out


def save_bundle(bundle: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bundle, f)


def load_bundle(path: str | Path) -> dict:
    with open(path, "rb") as f:
        result = pickle.load(f)
    assert isinstance(result, dict)
    return result
