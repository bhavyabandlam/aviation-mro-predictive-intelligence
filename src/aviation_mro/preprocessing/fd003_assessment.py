"""Empirical, read-only assessment helpers for NASA C-MAPSS FD003."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"sensor_{index:02d}" for index in range(1, 22)]


@dataclass(frozen=True)
class FD003Assessment:
    """Tables and narrative-ready diagnostics computed from raw FD003 frames."""

    settings: pd.DataFrame
    sensors: pd.DataFrame
    distribution_shift: pd.DataFrame
    degradation_trends: pd.DataFrame
    engine_slopes: pd.DataFrame
    engine_groups: pd.DataFrame
    group_sensor_summary: pd.DataFrame
    summary: dict[str, object]


def setting_summary(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Describe settings and within-engine jitter without assigning regimes."""
    rows: list[dict[str, object]] = []
    for split, frame in (("train", train), ("test", test)):
        for column in SETTINGS:
            series = frame[column].dropna()
            per_engine_ranges = frame.groupby("unit_id")[column].agg(
                lambda values: float(values.max() - values.min())
            )
            rows.append(
                {
                    "split": split,
                    "setting": column,
                    "n_rows": int(len(series)),
                    "n_unique": int(series.nunique()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "mean": float(series.mean()),
                    "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
                    "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
                    "median_within_engine_range": float(per_engine_ranges.median()),
                    "max_within_engine_range": float(per_engine_ranges.max()),
                    "variation": "constant" if series.nunique() <= 1 else "jitter_or_variation",
                }
            )
    return pd.DataFrame(rows)


def joint_setting_counts(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, object]:
    """Report exact joint-setting repetition; do not turn combinations into labels."""
    result: dict[str, object] = {}
    for split, frame in (("train", train), ("test", test)):
        counts = frame.groupby(SETTINGS, dropna=False).size()
        result[split] = {
            "n_joint_combinations": int(len(counts)),
            "rows_in_most_common_combination": int(counts.max()) if len(counts) else 0,
            "most_common_combination_share": float(counts.max() / len(frame))
            if len(counts) and len(frame)
            else None,
        }
    result["regime_count_inferred"] = None
    result["interpretation"] = (
        "Exact setting combinations and within-engine ranges are descriptive only; "
        "no regime labels or count are inferred from them."
    )
    return result


def sensor_characteristics(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Classify constant, zero-IQR, and varying sensors independently per split."""
    rows: list[dict[str, object]] = []
    for split, frame in (("train", train), ("test", test)):
        for sensor in SENSORS:
            series = frame[sensor].dropna()
            unique = int(series.nunique())
            std = float(series.std(ddof=1)) if len(series) > 1 else 0.0
            iqr = float(series.quantile(0.75) - series.quantile(0.25)) if len(series) else None
            classification = (
                "constant"
                if unique <= 1 or std <= 1e-12
                else "near-constant (zero IQR)"
                if iqr == 0.0
                else "varying"
            )
            rows.append(
                {
                    "split": split,
                    "sensor": sensor,
                    "n_unique": unique,
                    "std": std,
                    "iqr": iqr,
                    "min": float(series.min()) if len(series) else None,
                    "max": float(series.max()) if len(series) else None,
                    "classification": classification,
                }
            )
    return pd.DataFrame(rows)


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjust one family of finite p-values."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, (name, p_value) in enumerate(ordered):
        running = max(running, (count - rank) * p_value)
        adjusted[name] = min(1.0, running)
    return adjusted


def train_test_distribution_shift(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compare raw sensor distributions; KS D is the reported effect size."""
    raw: dict[str, tuple[int, int, float | None, float | None]] = {}
    for sensor in SENSORS:
        train_values = train[sensor].dropna().to_numpy(dtype=float)
        test_values = test[sensor].dropna().to_numpy(dtype=float)
        if len(train_values) < 2 or len(test_values) < 2:
            raw[sensor] = (len(train_values), len(test_values), None, None)
            continue
        result = stats.ks_2samp(train_values, test_values)
        raw[sensor] = (
            len(train_values),
            len(test_values),
            float(result.statistic),
            float(result.pvalue),
        )
    adjusted = _holm_adjust(
        {sensor: values[3] for sensor, values in raw.items() if values[3] is not None}
    )
    return pd.DataFrame(
        [
            {
                "sensor": sensor,
                "n_train": n_train,
                "n_test": n_test,
                "ks_d": ks_d,
                "p_value": p_value,
                "p_adj_holm": adjusted.get(sensor),
                "analysis_type": "exploratory",
            }
            for sensor, (n_train, n_test, ks_d, p_value) in raw.items()
        ]
    )


def _engine_slopes(
    train: pd.DataFrame, sensors: list[str], late_life_fraction: float = 0.2
) -> pd.DataFrame:
    if not 0.0 < late_life_fraction <= 0.5:
        raise ValueError("late_life_fraction must be in (0, 0.5]")
    rows: list[dict[str, object]] = []
    for unit_id, group in train.groupby("unit_id", sort=True):
        end_cycle = float(group["cycle"].max())
        start_cycle = float(group["cycle"].min())
        late_start = end_cycle - (end_cycle - start_cycle) * late_life_fraction
        late = group[group["cycle"] >= late_start]
        cycles = late["cycle"].to_numpy(dtype=float)
        for sensor in sensors:
            values = late[sensor].to_numpy(dtype=float)
            slope = (
                float(stats.linregress(cycles, values).slope)
                if len(np.unique(cycles)) > 1 and len(np.unique(values)) > 1
                else np.nan
            )
            rows.append({"unit_id": cast(int, unit_id), "sensor": sensor, "slope": slope})
    return pd.DataFrame(rows)


def degradation_summary(engine_slopes: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-engine slopes; engines remain the unit of analysis."""
    rows: list[dict[str, object]] = []
    for sensor, group in engine_slopes.groupby("sensor", sort=True):
        slopes = group["slope"].dropna()
        rows.append(
            {
                "sensor": sensor,
                "n_engines": int(len(slopes)),
                "median_slope_per_cycle": float(slopes.median()) if len(slopes) else None,
                "mean_slope_per_cycle": float(slopes.mean()) if len(slopes) else None,
                "fraction_positive": float((slopes > 0).mean()) if len(slopes) else None,
                "fraction_negative": float((slopes < 0).mean()) if len(slopes) else None,
            }
        )
    return pd.DataFrame(rows)


def early_late_summary(train: pd.DataFrame, window_fraction: float = 0.2) -> pd.DataFrame:
    """Compare first/last life fractions within each training engine."""
    if not 0.0 < window_fraction <= 0.5:
        raise ValueError("window_fraction must be in (0, 0.5]")
    rows: list[dict[str, object]] = []
    for unit_id, group in train.groupby("unit_id", sort=True):
        group = group.sort_values("cycle")
        start = float(group["cycle"].min())
        end = float(group["cycle"].max())
        span = end - start
        early = group[group["cycle"] <= start + window_fraction * span]
        late = group[group["cycle"] >= end - window_fraction * span]
        for sensor in SENSORS:
            delta = float(late[sensor].mean() - early[sensor].mean())
            rows.append(
                {
                    "unit_id": cast(int, unit_id),
                    "sensor": sensor,
                    "early_to_late_change": delta,
                }
            )
    changes = pd.DataFrame(rows)
    summary = (
        changes.groupby("sensor")["early_to_late_change"]
        .agg(
            n_engines="count",
            median_change="median",
            mean_change="mean",
            fraction_increased=lambda values: float((values > 0).mean()),
            fraction_decreased=lambda values: float((values < 0).mean()),
        )
        .reset_index()
    )
    return summary


def exploratory_engine_groups(
    engine_slopes: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Explore train-engine slope groupings; labels are not fault-mode truth."""
    wide = engine_slopes.pivot(index="unit_id", columns="sensor", values="slope")
    usable = wide.loc[:, wide.notna().any(axis=0)].fillna(0.0)
    n_engines = len(usable)
    if n_engines < 3 or usable.shape[1] == 0 or usable.nunique().max() <= 1:
        empty_groups = pd.DataFrame(columns=["unit_id", "exploratory_group"])
        empty_summary = pd.DataFrame(columns=["exploratory_group", "engine_count"])
        return (
            empty_groups,
            empty_summary,
            {
                "available": False,
                "reason": "insufficient varying training-engine slopes for exploratory grouping",
            },
        )

    scaled = StandardScaler().fit_transform(usable)
    candidate_ks = range(2, min(6, n_engines))
    best: tuple[float, int, np.ndarray] | None = None
    for count in candidate_ks:
        labels = KMeans(n_clusters=count, random_state=seed, n_init=10).fit_predict(scaled)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(scaled, labels, n_jobs=1))
        if best is None or score > best[0]:
            best = (score, count, labels)
    if best is None:
        return (
            pd.DataFrame(columns=["unit_id", "exploratory_group"]),
            pd.DataFrame(columns=["exploratory_group", "engine_count"]),
            {"available": False, "reason": "no valid cluster partition was produced"},
        )

    score, count, labels = best
    groups = pd.DataFrame(
        {"unit_id": usable.index.astype(int), "exploratory_group": labels.astype(int)}
    )
    summary_rows: list[dict[str, object]] = []
    for label, unit_ids in groups.groupby("exploratory_group")["unit_id"]:
        subset = engine_slopes[engine_slopes["unit_id"].isin(unit_ids)]
        for sensor, group in subset.groupby("sensor"):
            values = group["slope"].dropna()
            summary_rows.append(
                {
                    "exploratory_group": cast(int, label),
                    "engine_count": int(len(unit_ids)),
                    "sensor": sensor,
                    "median_slope_per_cycle": float(values.median()) if len(values) else None,
                }
            )
    return (
        groups,
        pd.DataFrame(summary_rows),
        {
            "available": True,
            "method": "KMeans on standardized per-engine sensor slopes; train engines only",
            "candidate_cluster_counts": list(candidate_ks),
            "selected_cluster_count": count,
            "silhouette_score": score,
            "engine_count": n_engines,
            "interpretation": (
                "Exploratory groupings only; labels are not validated fault-mode annotations."
            ),
        },
    )


def assess_fd003(train: pd.DataFrame, test: pd.DataFrame, seed: int = 42) -> FD003Assessment:
    """Compute assessment tables; fault-grouping inputs contain training data only."""
    sensor_table = sensor_characteristics(train, test)
    varying_train_sensors = sensor_table.loc[
        (sensor_table["split"] == "train") & (sensor_table["classification"] == "varying"),
        "sensor",
    ].tolist()
    slopes = _engine_slopes(train, varying_train_sensors)
    trends = degradation_summary(slopes)
    early_late = early_late_summary(train)
    groups, group_summary, grouping_info = exploratory_engine_groups(slopes, seed=seed)
    trends = trends.merge(early_late, on="sensor", how="outer", validate="one_to_one")
    summary: dict[str, object] = {
        "operating_conditions": joint_setting_counts(train, test),
        "fault_mode_grouping": grouping_info,
        "trend_method": "per-engine linear sensor slopes over the final 20% of training life",
        "early_late_method": "within-engine mean comparison over first/last 20% of training life",
        "train_engine_count": int(train["unit_id"].nunique()),
        "test_engine_count": int(test["unit_id"].nunique()),
        "train_only_for_degradation_and_grouping": True,
        "test_rul_used": False,
        "recommendation": (
            "Do not assume multiple operating regimes from small setting jitter. "
            "In Phase 2, compare train-fitted global scaling with no scaling; "
            "add condition-aware normalization only if a reproducible, separated "
            "regime structure is demonstrated."
        ),
    }
    return FD003Assessment(
        settings=setting_summary(train, test),
        sensors=sensor_table,
        distribution_shift=train_test_distribution_shift(train, test),
        degradation_trends=trends,
        engine_slopes=slopes,
        engine_groups=groups,
        group_sensor_summary=group_summary,
        summary=summary,
    )
