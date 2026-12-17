"""Reusable EDA core for NASA C-MAPSS FD002 (raw sensor values).

Implements FD002 Phase 2 items 1-6 of the EDA audit: dataset profiling,
descriptive statistics, missing/duplicate detection, constant and
near-constant sensor detection, IQR outlier flagging (flags only, never
deletes rows) and operating-condition summaries. All functions are
deterministic, operate on raw FD002 frames using the existing schema
(``unit_id``, ``cycle``, ``setting_1``..``setting_3``, ``sensor_01``..
``sensor_21``) and return plain Python dicts/DataFrames so they are
independently testable on synthetic FD002-shaped data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from aviation_mro.analytics.statistics import (
    check_homogeneity,
    check_normality,
    chi_square_independence,
    cohens_d,
    interpret_cohens_d,
    kruskal_wallis,
    mann_whitney_u,
    one_way_anova,
    pearson_correlation,
    spearman_correlation,
)
from aviation_mro.targets.fd002_rul import add_train_rul

SENSORS: list[str] = [f"sensor_{i:02d}" for i in range(1, 22)]
SETTINGS: list[str] = ["setting_1", "setting_2", "setting_3"]
ID_COLUMNS: list[str] = ["unit_id", "cycle"]
DEFAULT_SEED: int = 42

# Constant: at most one distinct value, or std at/below this tolerance
# (matches fd002_assessment.constant_columns). Near-constant (non-constant):
# IQR == 0, i.e. the middle 50% of observations share a single value.
CONSTANT_STD_TOL: float = 1e-12


def sensor_columns(df: pd.DataFrame) -> list[str]:
    """Return FD002 sensor columns present in ``df``, in schema order."""
    return [c for c in SENSORS if c in df.columns]


def _float_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def column_profile(series: pd.Series) -> dict[str, object]:
    """Descriptive profile of one column (raw values, NaNs excluded)."""
    vals = series.dropna().to_numpy(dtype=float)
    n_obs = int(len(series))
    n_missing = int(n_obs - len(vals))
    n_unique = int(series.nunique(dropna=True))
    profile: dict[str, object] = {
        "name": str(series.name),
        "dtype": str(series.dtype),
        "n_obs": n_obs,
        "n_missing": n_missing,
        "missing_rate": float(n_missing / n_obs) if n_obs else None,
        "n_unique": n_unique,
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
        "median": None,
        "q25": None,
        "q75": None,
        "iqr": None,
        "skewness": None,
        "kurtosis": None,
        "is_constant": bool(n_unique <= 1),
    }
    if len(vals) == 0:
        return profile
    q25, median, q75 = (float(v) for v in np.percentile(vals, [25, 50, 75]))
    profile.update(
        {
            "min": float(vals.min()),
            "max": float(vals.max()),
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "median": median,
            "q25": q25,
            "q75": q75,
            "iqr": float(q75 - q25),
            "skewness": _float_or_none(float(stats.skew(vals)))
            if float(vals.std(ddof=1)) > 0
            else None,
            "kurtosis": _float_or_none(float(stats.kurtosis(vals)))
            if float(vals.std(ddof=1)) > 0
            else None,
        }
    )
    return profile


def descriptive_statistics(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """One-row-per-column descriptive statistics table for ``df``."""
    cols = columns if columns is not None else list(df.columns)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in dataframe: {missing}")
    rows = [column_profile(df[c]) for c in cols]
    return pd.DataFrame(rows).set_index("name")


def dataset_profile(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Shape, per-column profiles, duplicates and unit/cycle summaries."""
    profile: dict[str, object] = {
        "name": name,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": [column_profile(df[c]) for c in df.columns],
        "n_duplicate_rows": int(df.duplicated().sum()),
    }
    if {"unit_id", "cycle"} <= set(df.columns):
        cycles_per_unit = df.groupby("unit_id")["cycle"].count()
        profile["n_duplicate_unit_cycle"] = int(df.duplicated(subset=["unit_id", "cycle"]).sum())
        profile["unit_stats"] = {
            "n_units": int(df["unit_id"].nunique()),
            "cycles_per_unit_min": int(cycles_per_unit.min()),
            "cycles_per_unit_max": int(cycles_per_unit.max()),
            "cycles_per_unit_mean": float(cycles_per_unit.mean()),
            "cycles_per_unit_median": float(cycles_per_unit.median()),
            "cycles_per_unit_std": float(cycles_per_unit.std(ddof=1))
            if len(cycles_per_unit) > 1
            else 0.0,
        }
        cycles = df["cycle"].dropna().to_numpy(dtype=float)
        profile["cycle_stats"] = {
            "min": float(cycles.min()),
            "max": float(cycles.max()),
            "mean": float(cycles.mean()),
            "median": float(np.median(cycles)),
            "std": float(cycles.std(ddof=1)) if len(cycles) > 1 else 0.0,
        }
    return profile


def data_quality_summary(df: pd.DataFrame) -> dict[str, object]:
    """Missing values (per column and total) and duplicate records."""
    missing_by_column = {str(c): int(df[c].isna().sum()) for c in df.columns}
    summary: dict[str, object] = {
        "n_rows": int(len(df)),
        "missing_by_column": missing_by_column,
        "missing_total": int(sum(missing_by_column.values())),
        "n_duplicate_rows": int(df.duplicated().sum()),
    }
    if {"unit_id", "cycle"} <= set(df.columns):
        summary["n_duplicate_unit_cycle"] = int(df.duplicated(subset=["unit_id", "cycle"]).sum())
    return summary


def constant_sensor_analysis(df: pd.DataFrame, sensors: list[str] | None = None) -> pd.DataFrame:
    """Classify each sensor as constant / near-constant / informative.

    Constant: <=1 distinct value or std <= ``CONSTANT_STD_TOL``.
    Near-constant: not constant but IQR == 0. Includes n_unique, std, IQR,
    range, coefficient of variation and modal share so the classification
    can be audited rather than taken on trust.
    """
    cols = sensors if sensors is not None else sensor_columns(df)
    rows: list[dict[str, object]] = []
    for col in cols:
        if col not in df.columns:
            raise ValueError(f"sensor column not in dataframe: {col}")
        series = df[col].dropna()
        vals = series.to_numpy(dtype=float)
        if len(vals) == 0:
            rows.append(
                {
                    "sensor": col,
                    "n_unique": 0,
                    "std": None,
                    "iqr": None,
                    "range": None,
                    "cv": None,
                    "pct_at_mode": None,
                    "classification": "constant",
                }
            )
            continue
        q25, q75 = (float(v) for v in np.percentile(vals, [25, 75]))
        iqr = q75 - q25
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        mean = float(vals.mean())
        mode_share = float(series.value_counts(normalize=True).iloc[0])
        is_constant = bool(series.nunique() <= 1 or std <= CONSTANT_STD_TOL)
        classification = (
            "constant" if is_constant else "near-constant" if iqr == 0.0 else "informative"
        )
        rows.append(
            {
                "sensor": col,
                "n_unique": int(series.nunique()),
                "std": std,
                "iqr": iqr,
                "range": float(vals.max() - vals.min()),
                "cv": float(std / abs(mean)) if mean != 0 else None,
                "pct_at_mode": mode_share,
                "classification": classification,
            }
        )
    result = pd.DataFrame(rows).set_index("sensor")
    result.index.name = "sensor"
    return result


def outlier_analysis(
    df: pd.DataFrame, sensors: list[str] | None = None, k: float = 1.5
) -> pd.DataFrame:
    """IQR outlier flag rates per sensor (analytic flags only).

    A value is flagged when outside ``[q1 - k*IQR, q3 + k*IQR]`` computed
    on the non-missing raw values of that sensor. Nothing is deleted or
    altered; rates are reported so condition-driven extremes can be
    distinguished from isolated anomalies in later phases.
    """
    cols = sensors if sensors is not None else sensor_columns(df)
    rows: list[dict[str, object]] = []
    for col in cols:
        if col not in df.columns:
            raise ValueError(f"sensor column not in dataframe: {col}")
        vals = df[col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            rows.append(
                {
                    "sensor": col,
                    "q1": None,
                    "q3": None,
                    "iqr": None,
                    "lower_bound": None,
                    "upper_bound": None,
                    "n_outliers": 0,
                    "outlier_rate": None,
                }
            )
            continue
        q1, q3 = (float(v) for v in np.percentile(vals, [25, 75]))
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        n_outliers = int(((vals < lower) | (vals > upper)).sum())
        rows.append(
            {
                "sensor": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "n_outliers": n_outliers,
                "outlier_rate": float(n_outliers / len(vals)),
            }
        )
    result = pd.DataFrame(rows).set_index("sensor")
    result.index.name = "sensor"
    return result


def _setting_summary(df: pd.DataFrame) -> dict[str, object]:
    summary: dict[str, object] = {"n_rows": int(len(df)), "settings": {}}
    for col in SETTINGS:
        if col not in df.columns:
            continue
        counts = df[col].value_counts(dropna=False)
        summary["settings"][col] = {  # type: ignore[index]
            "n_unique": int(df[col].nunique(dropna=True)),
            "min": _float_or_none(float(df[col].min())),
            "max": _float_or_none(float(df[col].max())),
            "mean": _float_or_none(float(df[col].mean())),
            "std": _float_or_none(float(df[col].std(ddof=1))) if len(df[col].dropna()) > 1 else 0.0,
            "median": _float_or_none(float(df[col].median())),
            "value_counts": {
                str(value): int(count)
                for value, count in sorted(counts.items(), key=lambda kv: str(kv[0]))
            },
        }
    if all(c in df.columns for c in SETTINGS):
        combos = (
            df.groupby(SETTINGS, dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values(["count", *SETTINGS], ascending=[False, True, True, True])
        )
        summary["joint_combinations"] = [
            {
                **{c: _float_or_none(float(row[c])) for c in SETTINGS},
                "count": int(row["count"]),
            }
            for _, row in combos.iterrows()
        ]
        summary["n_joint_combinations"] = int(len(combos))
    return summary


def operating_condition_summary(
    train: pd.DataFrame, test: pd.DataFrame | None = None
) -> dict[str, object]:
    """Per-setting distributions and joint setting combinations.

    Summarises the raw operating settings actually observed in each split
    (distinct values, counts, ranges), without assigning KMeans clusters:
    cluster-level analysis is a later Phase 2 task.
    """
    result: dict[str, object] = {"train": _setting_summary(train)}
    if test is not None:
        result["test"] = _setting_summary(test)
    return result


# ---------------------------------------------------------------------------
# Checkpoint 2: correlations, degradation trends, statistical tests.
# All hypothesis-test outputs are exploratory (no pre-registered
# confirmatory hypotheses); correlations/trends are associations, not
# evidence of causation.
# ---------------------------------------------------------------------------


def _corr_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _pvalue_map(values: dict[str, object]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, value in values.items():
        out[key] = (
            float(value)
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else None
        )
    return out


def _validate_method(method: str) -> str:
    if method not in {"pearson", "spearman"}:
        raise ValueError(f"method must be 'pearson' or 'spearman', got {method!r}")
    return method


def _pair_correlation(x: pd.Series, y: pd.Series, method: str) -> dict[str, object]:
    result = pearson_correlation(x, y) if method == "pearson" else spearman_correlation(x, y)
    return {
        "correlation": _corr_none(float(result.statistic)),
        "p_value": _corr_none(float(result.p_value)),
        "n": int(result.n),
        "interpretation": result.interpretation,
    }


def sensor_sensor_correlations(
    df: pd.DataFrame, sensors: list[str] | None = None, method: str = "pearson"
) -> pd.DataFrame:
    """Pairwise sensor-sensor correlations (one row per unordered pair).

    Constant sensors yield correlation None (undefined); pairs use only
    rows where both sensors are observed. Exploratory analysis: pooled
    rows mix within-engine degradation with between-condition variation.
    """
    _validate_method(method)
    cols = sensors if sensors is not None else sensor_columns(df)
    rows: list[dict[str, object]] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            rows.append({"sensor_a": a, "sensor_b": b, **_pair_correlation(df[a], df[b], method)})
    return pd.DataFrame(rows)


def sensor_correlation_matrix(
    df: pd.DataFrame, sensors: list[str] | None = None, method: str = "pearson"
) -> pd.DataFrame:
    """Symmetric sensor-sensor correlation matrix (NaN where undefined)."""
    _validate_method(method)
    cols = sensors if sensors is not None else sensor_columns(df)
    matrix = pd.DataFrame(np.nan, index=cols, columns=cols, dtype=float)
    for c in cols:
        vals = df[c].dropna()
        if len(vals) >= 3 and vals.nunique() > 1:
            matrix.loc[c, c] = 1.0
    pairs = sensor_sensor_correlations(df, cols, method)
    for _, row in pairs.iterrows():
        corr = row["correlation"]
        if corr is not None and not (isinstance(corr, float) and np.isnan(corr)):
            matrix.loc[row["sensor_a"], row["sensor_b"]] = float(corr)
            matrix.loc[row["sensor_b"], row["sensor_a"]] = float(corr)
    return matrix


def strong_correlation_pairs(
    df: pd.DataFrame,
    sensors: list[str] | None = None,
    threshold: float = 0.7,
    method: str = "pearson",
) -> pd.DataFrame:
    """Sensor pairs with |correlation| >= ``threshold``, strongest first."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    pairs = sensor_sensor_correlations(df, sensors, method)
    if pairs.empty:
        return pairs
    strong = pairs[pairs["correlation"].abs() >= threshold].copy()
    strong["abs_correlation"] = strong["correlation"].abs()
    return strong.sort_values("abs_correlation", ascending=False).drop(columns=["abs_correlation"])


def sensor_rul_correlations(
    train_df: pd.DataFrame, sensors: list[str] | None = None
) -> pd.DataFrame:
    """Sensor vs genuine training RUL correlations (training rows only).

    RUL is the training-derived ``max_cycle_for_unit - cycle`` (via
    ``add_train_rul`` when absent); test labels are never manufactured
    here. Pooled row-level associations confound within-engine trends
    with between-engine life differences — exploratory only.
    """
    if not {"unit_id", "cycle"} <= set(train_df.columns):
        raise ValueError("train_df must contain unit_id and cycle columns")
    frame = train_df if "rul" in train_df.columns else add_train_rul(train_df)
    cols = sensors if sensors is not None else sensor_columns(frame)
    rows: list[dict[str, object]] = []
    for col in cols:
        pearson = _pair_correlation(frame[col], frame["rul"], "pearson")
        spearman = _pair_correlation(frame[col], frame["rul"], "spearman")
        rows.append(
            {
                "sensor": col,
                "pearson_r": pearson["correlation"],
                "pearson_p": pearson["p_value"],
                "pearson_n": pearson["n"],
                "spearman_rho": spearman["correlation"],
                "spearman_p": spearman["p_value"],
                "spearman_n": spearman["n"],
                "interpretation": (
                    f"Pearson r={pearson['correlation']}; Spearman rho={spearman['correlation']} "
                    "(training rows; association, not causation)"
                ),
            }
        )
    return pd.DataFrame(rows)


def sensor_engine_life_correlations(
    train_df: pd.DataFrame, sensors: list[str] | None = None
) -> pd.DataFrame:
    """Final-cycle sensor values vs total engine life (max cycle), train only.

    One observation per engine. This is an engine-life association, not a
    final-cycle RUL correlation (training RUL at the final cycle is 0).
    """
    if not {"unit_id", "cycle"} <= set(train_df.columns):
        raise ValueError("train_df must contain unit_id and cycle columns")
    cols = sensors if sensors is not None else sensor_columns(train_df)
    ordered = train_df.sort_values(["unit_id", "cycle"])
    finals = ordered.groupby("unit_id").tail(1)[["unit_id", *cols]].copy()
    life = train_df.groupby("unit_id")["cycle"].max().rename("engine_life")
    finals = finals.merge(life, on="unit_id", how="inner")
    rows: list[dict[str, object]] = []
    for col in cols:
        pearson = _pair_correlation(finals[col], finals["engine_life"], "pearson")
        spearman = _pair_correlation(finals[col], finals["engine_life"], "spearman")
        rows.append(
            {
                "sensor": col,
                "pearson_r": pearson["correlation"],
                "pearson_p": pearson["p_value"],
                "spearman_rho": spearman["correlation"],
                "spearman_p": spearman["p_value"],
                "n_engines": pearson["n"],
            }
        )
    return pd.DataFrame(rows)


def correlations_by_cluster(
    df: pd.DataFrame,
    cluster_col: str = "op_cluster",
    sensors: list[str] | None = None,
    method: str = "pearson",
) -> pd.DataFrame:
    """Sensor-sensor correlations computed separately within each cluster."""
    _validate_method(method)
    if cluster_col not in df.columns:
        raise ValueError(f"cluster column not in dataframe: {cluster_col}")
    parts: list[pd.DataFrame] = []
    for cluster, group in df.groupby(cluster_col, dropna=False):
        pairs = sensor_sensor_correlations(group, sensors, method)
        pairs.insert(0, "cluster", cluster)
        parts.append(pairs)
    if not parts:
        return pd.DataFrame(columns=["cluster", "sensor_a", "sensor_b"])
    return pd.concat(parts, ignore_index=True)


def _engine_slope(group: pd.DataFrame, sensor: str, min_cycles: int) -> dict[str, object]:
    data = group[["cycle", sensor]].dropna()
    base: dict[str, object] = {
        "n_cycles": int(len(data)),
        "slope": None,
        "intercept": None,
        "r_value": None,
        "p_value": None,
    }
    if len(data) < min_cycles or data["cycle"].nunique() < 2 or data[sensor].nunique() < 2:
        return base
    slope, intercept, r_value, p_value, _ = stats.linregress(
        data["cycle"].to_numpy(dtype=float), data[sensor].to_numpy(dtype=float)
    )
    return {
        **base,
        "slope": _corr_none(float(slope)),
        "intercept": _corr_none(float(intercept)),
        "r_value": _corr_none(float(r_value)),
        "p_value": _corr_none(float(p_value)),
    }


def per_engine_slopes(
    df: pd.DataFrame, sensors: list[str] | None = None, min_cycles: int = 3
) -> pd.DataFrame:
    """Per-engine linear sensor trends; engines are never pooled."""
    if "unit_id" not in df.columns or "cycle" not in df.columns:
        raise ValueError("df must contain unit_id and cycle columns")
    cols = sensors if sensors is not None else sensor_columns(df)
    rows: list[dict[str, object]] = []
    for unit_id, group in df.groupby("unit_id"):
        group = group.sort_values("cycle")
        for col in cols:
            rows.append(
                {"unit_id": unit_id, "sensor": col, **_engine_slope(group, col, min_cycles)}
            )
    return pd.DataFrame(rows)


def degradation_trends(
    df: pd.DataFrame, sensors: list[str] | None = None, min_cycles: int = 3
) -> pd.DataFrame:
    """Summarise per-engine slopes per sensor (mean/median/spread/sign mix)."""
    slopes = per_engine_slopes(df, sensors, min_cycles)
    rows: list[dict[str, object]] = []
    for sensor, group in slopes.groupby("sensor"):
        valid = group["slope"].dropna()
        rows.append(
            {
                "sensor": sensor,
                "n_engines": int(len(group)),
                "n_valid_slopes": int(len(valid)),
                "slope_mean": _corr_none(float(valid.mean())) if len(valid) else None,
                "slope_median": _corr_none(float(valid.median())) if len(valid) else None,
                "slope_std": _corr_none(float(valid.std(ddof=1))) if len(valid) > 1 else None,
                "frac_positive": float((valid > 0).mean()) if len(valid) else None,
                "frac_negative": float((valid < 0).mean()) if len(valid) else None,
            }
        )
    return pd.DataFrame(rows)


def early_late_change(
    df: pd.DataFrame,
    sensors: list[str] | None = None,
    window_frac: float = 0.2,
) -> pd.DataFrame:
    """Per-engine early-vs-late sensor means (first/last ``window_frac`` of life)."""
    if not {"unit_id", "cycle"} <= set(df.columns):
        raise ValueError("df must contain unit_id and cycle columns")
    if not 0.0 < window_frac <= 0.5:
        raise ValueError(f"window_frac must be in (0, 0.5], got {window_frac}")
    cols = sensors if sensors is not None else sensor_columns(df)
    rows: list[dict[str, object]] = []
    for unit_id, group in df.groupby("unit_id"):
        group = group.sort_values("cycle")
        cmin, cmax = float(group["cycle"].min()), float(group["cycle"].max())
        if cmax <= cmin:
            continue
        span = cmax - cmin
        early = group[group["cycle"] <= cmin + window_frac * span]
        late = group[group["cycle"] >= cmax - window_frac * span]
        for col in cols:
            early_mean = early[col].mean()
            late_mean = late[col].mean()
            change = late_mean - early_mean
            rows.append(
                {
                    "unit_id": unit_id,
                    "sensor": col,
                    "early_mean": _corr_none(float(early_mean)),
                    "late_mean": _corr_none(float(late_mean)),
                    "change": _corr_none(float(change)) if np.isfinite(change) else None,
                    "n_early": int(early[col].notna().sum()),
                    "n_late": int(late[col].notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def early_late_sensor_summary(
    df: pd.DataFrame, sensors: list[str] | None = None, window_frac: float = 0.2
) -> pd.DataFrame:
    """Per-sensor summary of per-engine early-to-late changes."""
    changes = early_late_change(df, sensors, window_frac)
    rows: list[dict[str, object]] = []
    for sensor, group in changes.groupby("sensor"):
        valid = group["change"].dropna()
        rows.append(
            {
                "sensor": sensor,
                "n_engines": int(len(group)),
                "median_change": _corr_none(float(valid.median())) if len(valid) else None,
                "mean_change": _corr_none(float(valid.mean())) if len(valid) else None,
                "frac_increased": float((valid > 0).mean()) if len(valid) else None,
                "frac_decreased": float((valid < 0).mean()) if len(valid) else None,
            }
        )
    return pd.DataFrame(rows)


def compare_train_test_trends(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sensors: list[str] | None = None,
    min_cycles: int = 3,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compare per-engine slope distributions between train and test.

    Mann-Whitney U on slopes plus Cohen's d effect size; exploratory.
    Slope differences do not establish a cause.
    """
    train_slopes = per_engine_slopes(train, sensors, min_cycles)
    test_slopes = per_engine_slopes(test, sensors, min_cycles)
    rows: list[dict[str, object]] = []
    for sensor in sorted(set(train_slopes["sensor"]) | set(test_slopes["sensor"])):
        a = train_slopes.loc[train_slopes["sensor"] == sensor, "slope"].dropna()
        b = test_slopes.loc[test_slopes["sensor"] == sensor, "slope"].dropna()
        if len(a) >= 1 and len(b) >= 1:
            mw = mann_whitney_u(a, b, alpha=alpha)
            d = cohens_d(a, b)
            stat_value, p_value = mw.statistic, mw.p_value
            effect, effect_interp = mw.effect_size, mw.effect_size_interpretation
            interpretation = mw.interpretation
        else:
            d = float("nan")
            stat_value = p_value = effect = effect_interp = None
            interpretation = "insufficient valid slopes in one or both splits"
        rows.append(
            {
                "sensor": sensor,
                "n_train_engines": int(len(a)),
                "n_test_engines": int(len(b)),
                "train_slope_median": _corr_none(float(a.median())) if len(a) else None,
                "test_slope_median": _corr_none(float(b.median())) if len(b) else None,
                "cohens_d": _corr_none(d),
                "effect_size_interpretation": interpret_cohens_d(d)
                if np.isfinite(d)
                else effect_interp,
                "mannwhitney_statistic": _corr_none(float(stat_value))
                if stat_value is not None
                else None,
                "mannwhitney_p": _corr_none(float(p_value)) if p_value is not None else None,
                "effect_size": effect,
                "interpretation": interpretation,
                "analysis_type": "exploratory",
            }
        )
    return pd.DataFrame(rows)


def condition_aware_trends(
    df: pd.DataFrame,
    cluster_col: str = "op_cluster",
    sensors: list[str] | None = None,
    min_cycles: int = 3,
) -> pd.DataFrame:
    """Per-engine slopes within each operating-condition cluster, summarised.

    Slopes are fitted per (engine, cluster) subset so cycles from other
    conditions or engines never enter a fit; summaries aggregate those
    engine-level slopes by cluster and sensor.
    """
    if cluster_col not in df.columns:
        raise ValueError(f"cluster column not in dataframe: {cluster_col}")
    if not {"unit_id", "cycle"} <= set(df.columns):
        raise ValueError("df must contain unit_id and cycle columns")
    cols = sensors if sensors is not None else sensor_columns(df)
    rows: list[dict[str, object]] = []
    for (unit_id, cluster), group in df.groupby(["unit_id", cluster_col], dropna=False):
        group = group.sort_values("cycle")
        for col in cols:
            fit = _engine_slope(group, col, min_cycles)
            if fit["slope"] is not None:
                rows.append({"unit_id": unit_id, "cluster": cluster, "sensor": col, **fit})
    slopes = pd.DataFrame(rows)
    if slopes.empty:
        return pd.DataFrame(columns=["cluster", "sensor", "n_engines"])
    summary = (
        slopes.groupby(["cluster", "sensor"])["slope"]
        .agg(
            n_engines="count",
            slope_mean="mean",
            slope_median="median",
            slope_std=lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        )
        .reset_index()
    )
    return summary


def apply_multiple_testing_correction(
    p_values: dict[str, float | None], alpha: float = 0.05, method: str = "holm"
) -> dict[str, dict[str, object]]:
    """Adjust sensor-level p-values (Holm-Bonferroni default).

    Returns per-key ``p_adj``, ``significant`` at ``alpha`` and ``method``.
    ``None`` p-values (undefined tests) stay ``None``/not significant and
    are excluded from the family size ``m``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if method not in {"holm", "bonferroni", "none"}:
        raise ValueError(f"method must be holm/bonferroni/none, got {method!r}")
    valid = {k: float(v) for k, v in p_values.items() if v is not None and np.isfinite(v)}
    m = len(valid)
    adjusted: dict[str, float] = {}
    if method == "bonferroni":
        adjusted = {k: min(1.0, m * p) for k, p in valid.items()}
    elif method == "holm":
        running = 0.0
        for rank, (key, p) in enumerate(sorted(valid.items(), key=lambda kv: kv[1])):
            running = max(running, (m - rank) * p)
            adjusted[key] = min(1.0, running)
    else:
        adjusted = dict(valid)
    return {
        key: {
            "p_value": p_values[key],
            "p_adj": adjusted.get(key),
            "significant": bool(adjusted[key] < alpha) if key in adjusted else None,
            "method": method,
            "alpha": float(alpha),
        }
        for key in p_values
    }


def normality_diagnostics(
    df: pd.DataFrame,
    sensors: list[str] | None = None,
    sample_size: int = 5000,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Normality per sensor on a reproducible subsample (seed fixed).

    Constant/all-missing sensors are reported without invoking a test.
    Uses ``statistics.check_normality``: Shapiro-Wilk up to 5000 obs.
    """
    if sample_size < 3:
        raise ValueError(f"sample_size must be >= 3, got {sample_size}")
    cols = sensors if sensors is not None else sensor_columns(df)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for col in cols:
        values = df[col].dropna()
        n = int(len(values))
        if n == 0 or values.nunique() <= 1:
            rows.append(
                {
                    "sensor": col,
                    "n": n,
                    "sample_n": n,
                    "test": "not_applicable_constant_or_empty",
                    "statistic": None,
                    "p_value": None,
                    "normal_at_alpha": None,
                }
            )
            continue
        if n > sample_size:
            sampled = values.iloc[rng.choice(n, size=sample_size, replace=False)]
        else:
            sampled = values
        check = check_normality(sampled, alpha=alpha)
        rows.append(
            {
                "sensor": col,
                "n": n,
                "sample_n": int(len(sampled)),
                "test": check["test"],
                "statistic": _corr_none(float(check["statistic"]))
                if check["statistic"] is not None
                else None,
                "p_value": _corr_none(float(check["p_value"]))
                if check["p_value"] is not None
                else None,
                "normal_at_alpha": check["passed"],
            }
        )
    return pd.DataFrame(rows)


def distribution_shift_tests(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sensors: list[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Two-sample KS tests per sensor (train vs test), Holm-corrected.

    The KS statistic D (maximum ECDF gap) is reported as the effect size.
    Exploratory: with tens of thousands of rows, trivial shifts can be
    statistically significant, so D must be read alongside the p-value.
    """
    cols = sensors if sensors is not None else sensor_columns(train)
    raw: dict[str, dict[str, object]] = {}
    for col in cols:
        a = train[col].dropna().to_numpy(dtype=float) if col in train else np.array([])
        b = test[col].dropna().to_numpy(dtype=float) if col in test else np.array([])
        if len(a) < 2 or len(b) < 2:
            raw[col] = {
                "n_train": int(len(a)),
                "n_test": int(len(b)),
                "statistic_D": None,
                "p_value": None,
            }
            continue
        result = stats.ks_2samp(a, b)
        raw[col] = {
            "n_train": int(len(a)),
            "n_test": int(len(b)),
            "statistic_D": float(result.statistic),
            "p_value": float(result.pvalue),
        }
    corrected = apply_multiple_testing_correction(
        _pvalue_map({k: v["p_value"] for k, v in raw.items()}),
        alpha=alpha,
        method="holm",
    )
    rows: list[dict[str, object]] = []
    for col in cols:
        info = raw[col]
        corr = corrected[col]
        pv_obj = info["p_value"]
        pv: float | None = float(pv_obj) if isinstance(pv_obj, (int, float)) else None
        rows.append(
            {
                "sensor": col,
                **info,
                "p_adj_holm": corr["p_adj"],
                "significant": bool(pv < alpha) if pv is not None else None,
                "significant_corrected": corr["significant"],
                "effect_size_D": info["statistic_D"],
                "interpretation": (
                    "exploratory KS shift; read D (effect size) alongside p"
                    if pv is not None
                    else "insufficient data for KS test"
                ),
                "analysis_type": "exploratory",
            }
        )
    return pd.DataFrame(rows)


def sensor_by_condition_tests(
    df: pd.DataFrame,
    cluster_col: str = "op_cluster",
    sensors: list[str] | None = None,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
    normality_sample_size: int = 5000,
) -> pd.DataFrame:
    """Per-sensor tests across operating-condition clusters, assumption-gated.

    One-way ANOVA is used only when every group passes normality
    (``check_normality`` on a deterministic subsample of at most
    ``normality_sample_size`` observations per group, seed-fixed) and
    groups pass Levene homogeneity; otherwise Kruskal-Wallis is used.
    Holm correction across sensors. Exploratory.
    """
    if cluster_col not in df.columns:
        raise ValueError(f"cluster column not in dataframe: {cluster_col}")
    cols = sensors if sensors is not None else sensor_columns(df)
    rng = np.random.default_rng(seed)
    results: list[dict[str, object]] = []
    for col in cols:
        groups: list[pd.Series] = []
        names: list[str] = []
        for cluster, group in df.groupby(cluster_col, dropna=False)[col]:
            clean = group.dropna()
            if len(clean) >= 3:
                groups.append(clean)
                names.append(str(cluster))
        if len(groups) < 2:
            results.append(
                {
                    "sensor": col,
                    "test_used": "none",
                    "statistic": None,
                    "p_value": None,
                    "effect_size": None,
                    "effect_size_interpretation": None,
                    "assumption_detail": "fewer than 2 clusters with >=3 observations",
                    "group_sizes": [int(len(g)) for g in groups],
                    "groups": names,
                }
            )
            continue

        def _normality_ok(group: pd.Series) -> bool:
            if group.nunique() <= 1:
                return False
            sample = group
            if len(group) > normality_sample_size:
                idx = rng.choice(len(group), size=normality_sample_size, replace=False)
                sample = group.iloc[np.sort(idx)]
            return check_normality(sample, alpha=alpha)["passed"] is True

        normality_ok = all(_normality_ok(g) for g in groups)
        homogeneity = check_homogeneity(groups, alpha=alpha)
        if normality_ok and homogeneity["passed"] is True:
            res = one_way_anova(groups, group_names=names, alpha=alpha)
        else:
            res = kruskal_wallis(groups, alpha=alpha)
        results.append(
            {
                "sensor": col,
                "test_used": res.test,
                "statistic": res.statistic,
                "p_value": res.p_value,
                "effect_size": res.effect_size,
                "effect_size_interpretation": res.effect_size_interpretation,
                "assumption_passed": res.assumption_passed,
                "assumption_detail": (
                    f"normality_all_groups={normality_ok}; {homogeneity['detail']}"
                ),
                "interpretation": res.interpretation,
                "group_sizes": [int(len(g)) for g in groups],
                "groups": names,
            }
        )
    corrected = apply_multiple_testing_correction(
        _pvalue_map({str(r["sensor"]): r["p_value"] for r in results}),
        alpha=alpha,
        method="holm",
    )
    for row in results:
        corr = corrected[str(row["sensor"])]
        row["p_adj_holm"] = corr["p_adj"]
        row["significant_corrected"] = corr["significant"]
        pv = row["p_value"]
        row["significant"] = bool(pv < alpha) if isinstance(pv, (int, float)) else None
        row["analysis_type"] = "exploratory"
    return pd.DataFrame(results)


def engine_life_group_tests(
    train: pd.DataFrame,
    sensors: list[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Final-cycle sensors: high- vs low-total-life engines (median split).

    Mann-Whitney U per sensor with Cohen's d and Holm correction.
    Exploratory engine-life association — not a RUL-group test.
    """
    if not {"unit_id", "cycle"} <= set(train.columns):
        raise ValueError("train_df must contain unit_id and cycle columns")
    cols = sensors if sensors is not None else sensor_columns(train)
    ordered = train.sort_values(["unit_id", "cycle"])
    finals = ordered.groupby("unit_id").tail(1)[["unit_id", *cols]].copy()
    life = train.groupby("unit_id")["cycle"].max().rename("engine_life")
    finals = finals.merge(life, on="unit_id", how="inner")
    median_life = float(finals["engine_life"].median())
    high = finals[finals["engine_life"] >= median_life]
    low = finals[finals["engine_life"] < median_life]
    results: list[dict[str, object]] = []
    for col in cols:
        res = mann_whitney_u(high[col], low[col], alpha=alpha)
        results.append(
            {
                "sensor": col,
                "n_high_life": int(high[col].notna().sum()),
                "n_low_life": int(low[col].notna().sum()),
                "high_median": _corr_none(float(high[col].median())),
                "low_median": _corr_none(float(low[col].median())),
                "test": res.test,
                "statistic": res.statistic,
                "p_value": res.p_value,
                "effect_size_cohens_d": res.effect_size,
                "effect_size_interpretation": res.effect_size_interpretation,
                "interpretation": res.interpretation,
                "analysis_type": "exploratory",
            }
        )
    corrected = apply_multiple_testing_correction(
        _pvalue_map({str(r["sensor"]): r["p_value"] for r in results}),
        alpha=alpha,
        method="holm",
    )
    for row in results:
        row["p_adj_holm"] = corrected[str(row["sensor"])]["p_adj"]
        row["significant_corrected"] = corrected[str(row["sensor"])]["significant"]
    return pd.DataFrame(results)


def engine_life_categorical_test(
    train: pd.DataFrame, sensor: str, alpha: float = 0.05
) -> dict[str, object]:
    """Chi-square: final-cycle sensor category vs engine-life category.

    Both variables are median-split at engine level (one observation per
    engine). Suitable only for this categorical association; the
    chi-square result reports the small-expected-count assumption.
    """
    if sensor not in train.columns or not {"unit_id", "cycle"} <= set(train.columns):
        raise ValueError("train must contain unit_id, cycle and the sensor column")
    ordered = train.sort_values(["unit_id", "cycle"])
    finals = ordered.groupby("unit_id").tail(1)[["unit_id", sensor]].copy()
    life = train.groupby("unit_id")["cycle"].max().rename("engine_life")
    finals = finals.merge(life, on="unit_id", how="inner").dropna()
    if finals.empty:
        return {"sensor": sensor, "error": "no complete engine-level observations"}
    finals["life_category"] = np.where(
        finals["engine_life"] >= finals["engine_life"].median(), "high_life", "low_life"
    )
    finals["sensor_category"] = np.where(
        finals[sensor] >= finals[sensor].median(), "high_sensor", "low_sensor"
    )
    contingency = pd.crosstab(finals["life_category"], finals["sensor_category"])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return {"sensor": sensor, "error": "contingency table too small after splitting"}
    res = chi_square_independence(contingency, alpha=alpha)
    return {
        "sensor": sensor,
        "contingency": contingency.to_dict(),
        "test": res.test,
        "statistic": res.statistic,
        "p_value": res.p_value,
        "significant": res.significant,
        "assumption_passed": res.assumption_passed,
        "assumption_detail": res.assumption_detail,
        "effect_size_cramers_v": res.effect_size,
        "effect_size_interpretation": res.effect_size_interpretation,
        "interpretation": res.interpretation,
        "analysis_type": "exploratory",
    }
