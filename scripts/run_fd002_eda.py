"""Reproducible FD002 EDA runner (Phase 2, Checkpoint 3).

Loads raw NASA FD002 train/test/RUL files, reuses the existing ingestion,
RUL-target and ``aviation_mro.analytics.fd002_eda`` functions, and writes
the JSON/Markdown reports, CSV tables and PNG charts under
``reports/eda_fd002/``. No predictive model is fitted or retrained, no
upstream artifact is modified, and no test RUL labels are manufactured
(sensor-RUL analysis uses genuine training RUL only). Operating-condition
clusters are derived in memory with the existing Phase 1 condition
normalizer (train-fit, seed 42); raw sensor values are never overwritten.

Usage:
    python scripts/run_fd002_eda.py [--input-dir data/raw/fd002]
                                    [--output-dir reports/eda_fd002]
                                    [--seed 42]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aviation_mro.analytics import fd002_eda as eda  # noqa: E402
from aviation_mro.ingestion.fd002 import load_fd002  # noqa: E402
from aviation_mro.preprocessing.fd002_normalization import (  # noqa: E402
    SETTINGS,
    fit_condition_normalizer,
)

FD002_FILES = ("train_FD002.txt", "test_FD002.txt", "RUL_FD002.txt")
SELECTED_SENSORS = ["sensor_02", "sensor_04", "sensor_07", "sensor_11", "sensor_15", "sensor_21"]
TRAJECTORY_SENSORS = ["sensor_04", "sensor_07", "sensor_11", "sensor_15"]
PLOT_SAMPLE_ROWS = 5000
N_TRAJECTORY_ENGINES = 8
SCHEMA_VERSION = "fd002-eda-v1"

ASSUMPTIONS_LIMITATIONS = [
    "Primary population is raw NASA C-MAPSS FD002 sensor values; processed-Parquet "
    "condition-normalized sensors were not used for descriptive analysis.",
    "Operating-condition clusters are derived in memory (KMeans k=6 on train "
    "settings, seed 42, via the existing Phase 1 normalizer); they are an "
    "analytical grouping, not manufacturer-labelled regimes.",
    "Sensor physical units are not specified in the available NASA documentation; "
    "values are reported in recorded units.",
    "Training RUL is the derived uncapped max_cycle - cycle target. No row-level "
    "test RUL labels were manufactured; official test RUL was used only to "
    "validate engine counts.",
    "All hypothesis tests are exploratory (no pre-registered confirmatory "
    "hypotheses). Holm correction is applied within each sensor-level test family.",
    "With ~54k training rows, normality and shift tests can reject for trivial "
    "effects; effect sizes (KS D, Cohen's d, eta-squared, Cramer's V, correlations) "
    "must be read alongside p-values. Statistical significance is not practical importance.",
    "Correlations and degradation trends are associations over simulated data; "
    "they do not establish causation or airworthiness conclusions.",
    "IQR outliers are analytical flags only; no rows were deleted or altered.",
    "Synthetic MRO business data (if any) is unrelated to this NASA simulated "
    "dataset and was not used.",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return [_jsonable(v) for v in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = _jsonable(df.to_dict(orient="records"))
    return records


def _assign_clusters(
    train: pd.DataFrame, test: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Add in-memory op_cluster labels (raw sensors untouched)."""
    if len(train) < 12 or train[SETTINGS].nunique().sum() <= len(SETTINGS):
        info: dict[str, Any] = {
            "available": False,
            "reason": "insufficient rows/settings variation to form clusters",
        }
        return train, test, info
    try:
        bundle = fit_condition_normalizer(train, n_clusters=6, random_state=seed)
        kmeans = bundle["kmeans"]
        train_c = train.copy()
        test_c = test.copy()
        train_c["op_cluster"] = kmeans.predict(train[SETTINGS])
        test_c["op_cluster"] = kmeans.predict(test[SETTINGS])
    except Exception as exc:  # cluster analyses are optional; main EDA proceeds
        return train, test, {"available": False, "reason": f"cluster fitting failed: {exc}"}
    info = {
        "available": True,
        "method": "KMeans(n_clusters=6, random_state=seed) on train setting_1..3 "
        "(existing Phase 1 fd002_normalization), applied without refit",
        "centroids": [
            [round(float(v), 8) for v in row] for row in kmeans.cluster_centers_.tolist()
        ],
        "train_sizes": {
            str(int(str(k))): int(v)
            for k, v in train_c["op_cluster"].value_counts().sort_index().items()
        },
        "test_sizes": {
            str(int(str(k))): int(v)
            for k, v in test_c["op_cluster"].value_counts().sort_index().items()
        },
    }
    return train_c, test_c, info


def _save_fig(fig: plt.Figure, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path.name


def _plot_operating_conditions(
    train: pd.DataFrame, test: pd.DataFrame, plots_dir: Path, rng: np.random.Generator
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sample_idx = rng.choice(len(train), size=min(PLOT_SAMPLE_ROWS, len(train)), replace=False)
    sample = train.iloc[np.sort(sample_idx)]
    if "op_cluster" in sample.columns:
        sc = axes[0].scatter(
            sample["setting_1"],
            sample["setting_2"],
            c=sample["op_cluster"],
            cmap="tab10",
            s=6,
            alpha=0.7,
        )
        fig.colorbar(sc, ax=axes[0], label="op_cluster")
        title2 = "Rows per operating-condition cluster (train)"
        counts = train["op_cluster"].value_counts().sort_index()
        axes[1].bar([str(int(c)) for c in counts.index], counts.to_numpy())
        axes[1].set_ylabel("Rows")
    else:
        axes[0].scatter(sample["setting_1"], sample["setting_2"], s=6, alpha=0.6)
        title2 = "Joint operating-setting combinations (train, top 10)"
        combos = train.groupby(eda.SETTINGS).size().sort_values(ascending=False).head(10)
        axes[1].bar([str(i) for i in range(len(combos))], combos.to_numpy())
        axes[1].set_ylabel("Rows")
    axes[0].set_xlabel("setting_1 (recorded units)")
    axes[0].set_ylabel("setting_2 (recorded units)")
    axes[0].set_title("Train settings sample, coloured by cluster")
    axes[1].set_xlabel("cluster / combination")
    axes[1].set_title(title2)
    fig.suptitle(
        "Operating conditions occupy distinct setting-space regions\n"
        "Question: how many operating regimes are present, and how are rows distributed?"
    )
    return _save_fig(fig, plots_dir / "operating_conditions.png")


def _plot_sensor_distributions(train: pd.DataFrame, test: pd.DataFrame, plots_dir: Path) -> str:
    sensors = [s for s in SELECTED_SENSORS if s in train.columns]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, sensor in zip(axes.flat, sensors, strict=False):
        ax.hist(train[sensor].dropna(), bins=40, density=True, alpha=0.6, label="Train")
        ax.hist(test[sensor].dropna(), bins=40, density=True, alpha=0.6, label="Test")
        ax.set_title(sensor)
        ax.set_xlabel("value (recorded units)")
        ax.set_ylabel("density")
        ax.legend()
    fig.suptitle(
        "Sensor distributions, train vs test (selected sensors)\n"
        "Question: do marginal sensor distributions differ between splits?"
    )
    return _save_fig(fig, plots_dir / "sensor_distributions.png")


def _plot_correlation_heatmap(matrix: pd.DataFrame, plots_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(matrix.index, fontsize=7)
    ax.set_title(
        "Sensor-sensor Pearson correlation heatmap (train, raw pooled rows)\n"
        "Question: which sensors move together (red) or oppositely (blue)?"
    )
    fig.colorbar(im, ax=ax, label="Pearson r")
    return _save_fig(fig, plots_dir / "sensor_correlation_heatmap.png")


def _plot_sensor_rul_ranking(rul_corr: pd.DataFrame, plots_dir: Path) -> str:
    ranked = rul_corr.dropna(subset=["pearson_r"]).copy()
    ranked["abs_r"] = ranked["pearson_r"].abs()
    ranked = ranked.sort_values("abs_r", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(ranked["sensor"], ranked["pearson_r"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pearson r with training RUL (cycles)")
    ax.set_ylabel("sensor")
    ax.set_title(
        "Sensor-RUL correlation ranking (training rows)\n"
        "Question: which sensors are most associated with remaining life?"
    )
    return _save_fig(fig, plots_dir / "sensor_rul_correlation_ranking.png")


def _plot_degradation_trajectories(
    train: pd.DataFrame, plots_dir: Path, rng: np.random.Generator
) -> str:
    sensors = [s for s in TRAJECTORY_SENSORS if s in train.columns]
    units = np.sort(train["unit_id"].unique())
    sampled = np.sort(rng.choice(units, size=min(N_TRAJECTORY_ENGINES, len(units)), replace=False))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, sensor in zip(axes.flat, sensors, strict=False):
        for unit in sampled:
            part = train[train["unit_id"] == unit]
            ax.plot(
                part["cycle"], part[sensor], alpha=0.55, linewidth=0.9, label=f"unit {int(unit)}"
            )
        ax.set_title(sensor)
        ax.set_xlabel("cycle")
        ax.set_ylabel("value (recorded units)")
        ax.legend(fontsize=6, ncol=2)
    fig.suptitle(
        f"Engine degradation trajectories ({len(sampled)} sampled train engines, seed-fixed)\n"
        "Question: how do sensors evolve over engine life?"
    )
    return _save_fig(fig, plots_dir / "engine_degradation_trajectories.png")


def _plot_train_test_boxplots(train: pd.DataFrame, test: pd.DataFrame, plots_dir: Path) -> str:
    sensors = [s for s in SELECTED_SENSORS if s in train.columns]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, sensor in zip(axes.flat, sensors, strict=False):
        ax.boxplot(
            [train[sensor].dropna().to_numpy(), test[sensor].dropna().to_numpy()],
            tick_labels=["Train", "Test"],
        )
        ax.set_title(sensor)
        ax.set_ylabel("value (recorded units)")
    fig.suptitle(
        "Train vs test sensor boxplots (selected sensors)\n"
        "Question: do location/spread differ between splits (see KS D for tested shift)?"
    )
    return _save_fig(fig, plots_dir / "train_test_sensor_boxplots.png")


def _plot_outlier_rates(outliers: pd.DataFrame, plots_dir: Path) -> str:
    ranked = outliers.dropna(subset=["outlier_rate"]).sort_values("outlier_rate", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(ranked["sensor"], ranked["outlier_rate"] * 100)
    ax.set_xlabel("IQR outlier rate (% of observations)")
    ax.set_ylabel("sensor")
    ax.set_title(
        "IQR outlier rates by sensor (train, raw values)\n"
        "Question: which sensors produce the most extreme-value flags?"
    )
    return _save_fig(fig, plots_dir / "outlier_rates.png")


def _plot_distribution_shift(shift: pd.DataFrame, plots_dir: Path) -> str:
    ranked = shift.dropna(subset=["statistic_D"]).sort_values("statistic_D", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["tab:orange" if bool(v) else "tab:blue" for v in ranked["significant_corrected"]]
    ax.barh(ranked["sensor"], ranked["statistic_D"], color=colors)
    ax.set_xlabel("KS statistic D (max ECDF gap; effect size)")
    ax.set_ylabel("sensor")
    ax.set_title(
        "Train-vs-test distribution shift (KS D, Holm-significant in orange)\n"
        "Question: for which sensors do train/test distributions practically differ?"
    )
    return _save_fig(fig, plots_dir / "distribution_shift.png")


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _findings(results: dict[str, Any]) -> list[str]:
    findings: list[str] = []
    rul = pd.DataFrame(results["sensor_rul_correlations"])
    if not rul.empty and rul["pearson_r"].notna().any():
        top = rul.loc[int(str(rul["pearson_r"].abs().idxmax()))]
        findings.append(
            f"Strongest sensor-RUL association (pooled training rows): {top['sensor']} "
            f"with Pearson r={_fmt(top['pearson_r'])}, Spearman rho={_fmt(top['spearman_rho'])} "
            f"(n={_fmt(top['pearson_n'])}); association only, not causation."
        )
    pairs = pd.DataFrame(results["sensor_correlations_pearson_strong"])
    if not pairs.empty:
        top_pair = pairs.iloc[0]
        findings.append(
            f"Strongest sensor-sensor pair: {top_pair['sensor_a']} / {top_pair['sensor_b']} "
            f"with Pearson r={_fmt(top_pair['correlation'])} (n={_fmt(top_pair['n'])})."
        )
    shift = pd.DataFrame(results["distribution_shift_tests"])
    if not shift.empty:
        sig = int((shift["significant_corrected"] == True).sum())  # noqa: E712
        ranked = shift.dropna(subset=["statistic_D"])
        if not ranked.empty:
            top_shift = ranked.loc[int(str(ranked["statistic_D"].idxmax()))]
            findings.append(
                f"{sig} of {len(shift)} sensors show Holm-significant train/test KS shift; "
                f"largest effect is {top_shift['sensor']} with D={_fmt(top_shift['statistic_D'])} "
                f"(judge practical importance by D, not the p-value alone)."
            )
    outliers = pd.DataFrame(results["outliers_train"])
    if not outliers.empty and outliers["outlier_rate"].notna().any():
        top_out = outliers.loc[int(str(outliers["outlier_rate"].idxmax()))]
        findings.append(
            f"Highest IQR outlier rate (train): {top_out['sensor']} at "
            f"{_fmt(float(str(top_out['outlier_rate'])) * 100)}% of observations flagged "
            f"(flags only; no rows removed)."
        )
    const = pd.DataFrame(results["constant_sensors_train"])
    if not const.empty:
        n_const = int((const["classification"] == "constant").sum())
        n_near = int((const["classification"] == "near-constant").sum())
        findings.append(
            f"Constant sensors in raw train data: {n_const}; near-constant (IQR=0): {n_near} "
            f"of {len(const)} sensors."
        )
    trends = pd.DataFrame(results["degradation_trends"])
    if not trends.empty and trends["slope_median"].notna().any():
        ranked = trends.dropna(subset=["slope_median"])
        top_trend = ranked.loc[int(str(ranked["slope_median"].abs().idxmax()))]
        findings.append(
            f"Largest median per-engine trend: {top_trend['sensor']} with median slope "
            f"{_fmt(top_trend['slope_median'])} recorded-units/cycle across "
            f"{_fmt(top_trend['n_valid_slopes'])} engines (descriptive trend, not proof of cause)."
        )
    return findings


def build_markdown(results: dict[str, Any]) -> str:
    inputs = results["inputs"]
    train_p = results["dataset_profiles"]["train"]
    test_p = results["dataset_profiles"]["test"]
    findings = results["findings"]
    lines: list[str] = [
        "# FD002 Exploratory Data Analysis Report",
        "",
        f"Generated: {results['generated_at']} | Schema: "
        f"`{results['schema_version']}` | Seed: {results['seed']}",
        "",
        "## 1. Executive summary",
        "",
        "Exploratory (not confirmatory) analysis of raw NASA C-MAPSS FD002 data. "
        "All hypothesis tests are exploratory, Holm-corrected within each sensor-level "
        "family, and reported with effect sizes. Correlations and trends are "
        "associations in simulated data — not causal relationships and not "
        "airworthiness conclusions.",
        "",
        *[f"- {f}" for f in findings],
        "",
        "## 2. Dataset overview",
        "",
        f"- Train: {train_p['n_rows']} rows x {train_p['n_columns']} columns, "
        f"{train_p['unit_stats']['n_units']} engines.",
        f"- Test: {test_p['n_rows']} rows x {test_p['n_columns']} columns, "
        f"{test_p['unit_stats']['n_units']} engines.",
        f"- Official test RUL labels: {inputs['test_rul_labels']} (used for count validation only; "
        "no row-level test RUL was manufactured).",
        "- Primary population: **raw** NASA simulated sensor values. Processed-Parquet "
        "**condition-normalized** sensors were not used for descriptive analysis; "
        "operating-condition clusters are derived in memory for grouping only. "
        "Synthetic MRO business data is unrelated and was not used.",
        "- Sensor physical units are unspecified in the available NASA documentation; "
        "values are in recorded units.",
        "",
        "## 3. Data-quality findings",
        "",
        f"- Train missing cells: {results['data_quality']['train']['missing_total']}; "
        f"duplicate rows: {results['data_quality']['train']['n_duplicate_rows']}; "
        "duplicate (unit_id, cycle): "
        f"{results['data_quality']['train'].get('n_duplicate_unit_cycle')}.",
        f"- Test missing cells: {results['data_quality']['test']['missing_total']}; "
        f"duplicate rows: {results['data_quality']['test']['n_duplicate_rows']}; "
        "duplicate (unit_id, cycle): "
        f"{results['data_quality']['test'].get('n_duplicate_unit_cycle')}.",
        "- Constant / near-constant sensor classification is in `constant_sensors_train` "
        "(JSON) and the report tables; IQR outlier flag rates are in `outliers_train` "
        "(flags only — nothing deleted). See the outlier and shift charts below.",
        "",
        "## 4. Operating-condition analysis",
        "",
        f"- Cluster grouping available: {results['operating_condition_clusters']['available']}.",
    ]
    clusters = results["operating_condition_clusters"]
    if clusters.get("available"):
        lines.append(f"- Method: {clusters['method']}")
        lines.append(f"- Train cluster sizes: {clusters['train_sizes']}")
        lines.append(f"- Test cluster sizes: {clusters['test_sizes']}")
        lines.append(
            "- Per-setting distributions and joint combinations: `operating_conditions.csv`."
        )
    else:
        lines.append(f"- Clusters unavailable: {clusters.get('reason')}")
    lines += [
        "",
        "## 5. Sensor statistics",
        "",
        "Per-column descriptive statistics (count, missing, unique, min/max, mean, std, "
        "median, quartiles, IQR, skew, kurtosis) for train and test are in "
        "`descriptive_statistics.csv` (`split` column). Key extremes are reflected in "
        "the findings above and the distribution charts.",
        "",
        "## 6. Correlation findings",
        "",
        "Sensor-sensor Pearson/Spearman pairs are in `sensor_correlations.csv` (with "
        "`method` column; strong pairs are also in the JSON report). Sensor-RUL "
        "correlations use genuine training RUL only (`sensor_rul_correlations.csv`); "
        "pooled rows mix within-engine and between-engine variation. Sensor-engine-life "
        "correlations (final-cycle vs total life, one row per engine) are in the JSON report.",
        "",
        "## 7. Engine degradation analysis",
        "",
        "Per-engine slopes (engines never pooled) are summarised in `degradation_trends.csv`; "
        "early-vs-late-life changes and train-vs-test slope comparisons are in the JSON "
        "report and `early_late_summary.csv` / `trend_comparison.csv`. Trajectory chart "
        "uses a deterministic seed-fixed sample of engines.",
        "",
        "## 8. Train/test distribution comparison",
        "",
        "KS tests per sensor are in `distribution_shift_tests.csv` with Holm-adjusted "
        "p-values and D effect sizes. Judge practical shift by D: with ~54k/34k rows, "
        "p-values alone overstate importance.",
        "",
        "## 9. Hypothesis-test results",
        "",
        "- Normality diagnostics (seeded subsample): `normality_diagnostics.csv`.",
        "- Sensor-by-operating-condition tests: one-way ANOVA only when normality and "
        "Levene homogeneity pass for all groups, otherwise Kruskal-Wallis "
        "(`hypothesis_tests.csv`).",
        "- Engine-life group Mann-Whitney tests and the categorical chi-square test "
        "are in `hypothesis_tests.csv` / the JSON report. All are exploratory.",
        "",
        "## 10. Statistical assumptions and limitations",
        "",
        *[f"- {item}" for item in results["assumptions_limitations"]],
        "",
        "## 11. Key findings (numerical evidence)",
        "",
        *[f"{i}. {f}" for i, f in enumerate(findings, 1)],
        "",
        "## 12. Charts",
        "",
        *[f"- `plots/{name}`" for name in results["plots"]],
        "",
        "## 13. Reproduction instructions",
        "",
        "```bash",
        "python scripts/run_fd002_eda.py --input-dir data/raw/fd002 "
        "--output-dir reports/eda_fd002 --seed 42",
        "```",
        "",
        "Analytical outputs are deterministic for a fixed seed and inputs; only the "
        "`generated_at` timestamp varies between runs. Input SHA-256 checksums are in "
        "the JSON report (`inputs`).",
        "",
    ]
    return "\n".join(lines)


def run_fd002_eda(input_dir: Path, output_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Run the full FD002 EDA and write all artifacts. Returns the JSON report."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    missing = [name for name in FD002_FILES if not (input_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing FD002 input file(s) {missing} in {input_dir}. "
            "Provision the NASA FD002 files (train_FD002.txt, test_FD002.txt, "
            "RUL_FD002.txt) there, or pass --input-dir pointing at them."
        )
    tables = load_fd002(input_dir)
    train, test, rul_labels = tables["train"], tables["test"], tables["rul"]
    train_c, test_c, cluster_info = _assign_clusters(train, test, seed)
    rng = np.random.default_rng(seed)

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    descriptive_train = eda.descriptive_statistics(train)
    descriptive_test = eda.descriptive_statistics(test)
    quality_train = eda.data_quality_summary(train)
    quality_test = eda.data_quality_summary(test)
    const_train = eda.constant_sensor_analysis(train)
    const_test = eda.constant_sensor_analysis(test)
    outliers_train = eda.outlier_analysis(train)
    operating = eda.operating_condition_summary(train, test)
    # Joint setting combinations are near-unique on continuous FD002 settings;
    # keep full counts via n_joint_combinations but truncate listings to top 20.
    for block in operating.values():
        combos = block.pop("joint_combinations", [])  # type: ignore[attr-defined]
        block["joint_combinations_top20"] = combos[:20]  # type: ignore[index]
        block["joint_combinations_truncated"] = len(combos) > 20  # type: ignore[index]
    pearson_pairs = eda.sensor_sensor_correlations(train, method="pearson")
    spearman_pairs = eda.sensor_sensor_correlations(train, method="spearman")
    pearson_pairs.insert(0, "method", "pearson")
    spearman_pairs.insert(0, "method", "spearman")
    all_pairs = pd.concat([pearson_pairs, spearman_pairs], ignore_index=True)
    pearson_matrix = eda.sensor_correlation_matrix(train, method="pearson")
    strong_pairs = eda.strong_correlation_pairs(train, threshold=0.7, method="pearson")
    rul_corr = eda.sensor_rul_correlations(train)
    life_corr = eda.sensor_engine_life_correlations(train)
    trends = eda.degradation_trends(train)
    early_late = eda.early_late_sensor_summary(train)
    trend_comparison = eda.compare_train_test_trends(train, test)
    shift = eda.distribution_shift_tests(train, test)
    normality = eda.normality_diagnostics(train, seed=seed)
    if cluster_info.get("available"):
        by_condition = eda.sensor_by_condition_tests(train_c, cluster_col="op_cluster")
        by_condition.insert(0, "test_family", "sensor_by_operating_condition")
    else:
        by_condition = pd.DataFrame()
    life_groups = eda.engine_life_group_tests(train)
    life_groups.insert(0, "test_family", "engine_life_groups")
    hypothesis = (
        pd.concat([by_condition, life_groups], ignore_index=True, sort=False)
        if not by_condition.empty
        else life_groups
    )

    plot_names = [
        _plot_operating_conditions(train_c, test_c, plots_dir, rng),
        _plot_sensor_distributions(train, test, plots_dir),
        _plot_correlation_heatmap(pearson_matrix, plots_dir),
        _plot_sensor_rul_ranking(rul_corr, plots_dir),
        _plot_degradation_trajectories(train, plots_dir, rng),
        _plot_train_test_boxplots(train, test, plots_dir),
        _plot_outlier_rates(outliers_train.reset_index(), plots_dir),
        _plot_distribution_shift(shift, plots_dir),
    ]

    descriptive_all = pd.concat(
        [
            descriptive_train.reset_index().assign(split="train"),
            descriptive_test.reset_index().assign(split="test"),
        ],
        ignore_index=True,
    )
    quality_rows = []
    for split, df, quality in [
        ("train", train, quality_train),
        ("test", test, quality_test),
    ]:
        missing_map: dict[str, Any] = quality["missing_by_column"]  # type: ignore[assignment]
        for col in df.columns:
            quality_rows.append(
                {
                    "split": split,
                    "column": col,
                    "n_missing": int(missing_map[col]),
                    "missing_rate": float(missing_map[col] / len(df)),
                    "n_duplicate_rows": int(str(quality["n_duplicate_rows"])),
                    "n_duplicate_unit_cycle": quality.get("n_duplicate_unit_cycle"),
                }
            )
    operating_rows: list[dict[str, Any]] = []
    for split_key in ("train", "test"):
        block_any: dict[str, Any] = cast(dict[str, Any], operating[split_key])
        for setting, stats_block in block_any["settings"].items():
            operating_rows.append(
                {
                    "split": split_key,
                    "level": "setting",
                    "name": setting,
                    "n_unique": stats_block["n_unique"],
                    "min": stats_block["min"],
                    "max": stats_block["max"],
                    "mean": stats_block["mean"],
                    "std": stats_block["std"],
                    "median": stats_block["median"],
                    "count": None,
                }
            )
        combos = block_any.get("joint_combinations_top20", [])
        truncated = bool(block_any.get("joint_combinations_truncated", False))
        for combo in combos:
            operating_rows.append(
                {
                    "split": split_key,
                    "level": "joint_combination_top20" if truncated else "joint_combination",
                    "name": "/".join(_fmt(combo[c]) for c in eda.SETTINGS),
                    **{c: combo[c] for c in eda.SETTINGS},
                    "count": combo["count"],
                    "n_unique": None,
                    "min": None,
                    "max": None,
                    "mean": None,
                    "std": None,
                    "median": None,
                }
            )

    results: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": int(seed),
        "inputs": {
            "train_FD002.txt": {
                "sha256": sha256_file(input_dir / "train_FD002.txt"),
                "rows": int(len(train)),
            },
            "test_FD002.txt": {
                "sha256": sha256_file(input_dir / "test_FD002.txt"),
                "rows": int(len(test)),
            },
            "RUL_FD002.txt": {
                "sha256": sha256_file(input_dir / "RUL_FD002.txt"),
                "rows": int(len(rul_labels)),
            },
            "test_rul_labels": int(len(rul_labels)),
        },
        "sampling": {
            "seed": int(seed),
            "normality_sample_size": 5000,
            "plot_sample_rows": PLOT_SAMPLE_ROWS,
            "trajectory_engines": N_TRAJECTORY_ENGINES,
        },
        "dataset_profiles": {
            "train": eda.dataset_profile(train, "train_FD002_raw"),
            "test": eda.dataset_profile(test, "test_FD002_raw"),
        },
        "data_quality": {"train": quality_train, "test": quality_test},
        "constant_sensors_train": _records(const_train.reset_index()),
        "constant_sensors_test": _records(const_test.reset_index()),
        "outliers_train": _records(outliers_train.reset_index()),
        "outliers_test": _records(eda.outlier_analysis(test).reset_index()),
        "operating_conditions": operating,
        "operating_condition_clusters": cluster_info,
        "sensor_correlations_pearson_strong": _records(strong_pairs),
        "sensor_correlation_matrix_pearson": {
            "sensors": list(pearson_matrix.columns),
            "values": _jsonable(pearson_matrix.to_numpy(dtype=float).tolist()),
        },
        "sensor_rul_correlations": _records(rul_corr),
        "sensor_engine_life_correlations": _records(life_corr),
        "degradation_trends": _records(trends),
        "early_late_summary": _records(early_late),
        "train_test_trend_comparison": _records(trend_comparison),
        "distribution_shift_tests": _records(shift),
        "normality_diagnostics": _records(normality),
        "hypothesis_tests": _records(hypothesis),
        "assumptions_limitations": ASSUMPTIONS_LIMITATIONS,
        "analysis_type": "exploratory",
        "causation_note": (
            "Correlations/trends are associations in simulated data, not causal effects."
        ),
        "plots": sorted(plot_names),
    }
    results["findings"] = _findings(results)
    results = _jsonable(results)

    output_dir.mkdir(parents=True, exist_ok=True)
    descriptive_all.to_csv(output_dir / "descriptive_statistics.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(output_dir / "data_quality_summary.csv", index=False)
    all_pairs.to_csv(output_dir / "sensor_correlations.csv", index=False)
    rul_corr.to_csv(output_dir / "sensor_rul_correlations.csv", index=False)
    pd.DataFrame(operating_rows).to_csv(output_dir / "operating_conditions.csv", index=False)
    trends.to_csv(output_dir / "degradation_trends.csv", index=False)
    early_late.to_csv(output_dir / "early_late_summary.csv", index=False)
    trend_comparison.to_csv(output_dir / "trend_comparison.csv", index=False)
    shift.to_csv(output_dir / "distribution_shift_tests.csv", index=False)
    hypothesis.to_csv(output_dir / "hypothesis_tests.csv", index=False)
    normality.to_csv(output_dir / "normality_diagnostics.csv", index=False)
    outliers_train.reset_index().to_csv(output_dir / "outlier_rates.csv", index=False)

    with open(output_dir / "eda_fd002_report.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    (output_dir / "EDA_FD002_REPORT.md").write_text(build_markdown(results), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible FD002 EDA (Phase 2).")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data" / "raw" / "fd002")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "eda_fd002")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        results = run_fd002_eda(args.input_dir, args.output_dir, seed=args.seed)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    print(f"Wrote FD002 EDA report to {args.output_dir}")  # noqa: T201
    print(f"Findings: {len(results['findings'])}; plots: {len(results['plots'])}")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
