"""Tests for the FD002 EDA core module (synthetic FD002-shaped data)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.analytics.fd002_eda import (  # noqa: E402
    SETTINGS,
    apply_multiple_testing_correction,
    column_profile,
    compare_train_test_trends,
    condition_aware_trends,
    constant_sensor_analysis,
    correlations_by_cluster,
    data_quality_summary,
    dataset_profile,
    degradation_trends,
    descriptive_statistics,
    distribution_shift_tests,
    early_late_change,
    engine_life_categorical_test,
    engine_life_group_tests,
    normality_diagnostics,
    operating_condition_summary,
    outlier_analysis,
    per_engine_slopes,
    sensor_columns,
    sensor_correlation_matrix,
    sensor_engine_life_correlations,
    sensor_rul_correlations,
    sensor_sensor_correlations,
    strong_correlation_pairs,
)


def _fd002_frame(n_units: int = 4, cycles: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        for cycle in range(1, cycles + 1):
            row: dict[str, float] = {
                "unit_id": float(unit),
                "cycle": float(cycle),
                "setting_1": 0.0,
                "setting_2": 60.0,
                "setting_3": 100.0,
            }
            for i in range(1, 22):
                row[f"sensor_{i:02d}"] = float(rng.normal(i, 1.0))
            rows.append(row)
    return pd.DataFrame(rows)


class TestProfilingAndDescriptive:
    def test_dataset_profile_shape_and_units(self) -> None:
        df = _fd002_frame(n_units=3, cycles=5)
        profile = dataset_profile(df, "synthetic")
        assert profile["name"] == "synthetic"
        assert profile["n_rows"] == 15
        assert profile["n_columns"] == 26
        unit_stats = profile["unit_stats"]  # type: ignore[assignment]
        assert unit_stats["n_units"] == 3  # type: ignore[index]
        assert unit_stats["cycles_per_unit_max"] == 5  # type: ignore[index]

    def test_column_profile_statistics(self) -> None:
        prof = column_profile(pd.Series([1.0, 2.0, 3.0, 4.0], name="sensor_01"))
        assert prof["n_obs"] == 4
        assert prof["n_missing"] == 0
        assert prof["mean"] == pytest.approx(2.5)
        assert prof["median"] == pytest.approx(2.5)
        assert prof["min"] == 1.0
        assert prof["max"] == 4.0
        assert prof["is_constant"] is False

    def test_column_profile_constant_and_empty(self) -> None:
        const = column_profile(pd.Series([7.0, 7.0], name="sensor_01"))
        assert const["is_constant"] is True
        empty = column_profile(pd.Series([], dtype=float, name="sensor_01"))
        assert empty["mean"] is None
        assert empty["n_obs"] == 0

    def test_descriptive_statistics_table(self) -> None:
        df = _fd002_frame()
        table = descriptive_statistics(df, columns=["setting_1", "sensor_01"])
        assert list(table.index) == ["setting_1", "sensor_01"]
        assert (
            table.loc["setting_1", "is_constant"] is True or table.loc["setting_1", "n_unique"] == 1
        )
        assert table.loc["sensor_01", "n_unique"] > 1

    def test_descriptive_statistics_missing_column_raises(self) -> None:
        with pytest.raises(ValueError, match="not in dataframe"):
            descriptive_statistics(_fd002_frame(), columns=["sensor_99"])


class TestMissingAndDuplicates:
    def test_missing_and_duplicate_counts(self) -> None:
        df = _fd002_frame(n_units=2, cycles=3)
        dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        dup.loc[1, "sensor_01"] = np.nan
        dup.loc[2, "sensor_02"] = np.nan
        summary = data_quality_summary(dup)
        assert summary["missing_total"] == 2
        assert summary["missing_by_column"]["sensor_01"] == 1  # type: ignore[index]
        assert summary["n_duplicate_rows"] == 1
        # Duplicated row also duplicates its (unit_id, cycle) key.
        assert summary["n_duplicate_unit_cycle"] == 1

    def test_clean_frame_has_no_missing_or_duplicates(self) -> None:
        summary = data_quality_summary(_fd002_frame())
        assert summary["missing_total"] == 0
        assert summary["n_duplicate_rows"] == 0
        assert summary["n_duplicate_unit_cycle"] == 0


class TestConstantSensors:
    def test_classification(self) -> None:
        df = pd.DataFrame(
            {
                "sensor_01": [5.0] * 9,  # constant
                "sensor_02": [5.0] * 8 + [9.0],  # IQR == 0 -> near-constant
                "sensor_03": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],  # informative
            }
        )
        result = constant_sensor_analysis(df)
        assert result.loc["sensor_01", "classification"] == "constant"
        assert result.loc["sensor_02", "classification"] == "near-constant"
        assert result.loc["sensor_03", "classification"] == "informative"

    def test_default_sensors_use_fd002_names(self) -> None:
        df = _fd002_frame()
        assert sensor_columns(df) == [f"sensor_{i:02d}" for i in range(1, 22)]
        result = constant_sensor_analysis(df)
        assert len(result) == 21


class TestOutliers:
    def test_iqr_flag_rate(self) -> None:
        # 8 inliers around 10 plus one extreme value.
        df = pd.DataFrame({"sensor_01": [10.0] * 8 + [100.0]})
        result = outlier_analysis(df)
        assert result.loc["sensor_01", "n_outliers"] == 1
        assert result.loc["sensor_01", "outlier_rate"] == pytest.approx(1 / 9)
        assert result.loc["sensor_01", "upper_bound"] < 100.0

    def test_no_outliers_in_uniform_data(self) -> None:
        df = pd.DataFrame({"sensor_01": [1.0, 2.0, 3.0, 4.0, 5.0]})
        result = outlier_analysis(df)
        assert result.loc["sensor_01", "n_outliers"] == 0
        assert result.loc["sensor_01", "outlier_rate"] == 0.0


class TestOperatingConditions:
    def test_setting_and_joint_summaries(self) -> None:
        train = _fd002_frame(n_units=2, cycles=4)
        train.loc[:3, "setting_1"] = 1.0  # second joint combination
        result = operating_condition_summary(train, test=train.copy())
        train_summary = result["train"]  # type: ignore[assignment]
        assert train_summary["n_rows"] == 8  # type: ignore[index]
        settings = train_summary["settings"]  # type: ignore[index]
        for col in SETTINGS:
            assert col in settings
        assert settings["setting_3"]["n_unique"] == 1
        assert settings["setting_1"]["value_counts"] == {"0.0": 4, "1.0": 4}
        assert train_summary["n_joint_combinations"] == 2  # type: ignore[index]
        assert "test" in result

    def test_train_only_summary(self) -> None:
        result = operating_condition_summary(_fd002_frame())
        assert "test" not in result
        assert "train" in result


def _trend_frame(slopes: dict[int, float], cycles: int = 20) -> pd.DataFrame:
    rows = []
    for unit, slope in slopes.items():
        for cycle in range(1, cycles + 1):
            rows.append(
                {
                    "unit_id": float(unit),
                    "cycle": float(cycle),
                    "setting_1": 0.0,
                    "setting_2": 0.0,
                    "setting_3": 0.0,
                    "sensor_01": 10.0 * unit + slope * cycle,
                    "sensor_02": float(cycle),
                }
            )
    return pd.DataFrame(rows)


class TestCorrelations:
    def test_pearson_perfect_and_spearman_monotonic(self) -> None:
        x = np.arange(1.0, 11.0)
        df = pd.DataFrame({"sensor_01": x, "sensor_02": 2.0 * x, "sensor_03": x**2})
        pearson = sensor_sensor_correlations(df, method="pearson")
        p12 = pearson[(pearson.sensor_a == "sensor_01") & (pearson.sensor_b == "sensor_02")]
        assert p12.iloc[0]["correlation"] == pytest.approx(1.0)
        spearman = sensor_sensor_correlations(df, method="spearman")
        s13 = spearman[(spearman.sensor_a == "sensor_01") & (spearman.sensor_b == "sensor_03")]
        assert s13.iloc[0]["correlation"] == pytest.approx(1.0)

    def test_constant_sensor_correlation_is_none(self) -> None:
        df = pd.DataFrame({"sensor_01": [1.0, 2.0, 3.0, 4.0], "sensor_02": [7.0] * 4})
        pairs = sensor_sensor_correlations(df)
        assert pairs.iloc[0]["correlation"] is None
        matrix = sensor_correlation_matrix(df)
        assert np.isnan(matrix.loc["sensor_01", "sensor_02"])
        assert matrix.loc["sensor_01", "sensor_01"] == 1.0
        assert np.isnan(matrix.loc["sensor_02", "sensor_02"])

    def test_missing_values_pairwise_n(self) -> None:
        df = pd.DataFrame(
            {
                "sensor_01": [1.0, 2.0, 3.0, 4.0, np.nan, 6.0],
                "sensor_02": [2.0, 4.0, 6.0, 8.0, 10.0, np.nan],
            }
        )
        pairs = sensor_sensor_correlations(df)
        assert pairs.iloc[0]["n"] == 4
        assert pairs.iloc[0]["correlation"] == pytest.approx(1.0)

    def test_strong_pairs_threshold(self) -> None:
        x = np.arange(1.0, 21.0)
        df = pd.DataFrame({"sensor_01": x, "sensor_02": 3.0 * x, "sensor_03": x[::-1]})
        strong = strong_correlation_pairs(df, threshold=0.9)
        assert len(strong) == 3  # 1-2, 1-3, 2-3 all |r| = 1
        with pytest.raises(ValueError, match="threshold"):
            strong_correlation_pairs(df, threshold=1.5)

    def test_invalid_method_raises(self) -> None:
        with pytest.raises(ValueError, match="pearson"):
            sensor_sensor_correlations(_fd002_frame(), method="kendall")

    def test_sensor_rul_correlations_training_only(self) -> None:
        # sensor_01 equals genuine training RUL (max_cycle - cycle).
        rows = []
        for unit, max_cycle in [(1, 10), (2, 20)]:
            for cycle in range(1, max_cycle + 1):
                rows.append(
                    {
                        "unit_id": float(unit),
                        "cycle": float(cycle),
                        "sensor_01": float(max_cycle - cycle),
                        "sensor_02": 5.0,
                    }
                )
        result = sensor_rul_correlations(pd.DataFrame(rows))
        s1 = result[result.sensor == "sensor_01"].iloc[0]
        assert s1["pearson_r"] == pytest.approx(1.0)
        s2 = result[result.sensor == "sensor_02"].iloc[0]
        assert pd.isna(s2["pearson_r"])  # constant sensor

    def test_engine_life_correlations(self) -> None:
        # Final-cycle sensor_01 grows with total engine life.
        rows = []
        for unit in range(1, 9):
            for cycle in range(1, unit * 5 + 1):
                rows.append(
                    {
                        "unit_id": float(unit),
                        "cycle": float(cycle),
                        "sensor_01": float(unit),
                        "sensor_02": float(cycle),
                    }
                )
        result = sensor_engine_life_correlations(pd.DataFrame(rows))
        s1 = result[result.sensor == "sensor_01"].iloc[0]
        assert s1["pearson_r"] == pytest.approx(1.0)
        assert s1["n_engines"] == 8

    def test_correlations_by_cluster(self) -> None:
        rng = np.random.default_rng(0)
        rows = []
        for cluster in [0, 1]:
            x = rng.normal(size=30)
            for xi in x:
                rows.append({"sensor_01": xi, "sensor_02": 2.0 * xi, "op_cluster": cluster})
        result = correlations_by_cluster(pd.DataFrame(rows))
        assert set(result["cluster"]) == {0, 1}
        assert result["correlation"].notna().all()
        with pytest.raises(ValueError, match="cluster column"):
            correlations_by_cluster(pd.DataFrame(rows).drop(columns=["op_cluster"]))


class TestDegradationTrends:
    def test_per_engine_slopes_respect_boundaries(self) -> None:
        df = _trend_frame({1: 2.0, 2: -3.0})
        slopes = per_engine_slopes(df, sensors=["sensor_01"])
        s1 = slopes[slopes.unit_id == 1].iloc[0]
        s2 = slopes[slopes.unit_id == 2].iloc[0]
        assert s1["slope"] == pytest.approx(2.0)
        assert s2["slope"] == pytest.approx(-3.0)

    def test_slope_insufficient_cycles_is_none(self) -> None:
        df = pd.DataFrame({"unit_id": [1.0, 1.0], "cycle": [1.0, 2.0], "sensor_01": [1.0, 2.0]})
        slopes = per_engine_slopes(df, min_cycles=3)
        assert slopes.iloc[0]["slope"] is None
        assert slopes.iloc[0]["n_cycles"] == 2

    def test_degradation_trends_summary(self) -> None:
        df = _trend_frame({1: 2.0, 2: 2.0, 3: -1.0})
        trends = degradation_trends(df, sensors=["sensor_01"])
        assert trends.iloc[0]["slope_median"] == pytest.approx(2.0)
        assert trends.iloc[0]["frac_positive"] == pytest.approx(2 / 3)

    def test_early_late_change(self) -> None:
        df = _trend_frame({1: 1.0}, cycles=20)
        change = early_late_change(df, sensors=["sensor_01"])
        assert change.iloc[0]["change"] > 0
        assert change.iloc[0]["late_mean"] > change.iloc[0]["early_mean"]

    def test_train_test_trend_comparison(self) -> None:
        train = _trend_frame({i: 2.0 + 0.05 * i for i in range(1, 7)})
        test = _trend_frame({i: -2.0 + 0.05 * i for i in range(1, 7)})
        result = compare_train_test_trends(train, test, sensors=["sensor_01"])
        row = result.iloc[0]
        assert row["train_slope_median"] == pytest.approx(2.175)
        assert row["test_slope_median"] == pytest.approx(-1.825)
        assert row["mannwhitney_p"] < 0.05
        assert abs(row["cohens_d"]) > 0.8

    def test_condition_aware_trends(self) -> None:
        rows = []
        for unit in [1, 2]:
            for cycle in range(1, 21):
                rows.append(
                    {
                        "unit_id": float(unit),
                        "cycle": float(cycle),
                        "op_cluster": int(cycle % 2),
                        "sensor_01": 2.0 * cycle,
                    }
                )
        result = condition_aware_trends(pd.DataFrame(rows), sensors=["sensor_01"])
        assert set(result["cluster"]) == {0, 1}
        assert result["slope_median"].notna().all()
        with pytest.raises(ValueError, match="cluster column"):
            condition_aware_trends(pd.DataFrame(rows).drop(columns=["op_cluster"]))


class TestStatisticalTests:
    def test_multiple_testing_correction_holm(self) -> None:
        corrected = apply_multiple_testing_correction(
            {"a": 0.001, "b": 0.04, "c": 0.5}, alpha=0.05, method="holm"
        )
        assert corrected["a"]["p_adj"] == pytest.approx(0.003)
        assert corrected["a"]["significant"] is True
        assert corrected["b"]["p_adj"] == pytest.approx(0.08)  # max(0.003, 2*0.04)
        assert corrected["b"]["significant"] is False
        bonf = apply_multiple_testing_correction({"a": 0.001}, method="bonferroni")
        assert bonf["a"]["p_adj"] == pytest.approx(0.001)
        none_p = apply_multiple_testing_correction({"a": None})
        assert none_p["a"]["p_adj"] is None
        assert none_p["a"]["significant"] is None

    def test_normality_diagnostics_seeded_and_constant(self) -> None:
        rng = np.random.default_rng(7)
        df = pd.DataFrame({"sensor_01": rng.normal(0, 1, 200), "sensor_02": [3.0] * 200})
        first = normality_diagnostics(df, seed=42)
        second = normality_diagnostics(df, seed=42)
        pd.testing.assert_frame_equal(first, second)
        const = first[first.sensor == "sensor_02"].iloc[0]
        assert const["test"] == "not_applicable_constant_or_empty"
        assert pd.isna(const["p_value"])

    def test_distribution_shift_tests(self) -> None:
        rng = np.random.default_rng(3)
        train = pd.DataFrame({"sensor_01": rng.normal(0, 1, 100)})
        same = distribution_shift_tests(train, train.copy(), sensors=["sensor_01"])
        assert same.iloc[0]["statistic_D"] == pytest.approx(0.0)
        shifted = pd.DataFrame({"sensor_01": rng.normal(5, 1, 100)})
        diff = distribution_shift_tests(train, shifted, sensors=["sensor_01"])
        assert diff.iloc[0]["statistic_D"] > 0.5
        assert bool(diff.iloc[0]["significant_corrected"])
        assert "p_adj_holm" in diff.columns

    def test_engine_life_group_tests(self) -> None:
        rows = []
        for unit in range(1, 11):
            max_cycle = unit * 10
            for cycle in range(1, max_cycle + 1):
                rows.append(
                    {
                        "unit_id": float(unit),
                        "cycle": float(cycle),
                        "sensor_01": float(max_cycle),  # final value tracks life
                    }
                )
        result = engine_life_group_tests(pd.DataFrame(rows), sensors=["sensor_01"])
        assert result.iloc[0]["p_value"] < 0.05
        assert result.iloc[0]["high_median"] > result.iloc[0]["low_median"]

    def test_engine_life_categorical_test(self) -> None:
        rows = []
        for unit in range(1, 21):
            max_cycle = 50 if unit > 10 else 10
            for cycle in range(1, max_cycle + 1):
                rows.append(
                    {
                        "unit_id": float(unit),
                        "cycle": float(cycle),
                        "sensor_01": 100.0 if unit > 10 else 0.0,
                    }
                )
        result = engine_life_categorical_test(pd.DataFrame(rows), "sensor_01")
        assert result["significant"] is True
        assert result["effect_size_cramers_v"] == pytest.approx(1.0, abs=0.05)

    def test_sensor_by_condition_test_selection(self) -> None:
        from aviation_mro.analytics.fd002_eda import sensor_by_condition_tests

        rng = np.random.default_rng(11)
        rows = []
        for cluster in [0, 1, 2]:
            for _ in range(40):
                rows.append({"op_cluster": cluster, "sensor_01": rng.normal(cluster, 1.0)})
        normal_df = pd.DataFrame(rows)
        normal_result = sensor_by_condition_tests(normal_df, sensors=["sensor_01"])
        assert normal_result.iloc[0]["test_used"] == "one_way_anova"

        rows = []
        for cluster in [0, 1, 2]:
            for _ in range(60):
                rows.append({"op_cluster": cluster, "sensor_01": rng.exponential(1.0 + cluster)})
        skewed_result = sensor_by_condition_tests(pd.DataFrame(rows), sensors=["sensor_01"])
        assert skewed_result.iloc[0]["test_used"] == "kruskal_wallis"
        assert "analysis_type" in skewed_result.columns


def _write_synthetic_fd002(input_dir: Path) -> None:
    rng = np.random.default_rng(42)
    combos = [(float(i), float(i * 10), float(100 - i)) for i in range(6)]

    def frame_text(n_units: int, cycles: int) -> str:
        lines = []
        for unit in range(1, n_units + 1):
            for cycle in range(1, cycles + 1):
                s1, s2, s3 = combos[(cycle + unit) % 6]
                sensors = [
                    round(10.0 + i + 0.05 * cycle + rng.normal(0, 0.1), 6) for i in range(21)
                ]
                row = [unit, cycle, s1, s2, s3, *sensors]
                lines.append(" ".join(str(v) for v in row))
        return "\n".join(lines) + "\n"

    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "train_FD002.txt").write_text(frame_text(12, 20), encoding="utf-8")
    (input_dir / "test_FD002.txt").write_text(frame_text(10, 12), encoding="utf-8")
    (input_dir / "RUL_FD002.txt").write_text(
        "\n".join(str(10 + i) for i in range(10)) + "\n", encoding="utf-8"
    )


def _run_runner(input_dir: Path, output_dir: Path):  # noqa: ANN202
    import subprocess

    return subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_fd002_eda.py"),
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--seed",
            "42",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=600,
    )


class TestRunner:
    def test_runner_missing_input_errors(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        result = _run_runner(empty, tmp_path / "out")
        assert result.returncode != 0
        assert "Missing FD002 input" in result.stderr

    def test_runner_smoke_outputs_and_reproducibility(self, tmp_path: Path) -> None:
        import json

        input_dir = tmp_path / "input"
        _write_synthetic_fd002(input_dir)
        out1 = tmp_path / "out1"
        result = _run_runner(input_dir, out1)
        assert result.returncode == 0, result.stderr[-3000:]

        required_csvs = [
            "descriptive_statistics.csv",
            "data_quality_summary.csv",
            "sensor_correlations.csv",
            "sensor_rul_correlations.csv",
            "operating_conditions.csv",
            "degradation_trends.csv",
            "distribution_shift_tests.csv",
            "hypothesis_tests.csv",
        ]
        for name in required_csvs:
            assert (out1 / name).is_file() and (out1 / name).stat().st_size > 0, name
        assert (out1 / "EDA_FD002_REPORT.md").is_file()
        plots = sorted((out1 / "plots").glob("*.png"))
        assert len(plots) == 8
        assert all(p.stat().st_size > 1000 for p in plots)

        def _reject_constant(value: str) -> None:
            raise AssertionError(f"non-standard JSON constant: {value}")

        report = json.loads(
            (out1 / "eda_fd002_report.json").read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
        )
        assert report["schema_version"] == "fd002-eda-v1"
        assert report["seed"] == 42
        assert report["inputs"]["test_rul_labels"] == 10
        assert len(report["sensor_rul_correlations"]) == 21
        assert report["dataset_profiles"]["train"]["n_rows"] == 240

        rul_csv = pd.read_csv(out1 / "sensor_rul_correlations.csv")
        assert len(rul_csv) == 21
        desc_csv = pd.read_csv(out1 / "descriptive_statistics.csv")
        assert len(desc_csv) == 52  # 26 columns x train/test

        out2 = tmp_path / "out2"
        result2 = _run_runner(input_dir, out2)
        assert result2.returncode == 0, result2.stderr[-3000:]
        report2 = json.loads((out2 / "eda_fd002_report.json").read_text(encoding="utf-8"))
        report.pop("generated_at", None)
        report2.pop("generated_at", None)
        assert report == report2
        for name in ["descriptive_statistics.csv", "sensor_rul_correlations.csv"]:
            assert (out1 / name).read_bytes() == (out2 / name).read_bytes(), name
