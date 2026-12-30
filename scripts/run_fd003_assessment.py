"""Run empirical FD003 setting, sensor, shift, and train-only trend assessments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aviation_mro.ingestion.fd003 import load_fd003  # noqa: E402
from aviation_mro.preprocessing.fd003_assessment import assess_fd003  # noqa: E402
from aviation_mro.validation.fd003 import validate_fd003_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/raw/fd003")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/eda_fd003")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tables = load_fd003(args.input_dir)
    validation = validate_fd003_dataset(tables, input_dir=args.input_dir)
    if not validation["valid"]:
        raise ValueError(f"FD003 validation failed: {validation['issues']}")
    result = assess_fd003(tables["train"], tables["test"], seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exports = {
        "fd003_settings_assessment.csv": result.settings,
        "fd003_sensor_characteristics.csv": result.sensors,
        "fd003_distribution_shift.csv": result.distribution_shift,
        "fd003_degradation_trends.csv": result.degradation_trends,
        "fd003_engine_slopes.csv": result.engine_slopes,
        "fd003_exploratory_groups.csv": result.engine_groups,
        "fd003_group_sensor_slopes.csv": result.group_sensor_summary,
    }
    for filename, frame in exports.items():
        frame.to_csv(args.output_dir / filename, index=False)
    report = {"validation": validation, "assessment": result.summary, "seed": args.seed}
    report_path = args.output_dir / "fd003_assessment.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result.summary, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(f"Assessment outputs: {args.output_dir}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
