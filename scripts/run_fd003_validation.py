"""Run read-only FD003 ingestion and source-integrity validation."""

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
from aviation_mro.validation.fd003 import validate_fd003_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/raw/fd003")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=PROJECT_ROOT / "reports/eda_fd003/fd003_validation.json",
    )
    args = parser.parse_args()

    tables = load_fd003(args.input_dir)
    report = validate_fd003_dataset(tables, input_dir=args.input_dir)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    sys.stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
