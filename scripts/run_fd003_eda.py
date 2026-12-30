"""Generate validated FD003 CSV, JSON, and plot outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aviation_mro.analytics.fd003_eda import run_fd003_eda  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/raw/fd003")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/eda_fd003")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_fd003_eda(args.input_dir, args.output_dir, seed=args.seed)
    summary = {
        "schema_version": report["schema_version"],
        "validation_valid": report["validation"]["valid"],
        "datasets": report["datasets"],
        "assessment": report["assessment"],
    }
    sys.stdout.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(f"EDA outputs: {args.output_dir}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
