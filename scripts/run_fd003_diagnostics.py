"""Generate read-only post-hoc FD003 Phase 3 diagnostics."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aviation_mro.analytics.fd003_diagnostics import run_fd003_diagnostics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "fd003_diagnostics",
    )
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "fd003",
    )
    args = parser.parse_args()
    report = run_fd003_diagnostics(
        reports_dir=args.reports_dir,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        processed_dir=args.processed_dir,
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("FD003 diagnostics written to %s", args.output_dir)
    logging.info(
        "Anomaly validation candidates: %s",
        report["anomaly"]["validation_candidates_with_engine_age"],
    )
    logging.info(
        "RUL CV engines summarized: %s",
        report["rul_cv"]["cv_engines"],
    )


if __name__ == "__main__":
    main()
