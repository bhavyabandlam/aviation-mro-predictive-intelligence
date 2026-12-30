"""Run the FD003 train-only early-life IsolationForest baseline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aviation_mro.models.fd003_anomaly import run_fd003_anomaly  # noqa: E402


def main() -> None:
    artifact = run_fd003_anomaly()
    print(
        f"IsolationForest threshold={artifact.threshold:.6f}; "
        f"early training rows={artifact.n_early_training_rows}; "
        f"validation rows={artifact.n_validation_rows}"
    )


if __name__ == "__main__":
    main()
