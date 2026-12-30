"""Run grouped-CV FD003 RUL comparisons and the one-shot official evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aviation_mro.models.fd003_rul import run_fd003_rul  # noqa: E402


def main() -> None:
    artifact, official = run_fd003_rul()
    print(
        f"Selected {artifact.selected_model_name}; scaling={artifact.selected_scaling}; "
        f"sensor_10={artifact.include_sensor_10}"
    )
    print(f"Official final-cycle metrics: {official}")


if __name__ == "__main__":
    main()
