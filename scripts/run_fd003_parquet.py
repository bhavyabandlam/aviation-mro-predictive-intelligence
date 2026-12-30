"""Build the FD003 causal-feature Parquet export."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aviation_mro.persistence.fd003_parquet import build_and_save  # noqa: E402


def main() -> None:
    metadata = build_and_save(
        PROJECT_ROOT / "data" / "raw" / "fd003",
        PROJECT_ROOT / "data" / "processed" / "fd003",
    )
    print(metadata)


if __name__ == "__main__":
    main()
