"""Run FD002 ingestion and print a discovery report (read-only)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aviation_mro.ingestion.fd002 import (  # noqa: E402
    FD002_COLUMNS,
    ingestion_report,
    load_fd002,
)

ZIP = (
    PROJECT
    / "data"
    / "raw"
    / "extracted"
    / "6. Turbofan Engine Degradation Simulation Data Set"
    / "CMAPSSData.zip"
)


def main() -> None:
    tables = load_fd002(ZIP)
    tr, _te, rul = tables["train"], tables["test"], tables["rul"]
    print("Columns:", FD002_COLUMNS)  # noqa: T201
    print("\nFirst 5 training rows:")  # noqa: T201
    print(tr.head(5).to_string(index=False))  # noqa: T201
    rep = ingestion_report(tables)
    for k, v in rep.items():
        print(f"{k}: {v}")  # noqa: T201
    print("\nRUL first 5:", rul.head(5)["rul"].tolist())  # noqa: T201


if __name__ == "__main__":
    main()
