"""Small deterministic FD003-shaped fixtures for isolated tests."""

from __future__ import annotations

import hashlib
from pathlib import Path


def _row(unit_id: int, cycle: int, final_cycle: int) -> list[float | int]:
    sensors: list[float] = []
    for index in range(1, 22):
        if index in {1, 5, 16, 18, 19}:
            value = float(index)
        elif index == 10:
            value = 2.0 if cycle == final_cycle else 1.0
        else:
            value = float(index + unit_id * 0.03 + cycle * (index % 4 + 1) * 0.1)
        sensors.append(value)
    return [unit_id, cycle, 0.001, -0.002, 100.0, *sensors]


def write_fd003_dataset(
    root: Path,
    *,
    n_train: int = 20,
    train_cycles: int = 6,
    n_test: int = 4,
    test_cycles: int = 3,
    include_test: bool = True,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    train_rows = [
        _row(unit_id, cycle, train_cycles)
        for unit_id in range(1, n_train + 1)
        for cycle in range(1, train_cycles + 1)
    ]
    (root / "train_FD003.txt").write_text(
        "\n".join(" ".join(str(value) for value in row) for row in train_rows) + "\n",
        encoding="utf-8",
    )
    if include_test:
        test_rows = [
            _row(unit_id, cycle, test_cycles)
            for unit_id in range(1, n_test + 1)
            for cycle in range(1, test_cycles + 1)
        ]
        (root / "test_FD003.txt").write_text(
            "\n".join(" ".join(str(value) for value in row) for row in test_rows) + "\n",
            encoding="utf-8",
        )
        (root / "RUL_FD003.txt").write_text(
            "\n".join(str(5 + index) for index in range(n_test)) + "\n",
            encoding="utf-8",
        )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_checksums(root: Path) -> dict[str, str]:
    return {
        name: sha256(root / name) for name in ("train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt")
    }
