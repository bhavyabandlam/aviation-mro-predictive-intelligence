"""FD003 RUL target tests."""

from __future__ import annotations

import pandas as pd
import pytest

from aviation_mro.targets.fd003_rul import add_fd003_train_rul, build_fd003_test_targets


def test_train_rul_is_capped_at_125_without_mutating_input() -> None:
    source = pd.DataFrame({"unit_id": [1, 1, 1], "cycle": [1, 100, 200]})
    result = add_fd003_train_rul(source)
    assert result["rul"].tolist() == [199, 100, 0]
    assert result["rul_capped"].tolist() == [125, 100, 0]
    assert "rul" not in source.columns


def test_official_targets_are_final_cycle_only_and_aligned() -> None:
    test = pd.DataFrame({"unit_id": [2, 2, 1, 1], "cycle": [1, 4, 1, 3]})
    labels = pd.DataFrame({"rul": [7, 11]})
    targets = build_fd003_test_targets(test, labels)
    assert targets.to_dict(orient="records") == [
        {"unit_id": 1, "cycle": 3, "rul": 7},
        {"unit_id": 2, "cycle": 4, "rul": 11},
    ]


def test_official_label_count_must_match() -> None:
    test = pd.DataFrame({"unit_id": [1], "cycle": [1]})
    with pytest.raises(ValueError, match="label count"):
        build_fd003_test_targets(test, pd.DataFrame({"rul": [1, 2]}))
