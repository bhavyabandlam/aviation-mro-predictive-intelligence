"""FD003 RUL targets: train-derived trajectory targets and official final-cycle targets."""

from __future__ import annotations

import pandas as pd


def add_fd003_train_rul(train: pd.DataFrame, rul_cap: int = 125) -> pd.DataFrame:
    """Add uncapped and capped training RUL; cap is a modelling choice."""
    if rul_cap <= 0:
        raise ValueError("rul_cap must be positive")
    output = train.copy()
    maximum_cycle = output.groupby("unit_id")["cycle"].transform("max")
    output["rul"] = maximum_cycle - output["cycle"]
    output["rul_capped"] = output["rul"].clip(upper=rul_cap)
    return output


def build_fd003_test_targets(test: pd.DataFrame, rul_labels: pd.DataFrame) -> pd.DataFrame:
    """Pair supplied labels with each test engine's final observed cycle only."""
    if list(rul_labels.columns) != ["rul"]:
        raise ValueError("FD003 official RUL input must have one 'rul' column")
    engines = sorted(int(value) for value in test["unit_id"].unique())
    if len(engines) != len(rul_labels):
        raise ValueError("FD003 official RUL label count must match test engine count")
    maximum_cycles = test.groupby("unit_id")["cycle"].max()
    return pd.DataFrame(
        [
            {
                "unit_id": unit_id,
                "cycle": int(maximum_cycles.loc[unit_id]),
                "rul": int(rul_labels.iloc[index]["rul"]),
            }
            for index, unit_id in enumerate(engines)
        ]
    )
