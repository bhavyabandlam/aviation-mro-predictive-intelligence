"""FD002 RUL target generation (train derived, test official)."""

from __future__ import annotations

import pandas as pd


def add_train_rul(train: pd.DataFrame) -> pd.DataFrame:
    out = train.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    out["rul"] = max_cycle - out["cycle"]
    return out


def build_test_rul_targets(test: pd.DataFrame, rul_labels: pd.DataFrame) -> pd.DataFrame:
    """Final-cycle evaluation targets only (SRS 5.4): one row per test engine."""
    engines = sorted(test["unit_id"].unique())
    if len(rul_labels) != len(engines):
        raise ValueError("RUL label count must match test engine count")
    last_cycle = test.groupby("unit_id")["cycle"].max()
    rows = []
    for i, uid in enumerate(engines):
        rows.append(
            {
                "unit_id": uid,
                "cycle": int(last_cycle.loc[uid]),
                "rul": int(str(rul_labels.iloc[i, 0])),
            }
        )
    return pd.DataFrame(rows)


def verify_train_rul(train_rul: pd.DataFrame) -> dict:
    # final cycle rul == 0
    finals = train_rul.loc[train_rul.groupby("unit_id")["cycle"].idxmax()]
    zero_ok = bool((finals["rul"] == 0).all())
    nonneg = bool((train_rul["rul"] >= 0).all())
    # decreases as cycle increases within each engine
    dec_ok = True
    for _uid, g in train_rul.groupby("unit_id"):
        g = g.sort_values("cycle")
        if not (g["rul"].diff().dropna() <= 0).all():
            dec_ok = False
            break
    return {"final_rul_zero": zero_ok, "non_negative": nonneg, "monotonic_decrease": dec_ok}
