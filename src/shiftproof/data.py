"""Loading NASA C-MAPSS data and building remaining-useful-life (RUL) labels.

C-MAPSS files are space-separated with no header and 26 columns:
    unit, cycle, 3 operational settings, 21 sensor readings.

Training engines run until failure, so the RUL of every row is known.
Test engines stop early; the true RUL at their last cycle is in RUL_FDxxx.txt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SETTINGS = ["os1", "os2", "os3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS

# Sensors that take only 1-2 distinct values inside an operating condition in at
# least one subset, so they cannot track gradual degradation. Same choice as most
# C-MAPSS papers. Checked in notebooks/01_eda.py.
UNINFORMATIVE_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
USEFUL_SENSORS = [s for s in SENSORS if s not in UNINFORMATIVE_SENSORS]

# Standard choice in the C-MAPSS literature: early in life the engine is healthy,
# so the true RUL is not observable from sensors. We cap the label at 125 cycles
# ("piecewise-linear" target).
RUL_CAP = 125

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df


def add_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Add RUL labels to run-to-failure data.

    rul_true: cycles left until failure (last cycle of each unit has rul_true = 0).
    rul:      rul_true capped at `cap` (the training/evaluation target).
    """
    out = df.copy()
    last_cycle = out.groupby("unit")["cycle"].transform("max")
    out["rul_true"] = last_cycle - out["cycle"]
    out["rul"] = out["rul_true"].clip(upper=cap) if cap is not None else out["rul_true"]
    return out


def load_subset(subset: str = "FD001", data_dir: Path | str = DEFAULT_DATA_DIR):
    """Return (train, test) DataFrames for one C-MAPSS subset.

    train has rul / rul_true for every row.
    test has rul / rul_true only meaningful at each unit's last row: we compute them
    from RUL_FDxxx.txt (true RUL at the last observed cycle) so every test row gets
    a label too (rul_true = final_rul + cycles remaining in the observed sequence).
    """
    data_dir = Path(data_dir)
    subset = subset.upper()
    train = add_rul(_read(data_dir / f"train_{subset}.txt"))

    test = _read(data_dir / f"test_{subset}.txt")
    final_rul = pd.read_csv(data_dir / f"RUL_{subset}.txt", header=None).iloc[:, 0].to_numpy()
    n_units = test["unit"].nunique()
    if len(final_rul) != n_units:
        raise ValueError(f"RUL file has {len(final_rul)} rows but test has {n_units} units")
    final_by_unit = dict(zip(sorted(test["unit"].unique()), final_rul))
    last_cycle = test.groupby("unit")["cycle"].transform("max")
    test["rul_true"] = test["unit"].map(final_by_unit) + (last_cycle - test["cycle"])
    test["rul"] = test["rul_true"].clip(upper=RUL_CAP)
    return train, test


def last_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The last observed cycle of each unit (what the official test score uses)."""
    return df.loc[df.groupby("unit")["cycle"].idxmax()].reset_index(drop=True)


def split_units(df: pd.DataFrame, frac: float, seed: int):
    """Split by engine (never by row), so no engine appears on both sides."""
    units = np.array(sorted(df["unit"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n_first = int(round(frac * len(units)))
    first = set(units[:n_first])
    mask = df["unit"].isin(first)
    return df[mask].copy(), df[~mask].copy()


if __name__ == "__main__":
    for s in ["FD001", "FD002", "FD003", "FD004"]:
        tr, te = load_subset(s)
        print(f"{s}: train {tr.shape} ({tr.unit.nunique()} engines), "
              f"test {te.shape} ({te.unit.nunique()} engines)")
