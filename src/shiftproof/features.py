"""Feature pipelines.

raw_features       what a "standard" model sees: current sensors + settings.
residual_features  the causal pipeline: remove the condition effect with a
                   HealthyBaseline, then summarise each engine's recent history with
                   time-aware moving averages at two time scales plus the current value.

Why two time scales? The short average tracks the current health level; the
difference between short and long averages tracks the trend (how fast it is
degrading). The scales (3 and 20 cycles) were chosen on a validation split of
training engines only (see experiments/exp0_feature_design.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .conditions import HealthyBaseline
from .data import SETTINGS, USEFUL_SENSORS

HALFLIVES = (3.0, 20.0)


def raw_features(df: pd.DataFrame, sensors=USEFUL_SENSORS, settings=SETTINGS) -> np.ndarray:
    return df[list(sensors) + list(settings)].to_numpy(dtype=float)


def time_ewm(values: np.ndarray, units: np.ndarray, cycles: np.ndarray,
             halflife: float) -> np.ndarray:
    """Exponentially weighted moving average per engine, aware of time gaps.

    For consecutive observations dt cycles apart:
        avg = a * x + (1 - a) * avg_previous,   a = 1 - 0.5 ** (dt / halflife)
    So a reading's weight halves every `halflife` cycles, whether readings arrive
    every cycle or only every 6th cycle. This matters when an engine is observed
    only in one operating condition (sparser readings).
    Only past and current rows are used (no look-ahead).
    """
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    order = np.lexsort((cycles, units))  # sort by unit, then cycle
    u_sorted, c_sorted = units[order], cycles[order]
    state = None
    for k, i in enumerate(order):
        if k == 0 or u_sorted[k] != u_sorted[k - 1]:
            state = values[i].copy()
        else:
            dt = c_sorted[k] - c_sorted[k - 1]
            a = 1.0 - 0.5 ** (dt / halflife)
            state = a * values[i] + (1.0 - a) * state
        out[i] = state
    return out


def history_features(per_row: np.ndarray, df: pd.DataFrame,
                     halflives=HALFLIVES) -> np.ndarray:
    units = df["unit"].to_numpy()
    cycles = df["cycle"].to_numpy()
    parts = [time_ewm(per_row, units, cycles, hl) for hl in halflives]
    return np.hstack(parts + [per_row])


def residual_features(df: pd.DataFrame, baseline: HealthyBaseline,
                      halflives=HALFLIVES) -> np.ndarray:
    return history_features(baseline.residuals(df), df, halflives)


def residual_feature_names(sensors=USEFUL_SENSORS, halflives=HALFLIVES):
    names = []
    for hl in halflives:
        names += [f"{s}_ewm{int(hl)}" for s in sensors]
    names += [f"{s}_now" for s in sensors]
    return names
