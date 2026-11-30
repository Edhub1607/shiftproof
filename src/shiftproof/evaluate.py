"""Metrics."""
from __future__ import annotations

import numpy as np


def rmse(pred, true) -> float:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def nasa_score(pred, true) -> float:
    """Asymmetric score from the C-MAPSS / PHM08 challenge (lower is better).

    Predicting failure too LATE (pred > true) is punished more than too early,
    because a late prediction means an unplanned breakdown:
        d = pred - true
        s = exp(-d / 13) - 1  if d < 0   (early)
            exp( d / 10) - 1  if d >= 0  (late)
    """
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def mean_std(values) -> str:
    v = np.asarray(values, float)
    return f"{v.mean():.1f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.1f}"
