"""One-sided split conformal prediction for a lower bound on RUL.

For maintenance, the dangerous error is over-estimating the remaining life. So we
want a lower bound L(x) with  P(true RUL >= L(x)) >= 1 - alpha.

Split conformal recipe:
  1. Fit the model on training engines.
  2. On separate calibration engines, compute scores  e = prediction - truth.
  3. q = the ceil((n + 1)(1 - alpha)) / n empirical quantile of e.
  4. Lower bound for a new prediction p:  L = p - q.

Caveat (stated in the README): conformal guarantees assume calibration and test
points are exchangeable. Rows from the same engine are correlated, and a new
operating regime breaks exchangeability, which experiment 4 measures directly.
"""
from __future__ import annotations

import numpy as np


class LowerBoundConformal:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def fit(self, pred_cal, true_cal) -> "LowerBoundConformal":
        scores = np.sort(np.asarray(pred_cal, float) - np.asarray(true_cal, float))
        n = len(scores)
        k = int(np.ceil((n + 1) * (1 - self.alpha)))
        self.q_ = scores[min(k, n) - 1]
        return self

    def lower(self, pred) -> np.ndarray:
        return np.asarray(pred, float) - self.q_


def coverage(lower, true) -> float:
    return float(np.mean(np.asarray(true) >= np.asarray(lower)))
