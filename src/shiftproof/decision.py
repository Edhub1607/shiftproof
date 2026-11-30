"""From predictions to maintenance decisions.

Each engine is monitored cycle by cycle. A policy decides at each cycle whether to
order maintenance. Maintenance takes `lead_time` cycles to happen.

Cost of one engine (all costs in the same arbitrary unit):
  * maintenance ordered at a cycle where true RUL >= lead_time:
        planned_cost + waste_cost_per_cycle * (true RUL - lead_time)
    (planned stop, but we threw away some useful life)
  * otherwise (never ordered in time, or ordered too late): failure_cost
    (unplanned breakdown)

Policies compared
  fixed_age   order at a fixed age (classic preventive maintenance)
  point       order when the predicted RUL <= threshold
  lower_bound order when the conformal lower bound <= threshold
  oracle      perfect knowledge: order at the last observed cycle with true RUL >= lead_time
Thresholds are tuned on validation engines, never on the test engines.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Costs:
    planned: float = 10.0
    failure: float = 100.0
    waste_per_cycle: float = 0.2
    lead_time: int = 10


def engine_cost(trigger: np.ndarray, rul_true: np.ndarray, costs: Costs) -> tuple[float, bool]:
    """Cost for one engine. Arrays are ordered by cycle. Returns (cost, failed)."""
    hits = np.flatnonzero(trigger)
    if len(hits) == 0:
        return costs.failure, True
    r = rul_true[hits[0]]
    if r < costs.lead_time:
        return costs.failure, True
    return costs.planned + costs.waste_per_cycle * (r - costs.lead_time), False


def policy_costs(df: pd.DataFrame, signal: np.ndarray, thresholds, costs: Costs):
    """Average cost and failure rate for many thresholds at once.

    Rule: order maintenance at the first cycle where signal <= threshold.
    Trick: the first such cycle is where the running minimum of the signal first
    drops to <= threshold. The running minimum never increases, so for every
    threshold we can count how many cycles stay above it.
    Returns (mean_cost[n_thresholds], failure_rate[n_thresholds]).
    """
    thresholds = np.atleast_1d(np.asarray(thresholds, float))
    d = df[["unit", "cycle", "rul_true"]].assign(signal=np.asarray(signal, float))
    d = d.sort_values(["unit", "cycle"])
    total = np.zeros(len(thresholds))
    fails = np.zeros(len(thresholds))
    n = 0
    for _, g in d.groupby("unit", sort=False):
        run_min = np.minimum.accumulate(g["signal"].to_numpy())
        rul = g["rul_true"].to_numpy()
        # number of cycles whose running min is still above each threshold
        first = (run_min[None, :] > thresholds[:, None]).sum(axis=1)
        never = first >= len(rul)
        r = rul[np.minimum(first, len(rul) - 1)]
        failed = never | (r < costs.lead_time)
        cost = np.where(failed, costs.failure,
                        costs.planned + costs.waste_per_cycle * (r - costs.lead_time))
        total += cost
        fails += failed
        n += 1
    return total / n, fails / n


def evaluate_policy(df: pd.DataFrame, signal: np.ndarray, threshold: float,
                    costs: Costs) -> dict:
    """Trigger when signal <= threshold. df must contain unit, cycle, rul_true."""
    c, f = policy_costs(df, signal, [threshold], costs)
    return {"cost": float(c[0]), "failure_rate": float(f[0])}


def tune_threshold(df: pd.DataFrame, signal: np.ndarray, costs: Costs,
                   grid=np.arange(0, 126, 1)) -> float:
    grid = np.asarray(grid, float)
    c, _ = policy_costs(df, signal, grid, costs)
    return float(grid[int(np.argmin(c))])


def oracle_cost(df: pd.DataFrame, costs: Costs) -> dict:
    """Best possible decision with perfect knowledge, given the cycles that were observed.

    The oracle orders maintenance at the last observed cycle whose true RUL is still
    >= lead_time. With readings every cycle this wastes nothing; with sparse readings
    it may have to act a few cycles early.
    """
    total, fails = [], 0
    for _, g in df.groupby("unit"):
        ok = g["rul_true"].to_numpy()
        ok = ok[ok >= costs.lead_time]
        if len(ok) == 0:
            total.append(costs.failure)
            fails += 1
        else:
            total.append(costs.planned + costs.waste_per_cycle * (ok.min() - costs.lead_time))
    return {"cost": float(np.mean(total)), "failure_rate": fails / len(total)}


def fixed_age_signal(df: pd.DataFrame) -> np.ndarray:
    """Use -age as the signal so that 'signal <= -T' means 'age >= T'."""
    return -df["cycle"].to_numpy(dtype=float)
