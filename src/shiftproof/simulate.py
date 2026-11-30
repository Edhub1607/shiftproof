"""A small fleet simulator with a known causal structure.

Why a simulator? On real data we never know the true causes, so we cannot check
whether a method is right *for the right reason*. Here we do.

Structural causal model for machine i at cycle t:

    health      h[t+1] = h[t] - r_i * (0.5 + load[t]) * (1 + 2 * (1 - h[t]))
                (degrades faster under high load and when already worn)
    failure     first t with h[t] <= 0
    degradation d[t] = (1 - h[t]) ** 1.5
    sensors     s_j[t] = a_j * load[t] + b_j * d[t] + noise      (j = 1..6)

    operating policy (this is what changes between environments):
      "training" fleet:  load[t] = 0.7 - 0.6 * gamma * (1 - h[t]) + noise
                         -> operators go easy on worn machines, so in the training
                            data a low load is a hint that the machine is worn.
      "deployment" fleet: same formula, but (1 - h[t]) is replaced by the wear level
                         of a *randomly chosen* (machine, cycle) from a training fleet
                         -> load has the same distribution as in training but no
                            longer says anything about this machine's health.

    gamma = 0 means the two fleets are identical. Larger gamma means a stronger
    load<->health shortcut in training that disappears at deployment. The marginal
    distribution of load is (approximately) the same in both fleets; only the
    *relationship* between load and health changes.

The mechanisms load -> sensors and health -> sensors never change. A model that
relies only on those should survive the policy change; a model that also learns
"low load means worn" should not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import RUL_CAP

SIM_SENSORS = [f"s{j}" for j in range(1, 7)]
SIM_SETTINGS = ["load"]

# a_j (effect of load), b_j (effect of degradation)
LOAD_EFFECT = np.array([2.0, 1.0, -0.5, 1.5, 0.0, 1.0])
DEG_EFFECT = np.array([0.0, 1.0, 1.5, -1.0, 0.8, 0.5])


def simulate_fleet(n_machines: int, policy: str, gamma: float, seed: int,
                   noise: float = 0.15, max_cycles: int = 600) -> pd.DataFrame:
    if policy not in {"training", "deployment"}:
        raise ValueError(policy)
    rng = np.random.default_rng(seed)
    wear_pool = None
    if policy == "deployment":
        # wear levels as they occur in a training fleet (same gamma, different seed)
        ref = simulate_fleet(200, "training", gamma, seed + 10_000, noise, max_cycles)
        wear_pool = 1.0 - ref["health"].to_numpy()
    rows = []
    for unit in range(1, n_machines + 1):
        rate = rng.lognormal(mean=np.log(0.0028), sigma=0.25)
        h = rng.uniform(0.97, 1.0)  # small initial wear, like C-MAPSS
        t = 0
        hist = []
        while h > 0 and t < max_cycles:
            t += 1
            wear = (1.0 - h) if wear_pool is None else rng.choice(wear_pool)
            load = np.clip(0.7 - 0.6 * gamma * wear + rng.normal(0, 0.1), 0.0, 1.0)
            d = (1.0 - h) ** 1.5
            s = LOAD_EFFECT * load + DEG_EFFECT * d + rng.normal(0, noise, size=6)
            hist.append((unit, t, load, h, *s))
            h = h - rate * (0.5 + load) * (1.0 + 2.0 * (1.0 - h))
        rows.extend(hist)
    df = pd.DataFrame(rows, columns=["unit", "cycle", "load", "health"] + SIM_SENSORS)
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul_true"] = last - df["cycle"]
    df["rul"] = df["rul_true"].clip(upper=RUL_CAP)
    return df
