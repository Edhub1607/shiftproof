"""Experiment 1 — Does a model learn a shortcut that breaks when the operating policy changes?

Setup (see shiftproof/simulate.py):
  * train on a fleet where operators go easy on worn machines (load hints at health)
  * test on (a) new machines from the same fleet  -> "in-distribution"
            (b) machines from a fleet where load is set independently of health
                -> "after policy change"
  * sweep gamma = strength of the load<->health shortcut in training

Models (all gradient boosting, same hyperparameters):
  raw            current sensors + load                  (standard approach)
  raw+history    moving averages of raw sensors + load   (gives raw the same history)
  causal         moving averages of load-removed residuals, load NOT an input
  oracle-health  the true hidden health (upper reference; impossible in practice)

Output: results/exp1_simulator.csv, results/figures/exp1_shift_gap.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftproof.conditions import LinearHealthyBaseline  # noqa: E402
from shiftproof.evaluate import rmse  # noqa: E402
from shiftproof.features import history_features, residual_features  # noqa: E402
from shiftproof.models import make_gbm  # noqa: E402
from shiftproof.simulate import SIM_SENSORS, SIM_SETTINGS, simulate_fleet  # noqa: E402

GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [0, 1, 2, 3, 4]
N_TRAIN, N_TEST = 150, 60


def run_one(gamma: float, seed: int) -> list[dict]:
    train = simulate_fleet(N_TRAIN, "training", gamma, seed=100 * seed)
    test_in = simulate_fleet(N_TEST, "training", gamma, seed=100 * seed + 1)
    test_shift = simulate_fleet(N_TEST, "deployment", gamma, seed=100 * seed + 2)

    base = LinearHealthyBaseline(SIM_SENSORS, SIM_SETTINGS).fit(train)

    def raw(df):
        return df[SIM_SENSORS + SIM_SETTINGS].to_numpy()

    def raw_hist(df):
        return np.hstack([history_features(df[SIM_SENSORS].to_numpy(), df),
                          df[SIM_SETTINGS].to_numpy()])

    def causal(df):
        return residual_features(df, base)

    def oracle(df):
        return history_features(df[["health"]].to_numpy(), df)

    rows = []
    for name, feat in [("raw", raw), ("raw+history", raw_hist),
                       ("causal", causal), ("oracle-health", oracle)]:
        model = make_gbm(seed).fit(feat(train), train["rul"])
        for split, df in [("in-distribution", test_in), ("after policy change", test_shift)]:
            rows.append({"gamma": gamma, "seed": seed, "model": name, "split": split,
                         "rmse": rmse(model.predict(feat(df)), df["rul"])})
    return rows


def main():
    rows = []
    for g in GAMMAS:
        for s in SEEDS:
            rows += run_one(g, s)
            print(f"gamma={g} seed={s} done", flush=True)
    res = pd.DataFrame(rows)
    out = ROOT / "results"
    res.to_csv(out / "exp1_simulator.csv", index=False)

    wide = res.pivot_table(index=["gamma", "seed", "model"], columns="split", values="rmse").reset_index()
    wide["gap"] = wide["after policy change"] - wide["in-distribution"]
    summary = wide.groupby(["gamma", "model"]).agg(
        rmse_in=("in-distribution", "mean"), rmse_shift=("after policy change", "mean"),
        gap=("gap", "mean"), gap_sd=("gap", "std")).round(2)
    summary.to_csv(out / "exp1_summary.csv")
    print(summary.to_string())

    plot(summary)


def plot(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    style = {"raw": ("#c0392b", "o"), "raw+history": ("#e67e22", "s"),
             "causal": ("#2471a3", "^"), "oracle-health": ("#7f8c8d", "x")}
    for model, (color, marker) in style.items():
        s = summary.xs(model, level="model")
        axes[0].plot(s.index, s["rmse_in"], label=model, color=color, marker=marker)
        axes[1].plot(s.index, s["rmse_shift"], label=model, color=color, marker=marker)
    axes[0].set(title="Test machines from the SAME fleet", ylabel="RMSE (cycles, lower is better)")
    axes[1].set(title="Test machines AFTER the operating policy changes")
    for ax in axes:
        ax.set_xlabel("shortcut strength γ in training data")
        ax.grid(alpha=0.3)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "exp1_shift_gap.png", dpi=150)

if __name__ == "__main__":
    main()
