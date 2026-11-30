"""Experiment 3 — A new operating regime on real NASA data (leave-one-condition-out).

Question: the fleet starts flying in a flight condition the model has never seen.
Can we still estimate remaining life?

Protocol (FD002 and FD004, each has 6 flight conditions), for every condition c
and 3 random engine splits (80% training engines / 20% test engines):
  * training engines: keep only rows NOT in condition c  -> c is never seen
  * test engines:     keep only rows IN condition c      -> engines observed only
                      in the new regime (sparser readings, every ~6th cycle)
  * labels of test engines are never used for anything except scoring

Methods:
  raw                  gradient boosting on raw sensors + settings
  causal-nearest       residuals, but the unseen condition borrows the healthy baseline
                       of the closest seen condition
  causal-extrapolate   residuals, baseline for the unseen condition predicted by a
                       linear model of the settings (an explicit O -> S model)
  causal-calibrated    residuals, baseline for the unseen condition estimated from the
                       first 30 cycles of the test engines in that condition
                       (unlabelled: only assumes new engines are healthy)
References (condition c WAS seen in training — the best case):
  raw-seen, causal-seen

Also: calibration budget ablation (how many early cycles are needed).

Output: results/exp3_new_regime.csv, results/exp3_summary.csv,
        results/exp3_calibration_budget.csv, results/figures/exp3_new_regime.png
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftproof.conditions import HealthyBaseline, add_condition  # noqa: E402
from shiftproof.data import load_subset, split_units  # noqa: E402
from shiftproof.evaluate import rmse  # noqa: E402
from shiftproof.features import raw_features, residual_features  # noqa: E402
from shiftproof.models import make_gbm  # noqa: E402

SUBSETS = ["FD002", "FD004"]
SEEDS = [0, 1, 2]
BUDGETS = [10, 20, 30, 60]


def scores(pred, df):
    late = (df["rul_true"] <= 125).to_numpy()
    return {"rmse": rmse(pred, df["rul"]), "rmse_late": rmse(pred[late], df["rul"].to_numpy()[late])}


def run(subset: str, cond: str, seed: int):
    full, _ = load_subset(subset)
    full = add_condition(full)
    train_e, test_e = split_units(full, 0.8, seed)
    tr = train_e[train_e["cond"] != cond]          # condition never seen
    te = test_e[test_e["cond"] == cond].copy()      # engines seen only in new regime
    y = tr["rul"]
    rows, budget_rows = [], []

    def add(method, pred):
        rows.append({"subset": subset, "cond": cond, "seed": seed, "method": method, **scores(pred, te)})

    # raw
    add("raw", make_gbm(seed).fit(raw_features(tr), y).predict(raw_features(te)))

    # causal model trained once without condition c; only the test-time baseline differs
    base = HealthyBaseline().fit(tr)
    model = make_gbm(seed).fit(residual_features(tr, base), y)
    for fb in ["nearest", "extrapolate"]:
        b = copy.deepcopy(base)
        b.fallback = fb
        add(f"causal-{fb}", model.predict(residual_features(te, b)))
    b = copy.deepcopy(base).calibrate(te, conds=[cond])
    add("causal-calibrated", model.predict(residual_features(te, b)))

    for k in BUDGETS:
        b = copy.deepcopy(base).calibrate(te, conds=[cond], healthy_cycles=k)
        n_rows = int(((te["cycle"] <= k)).sum())
        budget_rows.append({"subset": subset, "cond": cond, "seed": seed, "cycles": k,
                            "calibration_rows": n_rows,
                            **scores(model.predict(residual_features(te, b)), te)})

    # references: condition c seen in training
    add("raw-seen", make_gbm(seed).fit(raw_features(train_e), train_e["rul"]).predict(raw_features(te)))
    base_all = HealthyBaseline().fit(train_e)
    m_all = make_gbm(seed).fit(residual_features(train_e, base_all), train_e["rul"])
    add("causal-seen", m_all.predict(residual_features(te, base_all)))
    return rows, budget_rows


def main():
    rows, budget = [], []
    for subset in SUBSETS:
        tr, _ = load_subset(subset)
        conds = sorted(add_condition(tr)["cond"].unique())
        for cond in conds:
            for seed in SEEDS:
                r, b = run(subset, cond, seed)
                rows += r
                budget += b
                print(subset, cond, seed, {x["method"]: round(x["rmse"], 1) for x in r}, flush=True)

    out = ROOT / "results"
    res = pd.DataFrame(rows)
    res.to_csv(out / "exp3_new_regime.csv", index=False)
    pd.DataFrame(budget).to_csv(out / "exp3_calibration_budget_raw.csv", index=False)

    order = ["raw", "causal-nearest", "causal-extrapolate", "causal-calibrated", "raw-seen", "causal-seen"]
    summary = (res.groupby(["subset", "method"])[["rmse", "rmse_late"]]
               .agg(["mean", "std"]).round(2).reindex(order, level="method"))
    summary.to_csv(out / "exp3_summary.csv")
    print(summary.to_string())

    per_cond = res.groupby(["subset", "cond", "method"])["rmse"].mean().unstack("method")[order].round(1)
    per_cond.to_csv(out / "exp3_per_condition.csv")
    print(per_cond.to_string())

    bud = (pd.DataFrame(budget).groupby(["subset", "cycles"])
           .agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
                calibration_rows=("calibration_rows", "mean")).round(2))
    bud.to_csv(out / "exp3_calibration_budget.csv")
    print(bud.to_string())

    # figure
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#c0392b", "#e59866", "#f5b041", "#2471a3", "#bbbbbb", "#7fb3d5"]
    width = 0.13
    for i, m in enumerate(order):
        vals = [res[(res.subset == s) & (res.method == m)]["rmse"] for s in SUBSETS]
        ax.bar(np.arange(len(SUBSETS)) + (i - 2.5) * width, [v.mean() for v in vals], width,
               yerr=[v.std() for v in vals], capsize=2, label=m, color=colors[i])
    ax.set_xticks(range(len(SUBSETS)), [f"{s}\n(unseen condition, avg of 6)" for s in SUBSETS])
    ax.set_ylabel("RMSE (cycles, lower is better)")
    ax.set_title("Engines observed only in a flight condition never seen in training")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "exp3_new_regime.png", dpi=150)


if __name__ == "__main__":
    main()
