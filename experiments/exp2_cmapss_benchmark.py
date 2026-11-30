"""Experiment 2 — Standard C-MAPSS benchmark (sanity check, no distribution shift).

Before claiming anything about robustness, check the pipeline is competitive on
the usual task: train on train_FDxxx, predict RUL at the last cycle of each test
engine, score against RUL_FDxxx. True RUL is capped at 125 (common convention).

Models:
  gbm-raw      gradient boosting on current raw sensors + settings
  gbm-causal   gradient boosting on condition-removed residuals with history
  cnn-causal   PyTorch 1D-CNN on 30-cycle windows of condition-removed residuals

Output: results/exp2_benchmark.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftproof.conditions import HealthyBaseline, add_condition  # noqa: E402
from shiftproof.data import RUL_CAP, load_subset, split_units  # noqa: E402
from shiftproof.evaluate import nasa_score, rmse  # noqa: E402
from shiftproof.features import raw_features, residual_features  # noqa: E402
from shiftproof.models import CNNRegressor, make_gbm, make_windows  # noqa: E402

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
SEEDS = [0, 1, 2]


def last_row_mask(df: pd.DataFrame) -> np.ndarray:
    return (df["cycle"] == df.groupby("unit")["cycle"].transform("max")).to_numpy()


def main():
    rows = []
    for subset in SUBSETS:
        train, test = load_subset(subset)
        train, test = add_condition(train), add_condition(test)
        base = HealthyBaseline().fit(train)
        m = last_row_mask(test)
        y_test = test["rul_true"].clip(upper=RUL_CAP).to_numpy()[m]

        Xr_tr, Xr_te = raw_features(train), raw_features(test)
        Xc_tr, Xc_te = residual_features(train, base), residual_features(test, base)
        W_tr = make_windows(base.residuals(train), train)
        W_te = make_windows(base.residuals(test), test)

        for seed in SEEDS:
            preds = {
                "gbm-raw": make_gbm(seed).fit(Xr_tr, train["rul"]).predict(Xr_te),
                "gbm-causal": make_gbm(seed).fit(Xc_tr, train["rul"]).predict(Xc_te),
            }
            # CNN: early stopping on 20% of training engines
            fit_part, val_part = split_units(train, 0.8, seed)
            fi = train.index.isin(fit_part.index)
            cnn = CNNRegressor(seed=seed).fit(W_tr[fi], train["rul"].to_numpy()[fi],
                                              W_tr[~fi], train["rul"].to_numpy()[~fi])
            preds["cnn-causal"] = cnn.predict(W_te)
            for name, p in preds.items():
                p = np.clip(p, 0, RUL_CAP)[m]
                rows.append({"subset": subset, "model": name, "seed": seed,
                             "rmse": rmse(p, y_test), "nasa_score": nasa_score(p, y_test)})
            print(subset, seed, {k: round(r["rmse"], 2) for k, r in
                                 zip(preds, rows[-len(preds):])}, flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / "exp2_benchmark.csv", index=False)
    summary = res.groupby(["subset", "model"]).agg(
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
        nasa_score=("nasa_score", "mean")).round(2)
    summary.to_csv(ROOT / "results" / "exp2_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
