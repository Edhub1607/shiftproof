"""Experiment 0 — How the history features were chosen (validation only).

Uses ONLY training engines of FD002 (75% fit / 25% validation split by engine).
The official test set is never touched here. The winner, smoothing at 3 and 20
cycles plus the current value, is the default in shiftproof/features.py.

Output: results/exp0_feature_design.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftproof.conditions import HealthyBaseline, add_condition  # noqa: E402
from shiftproof.data import load_subset, split_units  # noqa: E402
from shiftproof.evaluate import rmse  # noqa: E402
from shiftproof.features import history_features, raw_features  # noqa: E402
from shiftproof.models import make_gbm  # noqa: E402

CONFIGS = {
    "residual, current cycle only": (),
    "residual, smoothed 3": (3.0,),
    "residual, smoothed 20": (20.0,),
    "residual, smoothed 3 + 20": (3.0, 20.0),
}


def main():
    train, _ = load_subset("FD002")
    train = add_condition(train)
    fit, val = split_units(train, 0.75, seed=1)
    base = HealthyBaseline().fit(fit)
    rows = [{"features": "raw sensors + settings",
             "val_rmse": rmse(make_gbm().fit(raw_features(fit), fit["rul"]).predict(raw_features(val)),
                              val["rul"])}]
    r_fit, r_val = base.residuals(fit), base.residuals(val)
    for name, hls in CONFIGS.items():
        X_fit = history_features(r_fit, fit, hls) if hls else r_fit
        X_val = history_features(r_val, val, hls) if hls else r_val
        p = make_gbm().fit(X_fit, fit["rul"]).predict(X_val)
        rows.append({"features": name + (" + current" if hls else ""), "val_rmse": rmse(p, val["rul"])})
    res = pd.DataFrame(rows).round(2)
    res.to_csv(ROOT / "results" / "exp0_feature_design.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
