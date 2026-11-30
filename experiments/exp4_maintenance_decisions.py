"""Experiment 4 — From predictions to maintenance decisions (FD002).

A prediction only matters if it leads to a better decision. Here every engine is
monitored cycle by cycle and a policy decides when to order maintenance
(lead time 10 cycles). Costs: planned stop 10, wasted life 0.2 per cycle,
unplanned failure 100 (see shiftproof/decision.py). Sensitivity: failure cost 50/100/200.

Engines are split 60% fit / 20% calibration / 20% test (3 seeds).
  * model fitted on fit engines
  * conformal lower bound (alpha = 0.1) and all thresholds tuned on calibration engines
  * scored on test engines

Scenario A, in-distribution: all conditions seen.
Scenario B, new regime: condition c removed from fit + calibration engines; test
engines observed only in condition c (repeated for all 6 conditions). Because those
engines are observed only about every 6th cycle, thresholds are tuned on calibration
engines thinned the same way (one seen condition per engine).

Policies: fixed-age, point prediction, conformal lower bound, oracle.
In scenario B we also run the point policy with the raw model.

Output: results/exp4_decisions.csv, results/exp4_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftproof.conditions import HealthyBaseline, add_condition  # noqa: E402
from shiftproof.data import load_subset, split_units  # noqa: E402
from shiftproof.decision import Costs, evaluate_policy, fixed_age_signal, oracle_cost, tune_threshold  # noqa: E402
from shiftproof.features import raw_features, residual_features  # noqa: E402
from shiftproof.models import make_gbm  # noqa: E402
from shiftproof.uncertainty import LowerBoundConformal, coverage  # noqa: E402

SEEDS = [0, 1, 2]
FAILURE_COSTS = [50.0, 100.0, 200.0]
ALPHA = 0.1
DECISION_ZONE = 60  # conformal is calibrated/evaluated where the prediction is <= 60 cycles
AGE_GRID = -np.arange(50, 451, 2)


def sparse_like_new_regime(df, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby("unit"):
        c = rng.choice(sorted(g["cond"].unique()))
        keep.append(g[g["cond"] == c])
    return pd.concat(keep)


def conformal(pred_cal, cal):
    zone = pred_cal <= DECISION_ZONE
    return LowerBoundConformal(ALPHA).fit(pred_cal[zone], cal["rul_true"].to_numpy()[zone])


def run_policies(cal, test, pred_cal, pred_test, cp, costs, extra=None):
    out = {}
    lb_cal, lb_test = cp.lower(pred_cal), cp.lower(pred_test)
    sigs = {"point": (pred_cal, pred_test), "lower-bound": (lb_cal, lb_test)}
    if extra:
        sigs.update(extra)
    for name, (s_cal, s_test) in sigs.items():
        t = tune_threshold(cal, s_cal, costs)
        out[name] = evaluate_policy(test, s_test, t, costs)
    t = tune_threshold(cal, fixed_age_signal(cal), costs, grid=AGE_GRID)
    out["fixed-age"] = evaluate_policy(test, fixed_age_signal(test), t, costs)
    out["oracle"] = oracle_cost(test, costs)
    zone = pred_test <= DECISION_ZONE
    cov = coverage(lb_test[zone], test["rul_true"].to_numpy()[zone])
    return out, cov


def main():
    full, _ = load_subset("FD002")
    full = add_condition(full)
    conds = sorted(full["cond"].unique())
    rows = []
    for seed in SEEDS:
        fit_e, rest = split_units(full, 0.6, seed)
        cal_e, test_e = split_units(rest, 0.5, seed + 100)

        # ---- Scenario A: in-distribution ----
        base = HealthyBaseline().fit(fit_e)
        model = make_gbm(seed).fit(residual_features(fit_e, base), fit_e["rul"])
        p_cal = model.predict(residual_features(cal_e, base))
        p_test = model.predict(residual_features(test_e, base))
        cp = conformal(p_cal, cal_e)
        for fc in FAILURE_COSTS:
            res, cov = run_policies(cal_e, test_e, p_cal, p_test, cp, Costs(failure=fc))
            for pol, r in res.items():
                rows.append({"scenario": "in-distribution", "cond": "all", "seed": seed,
                             "failure_cost": fc, "policy": pol, **r, "coverage": cov})

        # ---- Scenario B: new regime ----
        for cond in conds:
            fit_c = fit_e[fit_e["cond"] != cond]
            # Test engines are observed only in condition c (about every 6th cycle).
            # Tune thresholds on equally sparse data: each calibration engine keeps
            # the rows of ONE randomly chosen seen condition.
            cal_c = sparse_like_new_regime(cal_e[cal_e["cond"] != cond], seed)
            test_c = test_e[test_e["cond"] == cond]
            base = HealthyBaseline().fit(fit_c)
            model = make_gbm(seed).fit(residual_features(fit_c, base), fit_c["rul"])
            p_cal = model.predict(residual_features(cal_c, base))
            base.calibrate(test_c, conds=[cond])  # unlabelled early-life rows only
            p_test = model.predict(residual_features(test_c, base))
            raw = make_gbm(seed).fit(raw_features(fit_c), fit_c["rul"])
            extra = {"point-raw": (raw.predict(raw_features(cal_c)), raw.predict(raw_features(test_c)))}
            cp = conformal(p_cal, cal_c)
            for fc in FAILURE_COSTS:
                res, cov = run_policies(cal_c, test_c, p_cal, p_test, cp, Costs(failure=fc), extra)
                for pol, r in res.items():
                    rows.append({"scenario": "new regime", "cond": cond, "seed": seed,
                                 "failure_cost": fc, "policy": pol, **r, "coverage": cov})
            print("seed", seed, cond, "done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / "exp4_decisions.csv", index=False)
    summary = (res.groupby(["scenario", "failure_cost", "policy"])
               .agg(cost=("cost", "mean"), cost_sd=("cost", "std"),
                    failure_rate=("failure_rate", "mean")).round(3))
    summary.to_csv(ROOT / "results" / "exp4_summary.csv")
    print(summary.to_string())
    cov = res.drop_duplicates(["scenario", "cond", "seed"]).groupby("scenario")["coverage"].agg(["mean", "min"]).round(3)
    cov.to_csv(ROOT / "results" / "exp4_coverage.csv")
    print(cov.to_string())


if __name__ == "__main__":
    main()
