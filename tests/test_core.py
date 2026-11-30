import numpy as np
import pandas as pd
import pytest

from shiftproof.conditions import HealthyBaseline, LinearHealthyBaseline, add_condition
from shiftproof.data import DEFAULT_DATA_DIR, add_rul, split_units
from shiftproof.decision import Costs, engine_cost
from shiftproof.evaluate import nasa_score, rmse
from shiftproof.features import time_ewm
from shiftproof.models import make_windows
from shiftproof.simulate import SIM_SENSORS, simulate_fleet
from shiftproof.uncertainty import LowerBoundConformal, coverage

HAVE_DATA = (DEFAULT_DATA_DIR / "train_FD001.txt").exists()


# ---- data --------------------------------------------------------------------
def test_add_rul_last_cycle_is_zero_and_capped():
    df = pd.DataFrame({"unit": [1] * 200 + [2] * 3, "cycle": list(range(1, 201)) + [1, 2, 3]})
    out = add_rul(df, cap=125)
    last = out.groupby("unit").tail(1)
    assert (last["rul_true"] == 0).all()
    assert out["rul"].max() == 125
    assert out.loc[out.unit == 1, "rul_true"].iloc[0] == 199


def test_split_units_has_no_overlap():
    df = pd.DataFrame({"unit": np.repeat(np.arange(1, 21), 5), "cycle": np.tile(np.arange(1, 6), 20)})
    a, b = split_units(df, 0.7, seed=0)
    assert set(a.unit).isdisjoint(set(b.unit))
    assert a.unit.nunique() == 14


@pytest.mark.skipif(not HAVE_DATA, reason="run scripts/download_data.py first")
def test_real_data_shapes_and_conditions():
    from shiftproof.data import load_subset
    tr, te = load_subset("FD002")
    assert tr.unit.nunique() == 260 and te.unit.nunique() == 259
    assert (tr.groupby("unit").tail(1)["rul_true"] == 0).all()
    assert add_condition(tr)["cond"].nunique() == 6


# ---- features ----------------------------------------------------------------
def test_time_ewm_respects_gaps_and_units():
    vals = np.array([[0.0], [1.0], [0.0], [5.0]])
    units = np.array([1, 1, 1, 2])
    cycles = np.array([1, 2, 12, 1])
    out = time_ewm(vals, units, cycles, halflife=10)
    assert out[0, 0] == 0.0
    assert out[1, 0] == pytest.approx(1 - 0.5 ** 0.1)       # one cycle later
    assert out[2, 0] == pytest.approx(out[1, 0] * 0.5)       # 10 cycles later: half weight left
    assert out[3, 0] == 5.0                                   # new engine starts fresh


def test_time_ewm_has_no_lookahead():
    vals = np.arange(10, dtype=float)[:, None]
    units, cycles = np.ones(10, int), np.arange(1, 11)
    a = time_ewm(vals, units, cycles, 3)
    b = time_ewm(vals[:5], units[:5], cycles[:5], 3)
    assert np.allclose(a[:5], b)


def test_healthy_baseline_removes_condition_effect():
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(1, 41):
        for cycle in range(1, 61):
            cond = rng.integers(0, 2)
            os1 = [0.0, 42.0][cond]
            s = 100 + 50 * cond + rng.normal(0, 1)
            rows.append((unit, cycle, os1, 0.0, 100.0, s))
    df = pd.DataFrame(rows, columns=["unit", "cycle", "os1", "os2", "os3", "s2"])
    df = add_condition(df)
    base = HealthyBaseline(sensors=["s2"]).fit(df)
    r = base.residuals(df)
    assert abs(r.mean()) < 0.1 and abs(r.std() - 1) < 0.1


def test_unseen_condition_raises_then_calibrates():
    df = pd.DataFrame({"unit": [1, 1, 2, 2], "cycle": [1, 2, 1, 2],
                       "os1": [0.0, 0.0, 42.0, 42.0], "os2": [0.0] * 4, "os3": [100.0] * 4,
                       "s2": [1.0, 1.2, 9.0, 9.2]})
    df = add_condition(df)
    seen, new = df[df.os1 == 0], df[df.os1 == 42]
    base = HealthyBaseline(sensors=["s2"]).fit(seen)
    with pytest.raises(KeyError):
        base.residuals(new)
    base.calibrate(new)
    assert np.allclose(base.residuals(new).mean(), 0.0)


# ---- simulator ---------------------------------------------------------------
def test_simulator_policy_changes_only_the_load_health_link():
    a = simulate_fleet(60, "training", gamma=1.0, seed=0)
    b = simulate_fleet(60, "deployment", gamma=1.0, seed=1)
    assert abs(a.load.mean() - b.load.mean()) < 0.05
    assert np.corrcoef(a.load, a.health)[0, 1] > 0.5
    assert abs(np.corrcoef(b.load, b.health)[0, 1]) < 0.1


def test_linear_baseline_recovers_degradation_in_simulator():
    a = simulate_fleet(60, "training", gamma=1.0, seed=0)
    base = LinearHealthyBaseline(SIM_SENSORS, ["load"]).fit(a)
    r = base.residuals(a)
    # sensor 1 depends only on load, so after removing load it should not track health
    assert abs(np.corrcoef(r[:, 0], a.health)[0, 1]) < 0.15
    # sensor 3 depends on degradation, so it should
    assert abs(np.corrcoef(r[:, 2], a.health)[0, 1]) > 0.5


# ---- models / metrics / decisions --------------------------------------------
def test_make_windows_shape_and_padding():
    df = pd.DataFrame({"unit": [1, 1, 1], "cycle": [1, 2, 3]})
    per_row = np.array([[1.0], [2.0], [3.0]])
    w = make_windows(per_row, df, window=4)
    assert w.shape == (3, 1, 4)
    assert w[0, 0].tolist() == [1, 1, 1, 1]
    assert w[2, 0].tolist() == [1, 1, 2, 3]


def test_metrics():
    assert rmse([1, 2], [1, 4]) == pytest.approx(np.sqrt(2))
    assert nasa_score([10], [10]) == 0
    assert nasa_score([20], [10]) > nasa_score([0], [10])  # late is worse than early


def test_conformal_lower_bound_coverage():
    rng = np.random.default_rng(0)
    true = rng.uniform(0, 100, 4000)
    pred = true + rng.normal(0, 10, 4000)
    cp = LowerBoundConformal(alpha=0.1).fit(pred[:2000], true[:2000])
    cov = coverage(cp.lower(pred[2000:]), true[2000:])
    assert 0.87 < cov < 0.93


def test_engine_cost_cases():
    c = Costs(planned=10, failure=100, waste_per_cycle=1, lead_time=5)
    rul = np.array([20, 19, 18, 4, 3])
    assert engine_cost(np.array([0, 0, 1, 0, 0], bool), rul, c) == (10 + 13, False)
    assert engine_cost(np.array([0, 0, 0, 1, 0], bool), rul, c) == (100, True)   # too late
    assert engine_cost(np.zeros(5, bool), rul, c) == (100, True)                  # never


def test_vectorised_policy_matches_engine_cost():
    from shiftproof.decision import evaluate_policy
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, 21):
        life = rng.integers(50, 120)
        for c in range(1, life + 1):
            rows.append((u, c, life - c))
    df = pd.DataFrame(rows, columns=["unit", "cycle", "rul_true"])
    signal = df["rul_true"].to_numpy() + rng.normal(0, 8, len(df))
    costs = Costs()
    for t in [0, 15, 40]:
        trig = signal <= t
        manual = [engine_cost(trig[df.unit == u], df.rul_true[df.unit == u].to_numpy(), costs)[0]
                  for u in range(1, 21)]
        assert evaluate_policy(df, signal, t, costs)["cost"] == pytest.approx(np.mean(manual))


def test_oracle_handles_sparse_observations():
    from shiftproof.decision import oracle_cost
    df = pd.DataFrame({"unit": [1, 1, 1], "cycle": [1, 7, 13], "rul_true": [24, 18, 12]})
    c = Costs(planned=10, failure=100, waste_per_cycle=1, lead_time=10)
    assert oracle_cost(df, c) == {"cost": 12.0, "failure_rate": 0.0}
