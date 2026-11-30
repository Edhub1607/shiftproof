"""Exploratory data analysis (run as a script: python notebooks/01_eda.py).

1. Which sensors carry no information (constant within each operating condition)?
2. What do raw sensors look like when the flight condition changes every cycle?
3. What do they look like after removing the condition effect?

Writes results/figures/eda_raw_vs_residual.png and prints the checks.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftproof.conditions import HealthyBaseline, add_condition  # noqa: E402
from shiftproof.data import SENSORS, UNINFORMATIVE_SENSORS, USEFUL_SENSORS, load_subset  # noqa: E402

# 1. uninformative sensors: how many distinct values does a sensor take inside one
#    operating condition? 1-2 values = it cannot track gradual degradation.
print("Sensors with <= 2 distinct values inside some operating condition:")
for subset in ["FD001", "FD002", "FD003", "FD004"]:
    tr, _ = load_subset(subset)
    tr = add_condition(tr)
    n_unique = tr.groupby("cond")[SENSORS].nunique().min()
    flat = [s for s in SENSORS if n_unique[s] <= 2]
    print(f"  {subset}: {flat}")
print(f"  dropped in this project (union over subsets): {UNINFORMATIVE_SENSORS}")

# 2 + 3. raw vs residual for a few FD002 engines
tr, _ = load_subset("FD002")
tr = add_condition(tr)
print(f"\nFD002 has {tr['cond'].nunique()} operating conditions:")
print(tr["cond"].value_counts().to_string())
base = HealthyBaseline().fit(tr)
resid = base.residuals(tr)
sensor = "s11"
j = USEFUL_SENSORS.index(sensor)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for unit, color in zip([1, 2, 3], ["#2471a3", "#c0392b", "#1e8449"]):
    m = (tr["unit"] == unit).to_numpy()
    rul = tr.loc[m, "rul_true"].to_numpy()
    axes[0].plot(rul, tr.loc[m, sensor], ".", ms=2, color=color, label=f"engine {unit}")
    axes[1].plot(rul, resid[m, j], ".", ms=2, color=color, label=f"engine {unit}")
for ax, title in zip(axes, [f"Raw {sensor}: dominated by flight condition",
                            f"{sensor} after removing the condition effect"]):
    ax.invert_xaxis()
    ax.set_xlabel("cycles until failure")
    ax.set_title(title)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("sensor value")
axes[1].set_ylabel("standardised residual")
axes[1].legend(frameon=False, markerscale=4)
fig.tight_layout()
fig.savefig(ROOT / "results" / "figures" / "eda_raw_vs_residual.png", dpi=150)
print(f"\ncorr({sensor}, RUL)  raw: {np.corrcoef(tr[sensor], tr['rul'])[0, 1]:.2f}   "
      f"residual: {np.corrcoef(resid[:, j], tr['rul'])[0, 1]:.2f}")
