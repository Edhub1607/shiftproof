"""Operating conditions and the condition -> sensor mechanism.

Causal picture used throughout this project (one engine, one cycle):

        operating condition O  ──►  sensors S  ◄──  health H  ──►  RUL
                                  (plus noise)

* O -> S: the same healthy engine reads hotter/faster at a different altitude,
  Mach number or throttle. This mechanism is physics; it does not depend on how
  the engine is used.
* H -> S: degradation shifts the sensors. This is the signal we want.

A model that learns RUL directly from raw S has to untangle both arrows at once,
and it only sees the combinations of O and H that happened in training. If a new
condition appears, it is outside the training data and the model breaks.

The fix studied here: estimate the O -> S effect separately, using only data from
the *healthy* start of each engine's life (H is approximately known there: new),
and subtract it. What remains should depend on H only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .data import SETTINGS, USEFUL_SENSORS

HEALTHY_CYCLES = 30  # first cycles of each engine treated as "healthy"


def condition_key(df: pd.DataFrame) -> pd.Series:
    """Discrete operating-condition label from the 3 settings.

    C-MAPSS uses 6 fixed flight conditions (altitude, Mach, throttle). The
    recorded settings have tiny noise, so rounding recovers the condition.
    """
    return (
        df["os1"].round(0).astype(int).astype(str)
        + "|" + df["os2"].round(2).map("{:.2f}".format)
        + "|" + df["os3"].round(0).astype(int).astype(str)
    )


def add_condition(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cond"] = condition_key(out)
    return out


class HealthyBaseline:
    """Per-condition healthy sensor mean and std: an estimate of the O -> S effect.

    fit()       uses the first `healthy_cycles` of each training engine.
    calibrate() adds a new condition from *unlabelled* early-life data
                (no RUL labels needed; only the assumption that new engines are healthy).
    For a condition that was never seen or calibrated, `fallback` decides:
        "error"       raise (default, safest)
        "nearest"     use the closest seen condition in settings space
        "extrapolate" predict the baseline with a linear model of the settings
    """

    def __init__(self, sensors=USEFUL_SENSORS, healthy_cycles: int = HEALTHY_CYCLES,
                 fallback: str = "error"):
        if fallback not in {"error", "nearest", "extrapolate"}:
            raise ValueError(fallback)
        self.sensors = list(sensors)
        self.healthy_cycles = healthy_cycles
        self.fallback = fallback

    # -- fitting -----------------------------------------------------------------
    def _stats(self, healthy: pd.DataFrame):
        g = healthy.groupby("cond")
        mean = g[self.sensors].mean()
        std = g[self.sensors].std().fillna(0.0)
        settings = g[SETTINGS].mean()
        return mean, std, settings

    def fit(self, df: pd.DataFrame) -> "HealthyBaseline":
        healthy = df[df["cycle"] <= self.healthy_cycles]
        self.mean_, self.std_, self.settings_ = self._stats(healthy)
        # global per-sensor noise level, used to keep std away from zero
        self.std_floor_ = np.maximum(self.std_.median().to_numpy(), 1e-6) * 0.1
        self._fit_extrapolator(healthy)
        return self

    def _fit_extrapolator(self, healthy: pd.DataFrame):
        self.extrap_mean_ = LinearRegression().fit(healthy[SETTINGS], healthy[self.sensors])
        self.extrap_std_ = self.std_.mean().to_numpy()

    def calibrate(self, df_unlabelled: pd.DataFrame, conds=None,
                  healthy_cycles: int | None = None) -> "HealthyBaseline":
        """Learn the baseline of new condition(s) from early-life rows, without labels.

        healthy_cycles: how many early cycles per engine to use (default: same as fit).
        """
        k = self.healthy_cycles if healthy_cycles is None else healthy_cycles
        healthy = df_unlabelled[df_unlabelled["cycle"] <= k]
        if conds is not None:
            healthy = healthy[healthy["cond"].isin(conds)]
        if healthy.empty:
            raise ValueError("no early-life rows available to calibrate")
        mean, std, settings = self._stats(healthy)
        new = [c for c in mean.index if c not in self.mean_.index]
        self.mean_ = pd.concat([self.mean_, mean.loc[new]])
        self.std_ = pd.concat([self.std_, std.loc[new]])
        self.settings_ = pd.concat([self.settings_, settings.loc[new]])
        return self

    @property
    def known_conditions(self):
        return list(self.mean_.index)

    # -- using it ------------------------------------------------------------------
    def _lookup(self, df: pd.DataFrame):
        conds = df["cond"].to_numpy()
        mean = np.empty((len(df), len(self.sensors)))
        std = np.empty_like(mean)
        for c in np.unique(conds):
            rows = conds == c
            if c in self.mean_.index:
                mean[rows] = self.mean_.loc[c].to_numpy()
                std[rows] = self.std_.loc[c].to_numpy()
            elif self.fallback == "nearest":
                s = df.loc[rows, SETTINGS].mean()
                scale = self.settings_.std().replace(0, 1.0)
                d = (((self.settings_ - s) / scale) ** 2).sum(axis=1)
                near = d.idxmin()
                mean[rows] = self.mean_.loc[near].to_numpy()
                std[rows] = self.std_.loc[near].to_numpy()
            elif self.fallback == "extrapolate":
                mean[rows] = self.extrap_mean_.predict(df.loc[rows, SETTINGS])
                std[rows] = self.extrap_std_
            else:
                raise KeyError(f"condition {c!r} was never seen or calibrated")
        return mean, np.maximum(std, self.std_floor_)

    def residuals(self, df: pd.DataFrame) -> np.ndarray:
        """Standardised residuals (S - E[S | O, healthy]) / std. Shape (n_rows, n_sensors)."""
        mean, std = self._lookup(df)
        return (df[self.sensors].to_numpy() - mean) / std


class LinearHealthyBaseline:
    """Continuous version for settings that vary smoothly (used by the simulator).

    Fits E[S | settings] with a linear model on healthy early-life rows.
    Works when the O -> S mechanism really is (close to) linear and the settings
    are observed over a range; on C-MAPSS it is not, see experiment 3.
    """

    def __init__(self, sensors, settings, healthy_cycles: int = HEALTHY_CYCLES):
        self.sensors = list(sensors)
        self.settings = list(settings)
        self.healthy_cycles = healthy_cycles

    def fit(self, df: pd.DataFrame) -> "LinearHealthyBaseline":
        healthy = df[df["cycle"] <= self.healthy_cycles]
        self.model_ = LinearRegression().fit(healthy[self.settings], healthy[self.sensors])
        resid = healthy[self.sensors].to_numpy() - self.model_.predict(healthy[self.settings])
        self.std_ = np.maximum(resid.std(axis=0), 1e-6)
        return self

    def residuals(self, df: pd.DataFrame) -> np.ndarray:
        pred = self.model_.predict(df[self.settings])
        return (df[self.sensors].to_numpy() - pred) / self.std_
