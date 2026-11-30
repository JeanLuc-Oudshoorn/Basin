"""The classical forecasts of the NASA benchmark: naive, Holt-Winters, AutoTheta.

Each takes the history of the target alone and returns the quantiles 10% to
90% of the next `horizon` points, [9, horizon]. None uses covariates: all
three would need the covariates' future values, which no model is given.

* naive: the last value, with the bands of a random walk that takes the
  context's steps.
* Holt-Winters: the holdout stage's model (damped trend, a season if the
  history shows one), with the normal bands of its own forecast error.
* AutoTheta (statsforecast): fitted anew to every history. It chooses among
  the standard, optimised and dynamic Theta models by their fit, and
  removes a season first if its own test finds one at the cycle length the
  history suggests (the same detection Holt-Winters uses). Its quantiles are
  the ends of its 20% to 80% prediction intervals; its point forecast is the
  median.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "06_holdout_test"))
from holt_winters import holt_winters_interval, seasonal_period, walk_spread  # noqa: E402

LEVELS = np.round(np.arange(1, 10) / 10, 1)
NORMAL = ndtri(LEVELS)[:, None]
CLASSICAL = ("naive", "holtwinters", "autotheta")


def naive(history, horizon):
    history = np.asarray(history, dtype=float)
    return history[-1] + NORMAL * walk_spread(history, horizon)


def holt_winters(history, horizon):
    point, spread = holt_winters_interval(np.asarray(history, dtype=float), horizon)
    return point + NORMAL * spread


class AutoThetaForecaster:
    """AutoTheta of statsforecast, fitted anew to every history."""

    # Central intervals whose ends are the quantiles 10%-40% and 60%-90%.
    INTERVALS = (80, 60, 40, 20)

    def __init__(self):
        from statsforecast.models import AutoTheta

        self.AutoTheta = AutoTheta
        self.fallbacks = 0

    def __call__(self, history, horizon):
        history = np.asarray(history, dtype=float)
        period = seasonal_period(history) or 1
        try:
            result = self.AutoTheta(season_length=period).forecast(
                y=history, h=horizon, level=list(self.INTERVALS)
            )
            quantiles = np.stack(
                [result[f"lo-{level}"] for level in self.INTERVALS]
                + [result["mean"]]
                + [result[f"hi-{level}"] for level in reversed(self.INTERVALS)]
            ).astype(float)
        except Exception:  # noqa: BLE001 - any failed fit is forecast naively
            self.fallbacks += 1
            return naive(history, horizon)
        if (
            quantiles.shape != (len(LEVELS), horizon)
            or not np.isfinite(quantiles).all()
        ):
            self.fallbacks += 1
            return naive(history, horizon)
        return quantiles
