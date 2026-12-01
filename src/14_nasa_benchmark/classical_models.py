"""The classical forecasts of the NASA benchmark: naive, Holt-Winters, AutoTheta, AutoARIMA.

Each takes the history of the target alone and returns the quantiles 10% to
90% of the next `horizon` points, [9, horizon]. None uses covariates: all
would need the covariates' future values, which no model is given.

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
* AutoARIMA (statsforecast): fitted anew to every history; the ARIMA model
  of the Hyndman-Khandakar search (differencing by unit-root tests, orders by
  AICc), without a season: its seasonal search takes seconds per history even
  for a 12-point cycle and over a minute for a 24-point one. Quantiles as for
  AutoTheta.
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
CLASSICAL = ("naive", "holtwinters", "autotheta", "autoarima")


def naive(history, horizon):
    history = np.asarray(history, dtype=float)
    return history[-1] + NORMAL * walk_spread(history, horizon)


def holt_winters(history, horizon):
    point, spread = holt_winters_interval(np.asarray(history, dtype=float), horizon)
    return point + NORMAL * spread


class StatsforecastForecaster:
    """A statsforecast model (AutoTheta or AutoARIMA), fitted anew to every history."""

    # Central intervals whose ends are the quantiles 10%-40% and 60%-90%.
    INTERVALS = (80, 60, 40, 20)

    def __init__(self, model):
        from statsforecast import models

        self.model, self.seasonal = {
            "autotheta": (models.AutoTheta, True),
            "autoarima": (models.AutoARIMA, False),
        }[model]
        self.fallbacks = 0

    def __call__(self, history, horizon):
        history = np.asarray(history, dtype=float)
        period = (seasonal_period(history) or 1) if self.seasonal else 1
        try:
            result = self.model(season_length=period).forecast(
                y=history, h=horizon, level=list(self.INTERVALS)
            )
            # Some models give the bands as pandas Series; take the values.
            quantiles = np.stack(
                [np.asarray(result[f"lo-{level}"], float) for level in self.INTERVALS]
                + [np.asarray(result["mean"], float)]
                + [
                    np.asarray(result[f"hi-{level}"], float)
                    for level in reversed(self.INTERVALS)
                ]
            )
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
