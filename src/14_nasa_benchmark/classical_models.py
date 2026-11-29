"""The classical forecasts of the NASA benchmark: naive, Holt-Winters, Prophet.

Each takes the history of the target alone and returns the quantiles 10% to
90% of the next `horizon` points, [9, horizon]. None uses covariates: all
three would need the covariates' future values, which no model is given.

* naive: the last value, with the bands of a random walk that takes the
  context's steps.
* Holt-Winters: the holdout stage's model (damped trend, a season if the
  history shows one), with the normal bands of its own forecast error.
* Prophet: fitted anew to every history. The tables have no calendar, so the
  rows get one day each, Prophet's calendar seasons are switched off, and the
  cycle the history shows (the same detection Holt-Winters uses) is given as
  its one season. Its quantiles are read from draws of its own forecast
  distribution.
"""

import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "06_holdout_test"))
from holt_winters import holt_winters_interval, seasonal_period, walk_spread  # noqa: E402

LEVELS = np.round(np.arange(1, 10) / 10, 1)
NORMAL = ndtri(LEVELS)[:, None]
CLASSICAL = ("naive", "holtwinters", "prophet")


def naive(history, horizon):
    history = np.asarray(history, dtype=float)
    return history[-1] + NORMAL * walk_spread(history, horizon)


def holt_winters(history, horizon):
    point, spread = holt_winters_interval(np.asarray(history, dtype=float), horizon)
    return point + NORMAL * spread


class ProphetForecaster:
    """Prophet, one fit per call."""

    def __init__(self, uncertainty_samples=300, seed=14):
        # Stan writes a few small files per fit. In WSL the project's
        # temporary folder is on the Windows drive, which is slow; keep them
        # on the Linux side so the time measured is the model's.
        earlier = tempfile.tempdir
        if os.name == "posix":
            tempfile.tempdir = "/tmp"  # nosec B108 - cmdstanpy makes its own folder in it
        for name in ("cmdstanpy", "prophet"):
            logging.getLogger(name).setLevel(logging.ERROR)
        import pandas as pd
        from prophet import Prophet

        tempfile.tempdir = earlier
        logging.getLogger("cmdstanpy").disabled = True
        self.pd, self.Prophet = pd, Prophet
        self.samples, self.seed = int(uncertainty_samples), seed
        self.fallbacks = 0

    def __call__(self, history, horizon):
        history = np.asarray(history, dtype=float)
        spread = history.std()
        if len(history) < 10 or not spread > 0:
            self.fallbacks += 1
            return naive(history, horizon)
        values = (history - history.mean()) / spread
        days = self.pd.date_range("2000-01-01", periods=len(values) + horizon, freq="D")
        model = self.Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            uncertainty_samples=self.samples,
        )
        period = seasonal_period(values)
        if period:
            model.add_seasonality(
                "cycle", period=period, fourier_order=int(min(10, max(1, period // 2)))
            )
        try:
            model.fit(self.pd.DataFrame({"ds": days[: len(values)], "y": values}))
            future = self.pd.DataFrame({"ds": days[len(values) :]})
            # Prophet draws from numpy's global generator.
            np.random.seed(self.seed)  # noqa: NPY002
            draws = model.predictive_samples(future)["yhat"]  # [horizon, draws]
            point = model.predict(future)["yhat"].to_numpy()
        except Exception:  # noqa: BLE001 - any failed fit is forecast naively
            self.fallbacks += 1
            return naive(history, horizon)
        offsets = np.quantile(draws, LEVELS, axis=1) - np.median(draws, axis=1)
        quantiles = (point + offsets) * spread + history.mean()
        if (
            quantiles.shape != (len(LEVELS), horizon)
            or not np.isfinite(quantiles).all()
        ):
            self.fallbacks += 1
            return naive(history, horizon)
        return quantiles
