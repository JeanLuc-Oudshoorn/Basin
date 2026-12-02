"""Seasonal meter model with correlated deviations across the phases of each day."""

from functools import lru_cache
from pathlib import Path

import numpy as np

BANK = (
    Path(__file__).resolve().parents[2]
    / "data/01_real_tables/real_v4/seasonal_meter.npz"
)


@lru_cache(maxsize=1)
def _bank():
    with np.load(BANK) as archive:
        return dict(archive)


def sample_meter(rng):
    bank = _bank()
    entry = int(rng.integers(len(bank["period"])))
    return {
        "entry": entry,
        "phase": float(rng.random()),
        "weather_gain": float(rng.lognormal(0, 0.09)),
        "load_gain": float(rng.uniform(0, 0.04)),
    }


def simulate_meter(spec, drive, rng, parts):
    bank = _bank()
    entry = spec["entry"]
    period = int(bank["period"][entry])
    phase_clock = np.arange(len(drive)) + int(period * spec["phase"])
    phase = phase_clock % period
    day = phase_clock // period
    profile = bank["profile"][entry, phase]
    factors = bank["factors"][entry]
    edges = np.linspace(0, period, factors.shape[1] + 1, dtype=int)
    centres = (edges[:-1] + edges[1:] - 1) / 2
    loadings = np.stack([np.interp(phase, centres, axis) for axis in factors]).T
    weather = rng.normal(size=(day[-1] + 1, len(factors)))
    slow = (loadings * weather[day]).sum(axis=1)
    spectrum = bank["spectrum"][entry, : period // 2 + 1]
    power = np.interp(np.fft.rfftfreq(len(drive)), np.fft.rfftfreq(period), spectrum)
    fast = np.fft.irfft(
        np.fft.rfft(rng.normal(size=len(drive))) * np.sqrt(power), n=len(drive)
    )
    floor, ceiling = bank["bounds"][entry]
    parts["driver"] = profile + slow
    value = profile + spec["weather_gain"] * (
        slow + bank["spread"][entry, phase] * fast
    )
    value = floor + (value - floor) * np.clip(drive, 0.3, 3.0) ** spec["load_gain"]
    value = np.clip(value, floor, ceiling)
    quantum = bank["quantum"][entry]
    if quantum > 0:
        value = floor + quantum * np.rint((value - floor) / quantum)
    return value
