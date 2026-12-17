"""Synthetic tables with shared same-instant jitter: the covariate signature of NASA mosfet_aging and battery_hirf.

On those two NASA datasets a quarter of the cases have a noise-dominated target (its steps change sign at more
than half of the points) whose step-to-step changes move with those of a covariate at the same instant, while
no covariate leads it; on the other twelve NASA datasets and in every training stream such cases are rare
(0-11.5% and 2-5%). Physically: channels of one electrical system read through one acquisition chain share
their fast ripple and interference (battery packs on one bus, drain current and drain-source voltage of one
transistor), so the jitter is common to them but says nothing about the target's future.

Each table: a slow operating profile (load set points held for random dwell times, ramps, periodic switching,
slow drift), a shared fast component (white or anti-persistent noise, aliased ripple, telegraph noise, its
amplitude possibly growing with the load), and channels built from them:
  coupled       the profile through a static map, plus the shared jitter, plus a little own noise
  other_bus     the same profile, but the jitter of another acquisition chain
  slow_coupled  the profile, smoothed, with its own noise only
  thermal       a slow first-order response to the load squared
  weak          an unrelated slow walk with its own noise and a trace of the shared jitter
The target is a coupled channel in most tables; at least one covariate is coupled in most tables. Returns
(1 + n_cov, length) float32 with row 0 the target, as the other generators of data_v3 do.
"""

import numpy as np


def _profile(rng: np.random.Generator, n: int) -> np.ndarray:
    kind = rng.choice(
        ["set_points", "ramps", "switching", "drift"], p=[0.45, 0.2, 0.15, 0.2]
    )
    if kind == "set_points":
        mean_dwell = float(np.exp(rng.uniform(np.log(20), np.log(1500))))
        out, pos = np.empty(n), 0
        level = rng.normal()
        while pos < n:
            dwell = max(2, int(rng.exponential(mean_dwell)))
            out[pos : pos + dwell] = level
            pos += dwell
            level = level + rng.normal(0, 1.0) if rng.random() < 0.7 else rng.normal()
        return out
    if kind == "ramps":
        knots = max(2, int(n / float(np.exp(rng.uniform(np.log(30), np.log(800))))))
        xs = (
            np.sort(
                rng.choice(np.arange(1, n - 1), size=min(knots, n - 2), replace=False)
            )
            if knots < n - 2
            else np.arange(1, n - 1)
        )
        xs = np.concatenate([[0], xs, [n - 1]])
        return np.interp(np.arange(n), xs, np.cumsum(rng.normal(0, 1, len(xs))))
    if kind == "switching":
        period = float(np.exp(rng.uniform(np.log(2.2), np.log(60))))
        duty = rng.uniform(0.2, 0.8)
        phase = (np.arange(n) / period + rng.uniform(0, 1)) % 1.0
        return (phase < duty).astype(float) + 0.1 * np.cumsum(rng.normal(0, 0.02, n))
    t = np.linspace(0, 1, n)
    return (
        rng.uniform(-2, 2) * t
        + rng.uniform(-1, 1) * t * t
        + 0.05 * np.cumsum(rng.normal(0, 1, n)) / np.sqrt(n) * 10
    )


def _jitter(rng: np.random.Generator, n: int) -> np.ndarray:
    """Shared fluctuation: a wander with white increments (unit step std), sometimes plus fast shared ripple.

    The increments of a shared wander are white, so the channels' steps correlate at the same instant and not
    one step apart; each channel's own white measurement noise (added in `_channel`) then makes its steps
    anti-persistent, i.e. the target rough. Shared white noise or ripple alone would also correlate one step
    apart (differenced white noise), which the NASA cases mostly do not show, so it is the minor part.
    """
    wander = np.cumsum(rng.normal(0, 1, n))
    if rng.random() < 0.35:
        kind = rng.choice(["white", "ripple", "telegraph"])
        e = rng.normal(0, 1, n)
        if kind == "ripple":
            fast = np.sin(
                2 * np.pi * np.arange(n) / rng.uniform(2.05, 7.0)
                + rng.uniform(0, 2 * np.pi)
            ) * np.sqrt(2)
        elif kind == "telegraph":
            fast = (np.cumsum(rng.random(n) < rng.uniform(0.05, 0.4)) % 2) * 2.0 - 1.0
        else:
            fast = e
        wander = wander + rng.uniform(0.1, 0.6) * fast
    return wander


def _static_map(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    z = (x - x.mean()) / (x.std() + 1e-9)
    kind = rng.choice(["lin", "lin", "sag", "sqrt", "sat"])
    if kind == "sqrt":
        return np.sqrt(np.maximum(z - z.min(), 0.0))
    if kind == "sat":
        return np.tanh(rng.uniform(0.5, 2.0) * z)
    return (-1.0 if kind == "sag" else 1.0) * z


def _channel(rng, kind, profile, jitter, jitter_other, load_gain, n, w_inc):
    """One channel; w_inc is the std of the shared wander's increments relative to a unit step of the profile."""
    own = rng.normal(0, 1, n)
    own_noise = w_inc * float(np.exp(rng.uniform(np.log(0.25), np.log(1.5))))
    modulated = jitter * (
        1.0 + load_gain * (profile - profile.min()) / (np.ptp(profile) + 1e-9)
    )
    if kind == "coupled":
        base = rng.choice([-1, 1]) * _static_map(rng, profile)
        y = (
            base
            + w_inc * rng.choice([-1, 1]) * rng.uniform(0.5, 1.5) * modulated
            + own_noise * own
        )
    elif kind == "other_bus":
        y = (
            rng.choice([-1, 1]) * _static_map(rng, profile)
            + w_inc * jitter_other
            + own_noise * own
        )
    elif kind == "slow_coupled":
        k = int(rng.integers(3, 40))
        smooth = np.convolve(profile, np.ones(k) / k, mode="same")
        y = (
            rng.choice([-1, 1]) * _static_map(rng, smooth)
            + rng.uniform(0.02, 0.5) * own
        )
    elif kind == "thermal":
        load = (profile - profile.mean()) ** 2
        alpha = float(np.exp(rng.uniform(np.log(2e-3), np.log(0.05))))
        y = np.empty(n)
        acc = 0.0
        for i in range(n):
            acc += alpha * (load[i] - acc)
            y[i] = acc
        y = (y - y.mean()) / (y.std() + 1e-9) + rng.uniform(0.01, 0.2) * own
    else:  # weak
        walk = np.cumsum(rng.normal(0, 1, n)) / np.sqrt(n) * 5
        y = walk + rng.uniform(0.3, 1.5) * own + rng.uniform(0.0, 0.3) * w_inc * jitter
    if rng.random() < 0.15:  # coarse analogue-to-digital steps
        q = (y.std() + 1e-9) * rng.uniform(0.02, 0.2)
        y = np.round(y / q) * q
    return y * float(np.exp(rng.uniform(np.log(0.01), np.log(1000.0)))) + rng.uniform(
        -50, 50
    )


def sample_jitter_table(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    n = int(length)
    profile = _profile(rng, n)
    jitter, jitter_other = _jitter(rng, n), _jitter(rng, n)
    load_gain = rng.uniform(0.0, 2.0) if rng.random() < 0.5 else 0.0
    target_kind = rng.choice(
        ["coupled", "other_bus", "slow_coupled", "thermal"], p=[0.75, 0.1, 0.08, 0.07]
    )
    kinds = [target_kind]
    for j in range(n_cov):
        if j == 0 and rng.random() < 0.8:
            kinds.append("coupled")
        else:
            kinds.append(
                rng.choice(
                    ["coupled", "other_bus", "slow_coupled", "thermal", "weak"],
                    p=[0.25, 0.2, 0.15, 0.15, 0.25],
                )
            )
    w_inc = float(np.exp(rng.uniform(np.log(0.01), np.log(0.3))))
    rows = [
        _channel(rng, k, profile, jitter, jitter_other, load_gain, n, w_inc)
        for k in kinds
    ]
    order = [0] + list(1 + rng.permutation(n_cov)) if n_cov else [0]
    return np.stack([rows[i] for i in order]).astype(np.float32)
