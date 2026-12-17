"""Synthetic tables of periodic switching systems: power transistors, converters and pulsed loads logged at a
coarse sampling interval.

Why: on the NASA mosfet_aging cases from the "steady" cycling tables (82% of that dataset's weight) BasinNext
trails Timestral and the univariate Chronos-3. Those histories are periodic switching waveforms seen through a
slow logger: square waves whose period is not a whole number of samples (so the pattern beats), pulse trains,
spikes with exponential decay, heating and cooling of the package with every cycle. Our generators make such
signals only rarely (KernelSynth's periodic kernels are smooth; synth_jitter's switching profile is one of four
profiles). Nothing here is fitted to NASA data; the shapes come from how a switch, its load and its package behave.

One table: a switching state s(t) in {0, 1} from one of four regimes, then channels driven by it:
  gate        the state itself (a square wave), with a little noise
  voltage     the inverted state times a bus voltage, with overshoot and ringing after the edges
  current     the state times a load current (which may ramp or droop), with a recovery spike at turn-on
  thermal     a first-order response to the losses (conduction plus switching spikes): heats and cools per cycle
  supply      a nearly constant rail with small dips at the edges and a slow drift
  decay       a spike at each event decaying exponentially (pulsed load, snubber, sensor)
Regimes: pwm (non-integer period 2.1-80 samples, duty 0.05-0.95, small period jitter), pulse (short pulses of
1-3 samples every 6-120 samples), burst (pwm switched on and off in blocks), and a change of period or duty at
a random time in any regime. Returns (1 + n_cov, length) float32, row 0 the target.
"""

import numpy as np

KINDS = ("gate", "voltage", "current", "thermal", "supply", "decay")


def _state(rng: np.random.Generator, n: int) -> np.ndarray:
    regime = rng.choice(["pwm", "pulse", "burst"], p=[0.5, 0.3, 0.2])
    t = np.arange(n, dtype=np.float64)

    def pwm(period, duty, jitter):
        phase_step = 1.0 / period * (1.0 + jitter * rng.standard_normal(n))
        phase = (np.cumsum(phase_step) + rng.uniform()) % 1.0
        return (phase < duty).astype(np.float64)

    def pulses(period, width):
        phase = (t / period + rng.uniform()) % 1.0
        return (phase * period < width).astype(np.float64)

    def one(kind):
        if kind == "pulse":
            return pulses(
                float(np.exp(rng.uniform(np.log(6), np.log(120)))),
                int(rng.integers(1, 4)),
            )
        period = float(np.exp(rng.uniform(np.log(2.1), np.log(80))))
        return pwm(period, rng.uniform(0.05, 0.95), rng.choice([0.0, 0.002, 0.01]))

    s = one("pulse" if regime == "pulse" else "pwm")
    if regime == "burst":
        block = float(np.exp(rng.uniform(np.log(30), np.log(600))))
        s = s * pwm(block, rng.uniform(0.3, 0.8), 0.0)
    if rng.random() < 0.25:  # a change of period or duty somewhere in the record
        cut = int(rng.integers(n // 5, 4 * n // 5))
        s[cut:] = one("pulse" if regime == "pulse" else "pwm")[cut:]
    return s


def _first_order(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(x)
    acc = x[:8].mean()
    for i in range(len(x)):
        acc += alpha * (x[i] - acc)
        out[i] = acc
    return out


def _edge_response(rng, edges: np.ndarray, n: int) -> np.ndarray:
    """Damped ringing (or a plain decaying spike) after each edge."""
    length = int(rng.integers(3, 12))
    k = np.arange(length)
    tau = rng.uniform(0.7, 4.0)
    shape = np.exp(-k / tau) * (
        np.cos(np.pi * k * rng.uniform(0.3, 1.0)) if rng.random() < 0.6 else 1.0
    )
    return np.convolve(edges, shape)[:n]


def _channel(rng, kind, s, n):
    rise = np.maximum(np.diff(s, prepend=s[0]), 0.0)
    fall = np.maximum(-np.diff(s, prepend=s[0]), 0.0)
    load = 1.0 + (
        rng.uniform(-0.5, 0.5) * np.linspace(0, 1, n) if rng.random() < 0.5 else 0.0
    )
    if kind == "gate":
        y = s + rng.uniform(0.0, 0.03) * rng.standard_normal(n)
    elif kind == "voltage":
        y = (
            (1.0 - s)
            + rng.uniform(0.0, 0.5) * _edge_response(rng, fall, n)
            + rng.uniform(0.005, 0.08) * rng.standard_normal(n)
        )
    elif kind == "current":
        idx = np.arange(n)
        since_on = idx - np.maximum.accumulate(np.where(rise > 0, idx, 0))
        droop = (
            np.exp(-since_on * rng.uniform(0.0, 0.05)) if rng.random() < 0.3 else 1.0
        )
        y = (
            s * load * droop
            + rng.uniform(0.0, 0.6) * _edge_response(rng, rise, n)
            + rng.uniform(0.005, 0.1) * rng.standard_normal(n)
        )
    elif kind == "thermal":
        losses = s * load**2 + rng.uniform(0.0, 2.0) * (rise + fall)
        alpha = float(np.exp(rng.uniform(np.log(0.01), np.log(0.5))))
        y = _first_order(losses, alpha) + _first_order(
            losses, alpha / 20.0
        ) * rng.uniform(0.0, 3.0)
        y = y + rng.uniform(0.0, 0.02) * rng.standard_normal(n) * (y.std() + 1e-9)
    elif kind == "supply":
        y = (
            1.0
            - rng.uniform(0.005, 0.05) * _edge_response(rng, rise, n)
            + 0.002 * np.cumsum(rng.standard_normal(n)) / np.sqrt(n)
        )
        y = y + rng.uniform(0.0005, 0.01) * rng.standard_normal(n)
    else:  # decay
        events = rise if rng.random() < 0.7 else fall
        tau = float(np.exp(rng.uniform(np.log(0.8), np.log(60))))
        k = np.arange(min(n, int(8 * tau) + 2))
        y = np.convolve(events, np.exp(-k / tau))[:n] + rng.uniform(
            0.0, 0.05
        ) * rng.standard_normal(n)
    if rng.random() < 0.3:  # coarse analogue-to-digital steps
        q = (y.std() + 1e-9) * rng.uniform(0.01, 0.1)
        y = np.round(y / q) * q
    return y * float(np.exp(rng.uniform(np.log(0.01), np.log(1000.0)))) + rng.uniform(
        -50, 50
    )


def sample_switching_table(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    n = int(length)
    s = _state(rng, n)
    kinds = list(rng.choice(KINDS, size=1 + n_cov, replace=n_cov + 1 > len(KINDS)))
    rows = [_channel(rng, k, s, n) for k in kinds]
    return np.stack(rows).astype(np.float32)
