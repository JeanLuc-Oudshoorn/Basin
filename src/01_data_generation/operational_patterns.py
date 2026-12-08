"""Patterns of recorded operational data that an SCM with one-way edges rarely makes.

Each pattern is a small generative model of a kind of signal that is common
in the records of physical and digital systems. It is used like a unit of
plant_mechanisms.py: the standardized SCM outcome arrives as a relative
demand (`drive`, around one), so that the covariates of the table can carry
information about the target, and the pattern's signal becomes the recorded
outcome. All parameters are saved plain numbers with wide ranges; nothing is
fitted to, or copied from, a recorded series.

  held_value     a controlled variable: noise around a setpoint that sometimes moves
  daily_load     a daily profile with busy and quiet hours, rest days, and days of
                 different size: the load of a building, a grid, a service
  daylight       a source that works only part of the day and rests at zero:
                 solar generation, daytime-only activity
  duty_cycle     equipment that switches on and off: plateaus or charge/discharge
  random_walk    sum of independent changes: an inventory, a queue, a price
  smooth_drift   a slow physical variable: temperatures, levels, set by ramps and
                 holds, sometimes logged rarely and joined by straight lines
  counts         events per interval: requests, alarms, items, with idle intervals
  staircase      a value that moves in steps and holds: a counter, a recipe level
  oscillation    a repeating waveform whose length and size vary from cycle to
                 cycle: rotation, breathing, pulsation
  resource_use   how busy a shared resource is: a noisy level that cannot go below
                 zero, with bursts, sometimes idle, sometimes at its limit
  program_cycle  a machine's operating program, run cycle after cycle: phases of
                 set levels reached by a step (sometimes with a spike), a ramp or a
                 settling curve; often every cycle is the same to the last digit
  setpoint_schedule  a value someone sets: held as a level line, changed once
                 and never back, moved along a straight ramp, or changed a few
                 times with long holds; often exactly, without any noise
"""

import math
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

if __package__:
    from .seasonal_meter import sample_meter, simulate_meter
else:
    from seasonal_meter import sample_meter, simulate_meter


PATTERNS = (
    "held_value",
    "daily_load",
    "daylight",
    "duty_cycle",
    "random_walk",
    "smooth_drift",
    "counts",
    "staircase",
    "oscillation",
    "resource_use",
    "program_cycle",
    "setpoint_schedule",
    "metered_load",
    "coarse_reading",
    "solar_power",
    "rig_cycle",
    "seasonal_meter",
    "cycle_counter",
    "battery_cycler",
    "pressure_switch",
    "vibration",
    "empirical_profile",
)
# Patterns that can ride on a trend (a growing load, a drifting setpoint),
# with the usual spread of their signal: a trend is sized against it.
TREND_SPREAD = {
    "held_value": 1.3,
    "daily_load": 0.4,
    "duty_cycle": 0.3,
    "smooth_drift": 0.8,
    "staircase": 2.0,
    "oscillation": 1.0,
    "resource_use": 0.5,
    "program_cycle": 0.6,
}
# What lies behind a pattern's signal before noise and recording: a setpoint,
# a schedule, a rate, a running state. It can be recorded as a channel of its
# own, and a second sensor can follow it. The usual spread of that driver
# sizes the second sensor's own noise.
DRIVER_SPREAD = {
    "held_value": 1.3,
    "daily_load": 0.4,
    "daylight": 0.25,
    "duty_cycle": 0.45,
    "smooth_drift": 0.8,
    "counts": 1.0,  # Times the rate: see sample_companion.
    "staircase": 2.0,
    "oscillation": 1.0,
    "resource_use": 0.5,
    "program_cycle": 0.6,
    "setpoint_schedule": 1.0,
    "metered_load": 0.4,
    "coarse_reading": 1.0,
    "solar_power": 0.25,
    "rig_cycle": 0.6,
    "seasonal_meter": 1.0,
    "cycle_counter": 0.4,
    "battery_cycler": 1.0,
    "pressure_switch": 1.0,
    "vibration": 1.0,
    "empirical_profile": 1.0,
}
# Patterns whose direction has a meaning: a count or a generation is not negative.
UPRIGHT = (
    "seasonal_meter",
    "cycle_counter",
    "daylight",
    "counts",
    "resource_use",
    "solar_power",
    "empirical_profile",
)
# Laws of the independent changes of a random walk, all centred on zero.
WALK_LAWS = (
    "normal",
    "student_t",
    "laplace",
    "uniform",
    "two_point",
    "gamma",
    "poisson",
    "jumps",
    "lazy",
    "two_sizes",
)
# Points per cycle of recorded data: a day at the common sampling rates, a
# week of hours or days, a year of months.
CALENDAR_CYCLES = {
    24: 4.0,
    48: 2.0,
    96: 3.0,
    144: 2.0,
    288: 1.0,
    168: 0.7,
    12: 0.5,
    7: 0.5,
    # A week of 15- and of 10-minute points: cycles that a table of 2,056
    # rows holds only two or three times.
    672: 0.7,
    1008: 0.5,
}
DAY_CYCLES = {24: 4.0, 48: 2.0, 96: 3.0, 144: 2.0, 288: 1.0}
# resource_use: largest log deviation of a reading from the usual level.
RESOURCE_SWING = 8.0


def _log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _cycle(rng, rows, cycles=CALENDAR_CYCLES, free=0.15):
    """A cycle length: mostly from the calendar, sometimes any length.

    A table may hold as little as one and a half repetitions: a day of
    5-minute readings is 288 points, and a history is often shorter than
    three days. A model has to learn a cycle from that little.
    """
    longest = max(8.0, rows / 1.5)
    if rng.random() < free:
        return _log_uniform(rng, 6, min(1000.0, longest))
    lengths = [p for p in cycles if p <= longest] or [min(cycles)]
    weights = np.array([cycles[p] for p in lengths])
    return float(rng.choice(lengths, p=weights / weights.sum()))


def _block_profile(rng):
    """An occupied day: a quiet base, a steep rise to the full load in the
    morning, sometimes a dip at midday, and a steep fall in the evening."""
    low = float(rng.uniform(0.0, 0.35))
    start = float(rng.uniform(0.15, 0.4))
    rise = float(rng.uniform(0.005, 0.05))
    end = min(0.92, start + float(rng.uniform(0.3, 0.55)))
    fall = float(rng.uniform(0.005, 0.06))
    positions, values = [start, start + rise], [low, 1.0]
    if rng.random() < 0.3:
        middle, width = (start + end) / 2, float(rng.uniform(0.01, 0.04))
        positions += [middle - width, middle, middle + width]
        values += [1.0, float(rng.uniform(0.6, 0.9)), 1.0]
    positions += [end, end + fall]
    values += [1.0, low]
    return {
        "form": "block",
        "positions": positions,
        "values": values,
        "hold": False,
        "smoothing": float(rng.uniform(0.0, 0.02)),
    }


def _profile(rng, block=0.0):
    """A day's shape as saved knots: a quiet stretch and some busy ones.

    With chance `block`, an occupied day (`_block_profile`) instead.
    """
    if block and rng.random() < block:
        return _block_profile(rng)
    count = int(rng.integers(3, 9))
    positions = np.sort(rng.uniform(0, 1, count))
    values = rng.uniform(0.15, 1.0, count)
    # At least one stretch is clearly the quiet one (the night).
    values[int(rng.integers(count))] = rng.uniform(0.0, 0.2)
    return {
        "positions": positions.tolist(),
        "values": values.tolist(),
        "hold": bool(rng.random() < 0.55),  # Plateaus instead of slopes.
        "smoothing": float(rng.uniform(0.01, 0.2)),
    }


def _profile_values(profile, grid=512):
    """The saved shape on a regular grid over one cycle, between 0 and 1."""
    positions = np.array(profile["positions"])
    values = np.array(profile["values"])
    u = np.arange(grid) / grid
    if profile["hold"]:
        index = np.searchsorted(positions, u, side="right") - 1
        shape = values[index]  # Index -1 is the last knot: the cycle wraps.
    else:
        shape = np.interp(
            u,
            np.concatenate([[positions[-1] - 1], positions, [positions[0] + 1]]),
            np.concatenate([[values[-1]], values, [values[0]]]),
        )
    width = max(1, int(profile["smoothing"] * grid))
    kernel = np.ones(width) / width
    shape = np.convolve(np.concatenate([shape, shape, shape]), kernel, mode="same")
    shape = shape[grid : 2 * grid]
    low, high = shape.min(), shape.max()
    return (shape - low) / (high - low) if high > low else np.zeros(grid)


def _wander(rng, length, tau, scale):
    """A stationary first-order path: slow, bounded, returning to zero."""
    persistence = math.exp(-1 / tau)
    shocks = rng.normal(0, scale * math.sqrt(1 - persistence**2), length)
    shocks[0] = rng.normal(0, scale)
    return lfilter([1.0], [1.0, -persistence], shocks)


def _per_cycle(rng, cycle, spread):
    """A size for every cycle; `cycle` holds the cycle number of every point."""
    cycle = cycle - cycle.min()
    return rng.lognormal(0.0, spread, int(cycle.max()) + 1)[cycle]


def sample_pattern(rng, rows, family):
    """The saved parameters of one pattern. Durations are in samples."""
    spec = _sample_family(rng, rows, family)
    # Calm and busy stretches: the size of the noise wanders, as it does
    # when the conditions around a sensor change.
    spec["busy"] = 0.0 if rng.random() < 0.5 else float(rng.uniform(0.4, 1.3))
    spec["busy_tau"] = _log_uniform(rng, 5, 300)
    return spec


def _noise(spec, rng, length):
    """Unit noise, larger in busy stretches and smaller in calm ones."""
    noise = rng.normal(size=length)
    stretch = _wander(rng, length, spec["busy_tau"], 1.0)
    if spec["busy"]:
        noise = noise * np.exp(spec["busy"] * stretch - spec["busy"] ** 2 / 2)
    return noise


def _sample_family(rng, rows, family):
    if family == "held_value":
        colour = rng.random()
        return {
            # White, sluggish, or alternating around the setpoint.
            "memory": 0.0
            if colour < 0.3
            else float(1 - _log_uniform(rng, 0.004, 0.8))
            if colour < 0.92
            else float(-rng.uniform(0.2, 0.7)),
            "tail": 0.0 if rng.random() < 0.6 else float(rng.uniform(2.5, 8.0)),
            # Setpoint changes per 500 points, and their size in noise spreads.
            "moves": 0.0 if rng.random() < 0.45 else _log_uniform(rng, 0.5, 12),
            "move_size": _log_uniform(rng, 0.5, 10),
            "recipe": int(rng.integers(2, 6)) if rng.random() < 0.5 else 0,
            "settle": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 2, 40),
            "drift": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 0.2, 2.5),
            "drift_tau": _log_uniform(rng, 50, 1000),
            "spikes": 0.0 if rng.random() < 0.7 else _log_uniform(rng, 0.001, 0.02),
            "spike_size": float(rng.choice([-1, 1]) * rng.uniform(4, 15)),
            "load_gain": float(rng.uniform(0, 4)),
            # Levels the reading can take within six noise spreads.
            "levels": 0 if rng.random() < 0.3 else int(_log_uniform(rng, 3, 200)),
        }
    if family == "daily_load":
        return {
            "period": _cycle(rng, rows),
            "offset": float(rng.uniform(0, 1)),
            "profile": _profile(rng),
            "base": float(rng.uniform(0, 1.5)),
            "day_spread": _log_uniform(rng, 0.02, 0.4),
            "rest_days": int(rng.integers(1, 3)) if rng.random() < 0.5 else 0,
            "rest_factor": float(rng.uniform(0.2, 1.0)),
            "week": int(rng.choice([7, 7, 7, 5, 10, 14])),
            "week_shift": int(rng.integers(14)),
            "level_wander": 0.0 if rng.random() < 0.4 else _log_uniform(rng, 0.03, 0.5),
            "level_tau": _log_uniform(rng, 100, 2000),
            "noise": _log_uniform(rng, 0.003, 0.4),
            # One user is jagged from point to point; the sum of many is smooth.
            "noise_memory": 0.0
            if rng.random() < 0.3
            else float(1 - _log_uniform(rng, 0.01, 0.6)),
            # Noise that grows with the load, as in the sum of many users.
            "noise_with_load": bool(rng.random() < 0.5),
        }
    if family == "daylight":
        return {
            "period": _cycle(rng, rows, DAY_CYCLES, free=0.05),
            "offset": float(rng.uniform(0, 1)),
            "day_fraction": float(rng.uniform(0.25, 0.7)),
            "power": float(rng.uniform(0.6, 2.5)),
            "skew": float(rng.uniform(-0.25, 0.25)),
            # Size of a day: a beta law, from mostly clear to mostly overcast.
            "clear": [float(rng.uniform(1, 12)), float(rng.uniform(0.3, 2.5))],
            "cloud_depth": 0.0 if rng.random() < 0.3 else float(rng.uniform(0, 0.95)),
            "cloud_tau": _log_uniform(rng, 2, 80),
            "season": float(rng.uniform(-0.6, 0.6)),
            "noise": 0.0 if rng.random() < 0.75 else _log_uniform(rng, 0.002, 0.05),
        }
    if family == "duty_cycle":
        on = _log_uniform(rng, 3, 200)
        off = _log_uniform(rng, 3, 300)
        return {
            "on_time": on,
            "off_time": off,
            "jitter": _log_uniform(rng, 0.01, 0.5),
            "form": str(rng.choice(["plateau", "charge"])),
            "rise": int(rng.choice([0, 0, 0, 1, 2, 4])),
            "tau_on": on * _log_uniform(rng, 0.1, 2.0),
            "tau_off": off * _log_uniform(rng, 0.1, 2.0),
            "inrush": 0.0 if rng.random() < 0.6 else float(rng.uniform(0.1, 1.5)),
            "inrush_decay": float(rng.uniform(0.2, 0.9)),
            "droop": float(rng.uniform(-0.4, 0.4)) if rng.random() < 0.5 else 0.0,
            "ripple": _log_uniform(rng, 0.001, 0.1),
            "level_spread": 0.0
            if rng.random() < 0.4
            else float(rng.uniform(0.01, 0.25)),
            "idle_noise": 0.0 if rng.random() < 0.6 else _log_uniform(rng, 0.001, 0.03),
        }
    if family == "random_walk":
        return {
            # Nothing drives it and nothing pulls it back: the best forecast
            # of such a series is its last value, whatever its recent direction.
            "law": str(rng.choice(WALK_LAWS)),
            "shape": float(rng.uniform(0, 1)),
            "sign": float(rng.choice([-1, 1])),
            # The size of the changes is constant, changes once, or wanders.
            "volatility": str(
                rng.choice(["constant", "regime", "wander"], p=[0.6, 0.2, 0.2])
            ),
            "volatility_change": float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.6)),
            "volatility_position": float(rng.uniform(0.2, 0.8)),
            "volatility_tau": _log_uniform(rng, 20, 400),
        }
    if family == "smooth_drift":
        count = int(rng.integers(1, 4))
        return {
            "taus": [_log_uniform(rng, 20, 1500) for _ in range(count)],
            "scales": rng.uniform(0.3, 1.0, count).tolist(),
            "smooth": bool(rng.random() < 0.85),
            # A program of ramps and holds on top of, or instead of, the wander.
            "program": bool(rng.random() < 0.6),
            "segment": _log_uniform(rng, 20, 500),
            "hold_share": float(rng.uniform(0.2, 0.8)),
            "program_scale": _log_uniform(rng, 0.5, 4),
            # Logged every so many points and joined by straight lines.
            "sparse": 0 if rng.random() < 0.55 else int(_log_uniform(rng, 4, 150)),
            "noise": 0.0 if rng.random() < 0.65 else _log_uniform(rng, 0.0005, 0.04),
        }
    if family == "counts":
        return {
            "rate": _log_uniform(rng, 0.03, 300),
            "period": _cycle(rng, rows),
            "offset": float(rng.uniform(0, 1)),
            "profile": _profile(rng) if rng.random() < 0.6 else None,
            "depth": float(rng.uniform(0.3, 1.0)),
            "wander": 0.0 if rng.random() < 0.3 else _log_uniform(rng, 0.1, 1.2),
            "wander_tau": _log_uniform(rng, 10, 800),
            # Clumping of events: none (Poisson) or negative binomial.
            "clumping": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 0.3, 20),
            "idle": 0.0 if rng.random() < 0.7 else float(rng.uniform(0.05, 0.6)),
            "bursts": 0.0 if rng.random() < 0.7 else _log_uniform(rng, 0.002, 0.02),
            "burst_size": float(rng.uniform(3, 20)),
            "burst_length": int(_log_uniform(rng, 1, 12)),
            "load_power": float(rng.uniform(0, 3)),
        }
    if family == "staircase":
        return {
            "counter": bool(rng.random() < 0.4),
            "dwell": _log_uniform(rng, 3, 200),
            "dwell_spread": _log_uniform(rng, 0.05, 1.0),
            "step_spread": _log_uniform(rng, 0.05, 1.0),
            "recipe": int(rng.integers(2, 7)) if rng.random() < 0.5 else 0,
            "ramp": 0.0 if rng.random() < 0.5 else float(rng.uniform(0.05, 0.9)),
            "noise": 0.0 if rng.random() < 0.3 else _log_uniform(rng, 0.003, 0.4),
            "noise_memory": 0.0
            if rng.random() < 0.4
            else float(rng.uniform(0.3, 0.99)),
        }
    if family == "oscillation":
        kind = str(rng.choice(["harmonics", "pulse", "skewed"]))
        count = int(rng.integers(1, 7))
        bumps = int(rng.integers(1, 4))
        return {
            "period": _log_uniform(rng, 6, 160),
            "wobble": _log_uniform(rng, 0.002, 0.08),
            "wobble_tau": float(rng.uniform(2, 12)),
            "kind": kind,
            "harmonics": (
                rng.normal(size=count) / np.arange(1, count + 1) ** rng.uniform(0.5, 2)
            ).tolist(),
            "phases": rng.uniform(-np.pi, np.pi, count).tolist(),
            "bump_at": rng.uniform(0.05, 0.95, bumps).tolist(),
            "bump_width": [_log_uniform(rng, 0.015, 0.15) for _ in range(bumps)],
            "bump_size": (
                rng.choice([-1, 1], bumps) * rng.uniform(0.3, 1.5, bumps)
            ).tolist(),
            "skew": float(rng.uniform(0.05, 0.45)),
            "size_spread": 0.0 if rng.random() < 0.3 else _log_uniform(rng, 0.02, 0.4),
            "size_wander": 0.0 if rng.random() < 0.5 else float(rng.uniform(0.1, 0.6)),
            "baseline": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 0.05, 1.0),
            "noise": _log_uniform(rng, 0.002, 0.15),
        }
    if family == "resource_use":
        return {
            "noise": _log_uniform(rng, 0.03, 0.7),
            "noise_memory": 0.0
            if rng.random() < 0.4
            else float(1 - _log_uniform(rng, 0.02, 0.7)),
            # Bursts per point, their size in units of the usual level (with a
            # heavy tail), and how many points one takes to die away.
            "bursts": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 0.002, 0.08),
            "burst_size": _log_uniform(rng, 0.5, 20),
            "burst_tail": float(rng.uniform(1.3, 4.0)),
            "burst_decay": 0.0 if rng.random() < 0.4 else _log_uniform(rng, 1, 40),
            "period": _cycle(rng, rows),
            "offset": float(rng.uniform(0, 1)),
            "profile": _profile(rng) if rng.random() < 0.5 else None,
            "depth": float(rng.uniform(0.2, 0.95)),
            # Changes of the usual level that stay: a new release, a new user.
            "shifts": 0.0 if rng.random() < 0.65 else _log_uniform(rng, 0.5, 6),
            "shift_size": float(rng.uniform(0.2, 1.0)),
            "idle_below": 0.0 if rng.random() < 0.7 else float(rng.uniform(0.3, 1.2)),
            "limit": 0.0 if rng.random() < 0.75 else float(rng.uniform(1.5, 6)),
        }
    if family == "program_cycle":
        return _sample_program_cycle(rng, rows)
    if family == "setpoint_schedule":
        return _sample_setpoint_schedule(rng, rows)
    if family == "metered_load":
        return _sample_metered_load(rng, rows)
    if family == "coarse_reading":
        return _sample_coarse_reading(rng, rows)
    if family == "solar_power":
        return _sample_solar_power(rng, rows)
    if family == "seasonal_meter":
        return sample_meter(rng)
    if family == "cycle_counter":
        discharge = rng.random() < 0.5
        return {
            "period": float(np.clip(rng.lognormal(np.log(478), 0.065), 360, 650)),
            "phase": float(rng.random()),
            "idle": float(
                rng.uniform(0.75, 0.87) if discharge else rng.uniform(0.14, 0.24)
            ),
            "ramp": float(
                rng.uniform(0.05, 0.20) if discharge else rng.uniform(0.30, 0.43)
            ),
            "taper": float(rng.uniform(0.05, 0.18)),
            "discharge": bool(discharge),
            "load_gain": float(rng.uniform(0, 0.003)),
        }
    if family == "rig_cycle":
        return _sample_rig_cycle(rng, rows)
    if family == "battery_cycler":
        return _sample_battery_cycler(rng)
    if family == "pressure_switch":
        return _sample_pressure_switch(rng)
    if family == "vibration":
        return _sample_vibration(rng)
    if family == "empirical_profile":
        return _sample_empirical_profile(rng, rows)
    raise ValueError(f"Unknown operational pattern: {family}")


def _sample_program_cycle(rng, rows):
    """An operating program: the phases of one cycle and how cycles differ."""
    count = int(rng.integers(2, 9))
    longest = max(12.0, min(1000.0, rows / 1.5))
    draw = rng.random()
    if draw < 0.1:
        period = _cycle(rng, rows)
    elif draw < 0.2:
        period = _log_uniform(rng, 12, min(60.0, longest))
    else:
        # Most programs take a while: a test-rig cycle, a compressor's run.
        period = _log_uniform(rng, min(60.0, longest), longest)
    # A whole number of points per cycle, as with a clock or a fixed program:
    # without variation every repetition then holds the very same values.
    if rng.random() < 0.8:
        period = float(max(12, round(period)))
    levels = rng.uniform(-1.0, 1.5, count)
    rest = -1
    if rng.random() < 0.7:
        # One phase is a rest: the machine is off, at its floor (often zero)
        # and below every working level.
        levels = rng.uniform(0.3, 1.5, count)
        rest = int(rng.integers(count))
        levels[rest] = 0.0 if rng.random() < 0.7 else -float(rng.uniform(0.1, 1.0))
    if np.ptp(levels) < 0.2:
        levels[0] = levels[0] + 0.5
    transitions = rng.choice(["step", "ramp", "settle"], count, p=[0.5, 0.25, 0.25])
    exact = bool(rng.random() < 0.4)
    if exact and rng.random() < 0.5:
        # A long program that a table holds only two to four times.
        period = float(round(rng.uniform(longest / 2, longest)))
    # An exact program is often quiet: then every cycle is the same to the
    # last digit, and it is recorded as it is (see scm_generator).
    quiet = exact and rng.random() < 0.5
    durations = rng.dirichlet(np.full(count, rng.uniform(0.5, 3.0)))
    if rest >= 0:
        # A machine rests a good part of its cycle.
        durations[rest] *= rng.uniform(1.0, 4.0)
        durations = durations / durations.sum()
    return {
        "period": period,
        "offset": float(rng.uniform(0, 1)),
        "durations": durations.tolist(),
        "levels": levels.tolist(),
        "transitions": transitions.tolist(),
        # A ramp takes this share of its phase; a settling curve this time
        # constant, in points.
        "ramp_share": rng.uniform(0.1, 1.0, count).tolist(),
        "tau": [_log_uniform(rng, 0.5, 30) for _ in range(count)],
        # A spike on arrival (inrush, pressure peak), in units of the step.
        "spike": [
            float(rng.uniform(0.2, 2.0)) if rng.random() < 0.3 else 0.0
            for _ in range(count)
        ],
        "spike_decay": float(rng.uniform(0.3, 0.9)),
        # Every cycle the same: no timing, level or demand differences.
        "exact": exact,
        "timing_jitter": 0.0
        if exact or rng.random() < 0.4
        else _log_uniform(rng, 0.003, 0.1),
        "level_jitter": 0.0
        if exact or rng.random() < 0.4
        else _log_uniform(rng, 0.002, 0.1),
        "pause_chance": 0.0
        if exact or rng.random() < 0.8
        else float(rng.uniform(0.02, 0.2)),
        "pause_length": _log_uniform(rng, 0.2, 3.0),
        "load_gain": 0.0
        if exact or rng.random() < 0.5
        else float(rng.uniform(0.1, 1.0)),
        "noise": 0.0 if quiet else _log_uniform(rng, 0.003, 0.1),
        # Noise that grows with the level: busy phases are rough, rests calm.
        "noise_with_level": bool(rng.random() < 0.4),
        # The rest phase, and whether the sensor then reads it without noise.
        "rest": rest,
        "rest_quiet": bool(rng.random() < 0.8),
        "noise_memory": 0.0
        if rng.random() < 0.8
        else float(1 - _log_uniform(rng, 0.01, 0.6)),
    }


# Forms of a setpoint schedule: a level line, one change that never goes
# back, a straight ramp (with a hold before or after it), a few changes.
SETPOINT_FORMS = {"flat": 0.2, "step": 0.35, "slope": 0.25, "changes": 0.2}


def _sample_setpoint_schedule(rng, rows):
    """When and how a setpoint changes. Times count back from the end."""
    names = list(SETPOINT_FORMS)
    weights = np.array(list(SETPOINT_FORMS.values()))
    form = str(rng.choice(names, p=weights / weights.sum()))
    count = {"flat": 0, "step": 1, "slope": 1}.get(form, int(rng.integers(2, 5)))
    # A ramp runs over the whole table, or part of it with a hold on one side.
    ramp = (
        str(rng.choice(["whole", "then_hold", "after_hold"], p=[0.5, 0.25, 0.25]))
        if form == "slope"
        else "none"
    )
    return {
        "form": form,
        "span": int(rows),
        # Where the changes are, as shares of the table counted from its end.
        "at": np.sort(rng.uniform(0.05, 0.95, count))[::-1].tolist(),
        "sizes": (
            rng.choice([-1, 1], count)
            * np.exp(rng.uniform(np.log(0.3), np.log(3), count))
        ).tolist(),
        # In a schedule of a few changes, some are ramps over part of the hold.
        "ramps": (rng.random(count) < 0.3).tolist() if form == "changes" else [],
        "ramp_share": float(rng.uniform(0.05, 0.6)),
        "ramp": ramp,
        "noise": 0.0 if rng.random() < 0.6 else _log_uniform(rng, 0.001, 0.05),
        "noise_memory": 0.0
        if rng.random() < 0.5
        else float(1 - _log_uniform(rng, 0.01, 0.6)),
    }


# Day lengths of metered loads: 15-minute metering is the common case.
METER_DAYS = {96: 12.0, 24: 1.0, 48: 1.0, 144: 1.5, 288: 1.0}
# Patterns that store their own reading (a meter's resolution) and are not
# damped, interpolated or rounded again by the recording layer.
OWN_STORAGE = (
    "metered_load",
    "coarse_reading",
    "solar_power",
    "rig_cycle",
    "seasonal_meter",
    "cycle_counter",
    "battery_cycler",
    "pressure_switch",
    "vibration",
    "empirical_profile",
)
# The parameter bank of `empirical_profile`: statistical descriptions of real
# records (src/13_dataset_similarity/empirical_bank.py). It lives with the
# real tables, not in git: it is derived from licensed data.
EMPIRICAL_BANK = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "01_real_tables"
    / "real_v4"
    / "empirical_bank.npz"
)
_BANK = None


def empirical_available():
    """Whether the empirical bank has been built on this machine."""
    return EMPIRICAL_BANK.is_file()


def empirical_bank():
    """The bank, loaded once per process."""
    global _BANK
    if _BANK is None:
        if not EMPIRICAL_BANK.is_file():
            raise FileNotFoundError(
                f"No empirical bank at {EMPIRICAL_BANK}; build it with "
                "python src/13_dataset_similarity/empirical_bank.py"
            )
        with np.load(EMPIRICAL_BANK) as data:
            bank = {name: data[name] for name in data.files}
        bank["offsets"] = np.concatenate([[0], np.cumsum(bank["profile_lengths"])])
        _BANK = bank
    return _BANK


def _stored(value, levels):
    """A reading stored with `levels` steps over its usual span."""
    low, high = np.percentile(value, [1, 99])
    step = (high - low) / levels if high > low else 0.0
    return np.round(value / step) * step if step > 0 else value


# Ranges of the tunable families: knob -> (kind, low, high). Kinds: "lin" and
# "log" uniform draws, "prob" a yes/no with chance `low`, "int" a whole number.
# family_tune.py moves these towards a kind of real record (blind-spot report).
KNOBS = {
    "metered_load": {
        "base": ("lin", 0.05, 0.6),
        "day_spread": ("log", 0.005, 0.12),
        "weekend": ("prob", 0.55, None),
        "rest_factor": ("lin", 0.3, 0.95),
        "drifting": ("prob", 0.7, None),
        "drift": ("log", 0.02, 0.25),
        "drift_tau": ("log", 200, 3000),
        "noise": ("log", 0.06, 0.25),
        "noise_tail": ("lin", 3.0, 8.0),
        "noise_memory": ("lin", 0.6, 0.95),
        "noise_with_load": ("lin", 0.0, 0.6),
        "levels": ("log", 50, 400),
        "load_gain": ("lin", 0.0, 0.5),
        "block": ("prob", 0.25, None),
        "quiet": ("lin", 0.0, 0.35),
        "busy_floor": ("lin", 0.15, 0.9),
        "knots": ("int", 3, 8),
    },
    "solar_power": {
        "fine_day": ("prob", 0.6522, None),
        "day_fraction": ("lin", 0.3424, 0.4944),
        "power": ("lin", 0.6, 1.3),
        "clipped": ("prob", 0.1805, None),
        "capacity": ("lin", 0.671, 0.8646),
        "cloud_jitter": ("lin", 0.0, 0.2),
        "jitter_tau": ("log", 10, 40),
        "clear_a": ("lin", 3.2285, 7.7898),
        "clear_b": ("lin", 0.7335, 1.6458),
        "cloud_depth": ("lin", 0.5, 0.95),
        "cloud_tau": ("log", 3, 20),
        "cloud_share": ("lin", 0.1101, 0.4824),
        "ripple": ("log", 0.0037, 0.0169),
        "levels": ("log", 203.7036, 1054.2617),
    },
}


def _knob(rng, family, name):
    """One draw of a tunable knob of `family` (see KNOBS)."""
    kind, low, high = KNOBS[family][name]
    if kind == "log":
        return _log_uniform(rng, low, high)
    if kind == "lin":
        return float(rng.uniform(low, high))
    if kind == "prob":
        return bool(rng.random() < low)
    return int(rng.integers(int(low), int(high) + 1))


def _day_profile(rng, block, quiet, busy_floor, knots):
    """A day's shape: an occupied block or knots, quiet at `quiet`, busy
    stretches between `busy_floor` and 1."""
    if block:
        profile = _block_profile(rng)
        profile["values"] = [quiet if v < 0.5 else v for v in profile["values"]]
        return profile
    positions = np.sort(rng.uniform(0, 1, knots))
    values = rng.uniform(busy_floor, 1.0, knots)
    values[int(rng.integers(knots))] = quiet
    return {
        "positions": positions.tolist(),
        "values": values.tolist(),
        "hold": bool(rng.random() < 0.55),
        "smoothing": float(rng.uniform(0.01, 0.2)),
    }


def _sample_metered_load(rng, rows):
    """A building's or a feeder's load as an electricity meter records it."""
    lengths = [p for p in METER_DAYS if p <= max(24.0, rows / 3)] or [min(METER_DAYS)]
    weights = np.array([METER_DAYS[p] for p in lengths])
    knob = {name: _knob(rng, "metered_load", name) for name in KNOBS["metered_load"]}
    return {
        "period": float(rng.choice(lengths, p=weights / weights.sum())),
        "offset": float(rng.uniform(0, 1)),
        "profile": _day_profile(
            rng, knob["block"], knob["quiet"], knob["busy_floor"], knob["knots"]
        ),
        # Night load against the day's full load.
        "base": knob["base"],
        "day_spread": knob["day_spread"],
        "rest_days": 2 if knob["weekend"] else 0,
        "rest_factor": knob["rest_factor"],
        "week_shift": int(rng.integers(7)),
        # Weather and occupancy move the whole level slowly.
        "drift": knob["drift"] if knob["drifting"] else 0.0,
        "drift_tau": knob["drift_tau"],
        # The fluctuation: a quick, mean-reverting, heavy-tailed process (the
        # load of many consumers), partly larger by day than by night.
        "noise": knob["noise"],
        "noise_tail": knob["noise_tail"],
        "noise_memory": knob["noise_memory"],
        "noise_with_load": knob["noise_with_load"],
        # The meter's resolution: levels over the usual span.
        "levels": knob["levels"],
        "load_gain": knob["load_gain"],
        "knobs": knob,
    }


def _sample_coarse_reading(rng, rows):
    """A slowly varying quantity read by a coarse instrument: a voltage on a
    1 V step, a frequency on 0.01 Hz, a temperature on 0.1 degree."""
    return {
        # The quantity: a mean-reverting wander, in its own spreads.
        "tau": _log_uniform(rng, 30, 3000),
        "fast": 0.0 if rng.random() < 0.75 else _log_uniform(rng, 0.02, 0.5),
        "fast_tau": _log_uniform(rng, 1, 20),
        # Sometimes the setpoint moves, or the quantity ramps.
        "moves": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 0.5, 6),
        "move_size": _log_uniform(rng, 0.3, 3),
        "ramp": 0.0
        if rng.random() < 0.8
        else float(rng.choice([-1, 1]) * rng.uniform(0.5, 4)),
        # Stored steps over the usual span, and the instrument's noise in steps.
        "levels": _log_uniform(rng, 3, 30),
        "dither": _log_uniform(rng, 0.02, 0.6),
        "load_gain": float(rng.uniform(0.0, 0.5)),
    }


# Day lengths of solar plants: 10-minute data is common, 5 and 15 minutes too.
SOLAR_DAYS = {144: 3.0, 96: 2.0, 288: 2.0, 48: 1.0, 24: 1.0}


def _sample_solar_power(rng, rows):
    """The output of a solar plant: arcs by day, nights at exactly zero."""
    knob = {name: _knob(rng, "solar_power", name) for name in KNOBS["solar_power"]}
    lengths = [p for p in SOLAR_DAYS if p <= max(24.0, rows / 3)] or [min(SOLAR_DAYS)]
    weights = np.array([SOLAR_DAYS[p] for p in lengths])
    period = float(rng.choice(lengths, p=weights / weights.sum()))
    if knob["fine_day"] and 144 <= max(24.0, rows / 3):
        period = 144.0  # 10-minute data, the common case of plant records.
    return {
        "period": period,
        "offset": float(rng.uniform(0, 1)),
        "day_fraction": knob["day_fraction"],
        # Broad days: a low exponent gives the flat-topped arc of a plant.
        "power": knob["power"],
        # Inverters cap the output at a share of the clear-sky peak.
        "capacity": knob["capacity"] if knob["clipped"] else 0.0,
        # Under clouds the output jumps about; on clear days it is smooth.
        "cloud_jitter": knob["cloud_jitter"],
        "jitter_tau": knob["jitter_tau"],
        # Clear and overcast days (beta law of the day's clearness).
        "clear": [knob["clear_a"], knob["clear_b"]],
        # Passing clouds within a day: dips that come and go.
        "cloud_depth": knob["cloud_depth"],
        "cloud_tau": knob["cloud_tau"],
        "cloud_share": knob["cloud_share"],
        # A small smooth fluctuation: no two clear days are the same.
        "ripple": knob["ripple"],
        "levels": knob["levels"],
        "knobs": knob,
    }


def _sample_battery_cycler(rng):
    """A cell on a cycler running a CC-CV protocol, over and over: discharge
    at constant current (in one or two steps) to the lower voltage, rest,
    charge at constant current to the upper voltage, hold that voltage while
    the current tapers, rest. The table records the current or the voltage.
    Currents in units of the charge current, durations in rows."""
    two_steps = bool(rng.random() < 0.35)
    return {
        "channel": str(rng.choice(["current", "voltage"])),
        # Capacity: rows of charging at the charge current.
        "capacity": _log_uniform(rng, 120, 450),
        "discharge": float(rng.choice([1.0, 1.5, 2.0, 3.0])),
        "second_step": float(rng.uniform(0.3, 0.6)) if two_steps else 0.0,
        "step_share": float(rng.uniform(0.3, 0.7)),
        "rest_after_discharge": _log_uniform(rng, 3, 80),
        "rest_after_charge": _log_uniform(rng, 10, 200),
        "taper": _log_uniform(rng, 8, 60),
        "cutoff": _log_uniform(rng, 0.02, 0.1),
        "upper": float(rng.uniform(4.1, 4.25)),
        "lower": float(rng.uniform(2.5, 3.0)),
        # Internal resistance and the slower polarisation, volts per unit current.
        "resistance": _log_uniform(rng, 0.02, 0.12),
        "polarisation": _log_uniform(rng, 0.02, 0.15),
        "polarisation_tau": _log_uniform(rng, 3, 40),
        "start": float(rng.random()),
        "noise": _log_uniform(rng, 1e-4, 3e-3),
        # A cycler logs at irregular moments; the table joins its readings
        # by straight lines (mean rows between readings), or every row is a
        # reading stored at the logger's resolution.
        "logged": _log_uniform(rng, 1.5, 6) if rng.random() < 0.7 else 0.0,
        "load_gain": float(rng.uniform(0, 0.3)),
    }


def _open_circuit(soc, lower, upper):
    """The cell's open-circuit voltage: a steep knee when nearly empty, a
    gentle plateau, a rise towards full."""
    soc = np.maximum(soc, 0.0)
    # Just under the upper voltage when full; beyond full it climbs on.
    plateau = 3.55 + (upper - 3.6) * (0.75 * soc + 0.25 * soc**4)
    knee = (3.55 - lower + 0.2) * np.exp(-soc / 0.05)
    return plateau - knee


def _battery_cycler(spec, drive, rng, parts):
    length = len(drive)
    lower, upper = spec["lower"], spec["upper"]
    capacity = spec["capacity"]
    r0, r1 = spec["resistance"], spec["polarisation"]
    decay = math.exp(-1 / spec["polarisation_tau"])
    taper = math.exp(-1 / spec["taper"])
    current = np.zeros(length)
    voltage = np.zeros(length)
    # Start somewhere in the protocol: discharging, charging or at rest.
    state = ["discharge", "charge", "rest_after_charge"][int(spec["start"] * 3)]
    soc = {"discharge": 0.9, "charge": 0.1, "rest_after_charge": 1.0}[state]
    elapsed, amps, lag = 0, 0.0, 0.0
    load_gain = 0.0 if spec.get("logged") else spec["load_gain"]
    for i in range(length):
        load = min(3.0, max(0.3, drive[i])) ** load_gain
        if state == "discharge":
            amps = -spec["discharge"] * load
            if spec["second_step"] and soc < spec["step_share"]:
                amps *= spec["second_step"]
        elif state == "charge":
            amps = 1.0
        elif state == "hold":
            amps *= taper
        else:
            amps = 0.0
        soc += amps / capacity
        lag = decay * lag + (1 - decay) * r1 * amps
        volts = float(_open_circuit(soc, lower, upper)) + r0 * amps + lag
        if state == "hold":
            volts = upper
        current[i], voltage[i] = amps, volts
        elapsed += 1
        # The protocol moves on when its condition is met.
        if state == "discharge" and (volts <= lower or soc <= 0.0):
            state, elapsed = "rest_after_discharge", 0
        elif (
            state == "rest_after_discharge" and elapsed >= spec["rest_after_discharge"]
        ):
            state, elapsed = "charge", 0
        elif state == "charge" and volts >= upper:
            state, elapsed = "hold", 0
        elif state == "hold" and amps <= spec["cutoff"]:
            state, elapsed = "rest_after_charge", 0
        elif state == "rest_after_charge" and elapsed >= spec["rest_after_charge"]:
            state, elapsed = "discharge", 0
    parts["driver"] = current.copy()
    if spec["channel"] == "current":
        value, scale, exact = current, spec["discharge"], current == 0
    else:
        value, scale = voltage, 1.0
        exact = voltage == upper
    # Slow measurement error, none while the cycler holds a set value
    # exactly (no current at rest, the upper voltage while it tapers).
    error = spec["noise"] * scale * _wander(rng, length, 20, 1.0)
    value = np.where(exact, value, value + error)
    if spec.get("logged"):
        # Readings at irregular moments joined by straight lines. The
        # protocol then ignores the demand (load_gain 0), so later demand
        # never reaches earlier rows.
        gaps = 1 + rng.geometric(1 / spec["logged"], length)
        kept = np.cumsum(gaps) - gaps[0]
        kept = kept[kept < length]
        if kept[-1] != length - 1:
            kept = np.append(kept, length - 1)
        value = np.interp(np.arange(length), kept, value[kept])
    return value


def _sample_pressure_switch(rng):
    """A compressed-air receiver on a pressure switch: the air is drawn off
    at a steady rate until the pressure reaches the lower limit, the
    compressor then loads and fills it, steeply at first, up to the upper
    limit, and unloads, running on idle for a while before it stops. The
    table records the receiver's pressure, the loading line (pressure while
    loading, zero otherwise), the unloaded line (pressure while unloaded,
    zero while loading), the motor current, or the drain valve's spikes."""
    low = float(rng.uniform(5.0, 9.0))
    return {
        "channel": str(
            rng.choice(
                ["pressure", "loading", "unloaded", "motor", "drain"],
                p=[0.35, 0.15, 0.15, 0.25, 0.1],
            )
        ),
        "low": low,
        "high": low + float(rng.uniform(0.8, 2.5)),
        "drain_rows": _log_uniform(rng, 40, 500),
        # Filling takes a small share of the drain time.
        "fill_share": _log_uniform(rng, 0.03, 0.3),
        # How sharply the fill slows near the top (0: a straight rise).
        "fill_bend": float(rng.uniform(0, 2)),
        # A steady draw (an exactly straight drain) or a wandering one.
        "drain_wander": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 0.01, 0.2),
        "run_on": _log_uniform(rng, 1, 120),
        "motor_load": float(rng.uniform(4, 8)),
        "motor_idle": float(rng.uniform(0.4, 0.75)),
        "drain_spike": float(rng.uniform(0.5, 4)),
        "drain_chance": float(rng.uniform(0.2, 1.0)),
        "start": float(rng.random()),
        "noise": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 1e-3, 1e-2),
        "load_gain": 0.0 if rng.random() < 0.4 else float(rng.uniform(0, 0.8)),
        "levels_stored": _log_uniform(rng, 200, 3000),
    }


def _pressure_switch(spec, drive, rng, parts):
    length = len(drive)
    low, high = spec["low"], spec["high"]
    span = high - low
    drain = span / spec["drain_rows"]
    fill = span / (spec["drain_rows"] * spec["fill_share"])
    bend = spec["fill_bend"]
    wander = np.exp(spec["drain_wander"] * _wander(rng, length, 200, 1.0))
    pressure = np.empty(length)
    loading = np.zeros(length, dtype=bool)
    motor = np.zeros(length)
    spikes = np.zeros(length)
    # Drawn up front, so the random stream does not depend on the path.
    spike_draw = rng.random(length)
    spike_size = spec["drain_spike"] * rng.lognormal(0, 0.4, length)
    noise = spec["noise"] * rng.normal(size=length)
    level = low + span * spec["start"]
    filling = False
    idle_left = 0.0
    for i in range(length):
        use = drain * wander[i] * min(3.0, max(0.3, drive[i])) ** spec["load_gain"]
        if filling:
            # Steep at first, slower as the receiver fills; it always gains.
            rise = fill * (1 + bend) * math.exp(-bend * (level - low) / span)
            level += max(rise, 1.5 * use) - use
            if level >= high:
                filling = False
                idle_left = spec["run_on"]
                if spike_draw[i] < spec["drain_chance"]:
                    spikes[i] = spike_size[i]
        else:
            level -= use
            if level <= low:
                filling = True
        pressure[i] = level
        loading[i] = filling
        if filling:
            motor[i] = spec["motor_load"]
        elif idle_left > 0:
            motor[i] = spec["motor_load"] * spec["motor_idle"]
            idle_left -= 1
    parts["driver"] = pressure.copy()
    channel = spec["channel"]
    if channel == "pressure":
        return pressure + span * noise
    if channel == "loading":
        return np.where(loading, pressure + span * noise, 0.0)
    if channel == "unloaded":
        return np.where(loading, 0.0, pressure + span * noise)
    if channel == "motor":
        return np.where(motor > 0, motor * (1 + 2 * noise), 0.0)
    return spikes


def _sample_vibration(rng):
    """A vibration sensor on a rotating machine (accelerometer at kHz rates):
    stationary around zero, with no slow part. Structural resonances rung by
    broadband noise and by the impacts of a bearing fault, plus tones of the
    shaft speed and its harmonics. Frequencies in cycles per sample.

    Three kinds: a ringing structure (a smooth, narrow-band oscillation), a
    hum (the shaft tone over broadband noise), and anything between."""
    kind = str(rng.choice(["ring", "hum", "mixed"], p=[0.45, 0.35, 0.2]))
    resonances = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
    if kind == "ring":
        centre, width = (0.03, 0.15), (0.08, 0.4)
        tone_share = 0.0 if rng.random() < 0.6 else float(rng.uniform(0, 0.3))
        white = (0.005, 0.1)
    elif kind == "hum":
        centre, width = (0.1, 0.35), (0.3, 0.8)
        tone_share = float(rng.uniform(0.6, 0.98))
        white = (0.1, 1.0)
    else:
        centre, width = (0.02, 0.3), (0.08, 0.6)
        tone_share = 0.0 if rng.random() < 0.4 else float(rng.uniform(0.05, 0.95))
        white = (0.01, 1.5)
    return {
        "kind": kind,
        "resonance": [_log_uniform(rng, *centre) for _ in range(resonances)],
        # Bandwidth relative to the centre: a sharp ring or a broad hump.
        "bandwidth": [_log_uniform(rng, *width) for _ in range(resonances)],
        "resonance_weight": [float(w) for w in rng.dirichlet(np.ones(resonances))],
        "shaft": _log_uniform(rng, 0.004, 0.12),
        # Share of the power in the shaft tones.
        "tone_share": tone_share,
        "harmonics": [1.0]
        + [float(rng.uniform(0, 1) ** 2) for _ in range(int(rng.integers(0, 4)))],
        "speed_wobble": _log_uniform(rng, 1e-5, 3e-3),
        # Impacts of a defect, once per pass of a roller over it.
        "impact_share": 0.0
        if kind == "hum" or rng.random() < 0.6
        else float(rng.uniform(0.1, 0.6)),
        "impact_period": _log_uniform(rng, 6, 120),
        "impact_jitter": _log_uniform(rng, 0.002, 0.05),
        "white_share": _log_uniform(rng, *white),
        "load_gain": float(rng.uniform(0, 0.5)),
        # A 16-bit converter over the sensor's range: hundreds to thousands
        # of steps across the readings.
        "levels_stored": _log_uniform(rng, 400, 8000),
    }


def _resonator(signal, centre, bandwidth):
    """A lightly damped second-order mode rung by `signal`, unit gain at centre."""
    radius = math.exp(-math.pi * max(1e-4, centre * bandwidth))
    angle = 2 * math.pi * centre
    a = [1.0, -2 * radius * math.cos(angle), radius**2]
    rung = lfilter([1.0], a, signal)
    return rung / max(1e-9, float(np.std(rung[len(rung) // 4 :]) or 1.0))


def _sample_rig_cycle(rng, rows):
    """A test rig or a press running one fixed program: every cycle on the
    same clock, with noise on every phase, spikes when a phase starts, and a
    slow drift underneath (oil warming, wear)."""
    spec = _sample_program_cycle(rng, rows)
    longest = max(24.0, min(1000.0, rows / 1.5))
    spec.update(
        period=float(round(rng.uniform(min(200.0, longest / 2), longest))),
        exact=True,
        timing_jitter=0.0,
        level_jitter=0.0 if rng.random() < 0.5 else _log_uniform(rng, 0.002, 0.03),
        pause_chance=0.0,
        load_gain=0.0,
        noise=_log_uniform(rng, 0.02, 0.15),
        # A rig steps between set points and settles; it does not ramp.
        transitions=[
            str(rng.choice(["step", "settle"], p=[0.6, 0.4])) for _ in spec["levels"]
        ],
        noise_memory=0.0,
        noise_with_level=bool(rng.random() < 0.8),
        rest_quiet=bool(rng.random() < 0.7),
        spike=[
            float(rng.uniform(0.3, 3.0)) if rng.random() < 0.6 else 0.0
            for _ in spec["levels"]
        ],
        # Sensor noise through a transmitter: two first-order stages.
        noise_smoothing=_log_uniform(rng, 0.7, 3.0),
    )
    spec.update(
        drift=_log_uniform(rng, 0.005, 0.05),
        drift_tau=_log_uniform(rng, 100, 2000),
        levels_stored=_log_uniform(rng, 300, 5000),
    )
    return spec


def _sample_empirical_profile(rng, rows):
    """A new series from the statistical description of a real record: an
    entry of the empirical bank, its numbers jittered."""
    bank = empirical_bank()
    entry = int(rng.integers(len(bank["period"])))

    def jitter(spread):
        return float(rng.lognormal(0.0, spread))

    levels = float(bank["levels"][entry])
    return {
        "entry": entry,
        "phase": float(rng.uniform(0, 1)),
        "profile_gain": jitter(0.1),
        "noise_gain": jitter(0.15),
        # A steeper or flatter spectrum: power x frequency ** tilt.
        "tilt": float(rng.normal(0.0, 0.15)),
        "rank_map": bool(rng.random() < 0.9),
        "step_map": bool(rng.random() < 0.7),
        "phase_map": bool(rng.random() < 0.8),
        "holds": bool(rng.random() < 0.9),
        "slope_gain": float(rng.choice([-1.0, 1.0], p=[0.3, 0.7]) * jitter(0.3)),
        "spread_gain": jitter(0.05),
        # The stored resolution of the record, a little coarser or finer.
        "levels": levels * jitter(0.2) if levels > 0 else 0.0,
        "load_gain": float(rng.uniform(0.0, 0.3)),
    }


def sample_companion(rng, spec):
    """A second sensor on what drives the pattern: its own gain, delay and noise.

    It shares the cause of the target, not the target's noise, as two
    instruments of one unit do.
    """
    spread = DRIVER_SPREAD[spec["family"]]
    if spec["family"] == "counts":
        spread = spec["rate"] ** 0.5 + 0.3 * spec["rate"]
    return {
        "gain": float(rng.choice([-1, 1], p=[0.25, 0.75]) * _log_uniform(rng, 0.3, 3)),
        "lag": int(rng.choice([0, 0, 0, 1, 2, 4, 8])),
        "tau": 0.0 if rng.random() < 0.5 else _log_uniform(rng, 1, 30),
        "noise": spread * _log_uniform(rng, 0.03, 1.0),
        "noise_memory": 0.0
        if rng.random() < 0.4
        else float(1 - _log_uniform(rng, 0.01, 0.6)),
    }


def companion_signal(companion, driver, rng):
    """The second sensor's reading of the driver; causal, like the driver."""
    length = len(driver)
    value = driver
    if companion["lag"]:
        lag = companion["lag"]
        value = np.concatenate([np.full(lag, value[0]), value[:-lag]])
    if companion["tau"]:
        alpha = 1 - math.exp(-1 / companion["tau"])
        value = lfilter([alpha], [1.0, alpha - 1], value - value[0]) + value[0]
    noise = rng.normal(size=length)
    if companion["noise_memory"]:
        memory = companion["noise_memory"]
        noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    return companion["gain"] * (value + companion["noise"] * noise)


def simulate_pattern(spec, drive, rng):
    """(signal, driver) over the full simulated clock; the driver may be None."""
    family = spec["family"]
    simulate = {
        "held_value": _held_value,
        "daily_load": _daily_load,
        "daylight": _daylight,
        "duty_cycle": _duty_cycle,
        "random_walk": _random_walk,
        "smooth_drift": _smooth_drift,
        "counts": _counts,
        "staircase": _staircase,
        "oscillation": _oscillation,
        "resource_use": _resource_use,
        "program_cycle": _program_cycle,
        "setpoint_schedule": _setpoint_schedule,
        "metered_load": _metered_load,
        "coarse_reading": _coarse_reading,
        "solar_power": _solar_power,
        "rig_cycle": _rig_cycle,
        "seasonal_meter": simulate_meter,
        "cycle_counter": _cycle_counter,
        "battery_cycler": _battery_cycler,
        "pressure_switch": _pressure_switch,
        "vibration": _vibration,
        "empirical_profile": _empirical_profile,
    }
    if family not in simulate:
        raise ValueError(f"Unknown operational pattern: {family}")
    parts = {}
    value = simulate[family](spec, np.asarray(drive, dtype=float), rng, parts)
    return value, parts.get("driver")


def _dwell_path(rng, length, mean, spread, levels):
    """A value that holds and then moves; `levels(count)` gives the values."""
    count = int(length / max(1.0, mean) * 3) + 8
    dwells = np.maximum(1, rng.lognormal(np.log(mean), spread, count)).astype(int)
    starts = np.concatenate([[0], np.cumsum(dwells)])
    while starts[-1] < length:  # Short dwells drawn by chance: extend.
        more = np.maximum(1, rng.lognormal(np.log(mean), spread, count)).astype(int)
        starts = np.concatenate([starts, starts[-1] + np.cumsum(more)])
    starts = starts[starts < length]
    index = np.searchsorted(starts, np.arange(length), side="right") - 1
    return levels(len(starts))[index], starts


def _held_value(spec, drive, rng, parts):
    length = len(drive)
    noise = (
        rng.standard_t(spec["tail"], length)
        / math.sqrt(spec["tail"] / (spec["tail"] - 2))
        if spec["tail"]
        else _noise(spec, rng, length)
    )
    if spec["memory"]:
        memory = spec["memory"]
        noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    level = np.zeros(length)
    if spec["moves"]:
        size = spec["move_size"]
        if spec["recipe"]:
            options = rng.uniform(-size, size, spec["recipe"])

            def levels(count):
                return options[rng.integers(0, len(options), count)]
        else:

            def levels(count):
                return np.cumsum(rng.normal(0, size / 2, count))

        level, _ = _dwell_path(rng, length, 500 / spec["moves"], 0.8, levels)
        if spec["settle"]:
            alpha = 1 - math.exp(-1 / spec["settle"])
            level = lfilter([alpha], [1.0, alpha - 1], level - level[0]) + level[0]
    if spec["drift"]:
        level = level + _wander(rng, length, spec["drift_tau"], spec["drift"])
    parts["driver"] = level + spec["load_gain"] * (drive - 1)
    value = parts["driver"] + noise
    if spec["spikes"]:
        hits = rng.random(length) < spec["spikes"]
        value = value + hits * spec["spike_size"] * rng.uniform(0.5, 1.0, length)
    if spec["levels"]:
        step = 6.0 / spec["levels"]
        value = step * np.round(value / step)
    return value


def _cycle_position(spec, length):
    position = np.arange(length) / spec["period"] + spec["offset"]
    return position % 1.0, np.floor(position).astype(int)


def _daily_load(spec, drive, rng, parts):
    length = len(drive)
    within, day = _cycle_position(spec, length)
    shape = _profile_values(spec["profile"])
    load = shape[(within * len(shape)).astype(int)]
    size = _per_cycle(rng, day, spec["day_spread"])
    if spec["rest_days"]:
        resting = (day + spec["week_shift"]) % spec["week"] < spec["rest_days"]
        size = np.where(resting, size * spec["rest_factor"], size)
    value = spec["base"] + load * size * drive
    if spec["level_wander"]:
        value = value * np.exp(
            _wander(rng, length, spec["level_tau"], spec["level_wander"])
        )
    parts["driver"] = value
    noise = _noise(spec, rng, length)
    if spec["noise_memory"]:
        memory = spec["noise_memory"]
        noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    scale = spec["noise"] * (0.15 + load if spec["noise_with_load"] else 1.0)
    return value + scale * noise


def _daylight(spec, drive, rng, parts):
    length = len(drive)
    within, day = _cycle_position(spec, length)
    light = within < spec["day_fraction"]
    progress = np.clip(within / spec["day_fraction"], 0, 1) ** (1 + spec["skew"])
    arc = np.sin(np.pi * progress) ** spec["power"]
    day = day - day.min()
    clear = rng.beta(spec["clear"][0], spec["clear"][1], int(day.max()) + 1)[day]
    cloud = 1 / (1 + np.exp(-2 * _wander(rng, length, spec["cloud_tau"], 1.0)))
    season = 1 + spec["season"] * np.arange(length) / max(1, length - 1)
    parts["driver"] = arc * clear * season
    value = arc * clear * (1 - spec["cloud_depth"] * cloud) * season * drive
    if spec["noise"]:
        value = value + spec["noise"] * rng.normal(size=length)
    # Night, and whatever the noise pushed below it, is exactly zero.
    return np.where(light, np.maximum(value, 0.0), 0.0)


def _duty_cycle(spec, drive, rng, parts):
    length = len(drive)
    value = np.zeros(length)
    # Drawn before the cycles: their number depends on the demand, and a later
    # demand must not change the noise of an earlier point.
    ripple = spec["ripple"] * _noise(spec, rng, length)
    idle = spec["idle_noise"] * rng.normal(size=length)
    position, on, current = 0, bool(rng.random() < 0.5), 0.0
    running = np.zeros(length)
    while position < length:
        # More demand, shorter rests; read when the rest begins.
        demand = float(np.clip(drive[position], 0.3, 3.0))
        mean = spec["on_time"] if on else spec["off_time"] / demand
        duration = max(1, int(rng.lognormal(np.log(mean), spec["jitter"])))
        stop = min(length, position + duration)
        steps = np.arange(1, stop - position + 1)
        target = (1 + rng.normal(0, spec["level_spread"])) if on else 0.0
        if spec["form"] == "charge":
            tau = spec["tau_on"] if on else spec["tau_off"]
            part = target + (current - target) * np.exp(-steps / tau)
        else:
            part = np.full(len(steps), target)
            if on:
                part = part * (1 + spec["droop"] * steps / len(steps))
                part = part + spec["inrush"] * spec["inrush_decay"] ** (steps - 1)
            if spec["rise"]:
                edge = np.minimum(1.0, steps / (spec["rise"] + 1))
                part = current + (part - current) * edge
        value[position:stop] = part
        running[position:stop] = float(on)
        current, position, on = float(part[-1]), stop, not on
    parts["driver"] = running
    return value + (value > 0.05) * ripple + idle


def walk_steps(law, shape, rng, length):
    """Independent changes with mean zero; `shape` in 0..1 sets the law's form."""
    if law == "normal":
        return rng.normal(size=length)
    if law == "student_t":
        return rng.standard_t(2.5 + 10 * shape, size=length)
    if law == "laplace":
        return rng.laplace(size=length)
    if law == "uniform":
        return rng.uniform(-1, 1, size=length)
    if law == "two_point":
        # Up with one chance and down with the other, sized to cancel out.
        chance = 0.15 + 0.7 * shape
        return np.where(rng.random(length) < chance, 1 - chance, -chance)
    if law == "gamma":
        form = 0.3 + 4 * shape
        return rng.gamma(form, size=length) - form
    if law == "poisson":
        rate = 0.2 + 8 * shape
        return rng.poisson(rate, size=length) - rate
    if law == "jumps":
        # Small changes, and now and then a large one.
        large = rng.random(length) < 0.01 + 0.07 * shape
        return rng.normal(size=length) * np.where(large, 8.0, 1.0)
    if law == "lazy":
        # Most of the time nothing changes.
        moving = rng.random(length) < 0.1 + 0.6 * shape
        return moving * rng.choice([-1.0, 1.0], size=length)
    if law == "two_sizes":
        return rng.normal(size=length) + rng.choice([-1, 1], size=length) * (
            1 + 3 * shape
        )
    raise ValueError(f"Unknown random-walk law: {law}")


def _random_walk(spec, drive, rng, parts):
    length = len(drive)
    steps = spec["sign"] * walk_steps(spec["law"], spec["shape"], rng, length)
    if spec["volatility"] == "regime":
        late = np.arange(length) >= spec["volatility_position"] * length
        steps = steps * np.exp(spec["volatility_change"] * late)
    elif spec["volatility"] == "wander":
        steps = steps * np.exp(_wander(rng, length, spec["volatility_tau"], 0.7))
    # About one unit of spread over the table for changes of unit size.
    return np.cumsum(steps) / math.sqrt(length)


def _smooth_drift(spec, drive, rng, parts):
    length = len(drive)
    value = np.zeros(length)
    for tau, scale in zip(spec["taus"], spec["scales"]):
        part = _wander(rng, length, tau, scale)
        if spec["smooth"]:
            alpha = 1 - math.exp(-4 / tau)
            part = lfilter([alpha], [1.0, alpha - 1], part - part[0]) + part[0]
        value += part
    if spec["program"]:
        # Knots of a ramp-and-hold program: a hold repeats the previous level.
        count = int(length / spec["segment"] * 3) + 8
        gaps = np.maximum(2, rng.lognormal(np.log(spec["segment"]), 0.6, count))
        knots = np.concatenate([[0], np.cumsum(gaps)])
        levels = rng.normal(0, spec["program_scale"], len(knots))
        hold = rng.random(len(knots)) < spec["hold_share"]
        for index in range(1, len(knots)):
            if hold[index]:
                levels[index] = levels[index - 1]
        value = value * 0.2 + np.interp(np.arange(length), knots, levels)
    load = 0.5 * (drive - 1)
    if spec["sparse"]:
        kept = np.arange(0, length, spec["sparse"])
        clock = np.arange(length)
        value = np.interp(clock, kept, value[kept])
        # The demand's part is joined one logging interval late, so that no
        # point depends on a demand that comes after it.
        load = np.interp(clock - spec["sparse"], kept, load[kept])
    value = value + load
    parts["driver"] = value
    if spec["noise"]:
        value = value + spec["noise"] * _noise(spec, rng, length)
    return value


def _counts(spec, drive, rng, parts):
    length = len(drive)
    rate = np.full(length, spec["rate"])
    if spec["profile"]:
        within, _ = _cycle_position(spec, length)
        shape = _profile_values(spec["profile"])
        rate = rate * (
            1 - spec["depth"] + spec["depth"] * shape[(within * len(shape)).astype(int)]
        )
    if spec["wander"]:
        rate = rate * np.exp(_wander(rng, length, spec["wander_tau"], spec["wander"]))
    rate = rate * np.clip(drive, 0.05, None) ** spec["load_power"]
    if spec["bursts"]:
        starts = np.flatnonzero(rng.random(length) < spec["bursts"])
        for start in starts:
            rate[start : start + spec["burst_length"]] *= spec["burst_size"]
    if spec["idle"]:
        rate = rate * (rng.random(length) >= spec["idle"])
    rate = np.minimum(rate, 1e6)
    parts["driver"] = rate
    if spec["clumping"]:
        clumping = spec["clumping"]
        return rng.negative_binomial(clumping, clumping / (clumping + rate)).astype(
            float
        )
    return rng.poisson(rate).astype(float)


def _staircase(spec, drive, rng, parts):
    length = len(drive)
    spread = spec["step_spread"]
    if spec["counter"]:

        def levels(count):
            return np.cumsum(rng.lognormal(0.0, spread, count))
    elif spec["recipe"]:
        options = rng.uniform(-2, 2, spec["recipe"])

        def levels(count):
            return options[rng.integers(0, len(options), count)]
    else:

        def levels(count):
            return np.cumsum(
                rng.normal(0, 1, count) * rng.lognormal(0.0, spread, count)
            )

    value, starts = _dwell_path(
        rng, length, spec["dwell"], spec["dwell_spread"], levels
    )
    if spec["ramp"] and len(starts) > 1:
        # Part of every dwell is spent moving to the new level.
        ends = np.concatenate([starts[1:], [length]])
        moving = ends - (spec["ramp"] * (ends - starts)).astype(int)
        knots = np.sort(np.concatenate([starts, np.maximum(moving, starts + 1)]))
        value = np.interp(
            np.arange(length), knots, value[np.minimum(knots, length - 1)]
        )
    value = value + 0.3 * (drive - 1)
    parts["driver"] = value
    if spec["noise"]:
        noise = _noise(spec, rng, length)
        if spec["noise_memory"]:
            memory = spec["noise_memory"]
            noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
        value = value + spec["noise"] * noise
    return value


def _oscillation(spec, drive, rng, parts):
    length = len(drive)
    speed = np.exp(
        _wander(rng, length, spec["wobble_tau"] * spec["period"], spec["wobble"])
    )
    position = np.cumsum(speed * np.clip(drive, 0.3, 3.0) ** 0.3) / spec["period"]
    within, cycle = position % 1.0, np.floor(position).astype(int)
    grid = np.arange(1024) / 1024
    if spec["kind"] == "harmonics":
        wave = sum(
            weight * np.sin(2 * np.pi * (order + 1) * grid + phase)
            for order, (weight, phase) in enumerate(
                zip(spec["harmonics"], spec["phases"])
            )
        )
    elif spec["kind"] == "pulse":
        wave = np.zeros(len(grid))
        for at, width, size in zip(
            spec["bump_at"], spec["bump_width"], spec["bump_size"]
        ):
            distance = (grid - at + 0.5) % 1 - 0.5
            wave += size * np.exp(-0.5 * (distance / width) ** 2)
    else:
        # A fast rise and a slow fall, or the reverse.
        rise = spec["skew"]
        wave = np.where(grid < rise, grid / rise, (1 - grid) / (1 - rise))
    spread = wave.std()
    wave = (wave - wave.mean()) / (spread if spread > 0 else 1.0)
    value = wave[(within * len(wave)).astype(int)]
    # Every random number is drawn for the whole clock, whatever the demand
    # makes of the number of cycles: a later demand cannot change the past.
    sizes = rng.lognormal(0.0, spec["size_spread"] or 1.0, length)
    size_wander = _wander(rng, length, 6 * spec["period"], spec["size_wander"] or 1.0)
    baseline = _wander(rng, length, 5 * spec["period"], spec["baseline"] or 1.0)
    noise = spec["noise"] * _noise(spec, rng, length)
    if spec["size_spread"]:
        value = value * sizes[np.clip(cycle - cycle[0], 0, length - 1)]
    if spec["size_wander"]:
        value = value * np.exp(size_wander)
    # The motion itself, as a second pickup on the same machine would see it.
    parts["driver"] = value
    if spec["baseline"]:
        value = value + baseline
    return value + noise


def _program_cycle(spec, drive, rng, parts):
    length = len(drive)
    period = spec["period"]
    levels = np.asarray(spec["levels"], dtype=float)
    count = len(levels)
    rest = float(levels.min())
    # Every random number first, for the whole clock: the demand decides how
    # many cycles there are, and a later demand must not change the past.
    most = int(length / period * 2) + 4
    timing = rng.lognormal(0.0, spec["timing_jitter"] or 1.0, most)
    level_shift = rng.normal(0.0, 1.0, (most, count))
    paused = rng.random(most) < spec["pause_chance"]
    pause = rng.lognormal(np.log(spec["pause_length"]), 0.5, most) * period
    noise = _noise(spec, rng, length)
    if spec.get("noise_smoothing"):
        alpha = 1 - math.exp(-1 / spec["noise_smoothing"])
        for _ in range(2):
            noise = lfilter([alpha], [1.0, alpha - 1], noise)
        noise = noise / max(1e-12, float(np.std(noise)))
    elif spec["noise_memory"]:
        memory = spec["noise_memory"]
        noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    # Where each cycle starts, how long it runs, the idle time after it, and
    # the demand it was started with (read when it starts: causal).
    if period == round(period):
        start = -float(round(spec["offset"] * period))
    else:
        start = -spec["offset"] * period
    starts, spans, scales = [], [], []
    for cycle in range(most):
        if start >= length:
            break
        span = period * (timing[cycle] if spec["timing_jitter"] else 1.0)
        where = int(min(length - 1, max(0, math.floor(start))))
        starts.append(start)
        spans.append(span)
        scales.append(float(np.clip(drive[where], 0.3, 3.0)) ** spec["load_gain"])
        start = start + span + (pause[cycle] if paused[cycle] else 0.0)
    starts, spans, scales = np.asarray(starts), np.asarray(spans), np.asarray(scales)
    time = np.arange(length)
    cycle = np.searchsorted(starts, time, side="right") - 1
    within = time - starts[cycle]
    resting = within >= spans[cycle]
    position = np.minimum(within / spans[cycle], 1.0 - 1e-12)
    # The level of every phase in every cycle: active phases follow demand.
    table = np.repeat(levels[None, :], len(starts), axis=0)
    if spec["level_jitter"]:
        table = table + spec["level_jitter"] * level_shift[: len(starts)]
        if spec.get("rest", -1) >= 0:
            table[:, spec["rest"]] = levels[spec["rest"]]
    table = rest + (table - rest) * scales[:, None]
    bounds = np.concatenate([[0.0], np.cumsum(spec["durations"])])
    bounds[-1] = 1.0
    phase = np.clip(np.searchsorted(bounds, position, side="right") - 1, 0, count - 1)
    target = table[cycle, phase]
    before = table[cycle, (phase - 1) % count]
    # Points since the phase began, and the phase's length in points.
    since = (position - bounds[phase]) * spans[cycle]
    extent = np.maximum((bounds[phase + 1] - bounds[phase]) * spans[cycle], 1e-9)
    kind = np.asarray(spec["transitions"])[phase]
    ramp = np.maximum(np.asarray(spec["ramp_share"])[phase] * extent, 1e-9)
    tau = np.asarray(spec["tau"])[phase]
    value = np.where(
        kind == "ramp",
        before + (target - before) * np.minimum(1.0, since / ramp),
        np.where(
            kind == "settle",
            target + (before - target) * np.exp(-since / tau),
            target,
        ),
    )
    # A spike when a working phase starts (inrush); never into the rest.
    spike = np.asarray(spec["spike"])[phase] * (kind == "step")
    spike = spike * (phase != spec.get("rest", -1))
    value = value + spike * (target - before) * spec["spike_decay"] ** np.floor(since)
    value = np.where(resting, rest, value)
    parts["driver"] = value
    if spec["noise"]:
        spread = max(1e-9, float(np.ptp(levels)))
        size = spec["noise"] * spread
        if spec["noise_with_level"]:
            size = size * (0.15 + np.abs(value - rest) / spread)
        if spec.get("rest_quiet") and spec.get("rest", -1) >= 0:
            # Off is off: the reading sits at the rest value without noise.
            off = resting | ((phase == spec["rest"]) & (value == rest))
            size = np.where(off, 0.0, size)
        value = value + size * noise
    return value


def _setpoint_schedule(spec, drive, rng, parts):
    length = len(drive)
    noise = _noise(spec, rng, length)
    if spec["noise_memory"]:
        memory = spec["noise_memory"]
        noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    span = min(length, spec["span"])
    time = np.arange(length, dtype=float)
    value = np.zeros(length)
    if spec["form"] == "slope":
        change = spec["sizes"][0]
        if spec["ramp"] == "whole":
            begin, end = length - span, length - 1
        elif spec["ramp"] == "then_hold":
            begin, end = length - span, length - spec["at"][0] * span
        else:
            begin, end = length - spec["at"][0] * span, length - 1
        value = change * np.clip((time - begin) / max(1.0, end - begin), 0.0, 1.0)
    else:
        for at, size, ramped in zip(
            spec["at"], spec["sizes"], spec["ramps"] or [False] * len(spec["at"])
        ):
            begin = length - at * span
            if ramped:
                width = max(1.0, spec["ramp_share"] * at * span / 2)
                value = value + size * np.clip((time - begin) / width, 0.0, 1.0)
            else:
                value = value + size * (time >= begin)
    parts["driver"] = value
    if spec["noise"]:
        value = value + spec["noise"] * noise
    return value


def _metered_load(spec, drive, rng, parts):
    length = len(drive)
    within, day = _cycle_position(spec, length)
    shape = _profile_values(spec["profile"])
    load = shape[(within * len(shape)).astype(int)]
    size = _per_cycle(rng, day, spec["day_spread"])
    if spec["rest_days"]:
        resting = (day + spec["week_shift"]) % 7 < spec["rest_days"]
        size = np.where(resting, size * spec["rest_factor"], size)
    level = np.exp(_wander(rng, length, spec["drift_tau"], spec["drift"] or 1.0))
    if not spec["drift"]:
        level = np.ones(length)
    demand = np.clip(drive, 0.3, 3.0) ** spec["load_gain"]
    value = level * demand * (spec["base"] + (1 - spec["base"]) * load * size)
    parts["driver"] = value
    tail = spec.get("noise_tail", 0.0)
    noise = (
        rng.standard_t(tail, length) / math.sqrt(tail / (tail - 2))
        if tail
        else rng.normal(size=length)
    )
    if spec.get("noise_memory"):
        memory = spec["noise_memory"]
        noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    share = spec.get("noise_with_load", 0.0)
    scale = (1 - share) + share * load * 2
    value = value + spec["noise"] * (1 - spec["base"]) * scale * noise
    # Stored at the meter's resolution by the causal model, in its units.
    return value


def _coarse_reading(spec, drive, rng, parts):
    length = len(drive)
    value = _wander(rng, length, spec["tau"], 1.0)
    fast = _wander(rng, length, spec["fast_tau"], 1.0)
    # Calm and busy stretches: the reading flickers more at some times.
    noise = _noise(spec, rng, length)
    if spec["fast"]:
        value = value + spec["fast"] * fast
    if spec["moves"]:

        def levels(count):
            return np.cumsum(rng.normal(0, spec["move_size"], count))

        value = value + _dwell_path(rng, length, 500 / spec["moves"], 0.8, levels)[0]
    if spec["ramp"]:
        value = value + spec["ramp"] * np.arange(length) / length
    # The instrument's step comes from the unit's own range, before the
    # demand is added: earlier readings never depend on later demand.
    low, high = np.percentile(value, [1, 99])
    step = (high - low) / spec["levels"] if high > low else 1.0
    value = value + spec["load_gain"] * (np.clip(drive, 0.3, 3.0) - 1)
    parts["driver"] = value
    # The instrument's noise; the causal model stores the reading in its units.
    return value + spec["dither"] * step * noise


def _solar_power(spec, drive, rng, parts):
    length = len(drive)
    within, day = _cycle_position(spec, length)
    light = within < spec["day_fraction"]
    arc = np.sin(np.pi * np.clip(within / spec["day_fraction"], 0, 1)) ** spec["power"]
    day = day - day.min()
    clear = rng.beta(spec["clear"][0], spec["clear"][1], int(day.max()) + 1)[day]
    # Clouds pass on some days more than others; a cloudy moment dips the output.
    # A smooth cloud cover: the further the wander above its threshold, the
    # deeper the dip; clouds swell and pass rather than flicker.
    # Smoothed twice: clouds swell and pass, the cover has no corners.
    cover = _wander(rng, length, spec["cloud_tau"], 1.0)
    alpha = 1 - math.exp(-1 / spec["cloud_tau"])
    cover = lfilter([alpha], [1.0, alpha - 1], cover - cover[0]) + cover[0]
    cover = cover / max(1e-9, float(np.std(cover)))
    threshold = float(np.quantile(rng.normal(size=1000), 1 - spec["cloud_share"]))
    shade = 1 / (1 + np.exp(-2.5 * (cover - threshold)))
    jitter = _wander(rng, length, spec.get("jitter_tau", 1.5), 1.0)
    dip = 1 - spec["cloud_depth"] * shade * (1 + spec.get("cloud_jitter", 0) * jitter)
    dip = np.clip(dip, 0.0, 1.0)
    ripple = _wander(rng, length, 40.0, spec["ripple"])
    value = arc * clear * dip * (1 + ripple)
    parts["driver"] = arc * clear
    if spec["capacity"]:
        value = np.minimum(value, spec["capacity"])
    return np.where(light, np.maximum(value, 0.0), 0.0)


def _rig_cycle(spec, drive, rng, parts):
    value = _program_cycle(spec, drive, rng, parts)
    spread = max(1e-9, float(np.ptp(spec["levels"])))
    return value + spec["drift"] * spread * _wander(
        rng, len(drive), spec["drift_tau"], 1.0
    )


def _rank_map(values, quantiles, levels):
    """Values mapped, by rank, onto a distribution given by its quantiles;
    equal values keep one value (a flat run stays flat)."""
    ordered = np.sort(values)
    rank = (
        np.searchsorted(ordered, values, "left")
        + np.searchsorted(ordered, values, "right")
    ) / (2 * len(values))
    return np.interp(rank, levels, quantiles)


def _phase_map(values, within, quantiles, levels):
    """Values mapped by rank within their phase of the cycle onto that
    phase's distribution, blended smoothly between neighbouring phases."""
    phases = len(quantiles)
    bins = np.minimum(phases - 1, (within * phases).astype(int))
    rank = np.empty(len(values))
    for b in range(phases):
        inside = np.flatnonzero(bins == b)
        if len(inside):
            ordered = np.sort(values[inside])
            rank[inside] = (
                np.searchsorted(ordered, values[inside], "left")
                + np.searchsorted(ordered, values[inside], "right")
            ) / (2 * len(inside))
    # The quantile function of every phase at each point's rank.
    position = rank * (len(levels) - 1)
    low = np.minimum(len(levels) - 2, position.astype(int))
    part = position - low
    # Each point between the centres of two neighbouring phases.
    place = within * phases - 0.5
    left = np.floor(place).astype(int)
    weight = place - left
    left, right = left % phases, (left + 1) % phases

    def at(phase):
        q = quantiles[phase]
        return (
            q[np.arange(len(values)), low] * (1 - part)
            + q[np.arange(len(values)), low + 1] * part
        )

    return at(left) * (1 - weight) + at(right) * weight


def _cycle_counter(spec, drive, rng, parts):
    """Integrate a metered current until cut-off and reset at the cycle boundary."""
    period = spec["period"]
    # Each run has its own duration and accumulated capacity.
    clock = np.arange(len(drive)) + period * spec["phase"]
    count = int(clock[-1] / (period * 0.85)) + 2
    durations = period * np.clip(rng.normal(1.0, 0.018, count), 0.85, 1.15)
    boundaries = np.r_[0, np.cumsum(durations)]
    cycle = np.searchsorted(boundaries[1:], clock, side="right")
    active = clock - boundaries[cycle] - spec["idle"] * durations[cycle]
    ramp = period * spec["ramp"]
    knee = ramp * (1 - spec["taper"])
    decay = np.maximum(0, active - knee) / (ramp - knee)
    cutoff = ramp if spec["discharge"] else period * rng.uniform(0.52, 0.60)
    rate = np.where((active > 0) & (active < cutoff), np.exp(-decay) / ramp, 0)
    rate *= rng.lognormal(0, 0.008, count)[cycle]
    rate *= np.clip(drive, 0.3, 3.0) ** spec["load_gain"]
    parts["driver"] = rate * period
    total = np.cumsum(rate * (1 + rng.normal(0, 0.0001, len(rate))))
    starts = np.r_[0, np.flatnonzero(np.diff(cycle)) + 1]
    offsets = np.r_[0, total[starts[1:] - 1]]
    return total - np.repeat(offsets, np.diff(np.r_[starts, len(total)]))


def _vibration(spec, drive, rng, parts):
    length = len(drive)
    # Broadband excitation, and impacts at the defect's passing period.
    excite = rng.normal(size=length)
    if spec["impact_share"]:
        period = spec["impact_period"]
        count = int(length / period) + 2
        times = np.cumsum(period * (1 + spec["impact_jitter"] * rng.normal(size=count)))
        times = times[(times >= 0) & (times < length)].astype(int)
        impacts = np.zeros(length)
        impacts[times] = rng.lognormal(0, 0.3, len(times))
        impacts /= max(1e-9, float(np.std(impacts)))
        share = spec["impact_share"]
        excite = math.sqrt(1 - share) * excite + math.sqrt(share) * impacts
    rung = sum(
        math.sqrt(w) * _resonator(excite, c, b)
        for c, b, w in zip(
            spec["resonance"], spec["bandwidth"], spec["resonance_weight"]
        )
    )
    rung = rung / max(1e-9, float(np.std(rung)))
    # Shaft tones: the speed wanders a little, the harmonics follow it.
    speed = spec["shaft"] * (1 + spec["speed_wobble"] * _wander(rng, length, 500, 1.0))
    angle = 2 * np.pi * np.cumsum(speed)
    tones = sum(
        a * np.sin((k + 1) * angle + rng.uniform(0, 2 * np.pi))
        for k, a in enumerate(spec["harmonics"])
    )
    tones = tones / max(1e-9, float(np.std(tones)))
    tone = spec["tone_share"]
    value = math.sqrt(1 - tone) * rung + math.sqrt(tone) * tones
    value = value + spec["white_share"] * rng.normal(size=length)
    # Harder running shakes more; the demand never moves the mean.
    level = np.clip(drive, 0.3, 3.0) ** spec["load_gain"]
    parts["driver"] = level.copy()
    return value * level


def _empirical_profile(spec, drive, rng, parts):
    """A spectral surrogate of a real record: its cycle, phase-locked, plus a
    remainder with its spectrum and random phases, rank-mapped onto its value
    distribution (a fresh series, not a copy)."""
    bank = empirical_bank()
    entry, length = spec["entry"], len(drive)
    # The remainder: white noise shaped by the record's spectrum.
    frequency = np.fft.rfftfreq(length)
    bins = bank["spectrum_bins"]
    centres = np.sqrt(bins[:-1] * bins[1:])
    known = np.isfinite(bank["spectrum"][entry])
    floor_frequency = np.maximum(frequency, centres[0])
    power = np.interp(
        np.log(floor_frequency),
        np.log(centres[known]),
        bank["spectrum"][entry][known],
    )
    power = power * floor_frequency ** spec["tilt"]
    power[0] = 0.0
    shaped = np.fft.irfft(
        np.fft.rfft(rng.normal(size=length)) * np.sqrt(power), n=length
    )
    shaped = shaped / max(1e-12, float(np.std(shaped)))
    value = spec["noise_gain"] * float(bank["remainder_sd"][entry]) * shaped
    period = float(bank["period"][entry])
    within = None
    if period >= 2:
        profile = bank["profiles"][bank["offsets"][entry] : bank["offsets"][entry + 1]]
        position = np.arange(length) / period + spec["phase"]
        within, cycle = position % 1.0, np.floor(position).astype(int)
        cycle = cycle - cycle.min()
        shape = np.interp(
            within * len(profile),
            np.arange(len(profile) + 1),
            np.r_[profile, profile[0]],
        )
        count = int(cycle.max()) + 1
        # Spreads measured on nearly flat cycles can be huge: capped.
        level = rng.normal(0.0, min(1.0, bank["cycle_level"][entry]), count)[cycle]
        size = np.exp(rng.normal(0.0, min(0.5, bank["cycle_size"][entry]), count))
        value = value + spec["profile_gain"] * shape * size[cycle] + level
    # The record's straight-line trend, its sign kept or turned.
    value = value + spec.get("slope_gain", 0.0) * float(bank["slope"][entry]) * (
        np.arange(length) - length / 2
    )
    by_phase = bank["phase_quantiles"][entry].astype(float)
    if spec.get("phase_map") and within is not None and np.isfinite(by_phase).all():
        # The record's values phase by phase: a night at its floor, a midday
        # spread wide.
        middle = float(np.median(bank["marginal"][entry]))
        by_phase = middle + spec["spread_gain"] * (by_phase - middle)
        value = _phase_map(value, within, by_phase, bank["phase_levels"])
    elif spec["rank_map"]:
        # The record's own value distribution, a little stretched or squeezed.
        marginal = bank["marginal"][entry].astype(float)
        middle = float(np.median(marginal))
        marginal = middle + spec["spread_gain"] * (marginal - middle)
        levels = bank["marginal_levels"]
        value = _rank_map(value, marginal, levels)
        if spec.get("step_map") and period < 2:
            # (Not for a record with a cycle: re-adding steps smears it.)
            # The record's own steps: rises against falls, stillness against
            # jumps; then its value distribution again.
            steps = _rank_map(
                np.diff(value), bank["increments"][entry].astype(float), levels
            )
            value = _rank_map(np.r_[0.0, np.cumsum(steps)], marginal, levels)
    # The repeats the series still lacks, counted before the demand is added
    # (so that earlier rows never depend on later demand).
    lacking = 0.0
    if spec.get("holds") and "hold_share" in bank:
        lacking = float(bank["hold_share"][entry]) - float(np.mean(np.diff(value) == 0))
    # The demand is added after the rank map: what has been recorded never
    # depends on later demand.
    value = value + spec["load_gain"] * (np.clip(drive, 0.3, 3.0) - 1)
    parts["driver"] = value.copy()
    if lacking >= 0.01:
        value = _holds(value, lacking, float(bank["hold_run"][entry]), rng)
    return value


def _holds(value, extra, run, rng):
    """Runs that repeat the previous reading, as the record's logger wrote
    them: a share `extra` of the rows, in runs of mean length `run` (causal:
    a repeat copies an earlier row)."""
    run = max(1.0, run)
    # Mean free stretch between repeats (a geometric draw adds one row).
    free = max(0.0, run * (1 - extra) / extra - 1)
    value = value.copy()
    i = int(rng.geometric(1 / (free + 1)))
    while i < len(value):
        length = int(rng.geometric(1 / run))
        value[i : i + length] = value[i - 1]
        i += length + int(rng.geometric(1 / (free + 1)))
    return value


def _resource_use(spec, drive, rng, parts):
    length = len(drive)
    noise = _noise(spec, rng, length)
    if spec["noise_memory"]:
        memory = spec["noise_memory"]
        noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    level = np.clip(drive, 0.05, None)
    if spec["profile"]:
        within, _ = _cycle_position(spec, length)
        shape = _profile_values(spec["profile"])
        level = level * (
            1 - spec["depth"] + spec["depth"] * shape[(within * len(shape)).astype(int)]
        )
    if spec["shifts"]:

        def levels(count):
            return np.exp(np.cumsum(rng.normal(0, spec["shift_size"], count)) * 0.5)

        level = level * _dwell_path(rng, length, 500 / spec["shifts"], 0.8, levels)[0]
    parts["driver"] = level
    # The busy envelope gives the noise a heavy tail, so the exponent is
    # bounded: a reading at most e^8 (about 3,000) times the usual level. Without
    # it about one table in 700 ran past 1e10 and some past 1e38.
    deviation = np.clip(spec["noise"] * noise, -RESOURCE_SWING, RESOURCE_SWING)
    value = level * np.exp(deviation - spec["noise"] ** 2 / 2)
    hits = rng.random(length) < spec["bursts"]
    sizes = spec["burst_size"] * (rng.pareto(spec["burst_tail"], length) + 0.3)
    burst = hits * sizes
    if spec["burst_decay"]:
        burst = lfilter([1.0], [1.0, -math.exp(-1 / spec["burst_decay"])], burst)
    value = value + burst
    if spec["idle_below"]:
        value = np.maximum(value - spec["idle_below"], 0.0)
    if spec["limit"]:
        value = np.minimum(value, spec["limit"])
    return value
