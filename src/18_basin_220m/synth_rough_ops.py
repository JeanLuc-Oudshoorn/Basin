"""Fast C-Speed Rough / Dynamic / Bursty Operational Telemetry Generator (`synth_rough_ops.py`).

Directly closes the 56-descriptor gap identified between our smooth synthetic streams
(`kernelsynth`, `synth_coupled`, `scm_350k`) and real high-entropy cyber-physical telemetry
(drone batteries under dynamic flight loads, switching power electronics, vibro-acoustic bearings):
  - High `turning_rate`, `permutation_entropy`, `crossing_rate`, `spectral_entropy`, `noise_share`
  - Non-periodic (`low season_acf`), bursty (`high lumpiness`, `kurtosis`), abrupt `level_shift`
  - Realistic multivariate coupling spectrum: strongly coupled load->voltage/thermal channels,
    partially coupled lagged channels, AND independent noisy/switching distractor channels.

Runs purely with vectorized NumPy + `scipy.signal.lfilter` (~0.3 ms/table -> zero DataLoader overhead!).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter


def _rc_filter(x: np.ndarray, tau: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-1.0 / max(tau, 0.5))
    a1 = 1.0 - alpha
    zi = np.array([a1 * x[0]], dtype=np.float64)
    y, _ = lfilter([alpha], [1.0, -a1], x, zi=zi)
    return y


def _ar1(
    rng: np.random.Generator, n: int, phi: float, scale: float = 1.0
) -> np.ndarray:
    eps = rng.normal(0.0, scale * np.sqrt(max(1.0 - phi * phi, 1e-4)), size=n)
    zi = np.array([phi * rng.normal(0.0, scale)], dtype=np.float64)
    y, _ = lfilter([1.0], [1.0, -phi], eps, zi=zi)
    return y


def _piecewise_mission_load(rng: np.random.Generator, n: int) -> np.ndarray:
    """Non-periodic random-duration piecewise load/throttle/current steps with heavy-tailed bursts."""
    load = np.zeros(n, dtype=np.float64)
    t = 0
    cur = rng.uniform(0.1, 0.6)
    while t < n:
        dur = int(np.exp(rng.uniform(np.log(8), np.log(max(24, n // 3)))))
        t_end = min(n, t + dur)
        # Occasional sudden load burst or idle plateau
        r = rng.random()
        if r < 0.25:
            cur = rng.uniform(0.0, 0.15)  # rest / hover / idle
        elif r < 0.65:
            cur = rng.uniform(0.3, 1.0)  # active load
        else:
            cur = rng.uniform(1.0, 2.5)  # high-power burst / climb / surge
        ramp = rng.uniform(-0.15, 0.15)
        seg = cur + ramp * np.linspace(0.0, 1.0, t_end - t)
        # Add high-frequency turbulence / switching jitter on load
        jitter = rng.normal(
            0.0, rng.uniform(0.02, 0.25) * (0.3 + abs(cur)), size=t_end - t
        )
        load[t:t_end] = np.maximum(0.0, seg + jitter)
        t = t_end
    return load


def _gen_dynamic_battery_mission(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Dynamic mission battery discharge: OCV(SoC) - I*R0 - V_rc1 - V_rc2 + sensor jitter + temp/current covs."""
    curr = _piecewise_mission_load(rng, length)
    # Slow stochastic state-of-charge depletion with occasional regen/charge pause
    cap = float(np.exp(rng.uniform(np.log(length * 0.4), np.log(length * 4.0))))
    soc = np.clip(rng.uniform(0.65, 1.0) - np.cumsum(curr) / cap, 0.02, 1.0)
    # Nonlinear Li-ion OCV curve (steep knee near low SoC)
    ocv = 3.0 + 1.15 * soc - 0.35 * np.exp(-12.0 * soc) + 0.12 * (soc**3)
    r0 = rng.uniform(0.06, 0.35)
    v_rc1 = _rc_filter(curr * rng.uniform(0.03, 0.20), tau=rng.uniform(3.0, 18.0))
    v_rc2 = _rc_filter(curr * rng.uniform(0.02, 0.15), tau=rng.uniform(25.0, 140.0))
    # Measurement roughness (gives realistic turning_rate & spectral_entropy!)
    noise_sd = rng.uniform(0.005, 0.08) * max(np.std(ocv - r0 * curr), 0.05)
    meas_noise = _ar1(rng, length, phi=rng.uniform(-0.35, 0.35), scale=noise_sd)
    volt = ocv - r0 * curr - v_rc1 - v_rc2 + meas_noise

    # Temperature rises slowly with I^2*R + ambient drift
    temp = (
        25.0
        + _rc_filter(curr * curr * rng.uniform(1.5, 8.0), tau=rng.uniform(30.0, 200.0))
        + _ar1(rng, length, 0.85, 0.2)
    )
    power = volt * curr + rng.normal(0.0, 0.05 * max(np.std(volt * curr), 1e-3), length)

    # Pick target (70% voltage, 20% current/power, 10% temp)
    u = rng.random()
    if u < 0.70:
        channels = [volt, curr, power, temp]
    elif u < 0.90:
        channels = [curr, volt, power, temp]
    else:
        channels = [temp, curr, volt, power]

    # Add extra telemetry channels (wind/altitude/vibration/noisy flight-controller channels!)
    while len(channels) < 1 + n_cov:
        kind = rng.random()
        if kind < 0.45:
            # Partially coupled noisy kinematic/load channel
            ch = rng.uniform(-1.0, 1.0) * _rc_filter(
                curr, tau=rng.uniform(1.0, 12.0)
            ) + _ar1(rng, length, rng.uniform(-0.2, 0.85), rng.uniform(0.3, 1.2))
        elif kind < 0.75:
            # Independent non-stationary flight/ambient disturbance (teaches covariate hedging!)
            ch = _piecewise_mission_load(rng, length) * rng.uniform(0.5, 2.0) + _ar1(
                rng, length, rng.uniform(0.0, 0.7), 0.3
            )
        else:
            # High-frequency broadband vibration/IMU jitter
            ch = _ar1(rng, length, rng.uniform(-0.5, 0.4), 1.0) * (
                0.4 + 0.6 * curr / (np.mean(curr) + 1e-3)
            )
        channels.append(ch)
    return np.stack(channels[: 1 + n_cov], axis=0)


def _gen_switching_burst_telemetry(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Power-electronics / relay / transistor stress: abrupt level shifts, ringing bursts, heteroskedastic lumpiness."""
    # Random Markov regime state (2 to 4 states, irregular dwell times)
    n_states = int(rng.integers(2, 5))
    state_lvls = rng.normal(0.0, 1.0, size=n_states)
    state_sds = np.exp(rng.uniform(np.log(0.03), np.log(0.8), size=n_states))
    t = 0
    st = int(rng.integers(0, n_states))
    state_seq = np.zeros(length, dtype=np.int32)
    while t < length:
        dwell = int(np.exp(rng.uniform(np.log(4), np.log(max(20, length // 4)))))
        t_end = min(length, t + dwell)
        state_seq[t:t_end] = st
        st = int(rng.integers(0, n_states))
        t = t_end

    lvl = state_lvls[state_seq]
    # Optional slow thermal/aging drift + ringing/overshoot at transitions
    edges = np.abs(np.diff(state_seq, prepend=state_seq[0])) > 0
    ring_w = rng.uniform(0.3, 1.8)
    ring_d = rng.uniform(0.6, 0.92)
    imp = np.where(
        edges, rng.choice([-1.0, 1.0], size=length) * rng.uniform(0.5, 2.5), 0.0
    )
    ring = lfilter([1.0], [1.0, -2.0 * ring_d * np.cos(ring_w), ring_d * ring_d], imp)
    drift = np.linspace(0.0, rng.normal(0.0, 0.8), length)
    # Heteroskedastic heavy-tailed noise (high kurtosis + lumpiness + turning_rate)
    t_df = rng.uniform(2.5, 8.0)
    raw_noise = rng.standard_t(t_df, size=length) / np.sqrt(t_df / (t_df - 2.0))
    noise = raw_noise * state_sds[state_seq]
    # Mix discrete quantized steps occasionally (ADC/relay behavior)
    y = lvl + 0.35 * ring + drift + noise
    if rng.random() < 0.25:
        q_step = max(np.std(y) * rng.uniform(0.02, 0.15), 1e-4)
        y = np.round(y / q_step) * q_step

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.45:
            # Coupled stress/gate/temperature channel with lag
            lag = int(rng.integers(0, 6))
            src = np.roll(lvl + 0.5 * ring, lag)
            src[:lag] = src[lag]
            ch = rng.uniform(-1.2, 1.2) * _rc_filter(
                src, tau=rng.uniform(1.0, 20.0)
            ) + _ar1(rng, length, rng.uniform(-0.3, 0.6), rng.uniform(0.15, 0.7))
        elif r < 0.75:
            # Coupled burst envelope + independent carrier
            ch = state_sds[state_seq] * rng.normal(0.0, 1.5, length) + _ar1(
                rng, length, rng.uniform(0.2, 0.9), 0.5
            )
        else:
            # Decoupled switching / noise channel (teaches robustness against noisy covariates!)
            ch = _ar1(rng, length, rng.uniform(-0.5, 0.7), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_broadband_machinery_envelope(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """High-entropy non-periodic bearing/milling/turbine telemetry: broadband ARMA + impulsive faults + load modulation."""
    # Broadband AR(2) + negative-lag MA roughness (high turning_rate, spectral_entropy, crossing_rate)
    r_pole = rng.uniform(0.15, 0.82)
    theta = rng.uniform(0.4, 2.6)
    eps = rng.normal(0.0, 1.0, size=length)
    broad = lfilter(
        [1.0, rng.uniform(-0.7, 0.7)],
        [1.0, -2.0 * r_pole * np.cos(theta), r_pole * r_pole],
        eps,
    )
    # Amplitude modulation by non-periodic operational speed/load + progressive wear ramp
    load_env = 0.5 + 0.8 * _rc_filter(
        _piecewise_mission_load(rng, length), tau=rng.uniform(5.0, 40.0)
    )
    wear = np.exp(np.linspace(0.0, rng.uniform(0.0, 1.2), length)) - 1.0
    # Sparse impact spikes (bearing spall / chatter bursts)
    p_spike = rng.uniform(0.003, 0.04)
    spikes = (rng.random(length) < p_spike) * rng.normal(
        0.0, rng.uniform(2.0, 5.0), length
    )
    y = broad * load_env + rng.uniform(0.0, 1.5) * wear + spikes
    # Optionally rectify/envelope (RMS vibration / acoustic emission)
    if rng.random() < 0.45:
        y = _rc_filter(np.abs(y), tau=rng.uniform(1.5, 8.0)) + rng.normal(
            0.0, 0.15 * np.std(y), length
        )

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.50:
            # Another sensor sharing load_env & wear with independent broadband carrier
            b2 = lfilter(
                [1.0], [1.0, -rng.uniform(-0.5, 0.7)], rng.normal(0.0, 1.0, length)
            )
            ch = (
                b2 * load_env
                + rng.uniform(-1.0, 1.0) * wear
                + rng.uniform(0.0, 0.6) * _rc_filter(np.abs(spikes), 3.0)
            )
        elif r < 0.80:
            # Speed/load/temperature covariate driving the modulation
            ch = load_env * rng.uniform(0.5, 2.0) + _ar1(
                rng, length, rng.uniform(0.2, 0.85), 0.25
            )
        else:
            # Unrelated high-entropy sensor noise
            ch = _ar1(rng, length, rng.uniform(-0.6, 0.5), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_discrete_edge_pwm_telemetry(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Sharp phase-locked discrete-edge telemetry: PWM/square waves, 2-4 step zigzags on trends, and multirate ZOH staircases."""
    t = np.arange(length, dtype=np.float64)
    mode = rng.random()
    if mode < 0.40:
        # Sharp periodic square / PWM / pulse train with random period, duty cycle, slow envelope drift & light noise
        period = int(rng.choice([4, 6, 8, 10, 12, 16, 20, 24, 32]))
        duty = float(rng.uniform(0.20, 0.80))
        phase = int(rng.integers(0, period))
        on = (((t + phase) % period) < max(1.0, round(period * duty))).astype(
            np.float64
        )
        hi = rng.uniform(1.5, 5.0) * (
            1.0
            + 0.15
            * np.sin(2.0 * np.pi * t / rng.uniform(200, 1200) + rng.uniform(0, 6.28))
        )
        lo = rng.uniform(-1.0, 1.0)
        y = lo + on * hi + rng.normal(0.0, rng.uniform(0.01, 0.12), length)
        driver = on
    elif mode < 0.72:
        # High-frequency 2-step / 3-step / 4-step zigzag or paired staircase riding on a smooth ramp/curve
        k = int(rng.choice([2, 3, 4]))
        phase = int(rng.integers(0, k))
        t_norm = np.linspace(0.0, 1.0, length)
        trend = (
            rng.uniform(-4.0, 4.0) * t_norm
            + rng.uniform(-2.0, 2.0) * (t_norm**2)
            + _rc_filter(rng.normal(0, 0.3, length), tau=rng.uniform(15, 60))
        )
        if rng.random() < 0.55:
            # Alternating zigzag (e.g., 2-step up/down on ramp)
            pattern = rng.normal(0.0, 1.0, size=k)
            pattern = (pattern - pattern.mean()) / max(np.std(pattern), 1e-6)
            osc = pattern[(np.arange(length) + phase) % k] * rng.uniform(0.25, 1.2)
            y = trend + osc + rng.normal(0.0, rng.uniform(0.01, 0.08), length)
        else:
            # k-step staircase hold of smooth curve
            idx = np.clip(phase + ((np.arange(length) - phase) // k) * k, 0, length - 1)
            y = trend[idx] + rng.normal(0.0, rng.uniform(0.0, 0.03), length)
        driver = trend
    else:
        # Multirate k-step Zero-Order-Hold staircase (k in 4..20) of drifting operational state (battery/BMS/thermal log)
        k = int(rng.choice([4, 5, 6, 8, 10, 12, 16, 20]))
        phase = int(rng.integers(0, k))
        base = np.cumsum(
            rng.normal(rng.uniform(-0.04, 0.04), rng.uniform(0.15, 0.5), length)
        )
        base = base + rng.uniform(0.5, 2.5) * np.sin(
            2.0 * np.pi * t / rng.uniform(80, 600) + rng.uniform(0, 6.28)
        )
        idx = np.clip(phase + ((np.arange(length) - phase) // k) * k, 0, length - 1)
        y = base[idx]
        driver = base

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.50:
            # Fast-rate continuous sensor coupled to the same physical driver
            ch = rng.uniform(-1.5, 1.5) * _rc_filter(
                driver, tau=rng.uniform(1.0, 12.0)
            ) + _ar1(rng, length, rng.uniform(0.2, 0.85), 0.2)
        elif r < 0.80:
            # Another slow-rate ZOH sensor (same or different hold rate!)
            kc = int(rng.choice([2, 4, 5, 8, 10, 16]))
            phc = int(rng.integers(0, kc))
            raw_c = rng.uniform(-1.0, 1.0) * driver + _ar1(rng, length, 0.8, 0.4)
            ic = np.clip(phc + ((np.arange(length) - phc) // kc) * kc, 0, length - 1)
            ch = raw_c[ic]
        else:
            ch = _ar1(rng, length, rng.uniform(-0.5, 0.7), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_onset_runaway_telemetry(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Failure-onset / amplitude-escape cyber-physical physics (std_fut >> std_ctx):
    (A) Quiet baseline breaking into sustained wave/burst near the end of context,
    (B) Growing-envelope oscillation (fatigue/flutter/delamination),
    (C) Calm plateau transitioning into accelerating power-law / exponential degradation.
    Teaches exact large-|z| amplitude preservation without over-damping back toward context mean!
    """
    t = np.arange(length, dtype=np.float64)
    ctx_est = max(64, length - 112)
    mode = rng.random()
    if mode < 0.45:
        # Quiet baseline -> sustained periodic wave ALREADY VISIBLY STARTED >=36 steps before horizon (0% calm32 trap!)
        lo_o = max(12, int(0.35 * ctx_est))
        hi_o = max(lo_o + 4, ctx_est - 36)
        onset = int(rng.uniform(lo_o, hi_o))
        base_noise = rng.normal(0.0, rng.uniform(0.0, 0.03), size=length)
        period = rng.uniform(12.0, 84.0)
        amp = rng.uniform(1.5, 6.0)
        w = 2.0 * np.pi / period
        dt = np.maximum(0.0, t - onset)
        ramp_len = rng.uniform(4.0, 14.0)
        env = np.where(
            t >= onset,
            np.minimum(1.0, dt / ramp_len)
            * (1.0 + rng.uniform(0.0, 0.25) * dt / max(length - onset, 1)),
            0.0,
        )
        wave = np.sin(w * dt) + rng.uniform(0.0, 0.35) * np.sin(
            2.0 * w * dt + rng.uniform(0, 6.28)
        )
        y = (
            base_noise
            + amp * env * wave
            + rng.normal(0.0, 0.03 * amp, size=length) * (t >= onset)
        )
        driver = env * wave
    elif mode < 0.75:
        # Smooth oscillation with realistic growing amplitude envelope across context -> horizon
        period = rng.uniform(14.0, 76.0)
        w = 2.0 * np.pi / period
        phase = rng.uniform(0.0, 2.0 * np.pi)
        growth = rng.uniform(0.7, 2.2)
        u_t = t / max(length - 1, 1)
        env = np.exp(growth * u_t)
        wave = np.sin(w * t + phase) + rng.uniform(-0.25, 0.25) * np.cos(
            2.0 * w * t + phase
        )
        y = env * wave + rng.normal(0.0, 0.03, size=length) * env
        driver = env * np.sin(w * t + phase)
    else:
        # Calm baseline -> visible sustained wear ramp (ALREADY underway >=36 steps before horizon -> 0% calm32 trap!)
        lo_o = max(12, int(0.35 * ctx_est))
        hi_o = max(lo_o + 4, ctx_est - 36)
        onset = int(rng.uniform(lo_o, hi_o))
        dt = np.maximum(0.0, t - onset) / max(length - onset, 1)
        pwr = rng.uniform(1.05, 1.65)
        sign = rng.choice([-1.0, 1.0])
        amp = rng.uniform(2.0, 6.5)
        y = _ar1(
            rng, length, rng.uniform(0.3, 0.85), rng.uniform(0.05, 0.25)
        ) + sign * amp * (dt**pwr)
        driver = sign * (dt**pwr)

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.50:
            ch = rng.uniform(-1.5, 1.5) * _rc_filter(
                driver, tau=rng.uniform(1.0, 12.0)
            ) + _ar1(rng, length, rng.uniform(0.1, 0.8), 0.25)
        elif r < 0.80:
            # Independent / weakly coupled operational load channel
            ch = _piecewise_mission_load(rng, length) + _ar1(
                rng, length, rng.uniform(-0.3, 0.7), 0.3
            )
        else:
            ch = _ar1(rng, length, rng.uniform(-0.4, 0.8), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def sample_rough_ops_table(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Return `(1 + n_cov, length)` float32 realistic high-entropy rough, discrete-edge & onset-runaway operational telemetry."""
    u = rng.random()
    if u < 0.28:
        arr = _gen_dynamic_battery_mission(rng, length, n_cov)
    elif u < 0.50:
        arr = _gen_switching_burst_telemetry(rng, length, n_cov)
    elif u < 0.70:
        arr = _gen_broadband_machinery_envelope(rng, length, n_cov)
    elif u < 0.88:
        arr = _gen_discrete_edge_pwm_telemetry(rng, length, n_cov)
    else:
        arr = _gen_onset_runaway_telemetry(rng, length, n_cov)
    # Randomize physical scale & offset per channel (matching real sensor units across 1e-4 .. 1e4)
    scales = np.exp(rng.uniform(np.log(1e-3), np.log(1e3), size=(arr.shape[0], 1)))
    offsets = rng.uniform(-5.0, 5.0, size=(arr.shape[0], 1)) * scales
    std = np.std(arr, axis=1, keepdims=True)
    arr = (arr - np.mean(arr, axis=1, keepdims=True)) / np.where(std > 1e-9, std, 1.0)
    arr = arr * scales + offsets
    return arr.astype(np.float32)
