"""Descriptor-Matched Multivariate Cyber-Physical Operational Generator (`synth_ops_v2.py`).

Designed specifically from the 56-descriptor gap audit against operational stress regimes (Group B:
UAV kinematics/faults, multi-phase VTOL trajectories, ADC-quantized bursty power buses, switched
power electronics) and industrial cyber-physical regimes (Group A: smooth monotone fatigue/strain,
multi-tau thermal RC equilibrium, ultra-high-SNR electrochemical ramps, cyclic torque/machining).

8 C-speed (NumPy + scipy.signal.lfilter) multivariate families, emitting `(V, length)` float32 arrays
with realistic coupled & partially-coupled covariates across `length` up to 2,160+ steps.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter


def _rc(x: np.ndarray, tau: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-1.0 / max(tau, 0.25))
    a1 = 1.0 - alpha
    zi = np.array([a1 * x[0]], dtype=np.float64)
    y, _ = lfilter([alpha], [1.0, -a1], x, zi=zi)
    return y


def _second_order_pd(u: np.ndarray, wn: float, zeta: float) -> np.ndarray:
    """Stable discrete 2nd-order damped actuator/attitude filter."""
    wn = float(np.clip(wn, 0.015, 0.55))
    zeta = float(np.clip(zeta, 0.25, 1.4))
    wn2 = wn * wn
    c = 2.0 * zeta * wn
    a1 = -(2.0 - c - wn2)
    a2 = 1.0 - c
    if abs(a2) >= 0.995 or (1.0 + a1 + a2) <= 1e-4 or (1.0 - a1 + a2) <= 1e-4:
        return _rc(_rc(u, 1.0 / wn), 1.0 / wn)
    y = lfilter([wn2], [1.0, a1, a2], u - u[0]) + u[0]
    return np.clip(y, -1e4, 1e4)


def _ar1(
    rng: np.random.Generator, n: int, phi: float, scale: float = 1.0
) -> np.ndarray:
    phi = float(np.clip(phi, -0.96, 0.995))
    eps = rng.normal(0.0, scale * np.sqrt(max(1.0 - phi * phi, 1e-4)), size=n)
    zi = np.array([phi * rng.normal(0.0, scale)], dtype=np.float64)
    y, _ = lfilter([1.0], [1.0, -phi], eps, zi=zi)
    return y


def _quantize(y: np.ndarray, n_levels: float) -> np.ndarray:
    lo, hi = float(np.percentile(y, 1.0)), float(np.percentile(y, 99.0))
    span = max(hi - lo, 1e-6)
    step = span / max(n_levels, 4.0)
    return np.round(y / step) * step


def _zoh(arr: np.ndarray, k: int, phase: int) -> np.ndarray:
    n = arr.shape[-1]
    t = np.arange(n)
    idx = np.clip(phase + ((t - phase) // k) * k, 0, n - 1)
    return arr[..., idx]


def _piecewise_waypoints(
    rng: np.random.Generator,
    n: int,
    min_seg: int = 20,
    max_seg: int = 260,
    p_hold: float = 0.25,
) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    t = 0
    cur = rng.normal(0.0, 1.0)
    while t < n:
        dur = int(
            np.exp(
                rng.uniform(np.log(min_seg), np.log(max(min_seg + 2, min(max_seg, n))))
            )
        )
        t_end = min(n, t + dur)
        if rng.random() < p_hold:
            seg = np.full(t_end - t, cur, dtype=np.float64)
        else:
            nxt = rng.normal(0.0, 1.2)
            if rng.random() < 0.55:
                seg = np.linspace(cur, nxt, t_end - t)
            else:
                seg = np.full(t_end - t, nxt, dtype=np.float64)
            cur = nxt
        out[t:t_end] = seg
        t = t_end
    return out


# =====================================================================
# GROUP B SPECIALISTS (UAV Kinematics, VTOL Multi-Phase, Quantized Power, Switched Electronics)
# =====================================================================


def gen_smooth_uav_kinematics(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """B1 (ALFA-like): Inertial band-limited 2nd/3rd-order flight maneuvers + fault/gust dynamics.
    Targets: high power_mid, low turning_rate, high diff_acf_1, high curvature & long_memory, low season_acf."""
    # Commanded roll/pitch/airspeed waypoints filtered through smooth 2nd-order + RC inertia
    cmd1 = _piecewise_waypoints(rng, length, min_seg=25, max_seg=280, p_hold=0.45)
    cmd2 = _piecewise_waypoints(rng, length, min_seg=30, max_seg=300, p_hold=0.40)
    # Optional bimodal two-regime cruise / maneuver switching (raises bimodality & level_shift!)
    if rng.random() < 0.45:
        lvl_a, lvl_b = rng.uniform(-1.5, -0.3), rng.uniform(0.3, 1.5)
        cmd1 = np.where(cmd1 > 0.0, lvl_b, lvl_a)
    # Add smooth aperiodic mid-band maneuver wavelets (non-periodic turning/banking arcs)
    t = np.arange(length, dtype=np.float64)
    n_arcs = int(rng.integers(3, 12))
    arcs = np.zeros(length, dtype=np.float64)
    for _ in range(n_arcs):
        c0 = rng.uniform(0.0, length)
        w0 = float(np.exp(rng.uniform(np.log(10.0), np.log(85.0))))
        amp = rng.normal(0.0, 1.2)
        freq = rng.uniform(0.04, 0.22)
        env = np.exp(-0.5 * ((t - c0) / w0) ** 2)
        arcs += amp * env * np.sin(freq * (t - c0) + rng.uniform(0, 6.28))

    wn = float(np.exp(rng.uniform(np.log(0.05), np.log(0.28))))
    zeta = rng.uniform(0.28, 0.85)
    state1 = _second_order_pd(cmd1 + 0.85 * arcs, wn=wn, zeta=zeta)
    if rng.random() < 0.60:
        state1 = _rc(state1, tau=rng.uniform(1.5, 8.0))
    if rng.random() < 0.55:
        t_fault = int(rng.uniform(0.2, 0.85) * length)
        drift_mag = rng.normal(0.0, 1.4)
        ramp = np.zeros(length, dtype=np.float64)
        ramp[t_fault:] = drift_mag * (
            1.0 - np.exp(-np.arange(length - t_fault) / rng.uniform(15.0, 120.0))
        )
        state1 = state1 + ramp
    # Ultra-low correlated sensor noise (keeps power_fast very low & diff_acf_1 high!)
    noise = _rc(
        rng.normal(0.0, rng.uniform(0.001, 0.025) * max(np.std(state1), 0.1), length),
        tau=rng.uniform(1.5, 5.0),
    )
    y = state1 + noise
    if rng.random() < 0.25:
        y = _quantize(y, float(np.exp(rng.uniform(np.log(30.0), np.log(180.0)))))

    # Coupled 6-DOF kinematics covariates (rate derivative, orthogonal axis, control command, throttle)
    vel = np.gradient(state1)
    state2 = _second_order_pd(
        0.5 * cmd1 + 0.8 * cmd2,
        wn=wn * rng.uniform(0.7, 1.4),
        zeta=rng.uniform(0.4, 1.1),
    )
    channels = [y, vel, state2, cmd1 + _ar1(rng, length, 0.85, 0.15)]
    while len(channels) < 1 + n_cov:
        if rng.random() < 0.65:
            ch = (
                rng.uniform(-1.0, 1.0) * _rc(state1, tau=rng.uniform(3.0, 25.0))
                + rng.uniform(-1.0, 1.0) * state2
                + _ar1(rng, length, 0.90, 0.2)
            )
        else:
            ch = _second_order_pd(
                _piecewise_waypoints(rng, length, 30, 250),
                wn=rng.uniform(0.05, 0.2),
                zeta=0.7,
            )
        channels.append(ch)
    return np.stack(channels[: 1 + n_cov], axis=0)


def gen_aperiodic_vtol_mission(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """B2 (CMU-VTOL-like): Multi-phase aperiodic mid-band turbulent flight trajectory with 3x-12x regime scale shifts.
    Targets: low season_acf, low power_slow, high power_mid, high spectral_entropy, high sample_entropy."""
    # Build 3 to 7 distinct mission phases (idle -> takeoff -> hover -> cruise -> maneuver -> landing)
    t = 0
    phase_mu = np.zeros(length, dtype=np.float64)
    phase_sd = np.ones(length, dtype=np.float64)
    while t < length:
        dur = int(np.exp(rng.uniform(np.log(24), np.log(max(48, length // 2)))))
        t_end = min(length, t + dur)
        mode = rng.random()
        if mode < 0.22:  # calm pre-flight / idle (10x smaller variance!)
            mu, sd = rng.normal(0.0, 0.5), rng.uniform(0.05, 0.20)
        elif mode < 0.65:  # moderate cruise
            mu, sd = rng.normal(0.0, 1.2), rng.uniform(0.4, 1.2)
        else:  # high-turbulence maneuver / transition
            mu, sd = rng.normal(0.0, 1.8), rng.uniform(1.2, 3.0)
        phase_mu[t:t_end] = mu + rng.uniform(-0.4, 0.4) * np.linspace(
            0.0, 1.0, t_end - t
        )
        phase_sd[t:t_end] = sd
        t = t_end

    # Mid-band aperiodic turbulent carrier (band-pass filtered white noise -> high power_mid & spectral_entropy, low power_slow!)
    lo_f = float(rng.uniform(0.02, 0.12))
    hi_f = float(np.clip(lo_f + rng.uniform(0.10, 0.45), lo_f + 0.05, 0.85))
    b_bp, a_bp = butter(2, [lo_f, hi_f], btype="band")
    raw_bp = lfilter(b_bp, a_bp, rng.normal(0.0, 1.0, length))
    raw_bp = raw_bp / max(np.std(raw_bp), 1e-6)

    # Mix mid-band carrier with fast AR(1) and smooth phase baseline (kept moderate so power_slow stays low!)
    fast_ar = _ar1(rng, length, phi=rng.uniform(0.35, 0.82), scale=1.0)
    w_bp = rng.uniform(0.45, 0.85)
    carrier = w_bp * raw_bp + (1.0 - w_bp) * fast_ar
    y = _rc(phase_mu, tau=rng.uniform(3.0, 15.0)) * rng.uniform(
        0.25, 0.85
    ) + carrier * _rc(phase_sd, tau=rng.uniform(2.0, 10.0))

    # Optional light quantization (common in PX4/ArduPilot logs)
    if rng.random() < 0.35:
        y = _quantize(y, n_levels=float(np.exp(rng.uniform(np.log(24), np.log(160)))))

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.50:
            # Coupled flight channel sharing mission phases & band-limited response
            c_bp = lfilter(b_bp, a_bp, rng.normal(0.0, 1.0, length))
            c_bp /= max(np.std(c_bp), 1e-6)
            ch = (
                rng.uniform(-1.0, 1.0) * _rc(y, tau=rng.uniform(1.0, 10.0))
                + 0.5 * c_bp * phase_sd
            )
        elif r < 0.80:
            # Thrust/throttle envelope driving the variance shift
            ch = (
                phase_sd * rng.uniform(0.5, 2.0)
                + 0.4 * _rc(phase_mu, 8.0)
                + _ar1(rng, length, 0.5, 0.25)
            )
        else:
            # Independent mid-band disturbance
            ch = _ar1(rng, length, rng.uniform(-0.3, 0.75), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def gen_quantized_burst_uav_power(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """B3 (KIOS-M300 / M300-VO / CMU-M100-like): ADC-quantized multi-phase battery/bus telemetry with heavy-tailed bursts.
    Targets: HUGE quantum_fit (+1.33), low distinct_share (-0.83), high kurtosis/lumpiness/crest/diff_kurtosis/variance_shift."""
    # Mission current with crisp bimodal rest/flight plateaus + sudden heavy-tailed bursts (low power_fast!)
    curr = np.zeros(length, dtype=np.float64)
    t = 0
    lo_lvl = rng.uniform(0.02, 0.20)
    hi_lvl = rng.uniform(1.0, 2.8)
    while t < length:
        dur = int(np.exp(rng.uniform(np.log(12), np.log(max(36, length // 3)))))
        t_end = min(length, t + dur)
        u = rng.random()
        if (
            u < 0.42
        ):  # crisp quiet rest/hover plateau (creates bimodality & flat_share!)
            seg = np.full(t_end - t, lo_lvl) + rng.normal(0.0, 0.008, t_end - t)
        elif u < 0.80:  # active cruise load (smooth AR1, low high-freq white noise!)
            seg = hi_lvl * rng.uniform(0.6, 1.1) + _ar1(
                rng, t_end - t, rng.uniform(0.65, 0.94), rng.uniform(0.08, 0.35)
            )
        else:  # aggressive climb / surge burst (creates lumpiness, kurtosis, variance_shift!)
            seg = hi_lvl * rng.uniform(1.3, 2.2) + _rc(
                np.abs(rng.standard_t(2.8, size=t_end - t)) * rng.uniform(0.3, 1.2),
                tau=rng.uniform(1.0, 3.0),
            )
        curr[t:t_end] = np.maximum(0.0, seg)
        t = t_end

    # Sparse impulsive current/voltage spikes (drives kurtosis, crest, diff_kurtosis!)
    n_sp = int(rng.integers(2, max(5, length // 50)))
    sp_idx = rng.integers(0, length, size=n_sp)
    sp_amp = rng.choice([-1.0, 1.0], size=n_sp) * np.exp(
        rng.uniform(np.log(1.5), np.log(7.0), size=n_sp)
    )
    imp = np.zeros(length, dtype=np.float64)
    imp[sp_idx] = sp_amp
    burst_resp = _rc(imp, tau=rng.uniform(0.5, 4.0))

    # Nonlinear battery voltage response + thermal drift
    cap = float(np.exp(rng.uniform(np.log(length * 0.6), np.log(length * 5.0))))
    soc = np.clip(rng.uniform(0.65, 1.0) - np.cumsum(curr) / cap, 0.05, 1.0)
    ocv = 3.0 + 1.15 * soc - 0.30 * np.exp(-10.0 * soc)
    r0 = rng.uniform(0.08, 0.35)
    v_rc = _rc(curr * rng.uniform(0.04, 0.22), tau=rng.uniform(4.0, 25.0))
    volt = (
        ocv
        - r0 * curr
        - v_rc
        + rng.uniform(0.05, 0.28) * burst_resp
        + _ar1(rng, length, rng.uniform(0.2, 0.8), rng.uniform(0.002, 0.03))
    )

    # Target selection: 60% voltage, 25% current/burst, 15% power/temp
    r_tgt = rng.random()
    temp = (
        25.0
        + _rc(curr * curr * rng.uniform(1.0, 5.0), tau=rng.uniform(40.0, 200.0))
        + _ar1(rng, length, 0.85, 0.15)
    )
    if r_tgt < 0.60:
        tgt, c_list = volt, [curr, temp, volt * curr]
    elif r_tgt < 0.85:
        tgt, c_list = curr + 0.5 * burst_resp, [volt, temp, volt * curr]
    else:
        tgt, c_list = volt * curr + 0.4 * burst_resp, [volt, curr, temp]

    # CRITICAL: Apply realistic ADC quantization (10..64 discrete steps) & optional ZOH!
    n_lvls = float(np.exp(rng.uniform(np.log(10.0), np.log(65.0))))
    tgt = _quantize(tgt, n_lvls)
    if rng.random() < 0.40:
        k_h = int(rng.choice([2, 3, 4, 6, 8, 12]))
        tgt = _zoh(tgt, k_h, int(rng.integers(0, k_h)))

    channels = [tgt]
    for c in c_list:
        if rng.random() < 0.65:
            c = _quantize(c, float(np.exp(rng.uniform(np.log(14.0), np.log(90.0)))))
        channels.append(c)
    while len(channels) < 1 + n_cov:
        if rng.random() < 0.55:
            ch = _quantize(
                _rc(curr, tau=rng.uniform(1.0, 15.0)) + _ar1(rng, length, 0.6, 0.3),
                rng.uniform(12, 80),
            )
        else:
            ch = _ar1(rng, length, rng.uniform(-0.4, 0.8), 1.0)
        channels.append(ch)
    return np.stack(channels[: 1 + n_cov], axis=0)


def gen_switched_power_electronics(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """B4 (Surge-Transistors / GaN-DPT-like): Discrete-level quantized switching/PWM + ringing overshoots + surge impulses.
    Targets: surge_transistors (1.80 -> <0.90!) & gan_dpt_s50 (1.00 -> <0.75!)."""
    t = np.arange(length, dtype=np.float64)
    mode = rng.random()
    if mode < 0.38:
        # Clean bimodal surge-transistor pulse / stress plateau (flat quantized baseline + sharp surge step + exponential recovery!)
        n_st = int(rng.choice([2, 2, 3]))
        lvls = (
            np.array([0.0, rng.uniform(1.5, 4.0)])
            if n_st == 2
            else np.sort(rng.uniform(-1.5, 3.0, size=3))
        )
        seq = np.zeros(length, dtype=np.int32)
        pos, st = 0, 0
        while pos < length:
            dwell = int(np.exp(rng.uniform(np.log(8), np.log(max(32, length // 3)))))
            seq[pos : min(length, pos + dwell)] = st
            st = (st + 1) % n_st if n_st == 2 else int(rng.integers(0, n_st))
            pos += dwell
        lvl = lvls[seq]
        edges = np.diff(lvl, prepend=lvl[0])
        # Optional clean RC overshoot/decay or LC ring at switching edges, almost ZERO floor noise!
        if rng.random() < 0.55:
            ring = _rc(edges * rng.uniform(0.2, 1.2), tau=rng.uniform(2.0, 25.0))
        else:
            rw, rd = rng.uniform(0.3, 1.8), rng.uniform(0.55, 0.90)
            ring = lfilter(
                [1.0],
                [1.0, -2.0 * rd * np.cos(rw), rd * rd],
                edges * rng.uniform(0.2, 1.0),
            )
        y = (
            lvl
            + ring
            + rng.uniform(-0.2, 0.2) * np.linspace(0.0, 1.0, length)
            + rng.normal(0.0, rng.uniform(0.0005, 0.02), length)
        )
        driver = lvl
    elif mode < 0.72:
        # Irregular burst-gated multi-state switching with ringing & heavy-tailed surge impulses
        n_st = int(rng.integers(2, 5))
        lvls = np.sort(rng.uniform(-2.0, 2.0, size=n_st))
        seq = np.zeros(length, dtype=np.int32)
        pos, st = 0, int(rng.integers(0, n_st))
        while pos < length:
            dwell = int(np.exp(rng.uniform(np.log(4), np.log(max(20, length // 4)))))
            seq[pos : min(length, pos + dwell)] = st
            st = int(rng.integers(0, n_st))
            pos += dwell
        lvl = lvls[seq]
        edges = np.abs(np.diff(seq, prepend=seq[0])) > 0
        rw = rng.uniform(0.4, 2.2)
        rd = rng.uniform(0.55, 0.90)
        imp = np.where(
            edges, rng.choice([-1.0, 1.0], size=length) * rng.uniform(0.8, 3.5), 0.0
        )
        ring = lfilter([1.0], [1.0, -2.0 * rd * np.cos(rw), rd * rd], imp)
        y = (
            lvl
            + rng.uniform(0.15, 0.75) * ring
            + rng.normal(0.0, rng.uniform(0.002, 0.06), length)
        )
        driver = lvl
    else:
        # Periodic/quasi-periodic PWM or double-pulse stress train with thermal aging drift & quantized oscilloscope floor
        period = int(rng.choice([4, 6, 8, 10, 12, 16, 20, 24, 32, 48]))
        duty = float(rng.uniform(0.15, 0.85))
        ph = int(rng.integers(0, period))
        on = (((t + ph) % period) < max(1.0, round(period * duty))).astype(np.float64)
        edges = np.diff(on, prepend=on[0])
        rw = rng.uniform(0.6, 2.4)
        rd = rng.uniform(0.5, 0.88)
        ring = lfilter(
            [1.0], [1.0, -2.0 * rd * np.cos(rw), rd * rd], edges * rng.uniform(0.4, 2.0)
        )
        drift = rng.uniform(-0.8, 0.8) * np.linspace(0.0, 1.0, length)
        y = (
            on * rng.uniform(1.5, 4.0)
            + ring
            + drift
            + rng.normal(0.0, rng.uniform(0.002, 0.04), length)
        )
        driver = on

    # Quantize strongly like real 8-bit/10-bit oscilloscope or ADC logs!
    if rng.random() < 0.85:
        y = _quantize(y, float(np.exp(rng.uniform(np.log(6.0), np.log(45.0)))))

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.55:
            lag = int(rng.integers(0, 4))
            src = np.roll(driver, lag)
            src[:lag] = src[lag]
            ch = rng.uniform(-1.5, 1.5) * _rc(
                src, tau=rng.uniform(0.5, 12.0)
            ) + rng.normal(0.0, 0.15, length)
            if rng.random() < 0.60:
                ch = _quantize(
                    ch, float(np.exp(rng.uniform(np.log(10.0), np.log(60.0))))
                )
        elif r < 0.82:
            # Slow thermal / junction-temp integration of switching dissipation
            ch = _rc(np.abs(driver), tau=rng.uniform(25.0, 180.0)) + _ar1(
                rng, length, 0.9, 0.08
            )
        else:
            ch = _ar1(rng, length, rng.uniform(-0.4, 0.6), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


# =====================================================================
# GROUP A SPECIALISTS (Monotone Fatigue/Strain, Thermal RC, Electrochem Ramps, Cyclic Torque/Machining)
# =====================================================================


def gen_monotone_fatigue_strain(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """A1 (Steel-Fatigue-DFOS-like): Ultra-smooth monotone creep/fatigue/strain drift + optional subtle cycles, ZERO jumps.
    Targets: steel_fatigue_dfos (1.52 -> <0.80!), huge linear_trend (+1.50), low rise_share/perm_entropy, low level_shift (-0.93)."""
    u = np.linspace(0.0, 1.0, length, dtype=np.float64)
    sign = float(rng.choice([-1.0, 1.0]))
    # Smooth monotone backbone: linear + power-law / Paris-law curvature + optional stepped loading plateaus (DFOS!)
    p_exp = float(np.exp(rng.uniform(np.log(0.45), np.log(3.2))))
    w_lin = rng.uniform(0.35, 1.0)
    w_pow = rng.uniform(0.15, 1.0)
    trend = sign * (w_lin * u + w_pow * (u**p_exp))
    if rng.random() < 0.45:
        # Stepped fatigue loading stages (piecewise constant load steps + smooth creep drift)
        n_steps = int(rng.integers(2, 7))
        cuts = np.sort(
            rng.integers(
                length // 10,
                max(length // 10 + 1, length - length // 10),
                size=n_steps - 1,
            )
        )
        stage = np.zeros(length, dtype=np.float64)
        vals = np.cumsum(np.abs(rng.normal(0.3, 0.4, size=n_steps))) * sign
        prev = 0
        for si, c in enumerate(list(cuts) + [length]):
            stage[prev:c] = vals[si]
            prev = c
        trend = 0.55 * trend + 0.45 * _rc(stage, tau=rng.uniform(1.0, 12.0))
    # Optional smooth slow wander
    wander = _rc(
        _rc(rng.normal(0.0, 1.0, length), tau=rng.uniform(25.0, 120.0)),
        tau=rng.uniform(25.0, 120.0),
    )
    wander = wander / max(np.std(wander), 1e-6) * rng.uniform(0.02, 0.22)
    cyc = np.zeros(length, dtype=np.float64)
    if rng.random() < 0.40:
        per = float(np.exp(rng.uniform(np.log(16.0), np.log(180.0))))
        amp = rng.uniform(0.02, 0.25) * (1.0 + rng.uniform(0.0, 0.6) * u)
        cyc = amp * np.sin(2.0 * np.pi * np.arange(length) / per + rng.uniform(0, 6.28))
    noise = rng.normal(0.0, rng.uniform(0.0002, 0.012), length)
    y = trend + wander + cyc + noise
    if rng.random() < 0.50:
        y = _quantize(y, float(np.exp(rng.uniform(np.log(16.0), np.log(140.0)))))

    channels = [y]
    for _ in range(n_cov):
        if rng.random() < 0.78:
            # Neighboring fiber-optic / strain gauge sharing fatigue progression with slight spatial scale/curvature diff
            p2 = p_exp * rng.uniform(0.75, 1.30)
            ch = (
                rng.choice([-1.0, 1.0])
                * (rng.uniform(0.4, 1.2) * u + rng.uniform(0.1, 1.0) * (u**p2))
                + rng.uniform(0.3, 1.2) * (wander + cyc)
                + rng.normal(0.0, 0.015, length)
            )
        else:
            # Smooth ambient temperature / load-cell covariate
            ch = _rc(_rc(rng.normal(0.0, 1.0, length), tau=40.0), tau=40.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def gen_thermal_rc_equilibrium(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """A2 (Machine-Tool-Heating / ORC-Turbogenerator-like): Multi-tau thermal RC warming/cooling + setpoint plateaus.
    Targets: machine_tool_heating (1.26 -> <0.80!), orc_turbogenerator (1.21 -> <0.80!)."""
    # Heat input / spindle load / valve command (long smooth duty blocks or continuous ramp)
    heat = np.zeros(length, dtype=np.float64)
    t = 0
    mode = rng.random()
    if mode < 0.50:
        # Warm-up from cold start with intermittent duty pauses (classic machine tool heating!)
        cur = rng.uniform(0.6, 1.2)
        while t < length:
            dur = int(np.exp(rng.uniform(np.log(40), np.log(max(80, length * 0.6)))))
            t_end = min(length, t + dur)
            heat[t:t_end] = cur
            cur = rng.uniform(0.0, 0.25) if cur > 0.4 else rng.uniform(0.6, 1.4)
            t = t_end
    else:
        # Smooth multi-regime thermodynamic load (ORC turbogenerator!)
        heat = _rc(
            _piecewise_waypoints(rng, length, min_seg=60, max_seg=450, p_hold=0.45),
            tau=rng.uniform(10.0, 50.0),
        )

    tau1 = float(np.exp(rng.uniform(np.log(35.0), np.log(450.0))))
    tau2 = tau1 * rng.uniform(1.5, 4.0)
    y1 = _rc(heat, tau=tau1)
    y2 = _rc(heat, tau=tau2)
    w1 = rng.uniform(0.3, 0.8)
    y = (
        w1 * y1
        + (1.0 - w1) * y2
        + rng.normal(0.0, rng.uniform(0.001, 0.02) * max(np.std(y1), 0.1), length)
    )
    # Realistic thermocouple quantization (coarse 10..80 deg steps -> high flat_share & quantum_fit!)
    if rng.random() < 0.70:
        y = _quantize(y, float(np.exp(rng.uniform(np.log(10.0), np.log(80.0)))))
    if rng.random() < 0.30:
        k_h = int(rng.choice([2, 3, 4, 6, 8]))
        y = _zoh(y, k_h, int(rng.integers(0, k_h)))

    channels = [y, heat + rng.normal(0.0, 0.03, length)]
    while len(channels) < 1 + n_cov:
        tau_c = float(np.exp(rng.uniform(np.log(15.0), np.log(500.0))))
        ch = rng.uniform(-1.0, 1.0) * _rc(heat, tau=tau_c) + _rc(
            rng.normal(0.0, 0.1, length), tau=30.0
        )
        channels.append(ch)
    return np.stack(channels[: 1 + n_cov], axis=0)


def gen_smooth_electrochem_ramp(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """A3 (Supercap-Discharge / Redox-Flow-like): Ultra-high-SNR monotone exponential/CC-CV discharge & charge curves.
    Targets: supercap_discharge (1.30 -> <0.75!) & redox_flow (1.47 -> <0.85!)."""
    u = np.linspace(0.0, 1.0, length, dtype=np.float64)
    mode = rng.random()
    if mode < 0.55:
        # Pure high-SNR supercap / capacitor double-exponential + linear discharge or charge
        tau1 = float(np.exp(rng.uniform(np.log(0.08), np.log(1.8))))
        tau2 = float(np.exp(rng.uniform(np.log(0.4), np.log(4.0))))
        a1 = rng.uniform(0.2, 1.0)
        a2 = rng.uniform(0.1, 0.8)
        lin = rng.uniform(0.0, 0.6)
        sign = float(rng.choice([-1.0, 1.0]))
        y = sign * (a1 * np.exp(-u / tau1) + a2 * np.exp(-u / tau2) - lin * u)
        curr = np.gradient(y) * length
    else:
        # Piecewise trapezoidal CC-CV charge-rest-discharge-rest redox-flow cycles!
        per = float(
            np.exp(rng.uniform(np.log(100.0), np.log(max(240.0, length * 1.4))))
        )
        ph = rng.uniform(0.0, per)
        t_mod = ((np.arange(length, dtype=np.float64) + ph) % per) / per
        d_chg = rng.uniform(0.28, 0.46)
        d_rest1 = rng.uniform(0.02, 0.14)
        d_dis = rng.uniform(0.28, 0.46)
        soc = np.zeros(length, dtype=np.float64)
        c1 = t_mod < d_chg
        c2 = (t_mod >= d_chg) & (t_mod < d_chg + d_rest1)
        c3 = (t_mod >= d_chg + d_rest1) & (t_mod < d_chg + d_rest1 + d_dis)
        soc[c1] = t_mod[c1] / d_chg
        soc[c2] = 1.0
        soc[c3] = 1.0 - (t_mod[c3] - d_chg - d_rest1) / d_dis
        if rng.random() < 0.55:
            soc = _rc(soc, tau=rng.uniform(1.0, 6.0))
        y = (
            1.0
            + 0.65 * soc
            + 0.14 * np.tanh(4.0 * (soc - 0.5))
            - 0.10 * np.exp(-10.0 * soc)
            + rng.uniform(-0.18, 0.18) * u
        )
        curr = np.where(c1, 1.0, np.where(c3, -1.0, 0.0)) + rng.normal(
            0.0, 0.015, length
        )
        if rng.random() < 0.45:
            y = _quantize(y, float(np.exp(rng.uniform(np.log(18.0), np.log(110.0)))))

    # Ultra-low measurement noise (SNR 50..500x!)
    y = y + rng.normal(0.0, rng.uniform(0.0002, 0.006) * max(np.std(y), 0.1), length)
    channels = [y, curr]
    while len(channels) < 1 + n_cov:
        ch = rng.uniform(-1.0, 1.0) * _rc(y, tau=rng.uniform(2.0, 30.0)) + rng.uniform(
            -0.5, 0.5
        ) * _rc(curr, tau=rng.uniform(5.0, 40.0))
        channels.append(ch)
    return np.stack(channels[: 1 + n_cov], axis=0)


def gen_cyclic_torque_and_machining(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """A4 (Screw-Driving / iCNC-Milling / XJTU-Bearing-like): Repeating asymmetric operational cycles + idle baselines + wear.
    Targets: screw_driving (1.38 -> <0.85!), icnc_milling (0.92 -> <0.75!), xjtu_sy_bearing (0.86 -> <0.75!)."""
    t = np.arange(length, dtype=np.float64)
    if rng.random() < 0.55:
        # Repeating asymmetric torque / tightening pulses with clean idle baseline (screw_driving!)
        per = float(np.exp(rng.uniform(np.log(28.0), np.log(240.0))))
        ph = rng.uniform(0.0, per)
        u_p = ((t + ph) % per) / per
        active_frac = rng.uniform(0.35, 0.80)
        # Asymmetric ramp-up -> sharp peak -> rapid drop to idle baseline
        pk = active_frac * rng.uniform(0.60, 0.90)
        p_up = rng.uniform(1.2, 3.0)
        p_dn = rng.uniform(0.4, 1.5)
        shape = np.where(
            u_p < pk,
            np.maximum(0.0, u_p / max(pk, 1e-4)) ** p_up,
            np.where(
                u_p < active_frac,
                np.maximum(0.0, (active_frac - u_p) / max(active_frac - pk, 1e-4))
                ** p_dn,
                0.0,
            ),
        )
        # Mild cycle-to-cycle amplitude drift
        env = (
            1.0
            + rng.uniform(-0.25, 0.35) * np.linspace(0.0, 1.0, length)
            + 0.08 * _rc(rng.normal(0, 1, length), 40.0)
        )
        y = shape * env + rng.normal(0.0, rng.uniform(0.005, 0.05), length)
        driver = shape
    else:
        # Modulated multi-harmonic cutting/bearing vibration envelope with progressive wear
        per = float(np.exp(rng.uniform(np.log(10.0), np.log(80.0))))
        u = 2.0 * np.pi * t / per + rng.uniform(0, 6.28)
        harm = (
            np.sin(u)
            + rng.uniform(-0.5, 0.5) * np.sin(2.0 * u + rng.uniform(0, 6.28))
            + rng.uniform(-0.3, 0.3) * np.sin(3.0 * u)
        )
        wear = np.exp(np.linspace(0.0, rng.uniform(0.1, 1.4), length)) - 1.0
        load = 0.5 + 0.7 * _rc(
            _piecewise_waypoints(rng, length, 20, 180, 0.3), tau=rng.uniform(4.0, 20.0)
        )
        y = (
            harm * np.maximum(0.1, load)
            + rng.uniform(0.2, 1.2) * wear
            + _ar1(rng, length, rng.uniform(-0.3, 0.6), rng.uniform(0.1, 0.5))
        )
        driver = load + 0.5 * wear

    channels = [y, driver + rng.normal(0.0, 0.05, length)]
    while len(channels) < 1 + n_cov:
        ch = rng.uniform(-1.0, 1.0) * _rc(y, tau=rng.uniform(1.5, 15.0)) + _ar1(
            rng, length, rng.uniform(0.1, 0.8), 0.2
        )
        channels.append(ch)
    return np.stack(channels[: 1 + n_cov], axis=0)


def gen_clean_bimodal_surge(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """B5 (Surge-Transistors / Clean Bimodal Telemetry): Ultra-clean 2-3 state stepped plateaus, sharp isolated
    transitions, smooth RC recovery tails, high bimodality & stability, near-zero white noise (low power_fast)."""
    n_st = int(rng.choice([2, 2, 2, 3]))
    if n_st == 2:
        lvls = np.array([0.0, rng.uniform(1.0, 4.0)])
    else:
        lvls = np.sort(rng.uniform(-1.5, 3.5, size=3))
    seq = np.zeros(length, dtype=np.int32)
    pos, st = 0, int(rng.integers(0, n_st))
    while pos < length:
        dwell = int(np.exp(rng.uniform(np.log(16), np.log(max(64, length // 2)))))
        seq[pos : min(length, pos + dwell)] = st
        st = (st + 1) % n_st if n_st == 2 else int(rng.integers(0, n_st))
        pos += dwell
    lvl = lvls[seq]
    # Optional smooth exponential surge recovery / thermal sag on high states
    edges = np.diff(lvl, prepend=lvl[0])
    tau_rec = float(np.exp(rng.uniform(np.log(3.0), np.log(60.0))))
    rec = _rc(edges, tau=tau_rec) * rng.uniform(-0.4, 0.8)
    slow_drift = rng.uniform(-0.35, 0.35) * np.linspace(0.0, 1.0, length)
    y = lvl + rec + slow_drift + rng.normal(0.0, rng.uniform(0.0002, 0.012), length)
    if rng.random() < 0.80:
        y = _quantize(y, float(np.exp(rng.uniform(np.log(6.0), np.log(40.0)))))
    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.60:
            ch = rng.uniform(-1.5, 1.5) * _rc(
                lvl, tau=rng.uniform(1.0, 30.0)
            ) + rng.normal(0.0, 0.04, length)
            if rng.random() < 0.60:
                ch = _quantize(
                    ch, float(np.exp(rng.uniform(np.log(8.0), np.log(50.0))))
                )
        else:
            ch = _rc(np.abs(lvl), tau=rng.uniform(20.0, 200.0)) + _ar1(
                rng, length, 0.90, 0.05
            )
        channels.append(ch)
    return np.stack(channels[: 1 + n_cov], axis=0)


def gen_piecewise_cycle_drift(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """A5 (Redox-Flow / Steel-Fatigue / Machine-Tool): Clean mid-band cyclic trapezoidal / sawtooth / stepped-dwell
    operational waveforms with progressive capacity/wear drift, low noise & realistic ADC quantization."""
    t = np.arange(length, dtype=np.float64)
    u_lin = np.linspace(0.0, 1.0, length)
    mode = rng.random()
    if mode < 0.50:
        # Clean trapezoidal charge-rest-discharge-rest cycles with moderate period (high power_mid, lower acf_64!)
        per = float(np.exp(rng.uniform(np.log(36.0), np.log(260.0))))
        ph = rng.uniform(0.0, per)
        tm = ((t + ph) % per) / per
        d1 = rng.uniform(0.22, 0.42)
        dr = rng.uniform(0.05, 0.20)
        d2 = rng.uniform(0.22, 0.42)
        soc = np.zeros(length, dtype=np.float64)
        c1 = tm < d1
        c2 = (tm >= d1) & (tm < d1 + dr)
        c3 = (tm >= d1 + dr) & (tm < d1 + dr + d2)
        soc[c1] = tm[c1] / d1
        soc[c2] = 1.0
        soc[c3] = 1.0 - (tm[c3] - d1 - dr) / d2
        if rng.random() < 0.50:
            soc = _rc(soc, tau=rng.uniform(1.0, 5.0))
        y = (
            soc * (1.0 + rng.uniform(-0.30, 0.30) * u_lin)
            + rng.uniform(-0.5, 0.5) * u_lin
        )
        driver = np.where(c1, 1.0, np.where(c3, -1.0, 0.0))
    else:
        # Multi-stepped loading / thermal-soak staircase with gentle quadratic sag per step (steel fatigue + machine tool!)
        n_seg = int(rng.integers(3, 12))
        cuts = np.sort(rng.integers(12, max(13, length - 12), size=n_seg - 1))
        y = np.zeros(length, dtype=np.float64)
        driver = np.zeros(length, dtype=np.float64)
        lvl = 0.0
        prev = 0
        for c in list(cuts) + [length]:
            step_d = rng.normal(0.25, 0.8)
            lvl = lvl + step_d
            seg_u = np.linspace(0.0, 1.0, c - prev)
            y[prev:c] = lvl + rng.uniform(-0.25, 0.25) * (
                1.0 - np.exp(-seg_u * rng.uniform(1.5, 6.0))
            )
            driver[prev:c] = lvl
            prev = c
        y = _rc(y, tau=rng.uniform(0.8, 12.0))

    y = y + rng.normal(0.0, rng.uniform(0.0005, 0.015) * max(np.std(y), 0.1), length)
    if rng.random() < 0.60:
        y = _quantize(y, float(np.exp(rng.uniform(np.log(12.0), np.log(90.0)))))
    channels = [y, driver + rng.normal(0.0, 0.02, length)]
    while len(channels) < 1 + n_cov:
        ch = rng.uniform(-1.0, 1.0) * _rc(y, tau=rng.uniform(2.0, 25.0)) + rng.uniform(
            -0.5, 0.5
        ) * _rc(driver, tau=rng.uniform(5.0, 40.0))
        channels.append(ch)
    return np.stack(channels[: 1 + n_cov], axis=0)


GROUP_B_GENS = (
    ("b1_uav_kinematics", gen_smooth_uav_kinematics),
    ("b2_vtol_multiphase", gen_aperiodic_vtol_mission),
    ("b3_quantized_power", gen_quantized_burst_uav_power),
    ("b4_switched_elec", gen_switched_power_electronics),
    ("b5_clean_bimodal_surge", gen_clean_bimodal_surge),
)

GROUP_A_GENS = (
    ("a1_fatigue_strain", gen_monotone_fatigue_strain),
    ("a2_thermal_rc", gen_thermal_rc_equilibrium),
    ("a3_electrochem_ramp", gen_smooth_electrochem_ramp),
    ("a4_cyclic_torque", gen_cyclic_torque_and_machining),
    ("a5_piecewise_cycle", gen_piecewise_cycle_drift),
)

ALL_V2_GENS = GROUP_B_GENS + GROUP_A_GENS


def _scale_and_offset(rng: np.random.Generator, arr: np.ndarray) -> np.ndarray:
    scales = np.exp(rng.uniform(np.log(1e-3), np.log(1e3), size=(arr.shape[0], 1)))
    offsets = rng.uniform(-5.0, 5.0, size=(arr.shape[0], 1)) * scales
    std = np.std(arr, axis=1, keepdims=True)
    arr = (arr - np.mean(arr, axis=1, keepdims=True)) / np.where(std > 1e-9, std, 1.0)
    return (arr * scales + offsets).astype(np.float32)


def sample_v2_family(
    rng: np.random.Generator, fam_idx: int, length: int, n_cov: int
) -> np.ndarray:
    _, fn = ALL_V2_GENS[fam_idx]
    arr = fn(rng, length, n_cov)
    return _scale_and_offset(rng, arr)
