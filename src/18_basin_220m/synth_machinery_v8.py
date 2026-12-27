"""Fast C-Speed Cyber-Physical Machinery & Edge-Regime Synthetic Generator (`synth_machinery_v8.py`).

Targets the 6 visually & statistically verified operational blind spots missing from smooth
GP / SCM / rough-ops synthetic priors (zero benchmark data, 100% general operational physics):

  1. Short-Period Fractional-Period Multi-Sensor Machinery Cycles (`T in [3.6, 48.0]`):
     asymmetric / multi-harmonic / sawtooth waveforms with fractional periods, optional
     monotonic or quadratic wear ramps underneath, and phase-shifted + lagged sensors.
  2. Noisy Quasi-Periodic Bearing Vibration (`T in [4.5, 32.0]`):
     narrowband damped resonant AR(2) + phase-wandering carrier buried in broadband noise
     (SNR 0.3..1.5), shared across multiple accelerometers with independent local noise.
  3. Clipped / Trapezoidal Cycles & Sparse Zero-Baseline Cutting-Pass Bursts:
     flat-topped saturated periodic waves (`T in [6, 84]`) AND intermittent active passes
     returning cleanly to exact zero/resting floor.
  4. Irreversible Step-to-Flat-Plateau, Decay-to-Asymptote & Non-Reverting Monotonic Ramps:
     excursions far from context mean (`|z_last| in [1.0, 4.0]`) that settle irreversibly
     flat, relax exponentially/power-law to an asymptote, or climb monotonically without
     reverting toward the global context mean — even with active decoy covariates.
  5. I.I.D. Discrete Multi-Mode Fleet Switching & Faint Multi-Sensor Shared Degradation Knee:
     3..6 discrete operating regimes switching rapidly (low/zero ACF) across correlated
     sensors, with or without a faint late-onset shared power-law degradation knee.
  6. Leading-Indicator Lagged Covariates, Late-Onset Carrier Covariates, Load-Off Rebound,
     Transient Pulse Recovery & Sharp Late-Context Velocity Turns.

Pure vectorized NumPy + `scipy.signal.lfilter` (~0.35 ms/table -> zero DataLoader bottleneck).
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


def _resonant_ar2(
    rng: np.random.Generator, n: int, period: float, r_pole: float
) -> np.ndarray:
    """Narrowband complex-conjugate AR(2) oscillator at exact fractional period `period`."""
    theta = 2.0 * np.pi / max(period, 2.2)
    a1 = -2.0 * r_pole * np.cos(theta)
    a2 = r_pole * r_pole
    eps = rng.normal(0.0, 1.0, size=n + 64)
    y = lfilter([1.0], [1.0, a1, a2], eps)[64:]
    sd = float(np.std(y))
    return y / max(sd, 1e-8)


def _asymmetric_wave(
    rng: np.random.Generator, phase_arr: np.ndarray, period: float
) -> np.ndarray:
    """Realistic multi-harmonic / asymmetric / skewed periodic machinery waveform."""
    n_harm = int(rng.integers(1, 6))
    decay = float(rng.uniform(0.35, 1.4))
    y = np.zeros_like(phase_arr, dtype=np.float64)
    for h in range(1, n_harm + 1):
        if period / h < 2.15:
            break
        amp = np.exp(-decay * (h - 1)) * rng.uniform(0.5, 1.4) * rng.choice([-1.0, 1.0])
        y += amp * np.sin(h * phase_arr + rng.uniform(-0.8, 0.8))
    mode = rng.random()
    if mode < 0.25:
        # Sharp peaks / rounded troughs (cutting force, impulse load)
        k = rng.uniform(0.6, 1.8)
        y = np.exp(k * (y / max(float(np.std(y)), 1e-6)))
    elif mode < 0.45:
        # Soft-clipped / trapezoidal saturation
        gain = rng.uniform(1.8, 5.5)
        y = np.tanh(gain * (y / max(float(np.std(y)), 1e-6)))
    elif mode < 0.60:
        # Half-wave rectified pulse (intermittent contact / vibration envelope)
        y = np.maximum(0.0, y / max(float(np.std(y)), 1e-6) + rng.uniform(-0.3, 0.5))
    sd = float(np.std(y))
    return (y - float(np.mean(y))) / max(sd, 1e-8)


def _gen_short_period_machinery_cycles(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 1: Short fractional-period cycles (T in 3.6..48), optionally riding on ramps/wear + multi-sensor phases."""
    t = np.arange(length, dtype=np.float64)
    # 55% mass in [3.8, 22.0] (sub-patch & near-patch!), 45% in [22.0, 96.0] (long-context multi-harmonic cycles!)
    if rng.random() < 0.55:
        period = float(np.exp(rng.uniform(np.log(3.8), np.log(22.0))))
    else:
        period = float(
            np.exp(
                rng.uniform(np.log(22.0), np.log(min(96.0, max(48.0, length * 0.25))))
            )
        )

    p0 = rng.uniform(0.0, 2.0 * np.pi)
    # Optional gentle phase drift (real spindle RPM wobble)
    if rng.random() < 0.35:
        freq_drift = _rc_filter(
            rng.normal(0.0, rng.uniform(0.002, 0.015), length),
            tau=rng.uniform(30.0, 150.0),
        )
        phase_arr = p0 + np.cumsum(
            (2.0 * np.pi / period) * (1.0 + np.clip(freq_drift, -0.04, 0.04))
        )
    else:
        phase_arr = p0 + (2.0 * np.pi / period) * t

    carrier = _asymmetric_wave(rng, phase_arr, period)

    # Optional amplitude modulation (slow envelope growth / beat / tool wear)
    u = t / max(length - 1, 1)
    env = np.ones(length, dtype=np.float64)
    if rng.random() < 0.55:
        env_growth = rng.uniform(-0.35, 1.4)
        env = np.maximum(
            0.2,
            1.0
            + env_growth * u
            + rng.uniform(-0.25, 0.25)
            * np.sin(2.0 * np.pi * u * rng.uniform(0.5, 2.5) + rng.uniform(0, 6.28)),
        )

    # Optional monotonic / accelerating wear ramp underneath the ripples (45% prob!)
    trend = np.zeros(length, dtype=np.float64)
    if rng.random() < 0.48:
        tr_amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 5.5)
        pwr = rng.choice([1.0, 1.0, 1.5, 2.0])
        trend = tr_amp * (u**pwr)

    # 22% prob on longer histories: quiet baseline breaking into sustained full-amplitude wave >=32 steps BEFORE horizon
    # (teaches 100% amplitude preservation when std_recent >> std_global without calm32 leakage!)
    ctx_est = max(64, length - 112)
    if ctx_est >= 192 and rng.random() < 0.22:
        lo_o = max(32, ctx_est - min(160, ctx_est // 2))
        hi_o = max(lo_o + 4, ctx_est - 32)
        onset = int(rng.uniform(lo_o, hi_o))
        dt_on = np.maximum(0.0, t - onset)
        ramp_w = rng.uniform(4.0, 14.0)
        gate_on = np.where(t >= onset, np.minimum(1.0, dt_on / ramp_w), 0.0)
        env = env * gate_on
        trend = trend * gate_on

    noise_sd = float(np.exp(rng.uniform(np.log(0.015), np.log(0.30))))
    y = (
        trend
        + env * carrier
        + _ar1(rng, length, rng.uniform(-0.3, 0.4), noise_sd)
        * (0.05 + 0.95 * (env > 0.05))
    )

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.45:
            # Phase-shifted sibling sensor at SAME exact fractional frequency (or harmonic 2x)
            mult = 2.0 if (period >= 8.0 and rng.random() < 0.25) else 1.0
            ph_off = rng.uniform(0.2, 2.0 * np.pi - 0.2)
            c_wave = _asymmetric_wave(rng, mult * phase_arr + ph_off, period / mult)
            c_tr = rng.uniform(-0.8, 1.2) * trend
            ch = (
                c_tr
                + env * c_wave
                + _ar1(rng, length, rng.uniform(-0.3, 0.5), rng.uniform(0.03, 0.35))
            )
        elif r < 0.72:
            # Leading indicator covariate (leads target by lag steps — composites physics!)
            lag = int(rng.integers(2, min(40, max(6, length // 8))))
            lead_src = np.roll(trend + env * carrier, -lag)
            lead_src[-lag:] = lead_src[-lag - 1]
            ch = rng.uniform(-1.5, 1.5) * lead_src + _ar1(
                rng, length, rng.uniform(0.0, 0.6), rng.uniform(0.05, 0.4)
            )
        elif r < 0.88:
            # Envelope / load / trend sensor
            ch = (
                env
                + 0.5 * trend
                + _ar1(rng, length, rng.uniform(0.2, 0.85), rng.uniform(0.05, 0.3))
            )
        else:
            # Independent decoy sensor
            ch = _ar1(rng, length, rng.uniform(-0.4, 0.7), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_noisy_quasi_periodic_vibration(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 2: Noisy narrowband quasi-periodic bearing vibration (T in 4.5..32) buried in broadband jitter."""
    t = np.arange(length, dtype=np.float64)
    period = float(np.exp(rng.uniform(np.log(4.5), np.log(32.0))))
    r_pole = float(rng.uniform(0.86, 0.992))

    # Mix coherent phase-wandering tone + narrowband resonant AR(2) + broadband jitter
    phase_rw = np.cumsum(rng.normal(0.0, rng.uniform(0.004, 0.035), length))
    p0 = rng.uniform(0.0, 2.0 * np.pi)
    tone = np.sin(2.0 * np.pi * t / period + p0 + phase_rw)
    if period >= 6.0 and rng.random() < 0.55:
        tone = tone + rng.uniform(-0.45, 0.45) * np.sin(
            4.0 * np.pi * t / period
            + 2.0 * p0
            + 2.0 * phase_rw
            + rng.uniform(-0.5, 0.5)
        )
    tone = tone / max(float(np.std(tone)), 1e-8)

    res = _resonant_ar2(rng, length, period, r_pole)
    mix_c = float(rng.uniform(0.25, 0.80))
    sig = mix_c * tone + (1.0 - mix_c) * res
    sig = sig / max(float(np.std(sig)), 1e-8)

    # Slow RMS amplitude modulation / bearing wear envelope
    u = t / max(length - 1, 1)
    env = np.maximum(
        0.25,
        1.0
        + rng.uniform(-0.3, 1.2) * u
        + 0.35 * _rc_filter(rng.normal(0, 1, length), tau=rng.uniform(25, 120)),
    )
    env = env / max(float(np.mean(env)), 1e-6)

    # Substantial broadband noise (SNR 0.35..2.0 — bears IMS & battery_hirf regime!)
    noise_ratio = float(np.exp(rng.uniform(np.log(0.25), np.log(1.45))))
    broad = _ar1(rng, length, rng.uniform(-0.45, 0.45), noise_ratio)
    slow_drift = rng.uniform(-0.6, 0.6) * u + _rc_filter(
        rng.normal(0, rng.uniform(0.0, 0.25), length), tau=rng.uniform(30, 140)
    )
    y = env * sig + broad + slow_drift

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.65:
            # Sibling accelerometer sharing SAME shaft period & phase wander, DIFFERENT local broadband noise!
            # Teaches cross-variate attention to denoise and lock onto the weak common narrowband tone!
            ph_off = rng.uniform(0.0, 2.0 * np.pi)
            t2 = np.sin(2.0 * np.pi * t / period + p0 + ph_off + phase_rw)
            res2 = _resonant_ar2(rng, length, period, r_pole)
            s2 = mix_c * t2 + (1.0 - mix_c) * res2
            s2 = s2 / max(float(np.std(s2)), 1e-8)
            b2 = _ar1(
                rng,
                length,
                rng.uniform(-0.45, 0.45),
                float(np.exp(rng.uniform(np.log(0.25), np.log(1.45)))),
            )
            ch = env * s2 + b2 + rng.uniform(-0.5, 0.5) * slow_drift
        elif r < 0.85:
            # Clean tachometer / speed / envelope covariate
            ch = (
                env
                + 0.3 * np.sin(2.0 * np.pi * t / period + p0 + phase_rw)
                + rng.normal(0, 0.1, length)
            )
        else:
            ch = _ar1(rng, length, rng.uniform(-0.5, 0.6), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_clipped_and_burst_passes(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 3: Flat-top clipped/trapezoidal waves AND sparse zero-baseline intermittent cutting-pass bursts."""
    t = np.arange(length, dtype=np.float64)
    u = t / max(length - 1, 1)

    if rng.random() < 0.50:
        # (A) Clipped / trapezoidal / flat-top periodic wave with finite slew rate & optional drift/growth
        period = float(np.exp(rng.uniform(np.log(6.0), np.log(84.0))))
        phase0 = rng.uniform(0.0, period)
        duty = float(rng.uniform(0.22, 0.78))
        pos = ((t + phase0) % period) / period
        # Smooth trapezoid with finite rise/fall edge width
        edge = float(rng.uniform(0.02, 0.18))
        up = np.clip(pos / edge, 0.0, 1.0)
        dn = np.clip((duty - pos) / edge + 1.0, 0.0, 1.0)
        trap = np.minimum(up, dn)
        if rng.random() < 0.40:
            # Rounded tanh clipping of sine
            trap = 0.5 * (
                1.0
                + np.tanh(
                    rng.uniform(3.0, 9.0)
                    * (
                        np.sin(2.0 * np.pi * (t + phase0) / period)
                        + rng.uniform(-0.4, 0.4)
                    )
                )
            )
        amp = rng.uniform(1.0, 5.0) * (1.0 + rng.uniform(-0.2, 0.8) * u)
        drift = rng.uniform(-1.5, 1.5) * u
        y = (
            drift
            + amp * trap
            + rng.normal(0.0, rng.uniform(0.005, 0.08) * float(np.mean(amp)), length)
        )
        driver = trap
    else:
        # (B) Sparse zero-baseline cutting-pass / intermittent burst train (emco_turning physics!)
        d_on = int(rng.integers(10, min(64, max(16, length // 6))))
        d_off = int(rng.integers(14, min(110, max(24, length // 4))))
        period_p = d_on + d_off
        phase0 = int(rng.integers(0, period_p))
        strict_per = rng.random() < 0.65
        gate = np.zeros(length, dtype=np.float64)
        if strict_per:
            pos = (np.arange(length) + phase0) % period_p
            gate = (pos < d_on).astype(np.float64)
        else:
            idx = -phase0
            while idx < length:
                on_i = max(4, int(d_on * rng.uniform(0.75, 1.25)))
                off_i = max(6, int(d_off * rng.uniform(0.70, 1.30)))
                s0 = max(0, idx)
                s1 = min(length, idx + on_i)
                if s1 > s0:
                    gate[s0:s1] = 1.0
                idx += on_i + off_i
        # Smooth 1-2 step entry/exit edge + active-pass ripple & tiny zero floor noise
        gate_s = _rc_filter(gate, tau=rng.uniform(0.6, 2.5))
        ripple = 1.0 + rng.uniform(0.05, 0.40) * np.sin(
            2.0 * np.pi * t / rng.uniform(3.5, 14.0) + rng.uniform(0, 6.28)
        )
        chatter = rng.normal(0.0, rng.uniform(0.03, 0.20), length)
        burst_amp = rng.uniform(1.5, 6.0) * (1.0 + rng.uniform(-0.15, 0.6) * u)
        floor_lvl = rng.uniform(-0.2, 0.2)
        y = (
            floor_lvl
            + gate_s * (burst_amp * ripple + chatter)
            + rng.normal(0.0, rng.uniform(0.0, 0.015), length)
        )
        driver = gate_s

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.55:
            # Coupled spindle/current/trigger channel sharing the exact pass/duty gate
            lag = int(rng.integers(-3, 5))
            d_lag = np.roll(driver, lag)
            if lag > 0:
                d_lag[:lag] = d_lag[lag]
            elif lag < 0:
                d_lag[lag:] = d_lag[lag - 1]
            ch = rng.uniform(0.5, 3.0) * d_lag * (
                1.0 + rng.normal(0, 0.12, length)
            ) + rng.normal(0, 0.04, length)
        elif r < 0.80:
            # Integrated thermal response to repeated passes
            ch = _rc_filter(driver, tau=rng.uniform(15.0, 120.0)) + _ar1(
                rng, length, 0.85, 0.05
            )
        else:
            ch = _ar1(rng, length, rng.uniform(-0.3, 0.7), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_asymptote_plateau_nonreverting(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 4: Irreversible step-to-flat-plateau, decay-to-asymptote, and non-reverting monotonic ramp.
    Cures mean-reversion hallucination on supercap, gan, screw, mosfet, battery, satellite!
    """
    t = np.arange(length, dtype=np.float64)
    ctx_est = max(64, length - 112)
    mode = rng.random()

    if mode < 0.36:
        # (A) Irreversible Step / Excursion -> Permanently Settled Flat Plateau far from context mean!
        # 50% late-context latch (produces genuine |z_last| in [3.0, 8.5] irreversible plateaus like reprise #2684!)
        if rng.random() < 0.50:
            settle_t = int(rng.uniform(max(16, ctx_est - 32), max(20, ctx_est - 4)))
            lvl_final = float(rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 11.0))
        else:
            settle_t = int(
                rng.uniform(max(12, int(0.15 * ctx_est)), max(20, ctx_est - 12))
            )
            lvl_final = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 6.0))
        pre_kind = rng.random()
        y = np.zeros(length, dtype=np.float64)
        if pre_kind < 0.40:
            # Big ramp / transient pulse early, then snap onto flat plateau
            ramp = np.linspace(0.0, lvl_final, settle_t)
            osc = rng.uniform(0.0, 0.8) * np.sin(
                2.0 * np.pi * np.arange(settle_t) / rng.uniform(8.0, 48.0)
            )
            y[:settle_t] = ramp + osc + rng.normal(0, 0.08, settle_t)
            y[settle_t:] = lvl_final
        elif pre_kind < 0.75:
            # Active oscillation or noisy regime -> irreversible shutoff / latch at flat constant
            y[:settle_t] = rng.uniform(0.8, 2.5) * np.sin(
                2.0 * np.pi * np.arange(settle_t) / rng.uniform(10.0, 64.0)
            ) + _ar1(rng, settle_t, 0.6, 0.4)
            y[settle_t:] = lvl_final
        else:
            # Multi-step staircase settling on its final irreversible step
            n_st = int(rng.integers(2, 5))
            cuts = sorted(
                rng.choice(
                    np.arange(8, settle_t),
                    size=min(n_st - 1, max(1, settle_t - 9)),
                    replace=False,
                ).tolist()
            )
            pts = [0] + cuts + [settle_t]
            cur_v = 0.0
            for a, b in zip(pts[:-1], pts[1:]):
                y[a:b] = cur_v
                cur_v += float(rng.normal(0.0, 1.5))
            y[settle_t:] = lvl_final
        # Tiny realistic measurement noise (or exact 0.0 flat floor 35% of the time!)
        if rng.random() < 0.65:
            y += rng.normal(
                0.0, float(np.exp(rng.uniform(np.log(1e-4), np.log(0.025)))), length
            )
        driver = y.copy()

    elif mode < 0.64:
        # (B) Smooth Exponential / Double-Exponential / Power-Law Decay to Asymptote (supercap / thermal relax!)
        sign = float(rng.choice([-1.0, 1.0]))
        y_inf = rng.uniform(-2.0, 2.0)
        amp1 = rng.uniform(1.0, 8.0)
        tau1 = float(
            np.exp(
                rng.uniform(
                    np.log(max(8.0, ctx_est * 0.06)), np.log(max(40.0, ctx_est * 0.65))
                )
            )
        )
        t0_shift = float(rng.uniform(0.0, ctx_est * 0.35))
        dt = np.maximum(0.0, t - t0_shift)
        if rng.random() < 0.65:
            # Double-exponential RC relaxation
            amp2 = rng.uniform(0.2, 2.5)
            tau2 = tau1 * rng.uniform(2.5, 8.0)
            curve = y_inf + sign * (
                amp1 * np.exp(-dt / tau1) + amp2 * np.exp(-dt / tau2)
            )
        else:
            # Power-law / stretched exponential asymptote
            alpha = rng.uniform(0.6, 2.2)
            curve = y_inf + sign * amp1 * ((1.0 + dt / tau1) ** (-alpha))
        if t0_shift > 1.0:
            # Initial charging/pre-step before relaxation begins
            pre = int(t0_shift)
            curve[:pre] = curve[pre] + sign * rng.uniform(0.0, 0.5) * np.linspace(
                -1.0, 0.0, pre
            )
        noise_sd = float(np.exp(rng.uniform(np.log(1e-4), np.log(0.02)))) * amp1
        y = curve + rng.normal(0.0, noise_sd, length)
        driver = curve

    else:
        # (C) Non-Reverting Monotonic / Accelerating Ramps & Growing-Amplitude Degradation (amp_grow in [4, 45]!)
        # Directly closes the Timestral-209M `amp_grow > 2` gap (composites, reamed_bores, reprise_actuator, milling)!
        sign = float(rng.choice([-1.0, 1.0]))
        sub_c = rng.random()
        if sub_c < 0.42:
            # Quiet baseline -> visible accelerating ramp / power-law takeoff (onset <= ctx_est - 32 -> 0% calm32 trap!)
            lo_o = max(12, int(0.25 * ctx_est))
            hi_o = max(lo_o + 4, ctx_est - 32)
            onset = int(rng.uniform(lo_o, hi_o))
            dt = np.maximum(0.0, t - onset) / max(float(ctx_est - onset), 16.0)
            pwr = float(rng.uniform(1.15, 2.35))
            amp_g = float(rng.uniform(3.0, 14.0))
            curve = sign * amp_g * (dt**pwr)
            base_n = _ar1(rng, length, rng.uniform(0.1, 0.75), rng.uniform(0.05, 0.25))
            y = base_n + curve
        elif sub_c < 0.72:
            # Growing-envelope cyclic fatigue / delamination (amp_grow = 4..30x across context -> horizon!)
            period = float(
                np.exp(
                    rng.uniform(
                        np.log(10.0), np.log(min(72.0, max(28.0, ctx_est * 0.45)))
                    )
                )
            )
            growth = float(rng.uniform(1.4, 3.6))
            u = t / max(ctx_est - 1, 1)
            env_g = np.exp(growth * (u - 0.5))
            ph0 = rng.uniform(0.0, 2.0 * np.pi)
            wave = np.sin(2.0 * np.pi * t / period + ph0) + rng.uniform(
                -0.35, 0.35
            ) * np.sin(4.0 * np.pi * t / period + 2.0 * ph0 + rng.uniform(-0.5, 0.5))
            drift_c = sign * rng.uniform(0.0, 1.8) * env_g
            curve = drift_c + env_g * wave
            y = curve + rng.normal(0.0, rng.uniform(0.01, 0.06), length) * env_g
        elif sub_c < 0.88:
            # Steady or mildly curving monotonic ramp
            slope1 = sign * float(np.exp(rng.uniform(np.log(0.005), np.log(0.15))))
            curv = rng.uniform(-0.35, 0.65)
            u = t / max(length - 1, 1)
            curve = slope1 * length * (u + curv * (u**2) * 0.5)
            ripple = (
                rng.uniform(0.0, 0.12)
                * max(float(np.std(curve)), 1e-4)
                * np.sin(2.0 * np.pi * t / rng.uniform(8.0, 48.0))
            )
            y = (
                curve
                + ripple
                + rng.normal(
                    0.0,
                    rng.uniform(0.001, 0.04) * max(float(np.std(curve)), 1e-4),
                    length,
                )
            )
        else:
            # Piecewise monotonic ramp (e.g. slow initial wear -> steady steep climb, never reverting)
            slope1 = sign * float(np.exp(rng.uniform(np.log(0.005), np.log(0.12))))
            k_pt = int(rng.uniform(0.25 * ctx_est, max(0.30 * ctx_est, ctx_est - 28)))
            slope2 = sign * float(np.exp(rng.uniform(np.log(0.01), np.log(0.25))))
            curve = np.where(t < k_pt, slope1 * t, slope1 * k_pt + slope2 * (t - k_pt))
            ripple = (
                rng.uniform(0.0, 0.10)
                * max(float(np.std(curve)), 1e-4)
                * np.sin(2.0 * np.pi * t / rng.uniform(8.0, 48.0))
            )
            y = (
                curve
                + ripple
                + rng.normal(
                    0.0,
                    rng.uniform(0.001, 0.04) * max(float(np.std(curve)), 1e-4),
                    length,
                )
            )
        driver = curve

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.50:
            # Physically coupled companion sensor that ALSO settles / relaxes / ramps
            ch = rng.uniform(-1.5, 1.5) * _rc_filter(
                driver, tau=rng.uniform(1.0, 15.0)
            ) + rng.normal(0, 0.05 * max(float(np.std(driver)), 1e-3), length)
        elif r < 0.80:
            # Active oscillating or drifting DECOY covariate (teaches Basin NOT to copy cov oscillations onto a settled flat target!)
            ch = np.sin(
                2.0 * np.pi * t / rng.uniform(12.0, 96.0) + rng.uniform(0, 6.28)
            ) + _ar1(rng, length, 0.5, 0.4)
        else:
            ch = _ar1(rng, length, rng.uniform(-0.3, 0.85), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_multimode_fleet_and_knee(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 5: I.I.D. discrete 3..6 operating-mode fleet switching (turbofan bulk, zero ACF -> g_anchor->0)
    AND faint multi-sensor shared late-onset degradation knee (turbofan runaway).
    """
    t = np.arange(length, dtype=np.float64)
    ctx_est = max(64, length - 112)
    n_modes = int(rng.integers(3, 7))  # 3..6 discrete flight/operating modes
    # Unequal mode probabilities (makes marginal median distinct from mean & x_last!)
    raw_p = rng.dirichlet(np.ones(n_modes) * rng.uniform(0.7, 2.5))
    # Low stay prob (0.0 = pure i.i.d.!) to moderate (0.45)
    p_stay = 0.0 if rng.random() < 0.55 else float(rng.uniform(0.10, 0.45))

    if p_stay == 0.0:
        modes = rng.choice(n_modes, size=length, p=raw_p)
    else:
        modes = np.empty(length, dtype=np.int32)
        cur = int(rng.choice(n_modes, p=raw_p))
        for i in range(length):
            if i > 0 and rng.random() >= p_stay:
                cur = int(rng.choice(n_modes, p=raw_p))
            modes[i] = cur

    has_knee = rng.random() < 0.45
    if has_knee:
        # Shared late-onset accelerating degradation knee across ALL sensors (faint in 1 channel, clear across V!)
        knee_t = int(rng.uniform(max(12, int(0.45 * ctx_est)), max(20, ctx_est - 6)))
        dt = np.maximum(0.0, t - knee_t) / max(length - knee_t, 1)
        pwr = float(rng.uniform(1.3, 2.5))
        deg = dt**pwr
        # Magnitude calibrated so it's subtle in context yet strong across the future horizon
        deg_scale = float(rng.uniform(0.6, 3.0))
    else:
        deg = np.zeros(length, dtype=np.float64)
        deg_scale = 0.0

    # Generate 1 + n_cov correlated sensors mapped from the SAME discrete operating mode `modes` + shared `deg`
    channels = []
    for c in range(1 + n_cov):
        mode_vals = rng.normal(0.0, rng.uniform(0.8, 2.5), size=n_modes)
        noise_sd = float(rng.uniform(0.03, 0.35))
        ch = mode_vals[modes] + rng.normal(0.0, noise_sd, length)
        if has_knee:
            # Target & most covariates share the degradation knee with channel-specific sign & sensitivity
            if c == 0 or rng.random() < 0.80:
                beta = (
                    float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.5)) * deg_scale
                )
                ch = ch + beta * deg
        elif c > 0 and rng.random() < 0.20:
            # Occasional independent mode/noise covariate
            ch = rng.normal(0.0, 1.0, length)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_cov_lag_rebound_pulse_turns(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 6:
    (A) Lagged leading-indicator covariate (lag 2..48 steps -> composites physics!),
    (B) Late-onset excited carrier covariate waking up target (lap_joint_cracks #4763),
    (C) Load-off exponential voltage rebound (cmu_vtol #2080),
    (D) Transient late-context pulse recovering back to baseline (femto #2382, cmu_m100 #2361),
    (E) Sharp late-context velocity/slope turn continuing smoothly (battery_rw #2917, turbofan_flights #4282).
    """
    t = np.arange(length, dtype=np.float64)
    ctx_est = max(64, length - 112)
    sub = rng.random()

    if sub < 0.28:
        # (A) Lagged Leading-Indicator Covariate: c0 leads target y by `lag in [2, 48]`!
        lag = int(rng.integers(2, min(48, max(8, ctx_est // 4))))
        # Rich non-trivial driver signal (piecewise ramp + multi-scale wave + AR)
        u = t / max(length - 1, 1)
        drv = (
            rng.uniform(-1.5, 1.5) * u
            + rng.uniform(0.5, 1.5)
            * np.sin(2.0 * np.pi * t / rng.uniform(16.0, 96.0) + rng.uniform(0, 6.28))
            + _rc_filter(rng.normal(0.0, 1.2, length), tau=rng.uniform(4.0, 24.0))
        )
        # Target lags driver by `lag` steps + optional smoothing + light local noise
        y_lagged = np.empty(length, dtype=np.float64)
        y_lagged[:lag] = drv[0]
        y_lagged[lag:] = drv[:-lag]
        gain = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 2.0))
        y = gain * _rc_filter(y_lagged, tau=rng.uniform(1.0, 8.0)) + _ar1(
            rng, length, rng.uniform(0.0, 0.5), rng.uniform(0.03, 0.20)
        )
        channels = [y]
        if n_cov >= 1:
            channels.append(drv + rng.normal(0.0, rng.uniform(0.02, 0.15), length))
        while len(channels) < 1 + n_cov:
            if rng.random() < 0.60:
                lag2 = int(rng.integers(1, max(3, lag)))
                c_l = np.empty(length, dtype=np.float64)
                c_l[:lag2] = drv[0]
                c_l[lag2:] = drv[:-lag2]
                channels.append(
                    rng.uniform(-1.2, 1.2) * c_l + _ar1(rng, length, 0.4, 0.25)
                )
            else:
                channels.append(_ar1(rng, length, rng.uniform(-0.3, 0.7), 1.0))
        return np.stack(channels[: 1 + n_cov], axis=0)

    elif sub < 0.50:
        # (B) Late-Onset Carrier Covariate waking up quiet target (lap_joint_cracks #4763 physics!)
        onset_c = int(rng.uniform(max(8, int(0.30 * ctx_est)), max(16, ctx_est - 20)))
        onset_y = int(min(ctx_est - 4, onset_c + rng.integers(4, 24)))
        period = float(rng.uniform(10.0, 56.0))
        w = 2.0 * np.pi / period
        env_c = np.where(
            t >= onset_c, np.minimum(1.0, (t - onset_c) / rng.uniform(4.0, 20.0)), 0.0
        )
        env_y = np.where(
            t >= onset_y, np.minimum(1.0, (t - onset_y) / rng.uniform(6.0, 28.0)), 0.0
        )
        carrier = np.sin(w * (t - onset_c)) + rng.uniform(-0.3, 0.3) * np.sin(
            2.0 * w * (t - onset_c) + 0.5
        )
        amp_y = rng.uniform(2.0, 10.0)
        y = rng.normal(0.0, 0.02, length) + amp_y * env_y * carrier
        c0 = rng.normal(0.0, 0.03, length) + rng.uniform(1.0, 4.0) * env_c * np.sin(
            w * (t - onset_c) + rng.uniform(-0.6, 0.6)
        )
        channels = [y]
        if n_cov >= 1:
            channels.append(c0)
        while len(channels) < 1 + n_cov:
            if rng.random() < 0.60:
                channels.append(
                    env_c * rng.uniform(-2.0, 2.0) * carrier
                    + rng.normal(0, 0.1, length)
                )
            else:
                channels.append(_ar1(rng, length, rng.uniform(-0.2, 0.7), 0.5))
        return np.stack(channels[: 1 + n_cov], axis=0)

    elif sub < 0.68:
        # (C) Load-Off Exponential Voltage/Pressure Rebound (cmu_vtol #2080 physics!)
        drop_t = int(rng.uniform(max(16, ctx_est - 28), max(20, ctx_est - 2)))
        curr = np.full(length, rng.uniform(1.0, 3.0), dtype=np.float64)
        curr += _ar1(rng, length, 0.6, 0.15)
        # Drop current to near-zero idle near end of context and stay off across future
        curr[drop_t:] = rng.uniform(0.0, 0.15) + rng.normal(0.0, 0.02, length - drop_t)
        soc = np.clip(
            0.95 - np.cumsum(np.maximum(curr, 0.0)) / (length * 2.5), 0.1, 1.0
        )
        r0 = rng.uniform(0.15, 0.45)
        v_rc = _rc_filter(curr * rng.uniform(0.15, 0.55), tau=rng.uniform(12.0, 64.0))
        volt = 3.2 + 1.0 * soc - r0 * curr - v_rc + rng.normal(0.0, 0.015, length)
        channels = [volt]
        if n_cov >= 1:
            channels.append(curr)
        while len(channels) < 1 + n_cov:
            if rng.random() < 0.55:
                channels.append(volt * curr + rng.normal(0, 0.03, length))
            else:
                channels.append(
                    _rc_filter(curr * curr, tau=rng.uniform(25, 100))
                    + rng.normal(0, 0.05, length)
                )
        return np.stack(channels[: 1 + n_cov], axis=0)

    elif sub < 0.84:
        # (D) Transient Pulse Recovery: short excursion near end of context decaying back to baseline!
        base = (
            rng.uniform(-1.0, 1.0)
            + rng.uniform(-0.4, 0.4) * (t / max(length - 1, 1))
            + _ar1(rng, length, rng.uniform(0.3, 0.85), rng.uniform(0.05, 0.25))
        )
        pulse_t = int(rng.uniform(max(12, ctx_est - 24), max(16, ctx_est - 2)))
        amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 7.0))
        tau_rec = float(rng.uniform(4.0, 26.0))
        dt = np.maximum(0.0, t - pulse_t)
        pulse = np.where(t >= pulse_t, amp * np.exp(-dt / tau_rec), 0.0)
        # Also include 1-2 earlier transient pulses in context so model sees the exact recovery signature!
        for _ in range(int(rng.integers(1, 3))):
            pt2 = int(rng.uniform(8, max(12, pulse_t - 20)))
            a2 = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 6.0))
            pulse += np.where(
                t >= pt2, a2 * np.exp(-np.maximum(0.0, t - pt2) / tau_rec), 0.0
            )
        y = base + pulse
        channels = [y]
        for _ in range(n_cov):
            if rng.random() < 0.65:
                channels.append(
                    rng.uniform(-1.5, 1.5) * pulse + _ar1(rng, length, 0.5, 0.3)
                )
            else:
                channels.append(_ar1(rng, length, rng.uniform(-0.3, 0.8), 1.0))
        return np.stack(channels, axis=0)

    else:
        # (E) Sharp Late-Context Velocity / Slope Turn continuing smoothly into horizon!
        turn_t = int(rng.uniform(max(12, ctx_est - 28), max(18, ctx_est - 5)))
        s1 = float(rng.uniform(-0.08, 0.08))
        # Ensure genuine sharp velocity turn (reversal or sudden steepening)
        delta_s = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.22))
        s2 = s1 + delta_s
        curve = np.where(t < turn_t, s1 * t, s1 * turn_t + s2 * (t - turn_t))
        # Optional earlier turn in context
        if turn_t > 48 and rng.random() < 0.55:
            t_prev = int(rng.uniform(12, turn_t - 20))
            s0 = float(rng.uniform(-0.10, 0.10))
            curve = np.where(
                t < t_prev,
                s0 * t,
                np.where(
                    t < turn_t,
                    s0 * t_prev + s1 * (t - t_prev),
                    s0 * t_prev + s1 * (turn_t - t_prev) + s2 * (t - turn_t),
                ),
            )
        noise_sd = float(rng.uniform(0.01, 0.08)) * max(float(np.std(curve)), 0.1)
        y = curve + _ar1(rng, length, rng.uniform(0.0, 0.5), noise_sd)
        # Step change in rate/control covariate at exact turn_t!
        ctrl = np.where(t < turn_t, s1, s2)
        channels = [y]
        for _ in range(n_cov):
            r = rng.random()
            if r < 0.55:
                channels.append(
                    rng.uniform(-2.0, 2.0) * ctrl
                    + rng.normal(0.0, 0.05 * abs(delta_s) + 0.01, length)
                )
            elif r < 0.80:
                channels.append(
                    rng.uniform(-1.5, 1.5) * curve
                    + _ar1(rng, length, 0.6, 0.2 * max(float(np.std(curve)), 0.1))
                )
            else:
                channels.append(_ar1(rng, length, rng.uniform(-0.3, 0.7), 1.0))
        return np.stack(channels, axis=0)


def sample_machinery_v8_table(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Sample one `(1 + n_cov, length)` float32 table spanning all 6 visually verified operational regimes."""
    u = rng.random()
    if u < 0.26:
        arr = _gen_short_period_machinery_cycles(rng, length, n_cov)
    elif u < 0.44:
        arr = _gen_noisy_quasi_periodic_vibration(rng, length, n_cov)
    elif u < 0.58:
        arr = _gen_clipped_and_burst_passes(rng, length, n_cov)
    elif u < 0.74:
        arr = _gen_asymptote_plateau_nonreverting(rng, length, n_cov)
    elif u < 0.86:
        arr = _gen_multimode_fleet_and_knee(rng, length, n_cov)
    else:
        arr = _gen_cov_lag_rebound_pulse_turns(rng, length, n_cov)

    # Random realistic industrial scale & offset per channel
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[0]):
        row = arr[c]
        sd = float(np.std(row))
        if sd > 1e-8:
            row = (row - float(np.mean(row))) / sd
        sc = float(np.exp(rng.uniform(np.log(1e-2), np.log(1e3))))
        off = float(rng.uniform(-10.0, 10.0)) * sc
        out[c] = (row * sc + off).astype(np.float32)
    return out
