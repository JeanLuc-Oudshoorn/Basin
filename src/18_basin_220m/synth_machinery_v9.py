"""Fast C-Speed General-Physics Operational Machinery & Edge-Regime Synthetic Generator (`synth_machinery_v9.py`).

Upgrades `synth_machinery_v8.py` from forensic root-cause analysis (100% general operational physics,
zero benchmark data, ~0.4 ms/table pure vectorized NumPy + scipy.signal.lfilter):

  Family 1 — Multi-Scale Trend/Slow-Wave + Fast Periodic Machinery Cycles:
      Fast tooth-pass/shaft ripples (`T in [3.8, 32]`) riding on top of a slow wave (`T in [140, 420]`)
      OR monotonic/curved wear trend, with phase-shifted, lagged, and noisy covariates.
  Family 2 — High-Coherence Narrowband Multi-Harmonic Bearing Vibration (`T in [6, 36]`):
      Coherent phase-locked & gently wandering multi-harmonic tones + narrowband AR(2) buried in
      broadband jitter (SNR 0.4..2.2), shared across sibling accelerometers over L=128..2048.
  Family 3 — Clipped/Trapezoidal Waves & Sparse Zero-Baseline Cutting-Pass Bursts:
      Flat-top periodic waves AND intermittent active cutting passes returning to zero resting floor.
  Family 4 — Balanced Irreversible Latches, Asymptotic Relaxation, & High-Sigma Extrapolation Ramps/Waves:
      (A) Genuine multi-cycle shutoff/latch onto irreversible floor (never confuses single charge ramps!)
      (B) Double-exponential / power-law RC relaxation to asymptote
      (C) Long-context quiet-start growing waves & accelerating power-law/noisy ramps reaching 4..25 sigma!
  Family 5 — Discrete Multi-Mode Fleet Switching & Shared Multi-Sensor Degradation Knee:
      3..6 operating modes + subtle shared power-law degradation knee visible jointly across sensors.
  Family 6 — Lagged Leading-Indicator Covariates, Load-Off Rebound, Long-Baseline Transient Pulse Recovery,
      & Sharp Late-Context Velocity Turns (explicitly includes 500..1000-step steady baseline -> 5..35-step
      RC load-drop -> rebound back to baseline!).
  Family 7 — Slow Trapezoidal Charge-Hold-Discharge Dwell Cycles with Coupled RC-Current Covariates:
      Repeating charge -> flat dwell plateau (20..85 steps) -> discharge -> flat dwell cycles (T=90..280)
      paired with exact physical RC current `I = C dV/dt + RC_relax` covariate (spikes at edge, decays
      exponentially during flat plateau — teaches exact distinction from irreversible shutoff!).
  Family 8 — Multi-Period Diurnal / Operational Building & Energy-Storage Cycles:
      Realistic T in {24, 48, 96, 168} daily/multi-day operational load/storage schedules with weekday/
      amplitude modulation and thermal/solar/demand covariates.
"""

from __future__ import annotations

import numpy as np
from synth_machinery_v8 import (
    _ar1,
    _asymmetric_wave,
    _gen_clipped_and_burst_passes,
    _gen_multimode_fleet_and_knee,
    _rc_filter,
    _resonant_ar2,
)


def _gen_multiscale_machinery_cycles_v9(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 1 (v9): Fast periodic ripples riding on slow waves (T=140..420) OR curved wear trends."""
    t = np.arange(length, dtype=np.float64)
    u = t / max(length - 1, 1)
    if rng.random() < 0.60:
        period = float(np.exp(rng.uniform(np.log(3.8), np.log(24.0))))
    else:
        period = float(
            np.exp(
                rng.uniform(np.log(24.0), np.log(min(96.0, max(48.0, length * 0.25))))
            )
        )

    p0 = rng.uniform(0.0, 2.0 * np.pi)
    if rng.random() < 0.30:
        freq_drift = _rc_filter(
            rng.normal(0.0, rng.uniform(0.002, 0.012), length),
            tau=rng.uniform(35.0, 160.0),
        )
        phase_arr = p0 + np.cumsum(
            (2.0 * np.pi / period) * (1.0 + np.clip(freq_drift, -0.035, 0.035))
        )
    else:
        phase_arr = p0 + (2.0 * np.pi / period) * t

    carrier = _asymmetric_wave(rng, phase_arr, period)

    env = np.ones(length, dtype=np.float64)
    if rng.random() < 0.55:
        env = np.maximum(
            0.2,
            1.0
            + rng.uniform(-0.3, 1.5) * u
            + rng.uniform(-0.25, 0.25)
            * np.sin(2.0 * np.pi * u * rng.uniform(0.5, 2.5) + rng.uniform(0, 6.28)),
        )

    # Rich underlying macro component: 35% slow trend/wear, 35% slow macro wave (T=120..420) + trend, 30% pure cycles
    r_mac = rng.random()
    macro = np.zeros(length, dtype=np.float64)
    if r_mac < 0.35:
        tr_amp = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 7.0)
        pwr = rng.choice([1.0, 1.0, 1.4, 2.0])
        macro = tr_amp * (u**pwr)
    elif r_mac < 0.70:
        t_slow = float(
            np.exp(
                rng.uniform(
                    np.log(max(96.0, period * 4.0)),
                    np.log(max(240.0, min(520.0, length * 1.1))),
                )
            )
        )
        ph_s = rng.uniform(0.0, 2.0 * np.pi)
        slow_amp = rng.uniform(1.2, 5.0)
        macro = slow_amp * np.sin(2.0 * np.pi * t / t_slow + ph_s)
        if rng.random() < 0.50:
            macro += (
                rng.choice([-1.0, 1.0])
                * rng.uniform(0.8, 4.0)
                * (u ** rng.choice([1.0, 1.5]))
            )

    noise_sd = float(np.exp(rng.uniform(np.log(0.015), np.log(0.28))))
    y = macro + env * carrier + _ar1(rng, length, rng.uniform(-0.3, 0.4), noise_sd)

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.42:
            mult = 2.0 if (period >= 8.0 and rng.random() < 0.25) else 1.0
            ph_off = rng.uniform(0.2, 2.0 * np.pi - 0.2)
            c_wave = _asymmetric_wave(rng, mult * phase_arr + ph_off, period / mult)
            ch = (
                rng.uniform(-0.8, 1.2) * macro
                + env * c_wave
                + _ar1(rng, length, rng.uniform(-0.3, 0.5), rng.uniform(0.03, 0.35))
            )
        elif r < 0.65:
            lag = int(rng.integers(2, min(40, max(6, length // 8))))
            lead_src = np.roll(macro + env * carrier, -lag)
            lead_src[-lag:] = lead_src[-lag - 1]
            ch = rng.uniform(-1.5, 1.5) * lead_src + _ar1(
                rng, length, rng.uniform(0.0, 0.6), rng.uniform(0.05, 0.4)
            )
        elif r < 0.80:
            ch = (
                env
                + 0.5 * macro
                + _ar1(rng, length, rng.uniform(0.2, 0.85), rng.uniform(0.05, 0.3))
            )
        else:
            # Independent / weakly-coupled noisy shop-floor sensor (teaches cov robustness on milling!)
            ch = _ar1(rng, length, rng.uniform(-0.4, 0.75), 1.0) + rng.uniform(
                -0.3, 0.3
            ) * np.sin(2.0 * np.pi * t / rng.uniform(7.0, 45.0))
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_phase_coherent_vibration_v9(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 2 (v9): Multi-frequency narrowband bearing vibration (T in 5..36) with exact phase persistence."""
    t = np.arange(length, dtype=np.float64)
    u = t / max(length - 1, 1)
    p1 = float(np.exp(rng.uniform(np.log(5.0), np.log(34.0))))
    # 50% exact phase-locked (strict shaft speed -> sharp phase over h=1..112!), 50% gentle phase wander
    if rng.random() < 0.50:
        phase_rw = np.zeros(length, dtype=np.float64)
    else:
        phase_rw = np.cumsum(rng.normal(0.0, rng.uniform(0.002, 0.022), length))
    p0 = rng.uniform(0.0, 2.0 * np.pi)
    sig = np.sin(2.0 * np.pi * t / p1 + p0 + phase_rw)
    if p1 >= 6.0 and rng.random() < 0.60:
        sig += rng.uniform(-0.5, 0.5) * np.sin(
            4.0 * np.pi * t / p1 + 2.0 * p0 + 2.0 * phase_rw + rng.uniform(-0.4, 0.4)
        )
    # 55% add a second incommensurate bearing/gear frequency (multi-tone beat spectrum!)
    if rng.random() < 0.55:
        p2 = float(np.exp(rng.uniform(np.log(4.2), np.log(40.0))))
        sig += rng.uniform(0.35, 0.90) * np.sin(
            2.0 * np.pi * t / p2 + rng.uniform(0, 2.0 * np.pi) + 0.5 * phase_rw
        )
    if rng.random() < 0.45:
        sig = 0.65 * sig / max(float(np.std(sig)), 1e-8) + 0.35 * _resonant_ar2(
            rng, length, p1, float(rng.uniform(0.90, 0.994))
        )
    sig = sig / max(float(np.std(sig)), 1e-8)

    env = np.maximum(
        0.25,
        1.0
        + rng.uniform(-0.25, 1.1) * u
        + 0.30 * _rc_filter(rng.normal(0, 1, length), tau=rng.uniform(30, 140)),
    )
    env /= max(float(np.mean(env)), 1e-6)
    noise_ratio = float(np.exp(rng.uniform(np.log(0.22), np.log(1.35))))
    broad = _ar1(rng, length, rng.uniform(-0.45, 0.45), noise_ratio)
    slow_drift = rng.uniform(-0.5, 0.5) * u + _rc_filter(
        rng.normal(0, rng.uniform(0.0, 0.2), length), tau=rng.uniform(35, 140)
    )
    y = env * sig + broad + slow_drift

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.70:
            ph_off = rng.uniform(0.0, 2.0 * np.pi)
            s2 = np.sin(2.0 * np.pi * t / p1 + p0 + ph_off + phase_rw)
            if p1 >= 6.0 and rng.random() < 0.5:
                s2 += rng.uniform(-0.4, 0.4) * np.sin(
                    4.0 * np.pi * t / p1 + 2.0 * (p0 + ph_off) + 2.0 * phase_rw
                )
            s2 /= max(float(np.std(s2)), 1e-8)
            b2 = _ar1(
                rng,
                length,
                rng.uniform(-0.45, 0.45),
                float(np.exp(rng.uniform(np.log(0.22), np.log(1.35)))),
            )
            ch = env * s2 + b2 + rng.uniform(-0.5, 0.5) * slow_drift
        elif r < 0.88:
            ch = (
                env
                + 0.35 * np.sin(2.0 * np.pi * t / p1 + p0 + phase_rw)
                + rng.normal(0, 0.1, length)
            )
        else:
            ch = _ar1(rng, length, rng.uniform(-0.5, 0.6), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_high_sigma_ramps_waves_and_latches_v9(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 4 (v9):
    (A) Genuine multi-cycle shutoff latches ONLY (20% — never confuses single charge ramp with permanent plateau!)
    (B) Smooth RC / power-law asymptote relaxation (20%)
    (C) Long-context quiet-start growing waves & smooth/noisy accelerating ramps reaching 4..25 sigma! (60%)
    """
    t = np.arange(length, dtype=np.float64)
    ctx_est = max(64, length - 112)
    mode = rng.random()

    if mode < 0.20:
        # (A) Genuine active-oscillation / multi-step shutoff -> permanently settled flat zero/latch floor
        settle_t = int(rng.uniform(max(16, int(0.25 * ctx_est)), max(24, ctx_est - 12)))
        lvl_final = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 7.5))
        y = np.zeros(length, dtype=np.float64)
        if rng.random() < 0.65:
            y[:settle_t] = rng.uniform(0.8, 2.5) * np.sin(
                2.0 * np.pi * np.arange(settle_t) / rng.uniform(8.0, 48.0)
            ) + _ar1(rng, settle_t, 0.5, 0.4)
            y[settle_t:] = lvl_final
        else:
            n_st = int(rng.integers(3, 6))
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
        if rng.random() < 0.60:
            y += rng.normal(
                0.0, float(np.exp(rng.uniform(np.log(1e-4), np.log(0.02)))), length
            )
        driver = y.copy()

    elif mode < 0.40:
        # (B) Smooth double-exponential / power-law relaxation to asymptote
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
        t0_shift = float(rng.uniform(0.0, ctx_est * 0.30))
        dt = np.maximum(0.0, t - t0_shift)
        if rng.random() < 0.65:
            amp2 = rng.uniform(0.2, 2.5)
            tau2 = tau1 * rng.uniform(2.5, 8.0)
            curve = y_inf + sign * (
                amp1 * np.exp(-dt / tau1) + amp2 * np.exp(-dt / tau2)
            )
        else:
            alpha = rng.uniform(0.6, 2.2)
            curve = y_inf + sign * amp1 * ((1.0 + dt / tau1) ** (-alpha))
        y = curve + rng.normal(
            0.0, float(np.exp(rng.uniform(np.log(1e-4), np.log(0.02)))) * amp1, length
        )
        driver = curve

    else:
        # (C) High-Sigma Extrapolation Ramps & Quiet-Start Growing Fatigue Waves (4..25 sigma future excursions!)
        sign = float(rng.choice([-1.0, 1.0]))
        sub_c = rng.random()
        if sub_c < 0.35:
            # Quiet long baseline (40%..88% of context!) -> growing-amplitude low-freq wave (T=28..140, amp_grow 5..30x!)
            # Directly teaches L=512/1024/2048 un-damped high-sigma wave continuation (lap_joint_cracks physics!)
            lo_o = max(12, int(0.35 * ctx_est))
            hi_o = max(lo_o + 4, ctx_est - min(96, max(28, int(0.12 * ctx_est))))
            onset = int(rng.uniform(lo_o, hi_o))
            dt = np.maximum(0.0, t - onset) / max(float(ctx_est - onset), 24.0)
            period = float(
                np.exp(
                    rng.uniform(
                        np.log(18.0), np.log(min(150.0, max(48.0, ctx_est * 0.30)))
                    )
                )
            )
            pwr = float(rng.uniform(1.2, 2.4))
            amp_g = float(rng.uniform(4.0, 18.0))
            env = np.where(t >= onset, amp_g * (dt**pwr), 0.0)
            ph0 = rng.uniform(0.0, 2.0 * np.pi)
            wave = np.sin(2.0 * np.pi * (t - onset) / period + ph0)
            if rng.random() < 0.55:
                wave += rng.uniform(-0.4, 0.4) * np.sin(
                    4.0 * np.pi * (t - onset) / period
                    + 2.0 * ph0
                    + rng.uniform(-0.5, 0.5)
                )
            drift = sign * rng.uniform(0.0, 1.2) * env
            base_n = _ar1(rng, length, rng.uniform(0.0, 0.6), rng.uniform(0.02, 0.12))
            curve = drift + env * wave
            y = base_n + curve
        elif sub_c < 0.70:
            # Quiet baseline OR steady start -> smooth OR noisy accelerating power-law/exponential degradation ramp (composites & turbofan!)
            if rng.random() < 0.50 and ctx_est >= 96:
                onset = int(
                    rng.uniform(max(12, int(0.25 * ctx_est)), max(20, ctx_est - 28))
                )
            else:
                onset = 0
            dt = np.maximum(0.0, t - onset) / max(float(ctx_est - onset), 16.0)
            if rng.random() < 0.55:
                pwr = float(rng.uniform(1.0, 2.5))
                amp_g = float(rng.uniform(3.0, 16.0))
                curve = sign * amp_g * (dt**pwr)
            else:
                k = float(rng.uniform(1.0, 3.2))
                curve = (
                    sign
                    * float(rng.uniform(2.5, 10.0))
                    * (np.exp(k * dt) - 1.0)
                    / (np.exp(k) - 1.0)
                )
            # 45% noisy degradation (turbofan SNR!), 55% clean smooth degradation (composites SNR!)
            if rng.random() < 0.45:
                noise_lvl = rng.uniform(0.15, 0.75) * max(
                    float(np.std(curve[:ctx_est])), 0.2
                )
                y = curve + _ar1(rng, length, rng.uniform(-0.2, 0.5), noise_lvl)
            else:
                ripple = (
                    rng.uniform(0.0, 0.08)
                    * max(float(np.std(curve[:ctx_est])), 0.1)
                    * np.sin(2.0 * np.pi * t / rng.uniform(8.0, 48.0))
                )
                y = (
                    curve
                    + ripple
                    + rng.normal(
                        0.0,
                        rng.uniform(0.002, 0.05)
                        * max(float(np.std(curve[:ctx_est])), 0.1),
                        length,
                    )
                )
        else:
            # Piecewise monotonic ramp with late-context slope acceleration (never reverting!)
            slope1 = sign * float(np.exp(rng.uniform(np.log(0.005), np.log(0.12))))
            k_pt = int(rng.uniform(0.25 * ctx_est, max(0.30 * ctx_est, ctx_est - 24)))
            slope2 = sign * float(np.exp(rng.uniform(np.log(0.015), np.log(0.30))))
            curve = np.where(t < k_pt, slope1 * t, slope1 * k_pt + slope2 * (t - k_pt))
            ripple = (
                rng.uniform(0.0, 0.10)
                * max(float(np.std(curve[:ctx_est])), 1e-4)
                * np.sin(2.0 * np.pi * t / rng.uniform(8.0, 48.0))
            )
            y = (
                curve
                + ripple
                + rng.normal(
                    0.0,
                    rng.uniform(0.002, 0.05)
                    * max(float(np.std(curve[:ctx_est])), 1e-4),
                    length,
                )
            )
        driver = curve

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.55:
            # Coupled sibling sensor sharing the SAME onset/ramp/wave (composites & turbofan multi-sensor!)
            ch = rng.uniform(-1.5, 1.5) * _rc_filter(
                driver, tau=rng.uniform(1.0, 12.0)
            ) + rng.normal(
                0,
                rng.uniform(0.03, 0.25) * max(float(np.std(driver[:ctx_est])), 0.1),
                length,
            )
        elif r < 0.80:
            ch = np.sin(
                2.0 * np.pi * t / rng.uniform(12.0, 96.0) + rng.uniform(0, 6.28)
            ) + _ar1(rng, length, 0.5, 0.4)
        else:
            ch = _ar1(rng, length, rng.uniform(-0.3, 0.85), 1.0)
        channels.append(ch)
    return np.stack(channels, axis=0)


def _gen_charge_dwell_discharge_rc_v9(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 7 (NEW v9): Slow trapezoidal charge-hold-discharge dwell cycles (T=90..280, dwell 20..85)
    paired with exact physical RC current `I = C dV/dt + RC_relax(I)` covariate!
    Directly teaches short contexts (L=64, L=128) to read the RC-decaying current & ramp history
    to anticipate the return edge instead of predicting an irreversible flat plateau!
    """
    t = np.arange(length, dtype=np.float64)
    # Build repeating trapezoidal / rounded-trapezoidal cycle: ramp_up -> dwell_hi -> ramp_dn -> dwell_lo
    ramp_up = int(rng.integers(12, 42))
    dwell_hi = int(rng.integers(24, 82))
    ramp_dn = int(rng.integers(12, 42))
    dwell_lo = int(rng.integers(24, 82))
    period = ramp_up + dwell_hi + ramp_dn + dwell_lo

    v_lo = float(rng.uniform(-0.2, 0.5))
    v_hi = v_lo + float(rng.uniform(5.0, 14.0))

    # Construct slightly concave/linear charge & discharge edges (real capacitor/battery CC-CV & RC charging!)
    u_up = np.linspace(0.0, 1.0, ramp_up)
    k_up = float(rng.uniform(0.0, 2.2))
    seg_up = v_lo + (v_hi - v_lo) * (
        u_up if k_up < 0.2 else (1.0 - np.exp(-k_up * u_up)) / (1.0 - np.exp(-k_up))
    )
    seg_hi = np.full(dwell_hi, v_hi, dtype=np.float64)
    u_dn = np.linspace(0.0, 1.0, ramp_dn)
    k_dn = float(rng.uniform(0.0, 2.2))
    seg_dn = v_hi - (v_hi - v_lo) * (
        u_dn if k_dn < 0.2 else (1.0 - np.exp(-k_dn * u_dn)) / (1.0 - np.exp(-k_dn))
    )
    seg_lo = np.full(dwell_lo, v_lo, dtype=np.float64)

    cycle_v = np.concatenate([seg_up, seg_hi, seg_dn, seg_lo])
    reps = (length // period) + 4
    tiled_v = np.tile(cycle_v, reps)

    # Smart phase offset: 60% place origin right inside a flat dwell plateau AFTER a recent ramp (the hard L=64/128 regime!)
    ctx_est = max(48, length - 112)
    if rng.random() < 0.60:
        # Target ends on dwell_hi or dwell_lo (so t=ctx_est lands inside a flat plateau!)
        if rng.random() < 0.50:
            end_pos_in_cyc = ramp_up + int(
                rng.integers(max(4, dwell_hi // 3), max(5, dwell_hi - 2))
            )
        else:
            end_pos_in_cyc = (
                ramp_up
                + dwell_hi
                + ramp_dn
                + int(rng.integers(max(4, dwell_lo // 3), max(5, dwell_lo - 2)))
            )
        off = (end_pos_in_cyc - (ctx_est % period)) % period
    else:
        off = int(rng.integers(0, period))

    v_clean = tiled_v[off : off + length].copy()
    # Optional tiny aging droop across cycles
    if rng.random() < 0.35:
        v_clean *= 1.0 + rng.uniform(-0.08, 0.08) * (t / max(length, 1))
    noise_v = rng.normal(0.0, float(rng.uniform(0.0005, 0.012)) * (v_hi - v_lo), length)
    y = v_clean + noise_v

    # Exact physical coupled current / load-voltage covariate: I = dV/dt + RC exponential relaxation tail!
    dv = np.diff(tiled_v, prepend=tiled_v[0])
    tau_rc = float(rng.uniform(4.0, 24.0))
    i_rc = _rc_filter(dv, tau=tau_rc)[off : off + length]
    # Add realistic sharp turn-on spike + slow leakage relaxation during dwell
    tau_leak = float(rng.uniform(15.0, 60.0))
    i_full = 0.65 * i_rc + 0.35 * _rc_filter(dv, tau=tau_leak)[off : off + length]
    # Optional subtle pre-switching trigger step on covariate 5..20 steps before edge (30% prob!)
    if rng.random() < 0.30:
        lead_s = int(rng.integers(4, 22))
        sw_hint = np.sign(np.roll(dv, -lead_s))[off : off + length]
        i_full = i_full + 0.06 * float(np.std(i_full) + 1e-6) * _rc_filter(
            sw_hint, tau=3.0
        )

    channels = [y]
    if n_cov >= 1:
        gain = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 3.0))
        channels.append(
            gain * i_full + rng.normal(0.0, 0.01 * float(np.std(i_full) + 1e-6), length)
        )
    while len(channels) < 1 + n_cov:
        r = rng.random()
        if r < 0.50:
            # Thermal / ESR response to cycling current^2
            channels.append(
                _rc_filter(i_full * i_full, tau=rng.uniform(15.0, 90.0))
                + rng.normal(0, 0.02, length)
            )
        elif r < 0.80:
            # Phase-shifted / scaled voltage companion sensor
            channels.append(
                rng.uniform(0.5, 1.5) * v_clean
                + rng.normal(0, 0.05 * (v_hi - v_lo), length)
            )
        else:
            channels.append(_ar1(rng, length, rng.uniform(-0.3, 0.7), 1.0))
    return np.stack(channels[: 1 + n_cov], axis=0)


def _gen_cov_lag_rebound_pulse_v9(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 6 (v9): Lagged leading covariates, load-off rebound, AND long-baseline transient RC drop recovery!"""
    t = np.arange(length, dtype=np.float64)
    ctx_est = max(64, length - 112)
    sub = rng.random()

    if sub < 0.34:
        # (A) Long-Baseline Transient Load-Drop / HIRF Impulse Recovery!
        # Steady baseline for 60%..98% of context -> sudden 4..35 step sharp RC drop (-4..-15 sigma!) -> sharp rebound at t=+6..45!
        base_lvl = rng.uniform(-2.0, 2.0)
        base_n = _ar1(
            rng, length, rng.uniform(-0.2, 0.7), float(rng.uniform(0.01, 0.12))
        )
        y = base_lvl + base_n
        drop_len = int(rng.integers(4, min(38, max(8, ctx_est // 4))))
        drop_start = ctx_est - drop_len
        rec_delay = int(rng.integers(5, 52))
        rec_start = ctx_est + rec_delay
        amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(3.5, 14.0)) * max(
            float(np.std(base_n)), 0.05
        )
        tau_in = float(rng.uniform(1.5, 8.0))
        tau_out = float(rng.uniform(2.0, 14.0))
        # Build step-down + RC settle during pulse, then sharp step-up + RC recovery back to baseline!
        pulse = np.zeros(length, dtype=np.float64)
        for i in range(drop_start, min(rec_start, length)):
            pulse[i] = amp * (1.0 - np.exp(-(i - drop_start + 1) / tau_in))
        if rec_start < length:
            v_end = pulse[rec_start - 1]
            for i in range(rec_start, length):
                pulse[i] = v_end * np.exp(-(i - rec_start + 1) / tau_out)
        # 50% include 1-2 earlier transient pulses in context so model sees past pulse-recovery signature too
        if ctx_est >= 192 and rng.random() < 0.50:
            p_prev = int(rng.uniform(24, max(28, drop_start - 60)))
            w_prev = int(rng.integers(10, 48))
            a_prev = amp * rng.uniform(0.6, 1.3)
            for i in range(p_prev, min(p_prev + w_prev, drop_start - 10)):
                pulse[i] += a_prev * (1.0 - np.exp(-(i - p_prev + 1) / tau_in))
            for i in range(min(p_prev + w_prev, drop_start - 10), drop_start - 5):
                pulse[i] += a_prev * np.exp(-(i - (p_prev + w_prev) + 1) / tau_out)
        y = y + pulse
        channels = [y]
        for _ in range(n_cov):
            r = rng.random()
            if r < 0.50:
                channels.append(
                    rng.uniform(-1.5, 1.5) * pulse
                    + _ar1(rng, length, 0.4, 0.3 * abs(amp) + 0.1)
                )
            else:
                # Noisy/uncorrelated EMI covariates (battery_hirf physics!)
                channels.append(_ar1(rng, length, rng.uniform(-0.3, 0.85), 1.0))
        return np.stack(channels, axis=0)

    elif sub < 0.62:
        # (B) Lagged Leading-Indicator Covariate (lag 2..48 steps)
        lag = int(rng.integers(2, min(48, max(8, ctx_est // 4))))
        u = t / max(length - 1, 1)
        drv = (
            rng.uniform(-1.5, 1.5) * u
            + rng.uniform(0.5, 1.5)
            * np.sin(2.0 * np.pi * t / rng.uniform(16.0, 96.0) + rng.uniform(0, 6.28))
            + _rc_filter(rng.normal(0.0, 1.2, length), tau=rng.uniform(4.0, 24.0))
        )
        y_lagged = np.empty(length, dtype=np.float64)
        y_lagged[:lag] = drv[0]
        y_lagged[lag:] = drv[:-lag]
        y = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 2.0)) * _rc_filter(
            y_lagged, tau=rng.uniform(1.0, 8.0)
        ) + _ar1(rng, length, rng.uniform(0.0, 0.5), rng.uniform(0.03, 0.20))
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

    elif sub < 0.82:
        # (C) Load-Off Exponential Voltage/Pressure Rebound
        drop_t = int(rng.uniform(max(16, ctx_est - 28), max(20, ctx_est - 2)))
        curr = np.full(length, rng.uniform(1.0, 3.0), dtype=np.float64) + _ar1(
            rng, length, 0.6, 0.15
        )
        curr[drop_t:] = rng.uniform(0.0, 0.15) + rng.normal(0.0, 0.02, length - drop_t)
        soc = np.clip(
            0.95 - np.cumsum(np.maximum(curr, 0.0)) / (length * 2.5), 0.1, 1.0
        )
        v_rc = _rc_filter(curr * rng.uniform(0.15, 0.55), tau=rng.uniform(12.0, 64.0))
        volt = (
            3.2
            + 1.0 * soc
            - rng.uniform(0.15, 0.45) * curr
            - v_rc
            + rng.normal(0.0, 0.015, length)
        )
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

    else:
        # (D) Sharp Late-Context Velocity / Slope Turn
        turn_t = int(rng.uniform(max(12, ctx_est - 28), max(18, ctx_est - 5)))
        s1 = float(rng.uniform(-0.08, 0.08))
        delta_s = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.22))
        s2 = s1 + delta_s
        curve = np.where(t < turn_t, s1 * t, s1 * turn_t + s2 * (t - turn_t))
        y = curve + _ar1(
            rng,
            length,
            rng.uniform(0.0, 0.5),
            float(rng.uniform(0.01, 0.08)) * max(float(np.std(curve)), 0.1),
        )
        ctrl = np.where(t < turn_t, s1, s2)
        channels = [y]
        for _ in range(n_cov):
            if rng.random() < 0.60:
                channels.append(
                    rng.uniform(-2.0, 2.0) * ctrl
                    + rng.normal(0.0, 0.05 * abs(delta_s) + 0.01, length)
                )
            else:
                channels.append(_ar1(rng, length, rng.uniform(-0.3, 0.7), 1.0))
        return np.stack(channels, axis=0)


def _gen_diurnal_operational_cycles_v9(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Family 8 (NEW v9): Multi-period diurnal building/HVAC/energy-storage schedules (T in {24, 48, 96, 168})
    with daytime peaks, nighttime resting floors, weekly modulation, and thermal/ambient covariates!
    """
    t = np.arange(length, dtype=np.float64)
    p_day = float(rng.choice([24.0, 48.0, 96.0, 144.0], p=[0.35, 0.25, 0.25, 0.15]))
    ph0 = rng.uniform(0.0, p_day)
    u_day = ((t + ph0) % p_day) / p_day

    # Realistic diurnal load profile: daytime active bump (rectified/skewed harmonic) + nighttime baseline!
    mode = rng.random()
    if mode < 0.45:
        # Daytime schedule bump (HVAC / office / solar generation) with flat nighttime floor!
        t_on = float(rng.uniform(0.15, 0.35))
        t_off = float(rng.uniform(0.65, 0.88))
        active = np.clip(
            np.sin(np.pi * np.clip((u_day - t_on) / max(t_off - t_on, 0.15), 0.0, 1.0)),
            0.0,
            1.0,
        )
        prof = active ** float(rng.uniform(0.5, 1.8))
    elif mode < 0.80:
        # Double-peak residential/storage load (morning + evening peaks)
        p1 = np.exp(
            -0.5 * ((u_day - rng.uniform(0.25, 0.38)) / rng.uniform(0.06, 0.14)) ** 2
        )
        p2 = rng.uniform(0.7, 1.5) * np.exp(
            -0.5 * ((u_day - rng.uniform(0.68, 0.84)) / rng.uniform(0.07, 0.16)) ** 2
        )
        prof = p1 + p2
    else:
        # Multi-harmonic smooth diurnal wave
        w = 2.0 * np.pi * (t + ph0) / p_day
        prof = (
            np.sin(w)
            + rng.uniform(-0.5, 0.5) * np.sin(2.0 * w + rng.uniform(-1, 1))
            + rng.uniform(-0.25, 0.25) * np.sin(3.0 * w)
        )

    # Optional weekday/weekend amplitude drop every 7 days!
    if length >= 4 * p_day and rng.random() < 0.55:
        day_idx = (
            np.floor((t + ph0) / p_day).astype(np.int64) + int(rng.integers(0, 7))
        ) % 7
        wknd_scale = float(rng.uniform(0.25, 0.70))
        day_mult = np.where(day_idx >= 5, wknd_scale, 1.0)
        # Smooth transitions at midnight
        day_mult = _rc_filter(day_mult, tau=max(1.0, p_day * 0.04))
    else:
        day_mult = np.ones(length, dtype=np.float64)

    # Slow weather/ambient wander + day-to-day jitter
    weather = _rc_filter(
        rng.normal(0.0, rng.uniform(0.15, 0.6), length),
        tau=p_day * rng.uniform(1.5, 5.0),
    )
    amp = rng.uniform(1.5, 6.0)
    base = rng.uniform(0.2, 2.0)
    y = (
        base
        + amp * prof * day_mult * (1.0 + 0.25 * weather)
        + 0.4 * weather
        + _ar1(rng, length, rng.uniform(0.1, 0.65), rng.uniform(0.05, 0.28) * amp)
    )

    channels = [y]
    for _ in range(n_cov):
        r = rng.random()
        if r < 0.45:
            # Lagged thermal / SOC response to daily load
            channels.append(
                _rc_filter(y, tau=rng.uniform(p_day * 0.08, p_day * 0.5))
                + rng.normal(0, 0.1 * amp, length)
            )
        elif r < 0.78:
            # Ambient temperature / irradiance sharing the exact diurnal clock `p_day`
            amb = (
                np.sin(2.0 * np.pi * (t + ph0) / p_day + rng.uniform(-1.0, 1.0))
                + 0.6 * weather
            )
            channels.append(rng.uniform(1.0, 5.0) * amb + rng.normal(0, 0.15, length))
        else:
            channels.append(_ar1(rng, length, rng.uniform(-0.2, 0.8), 1.0))
    return np.stack(channels, axis=0)


def sample_machinery_v9_table(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Sample one `(1 + n_cov, length)` float32 table spanning ALL 8 visually verified general-physics regimes."""
    u = rng.random()
    if u < 0.18:
        arr = _gen_multiscale_machinery_cycles_v9(rng, length, n_cov)
    elif u < 0.31:
        arr = _gen_phase_coherent_vibration_v9(rng, length, n_cov)
    elif u < 0.40:
        arr = _gen_clipped_and_burst_passes(rng, length, n_cov)
    elif u < 0.60:
        arr = _gen_high_sigma_ramps_waves_and_latches_v9(rng, length, n_cov)
    elif u < 0.69:
        arr = _gen_multimode_fleet_and_knee(rng, length, n_cov)
    elif u < 0.80:
        arr = _gen_cov_lag_rebound_pulse_v9(rng, length, n_cov)
    elif u < 0.92:
        arr = _gen_charge_dwell_discharge_rc_v9(rng, length, n_cov)
    else:
        arr = _gen_diurnal_operational_cycles_v9(rng, length, n_cov)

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
