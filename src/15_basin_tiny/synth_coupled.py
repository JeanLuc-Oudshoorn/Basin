"""Fast vectorized on-the-fly synthetic generator for operational cyber-physical systems.

Targets every measured gap against NASA & Dev Set v4:
  1. Strongly coupled multi-sensor physical systems (high change correlation 0.35-0.90,
     1-8 step lead-lag dynamics, shared latent states, fewer dummy flags)
  2. Repeating test protocols / charge-discharge / load-step cycles (periods 60..1200)
  3. Smooth deterministic degradation, settling curves, ramps, sawtooth resets
  4. Rotating/oscillating machinery & bursty intermittent equipment
  5. Pure distractor / uninformative covariates mixed in randomly so model ignores noise covariates

Returns (V, T) float32 arrays (row 0 = target, rows 1..V-1 = covariates) at >300 tables/s on 1 CPU core.
"""

import numpy as np


def _ema_filter(x: np.ndarray, alpha: float) -> np.ndarray:
    """Fast 1st-order low-pass filter y[t] = (1-alpha)*y[t-1] + alpha*x[t]."""
    out = np.empty_like(x)
    y = x[0]
    a1 = 1.0 - alpha
    for i in range(len(x)):
        y = a1 * y + alpha * x[i]
        out[i] = y
    return out


def _second_order_response(u: np.ndarray, wn: float, zeta: float) -> np.ndarray:
    """Damped 2nd-order physical system response (thermal/mechanical/electrical)."""
    n = len(u)
    y = np.empty(n, dtype=np.float64)
    pos = u[0]
    vel = 0.0
    wn2 = wn * wn
    c = 2.0 * zeta * wn
    for i in range(n):
        acc = wn2 * (u[i] - pos) - c * vel
        vel = np.clip(vel + acc, -1e4, 1e4)
        pos = np.clip(pos + vel, -1e4, 1e4)
        y[i] = pos
    return y


def _make_coupled_covariates(
    rng: np.random.Generator, target_clean: np.ndarray, latent: np.ndarray, n_cov: int
) -> list[np.ndarray]:
    """Generate realistic co-measured sensors sharing latent state, leads/lags, nonlinearities, plus occasional noise."""
    n = len(target_clean)
    std_t = float(np.std(target_clean)) + 1e-6
    covs = []
    for _ in range(n_cov):
        kind = rng.choice(
            [
                "co_sensor",
                "leading_driver",
                "lagged_sensor",
                "derivative_or_int",
                "nonlinear_state",
                "future_decoupled",
                "distractor",
            ],
            p=[0.27, 0.25, 0.13, 0.09, 0.09, 0.09, 0.08],
        )
        if kind == "co_sensor":
            # Another sensor observing the same hidden physical state with different gain, offset, filter, and noise
            gain = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 3.0)
            base = gain * (0.65 * target_clean + 0.35 * latent)
            if rng.random() < 0.4:
                base = _ema_filter(base, float(rng.uniform(0.15, 0.7)))
            noise = rng.normal(0.0, rng.uniform(0.02, 0.35) * (np.std(base) + 1e-6), n)
            cov = base + noise + rng.uniform(-5, 5)
        elif kind == "leading_driver":
            # Covariate LEADS the target by 1..12 steps (crucial for multivariate forecasting!)
            lead = int(rng.integers(1, 13))
            src = latent if rng.random() < 0.7 else target_clean
            shifted = np.empty(n, dtype=np.float64)
            shifted[:-lead] = src[lead:]
            shifted[-lead:] = src[-1] + rng.normal(
                0.0, 0.05 * (np.std(src) + 1e-6), lead
            )
            gain = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0)
            cov = gain * shifted + rng.normal(
                0.0, rng.uniform(0.02, 0.25) * (np.std(shifted) + 1e-6), n
            )
        elif kind == "lagged_sensor":
            lag = int(rng.integers(1, 10))
            shifted = np.empty(n, dtype=np.float64)
            shifted[lag:] = target_clean[:-lag]
            shifted[:lag] = target_clean[0]
            cov = rng.choice([-1.0, 1.0]) * shifted + rng.normal(
                0.0, rng.uniform(0.05, 0.3) * std_t, n
            )
        elif kind == "derivative_or_int":
            if rng.random() < 0.5:
                cov = np.concatenate([[0.0], np.diff(latent)])
                cov = _ema_filter(cov, float(rng.uniform(0.2, 0.8)))
            else:
                z = (latent - np.mean(latent)) / (np.std(latent) + 1e-6)
                cov = np.cumsum(z) / max(np.sqrt(n), 1.0)
            cov = cov + rng.normal(
                0.0, rng.uniform(0.02, 0.2) * (np.std(cov) + 1e-6), n
            )
        elif kind == "nonlinear_state":
            z = (latent - np.mean(latent)) / (np.std(latent) + 1e-6)
            nl = rng.choice(["sq", "tanh", "abs", "rect"])
            if nl == "sq":
                cov = z * z
            elif nl == "tanh":
                cov = np.tanh(rng.uniform(0.5, 2.0) * z)
            elif nl == "abs":
                cov = np.abs(z)
            else:
                cov = np.maximum(z, 0.0)
            cov = cov + rng.normal(
                0.0, rng.uniform(0.02, 0.2) * (np.std(cov) + 1e-6), n
            )
        elif kind == "future_decoupled":
            # Past-correlated sensor that decouples/receives random interference near end/future (HIRF/switching physics!)
            gain = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0)
            cov = gain * (0.7 * target_clean + 0.3 * latent) + rng.normal(
                0.0, 0.15 * std_t, n
            )
            cut = max(16, int(rng.uniform(0.65, 0.92) * max(32, n - 112)))
            if rng.random() < 0.5:
                cov[cut:] = cov[cut - 1] + np.cumsum(
                    rng.normal(0.0, 0.25 * std_t, n - cut)
                )
            else:
                cov[cut:] = rng.normal(
                    float(np.mean(cov[:cut])),
                    max(float(np.std(cov[:cut])), 1e-4),
                    n - cut,
                )
        else:
            # Uninformative distractor covariate (teaches model to ignore irrelevant channels!)
            if rng.random() < 0.5:
                cov = np.cumsum(rng.normal(0, 1, n))
            else:
                cov = rng.normal(0, 1, n)
        covs.append(cov.astype(np.float32))
    return covs


def sample_coupled_table(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Sample one synthetic operational table of shape (1 + n_cov, length), float32."""
    t = np.arange(length, dtype=np.float64)
    family = rng.choice(
        [
            "coupled_ode",
            "test_protocol",
            "smooth_degradation",
            "rotating_osc",
            "growing_wave",
            "bounded_cycle",
            "bursty_load",
            "random_walk_coupled",
        ],
        p=[0.18, 0.14, 0.24, 0.09, 0.12, 0.10, 0.07, 0.06],
    )

    if family == "coupled_ode":
        # Shared exogenous drive (mix of smooth wander, periodic load, and occasional step changes)
        drive = np.zeros(length, dtype=np.float64)
        # Periodic components
        for _ in range(int(rng.integers(1, 4))):
            period = float(
                np.exp(rng.uniform(np.log(8), np.log(min(600, max(32, length // 2)))))
            )
            amp = rng.uniform(0.3, 2.0)
            phase = rng.uniform(0, 2 * np.pi)
            drive += amp * np.sin(2 * np.pi * t / period + phase)
        # Occasional step changes / regime shifts
        n_steps = int(rng.integers(0, 6))
        for _ in range(n_steps):
            pos = int(rng.integers(16, max(17, length - 16)))
            drive[pos:] += rng.normal(0, rng.uniform(0.5, 2.5))
        # Smooth AR(1) wander
        w_noise = rng.normal(0, rng.uniform(0.05, 0.4), length)
        drive += _ema_filter(w_noise, float(rng.uniform(0.01, 0.15)))
        if rng.random() < 0.4:
            # 2nd order physical plant
            wn = float(rng.uniform(0.05, 0.45))
            zeta = float(rng.uniform(0.25, 1.4))
            clean = _second_order_response(drive, wn, zeta)
        else:
            clean = _ema_filter(drive, float(rng.uniform(0.05, 0.5)))
        latent = drive

    elif family == "test_protocol":
        # Repeating charge/discharge or load-step program (exact or slightly jittered period up to 1200!)
        max_p = min(1200, max(64, int(length * 0.65)))
        period = int(np.exp(rng.uniform(np.log(32), np.log(max_p))))
        # Build one cycle of 2-6 segments (flat holds, linear ramps, or exponential settling)
        n_seg = int(rng.integers(2, 7))
        cuts = (
            np.sort(
                rng.choice(
                    np.arange(4, period - 3),
                    size=min(n_seg - 1, max(1, period // 8)),
                    replace=False,
                )
            )
            if period > 12
            else np.array([period // 2])
        )
        edges = np.concatenate([[0], cuts, [period]])
        cycle = np.empty(period, dtype=np.float64)
        cur = rng.uniform(-1.0, 1.0)
        for a, b in zip(edges[:-1], edges[1:]):
            seg_len = b - a
            seg_type = rng.choice(["hold", "ramp", "settle"])
            nxt = rng.uniform(-2.0, 2.0)
            if seg_type == "hold":
                cycle[a:b] = nxt
                cur = nxt
            elif seg_type == "ramp":
                cycle[a:b] = np.linspace(cur, nxt, seg_len)
                cur = nxt
            else:
                tau = max(2.0, seg_len * rng.uniform(0.15, 0.5))
                u = np.arange(seg_len, dtype=np.float64)
                cycle[a:b] = nxt + (cur - nxt) * np.exp(-u / tau)
                cur = float(cycle[b - 1])
        # Tile with random phase offset and optional slow degradation/drift
        reps = length // period + 3
        tiled = np.tile(cycle, reps)
        off = int(rng.integers(0, period))
        clean = tiled[off : off + length].copy()
        latent = clean.copy()
        if rng.random() < 0.45:
            # Slow wear / drift across cycles (like battery aging!)
            drift = rng.normal(0, rng.uniform(0.2, 1.5)) * (t / length)
            clean += drift
            latent += drift * rng.uniform(0.7, 1.3)
        if rng.random() < 0.35:
            # Subtle cycle-to-cycle amplitude fade
            clean *= 1.0 + rng.uniform(-0.25, 0.25) * (t / length)

    elif family == "bounded_cycle":
        # Bounded CC-CV battery charge/discharge, saturating thermal cycles, & sawtooth/triangle reversals:
        # Teaches short contexts (L=64..256) to recognize concave saturation & reversals instead of over-extrapolating!
        period = int(
            np.exp(rng.uniform(np.log(140), np.log(min(1200, max(220, length * 2)))))
        )
        u_cyc = ((t + rng.uniform(0, period)) % period) / float(period)
        split = float(rng.uniform(0.30, 0.70))
        sub = rng.choice(["cc_cv", "triangle", "sawtooth"])
        if sub == "cc_cv":
            k_c = float(rng.uniform(2.5, 6.0))
            k_d = float(rng.uniform(1.5, 4.0))
            up_part = (1.0 - np.exp(-k_c * (u_cyc / split))) / (1.0 - np.exp(-k_c))
            dn_u = (u_cyc - split) / max(1.0 - split, 1e-6)
            dn_part = 1.0 - (np.exp(k_d * dn_u) - 1.0) / (np.exp(k_d) - 1.0)
            clean = np.where(u_cyc < split, up_part, dn_part)
            latent = np.where(u_cyc < split, 1.0, -1.0) * (
                1.0 + 0.1 * np.sin(2.0 * np.pi * u_cyc)
            )
        elif sub == "triangle":
            up_part = u_cyc / split
            dn_part = 1.0 - (u_cyc - split) / max(1.0 - split, 1e-6)
            clean = np.where(u_cyc < split, up_part, dn_part)
            latent = np.where(u_cyc < split, 1.0, -1.0)
        else:
            clean = u_cyc ** float(rng.uniform(0.6, 1.4))
            latent = np.gradient(clean)
        clean = clean * rng.uniform(0.5, 3.0) + rng.uniform(-2.0, 2.0)
        if rng.random() < 0.40:
            clean += rng.uniform(-0.3, 0.3) * (t / length)

    elif family == "smooth_degradation":
        # Rich operational degradation physics: exponential/Paris-law crack growth, logistic saturation,
        # Weibull/power wear, noisy linear+quadratic trend, piecewise slope changes, sawtooth resets
        sub = rng.choice(
            [
                "exp_settle",
                "power_wear",
                "paris_accel",
                "logistic_sat",
                "poly_trend",
                "piecewise_ramp",
                "shifted_plateau",
                "sawtooth",
            ],
            p=[0.14, 0.14, 0.18, 0.12, 0.14, 0.10, 0.10, 0.08],
        )
        s = t / max(length, 1)
        if sub == "exp_settle":
            tau = float(rng.uniform(0.05, 0.6))
            sign = rng.choice([-1.0, 1.0])
            clean = sign * (1.0 - np.exp(-s / tau)) + rng.uniform(-0.3, 0.3) * s
        elif sub == "power_wear":
            p_exp = float(rng.uniform(0.4, 3.2))
            sign = rng.choice([-1.0, 1.0])
            clean = sign * (s**p_exp)
        elif sub == "paris_accel":
            # Accelerating fatigue crack growth / thermal runaway (smoothly increasing slope!)
            k = float(rng.uniform(1.2, 4.5))
            sign = rng.choice([-1.0, 1.0])
            clean = sign * (np.exp(k * s) - 1.0) / (np.exp(k) - 1.0)
            clean += rng.uniform(-0.2, 0.2) * s
        elif sub == "logistic_sat":
            # S-curve wear / stiffness loss with inflection point
            mid = float(rng.uniform(0.2, 0.9))
            steep = float(rng.uniform(4.0, 14.0))
            sign = rng.choice([-1.0, 1.0])
            clean = sign / (1.0 + np.exp(-steep * (s - mid)))
        elif sub == "poly_trend":
            # Linear + gentle curvature + optional low-freq AR(1) wander (noisy degradation!)
            c1 = rng.normal(0.0, 1.2)
            c2 = rng.normal(0.0, 0.8)
            clean = c1 * s + c2 * (s**2)
            if rng.random() < 0.5:
                clean += _ema_filter(
                    rng.normal(0.0, 0.15, length), float(rng.uniform(0.02, 0.12))
                )
        elif sub == "piecewise_ramp":
            k = int(rng.integers(2, 5))
            knots = np.sort(rng.uniform(0.1, 0.9, k - 1))
            knots = np.concatenate([[0.0], knots, [1.0]])
            vals = np.cumsum(rng.normal(0, 1.0, len(knots)))
            clean = np.interp(s, knots, vals)
        elif sub == "shifted_plateau":
            # Active early regime followed by step/ramp to a long flat shifted plateau (+3..+15 sigma from early mean!)
            # Teaches the model NEVER to mean-revert a calm shifted plateau back to 0!
            cut = int(rng.uniform(0.18, 0.65) * max(32, length - 112))
            clean = np.zeros(length, dtype=np.float64)
            per_e = float(rng.uniform(10.0, 60.0))
            clean[:cut] = np.sin(2.0 * np.pi * t[:cut] / per_e) * rng.uniform(0.3, 1.5)
            lvl = rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 15.0)
            clean[cut:] = lvl + rng.normal(0.0, rng.uniform(0.0, 0.005), length - cut)
        else:
            period = float(
                np.exp(rng.uniform(np.log(40), np.log(max(80, length // 2))))
            )
            phase = rng.uniform(0, period)
            u = ((t + phase) % period) / period
            clean = u ** rng.uniform(0.6, 2.0)
        # Optional subtle ripple
        if rng.random() < 0.35:
            per = float(rng.uniform(12, 120))
            clean += rng.uniform(0.02, 0.12) * np.sin(2 * np.pi * t / per)
        latent = clean.copy()

    elif family == "rotating_osc":
        # Multi-harmonic oscillation with slowly varying amplitude & frequency (bearings, motors, hydraulics)
        base_p = float(
            np.exp(
                rng.uniform(np.log(4.0), np.log(min(200.0, max(16.0, length / 4.0))))
            )
        )
        freq_mod = 1.0 + rng.uniform(-0.15, 0.15) * np.sin(
            2 * np.pi * t / max(length * rng.uniform(0.4, 2.0), 32.0)
        )
        phase = np.cumsum(2 * np.pi * freq_mod / base_p) + rng.uniform(0, 2 * np.pi)
        amp_env = 1.0 + rng.uniform(0.0, 0.6) * np.sin(
            2 * np.pi * t / max(length * rng.uniform(0.2, 1.5), 24.0)
            + rng.uniform(0, 6.28)
        )
        clean = amp_env * np.sin(phase)
        for h in range(2, int(rng.integers(3, 6))):
            if base_p / h > 2.2:
                clean += (
                    rng.uniform(0.1, 0.5)
                    / h
                    * amp_env
                    * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
                )
        latent = amp_env * np.cos(phase) + 0.5 * clean

    elif family == "growing_wave":
        # Growing-amplitude or sustained non-stationary oscillation (fatigue crack strain waves,
        # structural flutter, composite cyclic softening, resonant bearings!)
        s = t / max(length, 1)
        base_p = float(
            np.exp(
                rng.uniform(np.log(5.0), np.log(min(180.0, max(18.0, length / 3.0))))
            )
        )
        phase = (2.0 * np.pi * t / base_p) + rng.uniform(0, 2 * np.pi)
        growth_mode = rng.choice(
            ["exp", "power", "linear_amp", "const_amp"], p=[0.35, 0.25, 0.20, 0.20]
        )
        if growth_mode == "exp":
            k = float(rng.uniform(0.6, 2.8))
            amp_env = np.exp(k * s)
        elif growth_mode == "power":
            amp_env = 0.2 + (s ** float(rng.uniform(0.8, 2.5))) * float(
                rng.uniform(1.5, 5.0)
            )
        elif growth_mode == "linear_amp":
            amp_env = 0.5 + float(rng.uniform(1.0, 4.0)) * s
        else:
            amp_env = np.ones(length, dtype=np.float64)
        wave = np.sin(phase)
        for h in range(2, int(rng.integers(2, 5))):
            if base_p / h > 2.2:
                wave += (
                    rng.uniform(0.1, 0.45)
                    / h
                    * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
                )
        clean = amp_env * wave
        if rng.random() < 0.45:
            # Optional superimposed monotonic drift (cyclic loading + mean strain growth!)
            clean += (
                rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 1.2) * (amp_env - amp_env[0])
            )
        latent = amp_env * np.cos(phase) + 0.4 * clean

    elif family == "bursty_load":
        # Intermittent spells of activity and calm rests (fuel cells, compressors, pumps)
        state = np.zeros(length, dtype=np.float64)
        cur = 0
        pos = 0
        while pos < length:
            dur = int(np.exp(rng.uniform(np.log(15), np.log(max(30, length // 3)))))
            nxt = min(length, pos + dur)
            if cur == 1:
                state[pos:nxt] = rng.uniform(0.6, 1.5)
            pos = nxt
            cur = 1 - cur
        smooth_state = _ema_filter(state, float(rng.uniform(0.08, 0.4)))
        burst_osc = smooth_state * (
            1.0 + rng.uniform(0.1, 0.5) * np.sin(2 * np.pi * t / rng.uniform(6, 40))
        )
        clean = burst_osc
        latent = smooth_state

    else:  # random_walk_coupled
        # Mean-reverting or drifting random walk driven by observable shocks
        shocks = rng.normal(0, 1.0, length)
        if rng.random() < 0.3:
            # Heavy-tailed jumps
            mask = rng.random(length) < 0.03
            shocks[mask] *= rng.uniform(3.0, 8.0)
        alpha = float(rng.uniform(0.002, 0.08))
        clean = _ema_filter(shocks, alpha) * (1.0 / np.sqrt(alpha))
        latent = _ema_filter(shocks, min(0.5, alpha * 2.5))

    # Add realistic measurement noise (30% ultra-clean for razor-sharp MASE on predictable curves/protocols!)
    std_c = float(np.std(clean)) + 1e-6
    u_n = rng.random()
    if u_n < 0.30:
        noise_level = float(np.exp(rng.uniform(np.log(1e-4), np.log(0.01))))
    elif u_n < 0.88:
        noise_level = float(np.exp(rng.uniform(np.log(0.01), np.log(0.35))))
    else:
        noise_level = 0.0
    shared_hf = rng.normal(0.0, noise_level * std_c * 0.5, length)
    target = clean + shared_hf + rng.normal(0.0, noise_level * std_c * 0.85, length)

    # Non-repeating context-only transient spike / startup pulse (15% of tables):
    # Teaches the model NEVER to hallucinate a repeating +15 spike from a one-off historical anomaly!
    if length > 160 and rng.random() < 0.15:
        ctx_safe = max(32, int((length - 112) * 0.72))
        n_spikes = int(rng.integers(1, 3))
        for _ in range(n_spikes):
            dur = int(rng.integers(1, min(28, max(2, ctx_safe // 6))))
            pos = int(rng.integers(0, max(1, ctx_safe - dur)))
            amp = rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 16.0) * std_c
            target[pos : pos + dur] += amp
            if rng.random() < 0.5:
                latent[pos : pos + dur] += amp * rng.uniform(0.5, 1.2)

    # Random physical scaling & offset (spans microstrain 1e-5 up to 1e+4!)
    scale = float(np.exp(rng.uniform(np.log(1e-5), np.log(1e4))))
    offset = rng.uniform(-5.0, 5.0) * scale
    if rng.random() < 0.35:
        target = target - np.min(target) + rng.uniform(0, 0.5) * std_c
    target = (target * scale + offset).astype(np.float32)

    covs = (
        _make_coupled_covariates(rng, clean + shared_hf, latent + shared_hf, n_cov)
        if n_cov > 0
        else []
    )
    # Decoupled-covariate stress test (12% of multivariate tables):
    # A periodic switching covariate keeps swinging across the whole window, while target only spiked
    # once in the first half of context and is now calm -> cures mosfet_aging false-jump hallucinations!
    if n_cov > 0 and length > 200 and rng.random() < 0.12:
        ctx_len_est = length - 112
        per_sw = float(rng.uniform(24.0, max(32.0, ctx_len_est * 0.45)))
        sw = np.sign(np.sin(2.0 * np.pi * t / per_sw + rng.uniform(0, 6.28)))
        # Replace one covariate with this persistent switching clock
        ci = int(rng.integers(0, n_cov))
        covs[ci] = (sw + rng.normal(0.0, 0.05, length)).astype(np.float32)
        # Inject ONE historical spike in the first 60% of context aligned with sw > 0 (never repeated later!)
        hi_idx = np.flatnonzero(sw[: int(ctx_len_est * 0.58)] > 0)
        if len(hi_idx) > 8:
            p0 = int(hi_idx[0])
            dur = min(int(per_sw * 0.45), int(ctx_len_est * 0.58) - p0)
            if dur >= 2:
                amp_t = (
                    rng.choice([-1.0, 1.0])
                    * rng.uniform(6.0, 18.0)
                    * (float(np.std(target[:ctx_len_est])) + 1e-12)
                )
                target[p0 : p0 + dur] += np.float32(amp_t)
    return np.stack([target] + covs, axis=0)


if __name__ == "__main__":
    import time

    rng = np.random.default_rng(7)
    t0 = time.time()
    n = 300
    corrs, dcorrs = [], []
    for _ in range(n):
        L = int(rng.choice([192, 368, 624, 1136, 2048]))
        arr = sample_coupled_table(rng, L, int(rng.integers(1, 6)))
        y = arr[0]
        dy = np.diff(y)
        c_max = max(abs(np.corrcoef(y, arr[j])[0, 1]) for j in range(1, arr.shape[0]))
        d_max = max(
            abs(np.corrcoef(dy, np.diff(arr[j]))[0, 1]) for j in range(1, arr.shape[0])
        )
        if np.isfinite(c_max) and np.isfinite(d_max):
            corrs.append(c_max)
            dcorrs.append(d_max)
    dt = time.time() - t0
    print(f"Generated {n} tables in {dt:.2f}s ({n / dt:.1f} tables/s)")
    print(
        f"Median level_max corr: {np.median(corrs):.3f} (NASA: 0.64), change_max corr: {np.median(dcorrs):.3f} (NASA: 0.44)"
    )
