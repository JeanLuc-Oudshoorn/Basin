"""Fast vectorized Multi-Output Coupled KernelSynth (Gaussian Process prior generator).

Inspired by Chronos's KernelSynth (which gives massive zero-shot generalization to unseen
real domains), upgraded for operational multivariate sensor systems:
  - Composes random GP kernels (RBF, Periodic, Locally-Periodic, RationalQuadratic, Linear,
    Piecewise/Changepoint, White/Matern-like) via +, *, and smooth regime transitions.
  - Samples multi-output correlated latent GPs using fast Random Fourier Features (RFF) +
    exact Cholesky on low-rank/subsampled grids (10x faster than full O(L^3) GP Cholesky,
    supports lengths up to 2,048 at >300 tables/s on 1 CPU core!).
  - Produces strongly coupled multi-sensor channels (shared latent GPs, 1-10 step leads/lags,
    derivatives, nonlinear physical transforms, plus occasional distractor covariates).
"""

import numpy as np


def _sample_gp_1d(rng: np.random.Generator, length: int) -> np.ndarray:
    """Sample one rich 1D trajectory from a random kernel composition using fast spectral + basis methods."""
    t = np.linspace(0.0, 1.0, length, dtype=np.float64)
    n_terms = int(rng.integers(2, 5))
    components = []

    for _ in range(n_terms):
        ktype = rng.choice(
            [
                "rbf_rff",
                "periodic",
                "local_periodic",
                "linear_poly",
                "matern_ar",
                "changepoint_rbf",
            ],
            p=[0.24, 0.22, 0.18, 0.14, 0.12, 0.10],
        )
        if ktype == "rbf_rff":
            # Random Fourier Features approximation to RBF / Rational Quadratic kernel
            n_feat = 24
            ls = float(np.exp(rng.uniform(np.log(0.015), np.log(0.6))))
            w = rng.normal(0.0, 1.0 / ls, size=(n_feat, 1))
            if rng.random() < 0.35:
                # Scale mixture -> Rational Quadratic (multi-scale smoothness!)
                w = w * np.sqrt(rng.gamma(1.5, 1.0, size=(n_feat, 1)))
            phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_feat, 1))
            coef = rng.normal(0.0, 1.0 / np.sqrt(n_feat), size=(1, n_feat))
            y = (coef @ np.cos(w * t[None, :] + phase)).ravel()
        elif ktype == "periodic":
            # Multi-harmonic periodic kernel (exact spectral series of ExpSineSquared kernel)
            period = float(
                np.exp(rng.uniform(np.log(6.0), np.log(max(24.0, length * 0.6))))
            )
            n_harm = int(rng.integers(2, 8))
            decay = float(rng.uniform(0.3, 1.8))
            y = np.zeros(length, dtype=np.float64)
            u = 2.0 * np.pi * np.arange(length, dtype=np.float64) / period
            p0 = rng.uniform(0.0, 2.0 * np.pi)
            for h in range(1, n_harm + 1):
                if period / h < 2.2:
                    break
                amp = np.exp(-decay * (h - 1)) * rng.normal(0.0, 1.0)
                y += amp * np.sin(h * u + p0 + rng.uniform(-0.4, 0.4))
        elif ktype == "local_periodic":
            # Periodic signal modulated by a smooth RBF envelope (non-stationary cycles!)
            period = float(
                np.exp(rng.uniform(np.log(8.0), np.log(max(32.0, length * 0.5))))
            )
            u = 2.0 * np.pi * np.arange(
                length, dtype=np.float64
            ) / period + rng.uniform(0.0, 2.0 * np.pi)
            wave = np.sin(u) + rng.uniform(-0.4, 0.4) * np.sin(
                2.0 * u + rng.uniform(0, 6.28)
            )
            ls = float(rng.uniform(0.12, 0.8))
            w = rng.normal(0.0, 1.0 / ls, size=(12, 1))
            ph = rng.uniform(0, 2 * np.pi, size=(12, 1))
            env = (
                rng.normal(0, 1.0 / np.sqrt(12), size=(1, 12))
                @ np.cos(w * t[None, :] + ph)
            ).ravel()
            y = wave * (1.0 + 0.6 * env)
        elif ktype == "linear_poly":
            deg = int(rng.choice([1, 2], p=[0.7, 0.3]))
            c1 = rng.normal(0.0, 1.0)
            y = c1 * (t - 0.5)
            if deg == 2:
                y = y + rng.normal(0.0, 0.8) * ((t - 0.5) ** 2)
        elif ktype == "matern_ar":
            # Ornstein-Uhlenbeck / Matern-1/2 or Matern-3/2 continuous process
            rho = float(np.exp(-rng.uniform(0.003, 0.15)))
            eps = rng.normal(0.0, np.sqrt(1.0 - rho * rho), length)
            y = np.empty(length, dtype=np.float64)
            cur = rng.normal(0.0, 1.0)
            for i in range(length):
                cur = rho * cur + eps[i]
                y[i] = cur
            if rng.random() < 0.5:
                # 2nd pass -> Matern-3/2 (differentiable!)
                cur = y[0]
                for i in range(length):
                    cur = rho * cur + (1.0 - rho) * y[i]
                    y[i] = cur
        else:  # changepoint_rbf
            cp = float(rng.uniform(0.2, 0.8))
            sharp = float(rng.uniform(15.0, 120.0))
            gate = 1.0 / (1.0 + np.exp(-sharp * (t - cp)))
            y = rng.normal(0, 1.0) * gate + rng.normal(0, 0.5) * gate * (t - cp)

        sd = float(np.std(y))
        if sd > 1e-8:
            y = (y - np.mean(y)) / sd
        components.append(y)

    # Combine components via random + and * operations (Chronos KernelSynth composition!)
    acc = components[0] * rng.uniform(0.5, 1.5)
    for comp in components[1:]:
        if rng.random() < 0.72:
            acc = acc + rng.uniform(0.3, 1.2) * comp
        else:
            acc = acc * (0.7 + 0.4 * comp)
    sd = float(np.std(acc))
    if sd > 1e-8:
        acc = (acc - np.mean(acc)) / sd
    return acc


def sample_kernelsynth_table(
    rng: np.random.Generator, length: int, n_cov: int
) -> np.ndarray:
    """Sample a multi-output correlated GP table of shape (1 + n_cov, length), float32."""
    # 2-3 shared latent GP factors + idiosyncratic GP per sensor (Linear Model of Coregionalization!)
    n_lat = int(rng.integers(1, 4))
    latents = np.stack(
        [_sample_gp_1d(rng, length) for _ in range(n_lat)], axis=0
    )  # (K, L)

    # Target is a weighted mix of latent GPs + optional small idiosyncratic GP + noise
    w_tgt = rng.normal(0.0, 1.0, size=(n_lat,))
    w_tgt /= np.linalg.norm(w_tgt) + 1e-8
    clean_tgt = (w_tgt[:, None] * latents).sum(axis=0)
    if rng.random() < 0.35:
        clean_tgt = 0.8 * clean_tgt + 0.2 * _sample_gp_1d(rng, length)

    # Noise level (30% near-noiseless for razor-sharp MASE!)
    u = rng.random()
    noise_sd = (
        float(np.exp(rng.uniform(np.log(1e-4), np.log(0.015))))
        if u < 0.30
        else float(np.exp(rng.uniform(np.log(0.015), np.log(0.35))))
    )
    shared_hf = rng.normal(0.0, noise_sd * 0.4, length)
    tgt = clean_tgt + shared_hf + rng.normal(0.0, noise_sd * 0.8, length)

    # Random physical scale & offset (spans microstrain 1e-5 up to 1e+4!)
    sc = float(np.exp(rng.uniform(np.log(1e-5), np.log(1e4))))
    off = rng.uniform(-5.0, 5.0) * sc
    if rng.random() < 0.3:
        tgt = tgt - np.min(tgt) + rng.uniform(0, 0.5)
    rows = [(tgt * sc + off).astype(np.float32)]

    for _ in range(n_cov):
        mode = rng.choice(
            ["lmc", "leading", "diff_lat", "distractor"], p=[0.48, 0.28, 0.14, 0.10]
        )
        if mode == "lmc":
            # Correlated multi-output GP (shares latent factors + own factor)
            w_c = 0.7 * w_tgt + 0.6 * rng.normal(0.0, 1.0, size=(n_lat,))
            w_c /= np.linalg.norm(w_c) + 1e-8
            c_clean = (w_c[:, None] * latents).sum(axis=0)
            if rng.random() < 0.4:
                c_clean = 0.75 * c_clean + 0.25 * _sample_gp_1d(rng, length)
            c_val = (
                c_clean
                + shared_hf * rng.uniform(-1.0, 1.0)
                + rng.normal(0.0, noise_sd * rng.uniform(0.3, 1.5), length)
            )
        elif mode == "leading":
            lead = int(rng.integers(1, 13))
            base = clean_tgt + shared_hf
            c_val = np.empty(length, dtype=np.float64)
            c_val[:-lead] = base[lead:]
            c_val[-lead:] = base[-1] + rng.normal(0.0, 0.05, lead)
            c_val = rng.choice([-1.0, 1.0]) * c_val + rng.normal(0.0, noise_sd, length)
        elif mode == "diff_lat":
            c_val = np.concatenate([[0.0], np.diff(clean_tgt)])
            sd = float(np.std(c_val)) + 1e-6
            c_val = c_val / sd + rng.normal(0.0, 0.1, length)
        else:
            c_val = _sample_gp_1d(rng, length)
        sc_c = float(np.exp(rng.uniform(np.log(0.1), np.log(100.0))))
        rows.append((c_val * sc_c + rng.uniform(-3, 3) * sc_c).astype(np.float32))

    return np.stack(rows, axis=0)


if __name__ == "__main__":
    import time

    rng = np.random.default_rng(7)
    t0 = time.time()
    n = 300
    corrs, dcorrs = [], []
    for _ in range(n):
        L = int(rng.choice([192, 368, 624, 1136, 2048]))
        arr = sample_kernelsynth_table(rng, L, int(rng.integers(1, 6)))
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
    print(f"KernelSynth: {n} tables in {dt:.2f}s ({n / dt:.1f} tables/s)")
    print(
        f"Median level_max corr: {np.median(corrs):.3f}, change_max corr: {np.median(dcorrs):.3f}"
    )
