"""4-Stream Operational Data Pipeline for BasinNext V3:
  1. Real Operational Tables (train47 or all67) + Sign-Aligned Multivariate TSMixup + Target-Swap
  2. Multi-Output Coupled KernelSynth (infinite GP kernel compositions + LMC multi-sensor channels)
  3. Basin SCM Synthetic Corpus (60,000 closed-loop PID/relay/batch/protocol/cycle/curve tables)
  4. Coupled-Physics Synthetic (ODEs, repeating test protocols up to period 1200, degradation ramps)

Eliminates 47-source overfitting while maximizing zero-shot generalization and covariate utilization!
"""

import numpy as np
import torch
from data_pipeline import (
    CONTEXT_LENGTH_BUCKETS,
    CONTEXT_LENGTH_PROBS,
    HORIZON,
    RealPool,
)
from kernelsynth import sample_kernelsynth_table
from synth_coupled import sample_coupled_table
from synth_jitter import sample_jitter_table
from synth_switching import sample_switching_table
from torch.utils.data import IterableDataset


def _normalize_sign_aligned(win: np.ndarray, ctx_len: int) -> np.ndarray:
    """Standardize each channel AND align each covariate's sign with the target's correlation
    so cross-source TSMixup preserves (rather than cancels) cross-channel correlations!"""
    out = win.copy()
    tgt_ctx = out[0, :ctx_len]
    fin0 = np.isfinite(tgt_ctx)
    if fin0.sum() > 1:
        mu0, sd0 = float(np.mean(tgt_ctx[fin0])), float(np.std(tgt_ctx[fin0]))
        sd0 = sd0 if sd0 > 1e-12 else 1.0
        out[0] = (out[0] - mu0) / sd0
    t0_clean = np.nan_to_num(out[0, :ctx_len], 0.0)
    for c in range(1, out.shape[0]):
        ctx = out[c, :ctx_len]
        fin = np.isfinite(ctx)
        if fin.sum() > 1:
            mu, sd = float(np.mean(ctx[fin])), float(np.std(ctx[fin]))
            sd = sd if sd > 1e-12 else 1.0
            out[c] = (out[c] - mu) / sd
            # Align sign to positive correlation with target before mixing
            c_clean = np.nan_to_num(out[c, :ctx_len], 0.0)
            if float(np.dot(t0_clean, c_clean)) < 0.0:
                out[c] = -out[c]
    return out


class FourStreamOperationalDataset(IterableDataset):
    """Balanced 4-stream infinite operational dataset (Real + KernelSynth + Basin SCM + Coupled Physics)."""

    def __init__(
        self,
        real_pool: RealPool | None,
        scm_pool: RealPool | None,
        *,
        batch_size: int = 64,
        real_share: float = 0.25,
        kernel_share: float = 0.25,
        scm_share: float = 0.25,
        jitter_share: float = 0.0,  # shared same-instant jitter tables (synth_jitter), taken out of the coupled share
        switch_share: float = 0.0,  # periodic switching tables (synth_switching), taken out of the coupled share
        # remaining share (0.25) = coupled-physics synthetic
        tsmixup_prob: float = 0.45,
        cov_dropout_prob: float = 0.12,
        distractor_prob: float = 0.06,
        decoupled_prob: float = 0.05,
        sign_flip_prob: float = 0.50,
        missing_prob: float = 0.08,
        max_vars: int = 6,
        seed: int = 7,
    ):
        super().__init__()
        self.real_pool = real_pool
        self.scm_pool = scm_pool
        self.batch_size = batch_size
        self.real_share = real_share if real_pool is not None else 0.0
        self.kernel_share = kernel_share
        self.scm_share = scm_share if scm_pool is not None else 0.0
        self.jitter_share = jitter_share
        self.switch_share = switch_share
        self.tsmixup_prob = tsmixup_prob
        self.cov_dropout_prob = cov_dropout_prob
        self.distractor_prob = distractor_prob
        self.decoupled_prob = decoupled_prob
        self.sign_flip_prob = sign_flip_prob
        self.missing_prob = missing_prob
        self.max_vars = max_vars
        self.seed = seed

    def _augment(
        self, rng: np.random.Generator, win: np.ndarray, ctx_len: int
    ) -> np.ndarray:
        if rng.random() < self.sign_flip_prob:
            if rng.random() < 0.7:
                win = -win
            else:
                signs = rng.choice([-1.0, 1.0], size=(win.shape[0], 1)).astype(
                    np.float32
                )
                win = win * signs

        if win.shape[0] > 1 and rng.random() < self.cov_dropout_prob:
            if rng.random() < 0.30:
                win = win[:1]
            else:
                k = int(rng.integers(1, win.shape[0]))
                keep = [0] + list(
                    rng.choice(np.arange(1, win.shape[0]), size=k, replace=False)
                )
                win = win[keep]

        if win.shape[0] < self.max_vars and rng.random() < self.distractor_prob:
            n = win.shape[1]
            dist = (
                np.cumsum(rng.normal(0.0, 1.0, n))
                if rng.random() < 0.5
                else rng.normal(0.0, 1.0, n)
            ).astype(np.float32)
            win = np.concatenate([win, dist[None, :]], axis=0)

        # 5% Decoupled-covariate stress test on real/SCM/GP tables too (matches mosfet_aging switching regime!):
        # One covariate stays correlated in early context, then switches to a persistent step/square while target continues!
        if win.shape[0] > 1 and ctx_len >= 128 and rng.random() < self.decoupled_prob:
            win = win.copy()
            c_idx = int(rng.integers(1, win.shape[0]))
            cut = int(rng.uniform(0.55, 0.85) * ctx_len)
            c_fin = win[c_idx, :cut]
            c_fin = c_fin[np.isfinite(c_fin)]
            if len(c_fin) > 8:
                c_mu, c_sd = float(np.mean(c_fin)), max(float(np.std(c_fin)), 1e-12)
                lvl = (
                    c_mu + float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.0)) * c_sd
                )
                win[c_idx, cut:] = lvl + rng.normal(
                    0.0, 0.05 * c_sd, size=win.shape[1] - cut
                ).astype(np.float32)

        if rng.random() < self.missing_prob:
            if rng.random() < 0.5:
                mask = rng.random((win.shape[0], max(1, ctx_len - 4))) < rng.uniform(
                    0.01, 0.08
                )
                win[:, : max(1, ctx_len - 4)][mask] = np.nan
            else:
                blk = int(rng.integers(2, max(3, ctx_len // 10)))
                pos = int(rng.integers(0, max(1, ctx_len - blk - 4)))
                c = int(rng.integers(0, win.shape[0]))
                win[c, pos : pos + blk] = np.nan
        return win

    def _sample_one(self, rng: np.random.Generator, ctx_len: int) -> np.ndarray:
        need = ctx_len + HORIZON
        u = rng.random()
        p1 = self.real_share
        p2 = p1 + self.kernel_share
        p3 = p2 + self.scm_share

        if self.real_pool is not None and u < p1:
            win = self.real_pool.sample_window(rng, ctx_len, max_vars=self.max_vars)
            if rng.random() < self.tsmixup_prob:
                # Mix with another real table OR a KernelSynth GP for infinite operational hybrids!
                if rng.random() < 0.7:
                    win2 = self.real_pool.sample_window(
                        rng, ctx_len, max_vars=self.max_vars
                    )
                else:
                    win2 = sample_kernelsynth_table(rng, need, max(0, win.shape[0] - 1))
                v_common = min(win.shape[0], win2.shape[0])
                w1 = _normalize_sign_aligned(win[:v_common], ctx_len)
                w2 = _normalize_sign_aligned(win2[:v_common], ctx_len)
                alpha = float(rng.beta(1.5, 1.5))
                mixed = alpha * np.nan_to_num(w1, 0.0) + (1.0 - alpha) * np.nan_to_num(
                    w2, 0.0
                )
                both_nan = (~np.isfinite(w1)) & (~np.isfinite(w2))
                mixed[both_nan] = np.nan
                sc = float(np.exp(rng.uniform(np.log(0.1), np.log(100.0))))
                win = (mixed * sc + rng.uniform(-5, 5) * sc).astype(np.float32)
        elif u < p2:
            n_cov = int(
                rng.choice([0, 1, 2, 3, 4, 5], p=[0.05, 0.20, 0.15, 0.15, 0.15, 0.30])
            )
            win = sample_kernelsynth_table(rng, need, n_cov)
        elif self.scm_pool is not None and u < p3:
            win = self.scm_pool.sample_window(
                rng,
                ctx_len,
                max_vars=self.max_vars,
                p_target_swap=0.20,
                p_time_warp=0.20,
            )
        elif u < p3 + self.jitter_share:
            n_cov = int(rng.choice([1, 2, 3, 4, 5], p=[0.10, 0.15, 0.25, 0.25, 0.25]))
            win = sample_jitter_table(rng, need, n_cov)
        elif u < p3 + self.jitter_share + self.switch_share:
            n_cov = int(rng.choice([1, 2, 3, 4, 5], p=[0.15, 0.20, 0.25, 0.25, 0.15]))
            win = sample_switching_table(rng, need, n_cov)
        else:
            n_cov = int(
                rng.choice([0, 1, 2, 3, 4, 5], p=[0.05, 0.20, 0.15, 0.15, 0.15, 0.30])
            )
            win = sample_coupled_table(rng, need, n_cov)

        return self._augment(rng, win, ctx_len)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng(
            self.seed + 10007 * wid + np.random.randint(0, 1_000_000)
        )

        while True:
            ctx_len = int(rng.choice(CONTEXT_LENGTH_BUCKETS, p=CONTEXT_LENGTH_PROBS))
            if ctx_len >= 1936:
                bs = max(8, self.batch_size // 4)
            elif ctx_len >= 1024:
                bs = max(16, self.batch_size // 2)
            else:
                bs = self.batch_size

            windows = [self._sample_one(rng, ctx_len) for _ in range(bs)]
            v_max = max(w.shape[0] for w in windows)
            ctx_batch = np.full((bs, v_max, ctx_len), np.nan, dtype=np.float32)
            fut_batch = np.full((bs, v_max, HORIZON), np.nan, dtype=np.float32)
            roles = np.ones((bs, v_max), dtype=np.int64)
            roles[:, 0] = 0
            vmask = np.zeros((bs, v_max), dtype=bool)

            for i, w in enumerate(windows):
                v = w.shape[0]
                ctx_batch[i, :v] = w[:, :ctx_len]
                fut_batch[i, :v] = w[:, ctx_len : ctx_len + HORIZON]
                vmask[i, :v] = True

            yield (
                torch.from_numpy(ctx_batch),
                torch.from_numpy(fut_batch),
                torch.from_numpy(roles),
                torch.from_numpy(vmask),
            )
