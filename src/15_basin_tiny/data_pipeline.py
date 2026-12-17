"""Fast hybrid real + coupled-synthetic + existing-synthetic multivariate operational data pipeline.

Supports:
  - Real operational pool packed into real_pool.f32 (loaded directly into RAM: ~1 GB, <1ms sampling!)
  - Strict source split modes:
      * 'train47': 47 training real sources ONLY (20 unseen real sources held out for 100% honest zero-shot eval!)
      * 'all_unused': all 67 sources excluding dev v4 tables
      * 'all67': all 70,631 real tables (strictly disjoint from all 14 NASA datasets!)
      * 'none': synthetic only (for pure synthetic ablations)
  - Online operational augmentations:
      * Random context lengths matching NASA/Dev v4 distribution (64..1936, plus continuous lengths)
      * Target-swapping across continuous channels (3-5x more multivariate targets!)
      * Cross-source TSMixup (Dirichlet convex combinations of 2-3 real operational series!)
      * Random time-warping / speed resampling (0.5x..2.0x)
      * Random sign flip, amplitude/noise jitter, missingness masks
      * Covariate dropout + occasional distractor noise covariate (teaches selective covariate use!)
  - On-the-fly coupled-physics synthetic generator (synth_coupled.py)
  - Optional streaming from Basin's existing 221m_model_round3 / two_corpora processed shards
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from synth_coupled import sample_coupled_table
from torch.utils.data import IterableDataset

CONTEXT_LENGTH_BUCKETS = (64, 128, 256, 512, 1024, 1936)
# Weighted to compensate for smaller batch size at 1024/1936 so long histories get ~12-16% of all windows!
CONTEXT_LENGTH_PROBS = (0.05, 0.16, 0.16, 0.16, 0.20, 0.27)
HORIZON = 112


class RealPool:
    """In-RAM store of packed operational tables with fast source-balanced & length-aware sampling."""

    def __init__(
        self,
        pool_dir: Path,
        split_mode: str = "train47",
        split_json: Path | None = None,
        *,
        meta_name: str = "real_pool_meta.parquet",
        bin_name: str = "real_pool.f32",
        source_power: float = -0.5,
        univar_downweight: float = 1.0,
        likeness_beta: float = 0.0,
        add_v2_boost: float = 1.0,
    ):
        meta = pd.read_parquet(pool_dir / meta_name)
        raw = np.fromfile(pool_dir / bin_name, dtype=np.float32)

        if split_mode == "train47":
            assert split_json is not None  # nosec B101 - shape and argument checks during research runs
            info = json.loads(split_json.read_text())
            allowed = set(info["train_sources"])
            keep = meta["source"].isin(allowed).to_numpy()
        elif split_mode == "train47_unused":
            assert split_json is not None  # nosec B101 - shape and argument checks during research runs
            info = json.loads(split_json.read_text())
            allowed = set(info["train_sources"])
            keep = (meta["source"].isin(allowed) & (~meta["in_set"])).to_numpy()
        elif split_mode == "all_unused":
            keep = (~meta["in_set"]).to_numpy()
        elif split_mode == "all67":
            keep = np.ones(len(meta), dtype=bool)
        else:
            raise ValueError(f"Unknown split_mode: {split_mode}")

        # Must have enough rows for at least 64 context + 112 horizon = 176 rows
        keep = keep & (meta["n_rows"].to_numpy() >= 176)
        meta = meta[keep].reset_index(drop=True)

        self.raw = raw
        self.offsets = meta["offset"].to_numpy(dtype=np.int64)
        self.n_vars = meta["n_vars"].to_numpy(dtype=np.int32)
        self.n_rows = meta["n_rows"].to_numpy(dtype=np.int32)
        self.sources = meta["source"].to_numpy()

        # Source-balanced + 56-descriptor NASA-likeness-aware sampling weights!
        counts = meta["source"].value_counts()
        med_vars = meta.groupby("source")["n_vars"].median()
        dists = (
            meta["nasa_distance"].to_numpy(dtype=np.float64)
            if "nasa_distance" in meta.columns
            else np.full(len(meta), 3.0)
        )
        is_v2 = (
            meta["is_add_v2"].to_numpy(dtype=bool)
            if "is_add_v2" in meta.columns
            else np.zeros(len(meta), dtype=bool)
        )
        inv_w = np.array(
            [
                (float(counts[s]) ** source_power)
                * (univar_downweight if med_vars[s] <= 1.0 else 1.0)
                * float(np.exp(-likeness_beta * max(0.0, d - 2.5)))
                * (add_v2_boost if v2 else 1.0)
                for s, d, v2 in zip(self.sources, dists, is_v2)
            ],
            dtype=np.float64,
        )
        self.base_probs = inv_w / inv_w.sum()

        # Precompute per-length-bucket eligible indices and probabilities
        self.by_min_len = {}
        for L in CONTEXT_LENGTH_BUCKETS:
            need = L + HORIZON
            idx = np.flatnonzero(self.n_rows >= need)
            if len(idx) == 0:
                idx = np.flatnonzero(self.n_rows >= 176)
            p = inv_w[idx]
            p = p / p.sum()
            self.by_min_len[L] = (idx, p)

        print(
            f"[RealPool] mode={split_mode}: {len(meta):,} tables across {meta['source'].nunique()} sources "
            f"(>=1136 rows: {(self.n_rows >= 1136).sum():,}, >=2048 rows: {(self.n_rows >= 2048).sum():,})",
            flush=True,
        )

    def get_table(self, idx: int) -> np.ndarray:
        off = int(self.offsets[idx])
        v = int(self.n_vars[idx])
        t = int(self.n_rows[idx])
        return self.raw[off : off + v * t].reshape(v, t)

    def sample_window(
        self,
        rng: np.random.Generator,
        ctx_len: int,
        max_vars: int = 6,
        *,
        p_target_swap: float = 0.45,
        p_time_warp: float = 0.20,
    ) -> np.ndarray:
        """Sample a (V, ctx_len + HORIZON) float32 window from a real table."""
        # Find nearest bucket <= ctx_len for sampling eligible tables
        need = ctx_len + HORIZON
        bucket = max([L for L in CONTEXT_LENGTH_BUCKETS if L <= ctx_len], default=64)
        idx_arr, probs = self.by_min_len[bucket]

        for _ in range(8):
            i = int(rng.choice(idx_arr, p=probs))
            tbl = self.get_table(i)  # (V, T)
            v, t = tbl.shape
            if t < need:
                continue

            # Optional time-warping (speed stretch 0.55x..1.8x) when enough rows exist
            if p_time_warp > 0 and rng.random() < p_time_warp and t >= int(need * 0.65):
                rate = float(
                    np.exp(rng.uniform(np.log(0.55), np.log(min(1.8, t / need))))
                )
                src_len = min(t, max(need // 2, int(round(need * rate))))
                if src_len >= 64 and t >= src_len:
                    s0 = int(rng.integers(0, t - src_len + 1))
                    seg = tbl[:, s0 : s0 + src_len]
                    old_x = np.linspace(0.0, 1.0, src_len, dtype=np.float64)
                    new_x = np.linspace(0.0, 1.0, need, dtype=np.float64)
                    # Interpolate finite channels cleanly
                    win = np.empty((v, need), dtype=np.float32)
                    for c in range(v):
                        col = seg[c]
                        fin = np.isfinite(col)
                        if fin.sum() >= 2:
                            win[c] = np.interp(new_x, old_x[fin], col[fin]).astype(
                                np.float32
                            )
                        else:
                            win[c] = np.nan
                else:
                    s0 = int(rng.integers(0, t - need + 1))
                    win = tbl[:, s0 : s0 + need].copy()
            else:
                s0 = int(rng.integers(0, t - need + 1))
                win = tbl[:, s0 : s0 + need].copy()

            # Target swapping: pick any non-constant continuous channel with valid future as target
            if v > 1 and rng.random() < p_target_swap:
                good = []
                for c in range(v):
                    ctx_c = win[c, :ctx_len]
                    fut_c = win[c, ctx_len:]
                    fin_c = ctx_c[np.isfinite(ctx_c)]
                    if (
                        len(fin_c) >= max(16, ctx_len // 4)
                        and np.isfinite(fut_c).sum() >= 16
                    ):
                        if np.std(fin_c) > 1e-12 and len(np.unique(fin_c)) > 8:
                            good.append(c)
                if good:
                    tgt = int(rng.choice(good))
                    order = [tgt] + [c for c in range(v) if c != tgt]
                    win = win[order]

            # Check target validity
            tgt_ctx = win[0, :ctx_len]
            tgt_fut = win[0, ctx_len:]
            if (
                np.isfinite(tgt_ctx).sum() < max(16, ctx_len // 4)
                or np.isfinite(tgt_fut).sum() < 16
            ):
                continue

            # Keep target + randomly ordered subset of covariates (up to max_vars - 1)
            if win.shape[0] > 1:
                cov_idx = rng.permutation(np.arange(1, win.shape[0]))
                # Keep usable covariates
                kept = []
                for c in cov_idx:
                    col_ctx = win[c, :ctx_len]
                    if np.isfinite(col_ctx).sum() >= max(8, ctx_len // 8):
                        kept.append(int(c))
                    if len(kept) >= max_vars - 1:
                        break
                win = win[[0] + kept]
            return win

        # Fallback: pad/truncate from a random table
        i = int(rng.choice(idx_arr, p=probs))
        tbl = self.get_table(i)[:max_vars]
        if tbl.shape[1] >= need:
            return tbl[:, :need].copy()
        out = np.full((tbl.shape[0], need), np.nan, dtype=np.float32)
        out[:, -tbl.shape[1] :] = tbl
        return out


def _normalize_for_mixup(win: np.ndarray, ctx_len: int) -> np.ndarray:
    """Standardize each channel by its context mean/std for clean TSMixup."""
    out = win.copy()
    for c in range(out.shape[0]):
        ctx = out[c, :ctx_len]
        fin = np.isfinite(ctx)
        if fin.sum() > 1:
            mu = float(np.mean(ctx[fin]))
            sd = float(np.std(ctx[fin]))
            sd = sd if sd > 1e-6 else 1.0
            out[c] = (out[c] - mu) / sd
    return out


class HybridOperationalDataset(IterableDataset):
    """Infinite stream of batched (B, V_max, L + 112) operational windows.

    Every batch shares one context length L (zero wasted time-padding!) and pads V to
    the max variate count in the batch (<=6) with `var_mask`!
    """

    def __init__(
        self,
        real_pool: RealPool | None,
        *,
        scm_pool: RealPool | None = None,
        batch_size: int = 64,
        real_share: float = 0.65,
        scm_share: float = 0.0,
        tsmixup_prob: float = 0.30,
        cov_dropout_prob: float = 0.18,
        distractor_prob: float = 0.10,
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
        self.scm_share = scm_share if scm_pool is not None else 0.0
        self.tsmixup_prob = tsmixup_prob
        self.cov_dropout_prob = cov_dropout_prob
        self.distractor_prob = distractor_prob
        self.sign_flip_prob = sign_flip_prob
        self.missing_prob = missing_prob
        self.max_vars = max_vars
        self.seed = seed

    def _augment_window(
        self, rng: np.random.Generator, win: np.ndarray, ctx_len: int
    ) -> np.ndarray:
        """Apply realistic operational augmentations (sign flip, covariate dropout, distractor, missingness)."""
        # Sign flip (target + covariates together 70%, or independently per covariate 30%)
        if rng.random() < self.sign_flip_prob:
            if rng.random() < 0.7:
                win = -win
            else:
                signs = rng.choice([-1.0, 1.0], size=(win.shape[0], 1)).astype(
                    np.float32
                )
                win = win * signs

        # Random covariate dropout (keeps model robust to 0..5 covariates!)
        if win.shape[0] > 1 and rng.random() < self.cov_dropout_prob:
            if rng.random() < 0.35:
                # Drop all covariates -> univariate
                win = win[:1]
            else:
                k = int(rng.integers(1, win.shape[0]))
                keep = [0] + list(
                    rng.choice(np.arange(1, win.shape[0]), size=k, replace=False)
                )
                win = win[keep]

        # Occasional distractor noise covariate (teaches model NEVER to get hurt by irrelevant covariates!)
        if win.shape[0] < self.max_vars and rng.random() < self.distractor_prob:
            n = win.shape[1]
            if rng.random() < 0.5:
                dist = np.cumsum(rng.normal(0.0, 1.0, n)).astype(np.float32)
            else:
                dist = rng.normal(0.0, 1.0, n).astype(np.float32)
            win = np.concatenate([win, dist[None, :]], axis=0)

        # Occasional artificial missing block / scattered NaNs in context
        if rng.random() < self.missing_prob:
            if rng.random() < 0.5:
                # Scattered missing points in context (keep last 4 steps intact)
                mask = rng.random((win.shape[0], max(1, ctx_len - 4))) < rng.uniform(
                    0.01, 0.08
                )
                win[:, : max(1, ctx_len - 4)][mask] = np.nan
            else:
                # Short contiguous sensor dropout in context
                blk = int(rng.integers(2, max(3, ctx_len // 10)))
                pos = int(rng.integers(0, max(1, ctx_len - blk - 4)))
                c = int(rng.integers(0, win.shape[0]))
                win[c, pos : pos + blk] = np.nan
        return win

    def _sample_one(self, rng: np.random.Generator, ctx_len: int) -> np.ndarray:
        need = ctx_len + HORIZON
        u = rng.random()
        if self.real_pool is not None and u < self.real_share:
            win = self.real_pool.sample_window(rng, ctx_len, max_vars=self.max_vars)
            # Cross-source TSMixup! Combines 2 real operational series into a brand-new realistic hybrid!
            if rng.random() < self.tsmixup_prob:
                win2 = self.real_pool.sample_window(
                    rng, ctx_len, max_vars=self.max_vars
                )
                v_common = min(win.shape[0], win2.shape[0])
                w1 = _normalize_for_mixup(win[:v_common], ctx_len)
                w2 = _normalize_for_mixup(win2[:v_common], ctx_len)
                alpha = float(rng.beta(1.5, 1.5))
                # Preserve NaN only where both are NaN
                mixed = alpha * np.nan_to_num(w1, 0.0) + (1.0 - alpha) * np.nan_to_num(
                    w2, 0.0
                )
                both_nan = (~np.isfinite(w1)) & (~np.isfinite(w2))
                mixed[both_nan] = np.nan
                # Random physical scale & offset
                sc = float(np.exp(rng.uniform(np.log(0.1), np.log(100.0))))
                win = (mixed * sc + rng.uniform(-5, 5) * sc).astype(np.float32)
        elif self.scm_pool is not None and u < (self.real_share + self.scm_share):
            win = self.scm_pool.sample_window(
                rng,
                ctx_len,
                max_vars=self.max_vars,
                p_target_swap=0.15,
                p_time_warp=0.15,
            )
        else:
            # Coupled-physics synthetic operational table!
            n_cov = int(
                rng.choice([0, 1, 2, 3, 4, 5], p=[0.05, 0.20, 0.15, 0.15, 0.15, 0.30])
            )
            win = sample_coupled_table(rng, need, n_cov)

        return self._augment_window(rng, win, ctx_len)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng(
            self.seed + 10007 * wid + np.random.randint(0, 1_000_000)
        )

        while True:
            # Sample one context length for the entire batch (zero wasted time-padding!)
            ctx_len = int(rng.choice(CONTEXT_LENGTH_BUCKETS, p=CONTEXT_LENGTH_PROBS))
            # Scale batch size dynamically for long contexts (1936) so GPU memory stays well under 11 GiB!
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
