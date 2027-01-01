"""Basin-Tiny inference in plain eager PyTorch (no torch.compile, no CUDA graphs, no custom kernels).

The model and the forecast pipeline of the reported Basin-Tiny recipe (`src/18_basin_220m/model_220m.py`,
`src/15_basin_tiny/infer_v9.py`, `eval_220m_full.py --no-up128`) written for speed, with the same forecasts bit for bit:
one float32 model call on the mirror pair `[+x, -x]`, the quantiles combined as `0.5 * (q(+x) - flip(q(-x)))`, and the
forecast bounded by the history (`guard`, reach 10, no hold rule).

Only the released configuration (`best_head.pt`) is implemented (`BasinTinyV2Config.check_supported`). The module tree has the
research model's names, so the checkpoint loads with `strict=True`.

What is different from the research code (log: `OPTIMIZATION_LOG.md`): fewer and larger operations (the model is
launch-bound, the GPU is idle most of the time), everything that depends only on shapes cached, the history uploaded once
from page-locked memory. What is NOT different: every sum, scan, softmax, normalisation and matrix product runs with the
research code's shapes, so the order of the additions, and therefore every bit, is the same.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, fields
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DENSE_QUANTILES_41 = (
    0.01, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375,
    0.4, 0.425, 0.45, 0.475, 0.5, 0.525, 0.55, 0.575, 0.6, 0.625, 0.65, 0.675, 0.7, 0.725, 0.75, 0.775,
    0.8, 0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975, 0.99,
)  # fmt: skip
QUANTILES_9 = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
EVAL_Q9 = slice(
    4, 37, 4
)  # columns 4, 8, ..., 36 of the 41 dense quantiles = the 9 reported levels
LOG_LAYOUT = ((64, 1), (48, 4), (48, 16))
GUARD_REACH = (
    10.0  # the benchmark's guard (eval_utils_220m.guarded_all): reach 10, no hold rule
)
GUARD_HOLD = None


@dataclass(frozen=True)
class BasinTinyV2Config:
    patch_size: int = 16
    horizon: int = 112
    max_context_patches: int = 128
    max_output_patches: int = 0
    d_model: int = 384
    num_heads: int = 6
    d_ff: int = 992
    num_layers: int = 12
    group_every: int = 2
    rope_partial_factor: float = 0.5
    rope_theta: float = 10000.0
    logn_ref_time: float = 128.0
    norm_eps: float = 1e-6
    dropout: float = 0.05
    quantiles: tuple = QUANTILES_9
    dense_quantiles: tuple = DENSE_QUANTILES_41
    use_surgical_copy: bool = True
    analog_dropout: float = 0.50
    safe_quad_trend: bool = True
    apply_v1_self: bool = True
    anchor_init_bias: float = 0.6
    use_logv_self_bias: bool = True
    self_bias_floor: float = 0.05
    logv_bias_scale: float = 0.5
    use_dec_cov_iso: bool = False
    use_dec_self_bias: bool = True
    dec_self_bias_init: float = 3.5
    use_causal_conv_stem: bool = True
    use_last_patch_skip: bool = True
    use_local_boundary_head: bool = True
    use_bidirectional_global: bool = True
    use_multiscale_conv_stem: bool = True
    use_lag_group_attn: bool = False

    def check_supported(self):
        """This file implements the released configuration only; anything else would silently compute something else."""
        want = BasinTinyV2Config()
        for f in fields(self):
            if f.name in (
                "dropout",
                "analog_dropout",
                "anchor_init_bias",
                "dec_self_bias_init",
            ):
                continue  # training-only
            if getattr(self, f.name) != getattr(want, f.name):
                raise NotImplementedError(
                    f"config {f.name}={getattr(self, f.name)!r}: basin_tiny_v2_pytorch.py implements {getattr(want, f.name)!r}"
                )

    @property
    def output_patches(self) -> int:
        return math.ceil(self.horizon / self.patch_size)


class _Cache(dict):
    """A dict that drops its oldest entry beyond `limit` items (a long-running service sees many shapes)."""

    def __init__(self, limit: int = 48):
        super().__init__()
        self.limit = limit

    def __setitem__(self, key, value):
        if key not in self and len(self) >= self.limit:
            del self[next(iter(self))]
        super().__setitem__(key, value)


_FILL_BLOCKS = _Cache(limit=512)


def _fill_block(shape: tuple, dtype: torch.dtype, device, nan: bool) -> torch.Tensor:
    """A cached block of zeros (False) or NaN: what a constant pad writes into the new columns."""
    key = (shape, dtype, device, nan)
    blk = _FILL_BLOCKS.get(key)
    if blk is None:
        blk = torch.full(shape, float("nan") if nan else 0, dtype=dtype, device=device)
        _FILL_BLOCKS[key] = blk
    return blk


def _lpad(x: torch.Tensor, n: int, nan: bool = False) -> torch.Tensor:
    """`F.pad(x, (n, 0))` as one concatenation with a cached block (F.pad is a fill and a copy: two kernels)."""
    return torch.cat(
        (_fill_block((*x.shape[:-1], n), x.dtype, x.device, nan), x), dim=-1
    )


def _rpad(x: torch.Tensor, n: int) -> torch.Tensor:
    """`F.pad(x, (0, n))` with zeros, see `_lpad`."""
    return torch.cat(
        (x, _fill_block((*x.shape[:-1], n), x.dtype, x.device, False)), dim=-1
    )


# ------------------------------------------------------------------------------------------------------------------
# parameter containers (the research model's module tree, so that the checkpoint loads with strict=True)
# ------------------------------------------------------------------------------------------------------------------
def _sq(x: torch.Tensor) -> torch.Tensor:
    """x squared: `x * x`, the product `pow(x, 2)` computes in both the CPU and the CUDA kernel (bit for bit), as one cheap op."""
    return x * x


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.skip = nn.Linear(in_dim, out_dim)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)


class TimeAttention(nn.Module):
    def __init__(self, cfg: BasinTinyV2Config, layer_idx: int):
        super().__init__()
        d, hd = cfg.d_model, cfg.d_model // cfg.num_heads
        self.norm = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(hd)
        self.k_norm = RMSNorm(hd)
        self.gate = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.v_res_logit = (
            nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), -2.2))
            if layer_idx > 0
            else None
        )


class GroupAttention(nn.Module):
    def __init__(self, cfg: BasinTinyV2Config):
        super().__init__()
        d, hd, h = cfg.d_model, cfg.d_model // cfg.num_heads, cfg.num_heads
        self.norm = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(hd)
        self.k_norm = RMSNorm(hd)
        self.gate = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.signal = nn.Parameter(torch.zeros(h, d))
        self.self_bias = nn.Parameter(torch.full((1, h, 1, 1), 1.0))
        self.dec_self_bias = nn.Parameter(
            torch.full((1, h, 1, 1), float(cfg.dec_self_bias_init))
        )
        half = hd // 2
        turned = torch.ones(half, dtype=torch.bool)
        turned[0::2] = False
        self.register_buffer("turned", turned, persistent=False)


class Block(nn.Module):
    def __init__(self, cfg: BasinTinyV2Config, layer_idx: int):
        super().__init__()
        self.time_attn = TimeAttention(cfg, layer_idx)
        self.has_group = cfg.group_every > 0 and (layer_idx + 1) % cfg.group_every == 0
        self.group_attn = GroupAttention(cfg) if self.has_group else None
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)


class LocalBoundary(nn.Module):
    def __init__(self, d_model: int, n_steps: int = 32, hidden: int = 512):
        super().__init__()
        self.n_steps = n_steps
        self.conv3 = nn.Conv1d(3, 32, kernel_size=3, padding=0)
        self.conv7 = nn.Conv1d(3, 32, kernel_size=7, padding=0)
        self.conv15 = nn.Conv1d(3, 32, kernel_size=15, padding=0)
        self.loc_proj = nn.Linear(96 * 6, 256)
        self.ctx_norm = RMSNorm(d_model)
        self.ctx_proj = nn.Linear(d_model, 256)
        self.fc1 = nn.Linear(256 + 256 + 32 + 3, hidden * 2)
        self.fc2 = nn.Linear(hidden, n_steps * 3)
        t = torch.arange(n_steps, dtype=torch.float32)
        taper = torch.ones(n_steps, dtype=torch.float32)
        decay_mask = t >= 12.0
        taper[decay_mask] = 0.5 * (
            1.0 + torch.cos(math.pi * (t[decay_mask] - 11.0) / float(n_steps - 11))
        )
        self.register_buffer("taper", taper, persistent=False)


class Core(nn.Module):
    def __init__(self, cfg: BasinTinyV2Config):
        super().__init__()
        p, d = cfg.patch_size, cfg.d_model
        self.conv_stem = nn.ModuleDict(
            {
                "k3": nn.Conv1d(3, 6, kernel_size=3, padding=0),
                "k7": nn.Conv1d(3, 6, kernel_size=7, padding=0),
                "proj": nn.Conv1d(12, 3, kernel_size=1),
                "k15": nn.Conv1d(3, 8, kernel_size=15, padding=0),
                "k31": nn.Conv1d(3, 8, kernel_size=31, padding=0),
                "proj_long": nn.Conv1d(16, 3, kernel_size=1),
            }
        )
        self.patch_embed = ResidualMLP(7 * p + 5, 2 * d, d)
        self.role_embed = nn.Embedding(2, d)
        self.future_queries = nn.Parameter(torch.randn(cfg.output_patches, d) * 0.02)
        self.origin_stats_proj = ResidualMLP(5, d, d)
        self.last_patch_proj = nn.Linear(d, d, bias=False)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.num_layers)])
        self.final_norm = RMSNorm(d)
        num_dense_q = len(cfg.dense_quantiles)
        self.head = ResidualMLP(d, 2 * d, p * (2 + num_dense_q - 1))
        self.local_boundary = LocalBoundary(d, n_steps=32, hidden=512)
        d_levels = torch.tensor(cfg.dense_quantiles, dtype=torch.float64)
        gaps = torch.special.ndtri(d_levels).diff() / math.log(2.0)
        dm = cfg.dense_quantiles.index(0.5)
        self.register_buffer("down_w", gaps[:dm].float(), persistent=False)
        self.register_buffer("up_w", gaps[dm:].float(), persistent=False)


def _solve_3x3_sym(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Closed-form Cramer/cofactor 3x3 symmetric solve (research code, unchanged)."""
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a11, a12, a22 = A[..., 1, 1], A[..., 1, 2], A[..., 2, 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = torch.where(
        det.abs() > 1e-18, 1.0 / det.clamp(min=1e-18), torch.zeros_like(det)
    )
    inv_det = torch.where(det < -1e-18, 1.0 / det.clamp(max=-1e-18), inv_det)
    x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
    x1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
    return torch.stack((x0, x1, x2), dim=-1)


class CopyTrend(nn.Module):
    """The SurgicalCopyTrend + SafeQ head (research: FastSurgicalCopyTrend), evaluation only."""

    def __init__(
        self,
        d_model: int,
        horizon: int = 112,
        n_quantiles: int = 41,
        median_idx: int = 20,
    ):
        super().__init__()
        self.horizon = horizon
        self.n_q = n_quantiles
        self.median_idx = median_idx
        self.sharp = (15.0, 120.0, 1000.0)
        self.mv_sharp = (25.0, 250.0)
        self.patch = 16
        self.leads = horizon // self.patch
        lags, start = [], 0
        for count, span in LOG_LAYOUT:
            lags += [
                (start + span * j + span / 2.0, span) for j in range(count - 1, -1, -1)
            ]
            start += count * span
        raw_logits = torch.tensor(
            [math.log(span) - lag / 180.0 for lag, span in lags], dtype=torch.float32
        )
        self.register_buffer(
            "lag_weights", torch.softmax(raw_logits, 0), persistent=False
        )
        self.register_buffer(
            "level_weights",
            torch.tensor([0.10, 0.25, 0.70], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "mv_level_weights",
            torch.tensor([0.15, 0.50], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "sharp_t", torch.tensor(self.sharp, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "mv_sharp_t",
            torch.tensor(self.mv_sharp, dtype=torch.float32),
            persistent=False,
        )
        self.fill_val = 0.25
        h_grid = torch.arange(1, horizon + 1, dtype=torch.float64)[None, :]
        phi = 0.985
        self.register_buffer("h_grid", h_grid, persistent=False)
        self.register_buffer(
            "h_damp", phi * (1.0 - phi**h_grid) / (1.0 - phi), persistent=False
        )
        self.register_buffer("curv_damp", torch.exp(-h_grid / 96.0), persistent=False)
        self.register_buffer(
            "hg_sc", torch.arange(1, 33, dtype=torch.float64)[None, :], persistent=False
        )
        self._step_cache: dict = {}
        self.n_u_rel = len(self.sharp)
        self.n_u_abs = 1
        self.n_mv = len(self.mv_sharp)
        self.n_tr = 3
        self.n_cands = 1 + self.n_u_rel + self.n_u_abs + self.n_mv + self.n_tr
        p = self.patch
        in_dim = (
            48 + 12 + p + (self.n_u_rel + self.n_u_abs) * p + self.n_u_rel * p + self.n_u_rel * 4
            + self.n_mv * p + self.n_mv * p + self.n_mv * 4 + self.n_tr * p + 7 + 2 + 3
        )  # fmt: skip
        self.state_proj = nn.Linear(d_model, 48)
        self.lead_emb = nn.Embedding(self.leads, 12)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU()
        )
        self.mix_logits = nn.Linear(192, self.n_cands * p)
        self.narrow_gate = nn.Linear(192, p)

    @torch.no_grad()
    def prepare(self, device: torch.device):
        """Index tensors and constants of the batched 3x3 solves and the stacked trend fits, on the device."""

        def i64(v):
            return torch.tensor(v, dtype=torch.long, device=device)

        def f64(v):
            return torch.tensor(v, dtype=torch.float64, device=device)

        inf = float("inf")
        self._idx3 = dict(
            sym6=i64([0, 1, 2, 4, 5, 8]),  # a00 a01 a02 a11 a12 a22 of a row-major 3x3
            ix=i64([3, 2, 1, 0, 1, 0, 4, 1, 2, 2, 0, 1]),  # first factors of the 12 cofactor products
            iy=i64([5, 4, 4, 5, 2, 3, 4, 5, 3, 2, 4, 1]),  # second factors
            cmat=i64([0, 1, 2, 1, 3, 4, 2, 4, 5]),  # symmetric cofactor matrix from c00 c01 c02 c11 c12 c22
            lo=f64([1e-18, -inf]), hi=f64([inf, -1e-18]),
            ia=i64([0, 0, 1]), ib=i64([0, 1, 1]), ia_s=i64([0, 0]), ib_s=i64([1, 0]),
            lo2=f64([-2.5, -2.0]), hi2=f64([2.5, 2.0]), lo_q=f64([-25.0, -12.0]), hi_q=f64([25.0, 12.0]),
        )  # fmt: skip
        self._cpu = device.type != "cuda"
        self.zero32 = torch.zeros((), dtype=torch.float32, device=device)
        self.zero64 = torch.zeros((), dtype=torch.float64, device=device)
        self.two64 = torch.full((), 2.0, dtype=torch.float64, device=device)
        self.hg2 = torch.cat(
            (self.h_grid, self.h_damp), dim=0
        )  # (2, 112): the grids of the linear and the damped trend

    def _get_step_bufs(self, steps: int, device: torch.device) -> dict:
        key = (steps, device)
        buf = self._step_cache.get(key)
        if buf is None:
            p, leads = self.patch, self.leads
            pos = torch.arange(steps + 1, device=device)
            firsts = {span: (pos - span).clamp_min(0) for span in (1, 4, 16)}
            lead_end = (
                pos[None, :] + (torch.arange(1, leads + 1, device=device) * p)[:, None]
            ) <= steps
            idx_t = torch.arange(steps, device=device)[None, :]
            W_max = min(128, steps)
            t_idx = torch.arange(W_max, device=device, dtype=torch.float64) - (
                W_max - 1.0
            )
            win_masks = torch.stack(
                [(t_idx >= -(wl - 1.0)).double() for wl in (min(32, W_max), W_max)],
                dim=0,
            )
            sc_h = 32
            W_sc = max(1, min(128, steps - sc_h))
            ts = torch.arange(W_sc, device=device, dtype=torch.float64) - (W_sc - 1.0)
            wm_s = torch.stack(
                [(ts >= -(min(32, W_sc) - 1.0)).double(), torch.ones_like(ts)], dim=0
            )
            buf = {
                "pos": pos, "back": (steps - pos).float(), "firsts": firsts, "lead_end": lead_end, "idx_t": idx_t,
                "t_idx": t_idx, "win_masks": win_masks, "ts": ts, "wm_s": wm_s,
                "firsts_all": torch.stack([firsts[sp] for _, sp in LOG_LAYOUT]),  # (3, S): one gather for the three spans
                "seen_min": torch.tensor([[sp * 0.5] for _, sp in LOG_LAYOUT], dtype=torch.float32, device=device),
            }  # fmt: skip
            # constants of the stacked trend fits (the products with a 0/1 mask are exact, so u^3 and u^4 are formed once)
            ones = torch.ones_like(t_idx)
            u1 = t_idx / max(float(W_max), 1.0)
            u2 = u1 * u1
            buf["t_ones"] = torch.stack((ones, t_idx))
            buf["U5"] = torch.stack((ones, u1, u2, u2 * u1, u2 * u2))
            buf["U3"] = buf["U5"][:3].contiguous()
            buf["u1"], buf["u2"] = u1[None, :], u2[None, :]
            uf = self.h_grid / max(float(W_max), 1.0)
            buf["uf"], buf["uf2"] = uf, uf * uf
            rs = float(W_max) / 64.0
            e3 = torch.tensor(
                [1e-6 * rs, 1e-3 * rs, 0.08 * rs], dtype=torch.float64, device=device
            )
            buf["E3"] = e3
            buf["Wh"] = W_sc
            ones_h = torch.ones_like(ts)
            us = ts / max(float(W_sc), 1.0)
            us2 = us * us
            buf["t_ones_s"] = torch.stack((ones_h, ts))
            buf["U5s"] = torch.stack((ones_h, us, us2, us2 * us, us2 * us2))
            buf["U3s"] = buf["U5s"][:3].contiguous()
            uf_s = self.hg_sc / max(float(W_sc), 1.0)
            buf["uf_s"], buf["uf_s2"] = uf_s, uf_s * uf_s
            rs_q = float(W_sc) / 64.0
            e3s = torch.tensor(
                [1e-6 * rs_q, 1e-3 * rs_q, 0.08 * rs_q],
                dtype=torch.float64,
                device=device,
            )
            buf["E3both"] = torch.stack((e3, e3s))[:, None, :]
            if len(self._step_cache) >= 48:
                del self._step_cache[next(iter(self._step_cache))]
            self._step_cache[key] = buf
        return buf

    # -------------------------------------------------------------------------------------------------------------
    def _calm(self, xw, ow, asw):
        """Recent calmness of the target: float64 statistics of the last 16 and 32 steps."""
        steps = xw.shape[-1]
        t16, t32 = min(16, steps), min(32, steps)
        o16, o32 = ow[:, -t16:].double(), ow[:, -t32:].double()
        n16 = o16.sum(dim=-1, keepdim=True).clamp_min(1.0)
        n32 = o32.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m16 = (xw[:, -t16:] * o16).sum(dim=-1, keepdim=True) / n16
        m32 = (xw[:, -t32:] * o32).sum(dim=-1, keepdim=True) / n32
        sd16 = (
            ((_sq((xw[:, -t16:] - m16)) * o16).sum(dim=-1) / n16.squeeze(-1))
            .clamp_min(0.0)
            .sqrt()
        )
        sd32 = (
            ((_sq((xw[:, -t32:] - m32)) * o32).sum(dim=-1) / n32.squeeze(-1))
            .clamp_min(0.0)
            .sqrt()
        )
        calm = (
            (torch.stack((sd16, sd32), dim=1) / asw[:, None]).clamp(0.0, 10.0).float()
        )  # (rows, 2): the 16 and the 32 step calmness
        calm32 = calm[:, 1]
        not_calm_plateau = calm32 >= 0.06
        calm_feats = torch.cat(
            (calm.clamp_max(2.0), (torch.log1p(calm32 * 20.0) / 3.0)[:, None]), dim=1
        )
        return not_calm_plateau, calm_feats, sd32

    @staticmethod
    def _corr_pair(seg: torch.Tensor, ms: torch.Tensor):
        nm = ms.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mu = (seg * ms).sum(dim=-1, keepdim=True) / nm
        yc = (seg - mu) * ms
        ss = _sq(yc).sum(dim=-1, keepdim=True)
        yn = yc / ss.sqrt().clamp_min(1e-6)
        cl = torch.bmm(yn, yn.transpose(1, 2)).abs().clamp(0.0, 1.0)
        dm = ms[:, :, 1:] * ms[:, :, :-1]
        dy = (seg[:, :, 1:] - seg[:, :, :-1]) * dm
        dmu = dy.sum(dim=-1, keepdim=True) / dm.sum(dim=-1, keepdim=True).clamp_min(1.0)
        dyc = (dy - dmu) * dm
        dyn = dyc / _sq(dyc).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        cd = torch.bmm(dyn, dyn.transpose(1, 2)).abs().clamp(0.0, 1.0)
        return cl, cd, (ss / nm).sqrt().squeeze(-1)

    def _coupling(self, z_bv, obs_f_bv, var_mask):
        """Cross-variate coupling weights w_pair (b, v, v)."""
        b, v, steps = z_bv.shape
        cl_g, cd_g, std_g = self._corr_pair(z_bv, obs_f_bv)
        corr_max = torch.maximum(cl_g, cd_g)
        if steps >= 128:
            cl_r, cd_r, std_r = self._corr_pair(
                z_bv[:, :, -128:], obs_f_bv[:, :, -128:]
            )
            cr_max = torch.maximum(cl_r, cd_r)
            cov_active = (std_r > 0.20 * std_g.clamp_min(1e-6))[:, None, :]
            corr_max = torch.where(
                cov_active,
                torch.minimum(corr_max, 0.25 * corr_max + 0.75 * cr_max),
                corr_max,
            )
        eye = torch.eye(v, dtype=torch.bool, device=z_bv.device)[None]
        return 0.5 * _sq(corr_max * (var_mask[:, None, :] & (~eye)).float())

    def _pattern_distances(self, sb, y_in: torch.Tensor, of_in: torch.Tensor):
        p = self.patch
        pos = sb["pos"]
        S = y_in.shape[1] + 1
        nr = y_in.shape[0]
        zero = self.zero32.expand(nr, 1)
        total = torch.cat((zero, y_in.cumsum(1)), 1)
        number = torch.cat((zero, of_in.cumsum(1)), 1)

        # the three poolings (spans 1, 4, 16) of the running sums with one gather and one subtraction
        tn = torch.stack((total, number))  # (2, nr, S)
        diff = (
            tn[:, :, None, :] - tn[:, :, sb["firsts_all"]]
        )  # (2, nr, 3, S): total - total[first], number - number[first]
        cnt = diff[1]  # (nr, 3, S)
        mean = diff[0] / cnt.clamp_min(1.0)
        seen_all = (cnt >= sb["seen_min"]).float()
        level = mean[
            :, 2
        ].contiguous()  # pooled over one patch (span 16): the level of every window
        recent = cnt[:, 2]  # and the count of recent values
        vals, masks, start = [], [], 0
        for gi, (count, span) in enumerate(LOG_LAYOUT):
            reach, size = start + span * (count - 1), span * (count - 1) + 1
            vals.append(_lpad(mean[:, gi], reach).unfold(1, size, 1)[:, :S, ::span])
            masks.append(
                _lpad(seen_all[:, gi], reach).unfold(1, size, 1)[:, :S, ::span]
            )
            start += count * span
        windows = torch.cat(vals, -1)
        mask = torch.cat(masks, -1)
        f = (windows - level[..., None]) * mask
        g = f[:, -1:, :]
        q_mask = mask[:, -1:, :]
        weighted = q_mask * self.lag_weights
        key_mask = mask.transpose(1, 2).contiguous()
        f_t = f.transpose(1, 2).contiguous()
        shared = weighted @ key_mask
        own = weighted * _sq(g)
        lacking = own.sum(-1, keepdim=True) - own @ key_mask
        everything = weighted.sum(-1, keepdim=True)
        dist = (
            weighted @ _sq(f_t)
            - 2.0 * (weighted * g) @ f_t
            + own @ key_mask
            + self.fill_val * lacking
        ) / (shared + self.fill_val * (everything - shared)).clamp_min(1e-6)
        energy = (weighted * _sq(g)).sum(-1, keepdim=True) / everything.clamp_min(1e-6)
        floor = energy + 1e-4
        relative = (dist.clamp_min(0.0) / floor).squeeze(1)
        enough = 0.02 * everything.squeeze(-1).squeeze(-1)
        usable = (
            (shared.squeeze(1) >= enough[:, None])
            & (recent >= 1.0)
            & (pos[None, :] >= p)
            & (recent[:, -1:] >= 1.0)
        )
        extra = _sq((level - level[:, -1:])) / floor.squeeze(-1)
        return relative, extra, level, usable, f, mask, key_mask, f_t

    def _readout(self, rc, relative, extra, sharp_t, level_w):
        """Read out the best-matching past windows: softmax-weighted continuations (research: `_readout`)."""
        rows, leads, S, p = rc.rows, self.leads, rc.S, self.patch
        k_cnt = sharp_t.shape[0]
        valid = rc.valid
        scored = (
            relative[:, None, :] + level_w[None, :, None] * extra[:, None, :]
        ).clamp(0.0, 1e6)
        scored_lk = scored[:, None, :, :].expand(rows, leads, k_cnt, S)
        masked = scored_lk.masked_fill(rc.not_ok[:, :, None, :], 1e9)
        nearest = masked.min(dim=-1, keepdim=True).values
        wt = (
            torch.softmax(-sharp_t[None, None, :, None] * (masked - nearest), dim=-1)
            * valid[:, :, None, None].float()
        )
        first = torch.einsum("rlks,rslp->rlkp", wt, rc.moved)
        second = torch.einsum("rlks,rslp->rlkp", wt, rc.moved_sq)
        base_lvl = torch.einsum("rlks,rs->rlk", wt, rc.lvl_u)[..., None]
        rel_o = first + rc.lvl_u[:, -1:][:, None, None, :]
        abs_o = first + base_lvl
        spr_o = torch.log1p((second - _sq(first)).clamp_min(1e-10).sqrt())
        n_eff = torch.exp(-(wt * wt.clamp_min(1e-12).log()).sum(dim=-1))
        mean_sc = (wt * scored_lk).sum(dim=-1)
        mean_bk = torch.einsum("rlks,s->rlk", wt, rc.back)
        conf_o = torch.stack(
            (
                torch.log1p(mean_sc),
                n_eff.log(),
                torch.log1p(mean_bk / p) / 5.0,
                valid[:, :, None].expand(rows, leads, k_cnt).float(),
            ),
            dim=-1,
        )
        return rel_o, abs_o, spr_o, conf_o, valid, mean_sc

    def _self_check(self, sb, rc, mean_sc_u, z_work, ahead, f_u, mask_u, km_u, ft_u):
        rows, p = rc.rows, self.patch
        device = z_work.device
        pos = sb["pos"]
        steps = z_work.shape[-1]
        if steps >= 2 * self.horizon:
            q_sc = steps - self.horizon
            g_sc = f_u[:, q_sc : q_sc + 1, :]
            w_sc = mask_u[:, q_sc : q_sc + 1, :] * self.lag_weights
            sh_sc = w_sc @ km_u
            own_sc = w_sc * _sq(g_sc)
            lack_sc = own_sc.sum(-1, keepdim=True) - own_sc @ km_u
            ev_sc = w_sc.sum(-1, keepdim=True)
            d_sc = (
                w_sc @ _sq(ft_u)
                - 2.0 * (w_sc * g_sc) @ ft_u
                + own_sc @ km_u
                + self.fill_val * lack_sc
            ) / (sh_sc + self.fill_val * (ev_sc - sh_sc)).clamp_min(1e-6)
            en_sc = (w_sc * _sq(g_sc)).sum(-1, keepdim=True) / ev_sc.clamp_min(1e-6)
            rel_sc = (d_sc.clamp_min(0.0) / (en_sc + 1e-4)).squeeze(1)
            ok_sc = (
                (sh_sc.squeeze(1) >= 0.02 * ev_sc.squeeze(-1))
                & (pos[None, :] + self.horizon <= q_sc)
                & (pos[None, :] >= p)
            )
            has_sc = ok_sc.any(dim=-1)
            best_i = rel_sc.masked_fill(~ok_sc, 1e9).argmin(dim=-1)
            ar_idx = torch.arange(rows, device=device)
            pred_sc = (
                ahead[ar_idx, best_i]
                - rc.lvl_u[ar_idx, best_i, None]
                + rc.lvl_u[:, q_sc : q_sc + 1]
            )
            true_sc = z_work[:, q_sc : q_sc + self.horizon]
            naive_sc = (
                (true_sc - z_work[:, q_sc - 1 : q_sc])
                .abs()
                .mean(dim=-1)
                .clamp_min(1e-4)
            )
            err_sc = (pred_sc - true_sc).abs().mean(dim=-1) / naive_sc
            self_check = torch.stack(
                (
                    torch.where(
                        has_sc, torch.log1p(err_sc.clamp(0.0, 10.0)), self.zero32
                    ),
                    has_sc.float(),
                ),
                dim=1,
            )
            sc_pass_analog = (has_sc & (err_sc < 0.90)) | (mean_sc_u[:, 0, -1] < 0.08)
        else:
            self_check = torch.zeros(rows, 2, device=device)
            sc_pass_analog = mean_sc_u[:, 0, -1] < 0.12
        return self_check, sc_pass_analog

    def _solve3(self, A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The research `_solve_3x3_sym` for any batch at once: A (..., 3, 3) symmetric, b (..., 3). The same float
        operations in the same order (every product, every subtraction, `(t0 + t1) + t2` for the sums of three), on stacked
        tensors instead of one scalar column at a time."""
        c = self._idx3
        a6 = A.reshape(*A.shape[:-2], 9).index_select(
            -1, c["sym6"]
        )  # a00 a01 a02 a11 a12 a22
        pm = a6.index_select(-1, c["ix"]) * a6.index_select(-1, c["iy"])
        cf = pm[..., :6] - pm[..., 6:]  # c00 c01 c02 c11 c12 c22
        m3 = a6[..., :3] * cf[..., :3]
        det = (m3[..., 0] + m3[..., 1]) + m3[..., 2]
        rec = torch.reciprocal(
            det[..., None].clamp(min=c["lo"], max=c["hi"])
        )  # 1 / clamp(min=1e-18), 1 / clamp(max=-1e-18)
        inv_det = torch.where(det.abs() > 1e-18, rec[..., 0], self.zero64)
        inv_det = torch.where(det < -1e-18, rec[..., 1], inv_det)
        t = (
            cf.index_select(-1, c["cmat"]).reshape(*cf.shape[:-1], 3, 3)
            * b[..., None, :]
        )
        return ((t[..., 0] + t[..., 1]) + t[..., 2]) * inv_det[..., None]

    def _trends(self, sb, xw, ow, alw, asw, sd32, pre=None):
        rows = xw.shape[0]
        if rows > 2 or self._cpu:
            # stacked sums are bit-identical to separate ones on the GPU only below 16 outputs per reduction, and not on the CPU
            return self._trends_ref(sb, xw, ow, alw, asw, sd32)
        return self._trends_fast(sb, xw, ow, alw, asw, sd32, pre)

    def _trends_fast(self, sb, xw, ow, alw, asw, sd32, pre):
        """`_trends_ref` with the independent fits stacked: fewer, larger operations; every sum keeps its length and its
        reduction tree (stacks of < 16 outputs of windows of at most 128 values), every other operation is element-wise."""
        rows, steps = xw.shape
        leads, p = self.leads, self.patch
        zero64, two64 = self.zero64, self.two64
        obs_d = ow.double()
        sc_eff = torch.maximum(asw, sd32).clamp_min(1e-12)
        if pre is not None and rows == pre.p_last_val.shape[0]:
            last_raw = pre.p_last_val[
                :, 0, -1
            ]  # the last observed value (same gather as below)
        else:
            last_i = torch.where(ow, sb["idx_t"], torch.zeros_like(sb["idx_t"])).argmax(
                dim=-1
            )
            last_raw = xw.gather(1, last_i[:, None]).squeeze(1)
        has_last = ow.any(dim=-1)
        y_u = torch.where(ow, (xw - last_raw[:, None]) / sc_eff[:, None], zero64)
        W = min(128, steps)
        y_sub, m_sub = y_u[:, -W:], obs_d[:, -W:]

        # ---- linear fits of the last 32 and the last W values: 3 sums, then 3 sums of the centred values
        w2 = m_sub[:, None, :] * sb["win_masks"][None]  # (R, 2, W)
        m1 = torch.cat(
            (sb["t_ones"].expand(rows, 2, W), y_sub[:, None, :]), dim=1
        )  # (R, 3, W): 1, t, y
        s1 = (w2[:, :, None, :] * m1[:, None]).sum(dim=-1)  # (R, 2, 3): n, sum t, sum y
        n2 = s1[..., 0]
        ok2 = n2 >= 8.0
        mu = s1[..., 1:3] / n2.clamp_min(1.0)[..., None]  # (R, 2, 2): t_mu, y_mu
        ty = torch.cat(
            (sb["t_idx"].expand(rows, 1, W), y_sub[:, None, :]), dim=1
        )  # (R, 2, W)
        d = (ty[:, None] - mu[..., None]) * w2[:, :, None, :]  # (R, 2, 2, W): dt, dy
        s2 = (
            d.index_select(2, self._idx3["ia"]) * d.index_select(2, self._idx3["ib"])
        ).sum(dim=-1)  # dt*dt, dt*dy, dy*dy
        vv = s2.clamp_min(1e-12)
        vt, cty, vy = vv[..., 0], s2[..., 1], vv[..., 2]
        b2 = cty / vt
        a2 = mu[..., 1] - b2 * mu[..., 0]
        r2_2 = (_sq(cty) / (vt * vy)).clamp(0.0, 1.0)  # (R, 2)

        # ---- quadratic fit (SafeQ) of the last W values, and the same on the window before the last 32 (hold-out)
        s5 = (m_sub[:, None, :] * sb["U5"]).sum(
            dim=-1
        )  # (R, 5): n, sum u, sum u^2, sum u^3, sum u^4
        wy = m_sub * y_sub
        rhs = (wy[:, None, :] * sb["U3"]).sum(dim=-1)  # (R, 3)
        has_hold = steps >= 56
        if has_hold:
            Wh = sb["Wh"]
            ys, ms = y_u[:, -32 - Wh : -32], obs_d[:, -32 - Wh : -32]
            w2s = ms[:, None, :] * sb["wm_s"][None]
            m1s = torch.cat((sb["t_ones_s"].expand(rows, 2, Wh), ys[:, None, :]), dim=1)
            s1s = (w2s[:, :, None, :] * m1s[:, None]).sum(dim=-1)
            ns2 = s1s[..., 0]
            oks2 = ns2 >= 8.0
            mus = s1s[..., 1:3] / ns2.clamp_min(1.0)[..., None]
            tys = torch.cat((sb["ts"].expand(rows, 1, Wh), ys[:, None, :]), dim=1)
            ds = (tys[:, None] - mus[..., None]) * w2s[:, :, None, :]
            s2s = (
                ds.index_select(2, self._idx3["ia_s"])
                * ds.index_select(2, self._idx3["ib_s"])
            ).sum(dim=-1)  # dt*dy, dt*dt
            bs2 = s2s[..., 0] / s2s[..., 1].clamp_min(1e-12)
            as2 = mus[..., 1] - bs2 * mus[..., 0]
            s5h = (ms[:, None, :] * sb["U5s"]).sum(dim=-1)
            rhs_h = ((ms * ys)[:, None, :] * sb["U3s"]).sum(dim=-1)
            S = torch.stack((s5, s5h))  # (2, R, 5)
            E = sb["E3both"]  # (2, 1, 3)
            coef_both = self._solve3(self._sym3(S, E), torch.stack((rhs, rhs_h)))
            coef_q, c_qs = coef_both[0], coef_both[1]
        else:
            coef_q = self._solve3(
                self._sym3(s5[None], sb["E3"][None, None]), rhs[None]
            )[0]
        ok_q = s5[:, 0] >= 20.0
        pred_qh = coef_q[:, 0:1] + coef_q[:, 1:2] * sb["u1"] + coef_q[:, 2:3] * sb["u2"]
        ymu_q = rhs[:, 0:1] / s5[:, 0].clamp_min(1.0)[:, None]
        sse = (
            _sq(torch.stack((y_sub - pred_qh, y_sub - ymu_q), dim=1))
            * m_sub[:, None, :]
        ).sum(dim=-1)  # (R, 2)
        r2_q = (1.0 - sse[:, 0] / sse[:, 1].clamp_min(1e-12)).clamp(0.0, 1.0)

        # ---- hold-out errors of the three trends over the last 32 values
        if has_hold:
            true_sc_t = y_u[:, -32:]
            obs_sc_t = obs_d[:, -32:]
            n_sc_t = obs_sc_t.sum(dim=-1).clamp_min(1.0)
            naive_sc_t = (
                ((true_sc_t - y_u[:, -33:-32]).abs() * obs_sc_t).sum(dim=-1) / n_sc_t
            ).clamp_min(1e-6)
            bsc = bs2.clamp(min=self._idx3["lo2"], max=self._idx3["hi2"])
            pred_lin = (
                as2[:, :, None] + bsc[:, :, None] * self.hg_sc[None]
            )  # (R, 2, 32)
            c12 = c_qs[:, 1:3].clamp(min=self._idx3["lo_q"], max=self._idx3["hi_q"])
            p_qs = c_qs[:, 0:1] + c12[:, 0:1] * sb["uf_s"] + c12[:, 1:2] * sb["uf_s2"]
            pred3 = torch.cat((pred_lin, p_qs[:, None, :]), dim=1)  # (R, 3, 32)
            e3 = ((pred3 - true_sc_t[:, None, :]).abs() * obs_sc_t[:, None, :]).sum(
                dim=-1
            ) / n_sc_t[:, None]
            ok3 = (
                torch.cat((oks2, (s5h[:, 0] >= 20.0)[:, None]), dim=1)
                & (n_sc_t >= 8)[:, None]
            )
            ratio3 = torch.where(
                ok3, (e3 / naive_sc_t[:, None]).clamp(0.0, 10.0), two64
            )  # (R, 3)
            pass_lin = ok2 & (r2_2 > 0.50) & (ratio3[:, :2] < 0.88)
        else:
            ratio3 = two64.expand(rows, 3)
            pass_lin = ok2 & (r2_2 > 0.50) & ((ratio3[:, :2] < 0.88) | (r2_2 > 0.75))
        pass_q = (
            ok_q
            & (r2_q > 0.88)
            & (ratio3[:, 2] < 0.68)
            & (ratio3[:, 2] < 0.92 * ratio3[:, 1])
        )

        # ---- forecast paths of the three trends (still in raw units), then one asinh chain for all of them
        bc = b2.clamp(min=self._idx3["lo2"], max=self._idx3["hi2"])
        a_all = torch.cat((a2, coef_q[:, 0:1]), dim=1)  # (R, 3)
        anc = torch.where(has_last[:, None], 0.5 * a_all, a_all)
        raw_lin = (
            last_raw[:, None, None]
            + (anc[:, :2, None] + bc[:, :, None] * self.hg2[None])
            * sc_eff[:, None, None]
        )
        cq = coef_q[:, 1:3].clamp(min=self._idx3["lo_q"], max=self._idx3["hi_q"])
        raw_q = (
            last_raw[:, None]
            + (
                anc[:, 2:3]
                + cq[:, 0:1] * sb["uf"]
                + (cq[:, 1:2] * self.curv_damp) * sb["uf2"]
            )
            * sc_eff[:, None]
        )
        raw_all = torch.cat((raw_lin, raw_q[:, None, :]), dim=1)  # (R, 3, 112)
        z_all = torch.asinh(
            ((raw_all - alw[:, None, None]) / asw[:, None, None]).clamp(-1e5, 1e5)
        ).float()
        tr_paths = z_all.view(rows, 3, leads, p).permute(0, 2, 1, 3).contiguous()
        passes = torch.cat((pass_lin, pass_q[:, None]), dim=1)  # (R, 3)
        valid_tr = passes[:, None, :].expand(rows, leads, 3)
        conf = torch.cat(
            (r2_2, r2_q[:, None], torch.log1p(ratio3)), dim=1
        ).float()  # (R, 6)
        tr_conf = torch.cat((conf, passes.any(dim=1, keepdim=True).float()), dim=1)[
            :, None, :
        ].expand(rows, leads, 7)
        return tr_paths, tr_conf, valid_tr

    def _sym3(self, S: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        """The 3x3 normal matrix of the quadratic fit from its 5 moments (S[..., 0..4]) and the ridge terms E (n, u^2, u^4)."""
        return torch.stack(
            (
                torch.stack((S[..., 0] + E[..., 0], S[..., 1], S[..., 2]), dim=-1),
                torch.stack((S[..., 1], S[..., 2] + E[..., 1], S[..., 3]), dim=-1),
                torch.stack((S[..., 2], S[..., 3], S[..., 4] + E[..., 2]), dim=-1),
            ),
            dim=-2,
        )

    def _trends_ref(self, sb, xw, ow, alw, asw, sd32):
        """Un-choked local linear (32), damped (128) and SafeQ (quadratic, 128) trends with their hold-out checks."""
        rows, steps = xw.shape
        device = xw.device
        leads, p = self.leads, self.patch
        obs_d = ow.double()
        sc_eff = torch.maximum(asw, sd32).clamp_min(1e-12)
        last_i = torch.where(ow, sb["idx_t"], torch.zeros_like(sb["idx_t"])).argmax(
            dim=-1
        )
        last_raw = xw.gather(1, last_i[:, None]).squeeze(1)
        has_last = ow.any(dim=-1)
        y_u = torch.where(
            ow, (xw - last_raw[:, None]) / sc_eff[:, None], torch.zeros_like(xw)
        )
        W_max = min(128, steps)
        y_sub, m_sub = y_u[:, -W_max:], obs_d[:, -W_max:]
        t_idx, win_masks = sb["t_idx"], sb["win_masks"]
        w2 = m_sub[:, None, :] * win_masks[None, :, :]
        n2 = w2.sum(dim=-1, keepdim=True)
        ok2 = n2.squeeze(-1) >= 8.0
        n2c = n2.clamp_min(1.0)
        t_mu = (w2 * t_idx[None, None, :]).sum(dim=-1, keepdim=True) / n2c
        y_mu = (w2 * y_sub[:, None, :]).sum(dim=-1, keepdim=True) / n2c
        dt = (t_idx[None, None, :] - t_mu) * w2
        dy = (y_sub[:, None, :] - y_mu) * w2
        vt = (dt * dt).sum(dim=-1).clamp_min(1e-12)
        cty = (dt * dy).sum(dim=-1)
        vy = (dy * dy).sum(dim=-1).clamp_min(1e-12)
        b2 = cty / vt
        a2 = y_mu.squeeze(-1) - b2 * t_mu.squeeze(-1)
        r2_2 = (_sq(cty) / (vt * vy)).clamp(0.0, 1.0)
        b32 = b2[:, 0].clamp(-2.5, 2.5)
        b128 = b2[:, 1].clamp(-2.0, 2.0)
        anc32 = torch.where(has_last, 0.5 * a2[:, 0], a2[:, 0])
        anc128 = torch.where(has_last, 0.5 * a2[:, 1], a2[:, 1])
        raw_tr32 = (
            last_raw[:, None]
            + (anc32[:, None] + b32[:, None] * self.h_grid) * sc_eff[:, None]
        )
        raw_tr128d = (
            last_raw[:, None]
            + (anc128[:, None] + b128[:, None] * self.h_damp) * sc_eff[:, None]
        )
        z_tr32 = torch.asinh(
            ((raw_tr32 - alw[:, None]) / asw[:, None]).clamp(-1e5, 1e5)
        ).float()
        z_tr128d = torch.asinh(
            ((raw_tr128d - alw[:, None]) / asw[:, None]).clamp(-1e5, 1e5)
        ).float()

        sc_ratio32 = torch.full((rows,), 2.0, device=device, dtype=torch.float64)
        sc_ratio128 = torch.full((rows,), 2.0, device=device, dtype=torch.float64)
        sc_h = 32
        if steps >= sc_h + 24:
            true_sc_t = y_u[:, -sc_h:]
            obs_sc_t = obs_d[:, -sc_h:]
            n_sc_t = obs_sc_t.sum(dim=-1).clamp_min(1.0)
            naive_sc_t = (
                ((true_sc_t - y_u[:, -sc_h - 1 : -sc_h]).abs() * obs_sc_t).sum(dim=-1)
                / n_sc_t
            ).clamp_min(1e-6)
            W_sc = min(128, steps - sc_h)
            ys, ms = y_u[:, -sc_h - W_sc : -sc_h], obs_d[:, -sc_h - W_sc : -sc_h]
            ts, wm_s = sb["ts"], sb["wm_s"]
            ws2 = ms[:, None, :] * wm_s[None, :, :]
            ns2 = ws2.sum(dim=-1, keepdim=True)
            oks2 = ns2.squeeze(-1) >= 8.0
            ns2c = ns2.clamp_min(1.0)
            tmu_s = (ws2 * ts[None, None, :]).sum(dim=-1, keepdim=True) / ns2c
            ymu_s = (ws2 * ys[:, None, :]).sum(dim=-1, keepdim=True) / ns2c
            dts = (ts[None, None, :] - tmu_s) * ws2
            dys = (ys[:, None, :] - ymu_s) * ws2
            bs2 = (dts * dys).sum(dim=-1) / (dts * dts).sum(dim=-1).clamp_min(1e-12)
            as2 = ymu_s.squeeze(-1) - bs2 * tmu_s.squeeze(-1)
            e_s0 = (
                (
                    as2[:, 0:1] + bs2[:, 0:1].clamp(-2.5, 2.5) * self.hg_sc - true_sc_t
                ).abs()
                * obs_sc_t
            ).sum(dim=-1) / n_sc_t
            e_s1 = (
                (
                    as2[:, 1:2] + bs2[:, 1:2].clamp(-2.0, 2.0) * self.hg_sc - true_sc_t
                ).abs()
                * obs_sc_t
            ).sum(dim=-1) / n_sc_t
            sc_ratio32 = torch.where(
                oks2[:, 0] & (n_sc_t >= 8),
                (e_s0 / naive_sc_t).clamp(0.0, 10.0),
                sc_ratio32,
            )
            sc_ratio128 = torch.where(
                oks2[:, 1] & (n_sc_t >= 8),
                (e_s1 / naive_sc_t).clamp(0.0, 10.0),
                sc_ratio128,
            )

        pass32 = (
            ok2[:, 0]
            & (r2_2[:, 0] > 0.50)
            & ((sc_ratio32 < 0.88) | ((steps < 56) & (r2_2[:, 0] > 0.75)))
        )
        pass128 = (
            ok2[:, 1]
            & (r2_2[:, 1] > 0.50)
            & ((sc_ratio128 < 0.88) | ((steps < 56) & (r2_2[:, 1] > 0.75)))
        )

        u1 = (t_idx / max(float(W_max), 1.0))[None, :]
        u2 = u1 * u1
        s0 = m_sub.sum(dim=-1)
        ok_q = s0 >= 20.0
        s1, s2 = (m_sub * u1).sum(dim=-1), (m_sub * u2).sum(dim=-1)
        s3, s4 = (m_sub * u2 * u1).sum(dim=-1), (m_sub * u2 * u2).sum(dim=-1)
        rs = float(W_max) / 64.0
        A_q = torch.stack(
            (
                torch.stack((s0 + 1e-6 * rs, s1, s2), dim=-1),
                torch.stack((s1, s2 + 1e-3 * rs, s3), dim=-1),
                torch.stack((s2, s3, s4 + 0.08 * rs), dim=-1),
            ),
            dim=-2,
        )
        wy = m_sub * y_sub
        coef_q = _solve_3x3_sym(
            A_q,
            torch.stack(
                (wy.sum(dim=-1), (wy * u1).sum(dim=-1), (wy * u2).sum(dim=-1)), dim=-1
            ),
        )
        pred_qh = coef_q[:, 0:1] + coef_q[:, 1:2] * u1 + coef_q[:, 2:3] * u2
        ymu_q = wy.sum(dim=-1, keepdim=True) / s0.clamp_min(1.0)[:, None]
        r2_q = (
            1.0
            - (_sq((y_sub - pred_qh)) * m_sub).sum(dim=-1)
            / (_sq((y_sub - ymu_q)) * m_sub).sum(dim=-1).clamp_min(1e-12)
        ).clamp(0.0, 1.0)
        uf = self.h_grid / max(float(W_max), 1.0)
        anc_q = torch.where(has_last, 0.5 * coef_q[:, 0], coef_q[:, 0])
        raw_q = (
            last_raw[:, None]
            + (
                anc_q[:, None]
                + coef_q[:, 1:2].clamp(-25.0, 25.0) * uf
                + (coef_q[:, 2:3].clamp(-12.0, 12.0) * self.curv_damp) * (uf * uf)
            )
            * sc_eff[:, None]
        )
        z_quad = torch.asinh(
            ((raw_q - alw[:, None]) / asw[:, None]).clamp(-1e5, 1e5)
        ).float()

        sc_ratio_q = torch.full((rows,), 2.0, device=device, dtype=torch.float64)
        if steps >= sc_h + 24:
            us = (ts / max(float(W_sc), 1.0))[None, :]
            us2 = us * us
            q0 = ms.sum(dim=-1)
            ok_qs = q0 >= 20.0
            q1, q2 = (ms * us).sum(dim=-1), (ms * us2).sum(dim=-1)
            q3, q4 = (ms * us2 * us).sum(dim=-1), (ms * us2 * us2).sum(dim=-1)
            rs_q = float(W_sc) / 64.0
            A_qs = torch.stack(
                (
                    torch.stack((q0 + 1e-6 * rs_q, q1, q2), dim=-1),
                    torch.stack((q1, q2 + 1e-3 * rs_q, q3), dim=-1),
                    torch.stack((q2, q3, q4 + 0.08 * rs_q), dim=-1),
                ),
                dim=-2,
            )
            wys = ms * ys
            c_qs = _solve_3x3_sym(
                A_qs,
                torch.stack(
                    (wys.sum(dim=-1), (wys * us).sum(dim=-1), (wys * us2).sum(dim=-1)),
                    dim=-1,
                ),
            )
            uf_s = self.hg_sc / max(float(W_sc), 1.0)
            p_qs = (
                c_qs[:, 0:1]
                + c_qs[:, 1:2].clamp(-25.0, 25.0) * uf_s
                + c_qs[:, 2:3].clamp(-12.0, 12.0) * (uf_s * uf_s)
            )
            e_qs = ((p_qs - true_sc_t).abs() * obs_sc_t).sum(dim=-1) / n_sc_t
            sc_ratio_q = torch.where(
                ok_qs & (n_sc_t >= 8), (e_qs / naive_sc_t).clamp(0.0, 10.0), sc_ratio_q
            )

        pass_q = (
            ok_q
            & (r2_q > 0.88)
            & (sc_ratio_q < 0.68)
            & (sc_ratio_q < 0.92 * sc_ratio128)
        )
        valid_tr = torch.stack((pass32, pass128, pass_q), dim=1)[:, None, :].expand(
            rows, leads, 3
        )
        tr_paths = (
            torch.stack((z_tr32, z_tr128d, z_quad), dim=1)
            .view(rows, 3, leads, p)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        tr_conf = torch.stack(
            (
                r2_2[:, 0].float(), r2_2[:, 1].float(), r2_q.float(),
                torch.log1p(sc_ratio32).float(), torch.log1p(sc_ratio128).float(), torch.log1p(sc_ratio_q).float(),
                (pass32 | pass128 | pass_q).float(),
            ),
            dim=-1,
        )[:, None, :].expand(rows, leads, 7)  # fmt: skip
        return tr_paths, tr_conf, valid_tr

    def _extract_features(self, *args, **kwargs):
        """All the features at once (the generator below run to its end)."""
        gen = self._features_iter(*args, **kwargs)
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value

    def _features_iter(
        self,
        x_ctx,
        obs_ctx,
        anchor_loc,
        anchor_scale,
        var_mask,
        target_only: bool,
        pre=None,
    ):
        """The features of the copy/trend head as a generator that yields between its sections. They depend on the history
        only, not on the transformer: the model advances this generator between its layers, so that the launches of this
        CPU-heavy, GPU-light work fill the time the GPU needs for the matrix products of the layers."""
        b, v, steps = x_ctx.shape
        device = x_ctx.device
        p, leads = self.patch, self.leads
        v_work = 1 if target_only else v
        rows = b * v_work
        S = steps + 1
        sb = self._get_step_bufs(steps, device)

        if (
            pre is not None
        ):  # the patch-feature stage already computed these, with the same operations
            z_bv = pre.val_causal.view(b, v, steps)
            obs_f_bv = pre.obs_f.view(b, v, steps)
        else:
            z_bv = torch.where(
                obs_ctx,
                torch.asinh(
                    (
                        (x_ctx - anchor_loc[..., None])
                        / anchor_scale.clamp_min(1e-12)[..., None]
                    ).clamp(-1e5, 1e5)
                ),
                torch.zeros_like(x_ctx),
            ).float()
            obs_f_bv = obs_ctx.float()

        xw = x_ctx[:, :v_work].reshape(rows, steps)
        ow = obs_ctx[:, :v_work].reshape(rows, steps)
        alw = anchor_loc[:, :v_work].reshape(rows)
        asw = anchor_scale[:, :v_work].reshape(rows).clamp_min(1e-12)

        not_calm_plateau, calm_feats, sd32 = self._calm(xw, ow, asw)
        yield

        if v > 1:
            w_pair = self._coupling(z_bv, obs_f_bv, var_mask)
            yield
            rel_all, ext_all, lvl_all, us_all, f_all, mask_all, km_all, ft_all = (
                self._pattern_distances(
                    sb, z_bv.reshape(b * v, steps), obs_f_bv.reshape(b * v, steps)
                )
            )
            yield
            rel_bv = rel_all.view(b, v, S)
            ext_bv = ext_all.view(b, v, S)
            us_bv = us_all.view(b, v, S)
            if target_only:
                rel_u, ext_u, lvl_u, us_u = (
                    rel_bv[:, 0],
                    ext_bv[:, 0],
                    lvl_all.view(b, v, S)[:, 0],
                    us_bv[:, 0],
                )
                f_u, mask_u = (
                    f_all.view(b, v, S, -1)[:, 0],
                    mask_all.view(b, v, S, -1)[:, 0],
                )
                km_u, ft_u = (
                    km_all.view(b, v, -1, S)[:, 0],
                    ft_all.view(b, v, -1, S)[:, 0],
                )
                w_p = w_pair[:, :1, :]
            else:
                rel_u, ext_u, lvl_u, us_u = rel_all, ext_all, lvl_all, us_all
                f_u, mask_u, km_u, ft_u = f_all, mask_all, km_all, ft_all
                w_p = w_pair
            valid_c = w_p[:, :, :, None] * us_bv[:, None, :, :].float()
            cov_wsum = valid_c.sum(dim=2).reshape(rows, S)
            cov_rel = (valid_c * rel_bv[:, None, :, :]).sum(dim=2).reshape(rows, S)
            cov_ext = (valid_c * ext_bv[:, None, :, :]).sum(dim=2).reshape(rows, S)
            rel_mv = (rel_u + cov_rel) / (1.0 + cov_wsum)
            ext_mv = (ext_u + cov_ext) / (1.0 + cov_wsum)
            has_mv = (w_p.sum(dim=-1) > 0.03).reshape(rows)
        else:
            rel_u, ext_u, lvl_u, us_u, f_u, mask_u, km_u, ft_u = (
                self._pattern_distances(
                    sb, z_bv.reshape(rows, steps), obs_f_bv.reshape(rows, steps)
                )
            )
            has_mv = torch.zeros(rows, dtype=torch.bool, device=device)

        z_work = z_bv[:, :v_work].reshape(rows, steps)
        of_work = obs_f_bv[:, :v_work].reshape(rows, steps)
        ahead = _rpad(z_work, leads * p).unfold(1, leads * p, 1)
        ahead_obs = _rpad(of_work, leads * p).unfold(1, leads * p, 1)
        ahead_p = ahead.view(rows, S, leads, p)
        complete = (ahead_obs.view(rows, S, leads, p).sum(dim=-1) == p).permute(0, 2, 1)
        ok = us_u[:, None, :] & complete & sb["lead_end"][None, :, :]
        moved = ahead_p - lvl_u[:, :, None, None]
        rc = SimpleNamespace(
            rows=rows, S=S, lvl_u=lvl_u, back=sb["back"], ok=ok, valid=ok.any(dim=-1), not_ok=~ok,
            moved=moved, moved_sq=_sq(moved),
        )  # fmt: skip

        rel_out, abs_out, spr_out, conf_out, valid_u_raw, mean_sc_u = self._readout(
            rc, rel_u, ext_u, self.sharp_t, self.level_weights
        )
        yield
        self_check, sc_pass_analog = self._self_check(
            sb, rc, mean_sc_u, z_work, ahead, f_u, mask_u, km_u, ft_u
        )
        yield
        analog_gate = (not_calm_plateau & sc_pass_analog)[:, None]
        valid_u = valid_u_raw & analog_gate

        if v > 1:
            rel_mv_o, _, spr_mv_o, conf_mv_o, valid_mv_raw, _ = self._readout(
                rc, rel_mv, ext_mv, self.mv_sharp_t, self.mv_level_weights
            )
            valid_mv = valid_mv_raw & has_mv[:, None] & analog_gate
            yield
        else:
            rel_mv_o = torch.zeros(rows, leads, self.n_mv, p, device=device)
            spr_mv_o = torch.zeros(rows, leads, self.n_mv, p, device=device)
            conf_mv_o = torch.zeros(rows, leads, self.n_mv, 4, device=device)
            valid_mv = torch.zeros(rows, leads, dtype=torch.bool, device=device)

        tr_paths, tr_conf, valid_tr = self._trends(sb, xw, ow, alw, asw, sd32, pre)
        return (
            rel_out, abs_out[:, :, -1:, :], spr_out, conf_out, valid_u, rel_mv_o, spr_mv_o, conf_mv_o, valid_mv,
            tr_paths, tr_conf, valid_tr, self_check, calm_feats,
        )  # fmt: skip

    @torch.no_grad()
    def forward(
        self,
        h_origin,
        base_z_q,
        x_ctx,
        obs_ctx,
        anchor_loc,
        anchor_scale,
        var_mask,
        pre=None,
    ):
        """Fused 41-quantile forecast of the target variate, (b, 1, horizon, 41)."""
        target_only = x_ctx.shape[1] > 1
        feats = self._extract_features(
            x_ctx, obs_ctx, anchor_loc, anchor_scale, var_mask, target_only, pre
        )
        return self.fuse(h_origin, base_z_q, feats)

    @torch.no_grad()
    def fuse(self, h_origin, base_z_q, feats):
        """The part of the head that needs the transformer's output: mix the candidates into the base forecast."""
        b, v = base_z_q.shape[:2]
        device = h_origin.device
        p, leads = self.patch, self.leads
        target_only = v > 1
        v_work = 1 if target_only else v
        rows = b * v_work
        (
            rel_out, abs_last, spr_out, conf_out, valid_u, rel_mv_o, spr_mv_o, conf_mv_o, valid_mv, tr_paths,
            tr_conf, valid_tr, self_check, calm_feats,
        ) = feats  # fmt: skip

        base_z_w = base_z_q[:, :v_work].reshape(rows, leads, p, self.n_q).float()
        med = base_z_w[..., self.median_idx]
        med_k = med[:, :, None, :]
        cand_valid = torch.cat(
            (
                torch.ones(rows, leads, 1, device=device, dtype=torch.bool),
                valid_u[:, :, None].expand(rows, leads, self.n_u_rel + self.n_u_abs),
                valid_mv[:, :, None].expand(rows, leads, self.n_mv),
                valid_tr,
            ),
            dim=2,
        )[..., None]
        vf = (
            cand_valid[:, :, 1:].float()
        )  # (rows, leads, 9, 1): the validity of the nine pattern / trend candidates
        vu, vmv = vf[:, :, 0:1], vf[:, :, 4:5]
        d_all = (
            (torch.cat((rel_out, abs_last, rel_mv_o, tr_paths), dim=2) - med_k) * vf
        ).clamp(-8.0, 8.0)  # (rows, leads, 9, p)
        d_rel_u, d_abs_u, d_rel_mv, d_tr = (
            d_all[:, :, 0:3],
            d_all[:, :, 3:4],
            d_all[:, :, 4:6],
            d_all[:, :, 6:9],
        )

        state = self.state_proj(h_origin[:, :v_work].reshape(rows, -1).float())[
            :, None, :
        ].expand(rows, leads, 48)
        lead_e = self.lead_emb.weight.float()[None].expand(rows, leads, 12)
        sc_e = self_check[:, None, :].expand(rows, leads, 2)
        cf_e = calm_feats[:, None, :].expand(rows, leads, 3)
        feats = torch.cat(
            (
                state, lead_e, med.clamp(-10.0, 10.0), d_rel_u.flatten(2), d_abs_u.flatten(2),
                (spr_out * vu).flatten(2), conf_out.flatten(2), d_rel_mv.flatten(2), (spr_mv_o * vmv).flatten(2),
                conf_mv_o.flatten(2), d_tr.flatten(2), tr_conf, sc_e, cf_e,
            ),
            dim=-1,
        )  # fmt: skip
        hid = self.mlp(feats)
        logits = self.mix_logits(hid).view(rows, leads, self.n_cands, p)
        logits = logits.masked_fill(~cand_valid, -1e9)
        w_mix = torch.softmax(logits, dim=2)
        o1 = 1
        o2 = o1 + self.n_u_rel
        o3 = o2 + self.n_u_abs
        o4 = o3 + self.n_mv
        o5 = o4 + self.n_tr
        wd = w_mix[:, :, o1:o5, :] * d_all
        move = (
            wd[:, :, 0 : o2 - o1].sum(dim=2)
            + wd[:, :, o2 - o1 : o3 - o1].sum(dim=2)
            + wd[:, :, o3 - o1 : o4 - o1].sum(dim=2)
            + wd[:, :, o4 - o1 :].sum(dim=2)
        )
        any_active = (valid_u | valid_mv | valid_tr.any(dim=-1)).float()[:, :, None]
        g_nar = torch.sigmoid(self.narrow_gate(hid)).view(rows, leads, p)
        narrow = (any_active * g_nar)[..., None] * 0.80
        return (
            base_z_w + move[..., None] - narrow * (base_z_w - med[..., None])
        ).reshape(b, v_work, self.horizon, self.n_q)


# ------------------------------------------------------------------------------------------------------------------
# the model
# ------------------------------------------------------------------------------------------------------------------
class BasinTinyV2(nn.Module):
    INTERLEAVE_FROM = 3  # the layer after which the head's feature sections start to be issued (one per layer)
    FUNCTIONAL_OPS = False  # RoPE and the phase without in-place writes (the Triton version records them)
    PRECOMPUTE_ALPHA_VFIRST = True  # alpha * v_first of all layers in one product (the Triton version does it inside its kernel)

    def __init__(self, cfg: BasinTinyV2Config = BasinTinyV2Config()):
        super().__init__()
        cfg.check_supported()
        self.cfg = cfg
        self.core = Core(cfg)
        self.surgical_copy = CopyTrend(
            cfg.d_model,
            cfg.horizon,
            len(cfg.dense_quantiles),
            cfg.dense_quantiles.index(0.5),
        )
        head_dim = cfg.d_model // cfg.num_heads
        rope_dim = int(head_dim * cfg.rope_partial_factor)
        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim)
        )
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)
        phase_speeds = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("phase_speeds", phase_speeds, persistent=False)
        self._tables_cache = _Cache(48)
        self._static_cache = _Cache(24)
        self._const_cache: dict = {}
        self._bias_bufs = _Cache(24)
        self._prepared = False

    # --------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def prepare(self, device: torch.device):
        """Per-layer constants derived from the weights, built once on the device with the research code's operations."""
        cfg = self.cfg
        self.layers = []
        for blk in self.core.blocks:
            ta = blk.time_attn
            lay = SimpleNamespace(
                blk=blk,
                ta=ta,
                wqk=torch.stack((ta.q_norm.weight, ta.k_norm.weight))[
                    None, None, :, None, :
                ].contiguous(),
                alpha=None,
                oma=None,
                ga=None,
            )
            if ta.v_res_logit is not None:
                alpha = torch.sigmoid(ta.v_res_logit)
                lay.alpha = alpha
                lay.oma = 1.0 - alpha
            if blk.group_attn is not None:
                ga = blk.group_attn
                lay.ga = ga
                lay.g_wqk = torch.stack((ga.q_norm.weight, ga.k_norm.weight))[
                    None, None, None, :, None, :
                ].contiguous()
                lay.sb_enc = F.softplus(ga.self_bias.float()) + float(
                    cfg.self_bias_floor
                )
                lay.sb_dec = ga.dec_self_bias.float()
            self.layers.append(lay)
        self.alpha_all = torch.stack(
            [lay.alpha for lay in self.layers[1:]]
        )  # (L - 1, 1, H, 1, 1)
        dev = device
        self.zero64 = torch.zeros((), dtype=torch.float64, device=dev)
        self.one64 = torch.ones((), dtype=torch.float64, device=dev)
        self.zero32 = torch.zeros((), dtype=torch.float32, device=dev)
        self.one32 = torch.ones((), dtype=torch.float32, device=dev)
        self.ninf32 = torch.full((), float("-inf"), dtype=torch.float32, device=dev)
        self.sign2 = torch.tensor([-1.0, 1.0], device=dev).view(2, 1, 1, 1, 1, 1)
        self.fill2 = torch.tensor([-0.0, 0.0], device=dev).view(2, 1, 1, 1, 1, 1)
        self.zero_i = torch.zeros((), dtype=torch.long, device=dev)
        self.surgical_copy.prepare(device)
        self._cpu = device.type != "cuda"
        self.eval_q_idx = torch.arange(4, 37, 4, device=device)
        self._prepared = True

    # --------------------------------------------------------------------------------------------------------------
    def _tables(self, n_enc: int, device: torch.device) -> SimpleNamespace:
        """Everything that depends only on the number of context patches (research: `_get_origin_tables`)."""
        key = (n_enc, device)
        t = self._tables_cache.get(key)
        if t is not None:
            return t
        cfg = self.cfg
        hp = cfg.output_patches
        n_dec = hp
        s = n_enc + n_dec
        with torch.inference_mode(False), torch.no_grad():
            struct = torch.zeros(s, s, dtype=torch.bool, device=device)
            struct[:n_enc, :n_enc] = True
            struct[n_enc:s, :n_enc] = True
            struct[n_enc:s, n_enc:s] = True
            dec_origin_idx = torch.full(
                (hp,), n_enc - 1, device=device, dtype=torch.long
            )
            ori_idx = torch.tensor([n_enc - 1], dtype=torch.long, device=device)
            diag = torch.eye(s, dtype=torch.bool, device=device)[None, None, :, :]
            pos = torch.cat(
                [torch.arange(n_enc, device=device, dtype=torch.float32)]
                + [torch.arange(n_enc, n_enc + hp, device=device, dtype=torch.float32)],
                dim=0,
            )
            freqs = pos[:, None] * self.rope_inv_freq[None, :]
            emb = torch.cat((freqs, freqs), dim=-1)
            rope_cos = emb.cos()[None, None].contiguous()
            rope_sin = emb.sin()[None, None].contiguous()
            half = rope_cos.shape[-1] // 2
            # rotate_half(x) * sin = cat(x2, x1) * cat(-sin1, sin2) exactly: negation is exact and (-a) * b == a * (-b)
            sin_signed = torch.cat(
                (-rope_sin[..., :half], rope_sin[..., half:]), dim=-1
            )
            clock = (
                torch.arange(n_enc, device=device, dtype=torch.float32)[:, None]
                * self.phase_speeds[None, :]
            )
            clock_cos = clock.cos().contiguous()
            clock_sin = clock.sin().contiguous()
            t = SimpleNamespace(
                n_enc=n_enc, s=s, hp=hp,
                ori_idx=ori_idx, struct=struct, diag=diag, dec_origin_idx=dec_origin_idx,
                rope_cos=rope_cos.view(1, s, 1, 1, rope_cos.shape[-1]),
                rope_sin_signed=sin_signed.view(1, s, 1, 1, sin_signed.shape[-1]),
                clock_stack=torch.stack((clock_cos, clock_sin)).contiguous(),  # (2, N, 32)
                is_dec=(torch.arange(s, device=device) >= n_enc),
                pad=(-s) % 8,
                swap_idx=torch.cat((torch.arange(half, 2 * half, device=device), torch.arange(0, half, device=device))),
                cos7=torch.cat((rope_cos.view(1, s, 1, 1, 1, 2, half), torch.ones(1, s, 1, 1, 1, 2, half, device=device)), dim=4),
                sin7=torch.cat((sin_signed.view(1, s, 1, 1, 1, 2, half), torch.zeros(1, s, 1, 1, 1, 2, half, device=device)), dim=4),
                part0=torch.tensor([True, False], device=device).view(1, 1, 1, 1, 2, 1, 1),
            )  # fmt: skip
        self._tables_cache[key] = t
        return t

    def _bias_buf(
        self, rows: int, T: SimpleNamespace, device: torch.device
    ) -> torch.Tensor:
        """A reusable (rows, 1, s, s_pad) float32 attention bias, the key dimension padded to 16 bytes as SDPA wants it.
        The columns of the decoder queries do not depend on the data and are written once; the encoder columns are
        rewritten for every request."""
        s, n_enc = T.s, T.n_enc
        key = (rows, s, device)
        buf = self._bias_bufs.get(key)
        if buf is None:
            buf = torch.zeros(
                rows, 1, s, s + (-s) % 8, dtype=torch.float32, device=device
            )
            dec_cols = T.struct[:, n_enc:] | T.diag[0, 0][:, n_enc:]
            buf[..., n_enc:s] = torch.where(dec_cols, self.zero32, self.ninf32)
            self._bias_bufs[key] = buf
        return buf

    def _static(
        self, b: int, v: int, n_enc: int, vm: torch.Tensor, vm_key: bytes, device
    ) -> SimpleNamespace:
        """What depends on the shapes and the variate mask: role embeddings, decoder query base, group attention biases."""
        key = (b, v, n_enc, vm_key, device)
        st = self._static_cache.get(key)
        if st is not None:
            return st
        cfg = self.cfg
        core = self.core
        hp = cfg.output_patches
        s = n_enc + hp
        H = cfg.num_heads
        with torch.inference_mode(False), torch.no_grad():
            roles = torch.zeros(b, v, dtype=torch.long, device=device)
            if v > 1:
                roles[:, 1:] = 1
            role_emb = core.role_embed(roles)  # (b, v, d)
            fq_role = (
                core.future_queries[:hp][None, None, None, :, :]
                + role_emb[:, :, None, None, :]
            )
            st = SimpleNamespace(role_emb=role_emb, fq_role=fq_role, gbias=None)
            if v > 1:
                eye = torch.eye(v, dtype=torch.bool, device=device)
                vm_enc = vm[:, None, None, :].expand(b, n_enc, v, v) | eye[None, None]
                vm_dec = (
                    vm[:, None, None, :].expand(b, s - n_enc, v, v) | eye[None, None]
                )
                vmask_grp = torch.cat((vm_enc, vm_dec), dim=1).reshape(b * s, 1, v, v)
                n_other = (vm.float().sum(dim=-1) - 1.0).clamp_min(1.0)
                log_v = (
                    (float(cfg.logv_bias_scale) * torch.log(n_other))[
                        :, None, None, None, None
                    ]
                    .expand(b, s, 1, 1, 1)
                    .reshape(b * s, 1, 1, 1)
                )
                eye_f = torch.eye(v, dtype=torch.float32, device=device)[None, None]
                base_bias = torch.zeros(
                    (b * s, 1, v, v), dtype=torch.float32, device=device
                ).masked_fill(~vmask_grp, -1e4)
                is_dec = torch.arange(s, device=device) >= n_enc
                v_pad = (
                    (-v) % 8
                )  # SDPA pads a bias whose row stride is not a multiple of 8 elements, on every call
                gb = []
                for lay in self.layers:
                    if lay.ga is None:
                        gb.append(None)
                        continue
                    sb_enc = lay.sb_enc.view(1, 1, H, 1, 1)
                    sb_dec = lay.sb_dec.view(1, 1, H, 1, 1)
                    sb_pos = (
                        torch.where(is_dec.view(1, s, 1, 1, 1), sb_dec, sb_enc)
                        .expand(b, s, H, 1, 1)
                        .reshape(b * s, H, 1, 1)
                    )
                    sb_eff = sb_pos + log_v
                    attn_m = base_bias + eye_f * sb_eff  # (b*s, H, v, v)
                    buf = torch.zeros(
                        b * s, H, v, v + v_pad, dtype=torch.float32, device=device
                    )
                    buf[..., :v] = attn_m
                    gb.append(buf[..., :v])
                st.gbias = gb
        self._static_cache[key] = st
        return st

    # --------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _patch_features(self, context: torch.Tensor):
        """Research: `_compute_causal_patch_features` (float64 statistics and the patch features)."""
        cfg = self.cfg
        p = cfg.patch_size
        b, v, l_raw = context.shape
        max_len = cfg.max_context_patches * p
        if l_raw > max_len:
            context = context[..., -max_len:]
            l_raw = max_len
        pad_left = (-l_raw) % p
        x64 = context.double()
        if pad_left > 0:
            x64 = _lpad(x64, pad_left, nan=True)
        l_pad = x64.shape[-1]
        n_enc = l_pad // p

        obs = torch.isfinite(x64)
        xd = torch.where(obs, x64, self.zero64)
        obs_d = obs.double()

        cum_w = obs_d.cumsum(dim=-1)
        den = cum_w.clamp_min(1.0)
        means = (xd * obs_d).cumsum(dim=-1) / den
        shifted = _lpad(means[..., :-1], 1)
        m2 = ((xd - shifted) * (xd - means) * obs_d).cumsum(dim=-1)
        raw_scales = (m2 / (den - 1.0).clamp_min(1.0)).clamp_min(0.0).sqrt()

        p_loc_c = means.view(b, v, n_enc, p)[..., -1]
        p_raw_std = raw_scales.view(b, v, n_enc, p)[..., -1]
        p_cum_obs = cum_w.view(b, v, n_enc, p)[..., -1]

        both = obs[..., 1:] & obs[..., :-1]
        diffs_full = _lpad(
            torch.where(both, xd[..., 1:] - xd[..., :-1], self.zero64), 1
        )
        both_full = _lpad(both, 1)
        both_d = both_full.double()
        p_raw_mase = (
            (diffs_full.abs() * both_d).cumsum(dim=-1)
            / both_d.cumsum(dim=-1).clamp_min(1.0)
        ).view(b, v, n_enc, p)[..., -1]

        p_scale_c = torch.where(p_raw_std > 1e-12, p_raw_std, self.one64)
        p_mase_c = torch.where(p_raw_mase > 1e-12, p_raw_mase, p_scale_c)
        # bidirectional global frame: every patch is normalised with the statistics of the whole history
        p_loc = p_loc_c[..., -1:].expand_as(p_loc_c)
        p_scale = p_scale_c[..., -1:].expand_as(p_scale_c)
        p_mase = p_mase_c[..., -1:].expand_as(p_mase_c)

        idx = torch.arange(l_pad, device=context.device).view(1, 1, l_pad)
        last_seen_idx = torch.where(obs, idx, self.zero_i).cummax(dim=-1).values
        p_last_val = torch.where(
            cum_w > 0, xd.gather(-1, last_seen_idx), self.zero64
        ).view(b, v, n_enc, p)[..., -1]

        xp = xd.view(b, v, n_enc, p)
        op = obs_d.view(b, v, n_enc, p)
        np_obs = op.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_local_mean = (xp * op).sum(dim=-1, keepdim=True) / np_obs
        p_local_std = (
            ((_sq((xp - p_local_mean)) * op).sum(dim=-1, keepdim=True) / np_obs)
            .clamp_min(0.0)
            .sqrt()
        )
        p_local_sc = torch.maximum(p_local_std.squeeze(-1), p_mase).clamp_min(1e-12)

        obs_p = obs.view(b, v, n_enc, p)
        both_p = both_full.view(b, v, n_enc, p)
        df_p = diffs_full.view(b, v, n_enc, p)
        # val_causal, diff_causal and val_local are the same chain (divide, clamp, asinh, select) on three numerators
        num = torch.stack(
            (xp - p_loc[..., None], df_p, xp - p_local_mean), dim=2
        )  # (b, v, 3, N, p)
        den = torch.stack(
            (p_scale[..., None], p_scale[..., None], p_local_sc[..., None]), dim=2
        )  # (b, v, 3, N, 1)
        cond = torch.stack((obs_p, both_p, obs_p), dim=2)
        z3 = torch.where(
            cond, torch.asinh((num / den).clamp(-1e5, 1e5)), self.zero64
        ).float()
        obs_f = obs_p.float()

        ps = p_scale_c + 1e-12
        prev_ps = torch.cat((ps[..., :1], ps[..., :-1]), dim=-1)  # = prev_scale + 1e-12
        prev_loc = torch.cat((p_loc_c[..., :1], p_loc_c[..., :-1]), dim=-1)
        frame_stats = torch.stack(
            (
                torch.log(ps / prev_ps).clamp(-5.0, 5.0) / 3.0,
                torch.asinh(((p_loc_c - prev_loc) / ps).clamp(-1e4, 1e4)) / 3.0,
                torch.log(ps / (p_mase_c + 1e-12)).clamp(-6.0, 6.0) / 4.0,
                torch.log((p_local_std.squeeze(-1) + 1e-12) / ps).clamp(-6.0, 6.0)
                / 4.0,
                torch.log1p(p_cum_obs) / 8.0,
            ),
            dim=-1,
        ).float()
        ctx_valid = obs_p.any(dim=-1)
        return SimpleNamespace(
            n_enc=n_enc, z3=z3, val_causal=z3[:, :, 0], diff_causal=z3[:, :, 1], val_local=z3[:, :, 2], obs_f=obs_f,
            frame_stats=frame_stats, ctx_valid=ctx_valid, p_loc_c=p_loc_c, p_scale_c=p_scale_c, p_mase_c=p_mase_c,
            p_last_val=p_last_val, xd=xd, obs=obs, diffs_full=diffs_full, both_full=both_full,
        )  # fmt: skip

    @torch.no_grad()
    def _boundary_inputs(
        self, f: SimpleNamespace, anc_last, anc_scale, anc_mase, k_win: int = 32
    ):
        """Research: `_extract_local_boundary_inputs` for the single full-context origin."""
        xd, obs, diffs_full, both_full = f.xd, f.obs, f.diffs_full, f.both_full
        l_pad = xd.shape[-1]
        if l_pad >= k_win:
            xw = xd[..., -k_win:][:, :, None, :]
            ow = obs[..., -k_win:][:, :, None, :]
            dw = diffs_full[..., -k_win:][:, :, None, :]
            bw = both_full[..., -k_win:][:, :, None, :]
        else:
            xw = _lpad(xd, k_win)[..., l_pad : l_pad + k_win][:, :, None, :]
            ow = _lpad(obs, k_win)[..., l_pad : l_pad + k_win][:, :, None, :]
            dw = _lpad(diffs_full, k_win)[..., l_pad : l_pad + k_win][:, :, None, :]
            bw = _lpad(both_full, k_win)[..., l_pad : l_pad + k_win][:, :, None, :]
        n_both = bw.double().sum(dim=-1)
        loc_mae = (dw.abs() * bw.double()).sum(dim=-1) / n_both.clamp_min(1.0)
        s_loc_raw = torch.where((n_both >= 2.0) & (loc_mae > 1e-12), loc_mae, anc_mase)
        sc_safe = anc_scale.clamp_min(1e-12)
        s_loc = torch.clamp(s_loc_raw, min=1e-6 * sc_safe, max=sc_safe)
        ratio_loc = (s_loc / sc_safe).clamp(1e-6, 1.0).float()
        sl_e = s_loc[..., None, None]  # (b, v, 1, 1, 1)
        num = torch.stack((xw - anc_last[..., None], dw), dim=-2)  # (b, v, 1, 2, K)
        ch01 = torch.where(
            torch.stack((ow, bw), dim=-2),
            torch.asinh((num / sl_e).clamp(-1e4, 1e4)),
            self.zero64,
        ).float()
        return torch.cat(
            (ch01, ow.float()[..., None, :]), dim=-2
        ), ratio_loc  # (b, v, 1, 3, K), (b, v, 1)

    # --------------------------------------------------------------------------------------------------------------
    def _time_attention(self, lay, x, v_first, T, bias, qscale, alpha_vfirst=None):
        """x: (b, v, s, d) -> (x_new, v_first). Research: FastPartialRoPETimeAttention."""
        cfg = self.cfg
        b, v, s, d = x.shape
        r = b * v
        H, hd = cfg.num_heads, d // cfg.num_heads
        ta = lay.ta
        x2 = x.view(r, s, d)
        h = F.rms_norm(x2, (d,), ta.norm.weight, cfg.norm_eps)
        qkv = F.linear(h, ta.qkv.weight).view(r, s, 3, H, hd)
        # q and k in one pass: (r, s, 2, H, hd). rms_norm copies a strided input to contiguous memory first; normalising
        # all three parts of the projection (v too: a third more rows) takes that copy away, every row is independent
        qn = F.rms_norm(qkv, (hd,), None, cfg.norm_eps)[:, :, 0:2]
        val = qkv[:, :, 2].transpose(1, 2)  # (r, H, s, hd)
        if v_first is None:
            v_first = val
        elif lay.alpha is not None:
            val = lay.oma * val + (
                lay.alpha * v_first if alpha_vfirst is None else alpha_vfirst
            )
        # partial RoPE on the first half of the head dimension, both q and k at once
        # (torch.cat of strided 5-D slices is one copy kernel per input; index_select and a write into the output slice are one)
        half = T.rope_cos.shape[-1]
        if self.FUNCTIONAL_OPS:
            # the same arithmetic as one expression over equal shapes (what a tape fuses best): a head is read as
            # (part, pair, half / 2), the rotation acts on part 0 (the first `half` values) and part 1 passes through
            q7 = qn.view(r, s, 2, H, 2, 2, half // 2)
            w7 = lay.wqk.view(1, 1, 2, 1, 2, 2, half // 2)
            a7 = q7 * w7
            rot7 = a7 * T.cos7 + (q7.flip(-2) * w7.flip(-2)) * T.sin7
            qk = (
                torch.where(T.part0, rot7, a7) * qscale.view(r, 1, 2, 1, 1, 1, 1)
            ).view(r, s, 2, H, hd)
        else:
            qk = qn * lay.wqk
            xr = qk[..., :half]
            if self._cpu:  # (x2, x1): the two halves exchanged (the values index_select with the swap permutation moves, 3x cheaper)
                swapped = xr.unflatten(-1, (2, half // 2)).flip(-2).flatten(-2)
            else:
                swapped = xr.index_select(-1, T.swap_idx)  # (x2, x1)
            # the rotated part is written over its own input (both products are formed first), the rest stays where it is
            torch.add(xr * T.rope_cos, swapped * T.rope_sin_signed, out=xr)
            qk = qk.mul_(qscale)
        attended = F.scaled_dot_product_attention(
            qk[:, :, 0].transpose(1, 2),
            qk[:, :, 1].transpose(1, 2),
            val,
            attn_mask=bias,
        )
        attended = attended.transpose(1, 2).reshape(r, s, d)
        gated = attended * torch.sigmoid(F.linear(h, ta.gate.weight))
        return (x2 + F.linear(gated, ta.out_proj.weight)).view(b, v, s, d), v_first

    def _phase(self, lay, x, T, fw):
        """The cross-variate rotation of the group attention (research: `_causal_phase`, bidirectional global frame).

        Every encoder patch carries the same rotation, so it is computed once per (series, variate, head) instead of per
        patch: the same float operations on the same values, on tensors that are N times smaller. Returns cos and the pair
        (-sin, +sin), which the rotation `x * cos + rotate_half(x) * sin = x * cos + swap(x) * (-sin, +sin)` needs."""
        ga = lay.ga
        n_enc = T.n_enc
        xf = x[:, :, :n_enc, :]
        rms = torch.rsqrt(_sq(xf).mean(dim=-1, keepdim=True) + self.cfg.norm_eps)
        lin = F.linear(xf * rms, ga.signal)  # (b, v, N, H)
        # (lin * mask) * clock == lin * (mask * clock) for a 0/1 mask, including the sign of zeros: the product with the mask
        # is part of fw.cm, formed once per forward
        if self._cpu:  # the research code's separate sums (on the CPU the order of the additions depends on the shape)
            u = lin * fw.ctx_mask_f[..., None]
            re_tot = (u[..., None] * T.clock_stack[0][None, None, :, None, :]).sum(
                dim=2, keepdim=True
            )
            im_tot = -(u[..., None] * T.clock_stack[1][None, None, :, None, :]).sum(
                dim=2, keepdim=True
            )
            ri = torch.stack((1.0 + re_tot / fw.tot_v, im_tot / fw.tot_v))
        else:
            sums = (lin[None, ..., None] * fw.cm).sum(
                dim=3, keepdim=True
            )  # (2, b, v, 1, H, 32): sum of u*cos, of u*sin
            ri = sums / fw.tot_v
            if self.FUNCTIONAL_OPS:  # the same arithmetic without in-place writes
                re = ri[0] + 1.0
                im = -ri[1]
                r2 = re * re + im * im
                inv = torch.rsqrt(r2.clamp_min(1e-12))
                cos_e = torch.where(ga.turned & (r2 > 0.0), re * inv, self.one32)
                sin_pair = torch.where(
                    ga.turned, (im * inv)[None] * self.sign2, self.fill2
                )
                return cos_e, sin_pair
            ri[0].add_(1.0)  # re = 1 + re_tot / tot
            ri[1].neg_()  # im = -(im_tot) / tot
        sq = ri * ri
        r2 = sq[0] + sq[1]
        inv = torch.rsqrt(r2.clamp_min(1e-12))
        rinv = ri * inv  # re * inv, im * inv
        cos_e = torch.where(ga.turned & (r2 > 0.0), rinv[0], self.one32)
        sin_pair = torch.where(
            ga.turned, rinv[1:2] * self.sign2, self.fill2
        )  # (2, b, v, 1, H, 32): -sin, +sin
        return cos_e, sin_pair

    def _group_attention(self, li, lay, x, T, st, fw):
        """x: (b, v, s, d). Research: FastCausalSeriesPhaseGroupAttention for v > 1."""
        cfg = self.cfg
        b, v, s, d = x.shape
        H, hd = cfg.num_heads, d // cfg.num_heads
        ga = lay.ga
        if v == 1:
            h = F.rms_norm(x, (d,), ga.norm.weight, cfg.norm_eps)
            val = F.linear(h, ga.qkv.weight).view(b, 1, s, 3, d)[..., 2, :]
            gated = val * torch.sigmoid(F.linear(h, ga.gate.weight))
            return x + F.linear(gated, ga.out_proj.weight)
        xs = x.permute(0, 2, 1, 3)  # (b, s, v, d)
        h = F.rms_norm(xs, (d,), ga.norm.weight, cfg.norm_eps)
        qkv = F.linear(h, ga.qkv.weight).view(b, s, v, 3, H, hd)
        qn = F.rms_norm(qkv, (hd,), None, cfg.norm_eps)[
            :, :, :, 0:2
        ]  # (b, s, v, 2, H, hd), see _time_attention
        val = qkv[:, :, :, 2].permute(0, 1, 3, 2, 4)  # (b, s, H, v, hd)
        cos_e, sin_pair = self._phase(lay, x, T, fw)
        half = hd // 2
        cos_b = cos_e.permute(0, 2, 1, 3, 4).reshape(b, 1, v, 1, H, 1, half)
        sin_b = sin_pair.permute(1, 2, 3, 4, 0, 5).reshape(b, 1, v, 1, H, 2, half)
        if (
            self.FUNCTIONAL_OPS
        ):  # the same arithmetic as one expression over equal shapes
            q7 = qn.view(b, s, v, 2, H, 2, half)
            w7 = lay.g_wqk.view(1, 1, 1, 2, 1, 2, half)
            rot = ((q7 * w7) * cos_b + (q7.flip(-2) * w7.flip(-2)) * sin_b).view(
                b, s, v, 2, H, hd
            )
        else:
            q6 = (qn * lay.g_wqk).view(b, s, v, 2, H, 2, half)
            rot = (q6 * cos_b + q6.flip(-2) * sin_b).view(b, s, v, 2, H, hd)
        q_2d = rot[:, :, :, 0].permute(0, 1, 3, 2, 4).reshape(b * s, H, v, hd)
        k_2d = rot[:, :, :, 1].permute(0, 1, 3, 2, 4).reshape(b * s, H, v, hd)
        val_2d = val.reshape(b * s, H, v, hd)
        attended = F.scaled_dot_product_attention(
            q_2d, k_2d, val_2d, attn_mask=st.gbias[li]
        )
        attended = (
            attended.view(b, s, H, v, hd).permute(0, 1, 3, 2, 4).reshape(b, s, v, d)
        )
        gated = attended * torch.sigmoid(F.linear(h, ga.gate.weight))
        return (xs + F.linear(gated, ga.out_proj.weight)).permute(0, 2, 1, 3)

    def _ffn(self, blk, x):
        cfg = self.cfg
        ffn = blk.ffn
        h = F.rms_norm(x, (cfg.d_model,), ffn.norm.weight, cfg.norm_eps)
        u, g = F.linear(h, ffn.w12.weight).chunk(2, dim=-1)
        return x + F.linear(F.silu(u) * g, ffn.w3.weight)

    # --------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(
        self, context: torch.Tensor, vm: torch.Tensor, vm_key: bytes
    ) -> torch.Tensor:
        """context (b, v, L) float32 (NaN = missing), vm (b, v) bool -> quantiles (b, 112, 9) of the target variate."""
        cfg = self.cfg
        core = self.core
        device = context.device
        b, v, _ = context.shape
        p, hp, d = cfg.patch_size, cfg.output_patches, cfg.d_model
        f = self._patch_features(context)
        n_enc = f.n_enc
        T = self._tables(n_enc, device)
        st = self._static(b, v, n_enc, vm, vm_key, device)
        s = T.s

        # anchors of the single origin (the last patch)
        anc_loc = f.p_loc_c[..., -1:]
        anc_scale = f.p_scale_c[..., -1:]
        anc_mase = f.p_mase_c[..., -1:]
        anc_last = f.p_last_val[..., -1:]
        z_last = torch.asinh(
            ((anc_last - anc_loc) / anc_scale).clamp(
                -1e5, 1e5
            )  # the scale is never below 1e-12
        ).float()
        u_loc, ratio_loc = self._boundary_inputs(f, anc_last, anc_scale, anc_mase)

        # patch tokens: causal multi-scale convolution stem + residual MLP
        cs = core.conv_stem
        c3 = f.z3.view(b * v, 3, n_enc * p)
        h3 = F.silu(F.conv1d(_lpad(c3, 2), cs["k3"].weight, cs["k3"].bias))
        h7 = F.silu(F.conv1d(_lpad(c3, 6), cs["k7"].weight, cs["k7"].bias))
        conv_out = F.conv1d(
            torch.cat((h3, h7), dim=1), cs["proj"].weight, cs["proj"].bias
        )
        h15 = F.silu(F.conv1d(_lpad(c3, 14), cs["k15"].weight, cs["k15"].bias))
        h31 = F.silu(F.conv1d(_lpad(c3, 30), cs["k31"].weight, cs["k31"].bias))
        conv_out = conv_out + F.conv1d(
            torch.cat((h15, h31), dim=1), cs["proj_long"].weight, cs["proj_long"].bias
        )
        conv_f = (
            conv_out.view(b, v, 3, n_enc, p)
            .permute(0, 1, 3, 2, 4)
            .reshape(b, v, n_enc, 3 * p)
        )
        z48 = f.z3.permute(0, 1, 3, 2, 4).reshape(
            b, v, n_enc, 3 * p
        )  # val_causal, diff_causal, val_local
        patches_in = torch.cat((z48, f.obs_f, conv_f, f.frame_stats), dim=-1)
        pe = core.patch_embed
        x_enc = F.linear(patches_in, pe.skip.weight, pe.skip.bias) + F.linear(
            F.silu(F.linear(patches_in, pe.fc1.weight, pe.fc1.bias)),
            pe.fc2.weight,
            pe.fc2.bias,
        )
        x_enc = x_enc + st.role_emb[:, :, None, :]

        # decoder queries
        ori_stats = f.frame_stats.index_select(2, T.ori_idx)
        os_ = core.origin_stats_proj
        ori_summary = F.linear(ori_stats, os_.skip.weight, os_.skip.bias) + F.linear(
            F.silu(F.linear(ori_stats, os_.fc1.weight, os_.fc1.bias)),
            os_.fc2.weight,
            os_.fc2.bias,
        )
        last_p_emb = F.linear(
            x_enc.index_select(2, T.ori_idx), core.last_patch_proj.weight
        )
        dec_base = st.fq_role + 0.25 * ori_summary[:, :, :, None, :]
        dec_base = dec_base + 0.35 * last_p_emb[:, :, :, None, :]
        x = torch.cat((x_enc, dec_base.reshape(b, v, hp, d)), dim=2)  # (b, v, s, d)

        # per-forward constants of the attention layers
        ctx_mask_f = f.ctx_valid.float()
        tot = ctx_mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (b, v, 1)
        ref = float(cfg.logn_ref_time)
        logn = (1.0 + torch.log(tot / ref) / math.log(ref)).clamp(0.5, 2.0)  # (b, v, 1)
        r = b * v
        qscale = torch.cat(
            (logn.view(r, 1, 1, 1, 1), self.one32.expand(r, 1, 1, 1, 1)), dim=2
        )  # (r, 1, 2, 1, 1)
        if self._cpu:  # the research code hands SDPA the boolean mask
            key_valid = torch.cat(
                (f.ctx_valid, torch.ones((b, v, hp), dtype=torch.bool)), dim=-1
            )
            bias = (T.struct[None, None, :, :] & key_valid.view(r, 1, 1, s)) | T.diag
        else:
            buf = self._bias_buf(r, T, device)
            m_enc = (
                T.struct[None, None, :, :n_enc] & f.ctx_valid.view(r, 1, 1, n_enc)
            ) | T.diag[..., :n_enc]
            torch.where(m_enc, self.zero32, self.ninf32, out=buf[..., :n_enc])
            bias = buf[..., :s]
        fw = SimpleNamespace(
            ctx_mask_f=ctx_mask_f,
            tot_v=tot[..., None, None],
            cm=T.clock_stack[:, None, None, :, None, :]
            * ctx_mask_f[None, :, :, :, None, None]
            if v > 1
            else None,
        )

        # the head's features (history only) are issued between the layers, see CopyTrend._features_iter
        gen = self.surgical_copy._features_iter(
            f.xd, f.obs, anc_loc[:, :, -1], anc_scale[:, :, -1], vm, v > 1, f
        )
        feats = None
        v_first = None
        av = None
        for li, lay in enumerate(self.layers):
            x, v_first = self._time_attention(
                lay, x, v_first, T, bias, qscale, None if av is None else av[li - 1]
            )
            if (
                li == 0
                and self.PRECOMPUTE_ALPHA_VFIRST
                and 15 * v_first.numel() <= 1 << 22
            ):
                av = (
                    self.alpha_all * v_first
                )  # alpha * v_first of all layers in one product (the same products)
            if lay.ga is not None:
                x = self._group_attention(li, lay, x, T, st, fw)
            x = self._ffn(lay.blk, x)
            if gen is not None and li >= self.INTERLEAVE_FROM:
                try:
                    next(gen)
                except StopIteration as stop:
                    feats, gen = stop.value, None

        while gen is not None:  # whatever the layers did not take
            try:
                next(gen)
            except StopIteration as stop:
                feats, gen = stop.value, None

        # quantile head
        h_dec = F.rms_norm(
            x[:, :, n_enc:, :], (d,), core.final_norm.weight, cfg.norm_eps
        ).view(b, v, 1, hp, d)
        hd_ = core.head
        n_per_step = 2 + (len(cfg.dense_quantiles) - 1)
        raw = (
            F.linear(h_dec, hd_.skip.weight, hd_.skip.bias)
            + F.linear(
                F.silu(F.linear(h_dec, hd_.fc1.weight, hd_.fc1.bias)),
                hd_.fc2.weight,
                hd_.fc2.bias,
            )
        ).view(b, v, 1, hp * p, n_per_step)
        g_anchor = torch.sigmoid(raw[..., 0])
        delta_z = raw[..., 1]
        q_raw = raw[..., 2:]
        z_med = g_anchor * z_last[..., None] + delta_z
        dm = len(cfg.dense_quantiles) // 2
        inc_down = F.softplus(q_raw[..., :dm]) * core.down_w
        inc_up = F.softplus(q_raw[..., dm:]) * core.up_w
        q_down = z_med[..., None] - torch.flip(
            torch.cumsum(torch.flip(inc_down, dims=[-1]), dim=-1), dims=[-1]
        )
        q_up = z_med[..., None] + torch.cumsum(inc_up, dim=-1)
        base_z_all = torch.cat(
            (q_down, z_med[..., None], q_up), dim=-1
        )  # (b, v, 1, 112, 41)
        base_z_all = self._boundary_head(
            core.local_boundary,
            u_loc,
            ratio_loc,
            z_last,
            h_dec[:, :, :, 0, :],
            base_z_all,
            dm,
        )
        h_ori_pool = h_dec[:, :, -1].mean(dim=2)

        base_z_last = base_z_all[:, :, -1]  # (b, v, 112, 41)
        fused = self.surgical_copy.fuse(h_ori_pool, base_z_last, feats)
        if self._cpu:  # decode every variate and every level as the research code does (the vector width of sinh matters here)
            if v > 1:
                full = base_z_last.clone()
                full[:, :1] = fused
            else:
                full = fused
            q41 = (
                torch.sinh(full.double().clamp(-12.0, 12.0))
                * anc_scale[:, :, -1][..., None, None]
                + anc_loc[:, :, -1][..., None, None]
            ).float()
            return q41.index_select(-1, self.eval_q_idx).cummax(dim=-1).values[:, 0]
        # decode the 9 reported quantiles of the target variate: sinh(z) * scale + loc
        z9 = fused[:, 0, :, EVAL_Q9]
        loc_t = anc_loc[:, 0, -1][:, None, None]
        scale_t = anc_scale[:, 0, -1][:, None, None]
        q9 = (torch.sinh(z9.double().clamp(-12.0, 12.0)) * scale_t + loc_t).float()
        return q9.cummax(dim=-1).values

    def _vm_tensor(self, vm2_np: np.ndarray, vm_key: bytes, device) -> torch.Tensor:
        key = ("vm", vm_key, vm2_np.shape)
        t = self._const_cache.get(key)
        if t is None:
            t = torch.from_numpy(vm2_np.copy()).to(device)
            if len(self._const_cache) > 256:
                self._const_cache.clear()
            self._const_cache[key] = t
        return t

    def _boundary_head(
        self,
        lb: LocalBoundary,
        u_loc,
        ratio_loc,
        z_last,
        h_dec0,
        base_z_all,
        med_idx: int,
    ):
        b, v, m, _, k = u_loc.shape
        n = b * v * m
        u_flat = u_loc.reshape(n, 3, k)
        c3 = F.silu(F.conv1d(_lpad(u_flat, 2), lb.conv3.weight, lb.conv3.bias))
        c7 = F.silu(F.conv1d(_lpad(u_flat, 6), lb.conv7.weight, lb.conv7.bias))
        c15 = F.silu(F.conv1d(_lpad(u_flat, 14), lb.conv15.weight, lb.conv15.bias))
        c_all = torch.cat((c3, c7, c15), dim=1)  # (N, 96, 32)
        feat_cat = torch.cat(
            (
                c_all[:, :, -4:].reshape(n, 96 * 4),
                c_all[:, :, -8:].mean(dim=-1),
                c_all.mean(dim=-1),
            ),
            dim=-1,
        )
        loc_feat = F.silu(F.linear(feat_cat, lb.loc_proj.weight, lb.loc_proj.bias))
        ctx_feat = F.silu(
            F.linear(
                F.rms_norm(
                    h_dec0.reshape(n, -1), (self.cfg.d_model,), lb.ctx_norm.weight, 1e-6
                ),
                lb.ctx_proj.weight,
                lb.ctx_proj.bias,
            )
        )
        raw_lags = u_flat[:, :2, -16:].reshape(n, 32)
        rl_f = ratio_loc.reshape(n, 1).clamp(1e-6, 1.0)
        zl_f = z_last.reshape(n, 1).clamp(-10.0, 10.0)
        sc_feat = torch.cat(
            (
                (-torch.log(rl_f)).clamp(0.0, 12.0) / 4.0,
                torch.log1p(zl_f.abs()),
                zl_f / 3.0,
            ),
            dim=-1,
        )
        inp = torch.cat((loc_feat, ctx_feat, raw_lags, sc_feat), dim=-1)
        g1, g2 = F.linear(inp, lb.fc1.weight, lb.fc1.bias).chunk(2, dim=-1)
        out3 = F.linear(F.silu(g1) * g2, lb.fc2.weight, lb.fc2.bias).view(
            b, v, m, 3, lb.n_steps
        )
        raw_dy = out3[:, :, :, 0, :]
        gate_logit = out3[:, :, :, 1, :]
        spread_logit = out3[:, :, :, 2, :]
        delta_y_loc = torch.sinh(raw_dy.clamp(-6.0, 6.0))
        rl_e = ratio_loc.clamp(1e-6, 1.0)[..., None]
        zl_e = z_last.clamp(-10.0, 10.0)[..., None]
        z_loc = torch.asinh((torch.sinh(zl_e) + delta_y_loc * rl_e).clamp(-1e5, 1e5))
        taper = lb.taper.view(1, 1, 1, lb.n_steps)
        w_loc = torch.sigmoid(gate_logit) * taper
        base_head = base_z_all[..., : lb.n_steps, :]
        z_med_old = base_head[..., med_idx]
        z_med_new = (1.0 - w_loc) * z_med_old + w_loc * z_loc
        sp_mult = torch.exp(0.5 * torch.tanh(spread_logit) * taper)
        q_head_new = (
            z_med_new[..., None]
            + (base_head - z_med_old[..., None]) * sp_mult[..., None]
        )
        return torch.cat((q_head_new, base_z_all[..., lb.n_steps :, :]), dim=-2)


# ------------------------------------------------------------------------------------------------------------------
# pipeline: history in (numpy), forecast out (numpy)
# ------------------------------------------------------------------------------------------------------------------
_STAGING: dict = {}  # one growing page-locked host buffer per transfer slot


def _staging(slot, shape) -> torch.Tensor:
    """A reusable page-locked float32 host tensor of `shape`: an upload from it returns at once and overlaps with the launches
    that follow, where an upload from ordinary memory blocks. Safe to reuse: every forecast ends with a synchronising download."""
    n = int(np.prod(shape))
    buf = _STAGING.get(slot)
    if buf is None or buf.numel() < n:
        buf = _STAGING[slot] = torch.empty(
            max(n, 2 * (0 if buf is None else buf.numel())), dtype=torch.float32
        ).pin_memory()
    return buf[:n].view(shape)


@torch.inference_mode()
def predict_batch(
    model: BasinTinyV2,
    ctx_np: np.ndarray,  # (B, 1, L) float32
    cov_np: np.ndarray | None,  # (B, K, L) float32 or None
    device: torch.device,
    *,
    var_mask_np: np.ndarray | None = None,  # (B, 1 + K) bool; False = variate absent
    **_ignored,
) -> np.ndarray:
    """Quantiles (B, 9, 112) float32, before the guard: one model call on the mirror pair [+x, -x]."""
    cfg = model.cfg
    b, _, l_len = ctx_np.shape
    if cov_np is None:
        cov_np = np.full_like(ctx_np, np.nan)
        if var_mask_np is None:
            var_mask_np = np.tile(np.array([[True, False]]), (b, 1))
    inp_np = np.concatenate([ctx_np, cov_np], axis=1)
    v = inp_np.shape[1]
    vm_np = (
        np.ones((b, v), dtype=bool)
        if var_mask_np is None
        else np.asarray(var_mask_np, dtype=bool)
    )
    vm2_np = np.concatenate([vm_np, vm_np], axis=0)  # (2B, v)
    # the longest history the model reads, padded on the left to whole patches (research: done on the device)
    max_len = cfg.max_context_patches * cfg.patch_size
    if l_len > max_len:
        inp_np = inp_np[..., -max_len:]
        l_len = max_len
    pad_left = (-l_len) % cfg.patch_size
    l_pad = l_len + pad_left
    if device.type == "cuda":
        host = _staging("up", (2 * b, v, l_pad))
        arr = host.numpy()
        if pad_left:
            arr[..., :pad_left] = np.nan
        arr[:b, :, pad_left:] = inp_np
        np.negative(inp_np, out=arr[b:, :, pad_left:])
        pack = host.to(device, non_blocking=True)
    else:
        arr = np.full((2 * b, v, l_pad), np.nan, dtype=np.float32)
        arr[:b, :, pad_left:] = inp_np
        arr[b:, :, pad_left:] = -inp_np
        pack = torch.from_numpy(arr)
    vm_key = vm2_np.tobytes()
    vm_t = model._vm_tensor(vm2_np, vm_key, device)
    q2 = model(pack, vm_t, vm_key)  # (2B, 112, 9)
    q = 0.5 * (q2[:b] - q2[b:].flip(dims=[-1]))
    q = q.cummax(dim=-1).values
    if device.type == "cuda":
        out = _staging("down", tuple(q.shape))
        out.copy_(q, non_blocking=True)
        torch.cuda.current_stream(device).synchronize()
        return out.numpy().transpose(0, 2, 1).copy()
    return q.permute(0, 2, 1).float().cpu().numpy()


def guard_np(q: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    """Bound one request's quantiles (9, 112) by its history: the benchmark's `guard` (reach 10, no hold rule), in numpy.

    The same float32 operations as `guardrails.guard` (comparisons, minimum, maximum, one product and one sum per bound)."""
    history = np.asarray(ctx, dtype=np.float32)
    finite = np.isfinite(history)
    largest = np.float32(np.finfo(np.float32).max)
    with np.errstate(all="ignore"):
        low = np.where(finite, history, largest).min()
        high = np.where(finite, history, -largest).max()
        spread = high - low
        reach = np.float32(GUARD_REACH)
        lower = low - reach * spread
        upper = high + reach * spread
        lower = np.maximum(lower, np.float32(0)) if low >= 0 else lower
        upper = np.minimum(upper, np.float32(0)) if high <= 0 else upper
        if not finite.any():
            lower, upper = np.float32(-np.inf), np.float32(np.inf)
        bounded = np.minimum(
            np.maximum(q.T.astype(np.float32, copy=False), lower), upper
        )
    return bounded.T


def forecast_one(
    model: BasinTinyV2, device: torch.device, ctx: np.ndarray, cov: np.ndarray | None
) -> np.ndarray:
    """One request: ctx (L,) float32 (NaN = missing), cov (K, L) float32 or None -> guarded quantiles (9, 112).

    A request without covariates runs the way a univariate window sits in a padded training batch: one NaN
    covariate row that is masked out."""
    y = ctx[None, None, :]
    if cov is None or cov.shape[0] == 0:
        q = predict_batch(
            model,
            y,
            np.full_like(y, np.nan),
            device,
            var_mask_np=np.array([[True, False]]),
        )
    else:
        q = predict_batch(model, y, cov[None], device)
    return guard_np(q[0], ctx)


@contextlib.contextmanager
def _skip_weight_init():
    """Building the modules draws 215M random weights that the checkpoint then overwrites (about 4 s of start-up): skip it."""
    names = ("kaiming_uniform_", "uniform_", "normal_")
    saved = {n: getattr(nn.init, n) for n in names}
    try:
        for n in names:
            setattr(nn.init, n, lambda tensor, *args, **kwargs: tensor)
        yield
    finally:
        for n, f in saved.items():
            setattr(nn.init, n, f)


def load_model(ckpt_path, device: torch.device, model_class=None) -> BasinTinyV2:
    """Load the Basin-Tiny checkpoint (EMA weights) as an eval-mode model on `device` (of `model_class`, a subclass of `BasinTinyV2`)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # nosec B614 - this project's own checkpoint
    cfg_d = {
        k: (tuple(v) if isinstance(v, list) else v) for k, v in ckpt["config"].items()
    }
    valid = {f.name for f in fields(BasinTinyV2Config)}
    cfg = BasinTinyV2Config(**{k: v for k, v in cfg_d.items() if k in valid})
    with _skip_weight_init():
        model = (model_class or BasinTinyV2)(cfg)
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["state_dict"], strict=True)
    model = model.to(device).eval()
    model.prepare(device)
    return model
