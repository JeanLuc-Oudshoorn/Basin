"""Basin-Tiny (`bn_v13_v11a_safeq_head`, 29.62M parameters): pure-PyTorch inference.

One self-contained file: `torch` and `numpy` only, CPU or GPU, any OS, no custom kernels, no `torch.compile`, no CUDA
graphs. It reproduces the research code (src/15_basin_tiny: model_v9, surgical_copy_trend, infer_v9, plus the guard of
src/05_model_training/guardrails.py) bit for bit and runs it with far fewer kernel launches (see OPTIMIZATION_LOG.md).

    model = load_model("champion_v13_v11a_safeq.pt", torch.device("cuda"))
    quantiles = forecast_one(model, device, context, covariates)   # (9, 112): quantiles 0.1 ... 0.9, next 112 steps

`context` is a float32 vector (NaN = missing), `covariates` a (K, L) float32 array on the same time axis or None.
A request runs as the mirror pair [+x, -x]; contexts of up to 128 steps also run on a 2x linearly upsampled context
(two more model calls) and the two forecasts are blended; the result is bounded by the history (`guard`).

The rule for every change to this file: the forecasts stay bit-identical to the research code (parity.py, fuzz.py).
Speed comes from doing the same arithmetic with fewer, cheaper operations. Not thread safe: use one model object per thread.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOG_LAYOUT = ((64, 1), (48, 4), (48, 16))


DENSE_QUANTILES_41 = (
    0.01,
    0.025,
    0.05,
    0.075,
    0.1,
    0.125,
    0.15,
    0.175,
    0.2,
    0.225,
    0.25,
    0.275,
    0.3,
    0.325,
    0.35,
    0.375,
    0.4,
    0.425,
    0.45,
    0.475,
    0.5,
    0.525,
    0.55,
    0.575,
    0.6,
    0.625,
    0.65,
    0.675,
    0.7,
    0.725,
    0.75,
    0.775,
    0.8,
    0.825,
    0.85,
    0.875,
    0.9,
    0.925,
    0.95,
    0.975,
    0.99,
)


REACH = 1.0


HOLD = 32


@dataclass(frozen=True)
class BasinTinyConfig:
    patch_size: int = (
        32  # 32 (4 fut patches -> 128 sliced to 112) or 16 (7 fut patches = 112 exact!)
    )
    horizon: int = 112
    max_context_patches: int = 64  # 64 for p=32 (2048 steps), 128 for p=16 (2048 steps)
    d_model: int = 384
    num_heads: int = 6  # head_dim = 64
    d_ff: int = 992
    num_layers: int = 12
    group_every: int = 2  # 6 Causal SeriesPhase cross-variate layers!
    rope_partial_factor: float = (
        0.5  # 50% Partial RoPE (32 rotated, 32 unrotated — Timestral's secret weapon!)
    )
    rope_theta: float = 10000.0
    logn_ref_time: float = 64.0  # 64 for p=32, 128 for p=16
    norm_eps: float = 1e-6
    dropout: float = 0.05
    quantiles: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    dense_quantiles: tuple[float, ...] = DENSE_QUANTILES_41
    use_surgical_copy: bool = True
    analog_dropout: float = 0.50
    use_causal_conv_stem: bool = False
    use_causal_cov_alarm: bool = False
    use_quad_trend: bool = False
    safe_quad_trend: bool = False
    use_self_bias: bool = False
    use_logv_self_bias: bool = False
    self_bias_floor: float = 0.0
    use_calm_cov_gate: bool = False
    use_last_patch_skip: bool = False
    use_sink_token: bool = False
    use_enc_only_group: bool = False
    use_dec_cov_iso: bool = False
    apply_v1_self: bool = False
    anchor_init_bias: float = 0.6

    def check_supported(self):
        """This file implements the configuration of the released checkpoint only."""
        unsupported = [
            name
            for name in (
                "use_causal_conv_stem",
                "use_causal_cov_alarm",
                "use_self_bias",
                "use_logv_self_bias",
                "use_calm_cov_gate",
                "use_last_patch_skip",
                "use_sink_token",
                "use_enc_only_group",
                "use_dec_cov_iso",
            )
            if getattr(self, name)
        ]
        if unsupported or not (
            self.use_surgical_copy and self.safe_quad_trend and self.apply_v1_self
        ):
            raise NotImplementedError(
                f"basin_tiny_pytorch implements the Basin-Tiny configuration only (unsupported: {unsupported})"
            )

    @property
    def output_patches(self) -> int:
        return (self.horizon + self.patch_size - 1) // self.patch_size


class _Cache(dict):
    """A dict that keeps only the most recently added `limit` entries (constants per shape must not grow without bound)."""

    def __init__(self, limit: int = 48):
        super().__init__()
        self.limit = limit

    def __setitem__(self, key, value):
        if key not in self and len(self) >= self.limit:
            del self[next(iter(self))]
        super().__setitem__(key, value)


def _mul_to(a: torch.Tensor, b, dtype: torch.dtype) -> torch.Tensor:
    """`(a * b).to(dtype)` as one kernel: the product is formed in float32 and rounded to `dtype` on the store (the
    multiply writes into a tensor of that dtype), which is the same rounding as the separate cast. No-op cast on CPU."""
    if dtype == a.dtype:
        return a * b
    return torch.mul(a, b, out=torch.empty_like(a, dtype=dtype))


def _div_to(a: torch.Tensor, b, dtype: torch.dtype) -> torch.Tensor:
    """`(a / b).to(dtype)` as one kernel (see _mul_to)."""
    if dtype == a.dtype:
        return a / b
    return torch.div(a, b, out=torch.empty_like(a, dtype=dtype))


def _square_to(a: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`a.square().to(dtype)` as one kernel (`square` is `a * a`)."""
    if dtype == a.dtype:
        return a.square()
    return torch.mul(a, a, out=torch.empty_like(a, dtype=dtype))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.to(x.dtype) * self.weight


class ResidualMLP(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.skip = nn.Linear(in_dim, out_dim)

    def prepare(self, ld: torch.dtype):
        """Weights and biases in the dtype the linear layers run in (autocast casts them on every call otherwise)."""
        self.ld = ld
        self.w1, self.b1 = (
            self.fc1.weight.detach().to(ld),
            self.fc1.bias.detach().to(ld),
        )
        self.w2, self.b2 = (
            self.fc2.weight.detach().to(ld),
            self.fc2.bias.detach().to(ld),
        )
        self.ws, self.bs = (
            self.skip.weight.detach().to(ld),
            self.skip.bias.detach().to(ld),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # once for both linear layers that read it; contiguous because F.linear fuses the bias into one addmm only for
        # a contiguous input (otherwise matmul + add, which rounds differently on CPU)
        x = x.to(self.ld).contiguous()
        return F.linear(
            F.silu(F.linear(x, self.w1, self.b1)), self.w2, self.b2
        ) + F.linear(x, self.ws, self.bs)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def prepare(self, ld: torch.dtype):
        """Weights in the dtype the linear layers run in (autocast casts them on every call otherwise)."""
        self.ld = ld
        self.eps = self.norm.eps
        self.norm_w = self.norm.weight.detach()
        self.w12_w = self.w12.weight.detach().to(ld)
        self.w3_w = self.w3.weight.detach().to(ld)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: float32 residual stream. Same operations as before, without the no-op casts and the dropout.
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        gate, up = F.linear(_mul_to(h, self.norm_w, self.ld), self.w12_w).chunk(
            2, dim=-1
        )
        return x + F.linear(gate * F.silu(up), self.w3_w)


class PartialRoPETimeAttention(nn.Module):
    """Two-Stream Causal+DHF Time Attention with 50% Partial RoPE, QK-RMSNorm, Value-Residual Skip & Sigmoid Gate."""

    def __init__(self, cfg: BasinTinyConfig, layer_idx: int):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.rope_dim = int(self.head_dim * cfg.rope_partial_factor)
        assert self.rope_dim > 0 and self.rope_dim % 2 == 0  # nosec B101 - shape and argument checks during research runs
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_res_logit = (
            nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), -2.0))
            if layer_idx > 0
            else None
        )

    def prepare(self, ld: torch.dtype):
        """Constants and weights in the dtype the layer computes in (done once, not on every call)."""
        self.ld = ld
        self.eps = self.norm.eps
        self.norm_w = self.norm.weight.detach()
        self.qkv_w = self.qkv.weight.detach().to(ld)
        self.gate_w = self.gate.weight.detach().to(ld)
        self.out_w = self.out_proj.weight.detach().to(ld)
        # on GPU the qkv and gate projections read the same input: one matrix product (on CPU a merged product is
        # not always bit-identical to the two, so CPU keeps two)
        self.merged = ld != torch.float32
        if self.merged:
            self.qkvg_w = torch.cat((self.qkv_w, self.gate_w), dim=0)
        # q and k are normalised in one go: their weights stacked as (2, 1, head_dim)
        self.qk_w = torch.stack(
            [self.q_norm.weight.detach(), self.k_norm.weight.detach()]
        )[:, None, :]
        if self.v_res_logit is not None:
            alpha = torch.sigmoid(self.v_res_logit.detach()).to(ld)
            self.alpha = alpha
            self.one_minus_alpha = 1.0 - alpha

    def forward(
        self,
        x: torch.Tensor,  # (R, S, D) float32
        cos: torch.Tensor,  # (1, 1, S, rope_dim)
        sin: torch.Tensor,  # (1, 1, S, rope_dim), sign of the first half flipped (see _build_two_stream_masks_and_rope)
        attn_mask: torch.Tensor,  # (R, 1, S, S) bool (True = allowed)
        logn_scale: torch.Tensor,  # (R, 1, S, 1)
        v_first: torch.Tensor | None,
        alpha_v_first: torch.Tensor
        | None = None,  # this layer's alpha * v_first, from one product for all layers
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r, s, d = x.shape
        nh, hd, rd = self.num_heads, self.head_dim, self.rope_dim
        h_in = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        h_lo = _mul_to(h_in, self.norm_w, self.ld)
        if self.merged:
            qg = F.linear(h_lo, self.qkvg_w)
            qkv = qg[..., : 3 * d].view(r, s, 3, nh, hd)
            gate = qg[..., 3 * d :]
        else:
            qkv = F.linear(h_lo, self.qkv_w).view(r, s, 3, nh, hd)
            gate = F.linear(h_lo, self.gate_w)
        # q and k together: RMSNorm per head, rounded to the linear dtype, then scaled by the weights
        qk = qkv[:, :, :2].float()
        qk = _mul_to(
            qk, torch.rsqrt(qk.pow(2).mean(-1, keepdim=True) + self.eps), qkv.dtype
        )
        qk = qk * self.qk_w
        # partial RoPE on both: rotate-half without the minus sign (it sits in `sin`), then the unrotated rest
        qk = qk.permute(2, 0, 3, 1, 4)  # (2, R, H, S, hd)
        xr, xu = qk[..., :rd], qk[..., rd:]
        h = rd // 2
        xr_rot = torch.cat((xr[..., h:], xr[..., :h]), dim=-1)
        if self.merged:
            # logn_scale is (2, R, 1, S, 1) here: the scale of q and 1.0 for k (exact). The two products write the
            # bf16 tensor directly (rotated part, unrotated part): the same rounding as concatenate, scale q in
            # place, cast, in two kernels fewer
            rotated = (xr * cos) + (xr_rot * sin)
            qk = torch.empty((2, r, nh, s, hd), dtype=self.ld, device=x.device)
            torch.mul(rotated, logn_scale, out=qk[..., :rd])
            torch.mul(xu, logn_scale, out=qk[..., rd:])
        else:
            qk = torch.cat(((xr * cos) + (xr_rot * sin), xu), dim=-1)
            qk[0].mul_(logn_scale)
        v = qkv[:, :, 2].transpose(1, 2)
        if v_first is None:
            v_first = v
        elif self.v_res_logit is not None:
            v = self.one_minus_alpha * v + alpha_v_first
        attended = F.scaled_dot_product_attention(qk[0], qk[1], v, attn_mask=attn_mask)
        attended = attended.transpose(1, 2).contiguous().view(r, s, d)
        gated = attended * torch.sigmoid(gate)
        return x + F.linear(gated, self.out_w), v_first


class CausalSeriesPhaseGroupAttention(nn.Module):
    """Causal cross-variate attention with causal prefix-scan SeriesPhase alignment.

    Encoder patch `i` uses a SeriesPhase computed only from encoder patches `0..i`; a decoder token gathers the
    SeriesPhase of its origin's last context patch. Only the configuration of the released checkpoint is kept
    (no self bias, not encoder-only, `apply_v1_self`)."""

    def __init__(self, cfg: BasinTinyConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.signal = nn.Parameter(torch.zeros(cfg.num_heads, cfg.d_model))
        self.eps = cfg.norm_eps
        half = self.head_dim // 2
        turned = torch.ones(half, dtype=torch.bool)
        turned[0::2] = False
        self.register_buffer("turned", turned, persistent=False)

    def prepare(self, ld: torch.dtype):
        """Weights and constants in the dtype the layer computes in (done once, not on every call)."""
        self.ld = ld
        self.norm_w = self.norm.weight.detach()
        self.qkv_w = self.qkv.weight.detach().to(ld)
        self.gate_w = self.gate.weight.detach().to(ld)
        self.out_w = self.out_proj.weight.detach().to(ld)
        self.merged = ld != torch.float32
        if self.merged:
            self.qkvg_w = torch.cat((self.qkv_w, self.gate_w), dim=0)
        self.qk_w = torch.stack(
            [self.q_norm.weight.detach(), self.k_norm.weight.detach()]
        )[:, None, :]
        self.signal32 = self.signal.detach().float()
        # pairs that are not turned keep cos = 1, sin = 0
        self.fill = torch.tensor([1.0, 0.0], device=self.turned.device).view(
            2, 1, 1, 1, 1, 1
        )

    def _phase(self, x: torch.Tensor, grp) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal (cos, sin) of shape (B, S, H, V, head_dim), float32, with no future leakage.

        The real and the imaginary part are carried in one stacked tensor (sin with its sign flipped: negation is
        exact through products and running sums)."""
        x_enc = x[:, :, : grp.n_enc, :]
        rms = torch.rsqrt(x_enc.pow(2).mean(-1, keepdim=True) + self.eps)
        with torch.autocast(device_type=x.device.type, enabled=False):  # float32 einsum
            u = torch.einsum(
                "bvnd,hd->bvnh", x_enc * rms, self.signal32
            )  # (B, V, N, H)
        ri = (u[None, ..., None] * grp.csm).cumsum(
            dim=3
        ) / grp.cnt  # (2, B, V, N, H, 32)
        ri[0].add_(1.0)
        sq = ri * ri
        r2 = sq[0] + sq[1]
        inv = torch.rsqrt(r2.clamp_min(1e-12))
        ci = ri * inv
        cond = torch.stack(((r2 > 0) & self.turned, self.turned.expand_as(r2)))
        ci = torch.where(cond, ci, self.fill)
        full = ci.index_select(3, grp.full_idx).permute(0, 1, 3, 4, 2, 5)
        full = torch.cat((full, full), dim=-1)  # (2, B, S, H, V, head_dim)
        return full[0], full[1]

    def forward_v1(self, x: torch.Tensor) -> torch.Tensor:
        """A single variate: only the gated value projection (`apply_v1_self`)."""
        b, v, s, d = x.shape
        xs = x.permute(0, 2, 1, 3).contiguous()
        h_in = self.norm(xs)
        val = self.qkv(h_in).view(b, s, 1, 3, d)[..., 2, :]
        gated = val * torch.sigmoid(self.gate(h_in))
        return (xs + self.out_proj(gated)).permute(0, 2, 1, 3).contiguous()

    def forward(self, x: torch.Tensor, grp) -> torch.Tensor:
        b, v, s, d = x.shape  # x: (B, V, S, D) float32, V > 1
        nh, hd = self.num_heads, self.head_dim
        cos, sin = self._phase(x, grp)
        xs = x.permute(0, 2, 1, 3).contiguous()  # (B, S, V, D)
        h_in = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + self.eps)
        h_lo = _mul_to(h_in, self.norm_w, self.ld)
        if self.merged:
            qg = F.linear(h_lo, self.qkvg_w)
            qkv = qg[..., : 3 * d].view(b, s, v, 3, nh, hd)
            gate = qg[..., 3 * d :]
        else:
            qkv = F.linear(h_lo, self.qkv_w).view(b, s, v, 3, nh, hd)
            gate = F.linear(h_lo, self.gate_w)
        qk = qkv[:, :, :, :2].float()  # q and k together
        qk = _mul_to(
            qk, torch.rsqrt(qk.pow(2).mean(-1, keepdim=True) + self.eps), qkv.dtype
        )
        qk = (qk * self.qk_w).permute(3, 0, 1, 4, 2, 5)  # (2, B, S, H, V, hd)
        half = hd // 2
        first = qk * cos
        second = torch.cat((-qk[..., half:], qk[..., :half]), dim=-1) * sin
        if self.merged:
            # the sum writes the bf16 tensor (in the layout the cast would give): one kernel fewer
            qk = torch.add(first, second, out=torch.empty_like(first, dtype=self.ld))
        else:
            qk = first + second
        qk = qk.reshape(2, b * s, nh, v, hd)
        val = qkv[:, :, :, 2].permute(0, 1, 3, 2, 4).reshape(b * s, nh, v, hd)
        attended = F.scaled_dot_product_attention(
            qk[0], qk[1], val, attn_mask=grp.vmask
        )
        attended = (
            attended.reshape(b, s, nh, v, hd)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(b, s, v, d)
        )
        gated = attended * torch.sigmoid(gate)
        return (xs + F.linear(gated, self.out_w)).permute(0, 2, 1, 3).contiguous()


class BasinTinyBlock(nn.Module):
    def __init__(self, cfg: BasinTinyConfig, layer_idx: int):
        super().__init__()
        self.time_attn = PartialRoPETimeAttention(cfg, layer_idx)
        # When enc_only_group=True, place GroupAttn on layers 0, 2, 4, 6, 8, 10 so ALL 6 group layers
        # feed into subsequent TimeAttn layers (zero wasted GroupAttn on final layer 11!).
        if cfg.use_enc_only_group:
            self.has_group = cfg.group_every > 0 and (layer_idx % cfg.group_every == 0)
        else:
            self.has_group = cfg.group_every > 0 and (
                (layer_idx + 1) % cfg.group_every == 0
            )
        self.group_attn = (
            CausalSeriesPhaseGroupAttention(cfg) if self.has_group else None
        )
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self, x, cos, sin, time_mask, logn_scale, v_first, grp, alpha_v_first=None
    ):
        b, v, s, d = x.shape
        flat, v_first = self.time_attn.forward(
            x.view(b * v, s, d), cos, sin, time_mask, logn_scale, v_first, alpha_v_first
        )
        x = flat.view(b, v, s, d)
        if self.group_attn is not None:
            x = (
                self.group_attn.forward(x, grp)
                if v > 1
                else self.group_attn.forward_v1(x)
            )
        return self.ffn.forward(x), v_first


class SurgicalCopyTrend(nn.Module):
    def __init__(
        self,
        d_model: int,
        horizon: int = 112,
        n_quantiles: int = 41,
        median_idx: int = 20,
        sharpness=(15.0, 120.0, 1000.0),
        mv_sharpness=(25.0, 250.0),
        hidden: int = 192,
        analog_dropout: float = 0.50,
        use_quad_trend: bool = False,
        safe_quad_trend: bool = False,
    ):
        super().__init__()
        self.horizon = horizon
        self.n_q = n_quantiles
        self.median_idx = median_idx
        self.sharp = tuple(sharpness)
        self.mv_sharp = tuple(mv_sharpness)
        self.analog_dropout = analog_dropout
        self.safe_quad_trend = safe_quad_trend
        self.use_quad_trend = bool(use_quad_trend or safe_quad_trend)
        self.patch = 16  # internal 16-step readout blocks (7 blocks = 112 steps, independent of Transformer patch_size!)
        self.leads = horizon // self.patch
        assert self.leads * self.patch == horizon  # nosec B101 - shape and argument checks during research runs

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

        # Candidates (8 total):
        # 0: base Transformer (in asinh space)
        # 1..3: univariate rel_u (3 sharpnesses)
        # 4:    univariate abs_u (sharpest only)
        # 5..6: multivariate rel_mv (2 sharpnesses)
        # 7..8: un-choked local trends (tr32, tr128_damp)
        self.n_u_rel = len(self.sharp)  # 3
        self.n_u_abs = 1  # 1
        self.n_mv = len(self.mv_sharp)  # 2
        self.n_tr = (
            3 if self.use_quad_trend else 2
        )  # tr32, tr128_damp (+ optional un-choked quad128!)
        self.n_cands = 1 + self.n_u_rel + self.n_u_abs + self.n_mv + self.n_tr

        p = self.patch
        tr_conf_dim = 7 if self.use_quad_trend else 5
        in_dim = (
            48
            + 12
            + p
            + (self.n_u_rel + self.n_u_abs) * p
            + self.n_u_rel * p
            + self.n_u_rel * 4
            + self.n_mv * p
            + self.n_mv * p
            + self.n_mv * 4
            + self.n_tr * p
            + tr_conf_dim
            + 2
            + 3
        )
        self.state_proj = nn.Linear(d_model, 48)
        self.lead_emb = nn.Embedding(self.leads, 12)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.mix_logits = nn.Linear(hidden, self.n_cands * p)
        self.narrow_gate = nn.Linear(hidden, p)
        self._tc = _Cache()  # trend constants per context length
        self._wc = _Cache(24)  # pattern-lookup constants per context length
        self._tk: dict = {}  # mixing constants per device
        self._kc = _Cache(256)  # layout-dependent constants
        self.ld = torch.float32

    def prepare(self, ld: torch.dtype):
        """Linear layers in the dtype they run in (autocast casts them on every call otherwise)."""
        self.ld = ld
        for name, lin in (
            ("state", self.state_proj),
            ("m0", self.mlp[0]),
            ("m1", self.mlp[2]),
            ("mix", self.mix_logits),
            ("nar", self.narrow_gate),
        ):
            setattr(self, f"w_{name}", lin.weight.detach().to(ld))
            setattr(self, f"b_{name}", lin.bias.detach().to(ld))

    def _wconsts(self, steps: int, device: torch.device) -> SimpleNamespace:
        """Index tensors and constants of the pattern lookup that depend only on the number of context steps."""
        key = (steps, device)
        c = self._wc.get(key)
        if c is not None:
            return c
        s = steps + 1
        p, leads = self.patch, self.leads
        pos = torch.arange(s, device=device)
        spans = [span for _, span in LOG_LAYOUT]
        # row k of the pooled means starts at k * s; every window element reads one of them, or element 0 (which is
        # exactly zero for every span) where the window starts before the first step
        s_idx = pos[:, None]
        parts, start = [], 0
        for k, (count, span) in enumerate(LOG_LAYOUT):
            reach = start + span * (count - 1)
            raw = s_idx + span * torch.arange(count, device=device)[None, :] - reach
            parts.append(torch.where(raw >= 0, k * s + raw, torch.zeros_like(raw)))
            start += count * span
        c = SimpleNamespace(
            s=s,
            zcol={},
            pos=pos,
            first_by_span={span: (pos - span).clamp_min(0) for span in spans},
            first=torch.cat([(pos - span).clamp_min(0) for span in spans]),
            half=torch.tensor(
                [span / 2.0 for span in spans], dtype=torch.float32, device=device
            ).view(1, len(spans), 1),
            gidx=torch.cat(parts, dim=-1).reshape(-1),
            pos_ge_p=(pos[None, :] >= p),
            back=(steps - pos).float(),
            lead_end=(
                pos[None, :] + (torch.arange(1, leads + 1, device=device) * p)[:, None]
            )
            <= steps,
        )
        self._wc[key] = c
        return c

    def _log_windows_unfold(self, y, obs_f, patch: int, c: SimpleNamespace):
        """CPU form of `_log_windows`: padded views and unfolds, one copy at the end (a gather is 9x slower on CPU)."""
        rows, steps = y.shape
        zero = torch.zeros(rows, 1, dtype=torch.float64, device=y.device)
        total = torch.cat((zero, y.double().cumsum(1)), 1)
        number = torch.cat((zero, obs_f.double().cumsum(1)), 1)

        def pooled(span: int):
            first = c.first_by_span[span]
            cnt = number - number[:, first]
            return ((total - total[:, first]) / cnt.clamp_min(1.0)).float(), cnt.float()

        vals, masks, start = [], [], 0
        level = recent = None
        for count, span in LOG_LAYOUT:
            mean, seen = pooled(span)
            if (
                span == patch
            ):  # the pooling over `patch` steps is the one of this resolution
                level, recent = mean, seen
            seen = (seen >= span / 2.0).float()
            reach, size = start + span * (count - 1), span * (count - 1) + 1
            vals.append(
                F.pad(mean, (reach, 0)).unfold(1, size, 1)[:, : steps + 1, ::span]
            )
            masks.append(
                F.pad(seen, (reach, 0)).unfold(1, size, 1)[:, : steps + 1, ::span]
            )
            start += count * span
        return torch.cat(vals, -1), torch.cat(masks, -1), level, recent

    def _log_windows(self, y: torch.Tensor, obs_f: torch.Tensor, patch: int):
        """Log-spaced multi-resolution windows of the history. All three resolutions are pooled at once and the
        (steps+1, 160) window matrix is one gather from the pooled means (same values as the pad/unfold version)."""
        rows, steps = y.shape
        c = self._wconsts(steps, y.device)
        if self.ld == torch.float32:
            return self._log_windows_unfold(y, obs_f, patch, c)
        s = c.s
        n_sp = len(LOG_LAYOUT)
        # running sums and counts (float64), with a leading zero column
        zc = c.zcol.get(rows)
        if zc is None:
            zc = c.zcol[rows] = torch.zeros(
                rows, 1, dtype=torch.float64, device=y.device
            )
        # two scans of (R, steps), as in the research code: one scan of the stacked (2, R, steps) tensor can pick another
        # algorithm for large inputs and add in another order (found on a batched call with 50 rows of 1,663 steps)
        tn = torch.stack(
            (
                torch.cat((zc, y.double().cumsum(dim=-1)), dim=-1),
                torch.cat((zc, obs_f.double().cumsum(dim=-1)), dim=-1),
            )
        )  # (2, R, S)
        d = tn[:, :, None, :] - tn.index_select(2, c.first).view(2, rows, n_sp, s)
        cnt = d[1]  # (R, 3, S)
        mean = (d[0] / cnt.clamp_min(1.0)).float()
        cnt_f = cnt.float()
        seen = (cnt_f >= c.half).float()
        both = torch.stack((mean.view(rows, n_sp * s), seen.view(rows, n_sp * s)))
        win = both.index_select(2, c.gidx).view(2, rows, s, -1)
        # the pooling over `patch` steps is the one of the last resolution
        assert LOG_LAYOUT[-1][1] == patch  # nosec B101
        return win[0], win[1], mean[:, -1], cnt_f[:, -1]

    @torch.no_grad()
    def _pattern_distances(self, y: torch.Tensor, obs_f: torch.Tensor):
        rows, steps = y.shape
        p = self.patch
        c = self._wconsts(steps, y.device)
        ld = self.ld
        windows, mask, level, recent = self._log_windows(y, obs_f, p)
        f = (windows - level[..., None]) * mask

        g = f[:, -1:, :]
        weighted = mask[:, -1:, :] * self.lag_weights
        key_mask = mask.transpose(1, 2).contiguous()
        f_t = f.transpose(1, 2).contiguous()
        # the matmuls run in the linear dtype; every operand is cast once (autocast cast each use again)
        w_lo, km_lo = weighted.to(ld), key_mask.to(ld)
        shared = w_lo @ km_lo

        fill = self.fill_val
        g2 = g.square()
        own = weighted * g2
        own_sum = own.sum(-1, keepdim=True)
        own_km = own.to(ld) @ km_lo
        lacking = own_sum - own_km
        everything = weighted.sum(-1, keepdim=True)
        dist = (
            w_lo @ _square_to(f_t, ld)
            - _mul_to(weighted * g, 2.0, ld) @ f_t.to(ld)
            + own_km
            + fill * lacking
        ) / (shared + fill * (everything - shared)).clamp_min(1e-6)
        energy = own_sum / everything.clamp_min(1e-6)
        floor = energy + 1e-4
        relative = (dist.clamp_min(0.0) / floor).squeeze(1)

        enough = 0.02 * everything.view(rows)
        usable = (
            (shared.squeeze(1) >= enough[:, None])
            & (recent >= 1.0)
            & c.pos_ge_p
            & (recent[:, -1:] >= 1.0)
        )

        level_at = level[:, -1:]
        extra = (level - level_at).square() / floor.squeeze(-1)
        return relative, extra, level, recent, usable, f, mask, key_mask, f_t

    @torch.no_grad()
    def _prep_readout_cache(self, y: torch.Tensor, obs_f: torch.Tensor):
        rows, steps = y.shape
        c = self._wconsts(steps, y.device)
        p, leads = self.patch, self.leads
        ahead = F.pad(y, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_obs = F.pad(obs_f, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_p = ahead.view(rows, c.s, leads, p)
        complete = (ahead_obs.view(rows, c.s, leads, p).sum(dim=-1) == p).permute(
            0, 2, 1
        )
        return ahead, ahead_p, complete, c.lead_end, c.back

    @torch.no_grad()
    def _readout_shared(self, cache, level, usable) -> SimpleNamespace:
        """The parts of the analog read-out that do not depend on the candidate (shared by both read-out calls)."""
        ahead, ahead_p, complete, lead_end, back = cache
        ld = self.ld
        ok = usable[:, None, :] & complete & lead_end[None, :, :]
        moved = ahead_p - level[:, :, None, None]
        return SimpleNamespace(
            valid=ok.any(dim=-1),
            not_ok=~ok[:, :, None, :],
            moved_lo=moved.to(ld),
            moved2_lo=moved.square().to(ld),
            level_lo=level.to(ld),
            back_lo=back.to(ld),
        )

    @torch.no_grad()
    def _readout_all(self, cache, scored, level, usable, sharp, shared=None):
        """Analog read-out for K candidates at once (the three univariate or the two multivariate sharpnesses).

        scored: (R, K, S) match scores per candidate; returns what the research code's `_readout_analog` returns."""
        ahead, ahead_p, complete, lead_end, back = cache
        rows, s, leads, p = ahead_p.shape
        k_cnt = scored.shape[1]
        ld = self.ld
        level_at = level[:, -1:]
        if shared is None:
            shared = self._readout_shared(cache, level, usable)
        valid = shared.valid

        scored_lk = scored[:, None, :, :].expand(rows, leads, k_cnt, s)
        masked = scored_lk.masked_fill(shared.not_ok, 1e9)
        nearest = masked.min(dim=-1, keepdim=True).values
        wt = (
            torch.softmax(-sharp[None, None, :, None] * (masked - nearest), dim=-1)
            * valid[:, :, None, None].float()
        )
        wt_lo = wt.to(ld)  # one cast for the four contractions that read it

        first = torch.einsum("rlks,rslp->rlkp", wt_lo, shared.moved_lo)
        second = torch.einsum("rlks,rslp->rlkp", wt_lo, shared.moved2_lo)
        base_lvl = torch.einsum("rlks,rs->rlk", wt_lo, shared.level_lo)[..., None]

        rel_out = first + level_at[:, None, None, :]
        abs_out = first + base_lvl
        spread_out = torch.log1p((second - first.square()).clamp_min(1e-10).sqrt())

        n_eff = torch.exp(-(wt * wt.clamp_min(1e-12).log()).sum(dim=-1))
        mean_score = (wt * scored_lk).sum(dim=-1)
        mean_back = torch.einsum("rlks,s->rlk", wt_lo, shared.back_lo)
        conf_out = torch.stack(
            (
                torch.log1p(mean_score),
                n_eff.log(),
                torch.log1p(mean_back / p) / 5.0,
                valid[:, :, None].expand(rows, leads, k_cnt).float(),
            ),
            dim=-1,
        )
        return rel_out, abs_out, spread_out, conf_out, valid, ahead, mean_score

    @torch.no_grad()
    def _compute_cov_coupling(
        self,
        y_bv: torch.Tensor,
        m: torch.Tensor,  # (B, V, L) float32 observed mask
        var_mask: torch.Tensor,
        valid_j_f: torch.Tensor | None = None,
    ):
        """Recent-vs-global gated cross-variate coupling (blocks decoupled switching covariates)."""
        b, v, l = y_bv.shape  # noqa: E741
        device = y_bv.device
        ld = self.ld
        if v <= 1:
            return torch.zeros(b, v, v, device=device)

        def _corr_pair(seg: torch.Tensor, m_seg: torch.Tensor):
            n_m = m_seg.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mu = (seg * m_seg).sum(dim=-1, keepdim=True) / n_m
            yc = (seg - mu) * m_seg
            ss = yc.square().sum(dim=-1, keepdim=True)
            yn = _div_to(
                yc, ss.sqrt().clamp_min(1e-6), ld
            )  # one cast for both operands
            cl = torch.bmm(yn, yn.transpose(1, 2)).abs().clamp(0.0, 1.0)
            dm = m_seg[:, :, 1:] * m_seg[:, :, :-1]
            dy = (seg[:, :, 1:] - seg[:, :, :-1]) * dm
            dmu = dy.sum(dim=-1, keepdim=True) / dm.sum(dim=-1, keepdim=True).clamp_min(
                1.0
            )
            dyc = (dy - dmu) * dm
            dyn = _div_to(
                dyc, dyc.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6), ld
            )
            cd = torch.bmm(dyn, dyn.transpose(1, 2)).abs().clamp(0.0, 1.0)
            std = (ss / n_m).sqrt().squeeze(-1)
            return cl, cd, std

        cl_g, cd_g, std_g = _corr_pair(y_bv, m)
        corr_max = torch.maximum(cl_g, cd_g)
        if l >= 128:
            if l == 128:  # the recent window is the whole history: the same numbers
                cl_r, cd_r, std_r = cl_g, cd_g, std_g
            else:
                cl_r, cd_r, std_r = _corr_pair(y_bv[:, :, -128:], m[:, :, -128:])
            cr_max = torch.maximum(cl_r, cd_r)
            cov_active = (std_r > 0.20 * std_g.clamp_min(1e-6))[:, None, :]
            corr_max = torch.where(
                cov_active,
                torch.minimum(corr_max, 0.25 * corr_max + 0.75 * cr_max),
                corr_max,
            )
        if valid_j_f is None:
            eye = torch.eye(v, dtype=torch.bool, device=device)[None]
            valid_j_f = (var_mask[:, None, :] & (~eye)).float()
        return 0.5 * (corr_max * valid_j_f).square()

    def _const(self, key, make):
        """Small constant tensors that depend on the batch layout (rows, leads...), built once per key."""
        v = self._kc.get(key)
        if v is None:
            v = self._kc[key] = make()
        return v

    def _tconsts(self, device: torch.device) -> SimpleNamespace:
        """Small constant tensors of the mixing stage, built once."""
        t = self._tk.get(device)
        if t is not None:
            return t
        t = SimpleNamespace(
            zero64=torch.zeros((), dtype=torch.float64, device=device),
            zero32=torch.zeros((), dtype=torch.float32, device=device),
            level_w5=torch.cat((self.level_weights, self.mv_level_weights)),
            sharp5=torch.cat((self.sharp_t, self.mv_sharp_t)),
            lead_w=self.lead_emb.weight.detach().float(),
        )

        self._tk[device] = t
        return t

    def _trend_consts(self, steps: int, device: torch.device) -> SimpleNamespace:
        """Constants of the trend fits that depend only on the context length (built once, same operations as before)."""
        key = (steps, device)
        c = self._tc.get(key)
        if c is not None:
            return c
        f64 = torch.float64
        w = min(128, steps)
        t_idx = torch.arange(w, device=device, dtype=f64) - (w - 1.0)
        win_masks = torch.stack(
            [(t_idx >= -(wl - 1.0)).double() for wl in (min(32, w), w)], dim=0
        )
        h_grid = torch.arange(1, self.horizon + 1, device=device, dtype=f64)[None, :]
        phi = 0.985
        h_damp = phi * (1.0 - phi**h_grid) / (1.0 - phi)
        u1 = (t_idx / max(float(w), 1.0))[None, :]
        u2 = u1 * u1
        uf = h_grid / max(float(w), 1.0)
        rs = float(w) / 64.0
        c = SimpleNamespace(
            w=w,
            r32=min(32, steps),
            idx=torch.arange(steps, device=device)[None, :],
            zero_idx=torch.zeros(1, steps, dtype=torch.long, device=device),
            zero=torch.zeros((), dtype=f64, device=device),
            one=torch.ones((), dtype=f64, device=device),
            two=torch.full((), 2.0, dtype=f64, device=device),
            t_idx=t_idx,
            win_masks=win_masks,
            h_stack=torch.stack([h_grid[0], h_damp[0]]),  # (2, 112)
            lo=torch.tensor([-2.5, -2.0], dtype=f64, device=device),
            hi=torch.tensor([2.5, 2.0], dtype=f64, device=device),
            lo_q=torch.tensor([-25.0, -12.0], dtype=f64, device=device),
            hi_q=torch.tensor([25.0, 12.0], dtype=f64, device=device),
            ua=torch.stack([u1[0], u2[0]])[:, None, :],  # (2, 1, w)
            uf=uf,
            curv_damp=torch.exp(-h_grid / 96.0),
            uf2=uf * uf,
            reg=(1e-6 * rs, 1e-3 * rs, 0.08 * rs),
        )
        if steps >= 56:
            w_sc = min(128, steps - 32)
            ts = torch.arange(w_sc, device=device, dtype=f64) - (w_sc - 1.0)
            wm_s = torch.stack(
                [(ts >= -(min(32, w_sc) - 1.0)).double(), torch.ones_like(ts)], dim=0
            )
            hg_sc = torch.arange(1, 33, device=device, dtype=f64)[None, :]
            us = (ts / max(float(w_sc), 1.0))[None, :]
            us2 = us * us
            uf_s = hg_sc / max(float(w_sc), 1.0)
            c.w_sc = w_sc
            c.ts = ts
            c.wm_s = wm_s
            c.hg_sc = hg_sc
            c.uas = torch.stack([us[0], us2[0]])[:, None, :]
            c.uf_s = uf_s
            c.uf_s2 = uf_s * uf_s
            c.reg_s = (
                1e-6 * (float(w_sc) / 64.0),
                1e-3 * (float(w_sc) / 64.0),
                0.08 * (float(w_sc) / 64.0),
            )
        # index lists of the batched 3x3 solve on the six distinct entries [a00, a01, a02, a11, a12, a22]
        c.ix1 = torch.tensor([3, 4, 1, 0, 1, 0, 4, 1, 3, 2, 0, 1], device=device)
        c.ix2 = torch.tensor([5, 2, 4, 5, 2, 3, 4, 5, 2, 2, 4, 1], device=device)
        c.ixc = torch.tensor([0, 1, 2, 1, 3, 4, 2, 4, 5], device=device)
        self._tc[key] = c
        return c

    @staticmethod
    def _solve3(v6: torch.Tensor, b: torch.Tensor, c: SimpleNamespace) -> torch.Tensor:
        """Symmetric 3x3 solve A x = b by cofactors, as _solve_3x3_sym, with the entries batched.

        v6: (R, 6) = [a00, a01, a02, a11, a12, a22]; b: (R, 3). Every output is computed with the same arithmetic in the
        same order as the unbatched version."""
        rows = v6.shape[0]
        p = v6.index_select(1, c.ix1) * v6.index_select(1, c.ix2)  # (R, 12)
        c6 = p[:, :6] - p[:, 6:]  # c00 c01 c02 c11 c12 c22
        q = v6[:, :3] * c6[:, :3]
        det = (q[:, 0] + q[:, 1]) + q[:, 2]
        ok = det.abs() > 1e-18
        inv = torch.where(ok, torch.reciprocal(torch.where(ok, det, c.one)), c.zero)
        t = c6.index_select(1, c.ixc).view(rows, 3, 3) * b[:, None, :]
        return ((t[..., 0] + t[..., 1]) + t[..., 2]) * inv[:, None]

    def _fit(self, y, m, win_masks, t_idx, ua, reg, c):
        """Two linear fits (the last 32 steps and the whole window) and the safe quadratic fit of (n, w) rows.

        Returns (ok2, b2, a2, r2_2, s0, ok_q, wy_s, coef): enough observed points per fit, slope and intercept of both
        linear fits, their R^2, the observed count, the quadratic's own gate and its three coefficients."""
        w2 = m[:, None, :] * win_masks[None]  # (n, 2, w)
        n2 = w2.sum(dim=-1, keepdim=True)
        ok2 = n2.squeeze(-1) >= 8.0
        n2c = n2.clamp_min(1.0)
        t_mu = (w2 * t_idx).sum(dim=-1, keepdim=True) / n2c
        y_mu = (w2 * y[:, None, :]).sum(dim=-1, keepdim=True) / n2c
        dt = (t_idx - t_mu) * w2
        dy = (y[:, None, :] - y_mu) * w2
        s_p = (torch.stack((dt, dt, dy)) * torch.stack((dt, dy, dy))).sum(
            dim=-1
        )  # dt.dt, dt.dy, dy.dy
        s_c = s_p.clamp_min(1e-12)
        cty = s_p[1]
        vt, vy = s_c[0], s_c[2]
        b2 = cty / vt
        a2 = y_mu.squeeze(-1) - b2 * t_mu.squeeze(-1)
        r2_2 = (cty.square() / (vt * vy)).clamp(0.0, 1.0)
        s0 = m.sum(dim=-1)
        ok_q = s0 >= 20.0
        mu12 = m[None] * ua  # m.u1, m.u2
        s12 = mu12.sum(dim=-1)
        s34 = (mu12[1][None] * ua).sum(dim=-1)  # (m.u2).u1, (m.u2).u2
        e0, e1, e2 = reg
        v6 = torch.stack(
            (s0 + e0, s12[0], s12[1], s12[1] + e1, s34[0], s34[1] + e2), dim=-1
        )
        wy = m * y
        wy_s = wy.sum(dim=-1)
        wyu = (wy[None] * ua).sum(dim=-1)
        rhs = torch.stack((wy_s, wyu[0], wyu[1]), dim=-1)
        return ok2, b2, a2, r2_2, s0, ok_q, wy_s, self._solve3(v6, rhs, c)

    @torch.no_grad()
    def _compute_unchoked_trends(
        self,
        x_raw_work: torch.Tensor,  # (R, T) float64 raw values (0 where unobserved)
        obs_work: torch.Tensor,  # (R, T) bool
        anchor_loc: torch.Tensor,  # (R,) float64
        anchor_scale: torch.Tensor,  # (R,) float64
    ):
        """Un-choked local linear (32), damped (128) and safe quadratic trends fit in raw float64 space, mapped into asinh.

        The same arithmetic as the research code with the independent pieces batched: the two regression windows, the
        three trend paths, the six cofactors of the 3x3 solves and the gate comparisons each run as one operation on a
        stacked tensor (about 140 kernels instead of 400)."""
        rows, steps = x_raw_work.shape
        leads, p = self.leads, self.patch
        c = self._trend_consts(steps, x_raw_work.device)
        w = c.w
        x, obs, loc, scale = x_raw_work, obs_work, anchor_loc, anchor_scale

        # effective scale = max(anchor scale, std of the last 32 steps)
        obs_d = obs.double()
        o32, x32 = obs_d[:, -c.r32 :], x[:, -c.r32 :]
        n32 = o32.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mu32 = (x32 * o32).sum(dim=-1, keepdim=True) / n32
        sd32 = (
            (((x32 - mu32).square() * o32).sum(dim=-1) / n32.squeeze(-1))
            .clamp_min(0.0)
            .sqrt()
        )
        sc_eff = torch.maximum(scale, sd32).clamp_min(1e-12)

        last_i = torch.where(obs, c.idx, c.zero_idx).argmax(dim=-1)
        last_raw = x.gather(1, last_i[:, None]).squeeze(1)
        has_last = obs.any(dim=-1)

        # centred raw-over-scale units around the last value
        y_u = torch.where(obs, (x - last_raw[:, None]) / sc_eff[:, None], c.zero)
        y_sub, m_sub = y_u[:, -w:], obs_d[:, -w:]

        # linear and quadratic fits of the last window, and (from 56 steps on) of the window before the 32-step hold-out;
        # with 160 steps or more both windows have 128 steps and the two sets of fits are one batched computation
        w_sc = c.w_sc if steps >= 56 else 0
        fit_main = (c.win_masks, c.t_idx, c.ua, c.reg)
        if steps >= 160:
            ys_ = y_u[:, -32 - w_sc : -32]
            ms_ = obs_d[:, -32 - w_sc : -32]
            res = self._fit(
                torch.cat((y_u[:, -w:], ys_)),
                torch.cat((obs_d[:, -w:], ms_)),
                *fit_main,
                c,
            )
            res_main = tuple(r[:rows] for r in res)
            res_sc = tuple(r[rows:] for r in res)
        else:
            res_main = self._fit(y_u[:, -w:], obs_d[:, -w:], *fit_main, c)
            res_sc = None
            if steps >= 56:
                res_sc = self._fit(
                    y_u[:, -32 - w_sc : -32],
                    obs_d[:, -32 - w_sc : -32],
                    c.wm_s,
                    c.ts,
                    c.uas,
                    c.reg_s,
                    c,
                )
        ok2, b2, a2, r2_2, s0, ok_q, wy_s, coef = res_main
        y_sub, m_sub = y_u[:, -w:], obs_d[:, -w:]

        # trend paths (linear, damped linear) in raw units
        b2c = b2.clamp(c.lo, c.hi)
        anc = torch.where(has_last[:, None], 0.5 * a2, a2)
        raw2 = (
            last_raw[:, None, None]
            + (anc[:, :, None] + b2c[:, :, None] * c.h_stack) * sc_eff[:, None, None]
        )  # (R, 2, 112)

        # safe quadratic fit of the last window: prediction and its R^2
        pred = (coef[:, 0:1] + coef[:, 1:2] * c.ua[0]) + coef[:, 2:3] * c.ua[1]
        ymu_q = wy_s[:, None] / s0.clamp_min(1.0)[:, None]
        dd = (y_sub[None] - torch.stack((pred, ymu_q.expand(rows, w)))).square() * m_sub
        ss = dd.sum(dim=-1)
        r2_q = (1.0 - ss[0] / ss[1].clamp_min(1e-12)).clamp(0.0, 1.0)
        anc_q = torch.where(has_last, 0.5 * coef[:, 0], coef[:, 0])
        cq = coef[:, 1:3].clamp(c.lo_q, c.hi_q)
        raw_q = (
            last_raw[:, None]
            + (
                (anc_q[:, None] + cq[:, 0:1] * c.uf)
                + (cq[:, 1:2] * c.curv_damp) * c.uf2
            )
            * sc_eff[:, None]
        )
        raw3 = torch.cat((raw2, raw_q[:, None]), dim=1)  # (R, 3, 112)
        z3 = torch.asinh(
            ((raw3 - loc[:, None, None]) / scale[:, None, None]).clamp(-1e5, 1e5)
        ).float()

        # 32-step hold-out self-check of the three fits
        sc_ratio = c.two.expand(rows, 2)
        sc_ratio_q = c.two.expand(rows)
        if steps >= 56:
            true_sc, obs_sc = y_u[:, -32:], obs_d[:, -32:]
            n_sc = obs_sc.sum(dim=-1).clamp_min(1.0)
            naive_sc = (
                ((true_sc - y_u[:, -33:-32]).abs() * obs_sc).sum(dim=-1) / n_sc
            ).clamp_min(1e-6)
            oks2, bs2, as2, _, _, ok_qs, _, c_qs = res_sc
            p_s = as2[:, :, None] + bs2.clamp(c.lo, c.hi)[:, :, None] * c.hg_sc
            e_s = ((p_s - true_sc[:, None, :]).abs() * obs_sc[:, None, :]).sum(
                dim=-1
            ) / n_sc[:, None]
            ratio = (e_s / naive_sc[:, None]).clamp(0.0, 10.0)
            ok_s = oks2 & (n_sc >= 8)[:, None]
            sc_ratio = torch.where(ok_s, ratio, c.two)

            cqs = c_qs[:, 1:3].clamp(c.lo_q, c.hi_q)
            p_qs = (c_qs[:, 0:1] + cqs[:, 0:1] * c.uf_s) + cqs[:, 1:2] * c.uf_s2
            e_qs = ((p_qs - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            sc_ratio_q = torch.where(
                ok_qs & (n_sc >= 8), (e_qs / naive_sc).clamp(0.0, 10.0), c.two
            )

        # gates: genuine linear structure and a hold-out error below naive (short contexts: strong R^2 instead)
        gate = ok2 & (r2_2 > 0.50)
        if steps >= 56:
            passes = gate & (sc_ratio < 0.88)
        else:
            passes = gate & ((sc_ratio < 0.88) | (r2_2 > 0.75))
        pass_q = (
            ok_q
            & (r2_q > 0.88)
            & (sc_ratio_q < 0.68)
            & (sc_ratio_q < 0.92 * sc_ratio[:, 1])
        )
        passes3 = torch.cat((passes, pass_q[:, None]), dim=1)  # (R, 3)

        tr_paths = z3.view(rows, 3, leads, p).permute(0, 2, 1, 3).contiguous()
        sc3 = torch.cat((sc_ratio, sc_ratio_q[:, None]), dim=1)
        tr_conf = torch.cat(
            (
                torch.cat((r2_2, r2_q[:, None]), dim=1).float(),
                torch.log1p(sc3).float(),
                passes3.any(dim=-1, keepdim=True).float(),
            ),
            dim=-1,
        )[:, None, :].expand(rows, leads, 7)
        return tr_paths, tr_conf, passes3[:, None, :].expand(rows, leads, 3)

    def forward(
        self,
        h_origin: torch.Tensor,  # (B, V, D) pooled/summary hidden state for this origin
        base_z_q: torch.Tensor,  # (B, V, 112, Q) monotone quantiles in causal asinh space
        x_ctx: torch.Tensor,  # (B, V, T) raw float64 context (0 where unobserved)
        obs_ctx: torch.Tensor,  # (B, V, T) bool
        anchor_loc: torch.Tensor,  # (B, V) float64
        anchor_scale: torch.Tensor,  # (B, V) float64
        var_mask: torch.Tensor,  # (B, V) bool
        valid_j_f: torch.Tensor
        | None = None,  # (B, V, V) float32, cached by the caller
    ) -> torch.Tensor:
        """Inference only: the fused forecast is computed for the target variate (the others keep the base forecast)."""
        b, v, steps = x_ctx.shape
        device = h_origin.device
        p, leads = self.patch, self.leads
        ld = self.ld
        rows = b  # target variate only
        c = self._wconsts(steps, device)
        t = self._tconsts(device)

        # the origin's exact causal asinh space
        a_cl = anchor_scale.clamp_min(1e-12)
        z_bv = torch.where(
            obs_ctx,
            torch.asinh(
                ((x_ctx - anchor_loc[..., None]) / a_cl[..., None]).clamp(-1e5, 1e5)
            ),
            t.zero64,
        ).float()
        obs_f_bv = obs_ctx.float()

        # continuous calmness gate
        xw, ow, alw, asw = x_ctx[:, 0], obs_ctx[:, 0], anchor_loc[:, 0], a_cl[:, 0]
        t16, t32 = min(16, steps), min(32, steps)
        o16, o32 = ow[:, -t16:].double(), ow[:, -t32:].double()
        n16, n32 = (
            o16.sum(dim=-1, keepdim=True).clamp_min(1.0),
            o32.sum(dim=-1, keepdim=True).clamp_min(1.0),
        )
        m16 = (xw[:, -t16:] * o16).sum(dim=-1, keepdim=True) / n16
        m32 = (xw[:, -t32:] * o32).sum(dim=-1, keepdim=True) / n32
        sd16 = (
            (((xw[:, -t16:] - m16).square() * o16).sum(dim=-1) / n16.squeeze(-1))
            .clamp_min(0.0)
            .sqrt()
        )
        sd32 = (
            (((xw[:, -t32:] - m32).square() * o32).sum(dim=-1) / n32.squeeze(-1))
            .clamp_min(0.0)
            .sqrt()
        )
        calm16 = (sd16 / asw).clamp(0.0, 10.0).float()
        calm32 = (sd32 / asw).clamp(0.0, 10.0).float()
        not_calm_plateau = calm32 >= 0.06  # blocks the calm-plateau stale-dip copy
        calm_feats = torch.stack(
            [
                calm16.clamp_max(2.0),
                calm32.clamp_max(2.0),
                torch.log1p(calm32 * 20.0) / 3.0,
            ],
            dim=-1,
        )

        w_pair = self._compute_cov_coupling(z_bv, obs_f_bv, var_mask, valid_j_f)

        # univariate and recent-gated multivariate exact pattern lookup (asinh space)
        s = steps + 1
        multi = v > 1
        rel_all, ext_all, lvl_all, _, us_all, f_all, mask_all, km_all, ft_all = (
            self._pattern_distances(
                z_bv.reshape(b * v, steps), obs_f_bv.reshape(b * v, steps)
            )
        )
        if multi:
            rel_bv = rel_all.view(b, v, s)
            ext_bv = ext_all.view(b, v, s)
            rel_u, ext_u, lvl_u = (
                rel_bv[:, 0],
                ext_bv[:, 0],
                lvl_all.view(b, v, s)[:, 0],
            )
            us_u = us_all.view(b, v, s)[:, 0]
            f_u, mask_u = (
                f_all.view(b, v, s, -1)[:, 0],
                mask_all.view(b, v, s, -1)[:, 0],
            )
            km_u, ft_u = km_all.view(b, v, -1, s)[:, 0], ft_all.view(b, v, -1, s)[:, 0]
            w_work = w_pair[:, :1, :]
            w_sum_cov = w_work.sum(dim=-1, keepdim=True)
            has_mv = (w_sum_cov.squeeze(-1) > 0.04).reshape(rows)
            # the coupled score rows (relative and extra): two products of batch B each, as in the research code (one
            # product of batch 2B can round differently in the last bits of the bf16 result: found on a batched call)
            w_lo = w_work.to(ld)
            mixed_rel = torch.bmm(w_lo, rel_bv.clamp_max(1e4).to(ld))
            mixed_ext = torch.bmm(w_lo, ext_bv.clamp_max(1e4).to(ld))
            denom = 1.0 + w_sum_cov
            rel_mv = (rel_bv[:, 0] + mixed_rel[:, 0]) / denom.squeeze(1)
            ext_mv = (ext_bv[:, 0] + mixed_ext[:, 0]) / denom.squeeze(1)
        else:
            rel_u, ext_u, lvl_u, us_u = rel_all, ext_all, lvl_all, us_all
            f_u, mask_u, km_u, ft_u = f_all, mask_all, km_all, ft_all

        z_work = z_bv[:, 0]
        obs_f_work = obs_f_bv[:, 0]
        readout_cache = self._prep_readout_cache(z_work, obs_f_work)

        # all candidate sharpnesses in one read-out
        if multi:
            rel5 = torch.cat(
                (
                    rel_u[:, None, :].expand(rows, self.n_u_rel, s),
                    rel_mv[:, None, :].expand(rows, self.n_mv, s),
                ),
                dim=1,
            )
            ext5 = torch.cat(
                (
                    ext_u[:, None, :].expand(rows, self.n_u_rel, s),
                    ext_mv[:, None, :].expand(rows, self.n_mv, s),
                ),
                dim=1,
            )
            scored = (rel5 + t.level_w5[None, :, None] * ext5).clamp(0.0, 1e6)
            sharp = t.sharp5
        else:
            scored = (
                rel_u[:, None, :]
                + self.level_weights[None, :, None] * ext_u[:, None, :]
            ).clamp(0.0, 1e6)
            sharp = self.sharp_t
        if multi:
            # Two read-outs (3 and 2 candidates), as the research code has them, not one with 5: the sums over the
            # pattern positions (`n_eff`, `mean_score`) are float32 reductions over rows of s = steps + 1 values, and
            # a row longer than 128 values is summed in an order that depends on where it sits in memory (vectorised
            # loads with an alignment prologue), so merging the candidates moves the rows and changes the last bit
            # (found on 1 of 3,058 validation forecasts). On CPU exp, log and log1p depend on the array size in the
            # same way.
            nu_ = self.n_u_rel
            shared_ro = self._readout_shared(readout_cache, lvl_u, us_u)
            first_ = self._readout_all(
                readout_cache, scored[:, :nu_], lvl_u, us_u, sharp[:nu_], shared_ro
            )
            second_ = self._readout_all(
                readout_cache, scored[:, nu_:], lvl_u, us_u, sharp[nu_:], shared_ro
            )
            rel_out_a, abs_out_a, spr_out_a, conf_out_a = (
                torch.cat((first_[i], second_[i]), dim=2) for i in range(4)
            )
            valid_raw, ahead = first_[4], first_[5]
            mean_sc = torch.cat((first_[6], second_[6]), dim=2)
        else:
            rel_out_a, abs_out_a, spr_out_a, conf_out_a, valid_raw, ahead, mean_sc = (
                self._readout_all(readout_cache, scored, lvl_u, us_u, sharp)
            )
        nu = self.n_u_rel

        # hold-out self-check of the pattern lookup (blocks jitter on i.i.d. noise)
        if steps >= 2 * self.horizon:
            q_sc = steps - self.horizon
            g_sc = f_u[:, q_sc : q_sc + 1, :]
            w_sc = mask_u[:, q_sc : q_sc + 1, :] * self.lag_weights
            km_lo = km_u.to(ld)
            w_sc_lo = w_sc.to(ld)
            sh_sc = w_sc_lo @ km_lo
            own_sc = w_sc * g_sc.square()
            own_sum = own_sc.sum(-1, keepdim=True)
            own_km = own_sc.to(ld) @ km_lo
            lack_sc = own_sum - own_km
            ev_sc = w_sc.sum(-1, keepdim=True)
            d_sc = (
                w_sc_lo @ _square_to(ft_u, ld)
                - _mul_to(w_sc * g_sc, 2.0, ld) @ ft_u.to(ld)
                + own_km
                + self.fill_val * lack_sc
            ) / (sh_sc + self.fill_val * (ev_sc - sh_sc)).clamp_min(1e-6)
            en_sc = own_sum / ev_sc.clamp_min(1e-6)
            rel_sc = (d_sc.clamp_min(0.0) / (en_sc + 1e-4)).squeeze(1)
            ok_sc = (
                (sh_sc.squeeze(1) >= 0.02 * ev_sc.squeeze(-1))
                & (c.pos[None, :] + self.horizon <= q_sc)
                & c.pos_ge_p
            )
            has_sc = ok_sc.any(dim=-1)
            best_i = rel_sc.masked_fill(~ok_sc, 1e9).argmin(dim=-1)
            ar_idx = self._const(
                ("ar", rows, device), lambda: torch.arange(rows, device=device)
            )
            pred_sc = (
                ahead[ar_idx, best_i]
                - lvl_u[ar_idx, best_i, None]
                + lvl_u[:, q_sc : q_sc + 1]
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
                    torch.where(has_sc, torch.log1p(err_sc.clamp(0, 10)), t.zero32),
                    has_sc.float(),
                ),
                dim=1,
            )
            # copy if the hold-out beats naive (< 0.90) or the sharp match is very tight (< 0.08)
            sc_pass = (has_sc & (err_sc < 0.90)) | (mean_sc[:, 0, nu - 1] < 0.08)
        else:
            # short context (< 224): only genuinely tight matches (< 0.12)
            self_check = self._const(
                ("z2", rows, device), lambda: torch.zeros(rows, 2, device=device)
            )
            sc_pass = mean_sc[:, 0, nu - 1] < 0.12
        analog_gate = (not_calm_plateau & sc_pass)[:, None]
        valid_u = valid_raw & analog_gate
        if multi:
            valid_mv = valid_raw & has_mv[:, None] & analog_gate
        else:
            valid_mv = self._const(
                ("f", rows, device),
                lambda: torch.zeros(rows, leads, dtype=torch.bool, device=device),
            )

        # safe local trends (asinh space)
        tr_paths, tr_conf, valid_tr = self._compute_unchoked_trends(xw, ow, alw, asw)

        # softmax convex mixture of the candidates in asinh space
        base_z_w = base_z_q[:, :1].reshape(rows, leads, p, self.n_q).float()
        med = base_z_w[..., self.median_idx]
        med_k = med[:, :, None, :]

        cand_valid = torch.cat(
            (
                self._const(
                    ("t", rows, device),
                    lambda: torch.ones(rows, leads, 1, dtype=torch.bool, device=device),
                ),
                valid_u[:, :, None].expand(rows, leads, self.n_u_rel + self.n_u_abs),
                valid_mv[:, :, None].expand(rows, leads, self.n_mv),
                valid_tr,
            ),
            dim=2,
        )[..., None]  # (R, 7, 10, 1)
        vall = cand_valid[:, :, 1:].float()  # validity of the 9 candidates' moves
        if multi:
            cand = torch.cat(
                (
                    rel_out_a[:, :, :nu],
                    abs_out_a[:, :, nu - 1 : nu],
                    rel_out_a[:, :, nu:],
                    tr_paths,
                ),
                dim=2,
            )
        else:
            cand = torch.cat(
                (
                    rel_out_a[:, :, :nu],
                    abs_out_a[:, :, nu - 1 : nu],
                    self._const(
                        ("zc", rows, device),
                        lambda: torch.zeros(rows, leads, self.n_mv, p, device=device),
                    ),
                    tr_paths,
                ),
                dim=2,
            )
        d_all = ((cand - med_k) * vall).clamp(-8.0, 8.0)  # (R, 7, 9, 16)
        vu, vmv = vall[:, :, :1], vall[:, :, 4:5]
        if multi:
            spr_mv, conf_mv = spr_out_a[:, :, nu:], conf_out_a[:, :, nu:]
        else:
            spr_mv = self._const(
                ("zc", rows, device),
                lambda: torch.zeros(rows, leads, self.n_mv, p, device=device),
            )
            conf_mv = self._const(
                ("zf", rows, device),
                lambda: torch.zeros(rows, leads, self.n_mv, 4, device=device),
            )

        state = F.linear(
            h_origin[:, :1].reshape(rows, -1).float().to(ld), self.w_state, self.b_state
        )[:, None, :].expand(rows, leads, 48)
        feats = torch.cat(
            [
                state,
                t.lead_w[None].expand(rows, leads, 12),
                med.clamp(-10.0, 10.0),
                d_all[:, :, :nu].flatten(2),
                d_all[:, :, nu : nu + 1].flatten(2),
                (spr_out_a[:, :, :nu] * vu).flatten(2),
                conf_out_a[:, :, :nu].flatten(2),
                d_all[:, :, nu + 1 : nu + 1 + self.n_mv].flatten(2),
                (spr_mv * vmv).flatten(2),
                conf_mv.flatten(2),
                d_all[:, :, nu + 1 + self.n_mv :].flatten(2),
                tr_conf,
                self_check[:, None, :].expand(rows, leads, 2),
                calm_feats[:, None, :].expand(rows, leads, 3),
            ],
            dim=-1,
        )
        hid = F.silu(
            F.linear(
                F.silu(F.linear(feats.to(ld), self.w_m0, self.b_m0)),
                self.w_m1,
                self.b_m1,
            )
        )
        logits = F.linear(hid, self.w_mix, self.b_mix).view(
            rows, leads, self.n_cands, p
        )
        logits = logits.masked_fill(~cand_valid, -1e9)
        w_mix = torch.softmax(logits, dim=2)

        o1 = 1
        o2 = o1 + self.n_u_rel
        o3 = o2 + self.n_u_abs
        o4 = o3 + self.n_mv
        o5 = o4 + self.n_tr
        wd = w_mix[:, :, 1:] * d_all  # (R, 7, 9, 16)
        move = (
            wd[:, :, : o2 - o1].sum(dim=2)
            + wd[:, :, o2 - o1 : o3 - o1].sum(dim=2)
            + wd[:, :, o3 - o1 : o4 - o1].sum(dim=2)
            + wd[:, :, o4 - o1 : o5 - o1].sum(dim=2)
        )

        any_active = (valid_u | valid_mv | valid_tr.any(dim=-1)).float()[:, :, None]
        g_nar = torch.sigmoid(F.linear(hid, self.w_nar, self.b_nar)).view(
            rows, leads, p
        )
        narrow = (any_active * g_nar)[..., None] * 0.80
        fused_z = (
            base_z_w + move[..., None] - narrow * (base_z_w - med[..., None])
        ).reshape(b, 1, self.horizon, self.n_q)

        if v == 1:
            return fused_z
        return torch.cat((fused_z, base_z_q[:, 1:]), dim=1)


class BasinTiny(nn.Module):
    def __init__(self, cfg: BasinTinyConfig = BasinTinyConfig()):
        super().__init__()
        cfg.check_supported()
        self.cfg = cfg
        p = cfg.patch_size
        self.n_out_patches = cfg.output_patches
        n_frame = 5
        self.patch_embed = ResidualMLP(4 * p + n_frame, 2 * cfg.d_model, cfg.d_model)
        self.role_embed = nn.Embedding(2, cfg.d_model)
        # forecast queries (one per output patch) and the projection of the origin's frame statistics
        self.future_queries = nn.Parameter(torch.zeros(self.n_out_patches, cfg.d_model))
        self.origin_stats_proj = ResidualMLP(n_frame, cfg.d_model, cfg.d_model)
        self.blocks = nn.ModuleList(
            [BasinTinyBlock(cfg, i) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        self.num_dense_q = len(cfg.dense_quantiles)
        self.dense_med_idx = cfg.dense_quantiles.index(0.5)

        # per future step: [g_anchor, delta_z, 40 monotone quantile increment logits] = 42 outputs
        n_per_step = 2 + (self.num_dense_q - 1)
        self.head = ResidualMLP(cfg.d_model, 2 * cfg.d_model, p * n_per_step)

        # Gaussian quantile spacing (ndtri / ln 2) of the 41 dense levels
        d_levels = torch.tensor(cfg.dense_quantiles, dtype=torch.float64)
        gaps = torch.special.ndtri(d_levels).diff() / math.log(2.0)
        dm = self.dense_med_idx
        self.register_buffer("down_w", gaps[:dm].float(), persistent=False)
        self.register_buffer("up_w", gaps[dm:].float(), persistent=False)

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

        self.surgical_copy = SurgicalCopyTrend(
            cfg.d_model,
            horizon=cfg.horizon,
            n_quantiles=self.num_dense_q,
            median_idx=self.dense_med_idx,
            use_quad_trend=cfg.use_quad_trend,
            safe_quad_trend=cfg.safe_quad_trend,
        )

    def prepare(self, device: torch.device, use_bf16: bool = True):
        """Inference set-up after the weights are loaded: weights and constants in the dtype each layer computes in."""
        self.ld = (
            torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        )
        for mlp in (self.patch_embed, self.origin_stats_proj, self.head):
            mlp.prepare(self.ld)
        self.surgical_copy.prepare(self.ld)
        for blk in self.blocks:
            blk.time_attn.prepare(self.ld)
            if blk.group_attn is not None:
                blk.group_attn.prepare(self.ld)
            blk.ffn.prepare(self.ld)
        self.final_w = self.final_norm.weight.detach()
        # value-residual gates of layers 1 ..: (L - 1, 1, H, 1, 1), so that alpha * v_first of all layers is one product
        self.alpha_all = torch.stack([blk.time_attn.alpha for blk in self.blocks[1:]])
        self.ninf = torch.tensor(float("-inf"), dtype=self.ld, device=device)
        self._plans = _Cache()  # shape-only constants per number of context patches
        self._kc = _Cache(256)  # layout-dependent constants
        self.k = SimpleNamespace(
            zero64=torch.zeros((), dtype=torch.float64, device=device),
            one64=torch.ones((), dtype=torch.float64, device=device),
            zero_long=torch.zeros((), dtype=torch.long, device=device),
        )
        self._statics = _Cache(
            64
        )  # constants per (rows, variates, patches, variate mask)

    def _const(self, key, make):
        """Small constant tensors that depend on the batch layout, built once per key."""
        v = self._kc.get(key)
        if v is None:
            v = self._kc[key] = make()
        return v

    def _plan_for(self, n_enc: int, device: torch.device) -> SimpleNamespace:
        """Everything that depends only on the number of context patches (single forecast origin at the context end)."""
        plan = self._plans.get(n_enc)
        if plan is not None:
            return plan
        hp = self.n_out_patches
        s = n_enc + hp
        struct = torch.zeros(s, s, dtype=torch.bool, device=device)
        enc_idx = torch.arange(n_enc, device=device)
        struct[:n_enc, :n_enc] = enc_idx[:, None] >= enc_idx[None, :]
        struct[n_enc:, :n_enc] = True  # decoder tokens attend to every context patch
        struct[n_enc:, n_enc:] = True  # and bidirectionally to each other
        diag = torch.eye(s, dtype=torch.bool, device=device)[None, None]
        dec_origin_idx = torch.full((hp,), n_enc - 1, device=device, dtype=torch.long)
        full_idx = torch.cat((torch.arange(n_enc, device=device), dec_origin_idx))
        pos = torch.cat(
            [
                torch.arange(n_enc, device=device, dtype=torch.float32),
                torch.arange(n_enc, n_enc + hp, device=device, dtype=torch.float32),
            ]
        )
        freqs = pos[:, None] * self.rope_inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[None, None]
        sin = emb.sin()
        # rotate-half without its minus sign: (-x2) * sin == x2 * (-sin) exactly, so the sign moves into the table
        half = sin.shape[-1] // 2
        sin = torch.cat((-sin[..., :half], sin[..., half:]), dim=-1)[None, None]
        clock = (
            torch.arange(n_enc, device=device, dtype=torch.float32)[:, None]
            * self.phase_speeds[None, :]
        )
        plan = SimpleNamespace(
            n_enc=n_enc,
            s=s,
            struct=struct[None, None],
            diag=diag,
            full_idx=full_idx,
            cos=cos,
            sin=sin,
            cs=torch.stack((clock.cos(), -clock.sin())).view(2, 1, 1, n_enc, 1, -1),
        )
        if self.ld != torch.float32:
            plan.static_bias = torch.zeros(
                1, 1, s, s, dtype=self.ld, device=device
            ).masked_fill_(~(plan.struct | diag), float("-inf"))
        self._plans[n_enc] = plan
        return plan

    def _static_for(self, b, v, n_enc, vm_np, device) -> SimpleNamespace:
        """Constants that depend on the batch layout and the variate mask, built once and reused."""
        key = (b, v, n_enc, None if vm_np is None else vm_np.tobytes())
        st = self._statics.get(key)
        if st is not None:
            return st
        plan = self._plan_for(n_enc, device)
        hp = self.n_out_patches
        s = plan.s
        roles = torch.zeros(b, v, dtype=torch.long, device=device)
        if v > 1:
            roles[:, 1:] = 1
        var_mask = (
            torch.ones(b, v, dtype=torch.bool, device=device)
            if vm_np is None
            else torch.from_numpy(vm_np).to(device)
        )
        role_emb = self.role_embed(roles)  # (B, V, D)
        st = SimpleNamespace(
            plan=plan,
            var_mask=var_mask,
            role_emb=role_emb,
            x_dec_base=self.future_queries[None, None, None, :, :]
            + role_emb[:, :, None, None, :],
            ones_dec=torch.ones(b * v, 1, 1, hp, dtype=torch.bool, device=device),
            ones_ls=torch.ones(b * v, 1, s, 1, device=device),  # the length scale of k
            valid_j_f=(
                var_mask[:, None, :]
                & ~torch.eye(v, dtype=torch.bool, device=device)[None]
            ).float(),
            gbias=_attn_bias(
                var_mask[:, None, None, None, :]
                .expand(b, s, 1, 1, v)
                .reshape(b * s, 1, 1, v),
                self.ld,
            ),
        )
        self._statics[key] = st
        return st

    def _compute_causal_patch_features(self, context: torch.Tensor):
        """Strictly causal float64 per-patch statistics and odd-symmetric features of the context."""
        cfg = self.cfg
        p = cfg.patch_size
        b, v, l_raw = context.shape
        device = context.device
        t = self.k
        max_len = cfg.max_context_patches * p
        if l_raw > max_len:
            context = context[..., -max_len:]
            l_raw = max_len
        pad_left = (-l_raw) % p
        x64 = (
            F.pad(context.double(), (pad_left, 0), value=float("nan"))
            if pad_left > 0
            else context.double()
        )
        l_pad = x64.shape[-1]
        n_enc = l_pad // p
        zcol = self._const(
            ("zcol", b, v, device),
            lambda: torch.zeros(b, v, 1, dtype=torch.float64, device=device),
        )
        fcol = self._const(
            ("fcol", b, v, device),
            lambda: torch.zeros(b, v, 1, dtype=torch.bool, device=device),
        )

        obs = torch.isfinite(x64)
        xd = torch.where(obs, x64, t.zero64)
        obs_d = obs.double()

        # exact float64 causal Welford running mean and std at every step, read at the end of each patch
        cum_w = obs_d.cumsum(dim=-1)
        den = cum_w.clamp_min(1.0)
        cum_x = (xd * obs_d).cumsum(dim=-1)
        means = cum_x / den
        shifted = torch.cat((zcol, means[..., :-1]), dim=-1)
        m2 = ((xd - shifted) * (xd - means) * obs_d).cumsum(dim=-1)
        variance = (m2 / (den - 1.0).clamp_min(1.0)).clamp_min(0.0)
        raw_scales = variance.sqrt()

        # per-patch anchor statistics at the last step of each patch: (B, V, N)
        p_loc = means.view(b, v, n_enc, p)[..., -1]
        p_raw_std = raw_scales.view(b, v, n_enc, p)[..., -1]
        p_cum_obs = cum_w.view(b, v, n_enc, p)[..., -1]

        # causal running mean absolute step
        both = obs[..., 1:] & obs[..., :-1]
        diffs = torch.where(both, xd[..., 1:] - xd[..., :-1], t.zero64)
        diffs_full = torch.cat((zcol, diffs), dim=-1)
        both_full = torch.cat((fcol, both), dim=-1)
        both_d = both_full.double()
        cum_dabs = (diffs_full.abs() * both_d).cumsum(dim=-1)
        cum_dcnt = both_d.cumsum(dim=-1)
        p_raw_mase = (cum_dabs / cum_dcnt.clamp_min(1.0)).view(b, v, n_enc, p)[..., -1]

        # 1e-12 scale floor (a constant series gets scale 1, so its values are 0)
        p_scale = torch.where(p_raw_std > 1e-12, p_raw_std, t.one64)
        p_mase = torch.where(p_raw_mase > 1e-12, p_raw_mase, p_scale)

        # last observed value up to the end of each patch
        idx = self._const(
            ("idx", l_pad, device),
            lambda: torch.arange(l_pad, device=device).view(1, 1, l_pad),
        )
        last_seen_idx = torch.where(obs, idx, t.zero_long).cummax(dim=-1).values
        last_seen_val = torch.where(cum_w > 0, xd.gather(-1, last_seen_idx), t.zero64)
        p_last_val = last_seen_val.view(b, v, n_enc, p)[..., -1]

        # within-patch statistics (strictly causal inside the patch)
        xp = xd.view(b, v, n_enc, p)
        op = obs_d.view(b, v, n_enc, p)
        np_obs = op.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_local_mean = (xp * op).sum(dim=-1, keepdim=True) / np_obs
        p_local_std = (
            (((xp - p_local_mean).square() * op).sum(dim=-1, keepdim=True) / np_obs)
            .clamp_min(0.0)
            .sqrt()
        )
        p_local_sc = torch.maximum(p_local_std.squeeze(-1), p_mase).clamp_min(1e-12)

        # the four per-step channels in patch form: (B, V, N, p)
        obs_p = obs.view(b, v, n_enc, p)
        both_p = both_full.view(b, v, n_enc, p)
        df_p = diffs_full.view(b, v, n_enc, p)
        sc_exp = p_scale[..., None]
        loc_exp = p_loc[..., None]

        val_causal = torch.where(
            obs_p,
            torch.asinh(((xp - loc_exp) / sc_exp).clamp(-1e5, 1e5)),
            t.zero64,
        ).float()
        diff_causal = torch.where(
            both_p, torch.asinh((df_p / sc_exp).clamp(-1e5, 1e5)), t.zero64
        ).float()
        val_local = torch.where(
            obs_p,
            torch.asinh(((xp - p_local_mean) / p_local_sc[..., None]).clamp(-1e5, 1e5)),
            t.zero64,
        ).float()
        obs_f = obs_p.float()

        # five causal frame-change and smoothness scalars per patch: (B, V, N, 5)
        prev_scale = torch.cat([p_scale[..., :1], p_scale[..., :-1]], dim=-1)
        prev_loc = torch.cat([p_loc[..., :1], p_loc[..., :-1]], dim=-1)
        log_scale_delta = (
            torch.log((p_scale + 1e-12) / (prev_scale + 1e-12)).clamp(-5.0, 5.0) / 3.0
        ).float()
        loc_shift = (
            torch.asinh(((p_loc - prev_loc) / (p_scale + 1e-12)).clamp(-1e4, 1e4)) / 3.0
        ).float()
        smooth_snr = (
            torch.log((p_scale + 1e-12) / (p_mase + 1e-12)).clamp(-6.0, 6.0) / 4.0
        ).float()
        calm_patch = (
            torch.log((p_local_std.squeeze(-1) + 1e-12) / (p_scale + 1e-12)).clamp(
                -6.0, 6.0
            )
            / 4.0
        ).float()
        log_n_obs = (torch.log1p(p_cum_obs) / 8.0).float()

        frame_stats = torch.stack(
            [log_scale_delta, loc_shift, smooth_snr, calm_patch, log_n_obs], dim=-1
        )  # (B, V, N, 5)
        patches = torch.cat(
            [val_causal, diff_causal, val_local, obs_f, frame_stats], dim=-1
        )  # (B, V, N, 4*p+5)
        return {
            "patches": patches,
            "frame_stats": frame_stats,
            "ctx_valid": obs_p.any(dim=-1),  # (B, V, N)
            "p_loc": p_loc,  # float64 (B, V, N)
            "p_scale": p_scale,
            "p_last_val": p_last_val,
            "x_padded": xd,  # float64 (B, V, L_pad), 0 where missing
            "obs_padded": obs,  # bool (B, V, L_pad)
            "n_enc": n_enc,
        }

    def _decode_asinh_quantiles(
        self, h_dec: torch.Tensor, z_last: torch.Tensor
    ) -> torch.Tensor:
        """h_dec: (B, V, M, H_p, D), z_last: (B, V, M) -> monotone z_quantiles: (B, V, M, horizon, 41) float32."""
        b, v, m_cnt, hp, _ = h_dec.shape
        p = self.cfg.patch_size
        n_per_step = 2 + (self.num_dense_q - 1)
        raw = self.head.forward(h_dec).float().view(b, v, m_cnt, hp * p, n_per_step)
        if hp * p > self.cfg.horizon:
            raw = raw[..., : self.cfg.horizon, :]
        g_anchor = torch.sigmoid(raw[..., 0])
        delta_z = raw[..., 1]
        q_raw = raw[..., 2:]

        z_med = g_anchor * z_last[..., None] + delta_z
        dm = self.dense_med_idx
        inc_down = F.softplus(q_raw[..., :dm]) * self.down_w
        inc_up = F.softplus(q_raw[..., dm:]) * self.up_w
        q_down = z_med[..., None] - torch.flip(
            torch.cumsum(torch.flip(inc_down, dims=[-1]), dim=-1), dims=[-1]
        )
        q_up = z_med[..., None] + torch.cumsum(inc_up, dim=-1)
        return torch.cat([q_down, z_med[..., None], q_up], dim=-1)

    @staticmethod
    def _invert_asinh(
        z_q: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        """Exact float64 sinh decode with safe clamp (-12..12 -> +/-81,377 sigma, zero inf/NaN!)."""
        raw = (
            torch.sinh(z_q.double().clamp(-12.0, 12.0)) * scale[..., None, None]
            + loc[..., None, None]
        )
        return raw.float()

    def forward(
        self,
        context: torch.Tensor,  # (B, V, L) float32, NaN = missing
        var_mask_np: np.ndarray
        | None = None,  # (B, V) bool, None = all variates present
    ) -> torch.Tensor:
        """Quantiles (B, V, 112, 9) of every variate, raw units, single forecast origin at the end of the context."""
        cfg = self.cfg
        b, v, _ = context.shape
        device = context.device
        hp = self.n_out_patches

        st = self._compute_causal_patch_features(context)
        n_enc = st["n_enc"]
        stat = self._static_for(b, v, n_enc, var_mask_np, device)
        plan = stat.plan
        s = plan.s
        rows = b * v

        # tokens: context patches, then the forecast queries of the single origin at the end of the context
        x_enc = self.patch_embed.forward(st["patches"]) + stat.role_emb[:, :, None, :]
        ori_summary = self.origin_stats_proj.forward(
            st["frame_stats"][:, :, -1:]
        )  # (B, V, 1, D)
        x_dec = stat.x_dec_base + 0.25 * ori_summary[:, :, :, None, :]
        x = torch.cat([x_enc, x_dec.reshape(b, v, hp, cfg.d_model)], dim=2)

        # masks and length scaling of the time attention
        valid = st["ctx_valid"]  # (B, V, N)
        key_valid = torch.cat((valid.view(rows, 1, 1, n_enc), stat.ones_dec), dim=-1)
        if self.ld == torch.float32:
            time_bias = (plan.struct & key_valid) | plan.diag
        else:
            time_bias = _padded_bias_buffer(rows, s, self.ld, device)
            torch.where(
                key_valid | plan.diag, plan.static_bias, self.ninf, out=time_bias
            )
        ref = float(cfg.logn_ref_time)
        cum_valid = valid.float().cumsum(dim=-1).clamp_min(1.0)
        n_eff = cum_valid.index_select(2, plan.full_idx)  # (B, V, S)
        logn_scale = (
            (1.0 + torch.log(n_eff / ref) / math.log(ref))
            .clamp(0.5, 2.0)
            .view(rows, 1, s, 1)
        )
        if self.ld != torch.float32:
            logn_scale = torch.stack((logn_scale, stat.ones_ls))  # q: the scale, k: 1.0

        grp = None
        if v > 1:
            m_ctx = valid.float()[..., None]  # (B, V, N, 1)
            grp = SimpleNamespace(
                n_enc=n_enc,
                cnt=m_ctx.cumsum(dim=2).clamp_min(1.0)[
                    None, ..., None
                ],  # (1, B, V, N, 1, 1)
                # the validity mask folded into the clock table: (u * m) * cs == u * (cs * m) for a 0/1 mask, signs
                # of zeros and NaN/inf included
                csm=plan.cs * m_ctx[None, ..., None],
                full_idx=plan.full_idx,
                vmask=stat.gbias,
            )

        v_first = None
        alpha_v_first = None
        for i, block in enumerate(self.blocks):
            x, v_first = block.forward(
                x,
                plan.cos,
                plan.sin,
                time_bias,
                logn_scale,
                v_first,
                grp,
                None if alpha_v_first is None else alpha_v_first[i - 1],
            )
            if (
                i == 0
            ):  # alpha * v_first of every later layer in one kernel (the same products, rounded alike)
                alpha_v_first = self.alpha_all * v_first

        xd = x[:, :, n_enc:, :]
        h_dec = (
            xd
            * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + self.final_norm.eps)
            * self.final_w
        ).view(b, v, 1, hp, cfg.d_model)  # (B, V, 1, hp, D)

        # origin frame (B, V, 1) in float64
        anc_loc = st["p_loc"][:, :, -1:]
        anc_scale = st["p_scale"][:, :, -1:]
        anc_last = st["p_last_val"][:, :, -1:]
        z_last = torch.asinh(
            ((anc_last - anc_loc) / anc_scale.clamp_min(1e-12)).clamp(-1e5, 1e5)
        ).float()

        base_z_last = self._decode_asinh_quantiles(h_dec, z_last)[
            :, :, -1
        ]  # (B, V, 112, 41)
        loc_last = anc_loc[:, :, -1]
        scale_last = anc_scale[:, :, -1]
        last_s_steps = n_enc * cfg.patch_size

        fused_z_last = self.surgical_copy.forward(
            h_dec[:, :, -1].mean(dim=2),  # (B, V, D)
            base_z_last,
            st["x_padded"][..., :last_s_steps],
            st["obs_padded"][..., :last_s_steps],
            loc_last,
            scale_last,
            stat.var_mask,
            stat.valid_j_f,
        )

        # the 9 reported quantiles (columns 4, 8, ..., 36 of the 41), decoded in float64, then made monotone
        if self.ld == torch.float32:
            # CPU: sinh gives (last-bit) different values for elements in the vectorised body and in the scalar tail of
            # an array, so it has to run on the same 41-wide tensor as the research code
            q9 = self._invert_asinh(fused_z_last, loc_last, scale_last)[..., 4:37:4]
        else:
            q9 = self._invert_asinh(fused_z_last[..., 4:37:4], loc_last, scale_last)
        return q9.cummax(dim=-1).values


def guard(quantiles, history, reach=REACH, hold=HOLD):
    """Quantiles [targets, steps, levels] bounded by history [targets, length].

    Missing history values are NaN; a target without any known value is left
    as it is. `hold=None` turns the hold rule off.
    """
    history = history.float()
    finite = torch.isfinite(history)
    largest = torch.finfo(torch.float32).max
    low = torch.where(finite, history, largest).amin(dim=-1)
    high = torch.where(finite, history, -largest).amax(dim=-1)
    known = finite.any(dim=-1)
    spread = high - low
    lower = low - reach * spread
    upper = high + reach * spread
    lower = torch.where(low >= 0, lower.clamp_min(0), lower)
    upper = torch.where(high <= 0, upper.clamp_max(0), upper)
    if hold and history.shape[-1] >= hold:
        tail = history[..., -hold:]
        still = torch.isfinite(tail).all(dim=-1) & (tail == tail[..., -1:]).all(dim=-1)
        lower = torch.where(still, tail[..., -1], lower)
        upper = torch.where(still, tail[..., -1], upper)
    lower = torch.where(known, lower, torch.full_like(lower, -float("inf")))
    upper = torch.where(known, upper, torch.full_like(upper, float("inf")))
    bounded = quantiles.float().clamp(lower[:, None, None], upper[:, None, None])
    return bounded.to(quantiles.dtype)


def _attn_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Attention mask in the form the fused attention kernel takes directly.

    For bf16 the boolean mask becomes an additive 0 / -inf bias whose key dimension is padded to 16 bytes and returned
    as the unpadded view. That is exactly the bias PyTorch builds from a boolean mask inside every attention call
    (six kernels there: fills, wheres, a pad and a copy); here it is built once per forward and the call is one
    kernel. float32 (CPU) keeps the boolean mask."""
    if dtype == torch.float32:
        return mask
    sk = mask.shape[-1]
    align = 16 // torch.empty((), dtype=dtype).element_size()
    buf = torch.zeros(
        *mask.shape[:-1],
        (sk + align - 1) // align * align,
        dtype=dtype,
        device=mask.device,
    )
    buf[..., :sk].masked_fill_(~mask, float("-inf"))
    return buf[..., :sk]


def _padded_bias_buffer(rows: int, s: int, dtype: torch.dtype, device) -> torch.Tensor:
    """Empty (rows, 1, s, s) bias whose key dimension is padded to 16 bytes, as the unpadded view."""
    align = 16 // torch.empty((), dtype=dtype).element_size()
    return torch.empty(
        rows, 1, s, (s + align - 1) // align * align, dtype=dtype, device=device
    )[..., :s]


def _upsample_2x_tensor(t: torch.Tensor) -> torch.Tensor:
    mid = 0.5 * (t[..., :-1] + t[..., 1:])
    out = torch.empty(
        t.shape[0], t.shape[1], 2 * t.shape[2] - 1, dtype=t.dtype, device=t.device
    )
    out[..., 0::2] = t
    out[..., 1::2] = mid
    return out


# ---------------------------------------------------------------------------------------------------------
# Forecast pipeline (the recipe behind the reported Basin-Tiny scores)
#   * every request runs as a mirror pair [+x, -x] in one batch and the quantiles are combined odd-symmetrically
#   * contexts of up to 128 steps are additionally forecast on a 2x linearly upsampled context (two more model
#     calls, the second one conditioned on the first one's forecast) and blended 50/50
#   * the forecast is bounded by the history (guard)
# ---------------------------------------------------------------------------------------------------------
UPSAMPLE_MAX_LEN = 128
UPSAMPLE_W = 0.50
GUARD_REACH = (
    4.0  # the benchmark applies the guard with reach 4 and without the hold rule
)
GUARD_HOLD = None


def _upsample_2x_np(t: np.ndarray) -> np.ndarray:
    """Linear 2x upsampling, (B, V, L) -> (B, V, 2L - 1); float32 add and an exact halving, as on the GPU."""
    mid = 0.5 * (t[..., :-1] + t[..., 1:])
    out = np.empty((t.shape[0], t.shape[1], 2 * t.shape[2] - 1), dtype=t.dtype)
    out[..., 0::2] = t
    out[..., 1::2] = mid
    return out


_STAGING: dict = {}  # one growing page-locked host buffer per transfer slot


def _staging(slot, shape) -> torch.Tensor:
    """A reusable page-locked float32 host tensor of `shape`: an upload from it returns at once (the copy is stream-ordered
    and overlaps with the launches that follow) where an upload from ordinary memory blocks for ~150 us here. Safe to reuse
    because every forecast ends with a synchronising download. One buffer per slot, grown when a request needs more."""
    n = int(np.prod(shape))
    buf = _STAGING.get(slot)
    if buf is None or buf.numel() < n:
        buf = _STAGING[slot] = torch.empty(
            max(n, 2 * (0 if buf is None else buf.numel())), dtype=torch.float32
        ).pin_memory()
    return buf[:n].view(shape)


def _mirror_pack(t: np.ndarray, device: torch.device, slot: int = 0) -> torch.Tensor:
    """[+x, -x] in one upload."""
    if device.type != "cuda":
        return torch.from_numpy(np.concatenate([t, -t], axis=0)).to(device)
    buf = _staging(("up", slot), (2 * t.shape[0], *t.shape[1:]))
    np.concatenate([t, -t], axis=0, out=buf.numpy())
    return buf.to(device, non_blocking=True)


@torch.inference_mode()
def predict_batch(
    model: nn.Module,
    ctx_np: np.ndarray,  # (B, 1, L) float32
    cov_np: np.ndarray | None,  # (B, K, L) float32 or None
    device: torch.device,
    *,
    var_mask_np: np.ndarray | None = None,  # (B, 1 + K) bool; False = variate absent
    upsample_max_len: int = UPSAMPLE_MAX_LEN,
    upsample_w: float = UPSAMPLE_W,
    use_bf16: bool = True,
) -> np.ndarray:
    """Quantiles (B, 9, 112) float32, before the guard."""
    b, _, l_len = ctx_np.shape
    inp_np = ctx_np if cov_np is None else np.concatenate([ctx_np, cov_np], axis=1)
    inp_np = np.ascontiguousarray(inp_np, dtype=np.float32)
    vm2 = (
        None
        if var_mask_np is None
        else np.tile(np.asarray(var_mask_np, dtype=bool), (2, 1))
    )
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )

    # 1. mirror pair
    pack = _mirror_pack(inp_np, device)
    with amp_ctx:
        q2 = model(pack, vm2)[:, 0]
    q = 0.5 * (q2[:b] - q2[b:].flip(dims=[-1]))

    # 2. 2x context upsampling for short contexts
    if upsample_max_len > 0 and upsample_w > 0.0 and l_len <= upsample_max_len:
        with amp_ctx:
            q1_all = model(_mirror_pack(_upsample_2x_np(inp_np), device, 1), vm2)
        q1 = 0.5 * (q1_all[:b] - q1_all[b:].flip(dims=[-1]))  # (B, V, 112, 9)
        q1_true = q1[:, :, 1::2, :]  # (B, V, 56, 9)
        med1_true = q1_true[..., 4]  # (B, V, 56)

        inp2 = torch.cat([pack[:b], med1_true], dim=-1)
        up2 = _upsample_2x_tensor(inp2)
        with amp_ctx:
            q2_all = model(torch.cat([up2, -up2], dim=0), vm2)[:, 0]
        q2 = 0.5 * (q2_all[:b] - q2_all[b:].flip(dims=[-1]))
        q2_true = q2[:, 1::2, :]  # (B, 56, 9)
        q_up = torch.cat([q1_true[:, 0], q2_true], dim=1)  # (B, 112, 9)
        q = (1.0 - upsample_w) * q + upsample_w * q_up

    q = q.cummax(dim=-1).values
    if device.type == "cuda":
        host = _staging("down", tuple(q.shape))
        host.copy_(q, non_blocking=True)
        torch.cuda.current_stream(device).synchronize()
        return host.numpy().transpose(0, 2, 1).copy()
    return q.permute(0, 2, 1).float().cpu().numpy()


def forecast_one(
    model: nn.Module, device: torch.device, ctx: np.ndarray, cov: np.ndarray | None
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


def guard_np(q: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    """Bound one request's quantiles (9, 112) by its history: `guard` with reach 4 and no hold rule, in numpy.

    The same float32 operations as `guard` (comparisons, minimum, maximum, one product and one sum per bound), so the result
    is bit-identical (tested against `guard` on random and extreme inputs); about a quarter of the time of the tensor version."""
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


def load_model(ckpt_path, device: torch.device) -> BasinTiny:
    """Load the champion checkpoint (EMA weights) as an eval-mode model on `device`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # nosec B614 - this project's own checkpoint
    assert ckpt.get("model_version") == "v9", ckpt.get("model_version")  # nosec B101
    model = BasinTiny(BasinTinyConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["state_dict"], strict=True)
    model.eval()
    model.prepare(device)
    return model
