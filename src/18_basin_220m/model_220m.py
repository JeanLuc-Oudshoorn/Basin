"""GPU-Saturated, Zero-Sync, torch.compile-Clean Basin-220M Architecture.

Preserves Basin-Tiny's exact winning `model_v9` mathematical design (Causal Float64 Welford asinh->sinh,
p=32 patching, 50% Partial RoPE, QK-RMSNorm, Value-Residual skip, sigmoid output gate, interleaved
Causal SeriesPhase Cross-Variate Attention with V=1 self-projection, 41-quantile Gaussian-spaced monotone
head, and SurgicalCopyTrend + SafeQ) while eliminating ALL CPU-bound training bottlenecks:

  1. Zero CPU-GPU syncs during training (0 `.item()`, 0 `cudaStreamSynchronize`, 0 H2D `torch.tensor` copies).
  2. Cached static `(n_enc, origins)` structural masks, RoPE tables, and SeriesPhase clocks on GPU.
  3. Built-in fused `F.rms_norm` and 100% `torch.compile`-clean Transformer + Decoder + Loss core.
  4. FP32 differentiable loss backward (keeping exact FP64 only inside `@torch.no_grad()` causal normalization
     & target `asinh` projection — avoids the 1:64 FP64 penalty on consumer RTX 4090 / 5090 / A5000 / 3090 GPUs!).
  5. Skips unused float64 `sinh` raw-space decoding during training (`return_raw=False`).
  6. Optional activation checkpointing (`grad_checkpoint=True`) to run large GPU-saturating microbatches on 24 GB cards.
  7. Fused single-kernel `FastEMA` (`torch._foreach_lerp_`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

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
EVAL_Q9_IDX_41 = (4, 8, 12, 16, 20, 24, 28, 32, 36)
LOG_LAYOUT = ((64, 1), (48, 4), (48, 16))


@dataclass(frozen=True)
class Basin220MConfig:
    patch_size: int = 32
    horizon: int = 112
    max_context_patches: int = 64  # 64 * 32 = 2,048 steps
    max_output_patches: int = 0  # 0 = ceil(horizon / patch_size); >0 enables native 2x/4x multi-horizon (e.g. 28 -> 448)
    d_model: int = 896
    num_heads: int = 14  # head_dim = 64
    d_ff: int = 2560
    num_layers: int = 16
    group_every: int = 2  # 8 Causal SeriesPhase cross-variate layers
    rope_partial_factor: float = 0.5
    rope_theta: float = 10000.0
    logn_ref_time: float = 64.0
    norm_eps: float = 1e-6
    dropout: float = 0.05
    quantiles: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    dense_quantiles: tuple[float, ...] = DENSE_QUANTILES_41
    use_surgical_copy: bool = True
    analog_dropout: float = 0.50
    safe_quad_trend: bool = True
    apply_v1_self: bool = True
    anchor_init_bias: float = 0.6
    use_logv_self_bias: bool = False
    self_bias_floor: float = 0.0
    logv_bias_scale: float = 1.0
    use_dec_cov_iso: bool = False
    use_dec_self_bias: bool = False
    dec_self_bias_init: float = 1.2
    use_causal_conv_stem: bool = False
    use_last_patch_skip: bool = False
    use_local_boundary_head: bool = False
    use_bidirectional_global: bool = False
    use_multiscale_conv_stem: bool = False
    use_lag_group_attn: bool = False

    @property
    def output_patches(self) -> int:
        return math.ceil(self.horizon / self.patch_size)


class FastRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class FastResidualMLP(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.skip = nn.Linear(in_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.fc2(self.drop(F.silu(self.fc1(x))))


class FastSwiGLU(nn.Module):
    def __init__(
        self, d_model: int, d_ff: int, dropout: float = 0.0, norm_eps: float = 1e-6
    ):
        super().__init__()
        self.norm = FastRMSNorm(d_model, norm_eps)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.w12(h).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(u) * v))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int
) -> torch.Tensor:
    xr = x[..., :rope_dim]
    xp = x[..., rope_dim:]
    xr_rot = xr * cos + _rotate_half(xr) * sin
    return torch.cat((xr_rot, xp), dim=-1)


class FastPartialRoPETimeAttention(nn.Module):
    def __init__(self, cfg: Basin220MConfig, layer_idx: int):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.rope_dim = int(self.head_dim * cfg.rope_partial_factor)
        self.norm = FastRMSNorm(cfg.d_model, cfg.norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = FastRMSNorm(self.head_dim, cfg.norm_eps)
        self.k_norm = FastRMSNorm(self.head_dim, cfg.norm_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop_p = float(cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)
        self.v_res_logit = (
            nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), -2.2))
            if layer_idx > 0
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        logn_scale: torch.Tensor,
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r, s, d = x.shape
        h_in = self.norm(x)
        q, k, v = (
            self.qkv(h_in).view(r, s, 3, self.num_heads, self.head_dim).unbind(dim=2)
        )
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        if v_first is None:
            v_first = v
        elif self.v_res_logit is not None:
            alpha = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - alpha) * v + alpha * v_first
        q = _apply_partial_rope(q, cos, sin, self.rope_dim) * logn_scale.to(q.dtype)
        k = _apply_partial_rope(k, cos, sin, self.rope_dim)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.drop_p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(r, s, d)
        gated = attended * torch.sigmoid(self.gate(h_in))
        return x + self.drop(self.out_proj(gated)), v_first


class FastCausalSeriesPhaseGroupAttention(nn.Module):
    def __init__(self, cfg: Basin220MConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.norm = FastRMSNorm(cfg.d_model, cfg.norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = FastRMSNorm(self.head_dim, cfg.norm_eps)
        self.k_norm = FastRMSNorm(self.head_dim, cfg.norm_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop_p = float(cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)
        self.signal = nn.Parameter(torch.zeros(cfg.num_heads, cfg.d_model))
        self.apply_v1_self = cfg.apply_v1_self
        self.use_logv_self_bias = cfg.use_logv_self_bias
        self.self_bias_floor = float(cfg.self_bias_floor)
        self.logv_bias_scale = float(cfg.logv_bias_scale)
        self.dec_cov_iso = cfg.use_dec_cov_iso
        self.use_dec_self_bias = cfg.use_dec_self_bias
        self.use_bidirectional_global = cfg.use_bidirectional_global
        self.use_lag_group_attn = cfg.use_lag_group_attn
        self.self_bias = (
            nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), 1.0))
            if cfg.use_logv_self_bias
            else None
        )
        # Learnable per-head decoder self-bias (configurable init: +1.2 default, +3.5 safe high-floor for v9!)
        self.dec_self_bias = (
            nn.Parameter(
                torch.full((1, cfg.num_heads, 1, 1), float(cfg.dec_self_bias_init))
            )
            if (cfg.use_dec_self_bias and not cfg.use_dec_cov_iso)
            else None
        )
        # Zero-init causal 1-patch & 2-patch cross-variate lag attention (0.0 step-0 perturbation, 100% univariate-invariant!)
        if cfg.use_lag_group_attn:
            self.lag_scale = nn.Parameter(torch.zeros(1, cfg.num_heads, 1, 1))
            self.lag_k_emb = nn.Parameter(
                torch.randn(2, cfg.num_heads, self.head_dim) * 0.02
            )
        else:
            self.lag_scale = None
            self.lag_k_emb = None
        self.eps = cfg.norm_eps
        half = self.head_dim // 2
        turned = torch.ones(half, dtype=torch.bool)
        turned[0::2] = False
        self.register_buffer("turned", turned, persistent=False)

    def _causal_phase(
        self,
        x_enc: torch.Tensor,
        ctx_mask_f: torch.Tensor,
        cnt_cum: torch.Tensor,
        dec_origin_idx: torch.Tensor,
        clock_cos: torch.Tensor,
        clock_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x_enc.float()
        rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        u = (
            F.linear(xf * rms, self.signal.float()) * ctx_mask_f[..., None]
        )  # (B, V, N, H)
        if self.use_bidirectional_global:
            tot_v = ctx_mask_f.sum(dim=2, keepdim=True).clamp_min(1.0)[..., None, None]
            re_tot = (u[..., None] * clock_cos[None, None, :, None, :]).sum(
                dim=2, keepdim=True
            )
            im_tot = -(u[..., None] * clock_sin[None, None, :, None, :]).sum(
                dim=2, keepdim=True
            )
            re = (1.0 + re_tot / tot_v).expand(-1, -1, x_enc.shape[2], -1, -1)
            im = (im_tot / tot_v).expand(-1, -1, x_enc.shape[2], -1, -1)
        else:
            re_cum = (u[..., None] * clock_cos[None, None, :, None, :]).cumsum(dim=2)
            im_cum = -(u[..., None] * clock_sin[None, None, :, None, :]).cumsum(dim=2)
            re = 1.0 + re_cum / cnt_cum
            im = im_cum / cnt_cum
        r2 = re * re + im * im
        inv = torch.rsqrt(r2.clamp_min(1e-12))
        cos_e = torch.where(
            self.turned,
            torch.where(r2 > 0.0, re * inv, torch.ones_like(re)),
            torch.ones_like(re),
        )
        sin_e = torch.where(self.turned, im * inv, torch.zeros_like(im))
        cos_d = cos_e.index_select(2, dec_origin_idx)
        sin_d = sin_e.index_select(2, dec_origin_idx)
        cos_all = torch.cat((cos_e, cos_d), dim=2)
        sin_all = torch.cat((sin_e, sin_d), dim=2)
        cos_full = torch.cat((cos_all, cos_all), dim=-1).permute(0, 2, 3, 1, 4)
        sin_full = torch.cat((sin_all, sin_all), dim=-1).permute(0, 2, 3, 1, 4)
        return cos_full.to(x_enc.dtype), sin_full.to(x_enc.dtype)

    def forward(
        self,
        x: torch.Tensor,
        ctx_mask_f: torch.Tensor,
        cnt_cum: torch.Tensor,
        vmask_grp: torch.Tensor,
        n_enc: int,
        dec_origin_idx: torch.Tensor,
        clock_cos: torch.Tensor,
        clock_sin: torch.Tensor,
        log_v: torch.Tensor | None = None,
        prev1_idx: torch.Tensor | None = None,
        prev2_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, v, s, d = x.shape
        if v == 1:
            if not self.apply_v1_self:
                return x
            h_in = self.norm(x)
            val = self.qkv(h_in).view(b, 1, s, 3, d)[..., 2, :]
            gated = val * torch.sigmoid(self.gate(h_in))
            return x + self.drop(self.out_proj(gated))

        xs = x.permute(0, 2, 1, 3)  # (B, S, V, D)
        h_in = self.norm(xs)
        q, k, val = (
            self.qkv(h_in).view(b, s, v, 3, self.num_heads, self.head_dim).unbind(dim=3)
        )
        q = self.q_norm(q).permute(0, 1, 3, 2, 4)  # (B, S, H, V, Dh)
        k = self.k_norm(k).permute(0, 1, 3, 2, 4)
        val = val.permute(0, 1, 3, 2, 4)

        cos_p, sin_p = self._causal_phase(
            x[:, :, :n_enc, :],
            ctx_mask_f,
            cnt_cum,
            dec_origin_idx,
            clock_cos,
            clock_sin,
        )
        q_rot = q * cos_p + _rotate_half(q) * sin_p
        k_rot = k * cos_p + _rotate_half(k) * sin_p
        q_2d = q_rot.reshape(b * s, self.num_heads, v, self.head_dim)
        k_2d = k_rot.reshape(b * s, self.num_heads, v, self.head_dim)
        val_2d = val.reshape(b * s, self.num_heads, v, self.head_dim)

        if self.self_bias is not None and log_v is not None:
            eye_f = torch.eye(v, dtype=q_2d.dtype, device=x.device)[None, None]
            base_bias = torch.zeros(
                (b * s, 1, v, v), dtype=q_2d.dtype, device=x.device
            ).masked_fill(~vmask_grp, -1e4)
            # When self_bias_floor == 0 and logv_bias_scale < 1.0 (v6), allow softplus(sb)-0.5 so heads can attend >50% to covariates!
            sb_base = (
                (F.softplus(self.self_bias.float()) - 0.5)
                if (self.self_bias_floor == 0.0 and self.logv_bias_scale < 0.99)
                else (F.softplus(self.self_bias.float()) + self.self_bias_floor)
            )
            if self.dec_self_bias is not None:
                is_dec = torch.arange(s, device=x.device) >= n_enc  # (S,)
                sb_enc = sb_base.view(1, 1, self.num_heads, 1, 1)
                sb_dec = self.dec_self_bias.float().view(1, 1, self.num_heads, 1, 1)
                sb_pos = (
                    torch.where(is_dec.view(1, s, 1, 1, 1), sb_dec, sb_enc)
                    .expand(b, s, self.num_heads, 1, 1)
                    .reshape(b * s, self.num_heads, 1, 1)
                )
                sb_eff = (sb_pos + log_v).to(q_2d.dtype)
            else:
                sb_eff = (sb_base + log_v).to(q_2d.dtype)
            attn_m = base_bias + eye_f * sb_eff
        else:
            attn_m = vmask_grp

        attended = F.scaled_dot_product_attention(
            q_2d,
            k_2d,
            val_2d,
            attn_mask=attn_m,
            dropout_p=self.drop_p if self.training else 0.0,
        )
        if (
            self.use_lag_group_attn
            and self.lag_scale is not None
            and prev1_idx is not None
            and prev2_idx is not None
        ):
            # Causal 1-patch & 2-patch cross-variate lag SDPA (strictly zero on univariate rows, 0.0 at step-0!)
            emb = self.lag_k_emb.to(k_rot.dtype)
            k_l1 = k_rot.index_select(1, prev1_idx) + emb[0].view(
                1, 1, self.num_heads, 1, self.head_dim
            )
            k_l2 = k_rot.index_select(1, prev2_idx) + emb[1].view(
                1, 1, self.num_heads, 1, self.head_dim
            )
            v_l1 = val.index_select(1, prev1_idx)
            v_l2 = val.index_select(1, prev2_idx)
            k_lag = torch.cat((k_l1, k_l2), dim=3).reshape(
                b * s, self.num_heads, 2 * v, self.head_dim
            )
            v_lag = torch.cat((v_l1, v_l2), dim=3).reshape(
                b * s, self.num_heads, 2 * v, self.head_dim
            )
            eye_b = torch.eye(v, dtype=torch.bool, device=x.device).view(1, 1, v, v)
            vm_other = vmask_grp & (~eye_b)
            batch_has_cov = vmask_grp[:, :, 0:1, :].sum(dim=-1, keepdim=True) > 1
            has_other = vm_other.any(dim=-1, keepdim=True) & batch_has_cov
            safe_m = torch.where(has_other, vm_other, vmask_grp)
            if self.dec_cov_iso:
                # Belt-and-suspenders: lag keys must be strictly observed encoder patches (never unobserved decoder states!)
                ok_l1 = (
                    (prev1_idx < n_enc)
                    .view(1, s, 1, 1, 1)
                    .expand(b, s, 1, 1, 1)
                    .reshape(b * s, 1, 1, 1)
                )
                ok_l2 = (
                    (prev2_idx < n_enc)
                    .view(1, s, 1, 1, 1)
                    .expand(b, s, 1, 1, 1)
                    .reshape(b * s, 1, 1, 1)
                )
                has_other = has_other & (ok_l1 | ok_l2)
                false_m = torch.zeros_like(safe_m)
                m1 = torch.where(ok_l1, safe_m, torch.where(ok_l2, false_m, vmask_grp))
                m2 = torch.where(ok_l2, safe_m, torch.where(ok_l1, false_m, vmask_grp))
                lag_mask = torch.cat((m1, m2), dim=-1)
            else:
                lag_mask = torch.cat((safe_m, safe_m), dim=-1)
            att_lag = F.scaled_dot_product_attention(
                q_2d,
                k_lag,
                v_lag,
                attn_mask=lag_mask,
                dropout_p=self.drop_p if self.training else 0.0,
            )
            attended = (
                attended
                + (
                    torch.tanh(self.lag_scale).to(attended.dtype)
                    * has_other.to(attended.dtype)
                )
                * att_lag
            )
        attended = (
            attended.view(b, s, self.num_heads, v, self.head_dim)
            .permute(0, 1, 3, 2, 4)
            .reshape(b, s, v, d)
        )
        gated = attended * torch.sigmoid(self.gate(h_in))
        return (xs + self.drop(self.out_proj(gated))).permute(0, 2, 1, 3)


class FastBasinBlock(nn.Module):
    def __init__(
        self, cfg: Basin220MConfig, layer_idx: int, grad_checkpoint: bool = False
    ):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.time_attn = FastPartialRoPETimeAttention(cfg, layer_idx)
        self.has_group = cfg.group_every > 0 and (
            (layer_idx + 1) % cfg.group_every == 0
        )
        self.group_attn = (
            FastCausalSeriesPhaseGroupAttention(cfg) if self.has_group else None
        )
        self.ffn = FastSwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout, cfg.norm_eps)

    def _forward_impl(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        time_mask: torch.Tensor,
        logn_scale: torch.Tensor,
        ctx_mask_f: torch.Tensor,
        cnt_cum: torch.Tensor,
        vmask_grp: torch.Tensor,
        n_enc: int,
        dec_origin_idx: torch.Tensor,
        v_first: torch.Tensor | None,
        clock_cos: torch.Tensor,
        clock_sin: torch.Tensor,
        log_v: torch.Tensor | None = None,
        prev1_idx: torch.Tensor | None = None,
        prev2_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, v, s, d = x.shape
        flat, v_first = self.time_attn(
            x.reshape(b * v, s, d), cos, sin, time_mask, logn_scale, v_first
        )
        x = flat.view(b, v, s, d)
        if self.group_attn is not None:
            x = self.group_attn(
                x,
                ctx_mask_f,
                cnt_cum,
                vmask_grp,
                n_enc,
                dec_origin_idx,
                clock_cos,
                clock_sin,
                log_v,
                prev1_idx,
                prev2_idx,
            )
        x = self.ffn(x)
        return x, v_first

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        time_mask: torch.Tensor,
        logn_scale: torch.Tensor,
        ctx_mask_f: torch.Tensor,
        cnt_cum: torch.Tensor,
        vmask_grp: torch.Tensor,
        n_enc: int,
        dec_origin_idx: torch.Tensor,
        v_first: torch.Tensor | None,
        clock_cos: torch.Tensor,
        clock_sin: torch.Tensor,
        log_v: torch.Tensor | None = None,
        prev1_idx: torch.Tensor | None = None,
        prev2_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.grad_checkpoint and self.training:
            return checkpoint(
                self._forward_impl,
                x,
                cos,
                sin,
                time_mask,
                logn_scale,
                ctx_mask_f,
                cnt_cum,
                vmask_grp,
                n_enc,
                dec_origin_idx,
                v_first,
                clock_cos,
                clock_sin,
                log_v,
                prev1_idx,
                prev2_idx,
                use_reentrant=False,
            )
        return self._forward_impl(
            x,
            cos,
            sin,
            time_mask,
            logn_scale,
            ctx_mask_f,
            cnt_cum,
            vmask_grp,
            n_enc,
            dec_origin_idx,
            v_first,
            clock_cos,
            clock_sin,
            log_v,
            prev1_idx,
            prev2_idx,
        )


def _solve_3x3_sym(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Closed-form Cramer/cofactor 3x3 symmetric solve (no cuSOLVER overhead, zero sync!)."""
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


class FastSurgicalCopyTrend(nn.Module):
    """Zero-sync, buffer-cached, FP32-log-window SurgicalCopyTrend + SafeQ head."""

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
        safe_quad_trend: bool = True,
    ):
        super().__init__()
        self.horizon = horizon
        self.n_q = n_quantiles
        self.median_idx = median_idx
        self.sharp = tuple(sharpness)
        self.mv_sharp = tuple(mv_sharpness)
        self.analog_dropout = analog_dropout
        self.safe_quad_trend = safe_quad_trend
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

        # Precompute fixed horizon grids once!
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
        self._step_cache: dict[tuple[int, torch.device], dict[str, torch.Tensor]] = {}

        self.n_u_rel = len(self.sharp)
        self.n_u_abs = 1
        self.n_mv = len(self.mv_sharp)
        self.n_tr = 3 if safe_quad_trend else 2
        self.n_cands = 1 + self.n_u_rel + self.n_u_abs + self.n_mv + self.n_tr

        p = self.patch
        tr_conf_dim = 7 if safe_quad_trend else 5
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
        self.reset_gates()

    def reset_gates(self):
        p = self.patch
        nn.init.zeros_(self.mix_logits.weight)
        nn.init.zeros_(self.narrow_gate.weight)
        with torch.no_grad():
            init_b = torch.tensor(
                [4.6]
                + [-1.6] * self.n_u_rel
                + [-2.8] * self.n_u_abs
                + [-1.8] * self.n_mv
                + [-2.0] * self.n_tr
            ).repeat_interleave(p)
            self.mix_logits.bias.copy_(init_b)
            self.narrow_gate.bias.fill_(-4.5)

    def _get_step_bufs(
        self, steps: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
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
                "pos": pos,
                "back": (steps - pos).float(),
                "firsts": firsts,
                "lead_end": lead_end,
                "idx_t": idx_t,
                "t_idx": t_idx,
                "win_masks": win_masks,
                "ts": ts,
                "wm_s": wm_s,
            }
            self._step_cache[key] = buf
        return buf

    @torch.no_grad()
    def _extract_features(
        self,
        x_ctx: torch.Tensor,
        obs_ctx: torch.Tensor,
        anchor_loc: torch.Tensor,
        anchor_scale: torch.Tensor,
        var_mask: torch.Tensor,
        target_only: bool,
    ):
        b, v, steps = x_ctx.shape
        device = x_ctx.device
        p, leads = self.patch, self.leads
        v_work = 1 if target_only else v
        rows = b * v_work
        S = steps + 1
        sb = self._get_step_bufs(steps, device)
        pos = sb["pos"]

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

        t16, t32 = min(16, steps), min(32, steps)
        o16, o32 = ow[:, -t16:].double(), ow[:, -t32:].double()
        n16 = o16.sum(dim=-1, keepdim=True).clamp_min(1.0)
        n32 = o32.sum(dim=-1, keepdim=True).clamp_min(1.0)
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
        not_calm_plateau = calm32 >= 0.06
        calm_feats = torch.stack(
            (
                calm16.clamp_max(2.0),
                calm32.clamp_max(2.0),
                torch.log1p(calm32 * 20.0) / 3.0,
            ),
            dim=-1,
        )

        # Log-windows in FP32 (inputs are O(1) asinh values in [-12, 12]!)
        def _pattern_distances(y_in: torch.Tensor, of_in: torch.Tensor):
            nr = y_in.shape[0]
            zero = torch.zeros(nr, 1, dtype=torch.float32, device=device)
            total = torch.cat((zero, y_in.cumsum(1)), 1)
            number = torch.cat((zero, of_in.cumsum(1)), 1)

            def pooled(span: int):
                first = sb["firsts"][span]
                cnt = number - number[:, first]
                return (total - total[:, first]) / cnt.clamp_min(1.0), cnt

            vals, masks, start = [], [], 0
            for count, span in LOG_LAYOUT:
                mean, seen = pooled(span)
                seen = (seen >= span * 0.5).float()
                reach, size = start + span * (count - 1), span * (count - 1) + 1
                vals.append(F.pad(mean, (reach, 0)).unfold(1, size, 1)[:, :S, ::span])
                masks.append(F.pad(seen, (reach, 0)).unfold(1, size, 1)[:, :S, ::span])
                start += count * span
            level, recent = pooled(p)
            windows = torch.cat(vals, -1)
            mask = torch.cat(masks, -1)
            f = (windows - level[..., None]) * mask
            g = f[:, -1:, :]
            q_mask = mask[:, -1:, :]
            weighted = q_mask * self.lag_weights
            key_mask = mask.transpose(1, 2).contiguous()
            f_t = f.transpose(1, 2).contiguous()
            shared = weighted @ key_mask
            own = weighted * g.square()
            lacking = own.sum(-1, keepdim=True) - own @ key_mask
            everything = weighted.sum(-1, keepdim=True)
            dist = (
                weighted @ f_t.square()
                - 2.0 * (weighted * g) @ f_t
                + own @ key_mask
                + self.fill_val * lacking
            ) / (shared + self.fill_val * (everything - shared)).clamp_min(1e-6)
            energy = (weighted * g.square()).sum(
                -1, keepdim=True
            ) / everything.clamp_min(1e-6)
            floor = energy + 1e-4
            relative = (dist.clamp_min(0.0) / floor).squeeze(1)
            enough = 0.02 * everything.squeeze(-1).squeeze(-1)
            usable = (
                (shared.squeeze(1) >= enough[:, None])
                & (recent >= 1.0)
                & (pos[None, :] >= p)
                & (recent[:, -1:] >= 1.0)
            )
            extra = (level - level[:, -1:]).square() / floor.squeeze(-1)
            return relative, extra, level, usable, f, mask, key_mask, f_t

        # Cross-variate coupling
        if v > 1:

            def _corr_pair(seg: torch.Tensor, ms: torch.Tensor):
                nm = ms.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mu = (seg * ms).sum(dim=-1, keepdim=True) / nm
                yc = (seg - mu) * ms
                ss = yc.square().sum(dim=-1, keepdim=True)
                yn = yc / ss.sqrt().clamp_min(1e-6)
                cl = torch.bmm(yn, yn.transpose(1, 2)).abs().clamp(0.0, 1.0)
                dm = ms[:, :, 1:] * ms[:, :, :-1]
                dy = (seg[:, :, 1:] - seg[:, :, :-1]) * dm
                dmu = dy.sum(dim=-1, keepdim=True) / dm.sum(
                    dim=-1, keepdim=True
                ).clamp_min(1.0)
                dyc = (dy - dmu) * dm
                dyn = dyc / dyc.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(
                    1e-6
                )
                cd = torch.bmm(dyn, dyn.transpose(1, 2)).abs().clamp(0.0, 1.0)
                return cl, cd, (ss / nm).sqrt().squeeze(-1)

            cl_g, cd_g, std_g = _corr_pair(z_bv, obs_f_bv)
            corr_max = torch.maximum(cl_g, cd_g)
            if steps >= 128:
                cl_r, cd_r, std_r = _corr_pair(z_bv[:, :, -128:], obs_f_bv[:, :, -128:])
                cr_max = torch.maximum(cl_r, cd_r)
                cov_active = (std_r > 0.20 * std_g.clamp_min(1e-6))[:, None, :]
                corr_max = torch.where(
                    cov_active,
                    torch.minimum(corr_max, 0.25 * corr_max + 0.75 * cr_max),
                    corr_max,
                )
            eye = torch.eye(v, dtype=torch.bool, device=device)[None]
            w_pair = 0.5 * (corr_max * (var_mask[:, None, :] & (~eye)).float()).square()

            rel_all, ext_all, lvl_all, us_all, f_all, mask_all, km_all, ft_all = (
                _pattern_distances(
                    z_bv.reshape(b * v, steps), obs_f_bv.reshape(b * v, steps)
                )
            )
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
            rel_u, ext_u, lvl_u, us_u, f_u, mask_u, km_u, ft_u = _pattern_distances(
                z_bv.reshape(rows, steps), obs_f_bv.reshape(rows, steps)
            )
            has_mv = torch.zeros(rows, dtype=torch.bool, device=device)

        z_work = z_bv[:, :v_work].reshape(rows, steps)
        of_work = obs_f_bv[:, :v_work].reshape(rows, steps)
        ahead = F.pad(z_work, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_obs = F.pad(of_work, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_p = ahead.view(rows, S, leads, p)
        complete = (ahead_obs.view(rows, S, leads, p).sum(dim=-1) == p).permute(0, 2, 1)
        lead_end = sb["lead_end"]
        back = sb["back"]

        def _readout(relative, extra, sharp_t, level_w):
            k_cnt = sharp_t.shape[0]
            ok = us_u[:, None, :] & complete & lead_end[None, :, :]
            valid = ok.any(dim=-1)
            scored = (
                relative[:, None, :] + level_w[None, :, None] * extra[:, None, :]
            ).clamp(0.0, 1e6)
            scored_lk = scored[:, None, :, :].expand(rows, leads, k_cnt, S)
            masked = scored_lk.masked_fill(~ok[:, :, None, :], 1e9)
            nearest = masked.min(dim=-1, keepdim=True).values
            wt = (
                torch.softmax(
                    -sharp_t[None, None, :, None] * (masked - nearest), dim=-1
                )
                * valid[:, :, None, None].float()
            )
            moved = ahead_p - lvl_u[:, :, None, None]
            first = torch.einsum("rlks,rslp->rlkp", wt, moved)
            second = torch.einsum("rlks,rslp->rlkp", wt, moved.square())
            base_lvl = torch.einsum("rlks,rs->rlk", wt, lvl_u)[..., None]
            rel_o = first + lvl_u[:, -1:][:, None, None, :]
            abs_o = first + base_lvl
            spr_o = torch.log1p((second - first.square()).clamp_min(1e-10).sqrt())
            n_eff = torch.exp(-(wt * wt.clamp_min(1e-12).log()).sum(dim=-1))
            mean_sc = (wt * scored_lk).sum(dim=-1)
            mean_bk = torch.einsum("rlks,s->rlk", wt, back)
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

        rel_out, abs_out, spr_out, conf_out, valid_u_raw, mean_sc_u = _readout(
            rel_u, ext_u, self.sharp_t, self.level_weights
        )

        self_check = torch.zeros(rows, 2, device=device)
        if steps >= 2 * self.horizon:
            q_sc = steps - self.horizon
            g_sc = f_u[:, q_sc : q_sc + 1, :]
            w_sc = mask_u[:, q_sc : q_sc + 1, :] * self.lag_weights
            sh_sc = w_sc @ km_u
            own_sc = w_sc * g_sc.square()
            lack_sc = own_sc.sum(-1, keepdim=True) - own_sc @ km_u
            ev_sc = w_sc.sum(-1, keepdim=True)
            d_sc = (
                w_sc @ ft_u.square()
                - 2.0 * (w_sc * g_sc) @ ft_u
                + own_sc @ km_u
                + self.fill_val * lack_sc
            ) / (sh_sc + self.fill_val * (ev_sc - sh_sc)).clamp_min(1e-6)
            en_sc = (w_sc * g_sc.square()).sum(-1, keepdim=True) / ev_sc.clamp_min(1e-6)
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
            self_check[:, 0] = torch.where(
                has_sc, torch.log1p(err_sc.clamp(0.0, 10.0)), torch.zeros_like(err_sc)
            )
            self_check[:, 1] = has_sc.float()
            sc_pass_analog = (has_sc & (err_sc < 0.90)) | (mean_sc_u[:, 0, -1] < 0.08)
        else:
            sc_pass_analog = mean_sc_u[:, 0, -1] < 0.12

        analog_gate = (not_calm_plateau & sc_pass_analog)[:, None]
        valid_u = valid_u_raw & analog_gate

        if v > 1:
            rel_mv_o, _, spr_mv_o, conf_mv_o, valid_mv_raw, _ = _readout(
                rel_mv, ext_mv, self.mv_sharp_t, self.mv_level_weights
            )
            valid_mv = valid_mv_raw & has_mv[:, None] & analog_gate
        else:
            rel_mv_o = torch.zeros(rows, leads, self.n_mv, p, device=device)
            spr_mv_o = torch.zeros(rows, leads, self.n_mv, p, device=device)
            conf_mv_o = torch.zeros(rows, leads, self.n_mv, 4, device=device)
            valid_mv = torch.zeros(rows, leads, dtype=torch.bool, device=device)

        # Un-choked local linear (32), damped (128) & SafeQ (quad128) trends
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
        r2_2 = (cty.square() / (vt * vy)).clamp(0.0, 1.0)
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

        if self.safe_quad_trend:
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
                    (wy.sum(dim=-1), (wy * u1).sum(dim=-1), (wy * u2).sum(dim=-1)),
                    dim=-1,
                ),
            )
            pred_qh = coef_q[:, 0:1] + coef_q[:, 1:2] * u1 + coef_q[:, 2:3] * u2
            ymu_q = wy.sum(dim=-1, keepdim=True) / s0.clamp_min(1.0)[:, None]
            r2_q = (
                1.0
                - ((y_sub - pred_qh).square() * m_sub).sum(dim=-1)
                / ((y_sub - ymu_q).square() * m_sub).sum(dim=-1).clamp_min(1e-12)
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
                        (
                            wys.sum(dim=-1),
                            (wys * us).sum(dim=-1),
                            (wys * us2).sum(dim=-1),
                        ),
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
                    ok_qs & (n_sc_t >= 8),
                    (e_qs / naive_sc_t).clamp(0.0, 10.0),
                    sc_ratio_q,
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
                    r2_2[:, 0].float(),
                    r2_2[:, 1].float(),
                    r2_q.float(),
                    torch.log1p(sc_ratio32).float(),
                    torch.log1p(sc_ratio128).float(),
                    torch.log1p(sc_ratio_q).float(),
                    (pass32 | pass128 | pass_q).float(),
                ),
                dim=-1,
            )[:, None, :].expand(rows, leads, 7)
        else:
            valid_tr = torch.stack((pass32, pass128), dim=1)[:, None, :].expand(
                rows, leads, 2
            )
            tr_paths = (
                torch.stack((z_tr32, z_tr128d), dim=1)
                .view(rows, 2, leads, p)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            tr_conf = torch.stack(
                (
                    r2_2[:, 0].float(),
                    r2_2[:, 1].float(),
                    torch.log1p(sc_ratio32).float(),
                    torch.log1p(sc_ratio128).float(),
                    (pass32 | pass128).float(),
                ),
                dim=-1,
            )[:, None, :].expand(rows, leads, 5)

        return (
            rel_out,
            abs_out[:, :, -1:, :],
            spr_out,
            conf_out,
            valid_u,
            rel_mv_o,
            spr_mv_o,
            conf_mv_o,
            valid_mv,
            tr_paths,
            tr_conf,
            valid_tr,
            self_check,
            calm_feats,
        )

    def forward(
        self,
        h_origin: torch.Tensor,
        base_z_q: torch.Tensor,
        x_ctx: torch.Tensor,
        obs_ctx: torch.Tensor,
        anchor_loc: torch.Tensor,
        anchor_scale: torch.Tensor,
        var_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, v, _ = x_ctx.shape
        device = h_origin.device
        p, leads = self.patch, self.leads
        target_only = (not self.training) and (v > 1)
        v_work = 1 if target_only else v
        rows = b * v_work

        (
            rel_out,
            abs_last,
            spr_out,
            conf_out,
            valid_u,
            rel_mv_o,
            spr_mv_o,
            conf_mv_o,
            valid_mv,
            tr_paths,
            tr_conf,
            valid_tr,
            self_check,
            calm_feats,
        ) = self._extract_features(
            x_ctx, obs_ctx, anchor_loc, anchor_scale, var_mask, target_only
        )

        with torch.amp.autocast(device_type=base_z_q.device.type, enabled=False):
            base_z_w = base_z_q[:, :v_work].reshape(rows, leads, p, self.n_q).float()
            med = base_z_w[..., self.median_idx]
            med_k = med[:, :, None, :]

            vu = valid_u[:, :, None, None].float()
            vmv = valid_mv[:, :, None, None].float()
            vtr = valid_tr[:, :, :, None].float()

            d_rel_u = ((rel_out - med_k) * vu).clamp(-8.0, 8.0)
            d_abs_u = ((abs_last - med_k) * vu).clamp(-8.0, 8.0)
            d_rel_mv = ((rel_mv_o - med_k) * vmv).clamp(-8.0, 8.0)
            d_tr = ((tr_paths - med_k) * vtr).clamp(-8.0, 8.0)

            state = self.state_proj(h_origin[:, :v_work].reshape(rows, -1).float())[
                :, None, :
            ].expand(rows, leads, 48)
            lead_e = self.lead_emb.weight.float()[None].expand(rows, leads, 12)
            sc_e = self_check[:, None, :].expand(rows, leads, 2)
            cf_e = calm_feats[:, None, :].expand(rows, leads, 3)

            feats = torch.cat(
                (
                    state,
                    lead_e,
                    med.clamp(-10.0, 10.0),
                    d_rel_u.flatten(2),
                    d_abs_u.flatten(2),
                    (spr_out * vu).flatten(2),
                    conf_out.flatten(2),
                    d_rel_mv.flatten(2),
                    (spr_mv_o * vmv).flatten(2),
                    conf_mv_o.flatten(2),
                    d_tr.flatten(2),
                    tr_conf,
                    sc_e,
                    cf_e,
                ),
                dim=-1,
            )
            hid = F.dropout(self.mlp(feats), p=0.10, training=self.training)
            logits = self.mix_logits(hid).view(rows, leads, self.n_cands, p)
            cand_valid = torch.cat(
                (
                    torch.ones(rows, leads, 1, device=device, dtype=torch.bool),
                    valid_u[:, :, None].expand(
                        rows, leads, self.n_u_rel + self.n_u_abs
                    ),
                    valid_mv[:, :, None].expand(rows, leads, self.n_mv),
                    valid_tr,
                ),
                dim=2,
            )[..., None]
            logits = logits.masked_fill(~cand_valid, -1e9)
            w_mix = torch.softmax(logits, dim=2)

            o1 = 1
            o2 = o1 + self.n_u_rel
            o3 = o2 + self.n_u_abs
            o4 = o3 + self.n_mv
            o5 = o4 + self.n_tr
            move = (
                (w_mix[:, :, o1:o2, :] * d_rel_u).sum(dim=2)
                + (w_mix[:, :, o2:o3, :] * d_abs_u).sum(dim=2)
                + (w_mix[:, :, o3:o4, :] * d_rel_mv).sum(dim=2)
                + (w_mix[:, :, o4:o5, :] * d_tr).sum(dim=2)
            )

            if self.training and self.analog_dropout > 0.0:
                keep = (
                    (torch.rand(b, 1, 1, 1, device=device) >= self.analog_dropout)
                    .expand(b, v_work, leads, p)
                    .reshape(rows, leads, p)
                    .float()
                )
                move = move * keep
                nar_keep = keep
            else:
                nar_keep = 1.0

            any_active = (valid_u | valid_mv | valid_tr.any(dim=-1)).float()[:, :, None]
            g_nar = torch.sigmoid(self.narrow_gate(hid)).view(rows, leads, p)
            narrow = (any_active * g_nar * nar_keep)[..., None] * 0.80
            fused_z = (
                base_z_w + move[..., None] - narrow * (base_z_w - med[..., None])
            ).reshape(b, v_work, self.horizon, self.n_q)

        if target_only:
            out = base_z_q.clone()
            out[:, :1] = fused_z.to(base_z_q.dtype)
            return out
        return fused_z.to(base_z_q.dtype)


class LocalBoundaryHead(nn.Module):
    """Scale-decoupled local-step-scale boundary head for h=1..32 (zero-jump exact x_last anchor).

    Solves the global-asinh precision collapse on high-SNR series (glob_std >> local_step_mae)
    by operating directly on locally-normalized lags `(x[-32:] - x_last) / s_loc` fused with
    the Transformer's first decoder token `h_dec[..., 0, :]`.
    """

    def __init__(
        self, d_model: int, n_steps: int = 32, hidden: int = 512, dropout: float = 0.05
    ):
        super().__init__()
        self.n_steps = n_steps
        self.conv3 = nn.Conv1d(3, 32, kernel_size=3, padding=0)
        self.conv7 = nn.Conv1d(3, 32, kernel_size=7, padding=0)
        self.conv15 = nn.Conv1d(3, 32, kernel_size=15, padding=0)
        # 96*4 (last 4 steps of multi-scale conv) + 96*2 (mean of last 8 & all 32) = 576
        self.loc_proj = nn.Linear(96 * 6, 256)
        self.ctx_norm = FastRMSNorm(d_model)
        self.ctx_proj = nn.Linear(d_model, 256)
        # [loc_feat (256), ctx_feat (256), raw last-16 ch0+ch1 (32), scale_feats (3)] = 547
        in_dim = 256 + 256 + 32 + 3
        self.fc1 = nn.Linear(in_dim, hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, n_steps * 3)

        # Horizon taper: 1.0 on h=1..12, smooth half-cosine decay to 0.0 over h=13..32
        t = torch.arange(n_steps, dtype=torch.float32)
        taper = torch.ones(n_steps, dtype=torch.float32)
        decay_mask = t >= 12.0
        taper[decay_mask] = 0.5 * (
            1.0 + torch.cos(math.pi * (t[decay_mask] - 11.0) / float(n_steps - 11))
        )
        self.register_buffer("taper", taper, persistent=False)
        self.reset_output_head()

    def reset_output_head(self) -> None:
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        with torch.no_grad():
            # [raw_dy (0..31), gate_logit (32..63), spread_logit (64..95)]
            # Start gate gently open (sigmoid(-3.0) ~= 0.047) for non-zero warm-start gradients & near-zero step-0 perturbation
            self.fc2.bias[self.n_steps : 2 * self.n_steps].fill_(-3.0)

    def forward(
        self,
        u_loc: torch.Tensor,  # (B, V, M, 3, 32) float32
        ratio_loc: torch.Tensor,  # (B, V, M) float32 = s_loc / anc_scale
        z_last: torch.Tensor,  # (B, V, M) float32
        h_dec0: torch.Tensor,  # (B, V, M, d_model)
        base_z_all: torch.Tensor,  # (B, V, M, H, Q) float32
        med_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, v, m, _, k = u_loc.shape
        n = b * v * m
        u_flat = u_loc.reshape(n, 3, k).to(self.conv3.weight.dtype)
        c3 = F.silu(self.conv3(F.pad(u_flat, (2, 0))))
        c7 = F.silu(self.conv7(F.pad(u_flat, (6, 0))))
        c15 = F.silu(self.conv15(F.pad(u_flat, (14, 0))))
        c_all = torch.cat((c3, c7, c15), dim=1)  # (N, 96, 32)
        feat_cat = torch.cat(
            (
                c_all[:, :, -4:].reshape(n, 96 * 4),
                c_all[:, :, -8:].mean(dim=-1),
                c_all.mean(dim=-1),
            ),
            dim=-1,
        )
        loc_feat = F.silu(self.loc_proj(feat_cat))
        ctx_feat = F.silu(self.ctx_proj(self.ctx_norm(h_dec0.reshape(n, -1))))
        raw_lags = u_flat[:, :2, -16:].reshape(n, 32)
        rl_f = ratio_loc.reshape(n, 1).float().clamp(1e-6, 1.0)
        zl_f = z_last.reshape(n, 1).float().clamp(-10.0, 10.0)
        sc_feat = torch.cat(
            (
                (-torch.log(rl_f)).clamp(0.0, 12.0) / 4.0,
                torch.log1p(zl_f.abs()),
                zl_f / 3.0,
            ),
            dim=-1,
        ).to(loc_feat.dtype)

        inp = torch.cat((loc_feat, ctx_feat, raw_lags, sc_feat), dim=-1)
        g1, g2 = self.fc1(inp).chunk(2, dim=-1)
        out3 = (
            self.fc2(self.drop(F.silu(g1) * g2)).float().view(b, v, m, 3, self.n_steps)
        )
        raw_dy = out3[:, :, :, 0, :]  # (B, V, M, 32) in asinh(Δy / s_loc) space
        gate_logit = out3[:, :, :, 1, :]
        spread_logit = out3[:, :, :, 2, :]

        # Strict FP32 zero-cancellation local-step-scale blend (never quantized by BF16!)
        with torch.amp.autocast(device_type=base_z_all.device.type, enabled=False):
            delta_y_loc = torch.sinh(raw_dy.clamp(-6.0, 6.0))
            rl_e = ratio_loc.float().clamp(1e-6, 1.0)[..., None]
            zl_e = z_last.float().clamp(-10.0, 10.0)[..., None]
            z_loc = torch.asinh(
                (torch.sinh(zl_e) + delta_y_loc * rl_e).clamp(-1e5, 1e5)
            )

            taper = self.taper.view(1, 1, 1, self.n_steps)
            w_loc = torch.sigmoid(gate_logit) * taper
            base_head = base_z_all[..., : self.n_steps, :].float()
            z_med_old = base_head[..., med_idx]
            z_med_new = (1.0 - w_loc) * z_med_old + w_loc * z_loc
            sp_mult = torch.exp(0.5 * torch.tanh(spread_logit) * taper)
            q_head_new = (
                z_med_new[..., None]
                + (base_head - z_med_old[..., None]) * sp_mult[..., None]
            )
            refined = torch.cat(
                (q_head_new, base_z_all[..., self.n_steps :, :].float()), dim=-2
            )
        return refined, raw_dy


class Basin220MBackboneCore(nn.Module):
    """Pure tensor-in / tensor-out differentiable Transformer + 41-quantile decoder core (100% torch.compile-clean!)."""

    def __init__(self, cfg: Basin220MConfig, grad_checkpoint: bool = False):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = grad_checkpoint
        p = cfg.patch_size
        self.n_out_patches = (
            cfg.max_output_patches if cfg.max_output_patches > 0 else cfg.output_patches
        )
        if cfg.use_causal_conv_stem:
            stem_d = {
                "k3": nn.Conv1d(3, 6, kernel_size=3, padding=0),
                "k7": nn.Conv1d(3, 6, kernel_size=7, padding=0),
                "proj": nn.Conv1d(12, 3, kernel_size=1),
            }
            if cfg.use_multiscale_conv_stem:
                # Zero-init k=15 and k=31 causal conv branches for T=4..36 machinery cycles & narrowband vibration!
                stem_d["k15"] = nn.Conv1d(3, 8, kernel_size=15, padding=0)
                stem_d["k31"] = nn.Conv1d(3, 8, kernel_size=31, padding=0)
                p_long = nn.Conv1d(16, 3, kernel_size=1)
                nn.init.zeros_(p_long.weight)
                nn.init.zeros_(p_long.bias)
                stem_d["proj_long"] = p_long
            self.conv_stem = nn.ModuleDict(stem_d)
        else:
            self.conv_stem = None
        in_ch = 7 if cfg.use_causal_conv_stem else 4
        in_dim = in_ch * p + 5
        self.patch_embed = FastResidualMLP(
            in_dim, 2 * cfg.d_model, cfg.d_model, cfg.dropout
        )
        self.role_embed = nn.Embedding(2, cfg.d_model)
        self.future_queries = nn.Parameter(
            torch.randn(self.n_out_patches, cfg.d_model) * 0.02
        )
        self.origin_stats_proj = FastResidualMLP(
            5, cfg.d_model, cfg.d_model, cfg.dropout
        )
        self.last_patch_proj = (
            nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            if cfg.use_last_patch_skip
            else None
        )
        self.blocks = nn.ModuleList(
            [
                FastBasinBlock(cfg, i, grad_checkpoint=grad_checkpoint)
                for i in range(cfg.num_layers)
            ]
        )
        self.final_norm = FastRMSNorm(cfg.d_model, cfg.norm_eps)

        self.num_dense_q = len(cfg.dense_quantiles)
        self.dense_med_idx = cfg.dense_quantiles.index(0.5)
        n_per_step = 2 + (self.num_dense_q - 1)
        self.head = FastResidualMLP(
            cfg.d_model, 2 * cfg.d_model, p * n_per_step, cfg.dropout
        )
        self.local_boundary = (
            LocalBoundaryHead(cfg.d_model, n_steps=32, hidden=512, dropout=cfg.dropout)
            if cfg.use_local_boundary_head
            else None
        )

        d_levels = torch.tensor(cfg.dense_quantiles, dtype=torch.float64)
        gaps = torch.special.ndtri(d_levels).diff() / math.log(2.0)
        dm = self.dense_med_idx
        self.register_buffer("down_w", gaps[:dm].float(), persistent=False)
        self.register_buffer("up_w", gaps[dm:].float(), persistent=False)

    def forward(
        self,
        patches: torch.Tensor,  # (B, V, N, 133)
        frame_stats: torch.Tensor,  # (B, V, N, 5)
        ctx_valid: torch.Tensor,  # (B, V, N) bool
        roles: torch.Tensor,  # (B, V) long
        var_mask: torch.Tensor,  # (B, V) bool
        z_last: torch.Tensor,  # (B, V, M) float32
        ori_idx: torch.Tensor,  # (M,) long
        struct_mask: torch.Tensor,  # (S, S) bool
        diag_mask: torch.Tensor,  # (1, 1, S, S) bool
        dec_origin_idx: torch.Tensor,  # (M*hp,) long
        rope_cos: torch.Tensor,  # (1, 1, S, rope_dim)
        rope_sin: torch.Tensor,  # (1, 1, S, rope_dim)
        clock_cos: torch.Tensor,  # (N, Dh/2)
        clock_sin: torch.Tensor,  # (N, Dh/2)
        u_loc: torch.Tensor | None = None,
        ratio_loc: torch.Tensor | None = None,
        prev1_idx: torch.Tensor | None = None,
        prev2_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        cfg = self.cfg
        b, v, n_enc, _ = patches.shape
        m_cnt = ori_idx.shape[0]
        n_dec = dec_origin_idx.shape[0]
        hp = n_dec // m_cnt
        s = n_enc + n_dec

        role_emb = self.role_embed(roles)
        if self.conv_stem is not None:
            p = cfg.patch_size
            # Strictly causal multi-scale Conv1d on [val_causal, diff_causal, val_local] in pure FP32
            with torch.amp.autocast(device_type=patches.device.type, enabled=False):
                c3 = (
                    patches[..., : 3 * p]
                    .float()
                    .view(b, v, n_enc, 3, p)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(b * v, 3, n_enc * p)
                )
                h3 = F.silu(self.conv_stem["k3"](F.pad(c3, (2, 0))))
                h7 = F.silu(self.conv_stem["k7"](F.pad(c3, (6, 0))))
                conv_out = self.conv_stem["proj"](torch.cat((h3, h7), dim=1))
                if "proj_long" in self.conv_stem:
                    h15 = F.silu(self.conv_stem["k15"](F.pad(c3, (14, 0))))
                    h31 = F.silu(self.conv_stem["k31"](F.pad(c3, (30, 0))))
                    conv_out = conv_out + self.conv_stem["proj_long"](
                        torch.cat((h15, h31), dim=1)
                    )
                conv_f = (
                    conv_out.view(b, v, 3, n_enc, p)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(b, v, n_enc, 3 * p)
                )
            patches_in = torch.cat(
                (
                    patches[..., : 4 * p],
                    conv_f.to(patches.dtype),
                    patches[..., 4 * p :],
                ),
                dim=-1,
            )
        else:
            patches_in = patches
        x_enc = self.patch_embed(patches_in) + role_emb[:, :, None, :]
        ori_stats = frame_stats.index_select(2, ori_idx)
        ori_summary = self.origin_stats_proj(ori_stats)
        dec_base = (
            self.future_queries[:hp][None, None, None, :, :]
            + role_emb[:, :, None, None, :]
            + 0.25 * ori_summary[:, :, :, None, :]
        )
        if self.last_patch_proj is not None:
            # Direct causal boundary skip from origin's last encoded patch (sharpens h=1..16 launch!)
            last_p_emb = self.last_patch_proj(x_enc.index_select(2, ori_idx))
            dec_base = dec_base + 0.35 * last_p_emb[:, :, :, None, :]
        x_dec = dec_base.reshape(b, v, n_dec, cfg.d_model)
        x = torch.cat((x_enc, x_dec), dim=2)

        # Build key-masked time attention mask & causal logn scale purely on GPU
        key_valid = torch.cat(
            (ctx_valid, torch.ones((b, v, n_dec), dtype=torch.bool, device=x.device)),
            dim=-1,
        )
        time_mask = (
            struct_mask[None, None, :, :] & key_valid.view(b * v, 1, 1, s)
        ) | diag_mask
        ctx_mask_f = ctx_valid.float()
        cum_valid = ctx_mask_f.cumsum(dim=-1).clamp_min(1.0)
        cnt_cum = cum_valid[..., None, None]
        if cfg.use_bidirectional_global:
            tot_valid = ctx_mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            n_eff = tot_valid.expand(b, v, s)
        else:
            n_eff = torch.cat(
                (cum_valid, cum_valid.index_select(2, dec_origin_idx)), dim=-1
            )
        ref = float(cfg.logn_ref_time)
        logn_scale = (
            (1.0 + torch.log(n_eff / ref) / math.log(ref))
            .clamp(0.5, 2.0)
            .view(b * v, 1, s, 1)
        )
        if cfg.use_logv_self_bias or cfg.use_dec_cov_iso:
            eye = torch.eye(v, dtype=torch.bool, device=x.device)
            vm_enc = var_mask[:, None, None, :].expand(b, n_enc, v, v) | eye[None, None]
            vm_dec = (
                eye[None, None].expand(b, s - n_enc, v, v)
                if cfg.use_dec_cov_iso
                else (
                    var_mask[:, None, None, :].expand(b, s - n_enc, v, v)
                    | eye[None, None]
                )
            )
            vmask_grp = torch.cat((vm_enc, vm_dec), dim=1).reshape(b * s, 1, v, v)
            if cfg.use_logv_self_bias:
                n_other = (var_mask.float().sum(dim=-1) - 1.0).clamp_min(1.0)
                log_v = (
                    (float(cfg.logv_bias_scale) * torch.log(n_other))[
                        :, None, None, None, None
                    ]
                    .expand(b, s, 1, 1, 1)
                    .reshape(b * s, 1, 1, 1)
                )
            else:
                log_v = None
        else:
            vmask_grp = (
                var_mask[:, None, None, None, :]
                .expand(b, s, 1, 1, v)
                .reshape(b * s, 1, 1, v)
            )
            log_v = None

        cos = rope_cos.to(x.dtype)
        sin = rope_sin.to(x.dtype)

        v_first = None
        for block in self.blocks:
            x, v_first = block(
                x,
                cos,
                sin,
                time_mask,
                logn_scale,
                ctx_mask_f,
                cnt_cum,
                vmask_grp,
                n_enc,
                dec_origin_idx,
                v_first,
                clock_cos,
                clock_sin,
                log_v,
                prev1_idx,
                prev2_idx,
            )

        # Hybrid precision: keep output norm, quantile head, and LocalBoundaryHead in strict 23-bit IEEE FP32
        # even when Transformer blocks run in BF16 AMP (~1.7x faster with zero boundary quantization!).
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h_dec = self.final_norm(x[:, :, n_enc:, :].float()).view(
                b, v, m_cnt, hp, cfg.d_model
            )
            p = cfg.patch_size
            n_per_step = 2 + (self.num_dense_q - 1)
            raw = self.head(h_dec).float().view(b, v, m_cnt, hp * p, n_per_step)
            if hp == cfg.output_patches and hp * p > cfg.horizon:
                raw = raw[..., : cfg.horizon, :]
            g_anchor = torch.sigmoid(raw[..., 0])
            delta_z = raw[..., 1]
            q_raw = raw[..., 2:]
            z_med = g_anchor * z_last.float()[..., None] + delta_z
            dm = self.dense_med_idx
            inc_down = F.softplus(q_raw[..., :dm]) * self.down_w
            inc_up = F.softplus(q_raw[..., dm:]) * self.up_w
            q_down = z_med[..., None] - torch.flip(
                torch.cumsum(torch.flip(inc_down, dims=[-1]), dim=-1), dims=[-1]
            )
            q_up = z_med[..., None] + torch.cumsum(inc_up, dim=-1)
            base_z_all = torch.cat((q_down, z_med[..., None], q_up), dim=-1)
            local_raw_dy = None
            if (
                self.local_boundary is not None
                and u_loc is not None
                and ratio_loc is not None
            ):
                base_z_all, local_raw_dy = self.local_boundary(
                    u_loc, ratio_loc, z_last, h_dec[:, :, :, 0, :], base_z_all, dm
                )
            h_ori_pool = h_dec[:, :, -1].mean(dim=2)
        return base_z_all, h_ori_pool, local_raw_dy


class Basin220M(nn.Module):
    def __init__(
        self, cfg: Basin220MConfig = Basin220MConfig(), grad_checkpoint: bool = False
    ):
        super().__init__()
        self.cfg = cfg
        self.core = Basin220MBackboneCore(cfg, grad_checkpoint=grad_checkpoint)
        # Stored via object.__setattr__ so nn.Module never registers compiled_core as a duplicate submodule
        object.__setattr__(self, "_compiled_core", None)
        self.use_compiled: bool = False

        self.num_quantiles = len(cfg.quantiles)
        self.median_idx = cfg.quantiles.index(0.5)
        self.num_dense_q = len(cfg.dense_quantiles)
        self.dense_med_idx = cfg.dense_quantiles.index(0.5)

        d_levels = torch.tensor(cfg.dense_quantiles, dtype=torch.float32)
        self.register_buffer(
            "levels", torch.tensor(cfg.quantiles, dtype=torch.float32), persistent=False
        )
        self.register_buffer("dense_levels", d_levels, persistent=False)
        self.register_buffer(
            "eval_q_idx",
            torch.tensor(EVAL_Q9_IDX_41, dtype=torch.long),
            persistent=False,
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

        self.surgical_copy = (
            FastSurgicalCopyTrend(
                cfg.d_model,
                horizon=cfg.horizon,
                n_quantiles=self.num_dense_q,
                median_idx=self.dense_med_idx,
                analog_dropout=cfg.analog_dropout,
                safe_quad_trend=cfg.safe_quad_trend,
            )
            if cfg.use_surgical_copy
            else None
        )
        self._origin_cache: dict[tuple, tuple[torch.Tensor, ...]] = {}
        self._init_weights()

    def compile_core(self, mode: str = "default", dynamic: bool = False):
        # Compile the full backbone core (1 graph per static bucket -> only 6 graphs total, ~12s/bucket!).
        # `checkpoint()` lives INSIDE each FastBasinBlock so AOTAutograd compiles both forward & recompute cleanly.
        # Stored with object.__setattr__ so state_dict() stays 100% pure (zero `_orig_mod.` prefixes!).
        object.__setattr__(
            self, "_compiled_core", torch.compile(self.core, mode=mode, dynamic=dynamic)
        )
        self.use_compiled = True

    def _init_weights(self):
        scale_res = 0.02 / math.sqrt(2 * self.cfg.num_layers)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if name.endswith(("out_proj", "w3")):
                    nn.init.normal_(m.weight, std=scale_res)
                else:
                    nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.core.head.fc2.weight, std=1e-3)
        nn.init.zeros_(self.core.head.fc2.bias)
        nn.init.normal_(self.core.head.skip.weight, std=1e-3)
        nn.init.zeros_(self.core.head.skip.bias)
        with torch.no_grad():
            n_per_step = 2 + (self.num_dense_q - 1)
            self.core.head.fc2.bias.view(self.cfg.patch_size, n_per_step)[:, 0].fill_(
                self.cfg.anchor_init_bias
            )
        if self.surgical_copy is not None:
            self.surgical_copy.reset_gates()
        if self.core.local_boundary is not None:
            self.core.local_boundary.reset_output_head()

    def _get_origin_tables(
        self,
        n_enc: int,
        origins: tuple[int, ...],
        device: torch.device,
        hp: int | None = None,
    ):
        hp = self.cfg.output_patches if hp is None else int(hp)
        key = (n_enc, origins, hp, device)
        cached = self._origin_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            m_cnt = len(origins)
            n_dec = m_cnt * hp
            s = n_enc + n_dec

            struct = torch.zeros(s, s, dtype=torch.bool, device=device)
            if self.cfg.use_bidirectional_global:
                if origins != (n_enc,):
                    raise ValueError(
                        f"use_bidirectional_global requires single full-context origin ({n_enc},), got {origins}"
                    )
                struct[:n_enc, :n_enc] = True
            else:
                enc_idx = torch.arange(n_enc, device=device)
                struct[:n_enc, :n_enc] = enc_idx[:, None] >= enc_idx[None, :]
            dec_pos_list, dec_ori_list = [], []
            for m, s_m in enumerate(origins):
                d0, d1 = n_enc + m * hp, n_enc + (m + 1) * hp
                struct[d0:d1, :s_m] = True
                struct[d0:d1, d0:d1] = True
                dec_pos_list.append(
                    torch.arange(s_m, s_m + hp, device=device, dtype=torch.float32)
                )
                dec_ori_list.append(
                    torch.full((hp,), s_m - 1, device=device, dtype=torch.long)
                )
            dec_origin_idx = torch.cat(dec_ori_list, dim=0)
            ori_idx = torch.tensor(
                [s_m - 1 for s_m in origins], dtype=torch.long, device=device
            )
            diag = torch.eye(s, dtype=torch.bool, device=device)[None, None, :, :]

            pos = torch.cat(
                [torch.arange(n_enc, device=device, dtype=torch.float32)]
                + dec_pos_list,
                dim=0,
            )
            freqs = pos[:, None] * self.rope_inv_freq[None, :]
            emb = torch.cat((freqs, freqs), dim=-1)
            rope_cos = emb.cos()[None, None].contiguous()
            rope_sin = emb.sin()[None, None].contiguous()

            clock = (
                torch.arange(n_enc, device=device, dtype=torch.float32)[:, None]
                * self.phase_speeds[None, :]
            )
            clock_cos = clock.cos().contiguous()
            clock_sin = clock.sin().contiguous()

            prev1 = torch.empty(s, dtype=torch.long, device=device)
            prev2 = torch.empty(s, dtype=torch.long, device=device)
            enc_i = torch.arange(n_enc, device=device)
            prev1[:n_enc] = (enc_i - 1).clamp_min(0)
            prev2[:n_enc] = (enc_i - 2).clamp_min(0)
            for m, s_m in enumerate(origins):
                d0 = n_enc + m * hp
                ori_m = s_m - 1
                for j in range(hp):
                    dj = d0 + j
                    prev1[dj] = ori_m if j == 0 else (dj - 1)
                    if j == 0:
                        prev2[dj] = max(0, ori_m - 1)
                    elif j == 1:
                        prev2[dj] = ori_m
                    else:
                        prev2[dj] = dj - 2

            cached = (
                ori_idx,
                struct,
                diag,
                dec_origin_idx,
                rope_cos,
                rope_sin,
                clock_cos,
                clock_sin,
                prev1,
                prev2,
            )
            self._origin_cache[key] = cached
            return cached

    @torch.no_grad()
    def _compute_causal_patch_features(self, context: torch.Tensor):
        cfg = self.cfg
        p = cfg.patch_size
        b, v, l_raw = context.shape
        device = context.device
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

        obs = torch.isfinite(x64)
        xd = torch.where(obs, x64, torch.zeros_like(x64))
        obs_d = obs.double()

        cum_w = obs_d.cumsum(dim=-1)
        den = cum_w.clamp_min(1.0)
        means = (xd * obs_d).cumsum(dim=-1) / den
        shifted = F.pad(means[..., :-1], (1, 0), value=0.0)
        m2 = ((xd - shifted) * (xd - means) * obs_d).cumsum(dim=-1)
        raw_scales = (m2 / (den - 1.0).clamp_min(1.0)).clamp_min(0.0).sqrt()

        p_loc = means.view(b, v, n_enc, p)[..., -1]
        p_raw_std = raw_scales.view(b, v, n_enc, p)[..., -1]
        p_cum_obs = cum_w.view(b, v, n_enc, p)[..., -1]

        both = obs[..., 1:] & obs[..., :-1]
        diffs_full = F.pad(
            torch.where(
                both, xd[..., 1:] - xd[..., :-1], torch.zeros_like(xd[..., 1:])
            ),
            (1, 0),
            value=0.0,
        )
        both_full = F.pad(both, (1, 0), value=False)
        p_raw_mase = (
            (diffs_full.abs() * both_full.double()).cumsum(dim=-1)
            / both_full.double().cumsum(dim=-1).clamp_min(1.0)
        ).view(b, v, n_enc, p)[..., -1]

        p_scale = torch.where(p_raw_std > 1e-12, p_raw_std, torch.ones_like(p_raw_std))
        p_mase = torch.where(p_raw_mase > 1e-12, p_raw_mase, p_scale)

        if cfg.use_bidirectional_global:
            # Unified full-context global coordinate frame for all history patches (zero causal Welford scale drift!)
            # Causal stats (p_loc_c, p_scale_c, p_mase_c) are still kept for frame_stats volatility trajectory features.
            p_loc_c, p_scale_c, p_mase_c = p_loc, p_scale, p_mase
            p_loc = p_loc_c[..., -1:].expand_as(p_loc_c)
            p_scale = p_scale_c[..., -1:].expand_as(p_scale_c)
            p_mase = p_mase_c[..., -1:].expand_as(p_mase_c)
        else:
            p_loc_c, p_scale_c, p_mase_c = p_loc, p_scale, p_mase

        idx = torch.arange(l_pad, device=device).view(1, 1, l_pad)
        last_seen_idx = (
            torch.where(obs, idx, torch.zeros_like(idx)).cummax(dim=-1).values
        )
        p_last_val = torch.where(
            cum_w > 0, xd.gather(-1, last_seen_idx), torch.zeros_like(xd)
        ).view(b, v, n_enc, p)[..., -1]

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

        obs_p = obs.view(b, v, n_enc, p)
        both_p = both_full.view(b, v, n_enc, p)
        df_p = diffs_full.view(b, v, n_enc, p)
        sc_exp, loc_exp = p_scale[..., None], p_loc[..., None]

        val_causal = torch.where(
            obs_p,
            torch.asinh(((xp - loc_exp) / sc_exp).clamp(-1e5, 1e5)),
            torch.zeros_like(xp),
        ).float()
        diff_causal = torch.where(
            both_p, torch.asinh((df_p / sc_exp).clamp(-1e5, 1e5)), torch.zeros_like(xp)
        ).float()
        val_local = torch.where(
            obs_p,
            torch.asinh(((xp - p_local_mean) / p_local_sc[..., None]).clamp(-1e5, 1e5)),
            torch.zeros_like(xp),
        ).float()
        obs_f = obs_p.float()

        prev_scale = torch.cat((p_scale_c[..., :1], p_scale_c[..., :-1]), dim=-1)
        prev_loc = torch.cat((p_loc_c[..., :1], p_loc_c[..., :-1]), dim=-1)
        log_scale_delta = (
            torch.log((p_scale_c + 1e-12) / (prev_scale + 1e-12)).clamp(-5.0, 5.0) / 3.0
        ).float()
        loc_shift = (
            torch.asinh(((p_loc_c - prev_loc) / (p_scale_c + 1e-12)).clamp(-1e4, 1e4))
            / 3.0
        ).float()
        smooth_snr = (
            torch.log((p_scale_c + 1e-12) / (p_mase_c + 1e-12)).clamp(-6.0, 6.0) / 4.0
        ).float()
        calm_patch = (
            torch.log((p_local_std.squeeze(-1) + 1e-12) / (p_scale_c + 1e-12)).clamp(
                -6.0, 6.0
            )
            / 4.0
        ).float()
        log_n_obs = (torch.log1p(p_cum_obs) / 8.0).float()

        frame_stats = torch.stack(
            (log_scale_delta, loc_shift, smooth_snr, calm_patch, log_n_obs), dim=-1
        )
        patches = torch.cat(
            (val_causal, diff_causal, val_local, obs_f, frame_stats), dim=-1
        )
        ctx_valid = obs_p.any(dim=-1)
        return (
            patches,
            frame_stats,
            ctx_valid,
            p_loc,
            p_scale,
            p_mase,
            p_last_val,
            xd,
            obs,
            diffs_full,
            both_full,
            n_enc,
        )

    @torch.no_grad()
    def _extract_local_boundary_inputs(
        self,
        xd: torch.Tensor,
        obs: torch.Tensor,
        diffs_full: torch.Tensor,
        both_full: torch.Tensor,
        anc_last: torch.Tensor,
        anc_scale: torch.Tensor,
        anc_mase: torch.Tensor,
        ori_tuple: tuple[int, ...],
        k_win: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly causal extraction of last `k_win` locally-normalized boundary features for each origin."""
        p = self.cfg.patch_size
        xd_p = F.pad(xd, (k_win, 0), value=0.0)
        obs_p = F.pad(obs, (k_win, 0), value=False)
        df_p = F.pad(diffs_full, (k_win, 0), value=0.0)
        bt_p = F.pad(both_full, (k_win, 0), value=False)

        x_wins, o_wins, d_wins, b_wins = [], [], [], []
        for s_m in ori_tuple:
            end_t = (
                s_m * p
            )  # index in padded tensor == [end_t - k_win : end_t] in unpadded tensor
            x_wins.append(xd_p[..., end_t : end_t + k_win])
            o_wins.append(obs_p[..., end_t : end_t + k_win])
            d_wins.append(df_p[..., end_t : end_t + k_win])
            b_wins.append(bt_p[..., end_t : end_t + k_win])
        xw = torch.stack(x_wins, dim=2)  # (B, V, M, K) float64
        ow = torch.stack(o_wins, dim=2)
        dw = torch.stack(d_wins, dim=2)
        bw = torch.stack(b_wins, dim=2)

        n_both = bw.double().sum(dim=-1)
        loc_mae = (dw.abs() * bw.double()).sum(dim=-1) / n_both.clamp_min(1.0)
        s_loc_raw = torch.where((n_both >= 2.0) & (loc_mae > 1e-12), loc_mae, anc_mase)
        sc_safe = anc_scale.clamp_min(1e-12)
        s_loc = torch.clamp(
            s_loc_raw, min=1e-6 * sc_safe, max=sc_safe
        )  # (B, V, M) float64
        ratio_loc = (s_loc / sc_safe).clamp(1e-6, 1.0).float()

        sl_e = s_loc[..., None]
        ch0 = torch.where(
            ow,
            torch.asinh(((xw - anc_last[..., None]) / sl_e).clamp(-1e4, 1e4)),
            torch.zeros_like(xw),
        ).float()
        ch1 = torch.where(
            bw, torch.asinh((dw / sl_e).clamp(-1e4, 1e4)), torch.zeros_like(dw)
        ).float()
        ch2 = ow.float()
        u_loc = torch.stack((ch0, ch1, ch2), dim=-2)  # (B, V, M, 3, K) float32
        return u_loc, ratio_loc, s_loc

    @staticmethod
    def _invert_asinh(
        z_q: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return (
            torch.sinh(z_q.double().clamp(-12.0, 12.0)) * scale[..., None, None]
            + loc[..., None, None]
        ).float()

    def forward(
        self,
        context: torch.Tensor,
        roles: torch.Tensor | None = None,
        var_mask: torch.Tensor | None = None,
        origins: tuple[int, ...] | list[int] | None = None,
        *,
        num_output_patches: int | None = None,
        return_raw: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        b, v, _ = context.shape
        device = context.device
        if roles is None:
            roles = torch.zeros(b, v, dtype=torch.long, device=device)
            if v > 1:
                roles[:, 1:] = 1
        if var_mask is None:
            var_mask = torch.ones(b, v, dtype=torch.bool, device=device)

        hp = (
            self.cfg.output_patches
            if num_output_patches is None
            else int(num_output_patches)
        )
        (
            patches,
            frame_stats,
            ctx_valid,
            p_loc,
            p_scale,
            p_mase,
            p_last_val,
            xd,
            obs,
            diffs_full,
            both_full,
            n_enc,
        ) = self._compute_causal_patch_features(context)
        ori_tuple = (n_enc,) if origins is None else tuple(int(s) for s in origins)
        (
            ori_idx,
            struct,
            diag,
            dec_origin_idx,
            rope_cos,
            rope_sin,
            clock_cos,
            clock_sin,
            prev1_idx,
            prev2_idx,
        ) = self._get_origin_tables(n_enc, ori_tuple, device, hp=hp)

        with torch.no_grad():
            anc_loc = p_loc.index_select(2, ori_idx)
            anc_scale = p_scale.index_select(2, ori_idx)
            anc_mase = p_mase.index_select(2, ori_idx)
            anc_last = p_last_val.index_select(2, ori_idx)
            z_last = torch.asinh(
                ((anc_last - anc_loc) / anc_scale.clamp_min(1e-12)).clamp(-1e5, 1e5)
            ).float()
            u_loc, ratio_loc, anc_s_loc = self._extract_local_boundary_inputs(
                xd,
                obs,
                diffs_full,
                both_full,
                anc_last,
                anc_scale,
                anc_mase,
                ori_tuple,
                k_win=32,
            )

        core_fn = (
            self._compiled_core
            if (self.use_compiled and self._compiled_core is not None)
            else self.core
        )
        if self.cfg.use_local_boundary_head:
            if self.cfg.use_lag_group_attn:
                base_z_all, h_ori_pool, local_raw_dy = core_fn(
                    patches,
                    frame_stats,
                    ctx_valid,
                    roles,
                    var_mask,
                    z_last,
                    ori_idx,
                    struct,
                    diag,
                    dec_origin_idx,
                    rope_cos,
                    rope_sin,
                    clock_cos,
                    clock_sin,
                    u_loc,
                    ratio_loc,
                    prev1_idx,
                    prev2_idx,
                )
            else:
                base_z_all, h_ori_pool, local_raw_dy = core_fn(
                    patches,
                    frame_stats,
                    ctx_valid,
                    roles,
                    var_mask,
                    z_last,
                    ori_idx,
                    struct,
                    diag,
                    dec_origin_idx,
                    rope_cos,
                    rope_sin,
                    clock_cos,
                    clock_sin,
                    u_loc,
                    ratio_loc,
                )
        else:
            base_z_all, h_ori_pool, local_raw_dy = core_fn(
                patches,
                frame_stats,
                ctx_valid,
                roles,
                var_mask,
                z_last,
                ori_idx,
                struct,
                diag,
                dec_origin_idx,
                rope_cos,
                rope_sin,
                clock_cos,
                clock_sin,
            )

        base_z_last = base_z_all[:, :, -1]
        loc_last = anc_loc[:, :, -1]
        scale_last = anc_scale[:, :, -1]
        last_s_steps = ori_tuple[-1] * self.cfg.patch_size

        if self.surgical_copy is not None and base_z_last.shape[-2] == self.cfg.horizon:
            fused_z_last = self.surgical_copy(
                h_ori_pool,
                base_z_last,
                xd[..., :last_s_steps],
                obs[..., :last_s_steps],
                loc_last,
                scale_last,
                var_mask,
            )
        else:
            fused_z_last = base_z_last

        out = {
            "base_z_all": base_z_all,
            "fused_z_last": fused_z_last,
            "anc_loc": anc_loc,
            "anc_scale": anc_scale,
            "anc_mase": anc_mase,
            "anc_last": anc_last,
            "anc_s_loc": anc_s_loc,
            "z_last": z_last,
        }
        if local_raw_dy is not None:
            out["local_raw_dy"] = local_raw_dy

        need_raw = (not self.training) if return_raw is None else return_raw
        if need_raw:
            with torch.no_grad():
                base_q9 = self._invert_asinh(
                    base_z_last, loc_last, scale_last
                ).index_select(-1, self.eval_q_idx)
                fused_q9 = self._invert_asinh(
                    fused_z_last, loc_last, scale_last
                ).index_select(-1, self.eval_q_idx)
                if not self.training:
                    base_q9 = base_q9.cummax(dim=-1).values
                    fused_q9 = fused_q9.cummax(dim=-1).values
                out["point"] = fused_q9[..., self.median_idx]
                out["quantiles"] = fused_q9
                out["base_point"] = base_q9[..., self.median_idx]
                out["base_quantiles"] = base_q9
        return out


class FastMultiOriginLoss(nn.Module):
    """Zero-sync, FP32-backward, torch.compile-friendly multi-origin asinh loss."""

    def __init__(
        self,
        dense_levels: torch.Tensor,
        med_idx: int = 20,
        horizon: int = 112,
        *,
        cov_weight: float = 0.65,
        fused_weight: float = 0.35,
        w_pinball: float = 0.70,
        w_smooth_l1: float = 0.20,
        w_rel: float = 0.10,
        near_h_boost: float = 0.45,
        near_h_tau: float = 20.0,
        smooth_cap: float = 4.0,
        extrap_cap: float = 3.5,
        near16_weight: float = 0.0,
        pinball_jacobian: float = 0.0,
        rel_crps_mix: float = 0.0,
        w_linear_mase: float = 0.0,
        linear_z_cap: float = 5.5,
    ):
        super().__init__()
        self.med_idx = med_idx
        self.cov_weight = cov_weight
        self.fused_weight = fused_weight
        self.w_pinball = w_pinball
        self.w_smooth_l1 = w_smooth_l1
        self.w_rel = w_rel
        self.near_h_boost = near_h_boost
        self.near_h_tau = near_h_tau
        self.base_horizon = horizon
        self.smooth_cap = smooth_cap
        self.extrap_cap = extrap_cap
        self.near16_weight = near16_weight
        self.pinball_jacobian = pinball_jacobian
        self.rel_crps_mix = rel_crps_mix
        self.w_linear_mase = float(w_linear_mase)
        self.linear_z_cap = float(linear_z_cap)
        self.register_buffer("dense_levels", dense_levels.float(), persistent=False)
        t_idx = torch.arange(horizon, dtype=torch.float64)
        step_w = 1.0 + near_h_boost * torch.exp(-t_idx / near_h_tau)
        step_w = (step_w / step_w.mean()).float()
        self.register_buffer("step_w", step_w, persistent=False)
        t16 = torch.arange(16, dtype=torch.float64)
        sw16 = 1.0 + 2.0 * torch.exp(-t16 / 4.0)
        self.register_buffer("step_w16", (sw16 / sw16.mean()).float(), persistent=False)

    def _single_loss_f32(
        self,
        pred_zq: torch.Tensor,  # (..., H, Q) float32
        z_true: torch.Tensor,  # (..., H) float32 (already computed in exact float64!)
        valid_f: torch.Tensor,  # (..., H) float32
        smooth_boost: torch.Tensor,  # (...) float32
        extrap_boost: torch.Tensor,  # (..., H) float32
        naive_mae_z: torch.Tensor,  # (...) float32
        series_w: torch.Tensor,  # (...) float32
        z_last: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_valid = valid_f.sum(dim=-1)
        w = series_w * ((n_valid > 0.0) & (series_w > 0.0)).float()
        w_sum = w.sum().clamp_min(1e-12)
        h_cur = valid_f.shape[-1]
        if h_cur == self.step_w.shape[0]:
            sw = self.step_w
        else:
            t_cur = torch.arange(h_cur, device=valid_f.device, dtype=torch.float32)
            tau_cur = self.near_h_tau * (float(h_cur) / float(self.base_horizon))
            sw = 1.0 + self.near_h_boost * torch.exp(-t_cur / max(tau_cur, 1.0))
            sw = sw / sw.mean()
        sw_valid = valid_f * sw
        sw_sum = sw_valid.sum(dim=-1).clamp_min(1e-12)

        pq = pred_zq.float()
        dl = self.dense_levels
        err_q = z_true[..., None] - pq
        pinball = 2.0 * torch.maximum(dl * err_q, (dl - 1.0) * err_q).mean(dim=-1)
        pin_cap = torch.where(
            pinball < 6.0, pinball, 6.0 + torch.log1p((pinball - 6.0).clamp_min(0.0))
        )
        if self.pinball_jacobian > 0.0:
            jac_w = extrap_boost.pow(self.pinball_jacobian)
            jac_w = jac_w / jac_w.mean().clamp_min(1.0)
            l_pin = (
                (pin_cap * jac_w * sw_valid).sum(dim=-1) / sw_sum * w
            ).sum() / w_sum
        else:
            l_pin = ((pin_cap * sw_valid).sum(dim=-1) / sw_sum * w).sum() / w_sum

        z_med = pq[..., self.med_idx]
        abs_e = (z_med - z_true).abs()
        abs_cap = torch.where(
            abs_e < 4.0, abs_e, 4.0 + torch.log1p((abs_e - 4.0).clamp_min(0.0))
        )
        l_sm = (
            (abs_cap * extrap_boost * sw_valid).sum(dim=-1) / sw_sum * smooth_boost * w
        ).sum() / w_sum

        pred_mae_z = (abs_e * valid_f).sum(dim=-1) / n_valid.clamp_min(1.0)
        r_rel = pred_mae_z / naive_mae_z
        r_cap = torch.where(
            r_rel < 4.0, r_rel, 4.0 + torch.log1p((r_rel - 4.0).clamp_min(0.0))
        )
        if self.rel_crps_mix > 0.0:
            pred_crps_z = (pinball * valid_f).sum(dim=-1) / n_valid.clamp_min(1.0)
            r_crps = pred_crps_z / naive_mae_z
            rc_cap = torch.where(
                r_crps < 4.0, r_crps, 4.0 + torch.log1p((r_crps - 4.0).clamp_min(0.0))
            )
            l_rel = (
                ((1.0 - self.rel_crps_mix) * r_cap + self.rel_crps_mix * rc_cap) * w
            ).sum() / w_sum
        else:
            l_rel = (r_cap * w).sum() / w_sum

        total = self.w_pinball * l_pin + self.w_smooth_l1 * l_sm + self.w_rel * l_rel
        if self.w_linear_mase > 0.0 and z_last is not None:
            zc = self.linear_z_cap
            y_p = torch.sinh(pq.clamp(-zc, zc))
            with torch.no_grad():
                y_t = torch.sinh(z_true.clamp(-zc, zc))
                y_l = torch.sinh(z_last.float().clamp(-zc, zc))[..., None]
                naive_lin = (
                    ((y_t - y_l).abs() * valid_f).sum(dim=-1) / n_valid.clamp_min(1.0)
                ).clamp_min(0.15)
            err_lin = (y_t[..., None] - y_p) / naive_lin[..., None, None]
            pb_lin = 2.0 * torch.maximum(dl * err_lin, (dl - 1.0) * err_lin).mean(
                dim=-1
            )
            pb_lin_cap = torch.where(
                pb_lin < 5.0, pb_lin, 5.0 + torch.log1p((pb_lin - 5.0).clamp_min(0.0))
            )
            l_pin_lin = ((pb_lin_cap * sw_valid).sum(dim=-1) / sw_sum * w).sum() / w_sum
            mae_lin = ((y_p[..., self.med_idx] - y_t).abs() * valid_f).sum(dim=-1) / (
                n_valid.clamp_min(1.0) * naive_lin
            )
            mae_lin_cap = torch.where(
                mae_lin < 5.0,
                mae_lin,
                5.0 + torch.log1p((mae_lin - 5.0).clamp_min(0.0)),
            )
            l_mae_lin = (mae_lin_cap * w).sum() / w_sum
            l_lin = 0.70 * l_pin_lin + 0.30 * l_mae_lin
            total = (1.0 - self.w_linear_mase) * total + self.w_linear_mase * l_lin
        return total, l_pin.detach(), l_sm.detach(), l_rel.detach(), r_rel.detach()

    def _near16_local_loss(
        self,
        pred_zq16: torch.Tensor,  # (..., 16, Q) float32
        z_last: torch.Tensor,  # (...) float32
        ratio_loc: torch.Tensor,  # (...) float32 = s_loc / anc_scale
        u_true16: torch.Tensor,  # (..., 16) float32 = asinh((y16 - x_last)/s_loc)
        valid16: torch.Tensor,  # (..., 16) float32
        naive_u16: torch.Tensor,  # (...) float32
        series_w: torch.Tensor,  # (...) float32
    ) -> torch.Tensor:
        n_v = valid16.sum(dim=-1)
        w = series_w * ((n_v > 0.0) & (series_w > 0.0)).float()
        w_sum = w.sum().clamp_min(1e-12)
        sw_v = valid16 * self.step_w16
        sw_sum = sw_v.sum(dim=-1).clamp_min(1e-12)

        # Exact zero-cancellation conversion from global z-space to local step-scale u-space
        zp = pred_zq16.float().clamp(-12.0, 12.0)
        zl = z_last.float().clamp(-10.0, 10.0)[..., None, None]
        dy_sc = (
            2.0
            * torch.cosh((0.5 * (zp + zl)).clamp(-10.0, 10.0))
            * torch.sinh((0.5 * (zp - zl)).clamp(-10.0, 10.0))
        )
        u_pred = torch.asinh(
            (dy_sc / ratio_loc.float().clamp(1e-6, 1.0)[..., None, None]).clamp(
                -1e4, 1e4
            )
        )

        dl = self.dense_levels
        err_q = u_true16[..., None] - u_pred
        pb = 2.0 * torch.maximum(dl * err_q, (dl - 1.0) * err_q).mean(dim=-1)
        pb_cap = torch.where(pb < 5.0, pb, 5.0 + torch.log1p((pb - 5.0).clamp_min(0.0)))
        l_pb = ((pb_cap * sw_v).sum(dim=-1) / sw_sum * w).sum() / w_sum

        abs_e = (u_pred[..., self.med_idx] - u_true16).abs()
        r_u = ((abs_e * valid16).sum(dim=-1) / n_v.clamp_min(1.0)) / naive_u16
        r_cap = torch.where(
            r_u < 4.0, r_u, 4.0 + torch.log1p((r_u - 4.0).clamp_min(0.0))
        )
        l_ru = (r_cap * w).sum() / w_sum
        return 0.75 * l_pb + 0.25 * l_ru

    def forward(
        self,
        out: dict[str, torch.Tensor],
        futures_all: torch.Tensor,
        roles: torch.Tensor,
        var_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, v, m_cnt, _ = futures_all.shape
        # Exact float64 normalization ONLY inside no_grad (preserves 1e-12 microstrain accuracy, 0 FP64 backward!)
        with torch.no_grad():
            valid = torch.isfinite(futures_all)
            valid_f = valid.float()
            yd = futures_all.double().nan_to_num(0.0)
            sc = out["anc_scale"].clamp_min(1e-12)
            z_true = torch.asinh(
                ((yd - out["anc_loc"][..., None]) / sc[..., None]).clamp(-1e5, 1e5)
            ).float()
            smooth_boost = (
                (sc / torch.maximum(out["anc_mase"], (1.0 / self.smooth_cap) * sc))
                .clamp(1.0, self.smooth_cap)
                .float()
            )
            extrap_boost = torch.cosh(z_true.clamp(-3.0, 3.0)).clamp_max(
                self.extrap_cap
            )
            n_valid = valid_f.sum(dim=-1).clamp_min(1.0)
            naive_mae_z = (
                ((z_true - out["z_last"][..., None]).abs() * valid_f).sum(dim=-1)
                / n_valid
            ).clamp_min(0.12)
            rw = (
                torch.where(roles == 0, 1.0, self.cov_weight).float() * var_mask.float()
            )
            rw_m = rw[:, :, None].expand(b, v, m_cnt)

        l_base, pin_b, sm_b, rel_b, r_rel_b = self._single_loss_f32(
            out["base_z_all"],
            z_true,
            valid_f,
            smooth_boost,
            extrap_boost,
            naive_mae_z,
            rw_m,
            z_last=out["z_last"],
        )

        if (
            out["fused_z_last"] is not out["base_z_all"][:, :, -1]
            and self.fused_weight > 0.0
        ):
            l_fused, _, _, _, r_rel_f = self._single_loss_f32(
                out["fused_z_last"],
                z_true[:, :, -1],
                valid_f[:, :, -1],
                smooth_boost[:, :, -1],
                extrap_boost[:, :, -1],
                naive_mae_z[:, :, -1],
                rw,
                z_last=out["z_last"][:, :, -1],
            )
            total = (1.0 - self.fused_weight) * l_base + self.fused_weight * l_fused
        else:
            total = l_base
            r_rel_f = r_rel_b[:, :, -1]

        if (
            self.near16_weight > 0.0
            and futures_all.shape[-1] >= 16
            and "anc_s_loc" in out
            and "anc_last" in out
        ):
            with torch.no_grad():
                s_loc = out["anc_s_loc"].clamp_min(1e-12)
                anc_last = out["anc_last"]
                v16 = valid_f[..., :16]
                u_true16 = torch.asinh(
                    ((yd[..., :16] - anc_last[..., None]) / s_loc[..., None]).clamp(
                        -1e4, 1e4
                    )
                ).float()
                naive_u16 = (
                    (u_true16.abs() * v16).sum(dim=-1) / v16.sum(dim=-1).clamp_min(1.0)
                ).clamp_min(0.15)
                ratio_loc = (s_loc / sc).clamp(1e-6, 1.0).float()
            l_n16_b = self._near16_local_loss(
                out["base_z_all"][..., :16, :],
                out["z_last"],
                ratio_loc,
                u_true16,
                v16,
                naive_u16,
                rw_m,
            )
            if (
                out["fused_z_last"] is not out["base_z_all"][:, :, -1]
                and self.fused_weight > 0.0
            ):
                l_n16_f = self._near16_local_loss(
                    out["fused_z_last"][..., :16, :],
                    out["z_last"][:, :, -1],
                    ratio_loc[:, :, -1],
                    u_true16[:, :, -1],
                    v16[:, :, -1],
                    naive_u16[:, :, -1],
                    rw,
                )
                l_n16 = (
                    1.0 - self.fused_weight
                ) * l_n16_b + self.fused_weight * l_n16_f
            else:
                l_n16 = l_n16_b
            if "local_raw_dy" in out:
                # Direct scale-free supervision of LocalBoundaryHead's raw h=1..16 local prediction
                raw16 = out["local_raw_dy"][..., :16].float()
                e_raw = (raw16 - u_true16).abs()
                e_raw_c = torch.where(
                    e_raw < 4.0, e_raw, 4.0 + torch.log1p((e_raw - 4.0).clamp_min(0.0))
                )
                n_v16 = v16.sum(dim=-1)
                w16_ok = rw_m * ((n_v16 > 0.0) & (rw_m > 0.0)).float()
                sw16_v = v16 * self.step_w16
                l_raw_loc = (
                    (e_raw_c * sw16_v).sum(dim=-1)
                    / sw16_v.sum(dim=-1).clamp_min(1e-12)
                    * w16_ok
                ).sum() / w16_ok.sum().clamp_min(1e-12)
                l_n16 = l_n16 + 0.40 * l_raw_loc
            total = total + self.near16_weight * l_n16

        with torch.no_grad():
            tw = (roles == 0).float() * var_mask.float()
            tw_sum = tw.sum().clamp_min(1e-12)
            tgt_rel_f = (r_rel_f.clamp_max(5.0) * tw).sum() / tw_sum
            tgt_rel_b = (r_rel_b[:, :, -1].clamp_max(5.0) * tw).sum() / tw_sum
            metrics_gpu = torch.stack(
                (total.detach(), pin_b, sm_b, rel_b, tgt_rel_f, tgt_rel_b)
            )
        return total, metrics_gpu


class FastEMA:
    """Single-kernel fused EMA using torch._foreach_lerp_ (zero per-param Python loop!)."""

    def __init__(self, model: nn.Module, decay: float = 0.9993):
        self.decay = decay
        self.steps = 0
        self.names: list[str] = []
        self.params: list[torch.Tensor] = []
        self.shadows: list[torch.Tensor] = []
        for k, v in model.named_parameters():
            self.names.append(k)
            self.params.append(v)
            self.shadows.append(v.detach().float().clone())

    @torch.no_grad()
    def update(self):
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        if self.params and self.params[0].dtype == torch.float32:
            torch._foreach_lerp_(self.shadows, self.params, 1.0 - d)
        else:
            torch._foreach_lerp_(
                self.shadows, [p.detach().float() for p in self.params], 1.0 - d
            )

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: s for k, s in zip(self.names, self.shadows)}

    def load_state_dict(self, sd: dict[str, torch.Tensor]):
        for i, k in enumerate(self.names):
            if k in sd:
                self.shadows[i].copy_(sd[k].float().to(self.shadows[i].device))

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: p.detach().clone() for k, p in model.named_parameters()}
        pmap = dict(model.named_parameters())
        for k, s in zip(self.names, self.shadows):
            pmap[k].copy_(s.to(pmap[k].dtype))
        return backup


def make_param_groups(model: nn.Module, lr: float, wd: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not name.endswith(
            (
                "role_embed.weight",
                "lead_emb.weight",
                "v_res_logit",
                "future_queries",
                "lag_scale",
                "lag_k_emb",
                "self_bias",
                "dec_self_bias",
            )
        ):
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay, "lr": lr, "weight_decay": wd},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
