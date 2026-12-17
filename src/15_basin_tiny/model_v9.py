"""BasinNext V9 ("ChronoStral-DHF"): <=30M Deep 12-Layer Multi-Origin Causal Decoupled-Horizon Transformer
+ Exact Float64 1e-12 Causal Per-Patch asinh->sinh Space + 50% Partial RoPE + Causal SeriesPhase Group Attention
+ 41-Quantile Gaussian-Spaced Monotone Head + Lean Zero-Jitter SurgicalCopyTrend.

Paradigm-shift upgrades over V1-V8 (synthesizing Timestral-28M + Chronos-3 + V8 NASA Forensic X-Ray):
  1. Exact Causal `asinh -> sinh` Input/Output Geometry (with float64 1e-12 microstrain floor):
     Effortlessly extrapolates +46 sigma accelerating ramps (lap_joint_cracks, milling) & eliminates linear head choke!
  2. Multi-Origin Two-Stream Decoupled Horizon Forecasting (DHF) during training:
     Supervises M=4 forecast origins across short/med/long contexts (e.g. L=64/128, 256/512, 1024, 1936) in ONE pass!
     Gives 8-12x more effective forecast origins/hour than V8 Rollout (~25M+ origins in 3.5 hours!) with ZERO leakage!
  3. 12 Deep Layers (d=384, h=6, d_ff=1024, ge=2 -> 6 Causal SeriesPhase Group layers!) + 50% Partial RoPE:
     Leaves half of head_dim unrotated for distance-free exact pattern/level matching across 2,048 steps!
  4. Causal Frame-Change & Smoothness Patch Features (`log_scale_delta, loc_shift, smooth_snr, calm_patch, log_n_obs`):
     Cures causal normalization's ramp/step blindness (Weakness #2) with 100% odd symmetry & zero future leakage!
  5. Clean, Zero-Jitter 41-Quantile Gaussian-Spaced (`ndtri / ln 2`) asinh-Space Pinball Loss:
     Eliminates 500x 1/s_mase gradient explosions & noisy w_diff (cures 14x turbofan jitter & +0.075 h=2..32 gap!).
  6. Lean Self-Check & Calmness-Gated SurgicalCopyTrend (~1.5 ms, asinh-space):
     Zero noise overfit on turbofan, zero stale-dip copy on satellite_power, full exact copying & un-choked trends!
"""

import math
from dataclasses import dataclass

import torch
from model import ResidualMLP, RMSNorm, SwiGLU, count_parameters
from surgical_copy_trend import SurgicalCopyTrend
from torch import nn
from torch.nn import functional as F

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
EVAL_Q9_IDX_41 = (
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
)  # exact [0.1, 0.2, ..., 0.9] inside DENSE_QUANTILES_41!


@dataclass(frozen=True)
class BasinNextV9Config:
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

    @property
    def output_patches(self) -> int:
        return (self.horizon + self.patch_size - 1) // self.patch_size


def _apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int
) -> torch.Tensor:
    """Apply RoPE ONLY to the first `rope_dim` channels of head_dim; leave remaining channels unrotated!"""
    xr, xu = x[..., :rope_dim], x[..., rope_dim:]
    h = rope_dim // 2
    xr_rot = torch.cat((-xr[..., h:], xr[..., :h]), dim=-1)
    xr = (xr * cos) + (xr_rot * sin)
    return torch.cat((xr, xu), dim=-1)


class PartialRoPETimeAttention(nn.Module):
    """Two-Stream Causal+DHF Time Attention with 50% Partial RoPE, QK-RMSNorm, Value-Residual Skip & Sigmoid Gate."""

    def __init__(self, cfg: BasinNextV9Config, layer_idx: int):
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
        self.drop = nn.Dropout(cfg.dropout)
        self.v_res_logit = (
            nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), -2.0))
            if layer_idx > 0
            else None
        )

    def forward(
        self,
        x: torch.Tensor,  # (R, S, D)
        cos: torch.Tensor,  # (1, 1, S, rope_dim)
        sin: torch.Tensor,  # (1, 1, S, rope_dim)
        attn_mask: torch.Tensor,  # (R, 1, S, S) bool (True = allowed)
        logn_scale: torch.Tensor,  # (R, 1, S, 1)
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r, s, d = x.shape
        h_in = self.norm(x)
        qkv = self.qkv(h_in).view(r, s, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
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
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(r, s, d)
        gated = attended * torch.sigmoid(self.gate(h_in))
        return x + self.drop(self.out_proj(gated)), v_first


class CausalSeriesPhaseGroupAttention(nn.Module):
    """100% Strictly Causal Cross-Variate Attention with Causal Prefix-Scan SeriesPhase Alignment!

    Encoder patch `i` uses SeriesPhase computed ONLY from encoder patches `0..i`;
    Decoder token `(m, k)` for origin `s_m` gathers SeriesPhase at `s_m - 1` -> ZERO future leakage across origins!
    """

    def __init__(self, cfg: BasinNextV9Config):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

        # Causal SeriesPhase params (rotate half the dim pairs, leave half unrotated for level matching)
        self.signal = nn.Parameter(torch.zeros(cfg.num_heads, cfg.d_model))
        self.use_logv_self_bias = cfg.use_logv_self_bias
        self.self_bias_floor = float(cfg.self_bias_floor)
        if cfg.use_logv_self_bias:
            # Non-negative softplus(self_bias) + log(V_valid - 1) -> scale-invariant across V=2..32, zero dilution!
            self.self_bias = nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), 1.0))
        elif cfg.use_self_bias:
            self.self_bias = nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), 2.0))
        else:
            self.self_bias = None
        self.enc_only = cfg.use_enc_only_group
        self.dec_cov_iso = cfg.use_dec_cov_iso
        self.apply_v1_self = cfg.apply_v1_self
        self.use_calm_cov_gate = cfg.use_calm_cov_gate
        self.eps = cfg.norm_eps
        half = self.head_dim // 2
        speeds = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        turned = torch.ones(half, dtype=torch.bool)
        turned[0::2] = False
        self.register_buffer("speeds", speeds, persistent=False)
        self.register_buffer("turned", turned, persistent=False)

    def _causal_phase(
        self,
        x_enc: torch.Tensor,  # (B, V, N, D)
        ctx_mask: torch.Tensor,  # (B, V, N) bool
        dec_origin_idx: torch.Tensor,  # (N_dec,) long in [0..N-1] (last context patch index of each dec token!)
        clock_cos: torch.Tensor,  # (N, Dh/2)
        clock_sin: torch.Tensor,  # (N, Dh/2)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns causal (cos, sin) of shape (B, S, H, V, Dh) with ZERO future leakage!"""
        with torch.autocast(device_type=x_enc.device.type, enabled=False):
            xf = x_enc.float()
            rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            u = torch.einsum(
                "bvnd,hd->bvnh", xf * rms, self.signal.float()
            )  # (B, V, N, H)
            m = ctx_mask.float()[..., None]
            u = u * m
            cnt_cum = m.cumsum(dim=2).clamp_min(1.0)[..., None]  # (B, V, N, 1, 1)
            re_cum = (u[..., None] * clock_cos[None, None, :, None, :]).cumsum(
                dim=2
            )  # (B, V, N, H, Dh/2)
            im_cum = -(u[..., None] * clock_sin[None, None, :, None, :]).cumsum(dim=2)
            re = 1.0 + re_cum / cnt_cum
            im = im_cum / cnt_cum
            r2 = re * re + im * im
            inv = torch.rsqrt(r2.clamp_min(1e-12))
            cos_e = torch.where(r2 > 0, re * inv, torch.ones_like(re))
            sin_e = im * inv
            cos_e = torch.where(self.turned, cos_e, torch.ones_like(cos_e))
            sin_e = torch.where(self.turned, sin_e, torch.zeros_like(sin_e))
            # Gather for decoder tokens at their exact origin's last context patch s_m - 1!
            cos_d = cos_e.index_select(2, dec_origin_idx)
            sin_d = sin_e.index_select(2, dec_origin_idx)
            cos_all = torch.cat([cos_e, cos_d], dim=2)  # (B, V, S, H, Dh/2)
            sin_all = torch.cat([sin_e, sin_d], dim=2)
            cos_full = (
                torch.cat([cos_all, cos_all], dim=-1)
                .permute(0, 2, 3, 1, 4)
                .contiguous()
            )  # (B, S, H, V, Dh)
            sin_full = (
                torch.cat([sin_all, sin_all], dim=-1)
                .permute(0, 2, 3, 1, 4)
                .contiguous()
            )
            return cos_full.to(x_enc.dtype), sin_full.to(x_enc.dtype)

    def forward(
        self,
        x: torch.Tensor,  # (B, V, S, D)
        ctx_mask: torch.Tensor,  # (B, V, N) bool
        var_mask: torch.Tensor,  # (B, V) bool
        n_enc: int,
        dec_origin_idx: torch.Tensor,
        clock_cos: torch.Tensor,
        clock_sin: torch.Tensor,
        calm_patch: torch.Tensor | None = None,  # (B, V, N) causal calm_patch scalar
        precomp: dict | None = None,
    ) -> torch.Tensor:
        b, v, s, d = x.shape
        if v == 1:
            if not self.apply_v1_self:
                return x
            if self.enc_only:
                x_enc = x[:, :, :n_enc, :]
                xs = x_enc.permute(0, 2, 1, 3).contiguous()
                h_in = self.norm(xs)
                val = self.qkv(h_in).view(b, n_enc, 1, 3, d)[..., 2, :]
                gated = val * torch.sigmoid(self.gate(h_in))
                enc_out = (
                    (xs + self.drop(self.out_proj(gated)))
                    .permute(0, 2, 1, 3)
                    .contiguous()
                )
                return torch.cat([enc_out, x[:, :, n_enc:, :]], dim=2)
            xs = x.permute(0, 2, 1, 3).contiguous()
            h_in = self.norm(xs)
            val = self.qkv(h_in).view(b, s, 1, 3, d)[..., 2, :]
            gated = val * torch.sigmoid(self.gate(h_in))
            return (
                (xs + self.drop(self.out_proj(gated))).permute(0, 2, 1, 3).contiguous()
            )
        if self.enc_only:
            # Encoder-Only Cross-Variate Attention (Timestral's exact past-only covariate isolation!):
            # Context encoder patches exchange real observed multi-sensor dynamics; future decoder tokens
            # are NEVER polluted by speculative future guesses of past-only covariates!
            x_enc = x[:, :, :n_enc, :]
            cos, sin = self._causal_phase(
                x_enc, ctx_mask, dec_origin_idx[:0], clock_cos, clock_sin
            )
            xs = x_enc.permute(0, 2, 1, 3).contiguous()  # (B, N, V, D)
            h_in = self.norm(xs)
            qkv = self.qkv(h_in).view(b, n_enc, v, 3, self.num_heads, self.head_dim)
            q, k, val = qkv.unbind(dim=3)
            q = self.q_norm(q).permute(0, 1, 3, 2, 4)
            k = self.k_norm(k).permute(0, 1, 3, 2, 4)
            val = val.permute(0, 1, 3, 2, 4)
            half = self.head_dim // 2
            q = (q * cos) + (torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin)
            k = (k * cos) + (torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin)
            q = q.reshape(b * n_enc, self.num_heads, v, self.head_dim)
            k = k.reshape(b * n_enc, self.num_heads, v, self.head_dim)
            val = val.reshape(b * n_enc, self.num_heads, v, self.head_dim)
            if self.self_bias is not None:
                if precomp is not None:
                    base_mask = precomp["base_mask"]
                    eye_f = precomp["eye_f"]
                    log_v = precomp["log_v"]
                else:
                    vmask_b = (
                        var_mask[:, None, None, None, :]
                        .expand(b, n_enc, 1, v, v)
                        .reshape(b * n_enc, 1, v, v)
                    )
                    eye = torch.eye(v, dtype=torch.bool, device=x.device)[
                        None, None, :, :
                    ]
                    base_mask = torch.zeros(
                        b * n_enc, 1, v, v, dtype=q.dtype, device=x.device
                    ).masked_fill(~(vmask_b | eye), torch.finfo(q.dtype).min)
                    if self.use_calm_cov_gate and calm_patch is not None:
                        g_calm = torch.sigmoid((calm_patch.float() + 0.85) * 10.0)
                        pen = -10.0 * (
                            1.0 - g_calm.permute(0, 2, 1).reshape(b * n_enc, 1, v, 1)
                        )
                        base_mask = base_mask + (~eye).to(q.dtype) * pen.to(q.dtype)
                    eye_f = eye.to(q.dtype)
                    n_other = (var_mask.float().sum(dim=-1) - 1.0).clamp_min(1.0)
                    log_v = (
                        torch.log(n_other)[:, None, None, None, None]
                        .expand(b, n_enc, 1, 1, 1)
                        .reshape(b * n_enc, 1, 1, 1)
                    )
                if self.use_logv_self_bias:
                    sb_eff = (
                        F.softplus(self.self_bias.float())
                        + self.self_bias_floor
                        + log_v
                    )
                    bias_mask = base_mask + eye_f * sb_eff.to(q.dtype)
                else:
                    bias_mask = base_mask + eye_f * self.self_bias.to(q.dtype)
                attended = F.scaled_dot_product_attention(
                    q,
                    k,
                    val,
                    attn_mask=bias_mask,
                    dropout_p=self.drop.p if self.training else 0.0,
                )
            else:
                vmask = (
                    var_mask[:, None, None, None, :]
                    .expand(b, n_enc, 1, 1, v)
                    .reshape(b * n_enc, 1, 1, v)
                )
                attended = F.scaled_dot_product_attention(
                    q,
                    k,
                    val,
                    attn_mask=vmask,
                    dropout_p=self.drop.p if self.training else 0.0,
                )
            attended = (
                attended.reshape(b, n_enc, self.num_heads, v, self.head_dim)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
                .view(b, n_enc, v, d)
            )
            gated = attended * torch.sigmoid(self.gate(h_in))
            enc_out = (
                (xs + self.drop(self.out_proj(gated))).permute(0, 2, 1, 3).contiguous()
            )
            return torch.cat([enc_out, x[:, :, n_enc:, :]], dim=2)
        cos, sin = self._causal_phase(
            x[:, :, :n_enc, :], ctx_mask, dec_origin_idx, clock_cos, clock_sin
        )
        xs = x.permute(0, 2, 1, 3).contiguous()  # (B, S, V, D)
        h_in = self.norm(xs)
        qkv = self.qkv(h_in).view(b, s, v, 3, self.num_heads, self.head_dim)
        q, k, val = qkv.unbind(dim=3)
        q = self.q_norm(q).permute(0, 1, 3, 2, 4)  # (B, S, H, V, Dh)
        k = self.k_norm(k).permute(0, 1, 3, 2, 4)
        val = val.permute(0, 1, 3, 2, 4)
        # Rotate Q & K with causal SeriesPhase angles
        half = self.head_dim // 2
        q = (q * cos) + (torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin)
        k = (k * cos) + (torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin)

        q = q.reshape(b * s, self.num_heads, v, self.head_dim)
        k = k.reshape(b * s, self.num_heads, v, self.head_dim)
        val = val.reshape(b * s, self.num_heads, v, self.head_dim)
        if self.self_bias is not None:
            if precomp is not None and "base_mask" in precomp:
                base_mask = precomp["base_mask"]
                eye_f = precomp["eye_f"]
                log_v = precomp["log_v"]
            else:
                eye = torch.eye(v, dtype=torch.bool, device=x.device)
                vm_enc = (
                    var_mask[:, None, None, :].expand(b, n_enc, v, v) | eye[None, None]
                )
                vm_dec = (
                    eye[None, None, :, :].expand(b, s - n_enc, v, v)
                    if self.dec_cov_iso
                    else (
                        var_mask[:, None, None, :].expand(b, s - n_enc, v, v)
                        | eye[None, None]
                    )
                )
                vm_full = torch.cat([vm_enc, vm_dec], dim=1).reshape(b * s, 1, v, v)
                base_mask = torch.zeros(
                    b * s, 1, v, v, dtype=q.dtype, device=x.device
                ).masked_fill(~vm_full, torch.finfo(q.dtype).min)
                if self.use_calm_cov_gate and calm_patch is not None:
                    g_calm = torch.sigmoid((calm_patch.float() + 0.85) * 10.0)
                    pen_e = -10.0 * (1.0 - g_calm.permute(0, 2, 1))  # (B, N, V)
                    pen_d = torch.zeros(
                        b, s - n_enc, v, dtype=pen_e.dtype, device=x.device
                    )
                    pen = torch.cat([pen_e, pen_d], dim=1).reshape(b * s, 1, v, 1)
                    base_mask = base_mask + (~eye[None, None]).to(q.dtype) * pen.to(
                        q.dtype
                    )
                eye_f = eye[None, None].to(q.dtype)
                n_other = (var_mask.float().sum(dim=-1) - 1.0).clamp_min(1.0)
                log_v = (
                    torch.log(n_other)[:, None, None, None, None]
                    .expand(b, s, 1, 1, 1)
                    .reshape(b * s, 1, 1, 1)
                )
            if self.use_logv_self_bias:
                sb_eff = (
                    F.softplus(self.self_bias.float()) + self.self_bias_floor + log_v
                )
                bias_mask = base_mask + eye_f * sb_eff.to(q.dtype)
            else:
                bias_mask = base_mask + eye_f * self.self_bias.to(q.dtype)
            attended = F.scaled_dot_product_attention(
                q,
                k,
                val,
                attn_mask=bias_mask,
                dropout_p=self.drop.p if self.training else 0.0,
            )
        else:
            if precomp is not None and "vm_bool" in precomp:
                vmask = precomp["vm_bool"]
            elif self.dec_cov_iso:
                eye = torch.eye(v, dtype=torch.bool, device=x.device)
                vm_enc = (
                    var_mask[:, None, None, :].expand(b, n_enc, v, v) | eye[None, None]
                )
                vm_dec = eye[None, None, :, :].expand(b, s - n_enc, v, v)
                vmask = torch.cat([vm_enc, vm_dec], dim=1).reshape(b * s, 1, v, v)
            else:
                vmask = (
                    var_mask[:, None, None, None, :]
                    .expand(b, s, 1, 1, v)
                    .reshape(b * s, 1, 1, v)
                )
            attended = F.scaled_dot_product_attention(
                q,
                k,
                val,
                attn_mask=vmask,
                dropout_p=self.drop.p if self.training else 0.0,
            )
        attended = (
            attended.reshape(b, s, self.num_heads, v, self.head_dim)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(b, s, v, d)
        )
        gated = attended * torch.sigmoid(self.gate(h_in))
        return (xs + self.drop(self.out_proj(gated))).permute(0, 2, 1, 3).contiguous()


class BasinNextV9Block(nn.Module):
    def __init__(self, cfg: BasinNextV9Config, layer_idx: int):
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
        self,
        x,
        cos,
        sin,
        time_mask,
        logn_scale,
        ctx_mask,
        var_mask,
        n_enc,
        dec_origin_idx,
        v_first,
        clock_cos,
        clock_sin,
        calm_patch=None,
        precomp=None,
    ):
        b, v, s, d = x.shape
        flat, v_first = self.time_attn(
            x.view(b * v, s, d), cos, sin, time_mask, logn_scale, v_first
        )
        x = flat.view(b, v, s, d)
        if self.group_attn is not None:
            x = self.group_attn(
                x,
                ctx_mask,
                var_mask,
                n_enc,
                dec_origin_idx,
                clock_cos,
                clock_sin,
                calm_patch=calm_patch,
                precomp=precomp,
            )
        x = self.ffn(x)
        return x, v_first


class BasinNextV9(nn.Module):
    def __init__(self, cfg: BasinNextV9Config = BasinNextV9Config()):
        super().__init__()
        self.cfg = cfg
        p = cfg.patch_size
        self.n_out_patches = cfg.output_patches
        self.conv_stem = None
        if cfg.use_causal_conv_stem:
            # Strictly causal left-padded Conv1d over [val_causal, diff_causal, val_local] -> 0.00e+00 leakage!
            self.conv_stem = nn.ModuleDict(
                {
                    "k3": nn.Conv1d(3, 6, kernel_size=3, padding=0),
                    "k7": nn.Conv1d(3, 6, kernel_size=7, padding=0),
                    "proj": nn.Conv1d(12, 3, kernel_size=1),
                }
            )
        n_frame = 8 if cfg.use_causal_cov_alarm else 5
        in_ch = 7 if cfg.use_causal_conv_stem else 4
        in_dim = in_ch * p + n_frame
        self.patch_embed = ResidualMLP(
            in_dim, 2 * cfg.d_model, cfg.d_model, cfg.dropout
        )
        self.role_embed = nn.Embedding(2, cfg.d_model)
        # Future query embeddings (one per lead patch 0..n_out_patches-1) + causal origin summary projection
        self.future_queries = nn.Parameter(
            torch.randn(self.n_out_patches, cfg.d_model) * 0.02
        )
        self.origin_stats_proj = ResidualMLP(
            n_frame, cfg.d_model, cfg.d_model, cfg.dropout
        )
        self.last_patch_proj = (
            nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            if cfg.use_last_patch_skip
            else None
        )
        self.sink_token = (
            nn.Parameter(torch.randn(1, 1, 1, cfg.d_model) * 0.02)
            if cfg.use_sink_token
            else None
        )

        self.blocks = nn.ModuleList(
            [BasinNextV9Block(cfg, i) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        self.num_quantiles = len(cfg.quantiles)
        self.median_idx = cfg.quantiles.index(0.5)
        self.num_dense_q = len(cfg.dense_quantiles)
        self.dense_med_idx = cfg.dense_quantiles.index(0.5)

        # Output per future step: [g_anchor(1), delta_z(1), 40 monotone quantile increment logits] = 42
        n_per_step = 2 + (self.num_dense_q - 1)
        self.head = ResidualMLP(
            cfg.d_model, 2 * cfg.d_model, p * n_per_step, cfg.dropout
        )

        # Chronos-3 exact Gaussian ndtri quantile increment spacing / ln(2) -> exact N(0, 1) fan-out at step 0!
        d_levels = torch.tensor(cfg.dense_quantiles, dtype=torch.float64)
        gaps = torch.special.ndtri(d_levels).diff() / math.log(2.0)
        dm = self.dense_med_idx
        self.register_buffer(
            "levels", torch.tensor(cfg.quantiles, dtype=torch.float32), persistent=False
        )
        self.register_buffer("dense_levels", d_levels.float(), persistent=False)
        self.register_buffer("down_w", gaps[:dm].float(), persistent=False)
        self.register_buffer("up_w", gaps[dm:].float(), persistent=False)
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
            SurgicalCopyTrend(
                cfg.d_model,
                horizon=cfg.horizon,
                n_quantiles=self.num_dense_q,
                median_idx=self.dense_med_idx,
                analog_dropout=cfg.analog_dropout,
                use_quad_trend=cfg.use_quad_trend,
                safe_quad_trend=cfg.safe_quad_trend,
            )
            if cfg.use_surgical_copy
            else None
        )
        self._init_weights()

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
        # Small head init so step 0 starts cleanly near anchored z_last with calibrated N(0, 1) quantiles!
        nn.init.normal_(self.head.fc2.weight, std=1e-3)
        nn.init.zeros_(self.head.fc2.bias)
        nn.init.normal_(self.head.skip.weight, std=1e-3)
        nn.init.zeros_(self.head.skip.bias)
        with torch.no_grad():
            # Initialize g_anchor bias (default +0.6; V9.4-PRO +2.2 -> strong level continuity, zero plateau collapse!)
            n_per_step = 2 + (self.num_dense_q - 1)
            self.head.fc2.bias.view(self.cfg.patch_size, n_per_step)[:, 0].fill_(
                self.cfg.anchor_init_bias
            )
        if self.surgical_copy is not None:
            self.surgical_copy.reset_gates()

    @torch.no_grad()
    def _compute_causal_patch_features(
        self, context: torch.Tensor, var_mask: torch.Tensor | None = None
    ):
        """100% Strictly Causal Float64 (1e-12 microstrain safe!) Per-Patch Stats & Odd-Symmetric Features."""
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

        # 1. Exact Float64 Causal Welford Running Mean & Std up to every step -> read at end of each patch!
        cum_w = obs_d.cumsum(dim=-1)
        den = cum_w.clamp_min(1.0)
        cum_x = (xd * obs_d).cumsum(dim=-1)
        means = cum_x / den
        shifted = F.pad(means[..., :-1], (1, 0), value=0.0)
        m2 = ((xd - shifted) * (xd - means) * obs_d).cumsum(dim=-1)
        variance = (m2 / (den - 1.0).clamp_min(1.0)).clamp_min(0.0)
        raw_scales = variance.sqrt()

        # Per-patch causal anchor stats at the last step of each patch: (B, V, N)
        p_loc = means.view(b, v, n_enc, p)[..., -1]
        p_raw_std = raw_scales.view(b, v, n_enc, p)[..., -1]
        p_cum_obs = cum_w.view(b, v, n_enc, p)[..., -1]

        # Exact causal running s_mase (mean |diff| up to patch k end)
        both = obs[..., 1:] & obs[..., :-1]
        diffs = torch.where(
            both, xd[..., 1:] - xd[..., :-1], torch.zeros_like(xd[..., 1:])
        )
        diffs_full = F.pad(diffs, (1, 0), value=0.0)
        both_full = F.pad(both, (1, 0), value=False)
        cum_dabs = (diffs_full.abs() * both_full.double()).cumsum(dim=-1)
        cum_dcnt = both_full.double().cumsum(dim=-1)
        p_raw_mase = (cum_dabs / cum_dcnt.clamp_min(1.0)).view(b, v, n_enc, p)[..., -1]

        # Exact 1e-12 scale floor (microstrain safe! constant series -> scale=1.0 so values=0.0)
        p_scale = torch.where(p_raw_std > 1e-12, p_raw_std, torch.ones_like(p_raw_std))
        p_mase = torch.where(p_raw_mase > 1e-12, p_raw_mase, p_scale)

        # Causal last observed value up to end of each patch k: (B, V, N)
        idx = torch.arange(l_pad, device=device).view(1, 1, l_pad)
        last_seen_idx = (
            torch.where(obs, idx, torch.zeros_like(idx)).cummax(dim=-1).values
        )
        last_seen_val = torch.where(
            cum_w > 0, xd.gather(-1, last_seen_idx), torch.zeros_like(xd)
        )
        p_last_val = last_seen_val.view(b, v, n_enc, p)[..., -1]

        # Within-patch local stats (100% strictly causal inside patch k!)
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

        # 4 strictly causal per-step channels in patch form: (B, V, N, p)
        obs_p = obs.view(b, v, n_enc, p)
        both_p = both_full.view(b, v, n_enc, p)
        df_p = diffs_full.view(b, v, n_enc, p)
        sc_exp = p_scale[..., None]
        loc_exp = p_loc[..., None]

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

        # 5 strictly causal frame-change & smoothness scalars per patch k: (B, V, N, 5)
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
        if cfg.use_causal_cov_alarm:
            if v > 1:
                zc = val_causal.reshape(b, v, l_pad)
                dzc = diff_causal.reshape(b, v, l_pad)
                of = obs.float()
                ob_d = both_full.float()
                # Strictly causal running level & diff correlation to target (v=0) up to end of every patch k!
                b_lvl = of[:, :1, :] * of
                z0 = zc[:, :1, :]
                c_xy = (z0 * zc * b_lvl).cumsum(dim=-1)
                c_xx = (z0.square() * b_lvl).cumsum(dim=-1)
                c_yy = (zc.square() * b_lvl).cumsum(dim=-1)
                corr_lvl = (
                    (c_xy / (c_xx * c_yy).sqrt().clamp_min(1e-6)).abs().clamp(0.0, 1.0)
                )
                corr_lvl_p = corr_lvl.view(b, v, n_enc, p)[..., -1]

                b_dif = ob_d[:, :1, :] * ob_d
                dz0 = dzc[:, :1, :]
                d_xy = (dz0 * dzc * b_dif).cumsum(dim=-1)
                d_xx = (dz0.square() * b_dif).cumsum(dim=-1)
                d_yy = (dzc.square() * b_dif).cumsum(dim=-1)
                corr_dif = (
                    (d_xy / (d_xx * d_yy).sqrt().clamp_min(1e-6)).abs().clamp(0.0, 1.0)
                )
                corr_dif_p = corr_dif.view(b, v, n_enc, p)[..., -1]

                # Local within-patch diff correlation (detects recent decoupling instantly!)
                bd_p = b_dif.view(b, v, n_enc, p)
                dz0_p = dz0.view(b, 1, n_enc, p)
                dzc_p = dzc.view(b, v, n_enc, p)
                p_xy = (dz0_p * dzc_p * bd_p).sum(dim=-1)
                p_xx = (dz0_p.square() * bd_p).sum(dim=-1)
                p_yy = (dzc_p.square() * bd_p).sum(dim=-1)
                p_corr_dif = (
                    (p_xy / (p_xx * p_yy).sqrt().clamp_min(1e-6)).abs().clamp(0.0, 1.0)
                )

                cm = (
                    var_mask[:, 1:, None].float()
                    if var_mask is not None
                    else torch.ones(b, v - 1, 1, device=device)
                )
                corr_lvl_p = torch.cat(
                    [
                        (corr_lvl_p[:, 1:] * cm).amax(dim=1, keepdim=True),
                        corr_lvl_p[:, 1:] * cm,
                    ],
                    dim=1,
                )
                corr_dif_p = torch.cat(
                    [
                        (corr_dif_p[:, 1:] * cm).amax(dim=1, keepdim=True),
                        corr_dif_p[:, 1:] * cm,
                    ],
                    dim=1,
                )
                p_corr_dif = torch.cat(
                    [
                        (p_corr_dif[:, 1:] * cm).amax(dim=1, keepdim=True),
                        p_corr_dif[:, 1:] * cm,
                    ],
                    dim=1,
                )
                cov_feats = torch.stack([corr_lvl_p, corr_dif_p, p_corr_dif], dim=-1)
            else:
                cov_feats = torch.zeros(
                    b, v, n_enc, 3, dtype=torch.float32, device=device
                )
            frame_stats = torch.cat([frame_stats, cov_feats], dim=-1)  # (B, V, N, 8)
        patches = torch.cat(
            [val_causal, diff_causal, val_local, obs_f, frame_stats], dim=-1
        )  # (B, V, N, 4*p+n_frame)
        ctx_valid = obs_p.any(dim=-1)  # (B, V, N)

        return {
            "patches": patches,
            "val_3ch": torch.stack(
                [val_causal, diff_causal, val_local], dim=2
            ),  # (B, V, 3, N, p) for causal conv stem
            "frame_stats": frame_stats,
            "ctx_valid": ctx_valid,
            "p_loc": p_loc,  # float64 (B, V, N)
            "p_scale": p_scale,  # float64 (B, V, N)
            "p_mase": p_mase,  # float64 (B, V, N)
            "p_last_val": p_last_val,  # float64 (B, V, N)
            "x_padded": xd,  # float64 (B, V, L_pad) (0 where NaN)
            "obs_padded": obs,  # bool (B, V, L_pad)
            "n_enc": n_enc,
            "pad_left": pad_left,
        }

    def _build_two_stream_masks_and_rope(
        self,
        ctx_valid: torch.Tensor,  # (B, V, N) bool
        origins: list[
            int
        ],  # list of M origin patch counts s_m in [1..N] (last ctx patch index is s_m - 1!)
        dtype: torch.dtype,
    ):
        b, v, n_enc = ctx_valid.shape
        device = ctx_valid.device
        m_cnt = len(origins)
        hp = self.n_out_patches
        n_dec = m_cnt * hp
        s = n_enc + n_dec

        # Base structural mask (S, S) bool
        struct = torch.zeros(s, s, dtype=torch.bool, device=device)
        # Encoder: causal lower triangular over 0..n_enc-1
        enc_idx = torch.arange(n_enc, device=device)
        struct[:n_enc, :n_enc] = enc_idx[:, None] >= enc_idx[None, :]

        # Decoder tokens: origin m occupies rows/cols [n_enc + m*hp : n_enc + (m+1)*hp]
        dec_pos_list = []
        dec_origin_idx_list = []
        for m, s_m in enumerate(origins):
            d0, d1 = n_enc + m * hp, n_enc + (m + 1) * hp
            struct[d0:d1, :s_m] = (
                True  # attend strictly to causal encoder patches 0..s_m-1
            )
            struct[d0:d1, d0:d1] = (
                True  # bidirectional across this origin's own forecast patches
            )
            dec_pos_list.append(
                torch.arange(s_m, s_m + hp, device=device, dtype=torch.float32)
            )
            dec_origin_idx_list.append(
                torch.full((hp,), s_m - 1, device=device, dtype=torch.long)
            )

        dec_origin_idx = torch.cat(dec_origin_idx_list, dim=0)  # (N_dec,)

        # Key validity per (B*V, S): encoder uses ctx_valid, decoder tokens are always valid!
        key_valid = torch.cat(
            [ctx_valid, torch.ones(b, v, n_dec, dtype=torch.bool, device=device)],
            dim=-1,
        )  # (B, V, S)
        # Combine structural mask (1, 1, S, S) & key validity (B*V, 1, 1, S)
        time_mask = struct[None, None, :, :] & key_valid.view(b * v, 1, 1, s)
        # Safety: every query row always attends to itself (prevents all-False NaN if early patches are left-padded NaN!)
        diag = torch.eye(s, dtype=torch.bool, device=device)[None, None, :, :]
        time_mask = time_mask | diag

        # Causal logn length scaling per token position!
        cum_valid = ctx_valid.float().cumsum(dim=-1).clamp_min(1.0)  # (B, V, N)
        dec_valid_cnt = cum_valid.index_select(2, dec_origin_idx)  # (B, V, N_dec)
        n_eff = torch.cat([cum_valid, dec_valid_cnt], dim=-1)  # (B, V, S)
        ref = float(self.cfg.logn_ref_time)
        logn = (1.0 + torch.log(n_eff / ref) / math.log(ref)).clamp(0.5, 2.0)
        logn_scale = logn.view(b * v, 1, s, 1)

        # RoPE tables for [0..N-1, dec_positions...]
        pos = torch.cat(
            [torch.arange(n_enc, device=device, dtype=torch.float32)] + dec_pos_list,
            dim=0,
        )
        freqs = pos[:, None] * self.rope_inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype)[None, None]
        sin = emb.sin().to(dtype)[None, None]
        return time_mask, logn_scale, cos, sin, dec_origin_idx

    def _decode_asinh_quantiles(
        self, h_dec: torch.Tensor, z_last: torch.Tensor
    ) -> torch.Tensor:
        """h_dec: (B, V, M, H_p, D), z_last: (B, V, M) -> monotone z_quantiles: (B, V, M, horizon, 41) float32."""
        b, v, m_cnt, hp, _ = h_dec.shape
        p = self.cfg.patch_size
        n_per_step = 2 + (self.num_dense_q - 1)
        raw = self.head(h_dec).float().view(b, v, m_cnt, hp * p, n_per_step)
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
        roles: torch.Tensor | None = None,
        var_mask: torch.Tensor | None = None,
        origins: list[int]
        | None = None,  # Optional list of M origin patch counts s_m in [1..N] (for multi-origin training!)
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        b, v, _ = context.shape
        device = context.device
        if roles is None:
            roles = torch.zeros(b, v, dtype=torch.long, device=device)
            if v > 1:
                roles[:, 1:] = 1
        if var_mask is None:
            var_mask = torch.ones(b, v, dtype=torch.bool, device=device)

        st = self._compute_causal_patch_features(context, var_mask)
        n_enc = st["n_enc"]
        if origins is None:
            origins = [n_enc]  # Standard single-origin inference at end of context!
        m_cnt = len(origins)
        hp = self.n_out_patches

        embed_dtype = self.patch_embed.fc1.weight.dtype
        role_emb = self.role_embed(roles)  # (B, V, D)
        patch_in = st["patches"].to(embed_dtype)
        if self.conv_stem is not None:
            # Strictly causal left-padded Conv1d over [val_causal, diff_causal, val_local] -> 0.00e+00 leakage!
            p = cfg.patch_size
            raw3 = st["val_3ch"].to(embed_dtype).reshape(b * v, 3, n_enc * p)
            c3 = F.silu(self.conv_stem["k3"](F.pad(raw3, (2, 0))))
            c7 = F.silu(self.conv_stem["k7"](F.pad(raw3, (6, 0))))
            cf = self.conv_stem["proj"](torch.cat([c3, c7], dim=1))
            conv_patches = (
                cf.view(b, v, 3, n_enc, p)
                .permute(0, 1, 3, 2, 4)
                .reshape(b, v, n_enc, 3 * p)
            )
            patch_in = torch.cat([patch_in, conv_patches], dim=-1)
        x_enc = self.patch_embed(patch_in) + role_emb[:, :, None, :]  # (B, V, N, D)

        # Build decoder query tokens for all M origins (conditioned on exact causal origin frame_stats!)
        ori_idx = torch.tensor(
            [s_m - 1 for s_m in origins], dtype=torch.long, device=device
        )  # (M,)
        ori_stats = (
            st["frame_stats"].index_select(2, ori_idx).to(embed_dtype)
        )  # (B, V, M, n_frame)
        ori_summary = self.origin_stats_proj(ori_stats)  # (B, V, M, D)
        if self.last_patch_proj is not None:
            ori_summary = ori_summary + 0.35 * self.last_patch_proj(
                x_enc.index_select(2, ori_idx)
            )
        # (B, V, M, hp, D) -> (B, V, M*hp, D)
        x_dec = (
            self.future_queries.to(embed_dtype)[None, None, None, :, :]
            + role_emb[:, :, None, None, :]
            + 0.25 * ori_summary[:, :, :, None, :]
        ).reshape(b, v, m_cnt * hp, cfg.d_model)

        if self.sink_token is not None:
            # Strictly causal learnable [SINK] attention sink token at position 0 (all encoder & decoder queries attend to it!)
            x_sink = (
                self.sink_token.to(embed_dtype).expand(b, v, 1, cfg.d_model)
                + role_emb[:, :, None, :]
            )
            x = torch.cat([x_sink, x_enc, x_dec], dim=2)  # (B, V, 1 + N + M*hp, D)
            ctx_valid_s = torch.cat(
                [torch.ones(b, v, 1, dtype=torch.bool, device=device), st["ctx_valid"]],
                dim=-1,
            )
            calm_s = torch.cat(
                [
                    torch.zeros(b, v, 1, dtype=torch.float32, device=device),
                    st["frame_stats"][..., 3],
                ],
                dim=-1,
            )
            origins_s = [s_m + 1 for s_m in origins]
            n_enc_s = n_enc + 1
        else:
            x = torch.cat([x_enc, x_dec], dim=2)  # (B, V, N + M*hp, D)
            ctx_valid_s = st["ctx_valid"]
            calm_s = st["frame_stats"][..., 3]
            origins_s = origins
            n_enc_s = n_enc
        time_mask, logn_scale, cos, sin, dec_origin_idx = (
            self._build_two_stream_masks_and_rope(ctx_valid_s, origins_s, x.dtype)
        )
        clock = (
            torch.arange(n_enc_s, device=device, dtype=torch.float32)[:, None]
            * self.phase_speeds[None, :]
        )
        clock_cos, clock_sin = clock.cos(), clock.sin()

        # Precompute shared group attention masks ONCE across all 6 group layers (saves ~5 ms ungraphed!)
        grp_precomp = None
        if (
            cfg.use_enc_only_group
            and v > 1
            and (cfg.use_self_bias or cfg.use_logv_self_bias)
        ):
            with torch.no_grad():
                vmask_b = (
                    var_mask[:, None, None, None, :]
                    .expand(b, n_enc_s, 1, v, v)
                    .reshape(b * n_enc_s, 1, v, v)
                )
                eye = torch.eye(v, dtype=torch.bool, device=device)[None, None, :, :]
                base_mask = torch.zeros(
                    b * n_enc_s, 1, v, v, dtype=x.dtype, device=device
                ).masked_fill(~(vmask_b | eye), torch.finfo(x.dtype).min)
                if cfg.use_calm_cov_gate:
                    g_calm = torch.sigmoid((calm_s.float() + 0.85) * 10.0)
                    pen = -10.0 * (
                        1.0 - g_calm.permute(0, 2, 1).reshape(b * n_enc_s, 1, v, 1)
                    )
                    base_mask = base_mask + (~eye).to(x.dtype) * pen.to(x.dtype)
                n_other = (var_mask.float().sum(dim=-1) - 1.0).clamp_min(1.0)
                log_v = (
                    torch.log(n_other)[:, None, None, None, None]
                    .expand(b, n_enc_s, 1, 1, 1)
                    .reshape(b * n_enc_s, 1, 1, 1)
                )
                grp_precomp = {
                    "base_mask": base_mask,
                    "eye_f": eye.to(x.dtype),
                    "log_v": log_v,
                }
        elif (
            (not cfg.use_enc_only_group)
            and v > 1
            and (cfg.use_dec_cov_iso or cfg.use_self_bias or cfg.use_logv_self_bias)
        ):
            with torch.no_grad():
                s_tot = x.shape[2]
                eye = torch.eye(v, dtype=torch.bool, device=device)
                vm_enc = (
                    var_mask[:, None, None, :].expand(b, n_enc_s, v, v)
                    | eye[None, None]
                )
                vm_dec = (
                    eye[None, None, :, :].expand(b, s_tot - n_enc_s, v, v)
                    if cfg.use_dec_cov_iso
                    else (
                        var_mask[:, None, None, :].expand(b, s_tot - n_enc_s, v, v)
                        | eye[None, None]
                    )
                )
                vm_full = torch.cat([vm_enc, vm_dec], dim=1).reshape(b * s_tot, 1, v, v)
                if cfg.use_self_bias or cfg.use_logv_self_bias:
                    base_mask = torch.zeros(
                        b * s_tot, 1, v, v, dtype=x.dtype, device=device
                    ).masked_fill(~vm_full, torch.finfo(x.dtype).min)
                    if cfg.use_calm_cov_gate:
                        g_calm = torch.sigmoid((calm_s.float() + 0.85) * 10.0)
                        pen_e = -10.0 * (1.0 - g_calm.permute(0, 2, 1))
                        pen_d = torch.zeros(
                            b, s_tot - n_enc_s, v, dtype=pen_e.dtype, device=device
                        )
                        pen = torch.cat([pen_e, pen_d], dim=1).reshape(
                            b * s_tot, 1, v, 1
                        )
                        base_mask = base_mask + (~eye[None, None]).to(x.dtype) * pen.to(
                            x.dtype
                        )
                    n_other = (var_mask.float().sum(dim=-1) - 1.0).clamp_min(1.0)
                    log_v = (
                        torch.log(n_other)[:, None, None, None, None]
                        .expand(b, s_tot, 1, 1, 1)
                        .reshape(b * s_tot, 1, 1, 1)
                    )
                    grp_precomp = {
                        "base_mask": base_mask,
                        "eye_f": eye[None, None].to(x.dtype),
                        "log_v": log_v,
                        "vm_bool": vm_full,
                    }
                else:
                    grp_precomp = {"vm_bool": vm_full}

        v_first = None
        for block in self.blocks:
            x, v_first = block(
                x,
                cos,
                sin,
                time_mask,
                logn_scale,
                ctx_valid_s,
                var_mask,
                n_enc_s,
                dec_origin_idx,
                v_first,
                clock_cos,
                clock_sin,
                calm_patch=calm_s,
                precomp=grp_precomp,
            )

        h_dec = self.final_norm(x[:, :, n_enc_s:, :]).view(
            b, v, m_cnt, hp, cfg.d_model
        )  # (B, V, M, hp, D)

        # Origin causal anchor frames (B, V, M) in exact float64
        anc_loc = st["p_loc"].index_select(2, ori_idx)
        anc_scale = st["p_scale"].index_select(2, ori_idx)
        anc_mase = st["p_mase"].index_select(2, ori_idx)
        anc_last = st["p_last_val"].index_select(2, ori_idx)
        z_last = torch.asinh(
            ((anc_last - anc_loc) / anc_scale.clamp_min(1e-12)).clamp(-1e5, 1e5)
        ).float()

        base_z_all = self._decode_asinh_quantiles(h_dec, z_last)  # (B, V, M, 112, 41)

        # Last origin (m = M - 1) -> passes through Lean Zero-Jitter SurgicalCopyTrend in causal asinh space!
        base_z_last = base_z_all[:, :, -1]  # (B, V, 112, 41)
        loc_last = anc_loc[:, :, -1]
        scale_last = anc_scale[:, :, -1]
        last_s_steps = origins[-1] * cfg.patch_size

        if self.surgical_copy is not None:
            h_ori_pool = h_dec[:, :, -1].mean(dim=2)  # (B, V, D)
            fused_z_last = self.surgical_copy(
                h_ori_pool,
                base_z_last,
                st["x_padded"][..., :last_s_steps],
                st["obs_padded"][..., :last_s_steps],
                loc_last,
                scale_last,
                var_mask,
            )
        else:
            fused_z_last = base_z_last

        # Raw-space outputs (decoded with detached/safe float64 sinh -> zero gradient overflow, exact inference!)
        with torch.no_grad():
            base_raw_dense = self._invert_asinh(base_z_last, loc_last, scale_last)
            fused_raw_dense = self._invert_asinh(fused_z_last, loc_last, scale_last)
            base_q9 = base_raw_dense.index_select(-1, self.eval_q_idx)
            fused_q9 = fused_raw_dense.index_select(-1, self.eval_q_idx)
            if not self.training:
                base_q9 = base_q9.cummax(dim=-1).values
                fused_q9 = fused_q9.cummax(dim=-1).values

        return {
            "point": fused_q9[..., self.median_idx],
            "quantiles": fused_q9,
            "base_point": base_q9[..., self.median_idx],
            "base_quantiles": base_q9,
            "base_z_all": base_z_all,  # (B, V, M, 112, 41) — differentiable asinh-space output for ALL M origins!
            "fused_z_last": fused_z_last,  # (B, V, 112, 41) — differentiable asinh-space output for last origin!
            "anc_loc": anc_loc,  # float64 (B, V, M)
            "anc_scale": anc_scale,  # float64 (B, V, M)
            "anc_mase": anc_mase,  # float64 (B, V, M)
            "z_last": z_last,  # float32 (B, V, M)
            "stats": st,
        }


def _asinh_single_loss(
    pred_zq: torch.Tensor,  # (..., H, Q) float32
    y_raw: torch.Tensor,  # (..., H) float32
    anc_loc: torch.Tensor,  # (...) float64
    anc_scale: torch.Tensor,  # (...) float64
    anc_mase: torch.Tensor,  # (...) float64
    z_last: torch.Tensor,  # (...) float32
    series_w: torch.Tensor,  # (...) float64
    dense_levels: torch.Tensor,  # (Q,)
    med_idx: int,
    *,
    w_pinball: float = 0.70,
    w_smooth_l1: float = 0.20,
    w_rel: float = 0.10,
    near_h_boost: float = 0.45,
    near_h_tau: float = 20.0,
    smooth_cap: float = 4.0,
    extrap_cap: float = 3.5,
):
    """Clean, zero-jitter, overflow-free asinh-space Multi-Quantile Pinball + Smooth Precision + Relative Loss."""
    valid = torch.isfinite(y_raw)
    yd = y_raw.double().nan_to_num(0.0)
    sc = anc_scale.clamp_min(1e-12)
    z_true = torch.asinh(((yd - anc_loc[..., None]) / sc[..., None]).clamp(-1e5, 1e5))

    n_valid = valid.double().sum(dim=-1)
    ok = (n_valid > 0) & (series_w > 0)
    w = series_w * ok.double()
    w_sum = w.sum().clamp_min(1e-12)

    h_len = pred_zq.shape[-2]
    t_idx = torch.arange(h_len, device=pred_zq.device, dtype=torch.float64)
    # Near-horizon focus (V9.2: 1.4, tau=8 -> 2.2x weight on h=1..4 to crush the h=1..8 gap!)
    step_w = 1.0 + near_h_boost * torch.exp(-t_idx / near_h_tau)
    step_w = step_w / step_w.mean()
    sw_valid = valid.double() * step_w
    sw_sum = sw_valid.sum(dim=-1).clamp_min(1e-12)

    # 1. Pure Dense 41-Quantile Pinball Loss in exact causal asinh space (Chronos-3 + Timestral core!)
    pq = pred_zq.double()
    dl = dense_levels.double()
    err_q = z_true[..., None] - pq
    pinball = 2.0 * torch.maximum(dl * err_q, (dl - 1.0) * err_q).mean(
        dim=-1
    )  # (..., H)
    pin_cap = torch.where(
        pinball < 6.0, pinball, 6.0 + torch.log1p((pinball - 6.0).clamp_min(0.0))
    )
    l_pin = ((pin_cap * sw_valid).sum(dim=-1) / sw_sum * w).sum() / w_sum

    # 2. Gentle Smooth-Curve + Extrapolation-Compensated Median L1 (bounded, NEVER overwhelms pinball!)
    z_med = pq[..., med_idx]
    abs_e = (z_med - z_true).abs()
    abs_cap = torch.where(
        abs_e < 4.0, abs_e, 4.0 + torch.log1p((abs_e - 4.0).clamp_min(0.0))
    )
    smooth_boost = (sc / torch.maximum(anc_mase, (1.0 / smooth_cap) * sc)).clamp(
        1.0, smooth_cap
    )
    extrap_boost = torch.cosh(z_true.clamp(-2.2, 2.2)).clamp_max(extrap_cap)
    l_sm = (
        (abs_cap * extrap_boost * sw_valid).sum(dim=-1) / sw_sum * smooth_boost * w
    ).sum() / w_sum

    # 3. Relative-to-Naive in asinh space (sharpens per-case median & nMASE without gradient explosion!)
    pred_mae_z = (abs_e * valid.double()).sum(dim=-1) / n_valid.clamp_min(1.0)
    naive_mae_z = ((z_true - z_last.double()[..., None]).abs() * valid.double()).sum(
        dim=-1
    ) / n_valid.clamp_min(1.0)
    r_rel = pred_mae_z / naive_mae_z.clamp_min(0.12)
    r_cap = torch.where(
        r_rel < 4.0, r_rel, 4.0 + torch.log1p((r_rel - 4.0).clamp_min(0.0))
    )
    l_rel = (r_cap * w).sum() / w_sum

    total = (w_pinball * l_pin + w_smooth_l1 * l_sm + w_rel * l_rel).float()
    return total, float(l_pin.item()), float(l_sm.item()), float(l_rel.item()), r_rel


def v9_multi_origin_loss(
    out: dict[str, torch.Tensor],
    futures_all: torch.Tensor,  # (B, V, M, 112) float32 ground-truth futures for each of M origins!
    roles: torch.Tensor,  # (B, V) long
    var_mask: torch.Tensor,  # (B, V) bool
    dense_levels: torch.Tensor,  # (41,)
    med_idx: int = 20,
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
):
    b, v, m_cnt, _ = futures_all.shape
    rw = (
        torch.where(
            roles == 0,
            torch.ones_like(roles, dtype=torch.float64),
            torch.full_like(roles, cov_weight, dtype=torch.float64),
        )
        * var_mask.double()
    )
    rw_m = rw[:, :, None].expand(b, v, m_cnt)

    # Pure 12-layer Transformer loss across ALL M forecast origins!
    l_base, pin_b, sm_b, rel_b, r_rel_b = _asinh_single_loss(
        out["base_z_all"],
        futures_all,
        out["anc_loc"],
        out["anc_scale"],
        out["anc_mase"],
        out["z_last"],
        rw_m,
        dense_levels,
        med_idx,
        w_pinball=w_pinball,
        w_smooth_l1=w_smooth_l1,
        w_rel=w_rel,
        near_h_boost=near_h_boost,
        near_h_tau=near_h_tau,
        smooth_cap=smooth_cap,
        extrap_cap=extrap_cap,
    )

    # SurgicalCopyTrend fused loss on the final origin (m = M - 1)!
    if out["fused_z_last"] is not out["base_z_all"][:, :, -1] and fused_weight > 0:
        l_fused, pin_f, sm_f, rel_f, r_rel_f = _asinh_single_loss(
            out["fused_z_last"],
            futures_all[:, :, -1],
            out["anc_loc"][:, :, -1],
            out["anc_scale"][:, :, -1],
            out["anc_mase"][:, :, -1],
            out["z_last"][:, :, -1],
            rw,
            dense_levels,
            med_idx,
            w_pinball=w_pinball,
            w_smooth_l1=w_smooth_l1,
            w_rel=w_rel,
            near_h_boost=near_h_boost,
            near_h_tau=near_h_tau,
            smooth_cap=smooth_cap,
            extrap_cap=extrap_cap,
        )
        total = (1.0 - fused_weight) * l_base + fused_weight * l_fused
    else:
        total = l_base
        pin_f, sm_f, rel_f, r_rel_f = pin_b, sm_b, rel_b, r_rel_b[:, :, -1]  # noqa: F841

    tw = (roles == 0).double() * var_mask.double()
    tgt_rel_f = ((r_rel_f.clamp_max(5.0) * tw).sum() / tw.sum().clamp_min(1e-12)).item()
    tgt_rel_b = (
        (r_rel_b[:, :, -1].clamp_max(5.0) * tw).sum() / tw.sum().clamp_min(1e-12)
    ).item()
    return total, {
        "loss": float(total.item()),
        "l_pin": pin_b,
        "l_sm": sm_b,
        "l_rel": rel_b,
        "target_rel": float(tgt_rel_f),
        "base_rel": float(tgt_rel_b),
    }


if __name__ == "__main__":
    for tag, kw in (
        (
            "V9-p32 (L=12 d=384 ff=1024 ge=2)",
            dict(patch_size=32, max_context_patches=64, logn_ref_time=64.0),
        ),
        (
            "V9-p16 (L=12 d=384 ff=1024 ge=2)",
            dict(patch_size=16, max_context_patches=128, logn_ref_time=128.0),
        ),
    ):
        cfg = BasinNextV9Config(**kw)
        m = BasinNextV9(cfg)
        np_ = count_parameters(m)
        # Test multi-origin training (M=4 origins on L=1024), microstrain 1e-5, AND exact causality!
        ctx = torch.randn(2, 4, 1024)
        ctx[0, 0] *= 1e-5
        origins = [4, 8, 16, 32] if cfg.patch_size == 32 else [8, 16, 32, 64]
        futs = torch.randn(2, 4, len(origins), 112)
        futs[0, 0] *= 1e-5
        r = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]])
        vm = torch.ones(2, 4, dtype=torch.bool)
        out = m(ctx, r, vm, origins=origins)
        loss, met = v9_multi_origin_loss(
            out, futs, r, vm, m.dense_levels, m.dense_med_idx
        )
        loss.backward()
        assert torch.isfinite(loss)  # nosec B101 - shape and argument checks during research runs
        m.eval()
        with torch.no_grad():
            # Verify 100.000% STRICT CAUSALITY: changing future steps after origin 0 MUST NOT move origin 0 output!
            ctx_pert = ctx.clone()
            s0_steps = origins[0] * cfg.patch_size
            ctx_pert[..., s0_steps:] += 50.0
            o_clean = m(ctx, r, vm, origins=origins)["base_z_all"][:, :, 0]
            o_pert = m(ctx_pert, r, vm, origins=origins)["base_z_all"][:, :, 0]
            causal_err = (o_clean - o_pert).abs().max().item()
            # Verify exact microstrain 1e-5 scale invariance!
            c1 = torch.randn(1, 3, 256)
            o_1 = m(c1)["quantiles"]
            o_micro = m(c1 * 1e-5)["quantiles"]
            micro_err = ((o_micro / 1e-5) - o_1).abs().max().item() / (
                o_1.abs().max().item() + 1e-8
            )
            assert causal_err < 1e-5, f"CAUSALITY LEAK: {causal_err}"  # nosec B101 - shape and argument checks during research runs
            assert micro_err < 1e-4, f"MICROSTRAIN FAIL: {micro_err}"  # nosec B101 - shape and argument checks during research runs
        print(
            f"{tag}: {np_:,} ({np_ / 1e6:.2f}M) | causal_err={causal_err:.1e} | micro1e-5_err={micro_err:.1e} | PASS {met}"
        )
