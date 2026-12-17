"""BasinNext V9.3-Bidir ("ChronoBasin-Bidir"): <=30M Deep 12-Layer Bidirectional Global-InstanceNorm
asinh->sinh Transformer + [REG] Sink Token + 50% Partial RoPE + Global SeriesPhase Cross-Variate Attention
+ Multi-Scale Conv1d Stem + Global/Recent Covariate Coupling Alarm + 41-Quantile Gaussian Head
+ Lean Zero-Jitter SurgicalCopyTrend (with Un-Choked quad128).

Architectural complementarity to Causal BasinNext V9 / V9.2 (Timestral paradigm):
  - Causal V9 / V9.2 normalizes each patch k in its causal prefix frame (loc_k, scale_k) with causal attention.
  - Bidirectional V9.3-Bidir normalizes the ENTIRE context [0..L-1] in ONE unified float64 1e-12 global frame
    (loc_ctx, scale_ctx) with full bidirectional context attention + [REG] global aggregator + global SeriesPhase!
  - Eliminates early-patch frame distortion on long non-stationary/noisy series (composites, bearings_ims,
    mosfet_aging, battery_hirf, L=1936-2048), runs unmasked SDPA (~19-22 ms un-graphed at L=1024!), and provides
    maximum Causal + Bidirectional teacher diversity for Run #4 Multi-Teacher Ensemble Knowledge Distillation!
"""

import math
from dataclasses import dataclass

import torch
from model import ResidualMLP, RMSNorm, SwiGLU, count_parameters
from model_v9 import DENSE_QUANTILES_41, EVAL_Q9_IDX_41, _apply_partial_rope
from surgical_copy_trend import SurgicalCopyTrend
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BasinNextV9BidirConfig:
    patch_size: int = 16  # 7 output patches = 112 exact, 0 left-pad on L=1936!
    horizon: int = 112
    max_context_patches: int = 128  # 2048 steps
    d_model: int = 384
    num_heads: int = 6  # head_dim = 64
    d_ff: int = 1024
    num_layers: int = 12
    group_every: int = 2  # 6 Global SeriesPhase cross-variate layers!
    rope_partial_factor: float = 0.5  # 50% Partial RoPE (32 rotated, 32 unrotated)
    rope_theta: float = 10000.0
    logn_ref_time: float = 128.0
    norm_eps: float = 1e-6
    dropout: float = 0.05
    quantiles: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    dense_quantiles: tuple[float, ...] = DENSE_QUANTILES_41
    use_surgical_copy: bool = True
    analog_dropout: float = 0.50
    use_conv_stem: bool = True
    use_cov_alarm: bool = True
    use_quad_trend: bool = False
    safe_quad_trend: bool = False
    use_enc_only_group: bool = False
    use_logv_self_bias: bool = False
    self_bias_floor: float = 0.0
    anchor_init_bias: float = 0.6
    apply_v1_self: bool = False

    @property
    def output_patches(self) -> int:
        return (self.horizon + self.patch_size - 1) // self.patch_size


class BidirPartialRoPETimeAttention(nn.Module):
    """Bidirectional Time Attention over [Context, REG, Future] with 50% Partial RoPE, QK-RMSNorm,
    Value-Residual Skip & Sigmoid Output Gating."""

    def __init__(self, cfg: BasinNextV9BidirConfig, layer_idx: int):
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
        key_mask: torch.Tensor | None,  # (R, 1, 1, S) bool or None if all valid!
        logn_scale: torch.Tensor,  # (R, 1, 1, 1)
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
            q, k, v, attn_mask=key_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        attended = attended.transpose(1, 2).contiguous().view(r, s, d)
        gated = attended * torch.sigmoid(self.gate(h_in))
        return x + self.drop(self.out_proj(gated)), v_first


class GlobalSeriesPhaseGroupAttention(nn.Module):
    """Global Chronos-3-style SeriesPhase Cross-Variate Attention over ALL context patches!"""

    def __init__(self, cfg: BasinNextV9BidirConfig):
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

        self.signal = nn.Parameter(torch.zeros(cfg.num_heads, cfg.d_model))
        self.use_logv_self_bias = cfg.use_logv_self_bias
        self.self_bias_floor = float(cfg.self_bias_floor)
        self.enc_only = cfg.use_enc_only_group
        self.apply_v1_self = bool(cfg.apply_v1_self)
        # Learnable per-head self-attention diagonal bias: logv mode guarantees non-negative softplus + log(V-1)!
        self.self_bias = nn.Parameter(
            torch.full((1, cfg.num_heads, 1, 1), 1.0 if cfg.use_logv_self_bias else 2.0)
        )
        self.eps = cfg.norm_eps
        half = self.head_dim // 2
        turned = torch.ones(half, dtype=torch.bool)
        turned[0::2] = (
            False  # 50% phase-rotated (lag alignment), 50% unrotated (level matching)
        )
        self.register_buffer("turned", turned, persistent=False)

    def _global_phase(
        self,
        x_enc: torch.Tensor,  # (B, V, N, D)
        ctx_mask: torch.Tensor,  # (B, V, N) bool
        clock_cos: torch.Tensor,  # (N, Dh/2)
        clock_sin: torch.Tensor,  # (N, Dh/2)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns global (cos, sin) of shape (B, 1, H, V, Dh) computed over entire observed context."""
        with torch.autocast(device_type=x_enc.device.type, enabled=False):
            xf = x_enc.float()
            rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            u = torch.einsum(
                "bvnd,hd->bvnh", xf * rms, self.signal.float()
            )  # (B, V, N, H)
            m = ctx_mask.float()[..., None]
            u = u * m
            cnt = m.sum(dim=2).clamp_min(1.0)[..., None]  # (B, V, 1, 1)
            re_sum = (u[..., None] * clock_cos[None, None, :, None, :]).sum(
                dim=2
            )  # (B, V, H, Dh/2)
            im_sum = -(u[..., None] * clock_sin[None, None, :, None, :]).sum(dim=2)
            re = 1.0 + re_sum / cnt
            im = im_sum / cnt
            r2 = re * re + im * im
            inv = torch.rsqrt(r2.clamp_min(1e-12))
            cos_v = torch.where(r2 > 0, re * inv, torch.ones_like(re))
            sin_v = im * inv
            cos_v = torch.where(self.turned, cos_v, torch.ones_like(cos_v))
            sin_v = torch.where(self.turned, sin_v, torch.zeros_like(sin_v))
            # (B, V, H, Dh) -> (B, 1, H, V, Dh)
            cos_full = (
                torch.cat([cos_v, cos_v], dim=-1)
                .permute(0, 2, 1, 3)
                .unsqueeze(1)
                .contiguous()
            )
            sin_full = (
                torch.cat([sin_v, sin_v], dim=-1)
                .permute(0, 2, 1, 3)
                .unsqueeze(1)
                .contiguous()
            )
            return cos_full.to(x_enc.dtype), sin_full.to(x_enc.dtype)

    def forward(
        self,
        x: torch.Tensor,  # (B, V, S, D)
        ctx_mask: torch.Tensor,  # (B, V, N) bool
        var_mask: torch.Tensor,  # (B, V) bool
        n_enc: int,
        clock_cos: torch.Tensor,
        clock_sin: torch.Tensor,
    ) -> torch.Tensor:
        b, v, s, d = x.shape
        if v == 1:
            if not self.apply_v1_self:
                return x
            s_work = (n_enc + 1) if self.enc_only else s
            x_work = x[:, :, :s_work, :]
            xs = x_work.permute(0, 2, 1, 3).contiguous()  # (B, S_w, 1, D)
            h_in = self.norm(xs)
            val = self.qkv(h_in).view(b, s_work, 1, 3, d)[..., 2, :]
            gated = val * torch.sigmoid(self.gate(h_in))
            out_w = (
                (xs + self.drop(self.out_proj(gated))).permute(0, 2, 1, 3).contiguous()
            )
            if self.enc_only:
                return torch.cat([out_w, x[:, :, s_work:, :]], dim=2)
            return out_w
        cos, sin = self._global_phase(
            x[:, :, :n_enc, :], ctx_mask, clock_cos, clock_sin
        )
        if self.enc_only:
            # Encoder + [REG] only (NEVER future decoder tokens!) -> cures mosfet_aging switching jump hallucinations!
            s_work = n_enc + 1
            x_work = x[:, :, :s_work, :]
        else:
            s_work = s
            x_work = x
        xs = x_work.permute(0, 2, 1, 3).contiguous()  # (B, S_w, V, D)
        h_in = self.norm(xs)
        qkv = self.qkv(h_in).view(b, s_work, v, 3, self.num_heads, self.head_dim)
        q, k, val = qkv.unbind(dim=3)
        q = self.q_norm(q).permute(0, 1, 3, 2, 4)  # (B, S_w, H, V, Dh)
        k = self.k_norm(k).permute(0, 1, 3, 2, 4)
        val = val.permute(0, 1, 3, 2, 4)
        half = self.head_dim // 2
        q = (q * cos) + (torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin)
        k = (k * cos) + (torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin)

        q = q.reshape(b * s_work, self.num_heads, v, self.head_dim)
        k = k.reshape(b * s_work, self.num_heads, v, self.head_dim)
        val = val.reshape(b * s_work, self.num_heads, v, self.head_dim)
        vmask_b = (
            var_mask[:, None, None, None, :]
            .expand(b, s_work, 1, v, v)
            .reshape(b * s_work, 1, v, v)
        )
        eye = torch.eye(v, dtype=torch.bool, device=x.device)[None, None, :, :]
        bias_mask = torch.zeros(
            b * s_work, self.num_heads, v, v, dtype=q.dtype, device=x.device
        )
        bias_mask = bias_mask.masked_fill(~(vmask_b | eye), torch.finfo(q.dtype).min)
        if self.use_logv_self_bias:
            n_other = (var_mask.float().sum(dim=-1) - 1.0).clamp_min(1.0)
            log_v = (
                torch.log(n_other)[:, None, None, None, None]
                .expand(b, s_work, 1, 1, 1)
                .reshape(b * s_work, 1, 1, 1)
            )
            sb_eff = F.softplus(self.self_bias.float()) + self.self_bias_floor + log_v
            bias_mask = bias_mask + eye.to(q.dtype) * sb_eff.to(q.dtype)
        else:
            bias_mask = bias_mask + eye.to(q.dtype) * self.self_bias.to(q.dtype)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            val,
            attn_mask=bias_mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attended = (
            attended.reshape(b, s_work, self.num_heads, v, self.head_dim)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(b, s_work, v, d)
        )
        gated = attended * torch.sigmoid(self.gate(h_in))
        out_w = (xs + self.drop(self.out_proj(gated))).permute(0, 2, 1, 3).contiguous()
        if self.enc_only:
            return torch.cat([out_w, x[:, :, s_work:, :]], dim=2)
        return out_w


class BasinNextV9BidirBlock(nn.Module):
    def __init__(self, cfg: BasinNextV9BidirConfig, layer_idx: int):
        super().__init__()
        self.time_attn = BidirPartialRoPETimeAttention(cfg, layer_idx)
        if cfg.use_enc_only_group:
            self.has_group = cfg.group_every > 0 and (layer_idx % cfg.group_every == 0)
        else:
            self.has_group = cfg.group_every > 0 and (
                (layer_idx + 1) % cfg.group_every == 0
            )
        self.group_attn = (
            GlobalSeriesPhaseGroupAttention(cfg) if self.has_group else None
        )
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x,
        cos,
        sin,
        key_mask,
        logn_scale,
        ctx_mask,
        var_mask,
        n_enc,
        v_first,
        clock_cos,
        clock_sin,
    ):
        b, v, s, d = x.shape
        flat, v_first = self.time_attn(
            x.view(b * v, s, d), cos, sin, key_mask, logn_scale, v_first
        )
        x = flat.view(b, v, s, d)
        if self.group_attn is not None:
            x = self.group_attn(x, ctx_mask, var_mask, n_enc, clock_cos, clock_sin)
        x = self.ffn(x)
        return x, v_first


class BasinNextV9Bidir(nn.Module):
    def __init__(self, cfg: BasinNextV9BidirConfig = BasinNextV9BidirConfig()):
        super().__init__()
        self.cfg = cfg
        p = cfg.patch_size
        self.n_out_patches = cfg.output_patches

        self.conv_stem = None
        if cfg.use_conv_stem:
            # Within-context multi-scale Conv1d over [val_global, diff_global, val_local] (zero future target leakage!)
            self.conv_stem = nn.ModuleDict(
                {
                    "k3": nn.Conv1d(3, 6, kernel_size=3, padding=1),
                    "k7": nn.Conv1d(3, 6, kernel_size=7, padding=3),
                    "proj": nn.Conv1d(12, 3, kernel_size=1),
                }
            )

        n_frame = 7 if cfg.use_cov_alarm else 4
        in_ch = 7 if cfg.use_conv_stem else 4
        in_dim = in_ch * p + n_frame
        self.patch_embed = ResidualMLP(
            in_dim, 2 * cfg.d_model, cfg.d_model, cfg.dropout
        )
        self.role_embed = nn.Embedding(2, cfg.d_model)
        self.reg_token = nn.Parameter(torch.randn(1, 1, 1, cfg.d_model) * 0.02)
        self.future_queries = nn.Parameter(
            torch.randn(self.n_out_patches, cfg.d_model) * 0.02
        )
        self.summary_proj = ResidualMLP(n_frame, cfg.d_model, cfg.d_model, cfg.dropout)

        self.blocks = nn.ModuleList(
            [BasinNextV9BidirBlock(cfg, i) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        self.num_quantiles = len(cfg.quantiles)
        self.median_idx = cfg.quantiles.index(0.5)
        self.num_dense_q = len(cfg.dense_quantiles)
        self.dense_med_idx = cfg.dense_quantiles.index(0.5)

        n_per_step = 2 + (self.num_dense_q - 1)
        self.head = ResidualMLP(
            cfg.d_model, 2 * cfg.d_model, p * n_per_step, cfg.dropout
        )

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
        nn.init.normal_(self.head.fc2.weight, std=1e-3)
        nn.init.zeros_(self.head.fc2.bias)
        nn.init.normal_(self.head.skip.weight, std=1e-3)
        nn.init.zeros_(self.head.skip.bias)
        with torch.no_grad():
            n_per_step = 2 + (self.num_dense_q - 1)
            self.head.fc2.bias.view(self.cfg.patch_size, n_per_step)[:, 0].fill_(
                self.cfg.anchor_init_bias
            )
        if self.surgical_copy is not None:
            self.surgical_copy.reset_gates()

    @torch.no_grad()
    def _compute_global_patch_features(
        self, context: torch.Tensor, var_mask: torch.Tensor | None = None
    ):
        """Exact Float64 (1e-12 microstrain safe!) Whole-Context Global InstanceNorm + Local Patch & Cov Alarm Features."""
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

        # Global whole-context float64 loc, std, s_mase, last_val: (B, V)
        n_obs = obs_d.sum(dim=-1)
        den = n_obs.clamp_min(1.0)
        g_loc = (xd * obs_d).sum(dim=-1) / den
        g_var = (
            ((xd - g_loc[..., None]).square() * obs_d).sum(dim=-1)
            / (den - 1.0).clamp_min(1.0)
        ).clamp_min(0.0)
        g_raw_std = g_var.sqrt()

        both = obs[..., 1:] & obs[..., :-1]
        diffs = torch.where(
            both, xd[..., 1:] - xd[..., :-1], torch.zeros_like(xd[..., 1:])
        )
        diffs_full = F.pad(diffs, (1, 0), value=0.0)
        both_full = F.pad(both, (1, 0), value=False)
        g_raw_mase = (diffs_full.abs() * both_full.double()).sum(
            dim=-1
        ) / both_full.double().sum(dim=-1).clamp_min(1.0)

        g_scale = torch.where(g_raw_std > 1e-12, g_raw_std, torch.ones_like(g_raw_std))
        g_mase = torch.where(g_raw_mase > 1e-12, g_raw_mase, g_scale)

        idx = torch.arange(l_pad, device=device).view(1, 1, l_pad)
        last_i = torch.where(obs, idx, torch.zeros_like(idx)).argmax(dim=-1)
        g_last = torch.where(
            n_obs > 0,
            xd.gather(-1, last_i[..., None]).squeeze(-1),
            torch.zeros_like(g_loc),
        )

        # Local within-patch stats
        xp = xd.view(b, v, n_enc, p)
        op = obs_d.view(b, v, n_enc, p)
        np_obs = op.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_local_mean = (xp * op).sum(dim=-1, keepdim=True) / np_obs
        p_local_std = (
            (((xp - p_local_mean).square() * op).sum(dim=-1, keepdim=True) / np_obs)
            .clamp_min(0.0)
            .sqrt()
        )
        p_local_sc = torch.maximum(
            p_local_std.squeeze(-1), g_mase[..., None]
        ).clamp_min(1e-12)

        obs_p = obs.view(b, v, n_enc, p)
        both_p = both_full.view(b, v, n_enc, p)
        df_p = diffs_full.view(b, v, n_enc, p)
        sc_exp = g_scale[..., None, None]
        loc_exp = g_loc[..., None, None]

        val_global = torch.where(
            obs_p,
            torch.asinh(((xp - loc_exp) / sc_exp).clamp(-1e5, 1e5)),
            torch.zeros_like(xp),
        ).float()
        diff_global = torch.where(
            both_p, torch.asinh((df_p / sc_exp).clamp(-1e5, 1e5)), torch.zeros_like(xp)
        ).float()
        val_local = torch.where(
            obs_p,
            torch.asinh(((xp - p_local_mean) / p_local_sc[..., None]).clamp(-1e5, 1e5)),
            torch.zeros_like(xp),
        ).float()
        obs_f = obs_p.float()

        # 4 global+patch geometry scalars (B, V, N, 4)
        smooth_snr = (
            (torch.log((g_scale + 1e-12) / (g_mase + 1e-12)).clamp(-6.0, 6.0) / 4.0)
            .float()[..., None]
            .expand(b, v, n_enc)
        )
        calm_patch = (
            torch.log(
                (p_local_std.squeeze(-1) + 1e-12) / (g_scale[..., None] + 1e-12)
            ).clamp(-6.0, 6.0)
            / 4.0
        ).float()
        rel_pos = (
            (torch.arange(n_enc, device=device, dtype=torch.float32) - (n_enc - 1.0))
            / 64.0
        )[None, None, :].expand(b, v, n_enc)
        log_n_obs = (torch.log1p(n_obs) / 8.0).float()[..., None].expand(b, v, n_enc)
        frame_stats = torch.stack([smooth_snr, calm_patch, rel_pos, log_n_obs], dim=-1)

        if cfg.use_cov_alarm:
            if v > 1:
                zg = val_global.reshape(b, v, l_pad)
                dzg = diff_global.reshape(b, v, l_pad)
                of = obs.float()
                ob_d = both_full.float()

                def _seg_corr(a_t, m_t):
                    bm = m_t[:, :1, :] * m_t
                    a0 = a_t[:, :1, :]
                    cxy = (a0 * a_t * bm).sum(dim=-1)
                    cxx = (a0.square() * bm).sum(dim=-1)
                    cyy = (a_t.square() * bm).sum(dim=-1)
                    return (
                        (cxy / (cxx * cyy).sqrt().clamp_min(1e-6)).abs().clamp(0.0, 1.0)
                    )

                g_cl = _seg_corr(zg, of)
                g_cd = _seg_corr(dzg, ob_d)
                r_win = min(128, l_pad)
                r_cd = _seg_corr(dzg[:, :, -r_win:], ob_d[:, :, -r_win:])

                cm = (
                    var_mask[:, 1:].float()
                    if var_mask is not None
                    else torch.ones(b, v - 1, device=device)
                )
                g_cl = torch.cat(
                    [(g_cl[:, 1:] * cm).amax(dim=1, keepdim=True), g_cl[:, 1:] * cm],
                    dim=1,
                )
                g_cd = torch.cat(
                    [(g_cd[:, 1:] * cm).amax(dim=1, keepdim=True), g_cd[:, 1:] * cm],
                    dim=1,
                )
                r_cd = torch.cat(
                    [(r_cd[:, 1:] * cm).amax(dim=1, keepdim=True), r_cd[:, 1:] * cm],
                    dim=1,
                )

                # Local within-patch diff correlation (per-patch decoupling detector!)
                bd_p = (ob_d[:, :1, :] * ob_d).view(b, v, n_enc, p)
                dz0_p = dzg[:, :1, :].view(b, 1, n_enc, p)
                dzc_p = dzg.view(b, v, n_enc, p)
                p_cd = (
                    (
                        (dz0_p * dzc_p * bd_p).sum(-1)
                        / (
                            (dz0_p.square() * bd_p).sum(-1)
                            * (dzc_p.square() * bd_p).sum(-1)
                        )
                        .sqrt()
                        .clamp_min(1e-6)
                    )
                    .abs()
                    .clamp(0.0, 1.0)
                )
                cm3 = cm[:, :, None]
                p_cd = torch.cat(
                    [(p_cd[:, 1:] * cm3).amax(dim=1, keepdim=True), p_cd[:, 1:] * cm3],
                    dim=1,
                )

                # Combine [global_lvl_corr, recent128_diff_corr, patch_diff_corr] -> 3 alarm features!
                cov_f = torch.stack(
                    [
                        g_cl[..., None].expand(b, v, n_enc),
                        r_cd[..., None].expand(b, v, n_enc),
                        p_cd,
                    ],
                    dim=-1,
                )
            else:
                cov_f = torch.zeros(b, v, n_enc, 3, dtype=torch.float32, device=device)
            frame_stats = torch.cat([frame_stats, cov_f], dim=-1)  # (B, V, N, 7)

        patches = torch.cat(
            [val_global, diff_global, val_local, obs_f, frame_stats], dim=-1
        )
        ctx_valid = obs_p.any(dim=-1)  # (B, V, N)

        return {
            "patches": patches,
            "val_3ch": torch.stack(
                [val_global, diff_global, val_local], dim=2
            ),  # (B, V, 3, N, p)
            "frame_stats": frame_stats,
            "ctx_valid": ctx_valid,
            "g_loc": g_loc,
            "g_scale": g_scale,
            "g_mase": g_mase,
            "g_last": g_last,
            "x_padded": xd,
            "obs_padded": obs,
            "n_enc": n_enc,
        }

    def _decode_asinh_quantiles(
        self, h_dec: torch.Tensor, z_last: torch.Tensor
    ) -> torch.Tensor:
        """h_dec: (B, V, H_p, D), z_last: (B, V) -> monotone z_quantiles: (B, V, 112, 41) float32."""
        b, v, hp, _ = h_dec.shape
        p = self.cfg.patch_size
        n_per_step = 2 + (self.num_dense_q - 1)
        raw = self.head(h_dec).float().view(b, v, hp * p, n_per_step)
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
        | None = None,  # Ignored (single whole-context origin), kept for API parity!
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

        st = self._compute_global_patch_features(context, var_mask)
        n_enc = st["n_enc"]
        hp = self.n_out_patches
        s = n_enc + 1 + hp

        embed_dtype = self.patch_embed.fc1.weight.dtype
        role_emb = self.role_embed(roles)  # (B, V, D)
        patch_in = st["patches"].to(embed_dtype)
        if self.conv_stem is not None:
            p = cfg.patch_size
            raw3 = st["val_3ch"].to(embed_dtype).reshape(b * v, 3, n_enc * p)
            c3 = F.silu(self.conv_stem["k3"](raw3))
            c7 = F.silu(self.conv_stem["k7"](raw3))
            cf = self.conv_stem["proj"](torch.cat([c3, c7], dim=1))
            conv_patches = (
                cf.view(b, v, 3, n_enc, p)
                .permute(0, 1, 3, 2, 4)
                .reshape(b, v, n_enc, 3 * p)
            )
            patch_in = torch.cat([patch_in, conv_patches], dim=-1)

        x_enc = self.patch_embed(patch_in) + role_emb[:, :, None, :]  # (B, V, N, D)
        last_stats = st["frame_stats"][:, :, -1, :].to(embed_dtype)  # (B, V, n_frame)
        ori_summary = self.summary_proj(last_stats)  # (B, V, D)

        x_reg = (
            self.reg_token.to(embed_dtype).expand(b, v, 1, cfg.d_model)
            + role_emb[:, :, None, :]
            + 0.25 * ori_summary[:, :, None, :]
        )
        x_dec = (
            self.future_queries.to(embed_dtype)[None, None, :, :]
            + role_emb[:, :, None, :]
            + 0.25 * ori_summary[:, :, None, :]
        )
        x = torch.cat([x_enc, x_reg, x_dec], dim=2)  # (B, V, N + 1 + hp, D)

        # Bidirectional key mask: None if all patches observed (enables FASTEST FlashAttention path!)
        if bool(st["ctx_valid"].all()):
            key_mask = None
        else:
            km = torch.cat(
                [
                    st["ctx_valid"],
                    torch.ones(b, v, 1 + hp, dtype=torch.bool, device=device),
                ],
                dim=-1,
            )
            key_mask = km.view(b * v, 1, 1, s)

        n_eff = st["ctx_valid"].float().sum(dim=-1).clamp_min(1.0)  # (B, V)
        ref = float(cfg.logn_ref_time)
        logn_scale = (
            (1.0 + torch.log(n_eff / ref) / math.log(ref))
            .clamp(0.5, 2.0)
            .view(b * v, 1, 1, 1)
        )

        pos = torch.arange(s, device=device, dtype=torch.float32)
        freqs = pos[:, None] * self.rope_inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(x.dtype)[None, None]
        sin = emb.sin().to(x.dtype)[None, None]

        clock = (
            torch.arange(n_enc, device=device, dtype=torch.float32)[:, None]
            * self.phase_speeds[None, :]
        )
        clock_cos, clock_sin = clock.cos(), clock.sin()

        v_first = None
        for block in self.blocks:
            x, v_first = block(
                x,
                cos,
                sin,
                key_mask,
                logn_scale,
                st["ctx_valid"],
                var_mask,
                n_enc,
                v_first,
                clock_cos,
                clock_sin,
            )

        h_dec = self.final_norm(x[:, :, n_enc + 1 :, :])  # (B, V, hp, D)

        g_loc, g_scale, g_mase, g_last = (
            st["g_loc"],
            st["g_scale"],
            st["g_mase"],
            st["g_last"],
        )
        z_last = torch.asinh(
            ((g_last - g_loc) / g_scale.clamp_min(1e-12)).clamp(-1e5, 1e5)
        ).float()

        base_z = self._decode_asinh_quantiles(h_dec, z_last)  # (B, V, 112, 41)

        if self.surgical_copy is not None:
            h_ori_pool = h_dec.mean(dim=2)  # (B, V, D)
            fused_z = self.surgical_copy(
                h_ori_pool,
                base_z,
                st["x_padded"],
                st["obs_padded"],
                g_loc,
                g_scale,
                var_mask,
            )
        else:
            fused_z = base_z

        with torch.no_grad():
            base_raw_dense = self._invert_asinh(base_z, g_loc, g_scale)
            fused_raw_dense = self._invert_asinh(fused_z, g_loc, g_scale)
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
            "base_z_all": base_z[
                :, :, None, :, :
            ],  # (B, V, 1, 112, 41) API parity with v9_multi_origin_loss!
            "fused_z_last": fused_z,  # (B, V, 112, 41)
            "anc_loc": g_loc[:, :, None],  # float64 (B, V, 1)
            "anc_scale": g_scale[:, :, None],
            "anc_mase": g_mase[:, :, None],
            "z_last": z_last[:, :, None],
            "stats": st,
        }


if __name__ == "__main__":
    from model_v9 import v9_multi_origin_loss

    cfg = BasinNextV9BidirConfig()
    m = BasinNextV9Bidir(cfg)
    np_ = count_parameters(m)
    assert np_ <= 30_000_000, f"Over cap: {np_:,}"  # nosec B101 - shape and argument checks during research runs
    ctx = torch.randn(2, 4, 1024)
    ctx[0, 0] *= 1e-5
    futs = torch.randn(2, 4, 1, 112)
    futs[0, 0] *= 1e-5
    r = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]])
    vm = torch.ones(2, 4, dtype=torch.bool)
    out = m(ctx, r, vm)
    loss, met = v9_multi_origin_loss(out, futs, r, vm, m.dense_levels, m.dense_med_idx)
    loss.backward()
    assert torch.isfinite(loss)  # nosec B101 - shape and argument checks during research runs
    m.eval()
    with torch.no_grad():
        c1 = torch.randn(1, 3, 256)
        o_1 = m(c1)["quantiles"]
        o_micro = m(c1 * 1e-5)["quantiles"]
        micro_err = ((o_micro / 1e-5) - o_1).abs().max().item() / (
            o_1.abs().max().item() + 1e-8
        )
        assert micro_err < 1e-4, f"Microstrain fail: {micro_err}"  # nosec B101 - shape and argument checks during research runs
    print(
        f"BasinNextV9Bidir-p16: {np_:,} ({np_ / 1e6:.2f}M) | micro1e-5_err={micro_err:.1e} | PASS {met}"
    )
