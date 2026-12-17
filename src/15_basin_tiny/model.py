"""BasinNext: <=30M Bidirectional Time+Group Transformer with Multi-Scale Features,
SeriesPhase Cross-Variate Alignment, Value-Residual Skips, and MASE-First Anchor-Residual Head.

Pure PyTorch + FlashAttention SDPA (fast even WITHOUT CUDA graph replay).
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BasinNextConfig:
    patch_size: int = 16
    max_context_patches: int = 128  # up to 2,048 steps
    output_patches: int = 7  # 112 steps
    d_model: int = 384
    num_heads: int = 6  # head_dim = 64
    d_ff: int = 1024  # SwiGLU hidden dim
    num_layers: int = 10  # 10 layers x (Time + Group + SwiGLU) ~= 28.3M params
    group_every: int = 1  # 1 = GroupSelfAttention in every layer
    quantiles: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    rope_theta: float = 10000.0
    logn_ref_time: float = 128.0
    logn_ref_group: float = 6.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    use_analog_ar: bool = False
    use_conv_stem: bool = False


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
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.silu(self.fc1(x)))) + self.skip(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w12(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(gate * F.silu(up)))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class TimeSelfAttention(nn.Module):
    """Bidirectional temporal attention with QK-RMSNorm, origin-aligned RoPE,
    log(n) length scaling, value-residual skip from layer 0, and sigmoid gating."""

    def __init__(self, cfg: BasinNextConfig, layer_idx: int):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.layer_idx = layer_idx
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        # Learnable per-head value residual mixing weight with layer-0 values (ResFormer / RWKV-7 style)
        if layer_idx > 0:
            self.v_res_logit = nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), -2.0))
        else:
            self.v_res_logit = None

    def forward(
        self,
        x: torch.Tensor,  # (R, S, D)
        cos: torch.Tensor,  # (1, 1, S, head_dim)
        sin: torch.Tensor,  # (1, 1, S, head_dim)
        attn_mask: torch.Tensor,  # (R, 1, 1, S) bool (True = valid key)
        logn_scale: torch.Tensor,  # (R, 1, 1, 1)
        v_first: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r, s, d = x.shape
        h_in = self.norm(x)
        qkv = self.qkv(h_in).view(r, s, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (R, S, H, Dh)
        q = self.q_norm(q).transpose(1, 2)  # (R, H, S, Dh)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        if v_first is None:
            v_first = v
        elif self.v_res_logit is not None:
            alpha = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - alpha) * v + alpha * v_first
        q = _apply_rope(q, cos, sin) * logn_scale.to(q.dtype)
        k = _apply_rope(k, cos, sin)
        # SDPA boolean mask: True = attend, False = mask out. Broadcast (R, 1, 1, S) -> (R, H, S, S)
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


class SeriesPhase(nn.Module):
    """Cross-variate phase alignment (inspired by Chronos-3 SeriesPhase) so lagged or
    phase-shifted covariates align cleanly with the target in GroupSelfAttention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        head_dim: int,
        theta: float = 10000.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.signal = nn.Parameter(torch.zeros(num_heads, d_model))
        self.eps = eps
        self.head_dim = head_dim
        half = head_dim // 2
        speeds = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        turned = torch.ones(half, dtype=torch.bool)
        turned[0::2] = (
            False  # rotate half the dim pairs, leave half unrotated for level/content matching
        )
        self.register_buffer("speeds", speeds, persistent=False)
        self.register_buffer("turned", turned, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        ctx_mask: torch.Tensor,
        clock_cos: torch.Tensor | None = None,
        clock_sin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, V, N_ctx, D), ctx_mask: (B, V, N_ctx) bool -> cos, sin: (B, 1, H, V, head_dim)."""
        b, v, n, d = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            u = torch.einsum(
                "bvnd,hd->bvnh", xf * rms, self.signal.float()
            )  # (B, V, N, H)
            m = ctx_mask.float()[..., None]
            u = u * m
            count = m.sum(dim=2).clamp_min(1.0)[..., None]
            if clock_cos is None or clock_sin is None:
                clock = (torch.arange(n, device=x.device, dtype=torch.float32) - n)[
                    :, None
                ] * self.speeds[None, :]
                clock_cos, clock_sin = clock.cos(), clock.sin()
            re_sum = torch.einsum("bvnh,nk->bvhk", u, clock_cos)
            im_sum = torch.einsum("bvnh,nk->bvhk", u, clock_sin)
            c = count.squeeze(-1).unsqueeze(-1)
            re = 1.0 + re_sum / c
            im = -im_sum / c
            r2 = re * re + im * im
            inv = torch.rsqrt(r2.clamp_min(1e-12))
            cos = torch.where(r2 > 0, re * inv, torch.ones_like(re))
            sin = im * inv
            cos = torch.where(self.turned, cos, torch.ones_like(cos))
            sin = torch.where(self.turned, sin, torch.zeros_like(sin))
            cos = torch.cat((cos, cos), dim=-1).permute(0, 2, 1, 3).unsqueeze(1)
            sin = torch.cat((sin, sin), dim=-1).permute(0, 2, 1, 3).unsqueeze(1)
            return cos.to(x.dtype), sin.to(x.dtype)


class GroupSelfAttention(nn.Module):
    """Cross-variate attention over (B, V, S, D) at every time patch with SeriesPhase alignment."""

    def __init__(self, cfg: BasinNextConfig):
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
        self.phase = SeriesPhase(
            cfg.d_model, cfg.num_heads, self.head_dim, cfg.rope_theta, cfg.norm_eps
        )

    def forward(
        self,
        x: torch.Tensor,  # (B, V, S, D)
        ctx_mask: torch.Tensor,  # (B, V, N_ctx) bool
        var_mask: torch.Tensor,  # (B, V) bool (True = valid variate)
        n_ctx: int,
        clock_cos: torch.Tensor | None = None,
        clock_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, v, s, d = x.shape
        if v == 1:
            return x
        cos, sin = self.phase(
            x[:, :, :n_ctx, :], ctx_mask, clock_cos, clock_sin
        )  # (B, 1, H, V, Dh)
        # Rearrange to (B, S, V, D)
        xs = x.permute(0, 2, 1, 3).contiguous()
        h_in = self.norm(xs)
        qkv = self.qkv(h_in).view(b, s, v, 3, self.num_heads, self.head_dim)
        q, k, val = qkv.unbind(dim=3)  # each (B, S, V, H, Dh)
        q = self.q_norm(q).permute(0, 1, 3, 2, 4)  # (B, S, H, V, Dh)
        k = self.k_norm(k).permute(0, 1, 3, 2, 4)
        val = val.permute(0, 1, 3, 2, 4)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        # Flatten (B*S, H, V, Dh)
        q = q.reshape(b * s, self.num_heads, v, self.head_dim)
        k = k.reshape(b * s, self.num_heads, v, self.head_dim)
        val = val.reshape(b * s, self.num_heads, v, self.head_dim)
        # Mask invalid padded variates: (B, 1, 1, 1, V) -> (B*S, 1, 1, V)
        vmask = (
            var_mask[:, None, None, None, :]
            .expand(b, s, 1, 1, v)
            .reshape(b * s, 1, 1, v)
        )
        attended = F.scaled_dot_product_attention(
            q, k, val, attn_mask=vmask, dropout_p=self.drop.p if self.training else 0.0
        )
        attended = (
            attended.reshape(b, s, self.num_heads, v, self.head_dim)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )
        attended = attended.view(b, s, v, d)
        gated = attended * torch.sigmoid(self.gate(h_in))
        out = xs + self.drop(self.out_proj(gated))
        return out.permute(0, 2, 1, 3).contiguous()


class BasinNextBlock(nn.Module):
    def __init__(self, cfg: BasinNextConfig, layer_idx: int):
        super().__init__()
        self.time_attn = TimeSelfAttention(cfg, layer_idx)
        self.has_group = cfg.group_every > 0 and (
            (layer_idx + 1) % cfg.group_every == 0
        )
        self.group_attn = GroupSelfAttention(cfg) if self.has_group else None
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,  # (B, V, S, D)
        cos: torch.Tensor,
        sin: torch.Tensor,
        time_mask: torch.Tensor,  # (B*V, 1, 1, S) bool
        logn_scale: torch.Tensor,  # (B*V, 1, 1, 1)
        ctx_mask: torch.Tensor,  # (B, V, N_ctx) bool
        var_mask: torch.Tensor,  # (B, V) bool
        n_ctx: int,
        v_first: torch.Tensor | None,
        clock_cos: torch.Tensor | None = None,
        clock_sin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, v, s, d = x.shape
        flat, v_first = self.time_attn(
            x.view(b * v, s, d), cos, sin, time_mask, logn_scale, v_first
        )
        x = flat.view(b, v, s, d)
        if self.group_attn is not None:
            x = self.group_attn(x, ctx_mask, var_mask, n_ctx, clock_cos, clock_sin)
        x = self.ffn(x)
        return x, v_first


class BasinNext(nn.Module):
    def __init__(self, cfg: BasinNextConfig = BasinNextConfig()):
        super().__init__()
        self.cfg = cfg
        p = cfg.patch_size
        # Optional lightweight multi-scale Conv1d stem over [val_global, val_recent, diff_step]
        self.conv_stem = None
        if cfg.use_conv_stem:
            self.conv_stem = nn.ModuleDict(
                {
                    "k3": nn.Conv1d(3, 6, kernel_size=3, padding=1),
                    "k7": nn.Conv1d(3, 6, kernel_size=7, padding=3),
                    "proj": nn.Conv1d(12, 3, kernel_size=1),
                }
            )
        in_ch = 8 if cfg.use_conv_stem else 5
        self.patch_embed = ResidualMLP(
            in_ch * p, 4 * cfg.d_model, cfg.d_model, cfg.dropout
        )
        self.role_embed = nn.Embedding(2, cfg.d_model)  # 0=target, 1=covariate
        self.reg_token = nn.Parameter(torch.zeros(cfg.d_model))
        self.reg_stats_proj = ResidualMLP(10, cfg.d_model, cfg.d_model, cfg.dropout)
        self.future_queries = nn.Parameter(
            torch.randn(cfg.output_patches, cfg.d_model) * 0.02
        )

        self.blocks = nn.ModuleList(
            [BasinNextBlock(cfg, i) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        # Output head per future patch: 16 steps x (delta_coarse, delta_fine, 8 quantile increments)
        self.num_quantiles = len(cfg.quantiles)
        self.median_idx = cfg.quantiles.index(0.5)
        n_out = p * (2 + (self.num_quantiles - 1))
        self.head = ResidualMLP(cfg.d_model, 4 * cfg.d_model, n_out, cfg.dropout)

        # Quantile knot spacing for monotone fan-out
        levels = cfg.quantiles
        m = self.median_idx
        down_w = [levels[i + 1] - levels[i] for i in range(m)]
        up_w = [levels[i] - levels[i - 1] for i in range(m + 1, len(levels))]
        self.register_buffer(
            "levels", torch.tensor(levels, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "down_w", torch.tensor(down_w, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "up_w", torch.tensor(up_w, dtype=torch.float32), persistent=False
        )

        # Precompute RoPE inv_freq
        head_dim = cfg.d_model // cfg.num_heads
        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

        self.analog_ar = None
        if cfg.use_analog_ar:
            from analog_ar import AnalogARFusion

            self.analog_ar = AnalogARFusion(cfg)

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
        # Small init on head so initial forecast starts near last_val (naive ~1.0) while passing full gradients on step 0
        nn.init.normal_(self.head.fc2.weight, std=1e-3)
        nn.init.zeros_(self.head.fc2.bias)
        nn.init.normal_(self.head.skip.weight, std=1e-3)
        nn.init.zeros_(self.head.skip.bias)
        if self.analog_ar is not None:
            self.analog_ar.reset_gates()

    @torch.no_grad()
    def _compute_stats_and_features(
        self,
        context: torch.Tensor,  # (B, V, L) float32, NaN = missing
        roles: torch.Tensor,  # (B, V) long (0=target, 1=cov)
        var_mask: torch.Tensor,  # (B, V) bool
    ) -> dict[str, torch.Tensor]:
        """Compute exact float64 statistics and rich 5-channel patch features strictly from context."""
        cfg = self.cfg
        p = cfg.patch_size
        b, v, l_raw = context.shape
        device = context.device
        # Truncate to max context length if needed
        max_len = cfg.max_context_patches * p
        if l_raw > max_len:
            context = context[..., -max_len:]
            l_raw = max_len
        pad_left = (-l_raw) % p
        if pad_left > 0:
            x = F.pad(context.float(), (pad_left, 0), value=float("nan"))
        else:
            x = context.float()
        l_pad = x.shape[-1]
        n_ctx = l_pad // p

        obs = torch.isfinite(x)  # (B, V, L_pad)
        xd = torch.where(obs, x.double(), torch.zeros_like(x, dtype=torch.float64))
        obs_d = obs.double()
        n_obs = obs_d.sum(dim=-1, keepdim=True)  # (B, V, 1)
        has_obs = n_obs > 0
        loc = xd.sum(dim=-1, keepdim=True) / n_obs.clamp_min(1.0)
        var = ((xd - loc).square() * obs_d).sum(dim=-1, keepdim=True) / n_obs.clamp_min(
            1.0
        )
        raw_std = var.clamp_min(0.0).sqrt()
        scale_global = torch.where(raw_std > 1e-6, raw_std, torch.ones_like(raw_std))

        # Exact MASE step scale: mean |diff(x)| over observed adjacent steps
        both = obs[..., 1:] & obs[..., :-1]
        diffs = torch.where(
            both, xd[..., 1:] - xd[..., :-1], torch.zeros_like(xd[..., 1:])
        )
        n_diffs = both.double().sum(dim=-1, keepdim=True)
        raw_mase = (diffs.abs() * both.double()).sum(
            dim=-1, keepdim=True
        ) / n_diffs.clamp_min(1.0)
        s_mase = torch.where(raw_mase > 1e-6, raw_mase, scale_global)

        # Exact last observed value
        idx = torch.arange(l_pad, device=device).view(1, 1, l_pad)
        last_idx = torch.where(obs, idx, torch.zeros_like(idx)).argmax(
            dim=-1, keepdim=True
        )
        last_val = torch.where(has_obs, xd.gather(-1, last_idx), torch.zeros_like(loc))

        # Recent 64-step local frame (protects against huge old spikes)
        rec_len = min(64, l_pad)
        x_rec = xd[..., -rec_len:]
        o_rec = obs_d[..., -rec_len:]
        n_rec = o_rec.sum(dim=-1, keepdim=True)
        rec_loc = torch.where(
            n_rec > 0, x_rec.sum(dim=-1, keepdim=True) / n_rec.clamp_min(1.0), last_val
        )
        rec_var = ((x_rec - rec_loc).square() * o_rec).sum(
            dim=-1, keepdim=True
        ) / n_rec.clamp_min(1.0)
        rec_std = rec_var.clamp_min(0.0).sqrt()
        scale_recent = torch.maximum(rec_std, s_mase).clamp_min(1e-6)

        # Effective local output scale for fine delta head
        scale_local = torch.minimum(
            scale_global, torch.maximum(8.0 * s_mase, torch.full_like(s_mase, 1e-6))
        )

        # 5 patch input channels
        val_global = torch.where(
            obs,
            torch.asinh(((xd - loc) / scale_global).clamp(-1e4, 1e4)),
            torch.zeros_like(xd),
        ).float()
        val_recent = torch.where(
            obs,
            torch.asinh(((xd - rec_loc) / scale_recent).clamp(-1e4, 1e4)),
            torch.zeros_like(xd),
        ).float()
        diffs_full = F.pad(diffs, (1, 0), value=0.0)
        both_full = F.pad(both, (1, 0), value=False)
        diff_step = torch.where(
            both_full,
            torch.asinh((diffs_full / s_mase).clamp(-1e4, 1e4)),
            torch.zeros_like(xd),
        ).float()
        obs_f = obs.float()
        rel_time = (
            (torch.arange(-l_pad, 0, device=device, dtype=torch.float32) / 2048.0)
            .view(1, 1, l_pad)
            .expand(b, v, l_pad)
        )

        patches = torch.cat(
            [
                c.view(b, v, n_ctx, p)
                for c in (val_global, val_recent, diff_step, obs_f, rel_time)
            ],
            dim=-1,
        )  # (B, V, N_ctx, 5*p)
        ctx_patch_valid = obs.view(b, v, n_ctx, p).any(dim=-1)  # (B, V, N_ctx)

        # Global [REG] summary stats (10 features)
        t_axis = torch.arange(l_pad, device=device, dtype=torch.float64).view(
            1, 1, l_pad
        )
        t_mean = (t_axis * obs_d).sum(dim=-1, keepdim=True) / n_obs.clamp_min(1.0)
        dt = (t_axis - t_mean) * obs_d
        dy = (xd - loc) * obs_d
        cov_ty = (dt * dy).sum(dim=-1, keepdim=True)
        var_t = (dt * dt).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        var_y = (dy * dy).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        trend_corr = (cov_ty / (var_t * var_y).sqrt()).clamp(-1.0, 1.0)
        trend_r2 = trend_corr.square()

        t16 = min(16, l_pad)
        t32 = min(32, l_pad)
        const16 = (
            obs[..., -t16:].all(dim=-1, keepdim=True)
            & ((xd[..., -t16:] - last_val).abs().amax(dim=-1, keepdim=True) == 0)
        ).double()
        const32 = (
            obs[..., -t32:].all(dim=-1, keepdim=True)
            & ((xd[..., -t32:] - last_val).abs().amax(dim=-1, keepdim=True) == 0)
        ).double()
        x_min = torch.where(obs, xd, torch.full_like(xd, 1e30)).amin(
            dim=-1, keepdim=True
        )
        is_nonneg = (has_obs & (x_min >= 0)).double()
        n_cov_feat = (var_mask.float().sum(dim=-1, keepdim=True) - 1.0).clamp_min(
            0.0
        ).unsqueeze(-1) / 5.0

        reg_stats = torch.cat(
            [
                (torch.log1p(n_obs) / 8.0).float(),
                (
                    torch.log((scale_global + 1e-6) / (s_mase + 1e-6)).clamp(-10, 10)
                    / 5.0
                ).float(),
                (
                    torch.log((scale_recent + 1e-6) / (scale_global + 1e-6)).clamp(
                        -10, 10
                    )
                    / 5.0
                ).float(),
                (
                    torch.asinh(((last_val - loc) / scale_global).clamp(-1e4, 1e4))
                    / 5.0
                ).float(),
                trend_r2.float(),
                trend_corr.float(),
                const16.float(),
                const32.float(),
                is_nonneg.float(),
                (roles == 0).float().unsqueeze(-1) * 0.5
                + n_cov_feat.expand(b, v, 1) * 0.5,
            ],
            dim=-1,
        )  # (B, V, 10)

        return {
            "patches": patches,
            "ctx_patch_valid": ctx_patch_valid,
            "reg_stats": reg_stats,
            "loc": loc.squeeze(-1).float(),
            "scale_global": scale_global.squeeze(-1).float(),
            "scale_local": scale_local.squeeze(-1).float(),
            "s_mase": s_mase.squeeze(-1).float(),
            "raw_std": raw_std.squeeze(-1).float(),
            "raw_mase": raw_mase.squeeze(-1).float(),
            "last_val": last_val.squeeze(-1).float(),
            "x_padded": x,
            "obs_padded": obs,
            "n_ctx": n_ctx,
        }

    def _rope_tables(
        self, n_ctx: int, n_out: int, device: torch.device, dtype: torch.dtype
    ):
        # Origin-aligned positions: [-n_ctx, ..., -1, 0 ([REG]), +1, ..., +n_out]
        pos = torch.arange(-n_ctx, 1 + n_out, device=device, dtype=torch.float32)
        freqs = pos[:, None] * self.rope_inv_freq[None, :]  # (S, Dh/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (S, Dh)
        return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]

    def forward(
        self,
        context: torch.Tensor,  # (B, V, L) float32, NaN = missing
        roles: torch.Tensor | None = None,  # (B, V) long, 0=target, 1=cov
        var_mask: torch.Tensor | None = None,  # (B, V) bool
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

        st = self._compute_stats_and_features(context, roles, var_mask)
        n_ctx = st["n_ctx"]
        n_out = cfg.output_patches
        p = cfg.patch_size
        embed_dtype = self.patch_embed.fc1.weight.dtype

        # Embed context patches, [REG] token, and future query tokens
        role_emb = self.role_embed(roles)  # (B, V, D)
        patch_in = st["patches"].to(embed_dtype)
        if self.conv_stem is not None:
            # Apply multi-scale Conv1d across full sequence before patching -> exact sub-patch phase features!
            # st["patches"] has shape (B, V, n_ctx, 5*p); first 3*p are [val_global, val_recent, diff_step]
            raw3 = (
                patch_in[..., : 3 * p]
                .view(b * v, n_ctx, 3, p)
                .permute(0, 2, 1, 3)
                .reshape(b * v, 3, n_ctx * p)
            )
            c3 = F.silu(self.conv_stem["k3"](raw3))
            c7 = F.silu(self.conv_stem["k7"](raw3))
            conv_feat = self.conv_stem["proj"](
                torch.cat([c3, c7], dim=1)
            )  # (B*V, 3, L_pad)
            conv_patches = (
                conv_feat.view(b, v, 3, n_ctx, p)
                .permute(0, 1, 3, 2, 4)
                .reshape(b, v, n_ctx, 3 * p)
            )
            patch_in = torch.cat([patch_in, conv_patches], dim=-1)
        ctx_tok = self.patch_embed(patch_in) + role_emb[:, :, None, :]
        reg_summary = self.reg_stats_proj(st["reg_stats"].to(embed_dtype))  # (B, V, D)
        reg_tok = (
            self.reg_token.to(embed_dtype)[None, None, :] + reg_summary + role_emb
        )[:, :, None, :]
        fut_tok = (
            self.future_queries.to(embed_dtype)[None, None, :, :]
            + role_emb[:, :, None, :]
            + 0.25 * reg_summary[:, :, None, :]
        )
        x = torch.cat(
            [ctx_tok, reg_tok, fut_tok], dim=2
        )  # (B, V, S, D), S = n_ctx + 1 + n_out
        s = x.shape[2]

        # Attention mask over time: observed context patches + [REG] + future tokens
        ctx_valid = st["ctx_patch_valid"]  # (B, V, n_ctx)
        # Ensure at least [REG] and future tokens are always valid so SDPA never sees all-False
        tail_valid = torch.ones(b, v, 1 + n_out, dtype=torch.bool, device=device)
        time_valid = torch.cat([ctx_valid, tail_valid], dim=-1)  # (B, V, S)
        time_mask = time_valid.view(b * v, 1, 1, s)

        # Length scaling (logn)
        n_valid_ctx = ctx_valid.float().sum(dim=-1).clamp_min(1.0)  # (B, V)
        logn = (
            1.0
            + torch.log(n_valid_ctx / cfg.logn_ref_time) / math.log(cfg.logn_ref_time)
        ).clamp(0.5, 2.0)
        logn_scale = logn.view(b * v, 1, 1, 1)

        cos, sin = self._rope_tables(n_ctx, n_out, device, x.dtype)
        # Precompute SeriesPhase clock once for all GroupSelfAttention layers
        clock = (torch.arange(n_ctx, device=device, dtype=torch.float32) - n_ctx)[
            :, None
        ] * self.rope_inv_freq[None, :]
        clock_cos, clock_sin = clock.cos(), clock.sin()

        v_first = None
        for block in self.blocks:
            x, v_first = block(
                x,
                cos,
                sin,
                time_mask,
                logn_scale,
                ctx_valid,
                var_mask,
                n_ctx,
                v_first,
                clock_cos,
                clock_sin,
            )

        h_fut = self.final_norm(x[:, :, n_ctx + 1 :, :])  # (B, V, n_out, D)
        raw = (
            self.head(h_fut).float().view(b, v, n_out * p, 2 + (self.num_quantiles - 1))
        )

        delta_coarse = raw[..., 0]
        delta_fine = raw[..., 1]
        q_raw = raw[..., 2:]

        last_val = st["last_val"][:, :, None]  # (B, V, 1)
        scale_g = st["scale_global"][:, :, None]  # (B, V, 1)
        scale_l = st["scale_local"][:, :, None]  # (B, V, 1)
        scale_q = torch.maximum(scale_l, 0.25 * scale_g)

        median = last_val + scale_g * delta_coarse + scale_l * delta_fine  # (B, V, H)

        m = self.median_idx
        inc_down = F.softplus(q_raw[..., :m]) * self.down_w * (2.5 * scale_q[..., None])
        inc_up = F.softplus(q_raw[..., m:]) * self.up_w * (2.5 * scale_q[..., None])
        q_down = median[..., None] - torch.flip(
            torch.cumsum(torch.flip(inc_down, dims=[-1]), dim=-1), dims=[-1]
        )
        q_up = median[..., None] + torch.cumsum(inc_up, dim=-1)
        quantiles = torch.cat([q_down, median[..., None], q_up], dim=-1)  # (B, V, H, Q)

        if self.analog_ar is not None:
            quantiles = self.analog_ar(h_fut, quantiles, st)
            median = quantiles[..., m]

        return {
            "point": median,  # (B, V, H)
            "quantiles": quantiles,  # (B, V, H, Q)
            "stats": st,
        }


def mase_hybrid_loss(
    out: dict[str, torch.Tensor],
    future: torch.Tensor,  # (B, V, H) float32, NaN = missing
    roles: torch.Tensor,  # (B, V) long, 0=target, 1=cov
    var_mask: torch.Tensor,  # (B, V) bool
    levels: torch.Tensor,  # (Q,)
    *,
    cov_weight: float = 0.5,
    w_mase: float = 0.45,
    w_rel: float = 0.35,
    w_pinball: float = 0.20,
    w_diff: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """MASE-first hybrid loss over ALL variates (target weight 1.0, covariates weight cov_weight).

    Directly optimizes:
      1) Soft-capped exact MASE L1 error on the median
      2) Per-series relative-to-naive MASE (matches nMASE & median-case nMASE)
      3) Calibrated monotone quantile pinball loss (keeps nCRPS clean)
    """
    pred_q = out["quantiles"].float()  # (B, V, H, Q)
    pred_m = out["point"].float()  # (B, V, H)
    st = out["stats"]

    valid = torch.isfinite(future) & var_mask[:, :, None]  # (B, V, H)
    y = future.float().nan_to_num(0.0)

    scale_g = st["scale_global"]  # (B, V)
    s_mase = st["s_mase"]  # (B, V)
    last_val = st["last_val"]  # (B, V)

    # Role weights: 1.0 for target, cov_weight for covariates
    rw = torch.where(
        roles == 0, torch.ones_like(scale_g), torch.full_like(scale_g, cov_weight)
    )
    rw = rw * var_mask.float()

    # Valid count per series
    n_valid = valid.float().sum(dim=-1)  # (B, V)
    series_ok = (n_valid > 0) & var_mask

    # Safe MASE denominator (smooth curves get up to 50x focus, degenerate zero-noise never explodes)
    denom_mase = torch.maximum(s_mase, 0.02 * scale_g).clamp_min(1e-6)  # (B, V)

    # 1. Soft-capped exact MASE L1 loss on median
    abs_err = (pred_m - y).abs()  # (B, V, H)
    e_mase = abs_err / denom_mase[:, :, None]
    e_mase_cap = torch.where(
        e_mase < 20.0, e_mase, 20.0 + torch.log1p((e_mase - 20.0).clamp_min(0.0))
    )
    l_mase_series = (e_mase_cap * valid.float()).sum(dim=-1) / n_valid.clamp_min(1.0)

    # 2. Relative-to-naive MASE per series (directly optimizes nMASE & median-case ratio)
    naive_mae = ((y - last_val[:, :, None]).abs() * valid.float()).sum(
        dim=-1
    ) / n_valid.clamp_min(1.0)
    pred_mae = (abs_err * valid.float()).sum(dim=-1) / n_valid.clamp_min(1.0)
    denom_rel = torch.maximum(naive_mae, denom_mase).clamp_min(1e-6)
    r_rel = pred_mae / denom_rel
    l_rel_series = torch.where(
        r_rel < 4.0, r_rel, 4.0 + torch.log1p((r_rel - 4.0).clamp_min(0.0))
    )

    # 3. Quantile pinball loss (normalized by robust combination of global scale & naive MAE)
    denom_q = torch.maximum(0.5 * scale_g + 0.5 * naive_mae, denom_mase).clamp_min(1e-6)
    err_q = (y[..., None] - pred_q) / denom_q[:, :, None, None]
    pinball = torch.maximum(levels * err_q, (levels - 1.0) * err_q).mean(
        dim=-1
    )  # (B, V, H)
    pinball_cap = torch.where(
        pinball < 10.0, pinball, 10.0 + torch.log1p((pinball - 10.0).clamp_min(0.0))
    )
    l_q_series = (pinball_cap * valid.float()).sum(dim=-1) / n_valid.clamp_min(1.0)

    # Weighted average over valid series
    w = rw * series_ok.float()
    w_sum = w.sum().clamp_min(1e-6)
    loss_mase = (l_mase_series * w).sum() / w_sum
    loss_rel = (l_rel_series * w).sum() / w_sum
    loss_q = (l_q_series * w).sum() / w_sum
    # 4. Step-to-step first-difference consistency loss (eliminates trajectory jitter on smooth curves/waves)
    if w_diff > 0:
        d_pred = pred_m[..., 1:] - pred_m[..., :-1]
        d_true = y[..., 1:] - y[..., :-1]
        d_valid = valid[..., 1:] & valid[..., :-1]
        d_err = (d_pred - d_true).abs() / denom_mase[:, :, None]
        d_cap = torch.where(
            d_err < 15.0, d_err, 15.0 + torch.log1p((d_err - 15.0).clamp_min(0.0))
        )
        l_d_series = (d_cap * d_valid.float()).sum(dim=-1) / d_valid.float().sum(
            dim=-1
        ).clamp_min(1.0)
        loss_diff = (l_d_series * w).sum() / w_sum
    else:
        loss_diff = loss_mase.new_zeros(())

    total = (
        w_mase * loss_mase + w_rel * loss_rel + w_pinball * loss_q + w_diff * loss_diff
    )

    # Track target-only relative MASE for logging
    tw = (roles == 0).float() * series_ok.float()
    target_rel = ((r_rel.clamp_max(5.0) * tw).sum() / tw.sum().clamp_min(1e-6)).item()
    return total, {
        "loss": float(total.item()),
        "l_mase": float(loss_mase.item()),
        "l_rel": float(loss_rel.item()),
        "l_q": float(loss_q.item()),
        "target_rel": float(target_rel),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    cfg = BasinNextConfig()
    m = BasinNext(cfg)
    n_params = count_parameters(m)
    print(f"BasinNext params: {n_params:,} ({n_params / 1e6:.2f}M)")
    assert n_params <= 30_000_000, f"Exceeded 30M cap: {n_params:,}"  # nosec B101 - shape and argument checks during research runs
    # Smoke test: batch of 2, 4 variates, length 300 (non-multiple of 16), NaNs + constant channel
    ctx = torch.randn(2, 4, 300)
    ctx[0, 1, :50] = float("nan")
    ctx[1, 2, :] = 5.0  # constant channel
    fut = torch.randn(2, 4, 112)
    roles = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]])
    vmask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    out = m(ctx, roles=roles, var_mask=vmask)
    assert out["quantiles"].shape == (2, 4, 112, 9)  # nosec B101 - shape and argument checks during research runs
    assert torch.isfinite(out["quantiles"]).all()  # nosec B101 - shape and argument checks during research runs
    # Monotonicity check
    assert (out["quantiles"].diff(dim=-1) >= -1e-6).all()  # nosec B101 - shape and argument checks during research runs
    loss, metrics = mase_hybrid_loss(out, fut, roles, vmask, m.levels)
    loss.backward()
    assert torch.isfinite(loss)  # nosec B101 - shape and argument checks during research runs
    # Verify non-zero gradients in GroupSelfAttention and PatchEmbed
    g_norm = sum(
        p.grad.norm().item()
        for p in m.blocks[0].group_attn.parameters()
        if p.grad is not None
    )
    assert g_norm > 0, "Zero gradient in GroupSelfAttention!"  # nosec B101 - shape and argument checks during research runs
    print("Smoke test PASSED!", metrics, f"group_attn grad norm={g_norm:.4f}")
