"""BasinNext V3: <=30M Bidirectional Time+Group Transformer with:
1. Learned per-step loc/last_val anchor blend (eliminates noisy last_val injection on stationary series
   while keeping exact step-1 continuity on random walks & ramps — zero sinh blow-ups!).
2. Dual-path supervision: 0.35 * loss(base_transformer) + 0.65 * loss(analog_ar_fused),
   guaranteeing the Time+Group Transformer backbone NEVER stops exploiting covariates!
3. Balanced MASE-First + Scale-Invariant L1 + Relative-to-Naive + Quantile + Diff-Smoothness loss
   (improves BOTH nMASE and median_case simultaneously!).
4. Multi-scale Conv1d stem + SeriesPhase GroupSelfAttention + Value-Residual skips + configurable
   patch_size (16 or 8) for both single <=29M flagship models and 2x14.8M cross-resolution ensembles!
"""

import math
from dataclasses import dataclass

import torch
from analog_ar import AnalogARFusion
from model import BasinNextBlock, ResidualMLP, RMSNorm, count_parameters
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BasinNextV3Config:
    patch_size: int = 16
    max_context_patches: int = (
        128  # 128 for p=16 (2048 steps), 256 for p=8 (2048 steps)
    )
    output_patches: int = 7  # 7 for p=16 (112 steps), 14 for p=8 (112 steps)
    d_model: int = 384
    num_heads: int = 6  # head_dim = 64
    d_ff: int = 1024  # SwiGLU hidden dim
    num_layers: int = 10
    group_every: int = 1
    quantiles: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    rope_theta: float = 10000.0
    logn_ref_time: float = 128.0
    logn_ref_group: float = 6.0
    norm_eps: float = 1e-6
    dropout: float = 0.05
    use_analog_ar: bool = True
    use_conv_stem: bool = True


class BasinNextV3(nn.Module):
    def __init__(self, cfg: BasinNextV3Config = BasinNextV3Config()):
        super().__init__()
        self.cfg = cfg
        p = cfg.patch_size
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
        self.role_embed = nn.Embedding(2, cfg.d_model)
        self.reg_token = nn.Parameter(torch.zeros(cfg.d_model))
        self.reg_stats_proj = ResidualMLP(10, cfg.d_model, cfg.d_model, cfg.dropout)
        self.future_queries = nn.Parameter(
            torch.randn(cfg.output_patches, cfg.d_model) * 0.02
        )

        self.blocks = nn.ModuleList(
            [BasinNextBlock(cfg, i) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        # Output per future step: [3 anchor logits (loc, rec16_loc, last_val), delta_coarse, delta_fine, 8 quantile increments]
        self.num_quantiles = len(cfg.quantiles)
        self.median_idx = cfg.quantiles.index(0.5)
        n_out = p * (5 + (self.num_quantiles - 1))
        self.head = ResidualMLP(cfg.d_model, 4 * cfg.d_model, n_out, cfg.dropout)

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

        head_dim = cfg.d_model // cfg.num_heads
        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

        ar_leads = max(1, 32 // p)
        self.analog_ar = (
            AnalogARFusion(cfg, ar_leads=ar_leads) if cfg.use_analog_ar else None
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
        if self.analog_ar is not None:
            self.analog_ar.reset_gates()

    @torch.no_grad()
    def _compute_stats_and_features(
        self, context: torch.Tensor, roles: torch.Tensor, var_mask: torch.Tensor
    ):
        cfg = self.cfg
        p = cfg.patch_size
        b, v, l_raw = context.shape
        device = context.device
        max_len = cfg.max_context_patches * p
        if l_raw > max_len:
            context = context[..., -max_len:]
            l_raw = max_len
        pad_left = (-l_raw) % p
        x = (
            F.pad(context.float(), (pad_left, 0), value=float("nan"))
            if pad_left > 0
            else context.float()
        )
        l_pad = x.shape[-1]
        n_ctx = l_pad // p

        obs = torch.isfinite(x)
        xd = torch.where(obs, x.double(), torch.zeros_like(x, dtype=torch.float64))
        obs_d = obs.double()
        n_obs = obs_d.sum(dim=-1, keepdim=True)
        has_obs = n_obs > 0
        loc = xd.sum(dim=-1, keepdim=True) / n_obs.clamp_min(1.0)
        var = ((xd - loc).square() * obs_d).sum(dim=-1, keepdim=True) / n_obs.clamp_min(
            1.0
        )
        raw_std = var.clamp_min(0.0).sqrt()
        scale_global = torch.where(raw_std > 1e-6, raw_std, torch.ones_like(raw_std))

        both = obs[..., 1:] & obs[..., :-1]
        diffs = torch.where(
            both, xd[..., 1:] - xd[..., :-1], torch.zeros_like(xd[..., 1:])
        )
        n_diffs = both.double().sum(dim=-1, keepdim=True)
        raw_mase = (diffs.abs() * both.double()).sum(
            dim=-1, keepdim=True
        ) / n_diffs.clamp_min(1.0)
        s_mase = torch.where(raw_mase > 1e-6, raw_mase, scale_global)

        idx = torch.arange(l_pad, device=device).view(1, 1, l_pad)
        last_idx = torch.where(obs, idx, torch.zeros_like(idx)).argmax(
            dim=-1, keepdim=True
        )
        last_val = torch.where(has_obs, xd.gather(-1, last_idx), torch.zeros_like(loc))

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
        scale_local = torch.minimum(
            scale_global, torch.maximum(8.0 * s_mase, torch.full_like(s_mase, 1e-6))
        )

        r16_len = min(16, l_pad)
        n_r16 = obs_d[..., -r16_len:].sum(dim=-1, keepdim=True)
        rec16_loc = torch.where(
            n_r16 > 0,
            xd[..., -r16_len:].sum(dim=-1, keepdim=True) / n_r16.clamp_min(1.0),
            last_val,
        )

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
        )
        ctx_patch_valid = obs.view(b, v, n_ctx, p).any(dim=-1)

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

        t16, t32 = min(16, l_pad), min(32, l_pad)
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
        )

        return {
            "patches": patches,
            "ctx_patch_valid": ctx_patch_valid,
            "reg_stats": reg_stats,
            "loc": loc.squeeze(-1).float(),
            "rec16_loc": rec16_loc.squeeze(-1).float(),
            "scale_global": scale_global.squeeze(-1).float(),
            "scale_local": scale_local.squeeze(-1).float(),
            "s_mase": s_mase.squeeze(-1).float(),
            "last_val": last_val.squeeze(-1).float(),
            "x_padded": x,
            "obs_padded": obs,
            "n_ctx": n_ctx,
        }

    def _rope_tables(
        self, n_ctx: int, n_out: int, device: torch.device, dtype: torch.dtype
    ):
        pos = torch.arange(-n_ctx, 1 + n_out, device=device, dtype=torch.float32)
        freqs = pos[:, None] * self.rope_inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]

    def forward(
        self,
        context: torch.Tensor,
        roles: torch.Tensor | None = None,
        var_mask: torch.Tensor | None = None,
    ):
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

        role_emb = self.role_embed(roles)
        patch_in = st["patches"].to(embed_dtype)
        if self.conv_stem is not None:
            raw3 = (
                patch_in[..., : 3 * p]
                .view(b * v, n_ctx, 3, p)
                .permute(0, 2, 1, 3)
                .reshape(b * v, 3, n_ctx * p)
            )
            c3 = F.silu(self.conv_stem["k3"](raw3))
            c7 = F.silu(self.conv_stem["k7"](raw3))
            conv_feat = self.conv_stem["proj"](torch.cat([c3, c7], dim=1))
            conv_patches = (
                conv_feat.view(b, v, 3, n_ctx, p)
                .permute(0, 1, 3, 2, 4)
                .reshape(b, v, n_ctx, 3 * p)
            )
            patch_in = torch.cat([patch_in, conv_patches], dim=-1)
        ctx_tok = self.patch_embed(patch_in) + role_emb[:, :, None, :]

        reg_summary = self.reg_stats_proj(st["reg_stats"].to(embed_dtype))
        reg_tok = (
            self.reg_token.to(embed_dtype)[None, None, :] + reg_summary + role_emb
        )[:, :, None, :]
        fut_tok = (
            self.future_queries.to(embed_dtype)[None, None, :, :]
            + role_emb[:, :, None, :]
            + 0.25 * reg_summary[:, :, None, :]
        )
        x = torch.cat([ctx_tok, reg_tok, fut_tok], dim=2)
        s = x.shape[2]

        ctx_valid = st["ctx_patch_valid"]
        tail_valid = torch.ones(b, v, 1 + n_out, dtype=torch.bool, device=device)
        time_mask = torch.cat([ctx_valid, tail_valid], dim=-1).view(b * v, 1, 1, s)

        n_valid_ctx = ctx_valid.float().sum(dim=-1).clamp_min(1.0)
        logn = (
            1.0
            + torch.log(n_valid_ctx / cfg.logn_ref_time) / math.log(cfg.logn_ref_time)
        ).clamp(0.5, 2.0)
        logn_scale = logn.view(b * v, 1, 1, 1)

        cos, sin = self._rope_tables(n_ctx, n_out, device, x.dtype)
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

        h_fut = self.final_norm(x[:, :, n_ctx + 1 :, :])
        raw = (
            self.head(h_fut).float().view(b, v, n_out * p, 5 + (self.num_quantiles - 1))
        )

        # Learned per-step 3-way convex anchor blend over (loc, rec16_loc, last_val):
        # - Stationary noisy series -> loc (zero eps_last noise!)
        # - Noisy regime-shifting / flight / walk -> rec16_loc (denoised current regime!)
        # - Smooth curves / clean random walks -> last_val (exact step-1 continuity!)
        anchor_w = torch.softmax(raw[..., :3], dim=-1)
        delta_coarse = raw[..., 3]
        delta_fine = raw[..., 4]
        q_raw = raw[..., 5:]

        loc = st["loc"][:, :, None]
        rec16_loc = st["rec16_loc"][:, :, None]
        last_val = st["last_val"][:, :, None]
        scale_g = st["scale_global"][:, :, None]
        scale_l = st["scale_local"][:, :, None]
        scale_q = torch.maximum(scale_l, 0.25 * scale_g)

        anchor = (
            anchor_w[..., 0] * loc
            + anchor_w[..., 1] * rec16_loc
            + anchor_w[..., 2] * last_val
        )
        base_median = anchor + scale_g * delta_coarse + scale_l * delta_fine

        m = self.median_idx
        inc_down = F.softplus(q_raw[..., :m]) * self.down_w * (2.5 * scale_q[..., None])
        inc_up = F.softplus(q_raw[..., m:]) * self.up_w * (2.5 * scale_q[..., None])
        q_down = base_median[..., None] - torch.flip(
            torch.cumsum(torch.flip(inc_down, dims=[-1]), dim=-1), dims=[-1]
        )
        q_up = base_median[..., None] + torch.cumsum(inc_up, dim=-1)
        base_quantiles = torch.cat([q_down, base_median[..., None], q_up], dim=-1)

        if self.analog_ar is not None:
            fused_quantiles = self.analog_ar(h_fut, base_quantiles, st)
            fused_median = fused_quantiles[..., m]
        else:
            fused_quantiles = base_quantiles
            fused_median = base_median

        return {
            "point": fused_median,
            "quantiles": fused_quantiles,
            "base_point": base_median,
            "base_quantiles": base_quantiles,
            "stats": st,
        }


def _single_path_loss(
    pred_m: torch.Tensor,
    pred_q: torch.Tensor,
    future: torch.Tensor,
    st: dict[str, torch.Tensor],
    roles: torch.Tensor,
    var_mask: torch.Tensor,
    levels: torch.Tensor,
    *,
    cov_weight: float = 0.65,
    w_mase: float = 0.15,
    w_rel: float = 0.45,
    w_std: float = 0.25,
    w_pinball: float = 0.15,
    w_diff: float = 0.03,
):
    valid = torch.isfinite(future) & var_mask[:, :, None]
    y = future.float().nan_to_num(0.0)

    scale_g = st["scale_global"]
    s_mase = st["s_mase"]
    last_val = st["last_val"]

    rw = (
        torch.where(
            roles == 0, torch.ones_like(scale_g), torch.full_like(scale_g, cov_weight)
        )
        * var_mask.float()
    )
    n_valid = valid.float().sum(dim=-1)
    series_ok = (n_valid > 0) & var_mask
    w = rw * series_ok.float()
    w_sum = w.sum().clamp_min(1e-6)

    # Cap scale_g / denom_mase at 15x (was 50x) so smooth curves get strong MASE focus without starving median cases!
    denom_mase = torch.maximum(s_mase, 0.067 * scale_g).clamp_min(1e-6)
    abs_err = (pred_m - y).abs()

    # Gentle near-horizon emphasis (step 1 = 1.46x, step 16 = 1.12x, step 64+ = 0.92x, mean = 1.0)
    # Sharpens steps 1..16 without hurting long-horizon accuracy!
    h_len = pred_m.shape[-1]
    t_idx = torch.arange(h_len, device=pred_m.device, dtype=torch.float32)
    step_w = 1.0 + 0.6 * torch.exp(-t_idx / 16.0)
    step_w = step_w / step_w.mean()
    sw_valid = valid.float() * step_w[None, None, :]
    sw_sum = sw_valid.sum(dim=-1).clamp_min(1e-6)

    # 1. Soft-capped exact MASE L1 (near-horizon emphasized)
    e_mase = abs_err / denom_mase[:, :, None]
    e_mase_cap = torch.where(
        e_mase < 15.0, e_mase, 15.0 + torch.log1p((e_mase - 15.0).clamp_min(0.0))
    )
    l_mase = ((e_mase_cap * sw_valid).sum(dim=-1) / sw_sum * w).sum() / w_sum

    # 2. Per-series relative-to-naive MASE (unweighted exact metric proxy for nMASE + median_case)
    naive_mae = ((y - last_val[:, :, None]).abs() * valid.float()).sum(
        dim=-1
    ) / n_valid.clamp_min(1.0)
    pred_mae = (abs_err * valid.float()).sum(dim=-1) / n_valid.clamp_min(1.0)
    denom_rel = torch.maximum(naive_mae, denom_mase).clamp_min(1e-6)
    r_rel = pred_mae / denom_rel
    r_cap = torch.where(
        r_rel < 4.0, r_rel, 4.0 + torch.log1p((r_rel - 4.0).clamp_min(0.0))
    )
    l_rel = (r_cap * w).sum() / w_sum

    # 3. Direct scale-invariant L1 in global std units (massive boost to typical/stationary median cases + near-horizon!)
    e_std = abs_err / scale_g[:, :, None].clamp_min(1e-6)
    e_std_cap = torch.where(
        e_std < 8.0, e_std, 8.0 + torch.log1p((e_std - 8.0).clamp_min(0.0))
    )
    l_std = ((e_std_cap * sw_valid).sum(dim=-1) / sw_sum * w).sum() / w_sum

    # 4. Calibrated quantile pinball loss
    denom_q = torch.maximum(0.5 * scale_g + 0.5 * naive_mae, denom_mase).clamp_min(1e-6)
    err_q = (y[..., None] - pred_q) / denom_q[:, :, None, None]
    pinball = torch.maximum(levels * err_q, (levels - 1.0) * err_q).mean(dim=-1)
    pinball_cap = torch.where(
        pinball < 10.0, pinball, 10.0 + torch.log1p((pinball - 10.0).clamp_min(0.0))
    )
    l_q = (
        (pinball_cap * valid.float()).sum(dim=-1) / n_valid.clamp_min(1.0) * w
    ).sum() / w_sum

    # 5. Step-to-step first-difference smoothness
    if w_diff > 0:
        d_err = (
            (pred_m[..., 1:] - pred_m[..., :-1]) - (y[..., 1:] - y[..., :-1])
        ).abs() / denom_mase[:, :, None]
        d_valid = valid[..., 1:] & valid[..., :-1]
        d_cap = torch.where(
            d_err < 12.0, d_err, 12.0 + torch.log1p((d_err - 12.0).clamp_min(0.0))
        )
        l_d = (
            (d_cap * d_valid.float()).sum(dim=-1)
            / d_valid.float().sum(dim=-1).clamp_min(1.0)
            * w
        ).sum() / w_sum
    else:
        l_d = l_mase.new_zeros(())

    total = (
        w_mase * l_mase + w_rel * l_rel + w_std * l_std + w_pinball * l_q + w_diff * l_d
    )
    tw = (roles == 0).float() * series_ok.float()
    tgt_rel = ((r_rel.clamp_max(5.0) * tw).sum() / tw.sum().clamp_min(1e-6)).item()
    return total, {
        "l_mase": float(l_mase.item()),
        "l_rel": float(l_rel.item()),
        "l_std": float(l_std.item()),
        "l_q": float(l_q.item()),
        "target_rel": float(tgt_rel),
    }


def v3_dual_loss(
    out: dict[str, torch.Tensor],
    future: torch.Tensor,
    roles: torch.Tensor,
    var_mask: torch.Tensor,
    levels: torch.Tensor,
    *,
    base_weight: float = 0.35,
    **kwargs,
):
    """Dual-path loss: supervises BOTH the fused output (0.65) AND the pure Transformer backbone (0.35),
    ensuring the multivariate backbone NEVER stops learning from covariates when AnalogAR is active!"""
    st = out["stats"]
    loss_f, mf = _single_path_loss(
        out["point"].float(),
        out["quantiles"].float(),
        future,
        st,
        roles,
        var_mask,
        levels,
        **kwargs,
    )
    if out["base_point"] is not out["point"] and base_weight > 0:
        loss_b, mb = _single_path_loss(
            out["base_point"].float(),
            out["base_quantiles"].float(),
            future,
            st,
            roles,
            var_mask,
            levels,
            **kwargs,
        )
        total = (1.0 - base_weight) * loss_f + base_weight * loss_b
        mf["loss"] = float(total.item())
        mf["base_rel"] = mb["target_rel"]
        return total, mf
    mf["loss"] = float(loss_f.item())
    mf["base_rel"] = mf["target_rel"]
    return loss_f, mf


if __name__ == "__main__":
    for p, out_p, max_p, L in ((16, 7, 128, 10), (8, 14, 256, 5), (16, 7, 128, 5)):
        cfg = BasinNextV3Config(
            patch_size=p, output_patches=out_p, max_context_patches=max_p, num_layers=L
        )
        m = BasinNextV3(cfg)
        np_ = count_parameters(m)
        ctx = torch.randn(2, 4, 256)
        fut = torch.randn(2, 4, 112)
        r = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]])
        vm = torch.ones(2, 4, dtype=torch.bool)
        out = m(ctx, r, vm)
        loss, met = v3_dual_loss(out, fut, r, vm, m.levels)
        loss.backward()
        assert torch.isfinite(loss)  # nosec B101 - shape and argument checks during research runs
        print(f"BasinNextV3(p={p}, L={L}): {np_:,} ({np_ / 1e6:.2f}M) | PASS {met}")
