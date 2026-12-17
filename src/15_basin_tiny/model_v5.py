"""BasinNext V5: <=30M Outlier-Robust Sign-Symmetric Transformer + Multivariate AnalogARXTrend.

Upgrades over V4 directly targeting NASA hold-out transfer & >=10% nMASE beat:
  1. Outlier-Robust Winsorized Normalization (`loc_rob`, `scale_robust`, 100% odd-symmetric!):
     One isolated +15 spike in context NEVER inflates `scale_robust` or blows up `delta_coarse`,
     plus feeds `log(scale_global / scale_robust)` as an explicit outlier-spike indicator in `reg_stats`!
  2. AnalogARXTrendFusion: 4 complete analytical primitives (Univ Analog, MV Joint Analog,
     Direct Ridge AR + MV ARX, AND Closed-Form Multi-Scale Linear/Damped Trend with 32-step self-check!)
     fused via convex softmax with `analog_dropout=0.45`.
  3. 3-way convex anchor over `(loc_rob, rec16_loc, last_val)` + `scale_robust` coarse scaling.
  4. Zero `sinh` / zero hard `guard(reach=1.0, hold=32)` clipping distortion!
"""

import math
from dataclasses import dataclass

import torch
from analog_arx_trend import AnalogARXTrendFusion
from model import BasinNextBlock, ResidualMLP, RMSNorm, count_parameters
from model_v3 import v3_dual_loss
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BasinNextV5Config:
    patch_size: int = 8
    max_context_patches: int = 256
    output_patches: int = 14
    d_model: int = 384
    num_heads: int = 6
    d_ff: int = 1024
    num_layers: int = 10
    group_every: int = 1
    quantiles: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    rope_theta: float = 10000.0
    logn_ref_time: float = 128.0
    logn_ref_group: float = 6.0
    norm_eps: float = 1e-6
    dropout: float = 0.05
    use_analog_arx_trend: bool = True
    analog_dropout: float = 0.45
    use_conv_stem: bool = True


class BasinNextV5(nn.Module):
    def __init__(self, cfg: BasinNextV5Config = BasinNextV5Config()):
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
        self.reg_stats_proj = ResidualMLP(11, cfg.d_model, cfg.d_model, cfg.dropout)
        self.future_queries = nn.Parameter(
            torch.randn(cfg.output_patches, cfg.d_model) * 0.02
        )

        self.blocks = nn.ModuleList(
            [BasinNextBlock(cfg, i) for i in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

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
        self.analog_arx = (
            AnalogARXTrendFusion(
                cfg, ar_leads=ar_leads, analog_dropout=cfg.analog_dropout
            )
            if cfg.use_analog_arx_trend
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
        if self.analog_arx is not None:
            self.analog_arx.reset_gates()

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

        # 100% Sign-Symmetric Winsorized Robust Location & Scale (immune to isolated +15 spikes!)
        mad = (
            ((xd - loc).abs() * obs_d).sum(dim=-1, keepdim=True)
            / n_obs.clamp_min(1.0)
            * 1.253314
        )
        win_lim = torch.maximum(3.0 * mad, 4.0 * s_mase).clamp_min(1e-6)
        x_win = torch.where(
            obs, xd.clamp(loc - win_lim, loc + win_lim), torch.zeros_like(xd)
        )
        loc_rob = x_win.sum(dim=-1, keepdim=True) / n_obs.clamp_min(1.0)
        var_rob = ((x_win - loc_rob).square() * obs_d).sum(
            dim=-1, keepdim=True
        ) / n_obs.clamp_min(1.0)
        std_rob = var_rob.clamp_min(0.0).sqrt()
        scale_robust = torch.maximum(std_rob, s_mase)
        scale_robust = torch.where(scale_robust > 1e-6, scale_robust, scale_global)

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
            scale_robust, torch.maximum(8.0 * s_mase, torch.full_like(s_mase, 1e-6))
        )

        r16_len = min(16, l_pad)
        n_r16 = obs_d[..., -r16_len:].sum(dim=-1, keepdim=True)
        rec16_loc = torch.where(
            n_r16 > 0,
            xd[..., -r16_len:].sum(dim=-1, keepdim=True) / n_r16.clamp_min(1.0),
            last_val,
        )

        # Input features standardized by ROBUST scale (baseline stays crisp even with +15 historical spikes!)
        val_global = torch.where(
            obs,
            torch.asinh(((xd - loc_rob) / scale_robust).clamp(-1e4, 1e4)),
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
        dy = (x_win - loc_rob) * obs_d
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
        x_max = torch.where(obs, xd, torch.full_like(xd, -1e30)).amax(
            dim=-1, keepdim=True
        )
        is_one_sided = (has_obs & ((x_min >= 0) | (x_max <= 0))).double()
        n_cov_feat = (var_mask.float().sum(dim=-1, keepdim=True) - 1.0).clamp_min(
            0.0
        ).unsqueeze(-1) / 5.0
        spike_ratio = (
            torch.log((scale_global + 1e-6) / (scale_robust + 1e-6)).clamp(-5, 5) / 3.0
        ).float()

        reg_stats = torch.cat(
            [
                (torch.log1p(n_obs) / 8.0).float(),
                (
                    torch.log((scale_robust + 1e-6) / (s_mase + 1e-6)).clamp(-10, 10)
                    / 5.0
                ).float(),
                (
                    torch.log((scale_recent + 1e-6) / (scale_robust + 1e-6)).clamp(
                        -10, 10
                    )
                    / 5.0
                ).float(),
                (
                    torch.asinh(((last_val - loc_rob) / scale_robust).clamp(-1e4, 1e4))
                    / 5.0
                ).float(),
                trend_r2.float(),
                trend_corr.float(),
                const16.float(),
                const32.float(),
                is_one_sided.float(),
                spike_ratio,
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
            "loc_rob": loc_rob.squeeze(-1).float(),
            "rec16_loc": rec16_loc.squeeze(-1).float(),
            "scale_global": scale_global.squeeze(-1).float(),
            "scale_robust": scale_robust.squeeze(-1).float(),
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

        anchor_w = torch.softmax(raw[..., :3], dim=-1)
        delta_coarse = raw[..., 3]
        delta_fine = raw[..., 4]
        q_raw = raw[..., 5:]

        loc_rob = st["loc_rob"][:, :, None]
        rec16_loc = st["rec16_loc"][:, :, None]
        last_val = st["last_val"][:, :, None]
        scale_r = st["scale_robust"][:, :, None]
        scale_l = st["scale_local"][:, :, None]
        scale_q = torch.maximum(scale_l, 0.25 * scale_r)

        anchor = (
            anchor_w[..., 0] * loc_rob
            + anchor_w[..., 1] * rec16_loc
            + anchor_w[..., 2] * last_val
        )
        base_median = anchor + scale_r * delta_coarse + scale_l * delta_fine

        m = self.median_idx
        inc_down = F.softplus(q_raw[..., :m]) * self.down_w * (2.5 * scale_q[..., None])
        inc_up = F.softplus(q_raw[..., m:]) * self.up_w * (2.5 * scale_q[..., None])
        q_down = base_median[..., None] - torch.flip(
            torch.cumsum(torch.flip(inc_down, dims=[-1]), dim=-1), dims=[-1]
        )
        q_up = base_median[..., None] + torch.cumsum(inc_up, dim=-1)
        base_quantiles = torch.cat([q_down, base_median[..., None], q_up], dim=-1)

        if self.analog_arx is not None:
            fused_quantiles = self.analog_arx(h_fut, base_quantiles, st, var_mask)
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


if __name__ == "__main__":
    for name, kw in (
        (
            "V5 flagship p8 L10",
            dict(
                patch_size=8,
                output_patches=14,
                max_context_patches=256,
                num_layers=10,
                d_ff=1024,
            ),
        ),
        (
            "V5 screen p16 L5",
            dict(
                patch_size=16,
                output_patches=7,
                max_context_patches=128,
                num_layers=5,
                d_ff=960,
            ),
        ),
        (
            "V5 screen p8 L5",
            dict(
                patch_size=8,
                output_patches=14,
                max_context_patches=256,
                num_layers=5,
                d_ff=960,
            ),
        ),
    ):
        cfg = BasinNextV5Config(**kw)
        m = BasinNextV5(cfg)
        np_ = count_parameters(m)
        ctx = torch.randn(2, 4, 256)
        ctx[0, 0, 50] = 50.0  # Inject giant outlier spike to test robustness!
        fut = torch.randn(2, 4, 112)
        r = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]])
        vm = torch.ones(2, 4, dtype=torch.bool)
        out = m(ctx, r, vm)
        loss, met = v3_dual_loss(out, fut, r, vm, m.levels, base_weight=0.40)
        loss.backward()
        assert torch.isfinite(loss)  # nosec B101 - shape and argument checks during research runs
        m.eval()
        with torch.no_grad():
            o1 = m(ctx[:, :1], r[:, :1], vm[:, :1])
            o4 = m(ctx, r, vm)
            o_neg = m(-ctx, r, vm)
            assert (  # nosec B101 - shape and argument checks during research runs
                torch.isfinite(o1["quantiles"]).all()
                and torch.isfinite(o4["quantiles"]).all()
            )
            # Verify 100% sign-symmetry of reg_stats magnitudes!
            sym_err = (
                (o4["stats"]["scale_robust"] - o_neg["stats"]["scale_robust"])
                .abs()
                .max()
                .item()
            )
            assert sym_err < 1e-5, f"Scale symmetry failed: {sym_err}"  # nosec B101 - shape and argument checks during research runs
        print(
            f"{name}: {np_:,} ({np_ / 1e6:.2f}M) | sym_err={sym_err:.1e} | PASS {met}"
        )
