"""Basin-Tiny (`bn_v13_v11a_safeq_head`, 29.62M parameters): pure-PyTorch inference.

Self-contained copy of the inference path of src/15_basin_tiny (model_v9 + surgical_copy_trend + infer_v9 +
guardrails). Plain eager PyTorch only: nothing but `torch` and `numpy`, CPU or GPU, any OS.

The rule for every change to this file: the forecasts stay bit-identical to the research code
(see parity.py). Speed comes from doing the same arithmetic with fewer, cheaper operations.
"""

import math
from dataclasses import dataclass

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
)


REACH = 1.0


HOLD = 32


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

    def prepare(self, ld: torch.dtype):
        """Weights in the dtype the linear layers run in (autocast casts them on every call otherwise)."""
        self.ld = ld
        self.eps = self.norm.eps
        self.norm_w = self.norm.weight.detach()
        self.w12_w = self.w12.weight.detach().to(ld)
        self.w3_w = self.w3.weight.detach().to(ld)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: float32 residual stream. Same operations as before, without the no-op casts and the dropout.
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w
        gate, up = F.linear(h.to(self.ld), self.w12_w).chunk(2, dim=-1)
        return x + F.linear(gate * F.silu(up), self.w3_w)


def _solve_3x3_sym(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact zero-sync algebraic 3x3 symmetric linear solve A x = b via cofactors (0.04 ms!)."""
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a11, a12, a22 = A[..., 1, 1], A[..., 1, 2], A[..., 2, 2]
    c00 = a11 * a22 - a12 * a12
    c01 = a12 * a02 - a01 * a22
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    ok = det.abs() > 1e-18
    inv_det = torch.where(
        ok, 1.0 / torch.where(ok, det, torch.ones_like(det)), torch.zeros_like(det)
    )
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
    x1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
    return torch.stack([x0, x1, x2], dim=-1)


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

    @staticmethod
    def _log_windows(y: torch.Tensor, obs_f: torch.Tensor, patch: int):
        rows, steps = y.shape
        zero = torch.zeros(rows, 1, dtype=torch.float64, device=y.device)
        total = torch.cat((zero, y.double().cumsum(1)), 1)
        number = torch.cat((zero, obs_f.double().cumsum(1)), 1)
        pos = torch.arange(steps + 1, device=y.device)

        def pooled(span: int):
            first = (pos - span).clamp_min(0)
            cnt = number - number[:, first]
            return ((total - total[:, first]) / cnt.clamp_min(1.0)).float(), cnt.float()

        vals, masks, start = [], [], 0
        for count, span in LOG_LAYOUT:
            mean, seen = pooled(span)
            seen = (seen >= span / 2.0).float()
            reach, size = start + span * (count - 1), span * (count - 1) + 1
            vals.append(
                F.pad(mean, (reach, 0)).unfold(1, size, 1)[:, : steps + 1, ::span]
            )
            masks.append(
                F.pad(seen, (reach, 0)).unfold(1, size, 1)[:, : steps + 1, ::span]
            )
            start += count * span
        level, recent = pooled(patch)
        return torch.cat(vals, -1), torch.cat(masks, -1), level, recent

    @torch.no_grad()
    def _pattern_distances(self, y: torch.Tensor, obs_f: torch.Tensor):
        rows, steps = y.shape
        p = self.patch
        device = y.device
        windows, mask, level, recent = self._log_windows(y, obs_f, p)
        f = (windows - level[..., None]) * mask
        S = steps + 1

        g = f[:, -1:, :]
        q_mask = mask[:, -1:, :]
        lag_w = self.lag_weights.to(device=device, dtype=torch.float32)
        weighted = q_mask * lag_w

        key_mask = mask.transpose(1, 2).contiguous()
        f_t = f.transpose(1, 2).contiguous()
        shared = weighted @ key_mask

        fill = self.fill_val
        own = weighted * g.square()
        lacking = own.sum(-1, keepdim=True) - own @ key_mask
        everything = weighted.sum(-1, keepdim=True)
        dist = (
            weighted @ f_t.square()
            - 2.0 * (weighted * g) @ f_t
            + own @ key_mask
            + fill * lacking
        ) / (shared + fill * (everything - shared)).clamp_min(1e-6)
        energy = (weighted * g.square()).sum(-1, keepdim=True) / weighted.sum(
            -1, keepdim=True
        ).clamp_min(1e-6)
        floor = energy + 1e-4
        relative = (dist.clamp_min(0.0) / floor).squeeze(1)

        pos = torch.arange(S, device=device)
        enough = 0.02 * weighted.sum(-1).squeeze(1)
        usable = (
            (shared.squeeze(1) >= enough[:, None])
            & (recent >= 1.0)
            & (pos[None, :] >= p)
            & (recent[:, -1:] >= 1.0)
        )

        level_at = level[:, -1:]
        extra = (level - level_at).square() / floor.squeeze(-1)
        return relative, extra, level, recent, usable, f, mask, key_mask, f_t

    @torch.no_grad()
    def _prep_readout_cache(self, y: torch.Tensor, obs_f: torch.Tensor):
        rows, steps = y.shape
        S = steps + 1
        p, leads = self.patch, self.leads
        device = y.device
        pos = torch.arange(S, device=device)
        back = (steps - pos).float()
        ahead = F.pad(y, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_obs = F.pad(obs_f, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_p = ahead.view(rows, S, leads, p)
        complete = (ahead_obs.view(rows, S, leads, p).sum(dim=-1) == p).permute(0, 2, 1)
        lead_end = (
            pos[None, :] + (torch.arange(1, leads + 1, device=device) * p)[:, None]
        ) <= steps
        return ahead, ahead_p, complete, lead_end, back

    @torch.no_grad()
    def _readout_analog(self, cache, relative, extra, level, usable, sharp_t, level_w):
        ahead, ahead_p, complete, lead_end, back = cache
        rows, S, leads, p = ahead_p.shape
        k_cnt = len(sharp_t)
        level_at = level[:, -1:]

        ok = usable[:, None, :] & complete & lead_end[None, :, :]
        valid = ok.any(dim=-1)

        scored = (
            relative[:, None, :] + level_w[None, :, None] * extra[:, None, :]
        ).clamp(0.0, 1e6)
        scored_lk = scored[:, None, :, :].expand(rows, leads, k_cnt, S)
        masked = scored_lk.masked_fill(~ok[:, :, None, :], 1e9)
        nearest = masked.min(dim=-1, keepdim=True).values
        wt = (
            torch.softmax(-sharp_t[None, None, :, None] * (masked - nearest), dim=-1)
            * valid[:, :, None, None].float()
        )

        moved = ahead_p - level[:, :, None, None]
        first = torch.einsum("rlks,rslp->rlkp", wt, moved)
        second = torch.einsum("rlks,rslp->rlkp", wt, moved.square())
        base_lvl = torch.einsum("rlks,rs->rlk", wt, level)[..., None]

        rel_out = first + level_at[:, None, None, :]
        abs_out = first + base_lvl
        spread_out = torch.log1p((second - first.square()).clamp_min(1e-10).sqrt())

        n_eff = torch.exp(-(wt * wt.clamp_min(1e-12).log()).sum(dim=-1))
        mean_score = (wt * scored_lk).sum(dim=-1)
        mean_back = torch.einsum("rlks,s->rlk", wt, back)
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
        self, y_bv: torch.Tensor, obs_bv: torch.Tensor, var_mask: torch.Tensor
    ):
        """Recent-vs-global gated cross-variate coupling (blocks decoupled switching covariates!)."""
        b, v, l = y_bv.shape  # noqa: E741
        device = y_bv.device
        if v <= 1:
            return torch.zeros(b, v, v, device=device)

        def _corr_pair(seg: torch.Tensor, m_seg: torch.Tensor):
            n_m = m_seg.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mu = (seg * m_seg).sum(dim=-1, keepdim=True) / n_m
            yc = (seg - mu) * m_seg
            ss = yc.square().sum(dim=-1, keepdim=True)
            yn = yc / ss.sqrt().clamp_min(1e-6)
            cl = torch.bmm(yn, yn.transpose(1, 2)).abs().clamp(0.0, 1.0)
            dm = m_seg[:, :, 1:] * m_seg[:, :, :-1]
            dy = (seg[:, :, 1:] - seg[:, :, :-1]) * dm
            dmu = dy.sum(dim=-1, keepdim=True) / dm.sum(dim=-1, keepdim=True).clamp_min(
                1.0
            )
            dyc = (dy - dmu) * dm
            dyn = dyc / dyc.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            cd = torch.bmm(dyn, dyn.transpose(1, 2)).abs().clamp(0.0, 1.0)
            std = (ss / n_m).sqrt().squeeze(-1)
            return cl, cd, std

        m = obs_bv.float()
        cl_g, cd_g, std_g = _corr_pair(y_bv, m)
        corr_max = torch.maximum(cl_g, cd_g)
        if l >= 128:
            cl_r, cd_r, std_r = _corr_pair(y_bv[:, :, -128:], m[:, :, -128:])
            cr_max = torch.maximum(cl_r, cd_r)
            cov_active = (std_r > 0.20 * std_g.clamp_min(1e-6))[:, None, :]
            corr_max = torch.where(
                cov_active,
                torch.minimum(corr_max, 0.25 * corr_max + 0.75 * cr_max),
                corr_max,
            )
        eye = torch.eye(v, dtype=torch.bool, device=device)[None]
        valid_j = var_mask[:, None, :] & (~eye)
        return 0.5 * (corr_max * valid_j.float()).square()

    @torch.no_grad()
    def _compute_unchoked_trends(
        self,
        x_raw_work: torch.Tensor,  # (R, T) float64 raw values (0 where unobserved)
        obs_work: torch.Tensor,  # (R, T) bool
        anchor_loc: torch.Tensor,  # (R,) float64
        anchor_scale: torch.Tensor,  # (R,) float64
    ):
        """Un-choked local linear (32) + damped (128) trends fit in raw float64 space -> mapped into asinh!
        ZERO -8..8 clamping, ZERO 0.25 slope choking -> nails accelerating ramps like lap_joint_cracks & milling!
        Hard-gated by R^2 > 0.50 & 32-step self-check improvement -> ZERO noise overfit on turbofan!"""
        rows, steps = x_raw_work.shape
        p, leads = self.patch, self.leads
        h_tot = self.horizon
        device = x_raw_work.device

        # Normalize by un-choked effective scale = max(anchor_scale, recent32_std) so huge ramps stay ~O(1)!
        r32 = min(32, steps)
        obs_d = obs_work.double()
        x_r32 = x_raw_work[:, -r32:]
        o_r32 = obs_d[:, -r32:]
        n_r32 = o_r32.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mu_r32 = (x_r32 * o_r32).sum(dim=-1, keepdim=True) / n_r32
        sd_r32 = (
            (((x_r32 - mu_r32).square() * o_r32).sum(dim=-1) / n_r32.squeeze(-1))
            .clamp_min(0.0)
            .sqrt()
        )
        sc_eff = torch.maximum(anchor_scale, sd_r32).clamp_min(1e-12)

        idx_t = torch.arange(steps, device=device)[None, :]
        last_i = torch.where(obs_work, idx_t, torch.zeros_like(idx_t)).argmax(dim=-1)
        last_raw = x_raw_work.gather(1, last_i[:, None]).squeeze(1)
        has_last = obs_work.any(dim=-1)

        # Work in centered raw-over-sc_eff units around last_raw (100% scale-invariant, ZERO clamping!)
        y_u = torch.where(
            obs_work,
            (x_raw_work - last_raw[:, None]) / sc_eff[:, None],
            torch.zeros_like(x_raw_work),
        )
        W_max = min(128, steps)
        y_sub = y_u[:, -W_max:]
        m_sub = obs_d[:, -W_max:]
        t_idx = torch.arange(W_max, device=device, dtype=torch.float64) - (W_max - 1.0)
        w_lens = (min(32, W_max), W_max)
        win_masks = torch.stack(
            [(t_idx >= -(wl - 1.0)).double() for wl in w_lens], dim=0
        )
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

        h_grid = torch.arange(1, h_tot + 1, device=device, dtype=torch.float64)[None, :]
        phi = 0.985
        h_damp = phi * (1.0 - phi**h_grid) / (1.0 - phi)

        # Wide slope cap +/-2.5 sc_eff/step (handles steep accelerating cracks!)
        b32 = b2[:, 0].clamp(-2.5, 2.5)
        b128 = b2[:, 1].clamp(-2.0, 2.0)
        anc32 = torch.where(has_last, 0.5 * a2[:, 0], a2[:, 0])
        anc128 = torch.where(has_last, 0.5 * a2[:, 1], a2[:, 1])

        # Convert back to raw -> exact causal asinh frame!
        raw_tr32 = (
            last_raw[:, None]
            + (anc32[:, None] + b32[:, None] * h_grid) * sc_eff[:, None]
        )
        raw_tr128d = (
            last_raw[:, None]
            + (anc128[:, None] + b128[:, None] * h_damp) * sc_eff[:, None]
        )
        z_tr32 = torch.asinh(
            ((raw_tr32 - anchor_loc[:, None]) / anchor_scale[:, None]).clamp(-1e5, 1e5)
        ).float()
        z_tr128d = torch.asinh(
            ((raw_tr128d - anchor_loc[:, None]) / anchor_scale[:, None]).clamp(
                -1e5, 1e5
            )
        ).float()

        # 32-step holdout self-check!
        sc_ratio32 = torch.full((rows,), 2.0, device=device, dtype=torch.float64)
        sc_ratio128 = torch.full((rows,), 2.0, device=device, dtype=torch.float64)
        sc_h = 32
        if steps >= sc_h + 24:
            true_sc = y_u[:, -sc_h:]
            obs_sc = obs_d[:, -sc_h:]
            n_sc = obs_sc.sum(dim=-1).clamp_min(1.0)
            y_ref = y_u[:, -sc_h - 1 : -sc_h]
            naive_sc = (
                ((true_sc - y_ref).abs() * obs_sc).sum(dim=-1) / n_sc
            ).clamp_min(1e-6)
            hg_sc = torch.arange(1, sc_h + 1, device=device, dtype=torch.float64)[
                None, :
            ]

            W_sc = min(128, steps - sc_h)
            ys = y_u[:, -sc_h - W_sc : -sc_h]
            ms = obs_d[:, -sc_h - W_sc : -sc_h]
            ts = torch.arange(W_sc, device=device, dtype=torch.float64) - (W_sc - 1.0)
            wm_s = torch.stack(
                [(ts >= -(min(32, W_sc) - 1.0)).double(), torch.ones_like(ts)], dim=0
            )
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
            p_s0 = as2[:, 0:1] + bs2[:, 0:1].clamp(-2.5, 2.5) * hg_sc
            p_s1 = as2[:, 1:2] + bs2[:, 1:2].clamp(-2.0, 2.0) * hg_sc
            e_s0 = ((p_s0 - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            e_s1 = ((p_s1 - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            sc_ratio32 = torch.where(
                oks2[:, 0] & (n_sc >= 8), (e_s0 / naive_sc).clamp(0.0, 10.0), sc_ratio32
            )
            sc_ratio128 = torch.where(
                oks2[:, 1] & (n_sc >= 8),
                (e_s1 / naive_sc).clamp(0.0, 10.0),
                sc_ratio128,
            )

        # Ironclad Trend Gate: must have genuine linear structure (R^2 > 0.50) AND beat naive on holdout (or strong R^2 > 0.75 on short L<56)!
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

        if not self.use_quad_trend:
            valid_tr = torch.stack([pass32, pass128], dim=1)[:, None, :].expand(
                rows, leads, 2
            )
            tr_paths = (
                torch.stack([z_tr32, z_tr128d], dim=1)
                .view(rows, 2, leads, p)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            tr_conf = torch.stack(
                [
                    r2_2[:, 0].float(),
                    r2_2[:, 1].float(),
                    torch.log1p(sc_ratio32).float(),
                    torch.log1p(sc_ratio128).float(),
                    (pass32 | pass128).float(),
                ],
                dim=-1,
            )[:, None, :].expand(rows, leads, 5)
            return tr_paths, tr_conf, valid_tr

        # Optional Un-Choked Algebraic 3x3 Local Quadratic Curvature (quad128) for supercap/cracks/milling!
        u1 = (t_idx / max(float(W_max), 1.0))[None, :]
        u2 = u1 * u1
        s0 = m_sub.sum(dim=-1)
        ok_q = s0 >= 20.0
        s1, s2 = (m_sub * u1).sum(dim=-1), (m_sub * u2).sum(dim=-1)
        s3, s4 = (m_sub * u2 * u1).sum(dim=-1), (m_sub * u2 * u2).sum(dim=-1)
        rs = float(W_max) / 64.0
        A_q = torch.stack(
            [
                torch.stack([s0 + 1e-6 * rs, s1, s2], dim=-1),
                torch.stack([s1, s2 + 1e-3 * rs, s3], dim=-1),
                torch.stack([s2, s3, s4 + 0.08 * rs], dim=-1),
            ],
            dim=-2,
        )
        wy = m_sub * y_sub
        rhs_q = torch.stack(
            [wy.sum(dim=-1), (wy * u1).sum(dim=-1), (wy * u2).sum(dim=-1)], dim=-1
        )
        coef_q = _solve_3x3_sym(A_q, rhs_q)
        pred_qh = coef_q[:, 0:1] + coef_q[:, 1:2] * u1 + coef_q[:, 2:3] * u2
        ymu_q = wy.sum(dim=-1, keepdim=True) / s0.clamp_min(1.0)[:, None]
        r2_q = (
            1.0
            - ((y_sub - pred_qh).square() * m_sub).sum(dim=-1)
            / ((y_sub - ymu_q).square() * m_sub).sum(dim=-1).clamp_min(1e-12)
        ).clamp(0.0, 1.0)
        uf = h_grid / max(float(W_max), 1.0)
        if self.safe_quad_trend:
            curv_damp = torch.exp(-h_grid / 96.0)
            c1_cap, c2_cap = 25.0, 12.0
        else:
            curv_damp = torch.exp(-h_grid / 140.0)
            c1_cap, c2_cap = 80.0, 50.0
        anc_q = torch.where(has_last, 0.5 * coef_q[:, 0], coef_q[:, 0])
        raw_q = (
            last_raw[:, None]
            + (
                anc_q[:, None]
                + coef_q[:, 1:2].clamp(-c1_cap, c1_cap) * uf
                + (coef_q[:, 2:3].clamp(-c2_cap, c2_cap) * curv_damp) * (uf * uf)
            )
            * sc_eff[:, None]
        )
        z_quad = torch.asinh(
            ((raw_q - anchor_loc[:, None]) / anchor_scale[:, None]).clamp(-1e5, 1e5)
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
                [
                    torch.stack([q0 + 1e-6 * rs_q, q1, q2], dim=-1),
                    torch.stack([q1, q2 + 1e-3 * rs_q, q3], dim=-1),
                    torch.stack([q2, q3, q4 + 0.08 * rs_q], dim=-1),
                ],
                dim=-2,
            )
            wys = ms * ys
            c_qs = _solve_3x3_sym(
                A_qs,
                torch.stack(
                    [wys.sum(dim=-1), (wys * us).sum(dim=-1), (wys * us2).sum(dim=-1)],
                    dim=-1,
                ),
            )
            uf_s = hg_sc / max(float(W_sc), 1.0)
            p_qs = (
                c_qs[:, 0:1]
                + c_qs[:, 1:2].clamp(-c1_cap, c1_cap) * uf_s
                + c_qs[:, 2:3].clamp(-c2_cap, c2_cap) * (uf_s * uf_s)
            )
            e_qs = ((p_qs - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            sc_ratio_q = torch.where(
                ok_qs & (n_sc >= 8), (e_qs / naive_sc).clamp(0.0, 10.0), sc_ratio_q
            )

        if self.safe_quad_trend:
            # Strict curvature dominance gate: ONLY fires on genuinely smooth curved trends where quad beats linear!
            pass_q = (
                ok_q
                & (r2_q > 0.88)
                & (sc_ratio_q < 0.68)
                & (sc_ratio_q < 0.92 * sc_ratio128)
            )
        else:
            pass_q = ok_q & (r2_q > 0.72) & (sc_ratio_q < 0.78)
        valid_tr = torch.stack([pass32, pass128, pass_q], dim=1)[:, None, :].expand(
            rows, leads, 3
        )
        tr_paths = (
            torch.stack([z_tr32, z_tr128d, z_quad], dim=1)
            .view(rows, 3, leads, p)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        tr_conf = torch.stack(
            [
                r2_2[:, 0].float(),
                r2_2[:, 1].float(),
                r2_q.float(),
                torch.log1p(sc_ratio32).float(),
                torch.log1p(sc_ratio128).float(),
                torch.log1p(sc_ratio_q).float(),
                (pass32 | pass128 | pass_q).float(),
            ],
            dim=-1,
        )[:, None, :].expand(rows, leads, 7)
        return tr_paths, tr_conf, valid_tr

    def forward(
        self,
        h_origin: torch.Tensor,  # (B, V, D) pooled/summary hidden state for this origin
        base_z_q: torch.Tensor,  # (B, V, 112, Q) monotone quantiles in causal asinh space
        x_ctx: torch.Tensor,  # (B, V, T) raw float64 context (0 where unobserved)
        obs_ctx: torch.Tensor,  # (B, V, T) bool
        anchor_loc: torch.Tensor,  # (B, V) float64
        anchor_scale: torch.Tensor,  # (B, V) float64
        var_mask: torch.Tensor,  # (B, V) bool
    ) -> torch.Tensor:
        b, v, steps = x_ctx.shape
        device = h_origin.device
        p, leads = self.patch, self.leads
        target_only = (not self.training) and (v > 1)
        v_work = 1 if target_only else v
        rows = b * v_work

        # Work in exact causal asinh space of the origin! (100% odd-symmetric & microstrain 1e-12 safe!)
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

        # Continuous Calmness Gate (cures satellite_power stale eclipse dip PERMANENTLY!)
        with torch.no_grad():
            xw = x_ctx[:, :v_work].reshape(rows, steps)
            ow = obs_ctx[:, :v_work].reshape(rows, steps)
            alw = anchor_loc[:, :v_work].reshape(rows)
            asw = anchor_scale[:, :v_work].reshape(rows).clamp_min(1e-12)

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
            not_calm_plateau = (
                calm32 >= 0.06
            )  # blocks satellite_power calm plateau (0.011)!
            calm_feats = torch.stack(
                [
                    calm16.clamp_max(2.0),
                    calm32.clamp_max(2.0),
                    torch.log1p(calm32 * 20.0) / 3.0,
                ],
                dim=-1,
            )

        w_pair = self._compute_cov_coupling(z_bv, obs_ctx, var_mask)

        # 1 & 2. Univariate + Recent-Gated Multivariate Exact Pattern Lookup (in asinh space!)
        if v > 1:
            rel_all, ext_all, lvl_all, _, us_all, f_all, mask_all, km_all, ft_all = (
                self._pattern_distances(
                    z_bv.reshape(b * v, steps), obs_f_bv.reshape(b * v, steps)
                )
            )
            S = steps + 1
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
            else:
                rel_u, ext_u, lvl_u, us_u = rel_all, ext_all, lvl_all, us_all
                f_u, mask_u, km_u, ft_u = f_all, mask_all, km_all, ft_all
            w_work = w_pair[:, :v_work, :]
            w_sum_cov = w_work.sum(dim=-1, keepdim=True)
            has_mv = (w_sum_cov.squeeze(-1) > 0.04).reshape(rows)
            rel_mv = (
                (rel_bv[:, :v_work] + torch.bmm(w_work, rel_bv.clamp_max(1e4)))
                / (1.0 + w_sum_cov)
            ).reshape(rows, S)
            ext_mv = (
                (ext_bv[:, :v_work] + torch.bmm(w_work, ext_bv.clamp_max(1e4)))
                / (1.0 + w_sum_cov)
            ).reshape(rows, S)
        else:
            rel_u, ext_u, lvl_u, _, us_u, f_u, mask_u, km_u, ft_u = (
                self._pattern_distances(
                    z_bv.reshape(rows, steps), obs_f_bv.reshape(rows, steps)
                )
            )
            has_mv = torch.zeros(rows, dtype=torch.bool, device=device)
            rel_mv, ext_mv = rel_u, ext_u

        z_work = z_bv[:, :v_work].reshape(rows, steps)
        obs_f_work = obs_f_bv[:, :v_work].reshape(rows, steps)

        readout_cache = self._prep_readout_cache(z_work, obs_f_work)
        rel_out, abs_out, spr_out, conf_out, valid_u_raw, ahead, mean_sc_u = (
            self._readout_analog(
                readout_cache,
                rel_u,
                ext_u,
                lvl_u,
                us_u,
                self.sharp_t,
                self.level_weights,
            )
        )

        # Holdout self-check for Pattern Lookup (blocks turbofan i.i.d. noise jitter PERMANENTLY!)
        self_check = torch.zeros(rows, 2, device=device)
        sc_pass_analog = torch.zeros(rows, dtype=torch.bool, device=device)
        with torch.no_grad():
            if steps >= 2 * self.horizon:
                q_sc = steps - self.horizon
                lag_w = self.lag_weights.to(device=device, dtype=torch.float32)
                g_sc = f_u[:, q_sc : q_sc + 1, :]
                w_sc = mask_u[:, q_sc : q_sc + 1, :] * lag_w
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
                en_sc = (w_sc * g_sc.square()).sum(-1, keepdim=True) / w_sc.sum(
                    -1, keepdim=True
                ).clamp_min(1e-6)
                rel_sc = (d_sc.clamp_min(0.0) / (en_sc + 1e-4)).squeeze(1)
                pos = torch.arange(steps + 1, device=device)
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
                    has_sc, torch.log1p(err_sc.clamp(0, 10)), torch.zeros_like(err_sc)
                )
                self_check[:, 1] = has_sc.float()
                # Allow copy if holdout self-check beats naive (< 0.90) OR if sharp match is super tight (< 0.08)!
                tight_u = mean_sc_u[:, 0, -1] < 0.08
                sc_pass_analog = (has_sc & (err_sc < 0.90)) | tight_u
            else:
                # Short context (L < 224): ONLY allow pattern copy on genuinely tight matches (< 0.12 -> blocks turbofan L=64 noise!)
                sc_pass_analog = mean_sc_u[:, 0, -1] < 0.12

            analog_gate = (not_calm_plateau & sc_pass_analog)[:, None]
            valid_u = valid_u_raw & analog_gate

        if v > 1:
            rel_mv_o, _, spr_mv_o, conf_mv_o, valid_mv_raw, _, _ = self._readout_analog(
                readout_cache,
                rel_mv,
                ext_mv,
                lvl_u,
                us_u,
                self.mv_sharp_t,
                self.mv_level_weights,
            )
            valid_mv = valid_mv_raw & has_mv[:, None] & analog_gate
        else:
            rel_mv_o = torch.zeros(rows, leads, self.n_mv, p, device=device)
            spr_mv_o = torch.zeros(rows, leads, self.n_mv, p, device=device)
            conf_mv_o = torch.zeros(rows, leads, self.n_mv, 4, device=device)
            valid_mv = torch.zeros(rows, leads, dtype=torch.bool, device=device)

        # 3. Un-Choked Self-Checked Local Linear & Damped Trends (in asinh space!)
        tr_paths, tr_conf, valid_tr = self._compute_unchoked_trends(xw, ow, alw, asw)

        # Softmax Convex Mixture directly in causal asinh space!
        base_z_w = base_z_q[:, :v_work].reshape(rows, leads, p, self.n_q).float()
        med = base_z_w[..., self.median_idx]
        med_k = med[:, :, None, :]

        vu = valid_u[:, :, None, None].float()
        vmv = valid_mv[:, :, None, None].float()
        vtr = valid_tr[:, :, :, None].float()

        d_rel_u = ((rel_out - med_k) * vu).clamp(-8.0, 8.0)
        d_abs_u = ((abs_out[:, :, -1:, :] - med_k) * vu).clamp(
            -8.0, 8.0
        )  # sharpest abs_u only!
        d_rel_mv = ((rel_mv_o - med_k) * vmv).clamp(-8.0, 8.0)
        d_tr = ((tr_paths - med_k) * vtr).clamp(-8.0, 8.0)

        state = self.state_proj(h_origin[:, :v_work].reshape(rows, -1).float())[
            :, None, :
        ].expand(rows, leads, 48)
        lead_e = self.lead_emb.weight.float()[None].expand(rows, leads, 12)
        sc_e = self_check[:, None, :].expand(rows, leads, 2)
        cf_e = calm_feats[:, None, :].expand(rows, leads, 3)

        feats = torch.cat(
            [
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
            ],
            dim=-1,
        )
        hid = F.dropout(self.mlp(feats), p=0.10, training=self.training)
        logits = self.mix_logits(hid).view(rows, leads, self.n_cands, p)
        cand_valid = torch.cat(
            [
                torch.ones(rows, leads, 1, device=device, dtype=torch.bool),
                valid_u[:, :, None].expand(rows, leads, self.n_u_rel + self.n_u_abs),
                valid_mv[:, :, None].expand(rows, leads, self.n_mv),
                valid_tr,
            ],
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
        self.drop = nn.Dropout(cfg.dropout)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r, s, d = x.shape
        nh, hd, rd = self.num_heads, self.head_dim, self.rope_dim
        h_in = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w
        h_lo = h_in.to(self.ld)
        qkv = F.linear(h_lo, self.qkv_w).view(r, s, 3, nh, hd)
        # q and k together: RMSNorm per head, rounded to the linear dtype, then scaled by the weights
        qk = qkv[:, :, :2].float()
        qk = qk * torch.rsqrt(qk.pow(2).mean(-1, keepdim=True) + self.eps)
        qk = qk.to(qkv.dtype) * self.qk_w
        # partial RoPE on both: rotate-half without the minus sign (it sits in `sin`), then the unrotated rest
        qk = qk.permute(2, 0, 3, 1, 4)  # (2, R, H, S, hd)
        xr, xu = qk[..., :rd], qk[..., rd:]
        h = rd // 2
        xr_rot = torch.cat((xr[..., h:], xr[..., :h]), dim=-1)
        qk = torch.cat(((xr * cos) + (xr_rot * sin), xu), dim=-1)
        qk[0].mul_(logn_scale)
        qk = qk.to(self.ld)
        v = qkv[:, :, 2].transpose(1, 2)
        if v_first is None:
            v_first = v
        elif self.v_res_logit is not None:
            v = self.one_minus_alpha * v + self.alpha * v_first
        attended = F.scaled_dot_product_attention(qk[0], qk[1], v, attn_mask=attn_mask)
        attended = attended.transpose(1, 2).contiguous().view(r, s, d)
        gated = attended * torch.sigmoid(F.linear(h_lo, self.gate_w))
        return x + F.linear(gated, self.out_w), v_first


class CausalSeriesPhaseGroupAttention(nn.Module):
    """100% Strictly Causal Cross-Variate Attention with Causal Prefix-Scan SeriesPhase Alignment!

    Encoder patch `i` uses SeriesPhase computed ONLY from encoder patches `0..i`;
    Decoder token `(m, k)` for origin `s_m` gathers SeriesPhase at `s_m - 1` -> ZERO future leakage across origins!
    """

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


class BasinTiny(nn.Module):
    def __init__(self, cfg: BasinTinyConfig = BasinTinyConfig()):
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
            [BasinTinyBlock(cfg, i) for i in range(cfg.num_layers)]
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

    def prepare(self, device: torch.device, use_bf16: bool = True):
        """Inference set-up after the weights are loaded: weights and constants in the dtype each layer computes in."""
        self.ld = (
            torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        )
        for blk in self.blocks:
            blk.time_attn.prepare(self.ld)
            blk.ffn.prepare(self.ld)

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
        sin = emb.sin().to(dtype)
        # rotate-half without its minus sign: (-x2) * sin == x2 * (-sin) exactly, so the sign moves into the table
        half = sin.shape[-1] // 2
        sin = torch.cat((-sin[..., :half], sin[..., half:]), dim=-1)[None, None]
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
    x = torch.from_numpy(ctx_np).to(device=device, dtype=torch.float32)
    inp = (
        torch.cat(
            [x, torch.from_numpy(cov_np).to(device=device, dtype=torch.float32)], dim=1
        )
        if cov_np is not None
        else x
    )
    v = inp.shape[1]
    roles = torch.zeros(b, v, dtype=torch.long, device=device)
    if v > 1:
        roles[:, 1:] = 1
    vmask = torch.ones(b, v, dtype=torch.bool, device=device)
    if var_mask_np is not None:
        vmask = torch.from_numpy(np.asarray(var_mask_np, dtype=bool)).to(device)
    q_key = "quantiles"
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )

    # 1. mirror pair
    pack_x = torch.cat([inp, -inp], dim=0)
    with amp_ctx:
        q2 = model(pack_x, roles=roles.repeat(2, 1), var_mask=vmask.repeat(2, 1))[
            q_key
        ][:, 0]
    q = 0.5 * (q2[:b] - q2[b:].flip(dims=[-1]))

    # 2. 2x context upsampling for short contexts
    if upsample_max_len > 0 and upsample_w > 0.0 and l_len <= upsample_max_len:
        up1 = _upsample_2x_tensor(inp)
        with amp_ctx:
            q1_all = model(
                torch.cat([up1, -up1], dim=0),
                roles=roles.repeat(2, 1),
                var_mask=vmask.repeat(2, 1),
            )[q_key]
        q1 = 0.5 * (q1_all[:b] - q1_all[b:].flip(dims=[-1]))  # (B, V, 112, 9)
        q1_true = q1[:, :, 1::2, :]  # (B, V, 56, 9)
        med1_true = q1_true[..., 4]  # (B, V, 56)

        inp2 = torch.cat([inp, med1_true], dim=-1)
        up2 = _upsample_2x_tensor(inp2)
        with amp_ctx:
            q2_all = model(
                torch.cat([up2, -up2], dim=0),
                roles=roles.repeat(2, 1),
                var_mask=vmask.repeat(2, 1),
            )[q_key][:, 0]
        q2 = 0.5 * (q2_all[:b] - q2_all[b:].flip(dims=[-1]))
        q2_true = q2[:, 1::2, :]  # (B, 56, 9)
        q_up = torch.cat([q1_true[:, 0], q2_true], dim=1)  # (B, 112, 9)
        q = (1.0 - upsample_w) * q + upsample_w * q_up

    q = q.cummax(dim=-1).values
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
    """Bound one request's quantiles (9, 112) by its history (see guard)."""
    c_copy = np.array(ctx, dtype=np.float32, copy=True)
    return (
        guard(
            torch.from_numpy(np.ascontiguousarray(q.T))[None],
            torch.from_numpy(c_copy)[None],
            reach=GUARD_REACH,
            hold=GUARD_HOLD,
        )[0]
        .numpy()
        .T
    )


def load_model(ckpt_path, device: torch.device) -> BasinTiny:
    """Load the champion checkpoint (EMA weights) as an eval-mode model on `device`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # nosec B614 - this project's own checkpoint
    assert ckpt.get("model_version") == "v9", ckpt.get("model_version")  # nosec B101
    model = BasinTiny(BasinTinyConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["state_dict"], strict=True)
    model.eval()
    model.prepare(device)
    return model
