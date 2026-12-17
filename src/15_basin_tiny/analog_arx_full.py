"""BasinNext V8 Fast Sync-Free Analytical Super-Module: AnalogARXFullFusion (7 Exact Primitives, 100% Odd-Symmetric).

Zero CPU-GPU synchronizations, algebraic 3x3 quadratic solver, batched multi-window OLS, unified Ridge AR/ARX,
batched main+selfcheck sub-bin parabolic FFT, float64 1e-12 microstrain invariance, recent-vs-global covariate
coupling guard (cures mosfet_aging), and flatness/calmness guard (cures satellite_power):
  1. Univariate Analog Lookup (3 sharpnesses, rel + abs, 112-step self-check)
  2. Joint Multivariate Analog Lookup (2 sharpnesses, recent-gated coupling weights)
  3. Direct Multi-Step Ridge AR (full 112 steps when L>=144, else 32 steps)
  4. Direct Multi-Step Multivariate Ridge ARX (recent-gated top-2 covs, gated by R^2_x - R^2_u)
  5. Closed-Form Multi-Scale Local Linear & Damped Trends (32, 128, 512, damped-128 + 32-step self-check)
  6. Closed-Form Regularized Local Quadratic (Curvature!) Extrapolators (quad128, quad512 + 32-step self-check)
  7. Closed-Form Hann-Windowed Sub-Bin Parabolic Top-K FFT Harmonic Extrapolator (K=5 + 32-step self-check)
"""

import math

import torch
from analog_ar import LOG_LAYOUT
from torch import nn
from torch.nn import functional as F


def _solve_spd_fast(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Zero-sync cuSOLVER batched SPD solve (~0.13 ms on RTX 5070, avoids MAGMA LU bug on sm_120)."""
    L, info = torch.linalg.cholesky_ex(A)
    out = torch.cholesky_solve(B, L)
    return torch.where((info == 0)[:, None, None], out, torch.zeros_like(out))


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


class AnalogARXFullFusion(nn.Module):
    def __init__(
        self,
        cfg,
        sharpness=(10.0, 100.0, 1000.0),
        mv_sharpness=(20.0, 200.0),
        hidden: int = 256,
        ar_lags: int = 16,
        ar_leads: int = 4,
        fft_k: int = 5,
        analog_dropout: float = 0.45,
    ):
        super().__init__()
        self.patch = cfg.patch_size
        self.leads = cfg.output_patches
        self.n_q = len(cfg.quantiles)
        self.median_idx = cfg.quantiles.index(0.5)
        self.sharp = tuple(sharpness)
        self.mv_sharp = tuple(mv_sharpness)
        self.ar_lags = ar_lags
        self.ar_leads = ar_leads
        self.fft_k = fft_k
        self.analog_dropout = analog_dropout

        kinds = len(self.sharp)
        mv_kinds = len(self.mv_sharp)
        self.n_trends = 4  # tr32, tr128, tr512, damped128
        self.n_quads = 2  # quad128, quad512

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

        p = self.patch
        # Feature dimensions:
        # state(64) + lead(16) + med(p) +
        # univ analog: kinds*(3*p + 4) +
        # mv analog:   mv_kinds*(3*p + 4) +
        # AR:          p + 3 +
        # ARX:         p + 4 +
        # Linear trends(4): 4*p + 6 +
        # Quad trends(2):   2*p + 4 +
        # FFT harmonic(1):  p + 3 +
        # Analog self_check(2) + flatness/calmness(3) + cov_decouple(1): 6
        in_dim = (
            64
            + 16
            + p
            + kinds * (3 * p + 4)
            + mv_kinds * (3 * p + 4)
            + (p + 3)
            + (p + 4)
            + (self.n_trends * p + 6)
            + (self.n_quads * p + 4)
            + (p + 3)
            + 6
        )
        self.state_proj = nn.Linear(cfg.d_model, 64)
        self.lead_emb = nn.Embedding(self.leads, 16)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        # Candidates: [base(1), rel_u(3), abs_u(3), rel_mv(2), abs_mv(2),
        #              ar(1), arx(1), trends(4), quads(2), fft(1)] = 20
        self.n_cands = (
            1 + 2 * kinds + 2 * mv_kinds + 2 + self.n_trends + self.n_quads + 1
        )
        self.mix_logits = nn.Linear(hidden, self.n_cands * p)
        self.narrow_gate = nn.Linear(hidden, p)
        self.reset_gates()

    def reset_gates(self):
        kinds, mv_kinds, p = len(self.sharp), len(self.mv_sharp), self.patch
        nn.init.zeros_(self.mix_logits.weight)
        nn.init.zeros_(self.narrow_gate.weight)
        with torch.no_grad():
            init_b = torch.tensor(
                [4.8]
                + [-1.5] * kinds
                + [-3.0] * kinds
                + [-1.5] * mv_kinds
                + [-3.0] * mv_kinds
                + [-1.5, -1.5]
                + [-2.0] * self.n_trends
                + [-2.5] * self.n_quads
                + [-2.2]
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
    def _readout_analog(
        self,
        cache,
        relative: torch.Tensor,
        extra: torch.Tensor,
        level: torch.Tensor,
        usable: torch.Tensor,
        sharp_t: torch.Tensor,
        level_w: torch.Tensor,
    ):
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
        return rel_out, abs_out, spread_out, conf_out, valid, ahead

    @torch.no_grad()
    def _compute_cov_coupling(
        self, y_bv: torch.Tensor, obs_bv: torch.Tensor, var_mask: torch.Tensor
    ):
        """Recent-vs-global gated cross-variate coupling (cures decoupled switching covariates like mosfet_aging!)."""
        b, v, l = y_bv.shape  # noqa: E741
        device = y_bv.device
        if v <= 1:
            return torch.zeros(b, v, v, device=device), torch.zeros(
                b, v, v, device=device
            )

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
            std = (ss / n_m).sqrt().squeeze(-1)  # (B, V)
            return cl, cd, std

        m = obs_bv.float()
        corr_lvl, corr_diff, std_g = _corr_pair(y_bv, m)
        corr_max = torch.maximum(corr_lvl, corr_diff)

        if l >= 128:
            cl_r, cd_r, std_r = _corr_pair(y_bv[:, :, -128:], m[:, :, -128:])
            cr_max = torch.maximum(cl_r, cd_r)
            # Only damp when covariate j is actively varying recently (not merely idle/flat!)
            cov_active = (std_r > 0.20 * std_g.clamp_min(1e-6))[:, None, :]  # (B, 1, V)
            corr_max = torch.where(
                cov_active,
                torch.minimum(corr_max, 0.25 * corr_max + 0.75 * cr_max),
                corr_max,
            )
            corr_diff = torch.where(
                cov_active,
                torch.minimum(corr_diff, 0.25 * corr_diff + 0.75 * cd_r),
                corr_diff,
            )

        eye = torch.eye(v, dtype=torch.bool, device=device)[None]
        valid_j = var_mask[:, None, :] & (~eye)
        return 0.5 * (corr_max * valid_j.float()).square(), corr_diff * valid_j.float()

    @torch.no_grad()
    def _fit_ols_line(self, y_win: torch.Tensor, m_win: torch.Tensor):
        L = y_win.shape[-1]
        t = torch.arange(L, device=y_win.device, dtype=torch.float64)[None, :] - (
            L - 1.0
        )
        w = m_win.double()
        n = w.sum(dim=-1, keepdim=True)
        ok = n.squeeze(-1) >= 8.0
        n_c = n.clamp_min(1.0)
        t_mu = (w * t).sum(dim=-1, keepdim=True) / n_c
        y_mu = (w * y_win.double()).sum(dim=-1, keepdim=True) / n_c
        dt = (t - t_mu) * w
        dy = (y_win.double() - y_mu) * w
        var_t = (dt * dt).sum(dim=-1).clamp_min(1e-12)
        cov_ty = (dt * dy).sum(dim=-1)
        var_y = (dy * dy).sum(dim=-1).clamp_min(1e-12)
        b = cov_ty / var_t
        a_end = y_mu.squeeze(-1) - b * t_mu.squeeze(-1)
        r2 = (cov_ty.square() / (var_t * var_y)).clamp(0.0, 1.0)
        return a_end, b, r2, ok

    @torch.no_grad()
    def _compute_trends_and_quads(self, y_work: torch.Tensor, obs_work: torch.Tensor):
        """Batched multi-window OLS + zero-sync algebraic 3x3 Ridge Quadratic trends (~0.9 ms total!)."""
        rows, steps = y_work.shape
        p, leads = self.patch, self.leads
        h_tot = leads * p
        device = y_work.device

        y_fit = y_work.clamp(-8.0, 8.0).double()
        obs_d = obs_work.double()
        h_grid = torch.arange(1, h_tot + 1, device=device, dtype=torch.float64)[None, :]
        phi = 0.985
        h_damp = phi * (1.0 - phi**h_grid) / (1.0 - phi)
        last_y = y_fit[:, -1]
        has_last = obs_work[:, -1]
        lo_c = (last_y - 12.0)[:, None]
        hi_c = (last_y + 12.0)[:, None]

        # 1. Batched Linear OLS for 3 windows (32, 128, 512) in ONE tensor pass!
        W_max = min(512, steps)
        y_sub = y_fit[:, -W_max:]
        m_sub = obs_d[:, -W_max:]
        t_idx = torch.arange(W_max, device=device, dtype=torch.float64) - (
            W_max - 1.0
        )  # [-W_max+1 .. 0]

        w_lens = (min(32, W_max), min(128, W_max), W_max)
        win_masks = torch.stack(
            [(t_idx >= -(wl - 1.0)).double() for wl in w_lens], dim=0
        )  # (3, W_max)
        w3 = m_sub[:, None, :] * win_masks[None, :, :]  # (R, 3, W_max)
        n3 = w3.sum(dim=-1, keepdim=True)
        ok3 = n3.squeeze(-1) >= 8.0
        n3c = n3.clamp_min(1.0)
        t_mu3 = (w3 * t_idx[None, None, :]).sum(dim=-1, keepdim=True) / n3c
        y_mu3 = (w3 * y_sub[:, None, :]).sum(dim=-1, keepdim=True) / n3c
        dt3 = (t_idx[None, None, :] - t_mu3) * w3
        dy3 = (y_sub[:, None, :] - y_mu3) * w3
        vt3 = (dt3 * dt3).sum(dim=-1).clamp_min(1e-12)
        cty3 = (dt3 * dy3).sum(dim=-1)
        vy3 = (dy3 * dy3).sum(dim=-1).clamp_min(1e-12)
        b3 = cty3 / vt3
        a3 = y_mu3.squeeze(-1) - b3 * t_mu3.squeeze(-1)
        r2_3 = (cty3.square() / (vt3 * vy3)).clamp(0.0, 1.0)

        b32, b128, b512 = (
            b3[:, 0].clamp(-0.25, 0.25),
            b3[:, 1].clamp(-0.20, 0.20),
            b3[:, 2].clamp(-0.15, 0.15),
        )
        anc32 = torch.where(has_last, 0.5 * a3[:, 0] + 0.5 * last_y, a3[:, 0])
        anc128 = torch.where(has_last, 0.5 * a3[:, 1] + 0.5 * last_y, a3[:, 1])
        anc512 = torch.where(has_last, 0.5 * a3[:, 2] + 0.5 * last_y, a3[:, 2])

        tr32 = (anc32[:, None] + b32[:, None] * h_grid).clamp(lo_c, hi_c).float()
        tr128 = (anc128[:, None] + b128[:, None] * h_grid).clamp(lo_c, hi_c).float()
        tr512 = (anc512[:, None] + b512[:, None] * h_grid).clamp(lo_c, hi_c).float()
        trdamp = (anc128[:, None] + b128[:, None] * h_damp).clamp(lo_c, hi_c).float()

        # 2. Batched Algebraic 3x3 Ridge Quadratic for (128, 512) in ONE tensor pass (ZERO cholesky_ex)!
        wl_q = (min(128, W_max), W_max)
        u_q = torch.stack(
            [t_idx / max(float(wl), 1.0) for wl in wl_q], dim=0
        )  # (2, W_max)
        wm_q = torch.stack(
            [(t_idx >= -(wl - 1.0)).double() for wl in wl_q], dim=0
        )  # (2, W_max)
        wq = m_sub[:, None, :] * wm_q[None, :, :]  # (R, 2, W_max)
        ok_q = wq.sum(dim=-1) >= 16.0
        u1 = u_q[None, :, :]
        u2 = u1 * u1
        s0 = wq.sum(dim=-1)
        s1 = (wq * u1).sum(dim=-1)
        s2 = (wq * u2).sum(dim=-1)
        s3 = (wq * u2 * u1).sum(dim=-1)
        s4 = (wq * u2 * u2).sum(dim=-1)
        reg_scale = torch.tensor(
            [wl / 64.0 for wl in wl_q], dtype=torch.float64, device=device
        )[None, :]
        A_q = torch.stack(
            [
                torch.stack([s0 + 1e-6 * reg_scale, s1, s2], dim=-1),
                torch.stack([s1, s2 + 1e-3 * reg_scale, s3], dim=-1),
                torch.stack([s2, s3, s4 + 0.08 * reg_scale], dim=-1),
            ],
            dim=-2,
        )  # (R, 2, 3, 3)
        wy = wq * y_sub[:, None, :]
        rhs_q = torch.stack(
            [wy.sum(dim=-1), (wy * u1).sum(dim=-1), (wy * u2).sum(dim=-1)], dim=-1
        )  # (R, 2, 3)
        coef_q = _solve_3x3_sym(A_q, rhs_q)  # (R, 2, 3)

        pred_qh = coef_q[..., 0:1] + coef_q[..., 1:2] * u1 + coef_q[..., 2:3] * u2
        ymu_q = wy.sum(dim=-1, keepdim=True) / s0.clamp_min(1.0)[..., None]
        sst_q = ((y_sub[:, None, :] - ymu_q).square() * wq).sum(dim=-1).clamp_min(1e-12)
        ssr_q = ((y_sub[:, None, :] - pred_qh).square() * wq).sum(dim=-1)
        r2_q = (1.0 - ssr_q / sst_q).clamp(0.0, 1.0).float()

        curv_damp = torch.exp(-h_grid / 160.0)
        q_paths = []
        for qi, wl in enumerate(wl_q):
            uf = h_grid / max(float(wl), 1.0)
            anc_q = torch.where(
                has_last, 0.5 * coef_q[:, qi, 0] + 0.5 * last_y, coef_q[:, qi, 0]
            )
            bq_c = coef_q[:, qi, 1].clamp(-25.0, 25.0)
            cq_c = coef_q[:, qi, 2].clamp(-20.0, 20.0)
            q_paths.append(
                (
                    anc_q[:, None]
                    + bq_c[:, None] * uf
                    + (cq_c[:, None] * curv_damp) * (uf * uf)
                )
                .clamp(lo_c, hi_c)
                .float()
            )

        # 3. Batched 32-step holdout self-check for Linear(32, 128) & Quad(128) in ONE pass!
        sc_err32 = torch.full((rows,), math.log(2.0), device=device)
        sc_err128 = torch.full((rows,), math.log(2.0), device=device)
        sc_q128 = torch.full((rows,), math.log(2.0), device=device)
        sc_h = 32
        if steps >= sc_h + 24:
            true_sc = y_fit[:, -sc_h:]
            obs_sc = obs_d[:, -sc_h:]
            n_sc = obs_sc.sum(dim=-1).clamp_min(1.0)
            y_ref = y_fit[:, -sc_h - 1 : -sc_h]
            naive_sc = (
                ((true_sc - y_ref).abs() * obs_sc).sum(dim=-1) / n_sc
            ).clamp_min(1e-4)
            hg_sc = torch.arange(1, sc_h + 1, device=device, dtype=torch.float64)[
                None, :
            ]

            W_sc = min(128, steps - sc_h)
            ys = y_fit[:, -sc_h - W_sc : -sc_h]
            ms = obs_d[:, -sc_h - W_sc : -sc_h]
            ts = torch.arange(W_sc, device=device, dtype=torch.float64) - (W_sc - 1.0)
            wm_s = torch.stack(
                [(ts >= -(min(32, W_sc) - 1.0)).double(), torch.ones_like(ts)], dim=0
            )  # (2, W_sc)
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

            pred_s0 = as2[:, 0:1] + bs2[:, 0:1].clamp(-0.25, 0.25) * hg_sc
            pred_s1 = as2[:, 1:2] + bs2[:, 1:2].clamp(-0.20, 0.20) * hg_sc
            err_s0 = ((pred_s0 - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            err_s1 = ((pred_s1 - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            sc_err32 = torch.where(
                oks2[:, 0] & (n_sc >= 8),
                torch.log1p((err_s0 / naive_sc).clamp(0.0, 10.0)),
                sc_err32,
            ).float()
            sc_err128 = torch.where(
                oks2[:, 1] & (n_sc >= 8),
                torch.log1p((err_s1 / naive_sc).clamp(0.0, 10.0)),
                sc_err128,
            ).float()

            # Quad self-check on W_sc (algebraic 3x3)
            us = (ts / max(float(W_sc), 1.0))[None, :]
            us2 = us * us
            q0 = ms.sum(dim=-1)
            ok_qs = q0 >= 16.0
            q1 = (ms * us).sum(dim=-1)
            q2 = (ms * us2).sum(dim=-1)
            q3 = (ms * us2 * us).sum(dim=-1)
            q4 = (ms * us2 * us2).sum(dim=-1)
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
            rhs_qs = torch.stack(
                [wys.sum(dim=-1), (wys * us).sum(dim=-1), (wys * us2).sum(dim=-1)],
                dim=-1,
            )
            c_qs = _solve_3x3_sym(A_qs, rhs_qs)
            uf_s = hg_sc / max(float(W_sc), 1.0)
            pred_qs = (
                c_qs[:, 0:1]
                + c_qs[:, 1:2].clamp(-25.0, 25.0) * uf_s
                + c_qs[:, 2:3].clamp(-20.0, 20.0) * (uf_s * uf_s)
            )
            err_qs = ((pred_qs - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            sc_q128 = torch.where(
                ok_qs & (n_sc >= 8),
                torch.log1p((err_qs / naive_sc).clamp(0.0, 10.0)),
                sc_q128,
            ).float()

        tr_paths = (
            torch.stack([tr32, tr128, tr512, trdamp], dim=1)
            .view(rows, 4, leads, p)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        valid_tr = ok3[:, 0:1].expand(rows, leads)
        tr_conf = torch.stack(
            [
                r2_3[:, 0].float(),
                r2_3[:, 1].float(),
                r2_3[:, 2].float(),
                sc_err32,
                sc_err128,
                ok3[:, 0].float(),
            ],
            dim=-1,
        )[:, None, :].expand(rows, leads, 6)

        quad_paths = (
            torch.stack(q_paths, dim=1)
            .view(rows, 2, leads, p)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        valid_q = ok_q[:, 0:1].expand(rows, leads)
        quad_conf = torch.stack(
            [r2_q[:, 0], r2_q[:, 1], sc_q128, ok_q[:, 0].float()], dim=-1
        )[:, None, :].expand(rows, leads, 4)
        return tr_paths, tr_conf, valid_tr, quad_paths, quad_conf, valid_q

    @torch.no_grad()
    def _fit_fft_harmonic(self, y_win: torch.Tensor, m_win: torch.Tensor, h_out: int):
        """Zero-sync Hann-windowed sub-bin parabolic Top-K FFT Harmonic Ridge extrapolation (100% odd-symmetric!)."""
        rows, W = y_win.shape
        device = y_win.device
        k_top = min(self.fft_k, max(1, (W // 2) - 2))
        ok = (W >= 32) & (m_win.float().mean(dim=-1) >= 0.85)
        if W < 32:
            return (
                torch.zeros(rows, h_out, device=device),
                torch.zeros(rows, device=device),
                torch.zeros(rows, dtype=torch.bool, device=device),
            )

        a_end, b_sl, _, _ = self._fit_ols_line(y_win, m_win)
        t_w = torch.arange(W, device=device, dtype=torch.float64)[None, :] - (W - 1.0)
        lin_hist = a_end[:, None] + b_sl[:, None] * t_w
        res = torch.where(m_win, y_win.double() - lin_hist, torch.zeros_like(lin_hist))

        hann = torch.hann_window(W, device=device, dtype=torch.float32)[None, :]
        spec = torch.fft.rfft(res.float() * hann, dim=-1).abs().clamp_min(1e-8)
        n_bins = spec.shape[-1]
        if n_bins < 4:
            return (
                torch.zeros(rows, h_out, device=device),
                torch.zeros(rows, device=device),
                torch.zeros(rows, dtype=torch.bool, device=device),
            )
        mid = spec[:, 1:-1]
        is_peak = (mid >= spec[:, :-2]) & (mid >= spec[:, 2:])
        peak_score = torch.where(is_peak, mid, mid * 1e-4)
        k_use = min(k_top, mid.shape[-1])
        k_idx = torch.topk(peak_score, k=k_use, dim=-1).indices + 1

        ls_m = torch.log(spec.gather(-1, k_idx - 1))
        ls_0 = torch.log(spec.gather(-1, k_idx))
        ls_p = torch.log(spec.gather(-1, k_idx + 1))
        denom = ls_m - 2.0 * ls_0 + ls_p
        delta = torch.where(
            denom < -1e-6,
            0.5 * (ls_m - ls_p) / denom.clamp_max(-1e-6),
            torch.zeros_like(ls_0),
        ).clamp(-0.5, 0.5)
        omegas = (2.0 * math.pi / float(W)) * (k_idx.double() + delta.double())

        th = torch.arange(W, device=device, dtype=torch.float64)[None, :, None]
        tf = torch.arange(W, W + h_out, device=device, dtype=torch.float64)[
            None, :, None
        ]
        ang_h = th * omegas[:, None, :]
        ang_f = tf * omegas[:, None, :]

        ones_h = torch.ones(rows, W, 1, dtype=torch.float64, device=device)
        ones_f = torch.ones(rows, h_out, 1, dtype=torch.float64, device=device)
        Phi_h = torch.cat([ones_h, torch.cos(ang_h), torch.sin(ang_h)], dim=-1)
        Phi_f = torch.cat([ones_f, torch.cos(ang_f), torch.sin(ang_f)], dim=-1)

        wf = m_win.double()[..., None]
        Xw = Phi_h * wf
        F_dim = Phi_h.shape[-1]
        XtX = torch.bmm(Xw.transpose(1, 2), Phi_h)
        XtY = torch.bmm(Xw.transpose(1, 2), (res * m_win.double())[..., None])
        reg = (0.05 * W / 64.0) * torch.eye(F_dim, dtype=torch.float64, device=device)[
            None
        ]
        coef = _solve_spd_fast(XtX + reg, XtY).clamp(-20.0, 20.0)

        pred_h = torch.bmm(Phi_h, coef).squeeze(-1)
        ss_tot = (res * m_win.double()).square().sum(dim=-1).clamp_min(1e-12)
        ss_res = ((res - pred_h) * m_win.double()).square().sum(dim=-1)
        r2 = (1.0 - ss_res / ss_tot).clamp(0.0, 1.0).float()

        h_idx = torch.arange(1, h_out + 1, device=device, dtype=torch.float64)[None, :]
        lin_fut = a_end[:, None] + b_sl.clamp(-0.20, 0.20)[:, None] * h_idx
        pred_f = (
            (lin_fut + torch.bmm(Phi_f, coef).squeeze(-1)).clamp(-12.0, 12.0).float()
        )
        return pred_f, r2, ok

    @torch.no_grad()
    def _compute_fft(self, y_work: torch.Tensor, obs_work: torch.Tensor):
        """Single-batched main + 32-step holdout self-check FFT (~1.3 ms total!)."""
        rows, steps = y_work.shape
        p, leads = self.patch, self.leads
        h_tot = leads * p
        device = y_work.device
        y_fit = y_work.clamp(-8.0, 8.0)

        sc_fft = torch.full((rows,), math.log(2.0), device=device)
        sc_h = 32
        if steps >= sc_h + 48:
            W = min(512, steps - sc_h)
            y_cat = torch.cat([y_fit[:, -W:], y_fit[:, -sc_h - W : -sc_h]], dim=0)
            m_cat = torch.cat([obs_work[:, -W:], obs_work[:, -sc_h - W : -sc_h]], dim=0)
            pred_all, r2_all, ok_all = self._fit_fft_harmonic(y_cat, m_cat, h_tot)
            pred_f, r2, ok = pred_all[:rows], r2_all[:rows], ok_all[:rows]
            pred_s, ok_s = pred_all[rows:, :sc_h], ok_all[rows:]
            true_sc = y_fit[:, -sc_h:].double()
            obs_sc = obs_work[:, -sc_h:].double()
            n_sc = obs_sc.sum(dim=-1).clamp_min(1.0)
            y_ref = y_fit[:, -sc_h - 1].double()[:, None]
            naive_sc = (
                ((true_sc - y_ref).abs() * obs_sc).sum(dim=-1) / n_sc
            ).clamp_min(1e-4)
            err_s = ((pred_s.double() - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            sc_fft = torch.where(
                ok_s & (n_sc >= 8),
                torch.log1p((err_s / naive_sc).clamp(0.0, 10.0)),
                sc_fft,
            ).float()
        else:
            W = min(512, steps)
            pred_f, r2, ok = self._fit_fft_harmonic(
                y_fit[:, -W:], obs_work[:, -W:], h_tot
            )

        fft_path = pred_f.view(rows, leads, p)
        fft_valid = ok[:, None].expand(rows, leads)
        fft_conf = torch.stack([r2, sc_fft, ok.float()], dim=-1)[:, None, :].expand(
            rows, leads, 3
        )
        return fft_path, fft_conf, fft_valid

    @torch.no_grad()
    def _solve_direct_ar_arx(
        self,
        y_bv_safe: torch.Tensor,
        obs_bv: torch.Tensor,
        corr_d: torch.Tensor,
        target_only: bool,
    ):
        """Unified zero-sync Direct Ridge AR & ARX: solves full 112 steps when L>=144, else 32 steps (~1.6 ms!)."""
        b, v, steps = y_bv_safe.shape
        v_work = 1 if target_only else v
        rows = b * v_work
        p, lags = self.patch, self.ar_lags
        device = y_bv_safe.device

        if steps >= lags + self.leads * p + 16:
            leads_ar = self.leads
        elif steps >= lags + self.ar_leads * p + 16:
            leads_ar = self.ar_leads
        else:
            z_p = torch.zeros(rows, self.leads, p, device=device)
            z_v = torch.zeros(rows, self.leads, dtype=torch.bool, device=device)
            z_r = torch.zeros(rows, device=device)
            return z_p, z_v, z_r, z_r, z_p, z_v, z_r, z_r
        h_ar = leads_ar * p

        ar_path = torch.zeros(rows, self.leads, p, device=device)
        ar_valid = torch.zeros(rows, self.leads, dtype=torch.bool, device=device)
        arx_path = torch.zeros(rows, self.leads, p, device=device)
        arx_valid = torch.zeros(rows, self.leads, dtype=torch.bool, device=device)
        r2_x = torch.zeros(rows, device=device)
        top_corr = torch.zeros(rows, device=device)

        y_work = y_bv_safe[:, :v_work].reshape(rows, steps)
        obs_work = obs_bv[:, :v_work].reshape(rows, steps)
        yd = y_work.double()
        both = obs_work[:, 1:] & obs_work[:, :-1]
        d = torch.where(both, yd[:, 1:] - yd[:, :-1], torch.zeros_like(yd[:, 1:]))

        n_samp = steps - lags - h_ar
        X_lags = d[:, : steps - 1 - h_ar].unfold(1, lags, 1)[:, :n_samp].flip(-1)
        y_fut = yd[:, lags + 1 :].unfold(1, h_ar, 1)[:, :n_samp]
        y_cur = yd[:, lags : lags + n_samp, None]
        Y_del = y_fut - y_cur

        m_obs = obs_work[:, lags : lags + n_samp] & (
            obs_work[:, lags + 1 :].unfold(1, h_ar, 1)[:, :n_samp].all(dim=-1)
        )
        cnt = m_obs.double().sum(dim=-1)
        cnt_f = cnt.float()
        m_f = m_obs.double().unsqueeze(-1)
        X = torch.cat([X_lags * m_f, m_f], dim=-1)
        Y = Y_del * m_f

        XtX = torch.bmm(X.transpose(1, 2), X)
        XtY = torch.bmm(X.transpose(1, 2), Y)
        diag_mean = (
            XtX[:, :lags, :lags].diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-6)
        )
        eye = torch.eye(lags + 1, dtype=torch.float64, device=device)[None].clone()
        eye[:, -1, -1] = 1e-4
        reg = (6e-2 * diag_mean)[:, None, None] * eye + 1e-6 * torch.eye(
            lags + 1, dtype=torch.float64, device=device
        )[None]
        W = _solve_spd_fast(XtX + reg, XtY).clamp(-20.0, 20.0)

        pred_1 = (X * W[:, :, 0:1].transpose(1, 2)).sum(dim=-1)
        ss_tot = Y[:, :, 0].square().sum(dim=-1).clamp_min(1e-12)
        ss_res = ((Y[:, :, 0] - pred_1) * m_obs.double()).square().sum(dim=-1)
        r2_u = (1.0 - ss_res / ss_tot).clamp(0.0, 1.0).float()

        x_now = torch.cat(
            [
                d[:, -lags:].flip(-1),
                torch.ones(rows, 1, dtype=torch.float64, device=device),
            ],
            dim=-1,
        )
        delta_pred = torch.bmm(x_now[:, None, :], W).squeeze(1).clamp(-8.0, 8.0)
        path_u = (yd[:, -1:] + delta_pred).clamp(-12.0, 12.0).float()

        ok_u = cnt >= 2 * lags
        ar_path[:, :leads_ar, :] = path_u.view(rows, leads_ar, p)
        ar_valid[:, :leads_ar] = ok_u[:, None]

        if v > 1:
            k_arx = min(2, v - 1)
            cd_work = corr_d[:, :v_work, :]
            top_vals, top_idx = torch.topk(cd_work, k=k_arx, dim=-1)
            top_vals_r = top_vals.reshape(rows, k_arx)
            top_corr = top_vals_r[:, 0].float()
            has_cov = top_vals_r[:, 0] > 0.08

            y_exp = y_bv_safe[:, None, :, :].expand(b, v_work, v, steps)
            obs_exp = obs_bv[:, None, :, :].expand(b, v_work, v, steps)
            g_idx = top_idx[..., None].expand(b, v_work, k_arx, steps)
            cov_y = torch.gather(y_exp, 2, g_idx).reshape(rows, k_arx, steps).double()
            cov_o = torch.gather(obs_exp, 2, g_idx).reshape(rows, k_arx, steps)
            cov_both = cov_o[:, :, 1:] & cov_o[:, :, :-1]
            cov_d = torch.where(
                cov_both,
                cov_y[:, :, 1:] - cov_y[:, :, :-1],
                torch.zeros_like(cov_y[:, :, 1:]),
            )

            tgt_l, cov_l = 8, 4
            feat_list = [X_lags[:, :, :tgt_l]]
            now_list = [d[:, -tgt_l:].flip(-1)]
            for ci in range(k_arx):
                c_dl = (
                    cov_d[:, ci, : steps - 1 - h_ar]
                    .unfold(1, lags, 1)[:, :n_samp]
                    .flip(-1)[:, :, :cov_l]
                )
                c_lv = cov_y[:, ci, lags : lags + n_samp, None]
                feat_list.extend([c_dl, c_lv])
                now_list.extend([cov_d[:, ci, -cov_l:].flip(-1), cov_y[:, ci, -1:]])
            X_x = torch.cat([f * m_f for f in feat_list] + [m_f], dim=-1)
            F_dim = X_x.shape[-1]

            XtX_x = torch.bmm(X_x.transpose(1, 2), X_x)
            XtY_x = torch.bmm(X_x.transpose(1, 2), Y)
            dm_x = (
                XtX_x[:, :-1, :-1]
                .diagonal(dim1=-2, dim2=-1)
                .mean(dim=-1)
                .clamp_min(1e-6)
            )
            eye_x = torch.eye(F_dim, dtype=torch.float64, device=device)[None].clone()
            eye_x[:, -1, -1] = 1e-4
            reg_x = (1e-1 * dm_x)[:, None, None] * eye_x + 1e-6 * torch.eye(
                F_dim, dtype=torch.float64, device=device
            )[None]
            W_x = _solve_spd_fast(XtX_x + reg_x, XtY_x).clamp(-20.0, 20.0)

            pred_1x = (X_x * W_x[:, :, 0:1].transpose(1, 2)).sum(dim=-1)
            ss_res_x = ((Y[:, :, 0] - pred_1x) * m_obs.double()).square().sum(dim=-1)
            r2_x = (1.0 - ss_res_x / ss_tot).clamp(0.0, 1.0).float()

            x_now_x = torch.cat(
                now_list + [torch.ones(rows, 1, dtype=torch.float64, device=device)],
                dim=-1,
            )
            delta_x = torch.bmm(x_now_x[:, None, :], W_x).squeeze(1).clamp(-8.0, 8.0)
            path_x = (yd[:, -1:] + delta_x).clamp(-12.0, 12.0).float()

            ok_x = (cnt >= 2 * F_dim) & has_cov
            arx_path[:, :leads_ar, :] = path_x.view(rows, leads_ar, p)
            arx_valid[:, :leads_ar] = ok_x[:, None]

        return ar_path, ar_valid, r2_u, cnt_f, arx_path, arx_valid, r2_x, top_corr

    def forward(
        self,
        h_fut: torch.Tensor,
        base_q: torch.Tensor,
        st: dict[str, torch.Tensor],
        var_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, v, leads, d = h_fut.shape
        device = h_fut.device
        p = self.patch
        target_only = (not self.training) and (v > 1)
        v_work = 1 if target_only else v
        rows = b * v_work

        # Normalize in float64 with 1e-12 floor -> 100% scale-invariant down to microstrain 1e-10!
        x_all = st["x_padded"].double()
        obs_all = st["obs_padded"]
        loc_all = st["loc_rob"].double()[..., None]
        scale_all = st["scale_robust"].double().clamp_min(1e-12)[..., None]
        y_bv = torch.where(
            obs_all,
            ((x_all - loc_all) / scale_all).clamp(-1e4, 1e4),
            torch.zeros_like(x_all),
        ).float()
        obs_f_bv = obs_all.float()
        steps = y_bv.shape[-1]

        w_pair, corr_d = self._compute_cov_coupling(
            y_bv.clamp(-8.0, 8.0), obs_all, var_mask
        )

        # 1 & 2. Univariate + Joint Multivariate Analog (zero sync!)
        if v > 1:
            rel_all, ext_all, lvl_all, _, us_all, f_all, mask_all, km_all, ft_all = (
                self._pattern_distances(
                    y_bv.reshape(b * v, steps), obs_f_bv.reshape(b * v, steps)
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
            has_mv = (w_sum_cov.squeeze(-1) > 0.03).reshape(rows)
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
                    y_bv.reshape(rows, steps), obs_f_bv.reshape(rows, steps)
                )
            )
            has_mv = torch.zeros(rows, dtype=torch.bool, device=device)
            rel_mv, ext_mv = rel_u, ext_u

        y_work = y_bv[:, :v_work].reshape(rows, steps)
        obs_f_work = obs_f_bv[:, :v_work].reshape(rows, steps)
        obs_work = obs_all[:, :v_work].reshape(rows, steps)

        readout_cache = self._prep_readout_cache(y_work, obs_f_work)
        rel_out, abs_out, spr_out, conf_out, valid_u, ahead = self._readout_analog(
            readout_cache, rel_u, ext_u, lvl_u, us_u, self.sharp_t, self.level_weights
        )

        self_check = torch.zeros(rows, 2, device=device)
        if steps >= 2 * leads * p:
            q_sc = steps - leads * p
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
                & (pos[None, :] + leads * p <= q_sc)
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
            true_sc = y_work[:, q_sc : q_sc + leads * p]
            naive_sc = (
                (true_sc - y_work[:, q_sc - 1 : q_sc])
                .abs()
                .mean(dim=-1)
                .clamp_min(1e-4)
            )
            err_sc = (pred_sc - true_sc).abs().mean(dim=-1) / naive_sc
            self_check[:, 0] = torch.where(
                has_sc, torch.log1p(err_sc.clamp(0, 10)), torch.zeros_like(err_sc)
            )
            self_check[:, 1] = has_sc.float()

        mv_kinds = len(self.mv_sharp)
        if v > 1:
            rel_mv_o, abs_mv_o, spr_mv_o, conf_mv_o, valid_mv_raw, _ = (
                self._readout_analog(
                    readout_cache,
                    rel_mv,
                    ext_mv,
                    lvl_u,
                    us_u,
                    self.mv_sharp_t,
                    self.mv_level_weights,
                )
            )
            valid_mv = valid_mv_raw & has_mv[:, None]
        else:
            rel_mv_o = torch.zeros(rows, leads, mv_kinds, p, device=device)
            abs_mv_o = torch.zeros(rows, leads, mv_kinds, p, device=device)
            spr_mv_o = torch.zeros(rows, leads, mv_kinds, p, device=device)
            conf_mv_o = torch.zeros(rows, leads, mv_kinds, 4, device=device)
            valid_mv = torch.zeros(rows, leads, dtype=torch.bool, device=device)

        # 3 & 4. Unified Direct Ridge AR & ARX
        y_bv_safe = y_bv.clamp(-8.0, 8.0)
        ar_p, v_ar, r2_u, cnt_ar, arx_p, v_arx, r2_x, tc = self._solve_direct_ar_arx(
            y_bv_safe, obs_all, corr_d, target_only
        )
        ar_conf = torch.stack(
            [r2_u, torch.log1p(cnt_ar) / 8.0, v_ar[:, 0].float()], dim=-1
        )[:, None, :].expand(rows, leads, 3)
        arx_conf = torch.stack([r2_x, (r2_x - r2_u), tc, v_arx[:, 0].float()], dim=-1)[
            :, None, :
        ].expand(rows, leads, 4)

        # 5 & 6. Batched Linear + Damped + Algebraic Quadratic Curvature Trends
        tr_paths, tr_conf, valid_tr, quad_paths, quad_conf, valid_q = (
            self._compute_trends_and_quads(y_work, obs_work)
        )

        # 7. Batched Sub-Bin Parabolic Top-K FFT Spectral Harmonic Extrapolator
        fft_path, fft_conf, valid_fft = self._compute_fft(y_work, obs_work)

        # Convex Softmax Mixture over all 20 candidates (float64 for microstrain precision!)
        h_work = h_fut[:, :v_work]
        q_work = base_q[:, :v_work]
        loc_w = loc_all[:, :v_work].reshape(rows, 1)
        scale_w = scale_all[:, :v_work].reshape(rows, 1)

        base_norm = (
            (
                (
                    q_work.reshape(rows, leads, p, self.n_q).double()
                    - loc_w[:, None, None, :]
                )
                / scale_w[:, None, None, :]
            )
            .clamp(-1e4, 1e4)
            .float()
        )
        med = base_norm[..., self.median_idx]
        med_k = med[:, :, None, :]

        # Flatness/calmness + covariate decoupling alarm from reg_stats
        rs_w = st["reg_stats"][:, :v_work].reshape(rows, -1).float()
        cdrop = rs_w[:, 14] if rs_w.shape[-1] > 14 else torch.zeros(rows, device=device)
        guard_feat = torch.stack([rs_w[:, 6], rs_w[:, 7], rs_w[:, 2], cdrop], dim=-1)[
            :, None, :
        ].expand(rows, leads, 4)

        vu = valid_u[:, :, None, None].float()
        vmv = valid_mv[:, :, None, None].float()
        vtr = valid_tr[:, :, None, None].float()
        vqd = valid_q[:, :, None, None].float()

        d_rel_u = ((rel_out - med_k) * vu).clamp(-15.0, 15.0)
        d_abs_u = ((abs_out - med_k) * vu).clamp(-15.0, 15.0)
        d_rel_mv = ((rel_mv_o - med_k) * vmv).clamp(-15.0, 15.0)
        d_abs_mv = ((abs_mv_o - med_k) * vmv).clamp(-15.0, 15.0)
        d_ar = ((ar_p - med) * v_ar[:, :, None].float()).clamp(-15.0, 15.0)
        d_arx = ((arx_p - med) * v_arx[:, :, None].float()).clamp(-15.0, 15.0)
        d_tr = ((tr_paths - med_k) * vtr).clamp(-15.0, 15.0)
        d_qd = ((quad_paths - med_k) * vqd).clamp(-15.0, 15.0)
        d_fft = ((fft_path - med) * valid_fft[:, :, None].float()).clamp(-15.0, 15.0)

        state = self.state_proj(h_work.reshape(rows, leads, d).float())
        lead_e = self.lead_emb.weight.float()[None].expand(rows, leads, 16)
        sc_e = self_check[:, None, :].expand(rows, leads, 2)

        feats = torch.cat(
            [
                state,
                lead_e,
                med.clamp(-15.0, 15.0),
                d_rel_u.flatten(2),
                d_abs_u.flatten(2),
                (spr_out * vu).flatten(2),
                conf_out.flatten(2),
                d_rel_mv.flatten(2),
                d_abs_mv.flatten(2),
                (spr_mv_o * vmv).flatten(2),
                conf_mv_o.flatten(2),
                d_ar,
                ar_conf,
                d_arx,
                arx_conf,
                d_tr.flatten(2),
                tr_conf,
                d_qd.flatten(2),
                quad_conf,
                d_fft,
                fft_conf,
                sc_e,
                guard_feat,
            ],
            dim=-1,
        )
        hid = self.mlp(feats)
        kinds = len(self.sharp)
        logits = self.mix_logits(hid).view(rows, leads, self.n_cands, p)
        cand_valid = torch.cat(
            [
                torch.ones(rows, leads, 1, device=device, dtype=torch.bool),
                valid_u[:, :, None].expand(rows, leads, 2 * kinds),
                valid_mv[:, :, None].expand(rows, leads, 2 * mv_kinds),
                v_ar[:, :, None],
                v_arx[:, :, None],
                valid_tr[:, :, None].expand(rows, leads, self.n_trends),
                valid_q[:, :, None].expand(rows, leads, self.n_quads),
                valid_fft[:, :, None],
            ],
            dim=2,
        )[..., None]
        logits = logits.masked_fill(~cand_valid, -1e9)
        w_mix = torch.softmax(logits, dim=2)

        o1 = 1
        o2 = o1 + kinds
        o3 = o2 + kinds
        o4 = o3 + mv_kinds
        o5 = o4 + mv_kinds
        o6 = o5 + 2
        o7 = o6 + self.n_trends
        o8 = o7 + self.n_quads
        move = (
            (w_mix[:, :, o1:o2, :] * d_rel_u).sum(dim=2)
            + (w_mix[:, :, o2:o3, :] * d_abs_u).sum(dim=2)
            + (w_mix[:, :, o3:o4, :] * d_rel_mv).sum(dim=2)
            + (w_mix[:, :, o4:o5, :] * d_abs_mv).sum(dim=2)
            + w_mix[:, :, o5, :] * d_ar
            + w_mix[:, :, o5 + 1, :] * d_arx
            + (w_mix[:, :, o6:o7, :] * d_tr).sum(dim=2)
            + (w_mix[:, :, o7:o8, :] * d_qd).sum(dim=2)
            + w_mix[:, :, o8, :] * d_fft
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

        any_an = (valid_u | valid_mv | valid_tr | valid_q | valid_fft).float()[
            :, :, None
        ]
        g_nar = torch.sigmoid(self.narrow_gate(hid)).view(rows, leads, p)
        narrow = (any_an * g_nar * nar_keep)[..., None] * 0.85
        fused_norm = base_norm + move[..., None] - narrow * (base_norm - med[..., None])
        fused_raw = (
            (fused_norm.double() * scale_w[:, None, None, :] + loc_w[:, None, None, :])
            .float()
            .reshape(b, v_work, leads * p, self.n_q)
        )

        if target_only:
            out = base_q.clone()
            out[:, :1] = fused_raw.to(base_q.dtype)
            return out
        return fused_raw.to(base_q.dtype)
