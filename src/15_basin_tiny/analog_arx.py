"""Fast Vectorized Multivariate Analog Lookup + Direct Multi-Step Ridge AR & ARX Fusion (BasinNext V4).

Key breakthroughs over V2/V3 AnalogAR:
  1. Joint Multivariate Analog Matching: when covariates exist, weights each covariate's historical
     pattern distance by 0.5 * max(|corr(y, c)|, |corr(dy, dc)|)^2 (physics-adaptive, distractor-proof!),
     finding historical moments where BOTH the target AND operating conditions (load, current, RPM, temp)
     matched the current regime!
  2. Direct Multi-Step Ridge ARX (8 target diffs + top-2 correlated covariates -> 32 steps) alongside
     univariate AR(16 -> 32), solved via pure-tensor Gauss-Jordan SPD elimination (_solve_spd_pure, zero MAGMA).
     Passes (R^2_u, R^2_x, R^2_x - R^2_u) to the convex mixer so ARX activates only when covariates truly help!
  3. Training Bypass Dropout (analog_dropout=0.45): during training, randomly bypasses AnalogARX on 45%
     of batch rows so the multivariate Transformer backbone gets full unattenuated gradient and learns
     strong covariate exploitation!
"""

import math

import torch
from analog_ar import LOG_LAYOUT, _solve_spd_pure
from torch import nn
from torch.nn import functional as F


class AnalogARXFusion(nn.Module):
    def __init__(
        self,
        cfg,
        sharpness=(10.0, 100.0, 1000.0),
        mv_sharpness=(20.0, 200.0),
        hidden: int = 192,
        ar_lags: int = 16,
        ar_leads: int = 2,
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
        self.analog_dropout = analog_dropout

        kinds = len(self.sharp)
        mv_kinds = len(self.mv_sharp)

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
        # univ AR:     p + 3 +
        # mv ARX:      p + 4 +
        # self_check:  2
        in_dim = (
            64
            + 16
            + p
            + kinds * (3 * p + 4)
            + mv_kinds * (3 * p + 4)
            + (p + 3)
            + (p + 4)
            + 2
        )
        self.state_proj = nn.Linear(cfg.d_model, 64)
        self.lead_emb = nn.Embedding(self.leads, 16)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        # Candidates: [base, rel_u(3), abs_u(3), rel_mv(2), abs_mv(2), ar_u(1), ar_x(1)] = 13
        self.n_cands = 1 + 2 * kinds + 2 * mv_kinds + 2
        self.mix_logits = nn.Linear(hidden, self.n_cands * p)
        self.narrow_gate = nn.Linear(hidden, p)
        self.reset_gates()

    def reset_gates(self):
        kinds, mv_kinds, p = len(self.sharp), len(self.mv_sharp), self.patch
        nn.init.zeros_(self.mix_logits.weight)
        nn.init.zeros_(self.narrow_gate.weight)
        with torch.no_grad():
            init_b = torch.tensor(
                [4.5]
                + [-1.5] * kinds
                + [-3.0] * kinds
                + [-1.5] * mv_kinds
                + [-3.0] * mv_kinds
                + [-1.5, -1.5]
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
        """Compute standardized log-window pattern distance relative(R, S), extra(R, S), level(R, S), recent(R, S), usable(R, S)."""
        rows, steps = y.shape
        p = self.patch
        device = y.device
        windows, mask, level, recent = self._log_windows(y, obs_f, p)
        f = (windows - level[..., None]) * mask  # (R, S, 160)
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
        relative = (dist.clamp_min(0.0) / floor).squeeze(1)  # (R, S)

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
    def _readout_analog(
        self,
        y: torch.Tensor,
        obs_f: torch.Tensor,
        relative: torch.Tensor,
        extra: torch.Tensor,
        level: torch.Tensor,
        usable: torch.Tensor,
        sharp_t: torch.Tensor,
        level_w: torch.Tensor,
    ):
        rows, steps = y.shape
        S = steps + 1
        p, leads = self.patch, self.leads
        k_cnt = len(sharp_t)
        device = y.device
        pos = torch.arange(S, device=device)
        back = (steps - pos).float()
        level_at = level[:, -1:]

        ahead = F.pad(y, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_obs = F.pad(obs_f, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_p = ahead.view(rows, S, leads, p)
        complete = (ahead_obs.view(rows, S, leads, p).sum(dim=-1) == p).permute(0, 2, 1)
        lead_end = (
            pos[None, :] + (torch.arange(1, leads + 1, device=device) * p)[:, None]
        ) <= steps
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
        """Compute physics-adaptive coupling weight (B, V, V) between every pair of channels (i, j != i).
        Returns w_ij = 0.5 * max(|corr(y_i, y_j)|, |corr(dy_i, dy_j)|)^2, zero on diagonal & invalid channels."""
        b, v, l = y_bv.shape  # noqa: E741
        device = y_bv.device
        if v <= 1:
            return torch.zeros(b, v, v, device=device), torch.zeros(
                b, v, v, device=device
            )
        m = obs_bv.float()
        # Level correlation
        y0 = y_bv * m
        n_m = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mu = y0.sum(dim=-1, keepdim=True) / n_m
        yc = (y_bv - mu) * m
        norm_y = yc.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        yn = yc / norm_y
        corr_lvl = torch.bmm(yn, yn.transpose(1, 2)).abs().clamp(0.0, 1.0)  # (B, V, V)

        # Diff correlation
        dm = (obs_bv[:, :, 1:] & obs_bv[:, :, :-1]).float()
        dy = (y_bv[:, :, 1:] - y_bv[:, :, :-1]) * dm
        dn_m = dm.sum(dim=-1, keepdim=True).clamp_min(1.0)
        dmu = dy.sum(dim=-1, keepdim=True) / dn_m
        dyc = (dy - dmu) * dm
        norm_dy = dyc.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        dyn = dyc / norm_dy
        corr_diff = torch.bmm(dyn, dyn.transpose(1, 2)).abs().clamp(0.0, 1.0)

        # Zero diagonal and invalid covariates
        eye = torch.eye(v, dtype=torch.bool, device=device)[None]
        valid_j = var_mask[:, None, :] & (~eye)
        corr_max = torch.maximum(corr_lvl, corr_diff) * valid_j.float()
        corr_d = corr_diff * valid_j.float()
        w_pair = 0.5 * corr_max.square()
        return w_pair, corr_d

    @torch.no_grad()
    def _compute_ar_and_arx(
        self,
        y_bv: torch.Tensor,
        obs_bv: torch.Tensor,
        corr_d: torch.Tensor,
        target_only: bool,
    ):
        """Compute BOTH univariate Direct Ridge AR(16 -> 32) AND multivariate Direct Ridge ARX
        (8 target lags + top-2 step-change-correlated covariates -> 32) using _solve_spd_pure."""
        b, v, steps = y_bv.shape
        v_work = 1 if target_only else v
        rows = b * v_work
        p, lags, ahead = self.patch, self.ar_lags, self.ar_leads
        h_ar = ahead * p
        device = y_bv.device

        ar_path = torch.zeros(rows, self.leads, p, device=device)
        ar_conf = torch.zeros(rows, self.leads, 3, device=device)
        ar_valid = torch.zeros(rows, self.leads, dtype=torch.bool, device=device)

        arx_path = torch.zeros(rows, self.leads, p, device=device)
        arx_conf = torch.zeros(rows, self.leads, 4, device=device)
        arx_valid = torch.zeros(rows, self.leads, dtype=torch.bool, device=device)

        if steps < lags + h_ar + 16:
            return ar_path, ar_conf, ar_valid, arx_path, arx_conf, arx_valid

        y_work = y_bv[:, :v_work].reshape(rows, steps)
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
        reg = (5e-2 * diag_mean)[:, None, None] * eye + 1e-6 * torch.eye(
            lags + 1, dtype=torch.float64, device=device
        )[None]
        W = _solve_spd_pure(XtX + reg, XtY).clamp(-50.0, 50.0)

        pred_1 = (X * W[:, :, 0:1].transpose(1, 2)).sum(dim=-1)
        ss_tot = Y[:, :, 0].square().sum(dim=-1).clamp_min(1e-12)
        ss_res = ((Y[:, :, 0] - pred_1) * m_obs.double()).square().sum(dim=-1)
        r2_u = (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)

        x_now = torch.cat(
            [
                d[:, -lags:].flip(-1),
                torch.ones(rows, 1, dtype=torch.float64, device=device),
            ],
            dim=-1,
        )
        delta_pred = torch.bmm(x_now[:, None, :], W).squeeze(1)
        lim = 3.0 * yd.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        path_u = (yd[:, -1:] + delta_pred).clamp(-lim, lim).float()

        ok_u = cnt >= 2 * lags
        ar_path[:, :ahead, :] = path_u.view(rows, ahead, p)
        ar_valid[:, :ahead] = ok_u[:, None]
        ar_conf[:, :ahead, :] = torch.stack(
            [r2_u.float(), torch.log1p(cnt.float()) / 8.0, ok_u.float()], dim=-1
        )[:, None, :]

        # --- Multivariate Direct Ridge ARX (when v > 1) ---
        if v > 1:
            k_arx = min(2, v - 1)
            # For each row (bi, vi), select top-k_arx covariates by diff correlation
            cd_work = corr_d[:, :v_work, :]  # (B, v_work, V)
            top_vals, top_idx = torch.topk(
                cd_work, k=k_arx, dim=-1
            )  # (B, v_work, k_arx)
            top_vals_r = top_vals.reshape(rows, k_arx)
            has_cov = (
                top_vals_r[:, 0] > 0.08
            )  # only activate when at least one meaningful covariate exists

            # Gather top-k covariates: (B, v_work, k_arx, steps) -> (rows, k_arx, steps)
            y_exp = y_bv[:, None, :, :].expand(b, v_work, v, steps)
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

            # Features per sample: 8 target diffs + k_arx * (4 cov diffs + 1 cov level) + 1 bias
            tgt_l = 8
            cov_l = 4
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
            X_x = torch.cat(
                [f * m_f for f in feat_list] + [m_f], dim=-1
            )  # (R, n_samp, F)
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
            reg_x = (8e-2 * dm_x)[:, None, None] * eye_x + 1e-6 * torch.eye(
                F_dim, dtype=torch.float64, device=device
            )[None]
            W_x = _solve_spd_pure(XtX_x + reg_x, XtY_x).clamp(-50.0, 50.0)

            pred_1x = (X_x * W_x[:, :, 0:1].transpose(1, 2)).sum(dim=-1)
            ss_res_x = ((Y[:, :, 0] - pred_1x) * m_obs.double()).square().sum(dim=-1)
            r2_x = (1.0 - ss_res_x / ss_tot).clamp(0.0, 1.0)

            x_now_x = torch.cat(
                now_list + [torch.ones(rows, 1, dtype=torch.float64, device=device)],
                dim=-1,
            )
            delta_x = torch.bmm(x_now_x[:, None, :], W_x).squeeze(1)
            path_x = (yd[:, -1:] + delta_x).clamp(-lim, lim).float()

            ok_x = (cnt >= 2 * F_dim) & has_cov
            arx_path[:, :ahead, :] = path_x.view(rows, ahead, p)
            arx_valid[:, :ahead] = ok_x[:, None]
            arx_conf[:, :ahead, :] = torch.stack(
                [
                    r2_x.float(),
                    (r2_x - r2_u).float(),
                    top_vals_r[:, 0].float(),
                    ok_x.float(),
                ],
                dim=-1,
            )[:, None, :]

        return ar_path, ar_conf, ar_valid, arx_path, arx_conf, arx_valid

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

        # Normalize ALL V channels for joint multivariate analog & ARX
        x_all = st["x_padded"].float()  # (B, V, S_len)
        obs_all = st["obs_padded"]  # (B, V, S_len)
        loc_all = st["loc"].float()[..., None]
        scale_all = st["scale_global"].float().clamp_min(1e-6)[..., None]
        y_bv = torch.where(
            obs_all,
            ((x_all - loc_all) / scale_all).clamp(-1e4, 1e4),
            torch.zeros_like(x_all),
        )
        obs_f_bv = obs_all.float()
        steps = y_bv.shape[-1]

        # Physics-adaptive coupling weights between channels
        w_pair, corr_d = self._compute_cov_coupling(
            y_bv, obs_all, var_mask
        )  # (B, V, V)

        # Compute pattern distances for all channels needed
        need_all = v > 1
        if need_all:
            y_dist_in = y_bv.reshape(b * v, steps)
            obs_dist_in = obs_f_bv.reshape(b * v, steps)
            rel_all, ext_all, lvl_all, _, us_all, f_all, mask_all, km_all, ft_all = (
                self._pattern_distances(y_dist_in, obs_dist_in)
            )
            S = steps + 1
            rel_bv = rel_all.view(b, v, S)
            ext_bv = ext_all.view(b, v, S)
            us_bv = us_all.view(b, v, S)

            if target_only:
                rel_u = rel_bv[:, 0]
                ext_u = ext_bv[:, 0]
                lvl_u = lvl_all.view(b, v, S)[:, 0]
                us_u = us_bv[:, 0]
                f_u = f_all.view(b, v, S, -1)[:, 0]
                mask_u = mask_all.view(b, v, S, -1)[:, 0]
                km_u = km_all.view(b, v, -1, S)[:, 0]
                ft_u = ft_all.view(b, v, -1, S)[:, 0]
            else:
                rel_u, ext_u, lvl_u, us_u = rel_all, ext_all, lvl_all, us_all
                f_u, mask_u, km_u, ft_u = f_all, mask_all, km_all, ft_all

            # Joint multivariate score for each work channel i: weighted average over target + coupled covariates
            w_work = w_pair[:, :v_work, :]  # (B, v_work, V)
            w_sum_cov = w_work.sum(dim=-1, keepdim=True)  # (B, v_work, 1)
            has_mv = (w_sum_cov.squeeze(-1) > 0.03).reshape(rows)  # (rows,)
            cov_rel_sum = torch.bmm(w_work, rel_bv.clamp_max(1e4))  # (B, v_work, S)
            cov_ext_sum = torch.bmm(w_work, ext_bv.clamp_max(1e4))
            rel_mv = ((rel_bv[:, :v_work] + cov_rel_sum) / (1.0 + w_sum_cov)).reshape(
                rows, S
            )
            ext_mv = ((ext_bv[:, :v_work] + cov_ext_sum) / (1.0 + w_sum_cov)).reshape(
                rows, S
            )
        else:
            y_dist_in = y_bv.reshape(rows, steps)
            obs_dist_in = obs_f_bv.reshape(rows, steps)
            rel_u, ext_u, lvl_u, _, us_u, f_u, mask_u, km_u, ft_u = (
                self._pattern_distances(y_dist_in, obs_dist_in)
            )
            has_mv = torch.zeros(rows, dtype=torch.bool, device=device)
            rel_mv, ext_mv = rel_u, ext_u

        y_work = y_bv[:, :v_work].reshape(rows, steps)
        obs_f_work = obs_f_bv[:, :v_work].reshape(rows, steps)

        # 1. Univariate Analog Readout
        rel_out, abs_out, spr_out, conf_out, valid_u, ahead = self._readout_analog(
            y_work,
            obs_f_work,
            rel_u,
            ext_u,
            lvl_u,
            us_u,
            self.sharp_t,
            self.level_weights,
        )

        # Self-check (reliability of univariate analog 112 steps ago)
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

        # 2. Multivariate Joint Analog Readout
        mv_kinds = len(self.mv_sharp)
        if has_mv.any():
            rel_mv_o, abs_mv_o, spr_mv_o, conf_mv_o, valid_mv_raw, _ = (
                self._readout_analog(
                    y_work,
                    obs_f_work,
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

        # 3. Direct Multi-Step Ridge AR + Multivariate ARX
        ar_path, ar_conf, valid_ar, arx_path, arx_conf, valid_arx = (
            self._compute_ar_and_arx(y_bv, obs_all, corr_d, target_only)
        )

        # 4. Convex Softmax Mixture
        h_work = h_fut[:, :v_work]
        q_work = base_q[:, :v_work]
        loc_w = loc_all[:, :v_work].reshape(rows, 1)
        scale_w = scale_all[:, :v_work].reshape(rows, 1)

        base_norm = (
            (q_work.reshape(rows, leads, p, self.n_q).float() - loc_w[:, None, None, :])
            / scale_w[:, None, None, :]
        ).clamp(-1e4, 1e4)
        med = base_norm[..., self.median_idx]
        med_k = med[:, :, None, :]

        vu = valid_u[:, :, None, None].float()
        vmv = valid_mv[:, :, None, None].float()
        var_f = valid_ar[:, :, None].float()
        varx_f = valid_arx[:, :, None].float()

        d_rel_u = ((rel_out - med_k) * vu).clamp(-20.0, 20.0)
        d_abs_u = ((abs_out - med_k) * vu).clamp(-20.0, 20.0)
        d_rel_mv = ((rel_mv_o - med_k) * vmv).clamp(-20.0, 20.0)
        d_abs_mv = ((abs_mv_o - med_k) * vmv).clamp(-20.0, 20.0)
        d_ar = ((ar_path - med) * var_f).clamp(-20.0, 20.0)
        d_arx = ((arx_path - med) * varx_f).clamp(-20.0, 20.0)

        state = self.state_proj(h_work.reshape(rows, leads, d).float())
        lead_e = self.lead_emb.weight.float()[None].expand(rows, leads, 16)
        sc_e = self_check[:, None, :].expand(rows, leads, 2)

        feats = torch.cat(
            [
                state,
                lead_e,
                med.clamp(-20.0, 20.0),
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
                sc_e,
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
                valid_ar[:, :, None],
                valid_arx[:, :, None],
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
        move = (
            (w_mix[:, :, o1:o2, :] * d_rel_u).sum(dim=2)
            + (w_mix[:, :, o2:o3, :] * d_abs_u).sum(dim=2)
            + (w_mix[:, :, o3:o4, :] * d_rel_mv).sum(dim=2)
            + (w_mix[:, :, o4:o5, :] * d_abs_mv).sum(dim=2)
            + w_mix[:, :, o5, :] * d_ar
            + w_mix[:, :, o5 + 1, :] * d_arx
        )

        # Training bypass dropout: randomly drop AnalogARX on 45% of batch items so backbone learns covariates fully!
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

        any_an = (valid_u | valid_mv).float()[:, :, None]
        g_nar = torch.sigmoid(self.narrow_gate(hid)).view(rows, leads, p)
        narrow = (any_an * g_nar * nar_keep)[..., None] * 0.85
        fused_norm = base_norm + move[..., None] - narrow * (base_norm - med[..., None])
        fused_raw = (
            fused_norm * scale_w[:, None, None, :] + loc_w[:, None, None, :]
        ).reshape(b, v_work, leads * p, self.n_q)

        if target_only:
            out = base_q.clone()
            out[:, :1] = fused_raw.to(base_q.dtype)
            return out
        return fused_raw.to(base_q.dtype)
