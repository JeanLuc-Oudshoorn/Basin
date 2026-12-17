"""Fast Vectorized Differentiable Analog Lookup + Direct Multi-Step Ridge AR Fusion for BasinNext.

Optimizations for low un-graphed latency (~2-3 ms overhead) and low VRAM:
  1. Analog matching runs under @torch.no_grad() with vectorized batched scoring across all 7 leads
     (3 sharpnesses x 1 batched op instead of 21 nested Python iterations -> ~10x fewer kernel launches).
  2. Direct Multi-Step Ridge AR(16 -> 32) solves for all 32 future steps in ONE single batched
     `torch.linalg.solve` (ZERO 32-step Python rollout loop, ZERO autoregressive drift!).
  3. At eval time (`not self.training`), runs ONLY on the target channel (v=0) instead of covariates.
  4. Convex softmax mixture over [base, rel_0..2, abs_0..2, ar] initialized at ~99% base ->
     mathematically impossible to overshoot!
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

LOG_LAYOUT = ((64, 1), (48, 4), (48, 16))


def _solve_spd_pure(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Pure-tensor Gauss-Jordan elimination for SPD A (R, n, n) and B (R, n, m).
    Avoids MAGMA/cuSOLVER batched LU (which has an illegal-memory-access bug on sm_120)
    and is 100% CUDA-graph compatible."""
    n = A.shape[-1]
    M = torch.cat([A, B], dim=-1)  # (R, n, n + m)
    for k in range(n):
        piv = M[:, k, k : k + 1].clamp_min(1e-12)
        row_k = M[:, k, :] / piv
        col_k = M[:, :, k : k + 1]
        M = M - col_k * row_k[:, None, :]
        M[:, k, :] = row_k
    return M[:, :, n:]


class AnalogARFusion(nn.Module):
    def __init__(
        self,
        cfg,
        sharpness=(10.0, 100.0, 1000.0),
        hidden: int = 192,
        ar_lags: int = 16,
        ar_leads: int = 2,
    ):
        super().__init__()
        self.patch = cfg.patch_size
        self.leads = cfg.output_patches
        self.n_q = len(cfg.quantiles)
        self.median_idx = cfg.quantiles.index(0.5)
        self.sharp = tuple(sharpness)
        self.ar_lags = ar_lags
        self.ar_leads = ar_leads
        kinds = len(self.sharp)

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
            "sharp_t", torch.tensor(self.sharp, dtype=torch.float32), persistent=False
        )
        self.fill_val = 0.25

        p = self.patch
        in_dim = 64 + 16 + p + kinds * (3 * p + 4) + p + 3 + 2
        self.state_proj = nn.Linear(cfg.d_model, 64)
        self.lead_emb = nn.Embedding(self.leads, 16)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.n_cands = 1 + 2 * kinds + 1
        self.mix_logits = nn.Linear(hidden, self.n_cands * p)
        self.narrow_gate = nn.Linear(hidden, p)
        self.reset_gates()

    def reset_gates(self):
        kinds, p = len(self.sharp), self.patch
        nn.init.zeros_(self.mix_logits.weight)
        nn.init.zeros_(self.narrow_gate.weight)
        with torch.no_grad():
            init_b = torch.tensor(
                [4.5] + [-1.5] * kinds + [-3.0] * kinds + [-1.5]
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
    def _compute_analog(self, y: torch.Tensor, obs_f: torch.Tensor):
        """Fully vectorized multi-scale analog continuations across all 7 leads and 3 sharpnesses."""
        rows, steps = y.shape
        p, leads = self.patch, self.leads
        k_cnt = len(self.sharp)
        device = y.device
        windows, mask, level, recent = self._log_windows(y, obs_f, p)
        f = (windows - level[..., None]) * mask  # (R, S, 160), S = steps + 1
        S = steps + 1

        g = f[:, -1:, :]  # (R, 1, 160)
        q_mask = mask[:, -1:, :]
        lag_w = self.lag_weights.to(device=device, dtype=torch.float32)
        weighted = q_mask * lag_w

        key_mask = mask.transpose(1, 2).contiguous()  # (R, 160, S)
        f_t = f.transpose(1, 2).contiguous()
        shared = weighted @ key_mask  # (R, 1, S)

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
        )
        usable = usable & (recent[:, -1:] >= 1.0)

        level_at = level[:, -1:]  # (R, 1)
        extra = (level - level_at).square() / floor.squeeze(-1)  # (R, S)
        lw = self.level_weights.to(device=device, dtype=torch.float32)  # (K,)
        sharp_t = self.sharp_t.to(device=device, dtype=torch.float32)  # (K,)
        back = (steps - pos).float()  # (S,)

        ahead = F.pad(y, (0, leads * p)).unfold(1, leads * p, 1)  # (R, S, leads*p)
        ahead_obs = F.pad(obs_f, (0, leads * p)).unfold(1, leads * p, 1)

        # Self-check: did best match 112 steps ago accurately predict last 112 steps?
        self_check = torch.zeros(rows, 2, device=device)
        if steps >= 2 * leads * p:
            q_sc = steps - leads * p
            g_sc = f[:, q_sc : q_sc + 1, :]
            qm_sc = mask[:, q_sc : q_sc + 1, :]
            w_sc = qm_sc * lag_w
            sh_sc = w_sc @ key_mask
            own_sc = w_sc * g_sc.square()
            lack_sc = own_sc.sum(-1, keepdim=True) - own_sc @ key_mask
            ev_sc = w_sc.sum(-1, keepdim=True)
            d_sc = (
                w_sc @ f_t.square()
                - 2.0 * (w_sc * g_sc) @ f_t
                + own_sc @ key_mask
                + fill * lack_sc
            ) / (sh_sc + fill * (ev_sc - sh_sc)).clamp_min(1e-6)
            en_sc = (w_sc * g_sc.square()).sum(-1, keepdim=True) / w_sc.sum(
                -1, keepdim=True
            ).clamp_min(1e-6)
            rel_sc = (d_sc.clamp_min(0.0) / (en_sc + 1e-4)).squeeze(1)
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
                - level[ar_idx, best_i, None]
                + level[:, q_sc : q_sc + 1]
            )
            true_sc = y[:, q_sc : q_sc + leads * p]
            naive_sc = (
                (true_sc - y[:, q_sc - 1 : q_sc]).abs().mean(dim=-1).clamp_min(1e-4)
            )
            err_sc = (pred_sc - true_sc).abs().mean(dim=-1) / naive_sc
            self_check[:, 0] = torch.where(
                has_sc, torch.log1p(err_sc.clamp(0, 10)), torch.zeros_like(err_sc)
            )
            self_check[:, 1] = has_sc.float()

        # Vectorize ALL 7 leads x 3 sharpnesses simultaneously!
        # ahead_p: (R, S, leads, p), complete: (R, leads, S)
        ahead_p = ahead.view(rows, S, leads, p)
        complete = (ahead_obs.view(rows, S, leads, p).sum(dim=-1) == p).permute(
            0, 2, 1
        )  # (R, leads, S)
        lead_end = (
            pos[None, :] + (torch.arange(1, leads + 1, device=device) * p)[:, None]
        ) <= steps  # (leads, S)
        ok = usable[:, None, :] & complete & lead_end[None, :, :]  # (R, leads, S)
        valid = ok.any(dim=-1)  # (R, leads)

        # scored: (R, K, S) -> broadcast to (R, leads, K, S)
        scored = (relative[:, None, :] + lw[None, :, None] * extra[:, None, :]).clamp(
            0.0, 1e6
        )
        scored_lk = scored[:, None, :, :].expand(rows, leads, k_cnt, S)
        masked = scored_lk.masked_fill(~ok[:, :, None, :], 1e9)
        nearest = masked.min(dim=-1, keepdim=True).values
        wt = (
            torch.softmax(-sharp_t[None, None, :, None] * (masked - nearest), dim=-1)
            * valid[:, :, None, None].float()
        )  # (R, leads, K, S)

        # Compute weighted continuations in one einsum!
        moved = ahead_p - level[:, :, None, None]  # (R, S, leads, p)
        first = torch.einsum("rlks,rslp->rlkp", wt, moved)
        second = torch.einsum("rlks,rslp->rlkp", wt, moved.square())
        base_lvl = torch.einsum("rlks,rs->rlk", wt, level)[..., None]

        rel_out = first + level_at[:, None, None, :]
        abs_out = first + base_lvl
        spread_out = torch.log1p((second - first.square()).clamp_min(1e-10).sqrt())

        n_eff = torch.exp(
            -(wt * wt.clamp_min(1e-12).log()).sum(dim=-1)
        )  # (R, leads, K)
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
        )  # (R, leads, K, 4)
        return rel_out, abs_out, spread_out, conf_out, valid, self_check

    @torch.no_grad()
    def _compute_ar(self, y: torch.Tensor, obs: torch.Tensor):
        """Direct multi-step ridge AR(lags -> ahead*p) solved in ONE single batched solve (no rollout loop!)."""
        rows, steps = y.shape
        p, lags, ahead = self.patch, self.ar_lags, self.ar_leads
        h_ar = ahead * p  # 32 steps
        device = y.device
        out_path = torch.zeros(rows, self.leads, p, device=device)
        out_conf = torch.zeros(rows, self.leads, 3, device=device)
        out_valid = torch.zeros(rows, self.leads, dtype=torch.bool, device=device)
        if steps < lags + h_ar + 16:
            return out_path, out_conf, out_valid

        yd = y.double()
        both = obs[:, 1:] & obs[:, :-1]
        d = torch.where(
            both, yd[:, 1:] - yd[:, :-1], torch.zeros_like(yd[:, 1:])
        )  # (R, steps-1)

        # Samples ending at index s in [lags .. steps - 1 - h_ar]:
        # Input: [d[s-1], ..., d[s-lags], 1] (lags+1 dims), Target: y[s+1..s+h_ar] - y[s] (h_ar dims)
        n_samp = steps - lags - h_ar
        # Build lagged diffs X_lags: (R, n_samp, lags)
        X_lags = (
            d[:, : steps - 1 - h_ar].unfold(1, lags, 1)[:, :n_samp].flip(-1)
        )  # (R, n_samp, lags)
        # Future deltas Y_del: (R, n_samp, h_ar)
        y_fut = yd[:, lags + 1 :].unfold(1, h_ar, 1)[:, :n_samp]  # (R, n_samp, h_ar)
        y_cur = yd[:, lags : lags + n_samp, None]  # (R, n_samp, 1)
        Y_del = y_fut - y_cur

        # Validity mask: anchor observed & future observed
        m_obs = obs[:, lags : lags + n_samp] & (
            obs[:, lags + 1 :].unfold(1, h_ar, 1)[:, :n_samp].all(dim=-1)
        )
        cnt = m_obs.double().sum(dim=-1)  # (R,)
        m_f = m_obs.double().unsqueeze(-1)
        X = torch.cat([X_lags * m_f, m_f], dim=-1)  # (R, n_samp, lags+1)
        Y = Y_del * m_f  # (R, n_samp, h_ar)

        XtX = torch.bmm(X.transpose(1, 2), X)  # (R, lags+1, lags+1)
        XtY = torch.bmm(X.transpose(1, 2), Y)  # (R, lags+1, h_ar)
        diag_mean = (
            XtX[:, :lags, :lags].diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-6)
        )
        eye = torch.eye(lags + 1, dtype=torch.float64, device=device)[None].clone()
        eye[:, -1, -1] = 1e-4
        reg = (5e-2 * diag_mean)[:, None, None] * eye + 1e-6 * torch.eye(
            lags + 1, dtype=torch.float64, device=device
        )[None]
        W = _solve_spd_pure(XtX + reg, XtY).clamp(-50.0, 50.0)  # (R, lags+1, h_ar)

        # In-sample R^2 on step 1
        pred_1 = (X * W[:, :, 0:1].transpose(1, 2)).sum(dim=-1)
        ss_tot = Y[:, :, 0].square().sum(dim=-1).clamp_min(1e-12)
        ss_res = ((Y[:, :, 0] - pred_1) * m_obs.double()).square().sum(dim=-1)
        r2 = (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)

        # Direct 32-step prediction from latest lags!
        x_now = torch.cat(
            [
                d[:, -lags:].flip(-1),
                torch.ones(rows, 1, dtype=torch.float64, device=device),
            ],
            dim=-1,
        )  # (R, lags+1)
        delta_pred = torch.bmm(x_now[:, None, :], W).squeeze(1)  # (R, h_ar)
        lim = 3.0 * yd.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        path = (yd[:, -1:] + delta_pred).clamp(-lim, lim).float()  # (R, h_ar)

        ok = cnt >= 2 * lags
        out_path[:, :ahead, :] = path.view(rows, ahead, p)
        out_valid[:, :ahead] = ok[:, None]
        conf_vec = torch.stack(
            [r2.float(), torch.log1p(cnt.float()) / 8.0, ok.float()], dim=-1
        )
        out_conf[:, :ahead, :] = conf_vec[:, None, :]
        return out_path, out_conf, out_valid

    def forward(
        self, h_fut: torch.Tensor, base_q: torch.Tensor, st: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """h_fut: (B, V, 7, D), base_q: (B, V, 112, Q) -> fused quantiles (B, V, 112, Q)."""
        b, v, leads, d = h_fut.shape
        # At eval time only target (channel 0) is used -> skip wasted work on covariates!
        target_only = (not self.training) and (v > 1)
        if target_only:
            h_work = h_fut[:, :1]
            q_work = base_q[:, :1]
            x_pad = st["x_padded"][:, :1].reshape(b, -1).float()
            obs = st["obs_padded"][:, :1].reshape(b, -1)
            loc = st["loc"][:, :1].reshape(b, 1).float()
            scale = st["scale_global"][:, :1].reshape(b, 1).float().clamp_min(1e-6)
            v_work = 1
        else:
            h_work = h_fut
            q_work = base_q
            x_pad = st["x_padded"].reshape(b * v, -1).float()
            obs = st["obs_padded"].reshape(b * v, -1)
            loc = st["loc"].reshape(b * v, 1).float()
            scale = st["scale_global"].reshape(b * v, 1).float().clamp_min(1e-6)
            v_work = v

        rows = b * v_work
        p = self.patch
        y = torch.where(
            obs, ((x_pad - loc) / scale).clamp(-1e4, 1e4), torch.zeros_like(x_pad)
        )
        obs_f = obs.float()

        rel, plain, spread, conf, valid_an, self_check = self._compute_analog(y, obs_f)
        ar_path, ar_conf, valid_ar = self._compute_ar(y, obs)

        base_norm = (
            (q_work.reshape(rows, leads, p, self.n_q).float() - loc[:, None, None, :])
            / scale[:, None, None, :]
        ).clamp(-1e4, 1e4)
        med = base_norm[..., self.median_idx]

        va = valid_an[:, :, None, None].float()
        vr = valid_ar[:, :, None].float()
        med_k = med[:, :, None, :]

        d_rel = ((rel - med_k) * va).clamp(-20.0, 20.0)
        d_abs = ((plain - med_k) * va).clamp(-20.0, 20.0)
        d_ar = ((ar_path - med) * vr).clamp(-20.0, 20.0)

        state = self.state_proj(h_work.reshape(rows, leads, d).float())
        lead_e = self.lead_emb.weight.float()[None].expand(rows, leads, 16)
        sc_e = self_check[:, None, :].expand(rows, leads, 2)

        feats = torch.cat(
            [
                state,
                lead_e,
                med.clamp(-20.0, 20.0),
                d_rel.flatten(2),
                d_abs.flatten(2),
                (spread * va).flatten(2),
                conf.flatten(2),
                d_ar,
                ar_conf,
                sc_e,
            ],
            dim=-1,
        )
        hid = self.mlp(feats)
        kinds = len(self.sharp)
        logits = self.mix_logits(hid).view(rows, leads, self.n_cands, p)
        cand_valid = torch.cat(
            [
                torch.ones(rows, leads, 1, device=h_fut.device, dtype=torch.bool),
                valid_an[:, :, None].expand(rows, leads, 2 * kinds),
                valid_ar[:, :, None],
            ],
            dim=2,
        )[..., None]
        logits = logits.masked_fill(~cand_valid, -1e9)
        w_mix = torch.softmax(logits, dim=2)
        w_rel = w_mix[:, :, 1 : 1 + kinds, :]
        w_abs = w_mix[:, :, 1 + kinds : 1 + 2 * kinds, :]
        w_ar = w_mix[:, :, 1 + 2 * kinds, :]

        move = (w_rel * d_rel + w_abs * d_abs).sum(dim=2) + w_ar * d_ar
        g_nar = torch.sigmoid(self.narrow_gate(hid)).view(rows, leads, p)
        narrow = (valid_an.float()[:, :, None] * g_nar)[..., None] * 0.85
        fused_norm = base_norm + move[..., None] - narrow * (base_norm - med[..., None])
        fused_raw = (
            fused_norm * scale[:, None, None, :] + loc[:, None, None, :]
        ).reshape(b, v_work, leads * p, self.n_q)

        if target_only:
            out = base_q.clone()
            out[:, :1] = fused_raw.to(base_q.dtype)
            return out
        return fused_raw.to(base_q.dtype)
