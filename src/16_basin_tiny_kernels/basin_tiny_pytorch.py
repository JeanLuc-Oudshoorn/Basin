"""Basin-Tiny (`bn_v13_v11a_safeq_head`, 29.62M parameters): pure-PyTorch inference.

Self-contained copy of the inference path of src/15_basin_tiny (model_v9 + surgical_copy_trend + infer_v9 +
guardrails). Plain eager PyTorch only: nothing but `torch` and `numpy`, CPU or GPU, any OS.

The rule for every change to this file: the forecasts stay bit-identical to the research code
(see parity.py). Speed comes from doing the same arithmetic with fewer, cheaper operations.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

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

    def prepare(self, ld: torch.dtype):
        """Weights and biases in the dtype the linear layers run in (autocast casts them on every call otherwise)."""
        self.ld = ld
        self.w1, self.b1 = (
            self.fc1.weight.detach().to(ld),
            self.fc1.bias.detach().to(ld),
        )
        self.w2, self.b2 = (
            self.fc2.weight.detach().to(ld),
            self.fc2.bias.detach().to(ld),
        )
        self.ws, self.bs = (
            self.skip.weight.detach().to(ld),
            self.skip.bias.detach().to(ld),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # once for both linear layers that read it; contiguous because F.linear fuses the bias into one addmm only for
        # a contiguous input (otherwise matmul + add, which rounds differently on CPU)
        x = x.to(self.ld).contiguous()
        return F.linear(
            F.silu(F.linear(x, self.w1, self.b1)), self.w2, self.b2
        ) + F.linear(x, self.ws, self.bs)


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
        self._tc: dict = {}  # trend constants per context length
        self._wc: dict = {}  # pattern-lookup constants per context length
        self._tk: dict = {}  # mixing constants per device
        self._kc: dict = {}  # layout-dependent constants
        self.ld = torch.float32

    def prepare(self, ld: torch.dtype):
        """Linear layers in the dtype they run in (autocast casts them on every call otherwise)."""
        self.ld = ld
        for name, lin in (
            ("state", self.state_proj),
            ("m0", self.mlp[0]),
            ("m1", self.mlp[2]),
            ("mix", self.mix_logits),
            ("nar", self.narrow_gate),
        ):
            setattr(self, f"w_{name}", lin.weight.detach().to(ld))
            setattr(self, f"b_{name}", lin.bias.detach().to(ld))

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

    def _wconsts(self, steps: int, device: torch.device) -> SimpleNamespace:
        """Index tensors and constants of the pattern lookup that depend only on the number of context steps."""
        key = (steps, device)
        c = self._wc.get(key)
        if c is not None:
            return c
        s = steps + 1
        p, leads = self.patch, self.leads
        pos = torch.arange(s, device=device)
        spans = [span for _, span in LOG_LAYOUT]
        # row k of the pooled means starts at k * s; every window element reads one of them, or element 0 (which is
        # exactly zero for every span) where the window starts before the first step
        s_idx = pos[:, None]
        parts, start = [], 0
        for k, (count, span) in enumerate(LOG_LAYOUT):
            reach = start + span * (count - 1)
            raw = s_idx + span * torch.arange(count, device=device)[None, :] - reach
            parts.append(torch.where(raw >= 0, k * s + raw, torch.zeros_like(raw)))
            start += count * span
        c = SimpleNamespace(
            s=s,
            zcol={},
            pos=pos,
            first_by_span={span: (pos - span).clamp_min(0) for span in spans},
            first=torch.cat([(pos - span).clamp_min(0) for span in spans]),
            half=torch.tensor(
                [span / 2.0 for span in spans], dtype=torch.float32, device=device
            ).view(1, len(spans), 1),
            gidx=torch.cat(parts, dim=-1).reshape(-1),
            pos_ge_p=(pos[None, :] >= p),
            back=(steps - pos).float(),
            lead_end=(
                pos[None, :] + (torch.arange(1, leads + 1, device=device) * p)[:, None]
            )
            <= steps,
        )
        self._wc[key] = c
        return c

    def _log_windows_unfold(self, y, obs_f, patch: int, c: SimpleNamespace):
        """CPU form of `_log_windows`: padded views and unfolds, one copy at the end (a gather is 9x slower on CPU)."""
        rows, steps = y.shape
        zero = torch.zeros(rows, 1, dtype=torch.float64, device=y.device)
        total = torch.cat((zero, y.double().cumsum(1)), 1)
        number = torch.cat((zero, obs_f.double().cumsum(1)), 1)

        def pooled(span: int):
            first = c.first_by_span[span]
            cnt = number - number[:, first]
            return ((total - total[:, first]) / cnt.clamp_min(1.0)).float(), cnt.float()

        vals, masks, start = [], [], 0
        level = recent = None
        for count, span in LOG_LAYOUT:
            mean, seen = pooled(span)
            if (
                span == patch
            ):  # the pooling over `patch` steps is the one of this resolution
                level, recent = mean, seen
            seen = (seen >= span / 2.0).float()
            reach, size = start + span * (count - 1), span * (count - 1) + 1
            vals.append(
                F.pad(mean, (reach, 0)).unfold(1, size, 1)[:, : steps + 1, ::span]
            )
            masks.append(
                F.pad(seen, (reach, 0)).unfold(1, size, 1)[:, : steps + 1, ::span]
            )
            start += count * span
        return torch.cat(vals, -1), torch.cat(masks, -1), level, recent

    def _log_windows(self, y: torch.Tensor, obs_f: torch.Tensor, patch: int):
        """Log-spaced multi-resolution windows of the history. All three resolutions are pooled at once and the
        (steps+1, 160) window matrix is one gather from the pooled means (same values as the pad/unfold version)."""
        rows, steps = y.shape
        c = self._wconsts(steps, y.device)
        if self.ld == torch.float32:
            return self._log_windows_unfold(y, obs_f, patch, c)
        s = c.s
        n_sp = len(LOG_LAYOUT)
        # running sums and counts (float64), with a leading zero column
        zc = c.zcol.get(rows)
        if zc is None:
            zc = c.zcol[rows] = torch.zeros(
                2, rows, 1, dtype=torch.float64, device=y.device
            )
        tn = torch.cat(
            (zc, torch.stack((y, obs_f)).double().cumsum(dim=-1)), dim=-1
        )  # (2, R, S)
        d = tn[:, :, None, :] - tn.index_select(2, c.first).view(2, rows, n_sp, s)
        cnt = d[1]  # (R, 3, S)
        mean = (d[0] / cnt.clamp_min(1.0)).float()
        cnt_f = cnt.float()
        seen = (cnt_f >= c.half).float()
        both = torch.stack((mean.view(rows, n_sp * s), seen.view(rows, n_sp * s)))
        win = both.index_select(2, c.gidx).view(2, rows, s, -1)
        # the pooling over `patch` steps is the one of the last resolution
        assert LOG_LAYOUT[-1][1] == patch  # nosec B101
        return win[0], win[1], mean[:, -1], cnt_f[:, -1]

    @torch.no_grad()
    def _pattern_distances(self, y: torch.Tensor, obs_f: torch.Tensor):
        rows, steps = y.shape
        p = self.patch
        c = self._wconsts(steps, y.device)
        ld = self.ld
        windows, mask, level, recent = self._log_windows(y, obs_f, p)
        f = (windows - level[..., None]) * mask

        g = f[:, -1:, :]
        weighted = mask[:, -1:, :] * self.lag_weights
        key_mask = mask.transpose(1, 2).contiguous()
        f_t = f.transpose(1, 2).contiguous()
        # the matmuls run in the linear dtype; every operand is cast once (autocast cast each use again)
        w_lo, km_lo = weighted.to(ld), key_mask.to(ld)
        shared = w_lo @ km_lo

        fill = self.fill_val
        g2 = g.square()
        own = weighted * g2
        own_sum = own.sum(-1, keepdim=True)
        own_km = own.to(ld) @ km_lo
        lacking = own_sum - own_km
        everything = weighted.sum(-1, keepdim=True)
        dist = (
            w_lo @ f_t.square().to(ld)
            - (2.0 * (weighted * g)).to(ld) @ f_t.to(ld)
            + own_km
            + fill * lacking
        ) / (shared + fill * (everything - shared)).clamp_min(1e-6)
        energy = own_sum / everything.clamp_min(1e-6)
        floor = energy + 1e-4
        relative = (dist.clamp_min(0.0) / floor).squeeze(1)

        enough = 0.02 * everything.view(rows)
        usable = (
            (shared.squeeze(1) >= enough[:, None])
            & (recent >= 1.0)
            & c.pos_ge_p
            & (recent[:, -1:] >= 1.0)
        )

        level_at = level[:, -1:]
        extra = (level - level_at).square() / floor.squeeze(-1)
        return relative, extra, level, recent, usable, f, mask, key_mask, f_t

    @torch.no_grad()
    def _prep_readout_cache(self, y: torch.Tensor, obs_f: torch.Tensor):
        rows, steps = y.shape
        c = self._wconsts(steps, y.device)
        p, leads = self.patch, self.leads
        ahead = F.pad(y, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_obs = F.pad(obs_f, (0, leads * p)).unfold(1, leads * p, 1)
        ahead_p = ahead.view(rows, c.s, leads, p)
        complete = (ahead_obs.view(rows, c.s, leads, p).sum(dim=-1) == p).permute(
            0, 2, 1
        )
        return ahead, ahead_p, complete, c.lead_end, c.back

    @torch.no_grad()
    def _readout_all(self, cache, scored, level, usable, sharp):
        """Analog read-out for K candidates at once (the three univariate and the two multivariate sharpnesses).

        scored: (R, K, S) match scores per candidate; returns what `_readout_analog` returns, with K candidates."""
        ahead, ahead_p, complete, lead_end, back = cache
        rows, s, leads, p = ahead_p.shape
        k_cnt = scored.shape[1]
        ld = self.ld
        level_at = level[:, -1:]

        ok = usable[:, None, :] & complete & lead_end[None, :, :]
        valid = ok.any(dim=-1)

        scored_lk = scored[:, None, :, :].expand(rows, leads, k_cnt, s)
        masked = scored_lk.masked_fill(~ok[:, :, None, :], 1e9)
        nearest = masked.min(dim=-1, keepdim=True).values
        wt = (
            torch.softmax(-sharp[None, None, :, None] * (masked - nearest), dim=-1)
            * valid[:, :, None, None].float()
        )
        wt_lo = wt.to(ld)  # one cast for the four contractions that read it

        moved = ahead_p - level[:, :, None, None]
        first = torch.einsum("rlks,rslp->rlkp", wt_lo, moved.to(ld))
        second = torch.einsum("rlks,rslp->rlkp", wt_lo, moved.square().to(ld))
        base_lvl = torch.einsum("rlks,rs->rlk", wt_lo, level.to(ld))[..., None]

        rel_out = first + level_at[:, None, None, :]
        abs_out = first + base_lvl
        spread_out = torch.log1p((second - first.square()).clamp_min(1e-10).sqrt())

        n_eff = torch.exp(-(wt * wt.clamp_min(1e-12).log()).sum(dim=-1))
        mean_score = (wt * scored_lk).sum(dim=-1)
        mean_back = torch.einsum("rlks,s->rlk", wt_lo, back.to(ld))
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
        self,
        y_bv: torch.Tensor,
        m: torch.Tensor,  # (B, V, L) float32 observed mask
        var_mask: torch.Tensor,
        valid_j_f: torch.Tensor | None = None,
    ):
        """Recent-vs-global gated cross-variate coupling (blocks decoupled switching covariates)."""
        b, v, l = y_bv.shape  # noqa: E741
        device = y_bv.device
        ld = self.ld
        if v <= 1:
            return torch.zeros(b, v, v, device=device)

        def _corr_pair(seg: torch.Tensor, m_seg: torch.Tensor):
            n_m = m_seg.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mu = (seg * m_seg).sum(dim=-1, keepdim=True) / n_m
            yc = (seg - mu) * m_seg
            ss = yc.square().sum(dim=-1, keepdim=True)
            yn = (yc / ss.sqrt().clamp_min(1e-6)).to(ld)  # one cast for both operands
            cl = torch.bmm(yn, yn.transpose(1, 2)).abs().clamp(0.0, 1.0)
            dm = m_seg[:, :, 1:] * m_seg[:, :, :-1]
            dy = (seg[:, :, 1:] - seg[:, :, :-1]) * dm
            dmu = dy.sum(dim=-1, keepdim=True) / dm.sum(dim=-1, keepdim=True).clamp_min(
                1.0
            )
            dyc = (dy - dmu) * dm
            dyn = (
                dyc / dyc.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            ).to(ld)
            cd = torch.bmm(dyn, dyn.transpose(1, 2)).abs().clamp(0.0, 1.0)
            std = (ss / n_m).sqrt().squeeze(-1)
            return cl, cd, std

        cl_g, cd_g, std_g = _corr_pair(y_bv, m)
        corr_max = torch.maximum(cl_g, cd_g)
        if l >= 128:
            if l == 128:  # the recent window is the whole history: the same numbers
                cl_r, cd_r, std_r = cl_g, cd_g, std_g
            else:
                cl_r, cd_r, std_r = _corr_pair(y_bv[:, :, -128:], m[:, :, -128:])
            cr_max = torch.maximum(cl_r, cd_r)
            cov_active = (std_r > 0.20 * std_g.clamp_min(1e-6))[:, None, :]
            corr_max = torch.where(
                cov_active,
                torch.minimum(corr_max, 0.25 * corr_max + 0.75 * cr_max),
                corr_max,
            )
        if valid_j_f is None:
            eye = torch.eye(v, dtype=torch.bool, device=device)[None]
            valid_j_f = (var_mask[:, None, :] & (~eye)).float()
        return 0.5 * (corr_max * valid_j_f).square()

    def _const(self, key, make):
        """Small constant tensors that depend on the batch layout (rows, leads...), built once per key."""
        v = self._kc.get(key)
        if v is None:
            v = self._kc[key] = make()
        return v

    def _tconsts(self, device: torch.device) -> SimpleNamespace:
        """Small constant tensors of the mixing stage, built once."""
        t = self._tk.get(device)
        if t is not None:
            return t
        t = SimpleNamespace(
            zero64=torch.zeros((), dtype=torch.float64, device=device),
            zero32=torch.zeros((), dtype=torch.float32, device=device),
            level_w5=torch.cat((self.level_weights, self.mv_level_weights)),
            sharp5=torch.cat((self.sharp_t, self.mv_sharp_t)),
            lead_w=self.lead_emb.weight.detach().float(),
        )

        self._tk[device] = t
        return t

    def _trend_consts(self, steps: int, device: torch.device) -> SimpleNamespace:
        """Constants of the trend fits that depend only on the context length (built once, same operations as before)."""
        key = (steps, device)
        c = self._tc.get(key)
        if c is not None:
            return c
        f64 = torch.float64
        w = min(128, steps)
        t_idx = torch.arange(w, device=device, dtype=f64) - (w - 1.0)
        win_masks = torch.stack(
            [(t_idx >= -(wl - 1.0)).double() for wl in (min(32, w), w)], dim=0
        )
        h_grid = torch.arange(1, self.horizon + 1, device=device, dtype=f64)[None, :]
        phi = 0.985
        h_damp = phi * (1.0 - phi**h_grid) / (1.0 - phi)
        u1 = (t_idx / max(float(w), 1.0))[None, :]
        u2 = u1 * u1
        uf = h_grid / max(float(w), 1.0)
        rs = float(w) / 64.0
        c = SimpleNamespace(
            w=w,
            r32=min(32, steps),
            idx=torch.arange(steps, device=device)[None, :],
            zero_idx=torch.zeros(1, steps, dtype=torch.long, device=device),
            zero=torch.zeros((), dtype=f64, device=device),
            one=torch.ones((), dtype=f64, device=device),
            two=torch.full((), 2.0, dtype=f64, device=device),
            t_idx=t_idx,
            win_masks=win_masks,
            h_stack=torch.stack([h_grid[0], h_damp[0]]),  # (2, 112)
            lo=torch.tensor([-2.5, -2.0], dtype=f64, device=device),
            hi=torch.tensor([2.5, 2.0], dtype=f64, device=device),
            lo_q=torch.tensor([-25.0, -12.0], dtype=f64, device=device),
            hi_q=torch.tensor([25.0, 12.0], dtype=f64, device=device),
            ua=torch.stack([u1[0], u2[0]])[:, None, :],  # (2, 1, w)
            uf=uf,
            curv_damp=torch.exp(-h_grid / 96.0),
            uf2=uf * uf,
            reg=(1e-6 * rs, 1e-3 * rs, 0.08 * rs),
        )
        if steps >= 56:
            w_sc = min(128, steps - 32)
            ts = torch.arange(w_sc, device=device, dtype=f64) - (w_sc - 1.0)
            wm_s = torch.stack(
                [(ts >= -(min(32, w_sc) - 1.0)).double(), torch.ones_like(ts)], dim=0
            )
            hg_sc = torch.arange(1, 33, device=device, dtype=f64)[None, :]
            us = (ts / max(float(w_sc), 1.0))[None, :]
            us2 = us * us
            uf_s = hg_sc / max(float(w_sc), 1.0)
            c.w_sc = w_sc
            c.ts = ts
            c.wm_s = wm_s
            c.hg_sc = hg_sc
            c.uas = torch.stack([us[0], us2[0]])[:, None, :]
            c.uf_s = uf_s
            c.uf_s2 = uf_s * uf_s
            c.reg_s = (
                1e-6 * (float(w_sc) / 64.0),
                1e-3 * (float(w_sc) / 64.0),
                0.08 * (float(w_sc) / 64.0),
            )
        # index lists of the batched 3x3 solve on the six distinct entries [a00, a01, a02, a11, a12, a22]
        c.ix1 = torch.tensor([3, 4, 1, 0, 1, 0, 4, 1, 3, 2, 0, 1], device=device)
        c.ix2 = torch.tensor([5, 2, 4, 5, 2, 3, 4, 5, 2, 2, 4, 1], device=device)
        c.ixc = torch.tensor([0, 1, 2, 1, 3, 4, 2, 4, 5], device=device)
        self._tc[key] = c
        return c

    @staticmethod
    def _solve3(v6: torch.Tensor, b: torch.Tensor, c: SimpleNamespace) -> torch.Tensor:
        """Symmetric 3x3 solve A x = b by cofactors, as _solve_3x3_sym, with the entries batched.

        v6: (R, 6) = [a00, a01, a02, a11, a12, a22]; b: (R, 3). Every output is computed with the same arithmetic in the
        same order as the unbatched version."""
        rows = v6.shape[0]
        p = v6.index_select(1, c.ix1) * v6.index_select(1, c.ix2)  # (R, 12)
        c6 = p[:, :6] - p[:, 6:]  # c00 c01 c02 c11 c12 c22
        q = v6[:, :3] * c6[:, :3]
        det = (q[:, 0] + q[:, 1]) + q[:, 2]
        ok = det.abs() > 1e-18
        inv = torch.where(ok, torch.reciprocal(torch.where(ok, det, c.one)), c.zero)
        t = c6.index_select(1, c.ixc).view(rows, 3, 3) * b[:, None, :]
        return ((t[..., 0] + t[..., 1]) + t[..., 2]) * inv[:, None]

    @torch.no_grad()
    def _compute_unchoked_trends(
        self,
        x_raw_work: torch.Tensor,  # (R, T) float64 raw values (0 where unobserved)
        obs_work: torch.Tensor,  # (R, T) bool
        anchor_loc: torch.Tensor,  # (R,) float64
        anchor_scale: torch.Tensor,  # (R,) float64
    ):
        """Un-choked local linear (32), damped (128) and safe quadratic trends fit in raw float64 space, mapped into asinh.

        The same arithmetic as the research code with the independent pieces batched: the two regression windows, the
        three trend paths, the six cofactors of the 3x3 solves and the gate comparisons each run as one operation on a
        stacked tensor (about 140 kernels instead of 400)."""
        rows, steps = x_raw_work.shape
        leads, p = self.leads, self.patch
        c = self._trend_consts(steps, x_raw_work.device)
        w = c.w
        x, obs, loc, scale = x_raw_work, obs_work, anchor_loc, anchor_scale

        # effective scale = max(anchor scale, std of the last 32 steps)
        obs_d = obs.double()
        o32, x32 = obs_d[:, -c.r32 :], x[:, -c.r32 :]
        n32 = o32.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mu32 = (x32 * o32).sum(dim=-1, keepdim=True) / n32
        sd32 = (
            (((x32 - mu32).square() * o32).sum(dim=-1) / n32.squeeze(-1))
            .clamp_min(0.0)
            .sqrt()
        )
        sc_eff = torch.maximum(scale, sd32).clamp_min(1e-12)

        last_i = torch.where(obs, c.idx, c.zero_idx).argmax(dim=-1)
        last_raw = x.gather(1, last_i[:, None]).squeeze(1)
        has_last = obs.any(dim=-1)

        # centred raw-over-scale units around the last value
        y_u = torch.where(obs, (x - last_raw[:, None]) / sc_eff[:, None], c.zero)
        y_sub, m_sub = y_u[:, -w:], obs_d[:, -w:]

        # linear fits over the last 32 and the last 128 steps, both windows at once
        w2 = m_sub[:, None, :] * c.win_masks[None]  # (R, 2, w)
        n2 = w2.sum(dim=-1, keepdim=True)
        ok2 = n2.squeeze(-1) >= 8.0
        n2c = n2.clamp_min(1.0)
        t_mu = (w2 * c.t_idx).sum(dim=-1, keepdim=True) / n2c
        y_mu = (w2 * y_sub[:, None, :]).sum(dim=-1, keepdim=True) / n2c
        dt = (c.t_idx - t_mu) * w2
        dy = (y_sub[:, None, :] - y_mu) * w2
        s_p = (torch.stack((dt, dt, dy)) * torch.stack((dt, dy, dy))).sum(
            dim=-1
        )  # dt.dt, dt.dy, dy.dy
        s_c = s_p.clamp_min(1e-12)
        cty = s_p[1]
        vt, vy = s_c[0], s_c[2]
        b2 = cty / vt
        a2 = y_mu.squeeze(-1) - b2 * t_mu.squeeze(-1)
        r2_2 = (cty.square() / (vt * vy)).clamp(0.0, 1.0)  # (R, 2)

        # trend paths (linear, damped linear) in raw units
        b2c = b2.clamp(c.lo, c.hi)
        anc = torch.where(has_last[:, None], 0.5 * a2, a2)
        raw2 = (
            last_raw[:, None, None]
            + (anc[:, :, None] + b2c[:, :, None] * c.h_stack) * sc_eff[:, None, None]
        )  # (R, 2, 112)

        # safe quadratic fit over the last 128 steps
        s0 = m_sub.sum(dim=-1)
        ok_q = s0 >= 20.0
        mu12 = m_sub[None] * c.ua  # m.u1, m.u2
        s12 = mu12.sum(dim=-1)
        s34 = (mu12[1][None] * c.ua).sum(dim=-1)  # (m.u2).u1, (m.u2).u2
        e0, e1, e2 = c.reg
        v6 = torch.stack(
            (s0 + e0, s12[0], s12[1], s12[1] + e1, s34[0], s34[1] + e2), dim=-1
        )
        wy = m_sub * y_sub
        wy_s = wy.sum(dim=-1)
        wyu = (wy[None] * c.ua).sum(dim=-1)
        rhs = torch.stack((wy_s, wyu[0], wyu[1]), dim=-1)
        coef = self._solve3(v6, rhs, c)  # (R, 3)
        pred = (coef[:, 0:1] + coef[:, 1:2] * c.ua[0]) + coef[:, 2:3] * c.ua[1]
        ymu_q = wy_s[:, None] / s0.clamp_min(1.0)[:, None]
        dd = (y_sub[None] - torch.stack((pred, ymu_q.expand(rows, w)))).square() * m_sub
        ss = dd.sum(dim=-1)
        r2_q = (1.0 - ss[0] / ss[1].clamp_min(1e-12)).clamp(0.0, 1.0)
        anc_q = torch.where(has_last, 0.5 * coef[:, 0], coef[:, 0])
        cq = coef[:, 1:3].clamp(c.lo_q, c.hi_q)
        raw_q = (
            last_raw[:, None]
            + (
                (anc_q[:, None] + cq[:, 0:1] * c.uf)
                + (cq[:, 1:2] * c.curv_damp) * c.uf2
            )
            * sc_eff[:, None]
        )
        raw3 = torch.cat((raw2, raw_q[:, None]), dim=1)  # (R, 3, 112)
        z3 = torch.asinh(
            ((raw3 - loc[:, None, None]) / scale[:, None, None]).clamp(-1e5, 1e5)
        ).float()

        # 32-step hold-out self-check of the three fits
        sc_ratio = c.two.expand(rows, 2)
        sc_ratio_q = c.two.expand(rows)
        if steps >= 56:
            true_sc, obs_sc = y_u[:, -32:], obs_d[:, -32:]
            n_sc = obs_sc.sum(dim=-1).clamp_min(1.0)
            naive_sc = (
                ((true_sc - y_u[:, -33:-32]).abs() * obs_sc).sum(dim=-1) / n_sc
            ).clamp_min(1e-6)
            w_sc = c.w_sc
            ys, ms = y_u[:, -32 - w_sc : -32], obs_d[:, -32 - w_sc : -32]
            ws2 = ms[:, None, :] * c.wm_s[None]
            ns2 = ws2.sum(dim=-1, keepdim=True)
            oks2 = ns2.squeeze(-1) >= 8.0
            ns2c = ns2.clamp_min(1.0)
            tmu_s = (ws2 * c.ts).sum(dim=-1, keepdim=True) / ns2c
            ymu_s = (ws2 * ys[:, None, :]).sum(dim=-1, keepdim=True) / ns2c
            dts = (c.ts - tmu_s) * ws2
            dys = (ys[:, None, :] - ymu_s) * ws2
            s_s = (torch.stack((dts, dts)) * torch.stack((dys, dts))).sum(dim=-1)
            bs2 = s_s[0] / s_s[1].clamp_min(1e-12)
            as2 = ymu_s.squeeze(-1) - bs2 * tmu_s.squeeze(-1)
            p_s = as2[:, :, None] + bs2.clamp(c.lo, c.hi)[:, :, None] * c.hg_sc
            e_s = ((p_s - true_sc[:, None, :]).abs() * obs_sc[:, None, :]).sum(
                dim=-1
            ) / n_sc[:, None]
            ratio = (e_s / naive_sc[:, None]).clamp(0.0, 10.0)
            ok_s = oks2 & (n_sc >= 8)[:, None]
            sc_ratio = torch.where(ok_s, ratio, c.two)

            # quadratic fit over the window before the hold-out
            q0 = ms.sum(dim=-1)
            ok_qs = q0 >= 20.0
            mq12 = ms[None] * c.uas
            q12 = mq12.sum(dim=-1)
            q34 = (mq12[1][None] * c.uas).sum(dim=-1)
            f0, f1, f2 = c.reg_s
            v6s = torch.stack(
                (q0 + f0, q12[0], q12[1], q12[1] + f1, q34[0], q34[1] + f2), dim=-1
            )
            wys = ms * ys
            wys_u = (wys[None] * c.uas).sum(dim=-1)
            rhs_s = torch.stack((wys.sum(dim=-1), wys_u[0], wys_u[1]), dim=-1)
            c_qs = self._solve3(v6s, rhs_s, c)
            cqs = c_qs[:, 1:3].clamp(c.lo_q, c.hi_q)
            p_qs = (c_qs[:, 0:1] + cqs[:, 0:1] * c.uf_s) + cqs[:, 1:2] * c.uf_s2
            e_qs = ((p_qs - true_sc).abs() * obs_sc).sum(dim=-1) / n_sc
            sc_ratio_q = torch.where(
                ok_qs & (n_sc >= 8), (e_qs / naive_sc).clamp(0.0, 10.0), c.two
            )

        # gates: genuine linear structure and a hold-out error below naive (short contexts: strong R^2 instead)
        gate = ok2 & (r2_2 > 0.50)
        if steps >= 56:
            passes = gate & (sc_ratio < 0.88)
        else:
            passes = gate & ((sc_ratio < 0.88) | (r2_2 > 0.75))
        pass_q = (
            ok_q
            & (r2_q > 0.88)
            & (sc_ratio_q < 0.68)
            & (sc_ratio_q < 0.92 * sc_ratio[:, 1])
        )
        passes3 = torch.cat((passes, pass_q[:, None]), dim=1)  # (R, 3)

        tr_paths = z3.view(rows, 3, leads, p).permute(0, 2, 1, 3).contiguous()
        sc3 = torch.cat((sc_ratio, sc_ratio_q[:, None]), dim=1)
        tr_conf = torch.cat(
            (
                torch.cat((r2_2, r2_q[:, None]), dim=1).float(),
                torch.log1p(sc3).float(),
                passes3.any(dim=-1, keepdim=True).float(),
            ),
            dim=-1,
        )[:, None, :].expand(rows, leads, 7)
        return tr_paths, tr_conf, passes3[:, None, :].expand(rows, leads, 3)

    def forward(
        self,
        h_origin: torch.Tensor,  # (B, V, D) pooled/summary hidden state for this origin
        base_z_q: torch.Tensor,  # (B, V, 112, Q) monotone quantiles in causal asinh space
        x_ctx: torch.Tensor,  # (B, V, T) raw float64 context (0 where unobserved)
        obs_ctx: torch.Tensor,  # (B, V, T) bool
        anchor_loc: torch.Tensor,  # (B, V) float64
        anchor_scale: torch.Tensor,  # (B, V) float64
        var_mask: torch.Tensor,  # (B, V) bool
        valid_j_f: torch.Tensor
        | None = None,  # (B, V, V) float32, cached by the caller
    ) -> torch.Tensor:
        """Inference only: the fused forecast is computed for the target variate (the others keep the base forecast)."""
        b, v, steps = x_ctx.shape
        device = h_origin.device
        p, leads = self.patch, self.leads
        ld = self.ld
        rows = b  # target variate only
        c = self._wconsts(steps, device)
        t = self._tconsts(device)

        # the origin's exact causal asinh space
        a_cl = anchor_scale.clamp_min(1e-12)
        z_bv = torch.where(
            obs_ctx,
            torch.asinh(
                ((x_ctx - anchor_loc[..., None]) / a_cl[..., None]).clamp(-1e5, 1e5)
            ),
            t.zero64,
        ).float()
        obs_f_bv = obs_ctx.float()

        # continuous calmness gate
        xw, ow, alw, asw = x_ctx[:, 0], obs_ctx[:, 0], anchor_loc[:, 0], a_cl[:, 0]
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
        not_calm_plateau = calm32 >= 0.06  # blocks the calm-plateau stale-dip copy
        calm_feats = torch.stack(
            [
                calm16.clamp_max(2.0),
                calm32.clamp_max(2.0),
                torch.log1p(calm32 * 20.0) / 3.0,
            ],
            dim=-1,
        )

        w_pair = self._compute_cov_coupling(z_bv, obs_f_bv, var_mask, valid_j_f)

        # univariate and recent-gated multivariate exact pattern lookup (asinh space)
        s = steps + 1
        multi = v > 1
        rel_all, ext_all, lvl_all, _, us_all, f_all, mask_all, km_all, ft_all = (
            self._pattern_distances(
                z_bv.reshape(b * v, steps), obs_f_bv.reshape(b * v, steps)
            )
        )
        if multi:
            rel_bv = rel_all.view(b, v, s)
            ext_bv = ext_all.view(b, v, s)
            rel_u, ext_u, lvl_u = (
                rel_bv[:, 0],
                ext_bv[:, 0],
                lvl_all.view(b, v, s)[:, 0],
            )
            us_u = us_all.view(b, v, s)[:, 0]
            f_u, mask_u = (
                f_all.view(b, v, s, -1)[:, 0],
                mask_all.view(b, v, s, -1)[:, 0],
            )
            km_u, ft_u = km_all.view(b, v, -1, s)[:, 0], ft_all.view(b, v, -1, s)[:, 0]
            w_work = w_pair[:, :1, :]
            w_sum_cov = w_work.sum(dim=-1, keepdim=True)
            has_mv = (w_sum_cov.squeeze(-1) > 0.04).reshape(rows)
            # the two coupled score rows (relative and extra) in one batched product
            ex = torch.stack((rel_bv, ext_bv)).clamp_max(1e4).to(ld)  # (2, B, V, S)
            mixed = torch.bmm(
                w_work.to(ld).expand(2, b, 1, v).reshape(2 * b, 1, v),
                ex.reshape(2 * b, v, s),
            ).view(2, b, s)
            denom = 1.0 + w_sum_cov
            rel_mv = (rel_bv[:, 0] + mixed[0]) / denom.squeeze(1)
            ext_mv = (ext_bv[:, 0] + mixed[1]) / denom.squeeze(1)
        else:
            rel_u, ext_u, lvl_u, us_u = rel_all, ext_all, lvl_all, us_all
            f_u, mask_u, km_u, ft_u = f_all, mask_all, km_all, ft_all

        z_work = z_bv[:, 0]
        obs_f_work = obs_f_bv[:, 0]
        readout_cache = self._prep_readout_cache(z_work, obs_f_work)

        # all candidate sharpnesses in one read-out
        if multi:
            rel5 = torch.cat(
                (
                    rel_u[:, None, :].expand(rows, self.n_u_rel, s),
                    rel_mv[:, None, :].expand(rows, self.n_mv, s),
                ),
                dim=1,
            )
            ext5 = torch.cat(
                (
                    ext_u[:, None, :].expand(rows, self.n_u_rel, s),
                    ext_mv[:, None, :].expand(rows, self.n_mv, s),
                ),
                dim=1,
            )
            scored = (rel5 + t.level_w5[None, :, None] * ext5).clamp(0.0, 1e6)
            sharp = t.sharp5
        else:
            scored = (
                rel_u[:, None, :]
                + self.level_weights[None, :, None] * ext_u[:, None, :]
            ).clamp(0.0, 1e6)
            sharp = self.sharp_t
        if multi and ld == torch.float32:
            # CPU: exp, log and log1p give last-bit different values for elements in the vectorised body and in the
            # scalar tail of an array, so the read-out has to see the same tensor sizes as the research code: two
            # read-outs (3 and 2 candidates) instead of one with 5
            nu_ = self.n_u_rel
            first_ = self._readout_all(
                readout_cache, scored[:, :nu_], lvl_u, us_u, sharp[:nu_]
            )
            second_ = self._readout_all(
                readout_cache, scored[:, nu_:], lvl_u, us_u, sharp[nu_:]
            )
            rel_out_a, abs_out_a, spr_out_a, conf_out_a = (
                torch.cat((first_[i], second_[i]), dim=2) for i in range(4)
            )
            valid_raw, ahead = first_[4], first_[5]
            mean_sc = torch.cat((first_[6], second_[6]), dim=2)
        else:
            rel_out_a, abs_out_a, spr_out_a, conf_out_a, valid_raw, ahead, mean_sc = (
                self._readout_all(readout_cache, scored, lvl_u, us_u, sharp)
            )
        nu = self.n_u_rel

        # hold-out self-check of the pattern lookup (blocks jitter on i.i.d. noise)
        if steps >= 2 * self.horizon:
            q_sc = steps - self.horizon
            g_sc = f_u[:, q_sc : q_sc + 1, :]
            w_sc = mask_u[:, q_sc : q_sc + 1, :] * self.lag_weights
            km_lo = km_u.to(ld)
            sh_sc = w_sc.to(ld) @ km_lo
            own_sc = w_sc * g_sc.square()
            own_sum = own_sc.sum(-1, keepdim=True)
            own_km = own_sc.to(ld) @ km_lo
            lack_sc = own_sum - own_km
            ev_sc = w_sc.sum(-1, keepdim=True)
            d_sc = (
                w_sc.to(ld) @ ft_u.square().to(ld)
                - (2.0 * (w_sc * g_sc)).to(ld) @ ft_u.to(ld)
                + own_km
                + self.fill_val * lack_sc
            ) / (sh_sc + self.fill_val * (ev_sc - sh_sc)).clamp_min(1e-6)
            en_sc = own_sum / ev_sc.clamp_min(1e-6)
            rel_sc = (d_sc.clamp_min(0.0) / (en_sc + 1e-4)).squeeze(1)
            ok_sc = (
                (sh_sc.squeeze(1) >= 0.02 * ev_sc.squeeze(-1))
                & (c.pos[None, :] + self.horizon <= q_sc)
                & c.pos_ge_p
            )
            has_sc = ok_sc.any(dim=-1)
            best_i = rel_sc.masked_fill(~ok_sc, 1e9).argmin(dim=-1)
            ar_idx = self._const(
                ("ar", rows, device), lambda: torch.arange(rows, device=device)
            )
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
            self_check = torch.stack(
                (
                    torch.where(has_sc, torch.log1p(err_sc.clamp(0, 10)), t.zero32),
                    has_sc.float(),
                ),
                dim=1,
            )
            # copy if the hold-out beats naive (< 0.90) or the sharp match is very tight (< 0.08)
            sc_pass = (has_sc & (err_sc < 0.90)) | (mean_sc[:, 0, nu - 1] < 0.08)
        else:
            # short context (< 224): only genuinely tight matches (< 0.12)
            self_check = self._const(
                ("z2", rows, device), lambda: torch.zeros(rows, 2, device=device)
            )
            sc_pass = mean_sc[:, 0, nu - 1] < 0.12
        analog_gate = (not_calm_plateau & sc_pass)[:, None]
        valid_u = valid_raw & analog_gate
        if multi:
            valid_mv = valid_raw & has_mv[:, None] & analog_gate
        else:
            valid_mv = self._const(
                ("f", rows, device),
                lambda: torch.zeros(rows, leads, dtype=torch.bool, device=device),
            )

        # safe local trends (asinh space)
        tr_paths, tr_conf, valid_tr = self._compute_unchoked_trends(xw, ow, alw, asw)

        # softmax convex mixture of the candidates in asinh space
        base_z_w = base_z_q[:, :1].reshape(rows, leads, p, self.n_q).float()
        med = base_z_w[..., self.median_idx]
        med_k = med[:, :, None, :]

        cand_valid = torch.cat(
            (
                self._const(
                    ("t", rows, device),
                    lambda: torch.ones(rows, leads, 1, dtype=torch.bool, device=device),
                ),
                valid_u[:, :, None].expand(rows, leads, self.n_u_rel + self.n_u_abs),
                valid_mv[:, :, None].expand(rows, leads, self.n_mv),
                valid_tr,
            ),
            dim=2,
        )[..., None]  # (R, 7, 10, 1)
        vall = cand_valid[:, :, 1:].float()  # validity of the 9 candidates' moves
        if multi:
            cand = torch.cat(
                (
                    rel_out_a[:, :, :nu],
                    abs_out_a[:, :, nu - 1 : nu],
                    rel_out_a[:, :, nu:],
                    tr_paths,
                ),
                dim=2,
            )
        else:
            cand = torch.cat(
                (
                    rel_out_a[:, :, :nu],
                    abs_out_a[:, :, nu - 1 : nu],
                    self._const(
                        ("zc", rows, device),
                        lambda: torch.zeros(rows, leads, self.n_mv, p, device=device),
                    ),
                    tr_paths,
                ),
                dim=2,
            )
        d_all = ((cand - med_k) * vall).clamp(-8.0, 8.0)  # (R, 7, 9, 16)
        vu, vmv = vall[:, :, :1], vall[:, :, 4:5]
        if multi:
            spr_mv, conf_mv = spr_out_a[:, :, nu:], conf_out_a[:, :, nu:]
        else:
            spr_mv = self._const(
                ("zc", rows, device),
                lambda: torch.zeros(rows, leads, self.n_mv, p, device=device),
            )
            conf_mv = self._const(
                ("zf", rows, device),
                lambda: torch.zeros(rows, leads, self.n_mv, 4, device=device),
            )

        state = F.linear(
            h_origin[:, :1].reshape(rows, -1).float().to(ld), self.w_state, self.b_state
        )[:, None, :].expand(rows, leads, 48)
        feats = torch.cat(
            [
                state,
                t.lead_w[None].expand(rows, leads, 12),
                med.clamp(-10.0, 10.0),
                d_all[:, :, :nu].flatten(2),
                d_all[:, :, nu : nu + 1].flatten(2),
                (spr_out_a[:, :, :nu] * vu).flatten(2),
                conf_out_a[:, :, :nu].flatten(2),
                d_all[:, :, nu + 1 : nu + 1 + self.n_mv].flatten(2),
                (spr_mv * vmv).flatten(2),
                conf_mv.flatten(2),
                d_all[:, :, nu + 1 + self.n_mv :].flatten(2),
                tr_conf,
                self_check[:, None, :].expand(rows, leads, 2),
                calm_feats[:, None, :].expand(rows, leads, 3),
            ],
            dim=-1,
        )
        hid = F.silu(
            F.linear(
                F.silu(F.linear(feats.to(ld), self.w_m0, self.b_m0)),
                self.w_m1,
                self.b_m1,
            )
        )
        logits = F.linear(hid, self.w_mix, self.b_mix).view(
            rows, leads, self.n_cands, p
        )
        logits = logits.masked_fill(~cand_valid, -1e9)
        w_mix = torch.softmax(logits, dim=2)

        o1 = 1
        o2 = o1 + self.n_u_rel
        o3 = o2 + self.n_u_abs
        o4 = o3 + self.n_mv
        o5 = o4 + self.n_tr
        wd = w_mix[:, :, 1:] * d_all  # (R, 7, 9, 16)
        move = (
            wd[:, :, : o2 - o1].sum(dim=2)
            + wd[:, :, o2 - o1 : o3 - o1].sum(dim=2)
            + wd[:, :, o3 - o1 : o4 - o1].sum(dim=2)
            + wd[:, :, o4 - o1 : o5 - o1].sum(dim=2)
        )

        any_active = (valid_u | valid_mv | valid_tr.any(dim=-1)).float()[:, :, None]
        g_nar = torch.sigmoid(F.linear(hid, self.w_nar, self.b_nar)).view(
            rows, leads, p
        )
        narrow = (any_active * g_nar)[..., None] * 0.80
        fused_z = (
            base_z_w + move[..., None] - narrow * (base_z_w - med[..., None])
        ).reshape(b, 1, self.horizon, self.n_q)

        if v == 1:
            return fused_z
        return torch.cat((fused_z, base_z_q[:, 1:]), dim=1)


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
        # on GPU the qkv and gate projections read the same input: one matrix product (on CPU a merged product is
        # not always bit-identical to the two, so CPU keeps two)
        self.merged = ld != torch.float32
        if self.merged:
            self.qkvg_w = torch.cat((self.qkv_w, self.gate_w), dim=0)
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
        if self.merged:
            qg = F.linear(h_lo, self.qkvg_w)
            qkv = qg[..., : 3 * d].view(r, s, 3, nh, hd)
            gate = qg[..., 3 * d :]
        else:
            qkv = F.linear(h_lo, self.qkv_w).view(r, s, 3, nh, hd)
            gate = F.linear(h_lo, self.gate_w)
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
        gated = attended * torch.sigmoid(gate)
        return x + F.linear(gated, self.out_w), v_first


class CausalSeriesPhaseGroupAttention(nn.Module):
    """Causal cross-variate attention with causal prefix-scan SeriesPhase alignment.

    Encoder patch `i` uses a SeriesPhase computed only from encoder patches `0..i`; a decoder token gathers the
    SeriesPhase of its origin's last context patch. Only the configuration of the released checkpoint is kept
    (no self bias, not encoder-only, `apply_v1_self`)."""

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
        self.signal = nn.Parameter(torch.zeros(cfg.num_heads, cfg.d_model))
        self.eps = cfg.norm_eps
        half = self.head_dim // 2
        turned = torch.ones(half, dtype=torch.bool)
        turned[0::2] = False
        self.register_buffer("turned", turned, persistent=False)

    def prepare(self, ld: torch.dtype):
        """Weights and constants in the dtype the layer computes in (done once, not on every call)."""
        self.ld = ld
        self.norm_w = self.norm.weight.detach()
        self.qkv_w = self.qkv.weight.detach().to(ld)
        self.gate_w = self.gate.weight.detach().to(ld)
        self.out_w = self.out_proj.weight.detach().to(ld)
        self.merged = ld != torch.float32
        if self.merged:
            self.qkvg_w = torch.cat((self.qkv_w, self.gate_w), dim=0)
        self.qk_w = torch.stack(
            [self.q_norm.weight.detach(), self.k_norm.weight.detach()]
        )[:, None, :]
        self.signal32 = self.signal.detach().float()
        # pairs that are not turned keep cos = 1, sin = 0
        self.fill = torch.tensor([1.0, 0.0], device=self.turned.device).view(
            2, 1, 1, 1, 1, 1
        )

    def _phase(self, x: torch.Tensor, grp) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal (cos, sin) of shape (B, S, H, V, head_dim), float32, with no future leakage.

        The real and the imaginary part are carried in one stacked tensor (sin with its sign flipped: negation is
        exact through products and running sums)."""
        x_enc = x[:, :, : grp.n_enc, :]
        rms = torch.rsqrt(x_enc.pow(2).mean(-1, keepdim=True) + self.eps)
        with torch.autocast(device_type=x.device.type, enabled=False):  # float32 einsum
            u = torch.einsum(
                "bvnd,hd->bvnh", x_enc * rms, self.signal32
            )  # (B, V, N, H)
        u = u * grp.m
        ri = (u[None, ..., None] * grp.cs).cumsum(
            dim=3
        ) / grp.cnt  # (2, B, V, N, H, 32)
        ri[0] += 1.0
        sq = ri * ri
        r2 = sq[0] + sq[1]
        inv = torch.rsqrt(r2.clamp_min(1e-12))
        ci = ri * inv
        cond = torch.stack(((r2 > 0) & self.turned, self.turned.expand_as(r2)))
        ci = torch.where(cond, ci, self.fill)
        full = ci.index_select(3, grp.full_idx).permute(0, 1, 3, 4, 2, 5)
        full = torch.cat((full, full), dim=-1)  # (2, B, S, H, V, head_dim)
        return full[0], full[1]

    def forward_v1(self, x: torch.Tensor) -> torch.Tensor:
        """A single variate: only the gated value projection (`apply_v1_self`)."""
        b, v, s, d = x.shape
        xs = x.permute(0, 2, 1, 3).contiguous()
        h_in = self.norm(xs)
        val = self.qkv(h_in).view(b, s, 1, 3, d)[..., 2, :]
        gated = val * torch.sigmoid(self.gate(h_in))
        return (xs + self.out_proj(gated)).permute(0, 2, 1, 3).contiguous()

    def forward(self, x: torch.Tensor, grp) -> torch.Tensor:
        b, v, s, d = x.shape  # x: (B, V, S, D) float32, V > 1
        nh, hd = self.num_heads, self.head_dim
        cos, sin = self._phase(x, grp)
        xs = x.permute(0, 2, 1, 3).contiguous()  # (B, S, V, D)
        h_in = (
            xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_w
        )
        h_lo = h_in.to(self.ld)
        if self.merged:
            qg = F.linear(h_lo, self.qkvg_w)
            qkv = qg[..., : 3 * d].view(b, s, v, 3, nh, hd)
            gate = qg[..., 3 * d :]
        else:
            qkv = F.linear(h_lo, self.qkv_w).view(b, s, v, 3, nh, hd)
            gate = F.linear(h_lo, self.gate_w)
        qk = qkv[:, :, :, :2].float()  # q and k together
        qk = qk * torch.rsqrt(qk.pow(2).mean(-1, keepdim=True) + self.eps)
        qk = (qk.to(qkv.dtype) * self.qk_w).permute(
            3, 0, 1, 4, 2, 5
        )  # (2, B, S, H, V, hd)
        half = hd // 2
        qk = (qk * cos) + (torch.cat((-qk[..., half:], qk[..., :half]), dim=-1) * sin)
        qk = qk.reshape(2, b * s, nh, v, hd).to(self.ld)
        val = qkv[:, :, :, 2].permute(0, 1, 3, 2, 4).reshape(b * s, nh, v, hd)
        attended = F.scaled_dot_product_attention(
            qk[0], qk[1], val, attn_mask=grp.vmask
        )
        attended = (
            attended.reshape(b, s, nh, v, hd)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(b, s, v, d)
        )
        gated = attended * torch.sigmoid(gate)
        return (xs + F.linear(gated, self.out_w)).permute(0, 2, 1, 3).contiguous()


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

    def forward(self, x, cos, sin, time_mask, logn_scale, v_first, grp):
        b, v, s, d = x.shape
        flat, v_first = self.time_attn(
            x.view(b * v, s, d), cos, sin, time_mask, logn_scale, v_first
        )
        x = flat.view(b, v, s, d)
        if self.group_attn is not None:
            x = self.group_attn(x, grp) if v > 1 else self.group_attn.forward_v1(x)
        return self.ffn(x), v_first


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
        for mlp in (self.patch_embed, self.origin_stats_proj, self.head):
            mlp.prepare(self.ld)
        self.surgical_copy.prepare(self.ld)
        for blk in self.blocks:
            blk.time_attn.prepare(self.ld)
            if blk.group_attn is not None:
                blk.group_attn.prepare(self.ld)
            blk.ffn.prepare(self.ld)
        self.final_w = self.final_norm.weight.detach()
        self.ninf = torch.tensor(float("-inf"), dtype=self.ld, device=device)
        self._plans: dict = {}  # shape-only constants per number of context patches
        self._statics: dict = {}  # constants per (rows, variates, patches, variate mask)

    def _plan_for(self, n_enc: int, device: torch.device) -> SimpleNamespace:
        """Everything that depends only on the number of context patches (single forecast origin at the context end)."""
        plan = self._plans.get(n_enc)
        if plan is not None:
            return plan
        hp = self.n_out_patches
        s = n_enc + hp
        struct = torch.zeros(s, s, dtype=torch.bool, device=device)
        enc_idx = torch.arange(n_enc, device=device)
        struct[:n_enc, :n_enc] = enc_idx[:, None] >= enc_idx[None, :]
        struct[n_enc:, :n_enc] = True  # decoder tokens attend to every context patch
        struct[n_enc:, n_enc:] = True  # and bidirectionally to each other
        diag = torch.eye(s, dtype=torch.bool, device=device)[None, None]
        dec_origin_idx = torch.full((hp,), n_enc - 1, device=device, dtype=torch.long)
        full_idx = torch.cat((torch.arange(n_enc, device=device), dec_origin_idx))
        pos = torch.cat(
            [
                torch.arange(n_enc, device=device, dtype=torch.float32),
                torch.arange(n_enc, n_enc + hp, device=device, dtype=torch.float32),
            ]
        )
        freqs = pos[:, None] * self.rope_inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[None, None]
        sin = emb.sin()
        # rotate-half without its minus sign: (-x2) * sin == x2 * (-sin) exactly, so the sign moves into the table
        half = sin.shape[-1] // 2
        sin = torch.cat((-sin[..., :half], sin[..., half:]), dim=-1)[None, None]
        clock = (
            torch.arange(n_enc, device=device, dtype=torch.float32)[:, None]
            * self.phase_speeds[None, :]
        )
        plan = SimpleNamespace(
            n_enc=n_enc,
            s=s,
            struct=struct[None, None],
            diag=diag,
            full_idx=full_idx,
            cos=cos,
            sin=sin,
            cs=torch.stack((clock.cos(), -clock.sin())).view(2, 1, 1, n_enc, 1, -1),
        )
        if self.ld != torch.float32:
            plan.static_bias = torch.zeros(
                1, 1, s, s, dtype=self.ld, device=device
            ).masked_fill_(~(plan.struct | diag), float("-inf"))
        self._plans[n_enc] = plan
        return plan

    def _static_for(self, b, v, n_enc, vm_np, device) -> SimpleNamespace:
        """Constants that depend on the batch layout and the variate mask, built once and reused."""
        key = (b, v, n_enc, None if vm_np is None else vm_np.tobytes())
        st = self._statics.get(key)
        if st is not None:
            return st
        plan = self._plan_for(n_enc, device)
        hp = self.n_out_patches
        s = plan.s
        roles = torch.zeros(b, v, dtype=torch.long, device=device)
        if v > 1:
            roles[:, 1:] = 1
        var_mask = (
            torch.ones(b, v, dtype=torch.bool, device=device)
            if vm_np is None
            else torch.from_numpy(vm_np).to(device)
        )
        role_emb = self.role_embed(roles)  # (B, V, D)
        st = SimpleNamespace(
            plan=plan,
            var_mask=var_mask,
            role_emb=role_emb,
            x_dec_base=self.future_queries[None, None, None, :, :]
            + role_emb[:, :, None, None, :],
            ones_dec=torch.ones(b * v, 1, 1, hp, dtype=torch.bool, device=device),
            valid_j_f=(
                var_mask[:, None, :]
                & ~torch.eye(v, dtype=torch.bool, device=device)[None]
            ).float(),
            gbias=_attn_bias(
                var_mask[:, None, None, None, :]
                .expand(b, s, 1, 1, v)
                .reshape(b * s, 1, 1, v),
                self.ld,
            ),
        )
        self._statics[key] = st
        return st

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
        var_mask_np: np.ndarray
        | None = None,  # (B, V) bool, None = all variates present
    ) -> torch.Tensor:
        """Quantiles (B, V, 112, 9) of every variate, raw units, single forecast origin at the end of the context."""
        cfg = self.cfg
        b, v, _ = context.shape
        device = context.device
        hp = self.n_out_patches

        st = self._compute_causal_patch_features(context)
        n_enc = st["n_enc"]
        stat = self._static_for(b, v, n_enc, var_mask_np, device)
        plan = stat.plan
        s = plan.s
        rows = b * v

        # tokens: context patches, then the forecast queries of the single origin at the end of the context
        x_enc = self.patch_embed(st["patches"]) + stat.role_emb[:, :, None, :]
        ori_summary = self.origin_stats_proj(
            st["frame_stats"][:, :, -1:]
        )  # (B, V, 1, D)
        x_dec = stat.x_dec_base + 0.25 * ori_summary[:, :, :, None, :]
        x = torch.cat([x_enc, x_dec.reshape(b, v, hp, cfg.d_model)], dim=2)

        # masks and length scaling of the time attention
        valid = st["ctx_valid"]  # (B, V, N)
        key_valid = torch.cat((valid.view(rows, 1, 1, n_enc), stat.ones_dec), dim=-1)
        if self.ld == torch.float32:
            time_bias = (plan.struct & key_valid) | plan.diag
        else:
            time_bias = _padded_bias_buffer(rows, s, self.ld, device)
            torch.where(
                key_valid | plan.diag, plan.static_bias, self.ninf, out=time_bias
            )
        ref = float(cfg.logn_ref_time)
        cum_valid = valid.float().cumsum(dim=-1).clamp_min(1.0)
        n_eff = cum_valid.index_select(2, plan.full_idx)  # (B, V, S)
        logn_scale = (
            (1.0 + torch.log(n_eff / ref) / math.log(ref))
            .clamp(0.5, 2.0)
            .view(rows, 1, s, 1)
        )

        grp = None
        if v > 1:
            m_ctx = valid.float()[..., None]  # (B, V, N, 1)
            grp = SimpleNamespace(
                n_enc=n_enc,
                m=m_ctx,
                cnt=m_ctx.cumsum(dim=2).clamp_min(1.0)[
                    None, ..., None
                ],  # (1, B, V, N, 1, 1)
                cs=plan.cs,
                full_idx=plan.full_idx,
                vmask=stat.gbias,
            )

        v_first = None
        for block in self.blocks:
            x, v_first = block(
                x, plan.cos, plan.sin, time_bias, logn_scale, v_first, grp
            )

        xd = x[:, :, n_enc:, :]
        h_dec = (
            xd
            * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + self.final_norm.eps)
            * self.final_w
        ).view(b, v, 1, hp, cfg.d_model)  # (B, V, 1, hp, D)

        # origin frame (B, V, 1) in float64
        anc_loc = st["p_loc"][:, :, -1:]
        anc_scale = st["p_scale"][:, :, -1:]
        anc_last = st["p_last_val"][:, :, -1:]
        z_last = torch.asinh(
            ((anc_last - anc_loc) / anc_scale.clamp_min(1e-12)).clamp(-1e5, 1e5)
        ).float()

        base_z_last = self._decode_asinh_quantiles(h_dec, z_last)[
            :, :, -1
        ]  # (B, V, 112, 41)
        loc_last = anc_loc[:, :, -1]
        scale_last = anc_scale[:, :, -1]
        last_s_steps = n_enc * cfg.patch_size

        fused_z_last = self.surgical_copy(
            h_dec[:, :, -1].mean(dim=2),  # (B, V, D)
            base_z_last,
            st["x_padded"][..., :last_s_steps],
            st["obs_padded"][..., :last_s_steps],
            loc_last,
            scale_last,
            stat.var_mask,
            stat.valid_j_f,
        )

        # the 9 reported quantiles (columns 4, 8, ..., 36 of the 41), decoded in float64, then made monotone
        if self.ld == torch.float32:
            # CPU: sinh gives (last-bit) different values for elements in the vectorised body and in the scalar tail of
            # an array, so it has to run on the same 41-wide tensor as the research code
            q9 = self._invert_asinh(fused_z_last, loc_last, scale_last)[..., 4:37:4]
        else:
            q9 = self._invert_asinh(fused_z_last[..., 4:37:4], loc_last, scale_last)
        return q9.cummax(dim=-1).values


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


def _attn_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Attention mask in the form the fused attention kernel takes directly.

    For bf16 the boolean mask becomes an additive 0 / -inf bias whose key dimension is padded to 16 bytes and returned
    as the unpadded view. That is exactly the bias PyTorch builds from a boolean mask inside every attention call
    (six kernels there: fills, wheres, a pad and a copy); here it is built once per forward and the call is one
    kernel. float32 (CPU) keeps the boolean mask."""
    if dtype == torch.float32:
        return mask
    sk = mask.shape[-1]
    align = 16 // torch.empty((), dtype=dtype).element_size()
    buf = torch.zeros(
        *mask.shape[:-1],
        (sk + align - 1) // align * align,
        dtype=dtype,
        device=mask.device,
    )
    buf[..., :sk].masked_fill_(~mask, float("-inf"))
    return buf[..., :sk]


def _padded_bias_buffer(rows: int, s: int, dtype: torch.dtype, device) -> torch.Tensor:
    """Empty (rows, 1, s, s) bias whose key dimension is padded to 16 bytes, as the unpadded view."""
    align = 16 // torch.empty((), dtype=dtype).element_size()
    return torch.empty(
        rows, 1, s, (s + align - 1) // align * align, dtype=dtype, device=device
    )[..., :s]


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


def _upsample_2x_np(t: np.ndarray) -> np.ndarray:
    """Linear 2x upsampling, (B, V, L) -> (B, V, 2L - 1); float32 add and an exact halving, as on the GPU."""
    mid = 0.5 * (t[..., :-1] + t[..., 1:])
    out = np.empty((t.shape[0], t.shape[1], 2 * t.shape[2] - 1), dtype=t.dtype)
    out[..., 0::2] = t
    out[..., 1::2] = mid
    return out


def _mirror_pack(t: np.ndarray, device: torch.device) -> torch.Tensor:
    """[+x, -x] in one upload."""
    return torch.from_numpy(np.concatenate([t, -t], axis=0)).to(device)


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
    inp_np = ctx_np if cov_np is None else np.concatenate([ctx_np, cov_np], axis=1)
    inp_np = np.ascontiguousarray(inp_np, dtype=np.float32)
    vm2 = (
        None
        if var_mask_np is None
        else np.tile(np.asarray(var_mask_np, dtype=bool), (2, 1))
    )
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )

    # 1. mirror pair
    pack = _mirror_pack(inp_np, device)
    with amp_ctx:
        q2 = model(pack, vm2)[:, 0]
    q = 0.5 * (q2[:b] - q2[b:].flip(dims=[-1]))

    # 2. 2x context upsampling for short contexts
    if upsample_max_len > 0 and upsample_w > 0.0 and l_len <= upsample_max_len:
        with amp_ctx:
            q1_all = model(_mirror_pack(_upsample_2x_np(inp_np), device), vm2)
        q1 = 0.5 * (q1_all[:b] - q1_all[b:].flip(dims=[-1]))  # (B, V, 112, 9)
        q1_true = q1[:, :, 1::2, :]  # (B, V, 56, 9)
        med1_true = q1_true[..., 4]  # (B, V, 56)

        inp2 = torch.cat([pack[:b], med1_true], dim=-1)
        up2 = _upsample_2x_tensor(inp2)
        with amp_ctx:
            q2_all = model(torch.cat([up2, -up2], dim=0), vm2)[:, 0]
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
