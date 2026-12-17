"""BasinNext CovTrustGate (~3.8K params, 100% Odd-Symmetric, 100% Scale-Invariant, <0.5 ms overhead).

Predicts a smooth per-horizon-block covariate trust weight w(b, block) in [0, 1] to blend
q_blend = w * q_cov + (1 - w) * q_off using ONE batched forward pass [ctx_cov, ctx_off] with:
  1. Causal cross-variate lead-lag vs zero-lead physics features (lag-0 vs lag-1..16 asymmetry,
     target roughness/sign-flip rate, calm32, late covariate jump, recent vs global decoupling).
  2. Forecast distribution disagreement & false-overconfidence collapse features
     (|med_cov - med_off|, log(width_cov / width_off), shift/width ratio).
  3. Zero-extra-pass multi-origin causal backtest error features from earlier origins [N-2, N-1]
     evaluated strictly against known historical suffix inside the context!
All features are strictly even functions of x (f(-x) == f(x)), preserving exact Mirror Symmetry.
"""

import math

import torch
from torch import nn


def _safe_abs_corr(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """a: (B, 1, T), b: (B, V, T), m: (B, V, T) float -> (B, V) |Pearson corr| in [0, 1]."""
    cnt = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mu_a = (a * m).sum(dim=-1, keepdim=True) / cnt
    mu_b = (b * m).sum(dim=-1, keepdim=True) / cnt
    da = (a - mu_a) * m
    db = (b - mu_b) * m
    cxy = (da * db).sum(dim=-1)
    cxx = (da * da).sum(dim=-1)
    cyy = (db * db).sum(dim=-1)
    ok = (cnt.squeeze(-1) >= 8.0) & (cxx > 1e-12) & (cyy > 1e-12)
    corr = (cxy / (cxx * cyy).clamp_min(1e-24).sqrt()).abs().clamp(0.0, 1.0)
    return torch.where(ok, corr, torch.zeros_like(corr))


@torch.no_grad()
def extract_causal_cov_physics(
    ctx: torch.Tensor, var_mask: torch.Tensor
) -> torch.Tensor:
    """Extract 14 strictly causal, odd-symmetric, scale-invariant cross-variate physics features (B, 14)."""
    b, v, l = ctx.shape  # noqa: E741
    device = ctx.device
    obs = torch.isfinite(ctx)
    x = torch.where(obs, ctx.double(), torch.zeros_like(ctx, dtype=torch.float64))
    of = obs.double()

    # Target stats (ch 0)
    x0 = x[:, 0]
    o0 = of[:, 0]
    n0 = o0.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mu0 = (x0 * o0).sum(dim=-1, keepdim=True) / n0
    sd0 = (
        (((x0 - mu0).square() * o0).sum(dim=-1) / (n0.squeeze(-1) - 1.0).clamp_min(1.0))
        .clamp_min(0.0)
        .sqrt()
    )

    both0 = obs[:, 0, 1:] & obs[:, 0, :-1]
    d0 = torch.where(both0, x0[:, 1:] - x0[:, :-1], torch.zeros_like(x0[:, 1:]))
    mase0 = (d0.abs() * both0.double()).sum(dim=-1) / both0.double().sum(
        dim=-1
    ).clamp_min(1.0)

    # Target roughness (step sign-flip fraction — exact HIRF/MOSFET signature!)
    if l >= 3:
        b2 = both0[:, 1:] & both0[:, :-1] & (d0[:, 1:] != 0) & (d0[:, :-1] != 0)
        flips = ((d0[:, 1:] * d0[:, :-1]) < 0) & b2
        roughness = flips.double().sum(dim=-1) / b2.double().sum(dim=-1).clamp_min(1.0)
    else:
        roughness = torch.zeros(b, dtype=torch.float64, device=device)

    log_snr = torch.log((sd0 + 1e-12) / (mase0 + 1e-12)).clamp(-6.0, 6.0) / 4.0

    # Target recent calmness (calm32)
    r32 = min(32, l)
    o0_r = o0[:, -r32:]
    n0_r = o0_r.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mu0_r = (x0[:, -r32:] * o0_r).sum(dim=-1, keepdim=True) / n0_r
    sd0_r = (
        (((x0[:, -r32:] - mu0_r).square() * o0_r).sum(dim=-1) / n0_r.squeeze(-1))
        .clamp_min(0.0)
        .sqrt()
    )
    calm32 = (sd0_r / (sd0 + 1e-12)).clamp(0.0, 3.0)

    log_len = torch.full(
        (b,), math.log1p(float(l)) / 8.0, dtype=torch.float64, device=device
    )

    if v <= 1:
        zeros = torch.zeros(b, dtype=torch.float64, device=device)
        feats = torch.stack(
            [
                zeros,
                zeros,
                log_len,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                roughness,
                log_snr,
                calm32,
                zeros,
                zeros,
                zeros,
            ],
            dim=-1,
        )
        return feats.float()

    # Standardize all channels for numerically clean correlation math
    nv = of.sum(dim=-1, keepdim=True).clamp_min(1.0)
    muv = (x * of).sum(dim=-1, keepdim=True) / nv
    sdv = (
        (
            ((x - muv).square() * of).sum(dim=-1, keepdim=True)
            / (nv - 1.0).clamp_min(1.0)
        )
        .clamp_min(0.0)
        .sqrt()
        .clamp_min(1e-12)
    )
    z = torch.where(obs, ((x - muv) / sdv).clamp(-20.0, 20.0), torch.zeros_like(x))

    both_v = obs[:, :, 1:] & obs[:, :, :-1]
    dz = torch.where(both_v, z[:, :, 1:] - z[:, :, :-1], torch.zeros_like(z[:, :, 1:]))
    bof = both_v.double()

    cm = var_mask[:, 1:].double()  # (B, V-1)
    n_cov = cm.sum(dim=-1)
    has_cov = (n_cov > 0.5).double()
    log_ncov = torch.log1p(n_cov) / 3.0

    # Lag-0 level and diff correlation
    m_lvl0 = of[:, :1, :] * of[:, 1:, :]
    c_lvl0 = (_safe_abs_corr(z[:, :1, :], z[:, 1:, :], m_lvl0) * cm).amax(dim=-1)

    m_dif0 = bof[:, :1, :] * bof[:, 1:, :]
    c_dif0 = (_safe_abs_corr(dz[:, :1, :], dz[:, 1:, :], m_dif0) * cm).amax(dim=-1)

    # Recent-64 diff correlation
    r64 = min(64, max(1, l - 1))
    c_rec_dif = (
        _safe_abs_corr(dz[:, :1, -r64:], dz[:, 1:, -r64:], m_dif0[:, :, -r64:]) * cm
    ).amax(dim=-1)

    # Causal lead correlations: covariate at (t - lag) predicts target at t!
    c_dif_lead = torch.zeros(b, dtype=torch.float64, device=device)
    c_lvl_lead = torch.zeros(b, dtype=torch.float64, device=device)
    for lag in (1, 2, 4, 8, 16):
        if l - 1 - lag >= 12:
            ml = bof[:, :1, lag:] * bof[:, 1:, :-lag]
            cl = (_safe_abs_corr(dz[:, :1, lag:], dz[:, 1:, :-lag], ml) * cm).amax(
                dim=-1
            )
            c_dif_lead = torch.maximum(c_dif_lead, cl)
        if l - lag >= 12:
            mll = of[:, :1, lag:] * of[:, 1:, :-lag]
            cll = (_safe_abs_corr(z[:, :1, lag:], z[:, 1:, :-lag], mll) * cm).amax(
                dim=-1
            )
            c_lvl_lead = torch.maximum(c_lvl_lead, cll)

    lead_ratio = (c_dif_lead / (c_dif0 + 0.05)).clamp(0.0, 4.0)

    # Covariate tail activity & late covariate level shift (16 steps)
    oc_r32 = of[:, 1:, -r32:]
    nc_r32 = oc_r32.sum(dim=-1, keepdim=True).clamp_min(1.0)
    muc_r32 = (z[:, 1:, -r32:] * oc_r32).sum(dim=-1, keepdim=True) / nc_r32
    sdc_r32 = (
        (
            ((z[:, 1:, -r32:] - muc_r32).square() * oc_r32).sum(dim=-1)
            / nc_r32.squeeze(-1)
        )
        .clamp_min(0.0)
        .sqrt()
    )
    cov_tail_active = (sdc_r32.clamp(0.0, 3.0) * cm).amax(dim=-1)

    r16 = min(16, max(1, l // 2))
    oc_t = of[:, 1:, -r16:]
    oc_b = of[:, 1:, :-r16]
    mu_t = (z[:, 1:, -r16:] * oc_t).sum(dim=-1) / oc_t.sum(dim=-1).clamp_min(1.0)
    mu_b = (z[:, 1:, :-r16] * oc_b).sum(dim=-1) / oc_b.sum(dim=-1).clamp_min(1.0)
    ok_j = (oc_t.sum(dim=-1) >= 4.0) & (oc_b.sum(dim=-1) >= 8.0)
    late_cov_jump = (
        torch.where(ok_j, (mu_t - mu_b).abs().clamp(0.0, 4.0), torch.zeros_like(mu_t))
        * cm
    ).amax(dim=-1)

    feats = torch.stack(
        [
            has_cov,
            log_ncov,
            log_len,
            c_lvl0,
            c_dif0,
            c_dif_lead,
            c_lvl_lead,
            lead_ratio,
            roughness,
            log_snr,
            calm32,
            cov_tail_active,
            late_cov_jump,
            c_rec_dif,
        ],
        dim=-1,
    )
    return feats.float()


@torch.no_grad()
def extract_backtest_feats(
    base_z_cov: torch.Tensor,  # (B, M, 112, Q) where origins[:-1] are backtest origins
    base_z_off: torch.Tensor,  # (B, M, 112, Q)
    anc_loc: torch.Tensor,  # (B, M) float64
    anc_scale: torch.Tensor,  # (B, M) float64
    anc_mase: torch.Tensor,  # (B, M) float64
    x_padded: torch.Tensor,  # (B, L_pad) float64 target
    obs_padded: torch.Tensor,  # (B, L_pad) bool target
    origins: list[int],
    patch_size: int,
    med_idx: int,
) -> torch.Tensor:
    """Compute 4 strictly causal, odd-symmetric multi-origin backtest error features (B, 4)."""
    b = base_z_cov.shape[0]
    device = base_z_cov.device
    l_pad = x_padded.shape[-1]
    if len(origins) <= 1:
        return torch.zeros(b, 4, dtype=torch.float32, device=device)

    ec_sum = torch.zeros(b, dtype=torch.float64, device=device)
    eo_sum = torch.zeros(b, dtype=torch.float64, device=device)
    df_sum = torch.zeros(b, dtype=torch.float64, device=device)
    wt_sum = torch.zeros(b, dtype=torch.float64, device=device)

    for j, s_m in enumerate(origins[:-1]):
        start = s_m * patch_size
        h_avail = min(112, l_pad - start)
        if h_avail < 8:
            continue
        y_true = x_padded[:, start : start + h_avail]
        m_true = obs_padded[:, start : start + h_avail].double()
        n_ok = m_true.sum(dim=-1)
        loc = anc_loc[:, j : j + 1]
        sc = anc_scale[:, j : j + 1].clamp_min(1e-12)
        ms = anc_mase[:, j].clamp_min(1e-12)
        p_cov = (
            torch.sinh(base_z_cov[:, j, :h_avail, med_idx].double().clamp(-12.0, 12.0))
            * sc
            + loc
        )
        p_off = (
            torch.sinh(base_z_off[:, j, :h_avail, med_idx].double().clamp(-12.0, 12.0))
            * sc
            + loc
        )
        ec_j = ((p_cov - y_true).abs() * m_true).sum(dim=-1) / (
            n_ok.clamp_min(1.0) * ms
        )
        eo_j = ((p_off - y_true).abs() * m_true).sum(dim=-1) / (
            n_ok.clamp_min(1.0) * ms
        )
        df_j = ((p_cov - p_off).abs() * m_true).sum(dim=-1) / (n_ok.clamp_min(1.0) * ms)
        valid_j = (n_ok >= 8.0).double()
        ec_sum = ec_sum + ec_j.clamp(0.0, 20.0) * valid_j
        eo_sum = eo_sum + eo_j.clamp(0.0, 20.0) * valid_j
        df_sum = df_sum + df_j.clamp(0.0, 20.0) * valid_j
        wt_sum = wt_sum + valid_j

    has_bt = (wt_sum > 0.5).double()
    den = wt_sum.clamp_min(1.0)
    ec = ec_sum / den
    eo = eo_sum / den
    df = df_sum / den
    log_ratio = torch.log((ec + 0.05) / (eo + 0.05)).clamp(-2.0, 2.0) * has_bt
    diff_norm = ((ec - eo) / (eo + 0.15)).clamp(-2.0, 2.0) * has_bt
    shift_ratio = (df / (eo + 0.15)).clamp(0.0, 3.0) * has_bt
    return torch.stack([has_bt, log_ratio, diff_norm, shift_ratio], dim=-1).float()


class CovTrustGate(nn.Module):
    """Compact ~3.8K-param per-horizon-block covariate trust gate (100% odd-symmetric & scale-invariant)."""

    def __init__(
        self,
        n_blocks: int = 7,
        hidden: int = 64,
        init_w: float = 0.65,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.n_blocks = n_blocks
        # 14 physics + 4 backtest + 7 distribution geometry = 25 features per block!
        self.in_dim = 14 + 4 + 7
        self.norm = nn.LayerNorm(self.in_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        # Zero-init final weights & set bias = logit(init_w) so step 0 == exact fixed linear blend!
        nn.init.zeros_(self.net[-1].weight)
        init_logit = math.log(init_w / (1.0 - init_w))
        nn.init.constant_(self.net[-1].bias, init_logit)

    def forward(
        self,
        phys_feats: torch.Tensor,  # (B, 14)
        bt_feats: torch.Tensor,  # (B, 4)
        z_cov: torch.Tensor,  # (B, 112, Q) asinh space (41 or 9 quantiles)
        z_off: torch.Tensor,  # (B, 112, Q) asinh space
        q_lo_idx: int,
        q_med_idx: int,
        q_hi_idx: int,
    ) -> torch.Tensor:
        """Returns smooth covariate trust weights w of shape (B, 112, 1) in [0, 1]."""
        b, h, q = z_cov.shape
        nb = self.n_blocks
        blk_len = h // nb
        zc = z_cov.float().view(b, nb, blk_len, q)
        zo = z_off.float().view(b, nb, blk_len, q)

        med_c = zc[..., q_med_idx]
        med_o = zo[..., q_med_idx]
        wid_c = (zc[..., q_hi_idx] - zc[..., q_lo_idx]).clamp_min(1e-4)
        wid_o = (zo[..., q_hi_idx] - zo[..., q_lo_idx]).clamp_min(1e-4)

        med_diff = (med_c - med_o).abs().mean(dim=-1).clamp_max(5.0)
        rel_shift = ((med_c - med_o).abs() / (wid_o + 0.05)).mean(dim=-1).clamp_max(5.0)
        w_c_log = torch.log1p(wid_c.mean(dim=-1)).clamp_max(4.0)
        w_o_log = torch.log1p(wid_o.mean(dim=-1)).clamp_max(4.0)
        log_w_ratio = torch.log(
            (wid_c.mean(dim=-1) + 1e-3) / (wid_o.mean(dim=-1) + 1e-3)
        ).clamp(-2.5, 2.5)
        q_l1_diff = (zc - zo).abs().mean(dim=(-1, -2)).clamp_max(5.0)
        blk_pos = torch.linspace(
            0.0, 1.0, nb, device=z_cov.device, dtype=torch.float32
        )[None, :].expand(b, nb)

        dist_feats = torch.stack(
            [med_diff, rel_shift, w_c_log, w_o_log, log_w_ratio, q_l1_diff, blk_pos],
            dim=-1,
        )  # (B, nb, 7)
        case_feats = torch.cat([phys_feats, bt_feats], dim=-1)[:, None, :].expand(
            b, nb, 18
        )
        x_in = self.norm(torch.cat([case_feats, dist_feats], dim=-1))
        w_blk = torch.sigmoid(self.net(x_in))  # (B, nb, 1)
        # If no covariates present (has_cov == 0), force w = 1.0 (exact identity)
        has_cov = (phys_feats[:, 0] > 0.5)[:, None, None]
        w_blk = torch.where(has_cov, w_blk, torch.ones_like(w_blk))
        return w_blk.repeat_interleave(blk_len, dim=1)  # (B, 112, 1)
