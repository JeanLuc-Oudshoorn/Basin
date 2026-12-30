"""Basin-Tiny, third implementation level: the Triton kernels of `basin_tiny_triton.py` replayed from CUDA graphs.

A request (history in, quantiles out) is recorded once per input shape as one CUDA graph: every kernel of the model (the forward of
`basin_tiny_triton.py`, with the part of the copy/trend head that needs the history only running at the same time as the layers, and for
short histories the first of the three model calls running beside the other two), the end of the request, and the reading of the
history from, and the writing of the result to, page-locked host memory by kernels (no transfer of the copy engine). Every later request of that
shape fills the page-locked input buffer, launches the graph (one call instead of about 200 kernel launches) and waits for the result.
A forecast is bit for bit the one of `basin_tiny_triton.py` and so of the research code: a graph replays the very kernels of the eager
forward on the same buffers, and the first replay of every graph is compared with the eager run of the same request (a graph that differs
is not used). See `FULL_LOG.md` for the design, the measurements and what was tried.

Needs an NVIDIA GPU (Linux / WSL2) and the modules `basin_tiny_triton.py` and `basin_tiny_pytorch.py`. Requests that cannot be
replayed (CPU, batches, shapes the Triton kernels do not cover, a shape whose capture failed) run the Triton version.

    model = load_model(ckpt_path, torch.device("cuda"))
    quantiles = forecast_one(model, device, ctx, cov)      # (9, 112), guarded by the history

Not thread safe (one model object per thread, as the Triton version).
"""

from __future__ import annotations

import atexit
import sys
import weakref
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import basin_tiny_pytorch as pt  # noqa: E402
import basin_tiny_triton as tri  # noqa: E402
from basin_tiny_triton import (  # noqa: E402
    _cdiv,
    _cfg,
    _clamp_min,
    _empty,
    _k_calm,
    _k_decode,
    _k_feats,
    _k_gate,
    _k_mix,
    _k_mv1,
    _k_mv2,
    _k_p_q,
    _k_z1,
    _k_z2,
    _kernel,
    _lin,
    _lin_ok,
    _tile_of,
    pattern_forward,
)

_FLOAT_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
_NAN = np.float32(np.nan)
_NO_COV_MASK = np.array(
    [[True, False]]
)  # a request without covariates: one NaN covariate row, masked out


def _is_float_array(a) -> bool:
    return isinstance(a, np.ndarray) and a.dtype in _FLOAT_DTYPES


def _guard_bounds(ctx: np.ndarray):
    """The two bounds of `basin_tiny_pytorch.guard_np` (they depend on the history only, so the host forms them while the GPU runs
    the request): the same float32 operations in the same order."""
    history = np.asarray(ctx, dtype=np.float32)
    finite = np.isfinite(history)
    largest = np.float32(np.finfo(np.float32).max)
    with np.errstate(all="ignore"):
        low = np.where(finite, history, largest).min()
        high = np.where(finite, history, -largest).max()
        spread = high - low
        reach = np.float32(pt.GUARD_REACH)
        lower = low - reach * spread
        upper = high + reach * spread
        lower = np.maximum(lower, np.float32(0)) if low >= 0 else lower
        upper = np.minimum(upper, np.float32(0)) if high <= 0 else upper
        if not finite.any():
            lower, upper = np.float32(-np.inf), np.float32(np.inf)
    return lower, upper


def _guard_apply(q: np.ndarray, lower, upper) -> np.ndarray:
    """`guard_np` for the quantiles q (9, 112) float32 and the bounds of `_guard_bounds`: a new C-contiguous (9, 112) array."""
    bounded = np.empty(q.shape, dtype=np.float32)
    with np.errstate(all="ignore"):
        np.maximum(q, lower, out=bounded)
        np.minimum(bounded, upper, out=bounded)
    return bounded


@triton.jit(do_not_specialize=["N"])
def _k_copy(src_ptr, dst_ptr, N, BLK: tl.constexpr):
    """dst[i] = src[i] for the float32 values i < N (a kernel, where `copy_` between a device tensor and host memory would be a
    transfer of the copy engine)."""
    i = tl.program_id(0) * BLK + tl.arange(0, BLK)
    m = i < N
    tl.store(dst_ptr + i, tl.load(src_ptr + i, mask=m), mask=m)


@triton.jit(do_not_specialize=["LP"])
def _k_f2s(
    cx_ptr,
    cw_ptr,
    xd_ptr,
    obs_ptr,
    m2_ptr,
    da_ptr,
    dc_ptr,
    LP,
    BLK: tl.constexpr,
    BLKC: tl.constexpr,
):
    """`basin_tiny_triton._k_f2` over a grid (row, block of BLK positions) instead of one program per row: the work per position is
    the same, and the running count of valid steps (integers: exact in any order) starts from the count over the positions before
    the block, which each program forms from the observed flags itself. One program per row ran on one SM, whose float64 units are
    few: 13 to 25 us against 2.5 to 10 us."""
    row = tl.program_id(0)
    s0 = tl.program_id(1) * BLK
    i = s0 + tl.arange(0, BLK)
    m = i < LP
    o = row * LP + i
    first = i == 0
    mp = m & (i >= 1)
    cx = tl.load(cx_ptr + o, mask=m, other=0.0)
    cw = tl.load(cw_ptr + o, mask=m, other=0.0)
    cxp = tl.load(cx_ptr + o - 1, mask=mp, other=0.0)
    cwp = tl.load(cw_ptr + o - 1, mask=mp, other=0.0)
    xd = tl.load(xd_ptr + o, mask=m, other=0.0)
    xdp = tl.load(xd_ptr + o - 1, mask=mp, other=0.0)
    ob = tl.load(obs_ptr + o, mask=m, other=0) != 0
    obp = (tl.load(obs_ptr + o - 1, mask=mp, other=0) != 0) & mp
    od = ob.to(tl.float64)
    means = cx / _clamp_min(cw, 1.0)
    shifted = tl.where(first, 0.0, cxp / _clamp_min(cwp, 1.0))
    tl.store(m2_ptr + o, ((xd - shifted) * (xd - means)) * od, mask=m)
    both = ob & obp
    both_d = both.to(tl.float64)
    diffs = tl.where(both, xd - xdp, 0.0)
    tl.store(da_ptr + o, tl.abs(diffs) * both_d, mask=m)
    before = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0)
    for p0 in range(0, s0, BLKC):
        j = p0 + tl.arange(0, BLKC)
        mj = j < s0
        mjp = mj & (j >= 1)
        o1 = tl.load(obs_ptr + row * LP + j, mask=mj, other=0) != 0
        o0 = (tl.load(obs_ptr + row * LP + j - 1, mask=mjp, other=0) != 0) & mjp
        before = before + tl.sum((o1 & o0 & mj).to(tl.int32), axis=0)
    tl.store(dc_ptr + o, tl.cumsum(both_d, axis=0) + before.to(tl.float64), mask=m)


def features_forward_full(model, context: torch.Tensor) -> dict:
    """`basin_tiny_triton.features_forward` with the second kernel (`_k_f2s`) spread over several programs per row and the block of the
    first one fitted to the series; every other line is that function's (full_unit.py features compares the two bit for bit)."""
    cfg = model.cfg
    p = cfg.patch_size
    b, v, l_raw = context.shape
    dev = context.device
    max_len = cfg.max_context_patches * p
    if l_raw > max_len:
        context = context[..., -max_len:]
        l_raw = max_len
    pad = (-l_raw) % p
    lp = l_raw + pad
    n = lp // p
    rows = b * v
    kc = getattr(model, "_feat_k", None)
    if kc is None or kc.device != dev:
        kc = model._feat_k = torch.tensor(
            [1e-12, 1e5, 1e4, 1.0, 0.0, 5.0, 6.0, 1.0 / 3.0, 0.25, 0.125],
            dtype=torch.float64,
            device=dev,
        )
    f64 = torch.float64
    obs = _empty((b, v, lp), dtype=torch.bool, device=dev)
    xd = _empty((b, v, lp), dtype=f64, device=dev)
    xo = _empty((b, v, lp), dtype=f64, device=dev)
    cw = _empty((b, v, lp), dtype=f64, device=dev)
    lsi = _empty((b, v, lp), dtype=torch.int32, device=dev)
    obs8 = obs.view(torch.int8)
    # (a block that fits the series: the scans over the block cost less, the result is exact in any block size)
    _kernel(tri._k_f1, 4, 2, BLK=min(1024, max(32, triton.next_power_of_2(lp))))(
        (rows,),
        context,
        context.stride(0),
        context.stride(1),
        v,
        l_raw,
        pad,
        lp,
        obs8,
        xd,
        xo,
        cw,
        lsi,
    )
    cx = xo.cumsum(dim=-1)
    m2in = _empty((b, v, lp), dtype=f64, device=dev)
    dain = _empty((b, v, lp), dtype=f64, device=dev)
    dc = _empty((b, v, lp), dtype=f64, device=dev)
    _kernel(_k_f2s, 2, 2, BLK=64, BLKC=max(32, triton.next_power_of_2(lp)))(
        (rows, _cdiv(lp, 64)), cx, cw, xd, obs8, m2in, dain, dc, lp
    )
    m2 = m2in.cumsum(dim=-1)
    cda = dain.cumsum(dim=-1)
    args = _empty((b, v, n, 128), dtype=f64, device=dev)
    loc = _empty((b, v, n), dtype=f64, device=dev)
    scale = _empty((b, v, n), dtype=f64, device=dev)
    last = _empty((b, v, n), dtype=f64, device=dev)
    fs = _empty((b, v, n, 5), dtype=torch.float32, device=dev)
    valid = _empty((b, v, n), dtype=torch.bool, device=dev)
    pb = 8
    _kernel(tri._k_f3, 4, 2, PB=pb)(
        (rows, _cdiv(n, pb)),
        cx,
        cw,
        m2,
        cda,
        dc,
        lsi,
        xd,
        obs8,
        kc,
        args,
        loc,
        scale,
        last,
        fs,
        valid.view(torch.int8),
        lp,
        n,
        rows,
    )
    az = torch.asinh(args)
    patches = _empty((b, v, n, 133), dtype=torch.float32, device=dev)
    patches_lo = _empty((b, v, n, 133), dtype=torch.bfloat16, device=dev)
    fs_last_lo = _empty((b, v, 1, 5), dtype=torch.bfloat16, device=dev)
    _kernel(tri._k_f4, 2, 2)(
        (rows * n,), az, xd, obs8, kc, fs, patches, patches_lo, fs_last_lo, lp, n
    )
    return {
        "patches": patches,
        "patches_lo": patches_lo,
        "frame_stats_last_lo": fs_last_lo,
        "frame_stats": fs,
        "ctx_valid": valid,
        "p_loc": loc,
        "p_scale": scale,
        "p_last_val": last,
        "x_padded": xd,
        "obs_padded": obs,
        "n_enc": n,
    }


class _HostAlias:
    """A CUDA array interface over page-locked host memory: with unified addressing a kernel can read and write it directly."""

    def __init__(self, tensor: torch.Tensor):
        self.__cuda_array_interface__ = {
            "data": (tensor.data_ptr(), False),
            "shape": tuple(tensor.shape),
            "typestr": "<f4",
            "version": 2,
            "strides": None,
        }


def _host_alias(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """A CUDA tensor over the memory of the page-locked float32 tensor `tensor` (no copy)."""
    return torch.as_tensor(_HostAlias(tensor), device=device)


class _Entry:
    """One captured request shape: the graph and everything it reads or writes."""

    __slots__ = (
        "graph",
        "kind",
        "host_in",
        "host_in_np",
        "host_up",
        "host_up_np",
        "host_out",
        "host_out_np",
        "vm2",
        "plans",
        "overlap",
        "io_in",
        "io_up",
        "io_out",
        "ok",
        "n_fill",
        "modes",
        "zero",
    )


class FusedHeadFull(tri.FusedHead):
    """`FusedHead.forward` in two parts. `pre` is everything that depends on the history only (the z-space, the coupling of the
    variates, the pattern lookup, the read-outs, the gates and the trends); `post` is what needs the output of the transformer
    (the state, the mixer, the mix and the decode). The code is that of `FusedHead.forward`, cut at the one place where the
    transformer enters; in a graph the two parts of a request run at the same time as the layers."""

    def pre(
        self, x_ctx, obs_ctx, anchor_loc, anchor_scale, var_mask, valid_j_f, device
    ):
        b, v, steps = x_ctx.shape
        p, leads = self.patch, self.leads
        ld = self.ld
        rows = b  # target variate only
        c = self._wconsts(steps, device)
        t = self._tconsts(device)

        # the origin's exact causal asinh space, and the calmness features of the target variate
        k64 = self._k64(device)
        a_cl = _empty((b, v), dtype=torch.float64, device=device)
        arg_z = _empty((b, v, steps), dtype=torch.float64, device=device)
        if anchor_scale.stride() != anchor_loc.stride():
            anchor_scale = anchor_scale.contiguous()
            anchor_loc = anchor_loc.contiguous()
        _kernel(_k_z1, 4, 2, BLK=1024)(
            (b * v, _cdiv(steps, 1024)),
            x_ctx,
            anchor_loc,
            anchor_scale,
            anchor_loc.stride(0),
            anchor_loc.stride(1),
            k64,
            arg_z,
            a_cl,
            steps,
            v,
        )
        asinh_z = torch.asinh(arg_z)
        z_bv = _empty((b, v, steps), dtype=torch.float32, device=device)
        obs_f_bv = _empty((b, v, steps), dtype=torch.float32, device=device)
        obs_u8 = obs_ctx.view(torch.uint8)
        _kernel(_k_z2, 4, 2, BLK=1024)(
            (b * v, _cdiv(steps, 1024)), asinh_z, obs_u8, z_bv, obs_f_bv, steps
        )
        xw, ow, alw, asw = x_ctx[:, 0], obs_ctx[:, 0], anchor_loc[:, 0], a_cl[:, 0]
        calm_feats = _empty((b, 3), dtype=torch.float32, device=device)
        ncp = _empty((b,), dtype=torch.int8, device=device)
        _kernel(_k_calm, 2, 2)(
            (b,), x_ctx, obs_u8, a_cl, k64, calm_feats, ncp, steps, v
        )

        self._mark("  head: z-space, calm")
        w_pair = self._compute_cov_coupling(z_bv, obs_f_bv, var_mask, valid_j_f)
        self._mark("  head: coupling")

        # univariate and recent-gated multivariate exact pattern lookup (asinh space)
        s = steps + 1
        pat = pattern_forward(
            self, z_bv.reshape(b * v, steps), obs_f_bv.reshape(b * v, steps)
        )
        lvl_u = pat.level.view(b, v, s)[:, 0]
        us_u = pat.usable.view(b, v, s)[:, 0]
        bf = torch.bfloat16
        f32 = torch.float32
        # the coupled score rows (relative and extra): two products of batch B each, as in the research code (one
        # product of batch 2B can round differently in the last bits of the bf16 result: found on a batched call)
        relc = _empty((b, v, s), dtype=bf, device=device)
        extc = _empty((b, v, s), dtype=bf, device=device)
        w_lo = _empty((b, 1, v), dtype=bf, device=device)
        wsum = _empty((b,), dtype=f32, device=device)
        _kernel(_k_mv1, 2, 2, NV=_tile_of(v, b), CFGV=_cfg(v, b), BS=512)(
            (b, _cdiv(s, 512)),
            pat.relative,
            pat.extra,
            w_pair,
            relc,
            extc,
            w_lo,
            wsum,
            s,
            v,
        )
        mixed_rel = torch.bmm(w_lo, relc)
        mixed_ext = torch.bmm(w_lo, extc)
        scored = _empty((b, 5, s), dtype=f32, device=device)
        has_mv = _empty((b,), dtype=torch.int8, device=device)
        _kernel(_k_mv2, 2, 2, BS=512)(
            (b, _cdiv(s, 512)),
            pat.relative,
            pat.extra,
            mixed_rel,
            mixed_ext,
            wsum,
            t.level_w5,
            scored,
            has_mv,
            s,
            v,
        )
        sharp = t.sharp5

        self._mark("  head: pattern, scores")
        z_work = z_bv[:, 0]
        obs_f_work = obs_f_bv[:, 0]
        readout_cache = self._prep_readout_cache(z_work, obs_f_work)
        self._mark("  head: readout cache")

        # Two read-outs (3 and 2 candidates), as the research code has them, not one with 5: the sums over the pattern
        # positions (`n_eff`, `mean_score`) are float32 reductions over rows of s = steps + 1 values, and a row longer than
        # 128 values is summed in an order that depends on where it sits in memory (vectorised loads with an alignment
        # prologue), so merging the candidates moves the rows and changes the last bit.
        nu_ = self.n_u_rel
        shared_ro = self._readout_shared(readout_cache, lvl_u, us_u)
        first_ = self._readout_all(
            readout_cache, scored[:, :nu_], lvl_u, us_u, sharp[:nu_], shared_ro
        )
        second_ = self._readout_all(
            readout_cache, scored[:, nu_:], lvl_u, us_u, sharp[nu_:], shared_ro
        )
        valid_raw = first_[4]
        mean_sc_u = first_[
            6
        ]  # (rows, 7, 3): the sharpest univariate candidate is the last one
        self._mark("  head: read-outs")

        # hold-out self-check of the pattern lookup (blocks jitter on i.i.d. noise) and the gates of the analog candidates
        vu = _empty((b, leads), dtype=torch.int8, device=device)
        vmv = _empty((b, leads), dtype=torch.int8, device=device)
        self_check = _empty((b, 2), dtype=f32, device=device)
        n112, cfg112 = _tile_of(self.horizon, b), _cfg(self.horizon, b)
        if steps >= 2 * self.horizon:
            q_sc = steps - self.horizon
            w_sc = _empty((b, 1, 160), dtype=bf, device=device)
            own_sc = _empty((b, 1, 160), dtype=bf, device=device)
            twg_sc = _empty((b, 1, 160), dtype=bf, device=device)
            sums = _empty((b, 2), dtype=f32, device=device)
            _kernel(_k_p_q, 4, 2, CFG=_cfg(160, b), N=_tile_of(160, b))(
                (b,),
                pat.mean,
                pat.seen,
                pat.level,
                c.gidx,
                self.lag_weights,
                w_sc,
                own_sc,
                twg_sc,
                sums,
                steps,
                v,
                q_sc,
            )
            km_u = pat.km.view(b, v, 160, s)[:, 0]
            sq_u = pat.sq.view(b, v, 160, s)[:, 0]
            ft_u = pat.ft.view(b, v, 160, s)[:, 0]
            sh_sc = torch.bmm(w_sc, km_u)
            own_km = torch.bmm(own_sc, km_u)
            t1_sc = torch.bmm(w_sc, sq_u)
            t2_sc = torch.bmm(twg_sc, ft_u)
            _kernel(_k_gate, 4, 2, DO_SC=True, CFG112=cfg112, N112=n112, BS=512)(
                (b,), sh_sc, own_km, t1_sc, t2_sc, sums, pat.level, z_bv, mean_sc_u, ncp, has_mv,
                valid_raw.view(torch.uint8), self_check, vu, vmv, steps, v, q_sc, self.horizon,
            )  # fmt: skip
        else:
            # short context (< 224): only genuinely tight matches (< 0.12)
            _kernel(_k_gate, 4, 2, DO_SC=False, CFG112=cfg112, N112=n112, BS=512)(
                (b,), vu, vu, vu, vu, vu, pat.level, z_bv, mean_sc_u, ncp, has_mv,
                valid_raw.view(torch.uint8), self_check, vu, vmv, steps, v, 0, self.horizon,
            )  # fmt: skip
        valid_u = vu.view(torch.bool)
        valid_mv = vmv.view(torch.bool)

        self._mark("  head: self-check, gates")
        # safe local trends (asinh space)
        tr_paths, tr_conf, valid_tr = self._compute_unchoked_trends(xw, ow, alw, asw)
        self._mark("  head: trends")
        return SimpleNamespace(
            b=b,
            v=v,
            steps=steps,
            rows=rows,
            p=p,
            leads=leads,
            ld=ld,
            t=t,
            device=device,
            anchor_loc=anchor_loc,
            anchor_scale=anchor_scale,
            calm_feats=calm_feats,
            first_=first_,
            second_=second_,
            self_check=self_check,
            tr_paths=tr_paths,
            tr_conf=tr_conf,
            valid_u=valid_u,
            valid_mv=valid_mv,
            valid_tr=valid_tr,
        )

    def post(self, pr, h_origin, base_z_q, h0_lo, final=True):
        b, v, rows, p, leads, ld, t, device = (
            pr.b,
            pr.v,
            pr.rows,
            pr.p,
            pr.leads,
            pr.ld,
            pr.t,
            pr.device,
        )
        anchor_loc, anchor_scale = pr.anchor_loc, pr.anchor_scale
        calm_feats, first_, second_ = pr.calm_feats, pr.first_, pr.second_
        self_check, tr_paths, tr_conf = pr.self_check, pr.tr_paths, pr.tr_conf
        valid_u, valid_mv, valid_tr = pr.valid_u, pr.valid_mv, pr.valid_tr

        # softmax convex mixture of the candidates in asinh space
        if h0_lo is None:
            h0_lo = h_origin[:, :1].reshape(rows, -1).float().to(ld)
        if _lin_ok(h0_lo, self.w_state, self.b_state, False, 16):
            state = _lin(h0_lo, self.w_state, self.b_state, False, 16)
        else:
            state = F.linear(h0_lo, self.w_state, self.b_state)
        feats = _empty((rows, leads, 332), dtype=ld, device=device)
        d_all = _empty((rows, leads, 9, p), dtype=torch.float32, device=device)
        base_q = base_z_q if base_z_q.stride(-1) == 1 else base_z_q.contiguous()
        _kernel(_k_feats, 2, 2)(
            (rows * leads,),
            state,
            t.lead_w,
            base_q,
            base_q.stride(0),
            first_[0],
            first_[1],
            first_[2],
            first_[3],
            second_[0],
            second_[2],
            second_[3],
            tr_paths,
            tr_conf,
            valid_u.view(torch.uint8),
            valid_mv.view(torch.uint8),
            valid_tr.view(torch.uint8),
            self_check,
            calm_feats,
            feats,
            d_all,
        )
        self._mark("  head: state, features")
        h0 = F.silu(F.linear(feats, self.w_m0, self.b_m0))
        logits, nar = self._mixer_out(h0.view(rows * leads, -1), rows * leads)
        fused = _empty((rows, 112, self.n_q), dtype=torch.float32, device=device)
        _kernel(_k_mix, 2, 2)(
            (rows * leads,),
            logits,
            nar,
            d_all,
            valid_u.view(torch.uint8),
            valid_mv.view(torch.uint8),
            valid_tr.view(torch.uint8),
            base_q,
            base_q.stride(0),
            fused,
        )
        self._mark("  head: mixer, mix")
        if not final:
            return torch.cat(
                (fused.view(b, 1, self.horizon, self.n_q), base_z_q[:, 1:]), dim=1
            )
        # the decode of the nine reported quantiles of every variate and the running maximum over them
        q9 = torch.empty((b, v, self.horizon, 9), dtype=torch.float32, device=device)
        n_dec = b * v * self.horizon
        _kernel(_k_decode, 2, 2, BR=64)(
            (_cdiv(n_dec, 64),),
            fused,
            base_q,
            anchor_loc,
            anchor_scale,
            anchor_loc.stride(0),
            anchor_loc.stride(1),
            q9,
            n_dec,
            v,
        )
        return q9


class BasinTinyFull(tri.BasinTinyTriton):
    """`BasinTinyTriton` whose requests are replayed from CUDA graphs (see the module doc string)."""

    use_graphs = True
    zero_copy = False  # set by `prepare`: kernels read the history from, and write the result to, page-locked host memory
    overlap_calls = (
        True  # the first model call of a short history runs beside the other two
    )
    concurrent_head = True  # in a graph, the part of the head that needs the history only runs beside the layers
    graph_cache = 64  # request shapes kept as graphs; when it is full the next new shape drops all of them together (`clear_graphs`)
    # tensors a graph reads are kept alive by the graph entry or by caches that never drop an entry
    _UNBOUNDED = 1 << 30

    def __init__(self, cfg: pt.BasinTinyConfig = pt.BasinTinyConfig()):
        super().__init__(cfg)
        self.surgical_copy.__class__ = FusedHeadFull
        self._conc = False  # the head runs at the same time as the layers (inside a graph capture and its warm-up)
        self._head_stream = None
        self._head_streams = []
        self._call_stream = None

    def prepare(self, device: torch.device, use_bf16: bool = True):
        super().prepare(device, use_bf16)
        self._graphs: OrderedDict = OrderedDict()
        self._bad: dict = {}  # keys that could not be captured -> number of attempts
        self.graph_failures: dict = {}  # key -> why its last capture failed
        self.graph_stats = {
            "replays": 0,
            "captures": 0,
            "plain_captures": 0,
            "fallbacks": 0,
            "dropped": 0,
        }
        self._pool = None
        self._side = None
        self.zero_copy = self.tri and self._probe_zero_copy(device)
        if self.tri:
            self._pool = torch.cuda.graph_pool_handle()
            self._side = torch.cuda.Stream(device)
            self._head_streams = [torch.cuda.Stream(device), torch.cuda.Stream(device)]
            self._head_stream = self._head_streams[1]
            self._call_stream = torch.cuda.Stream(device)
            # A graph holds the addresses of constants that the caches of the model hand out: none of these may drop an entry
            # (the plans of the shapes are held by the graph entries themselves).
            for owner in (self, self.surgical_copy):
                for val in vars(owner).values():
                    if isinstance(val, pt._Cache) and val is not getattr(
                        self, "_tplans", None
                    ):
                        val.limit = self._UNBOUNDED

    def _forward_planned(self, context, var_mask_np, plan_t, b, v, n_enc, s):
        """`BasinTinyTriton._forward_planned` with the part of the head that needs the history only on a second stream, at the
        same time as the embedding and the layers (the two streams meet before the mixer, which needs the transformer)."""
        cfg = self.cfg
        device = context.device
        last_s_steps = n_enc * cfg.patch_size
        if not (
            self._conc
            and self._head_stream is not None
            and self.surgical_copy._triton_ok(last_s_steps, device)
        ):
            return super()._forward_planned(
                context, var_mask_np, plan_t, b, v, n_enc, s
            )
        main = torch.cuda.current_stream()
        side = self._head_stream
        st = self._compute_causal_patch_features(context)
        assert st["n_enc"] == n_enc  # nosec B101
        stat = self._static_for(b, v, n_enc, var_mask_np, device)
        plan = stat.plan
        rows = b * v
        loc_last = st["p_loc"][:, :, -1:][:, :, -1]
        scale_last = st["p_scale"][:, :, -1:][:, :, -1]
        x_enc = self.patch_embed.forward(st["patches_lo"])
        ori_summary = self.origin_stats_proj.forward(st["frame_stats_last_lo"])
        plan_t.embed(
            plan_t.grid_embed,
            x_enc,
            stat.role_emb,
            ori_summary,
            stat.x_dec_base,
            plan_t.x0,
            n_enc,
            s,
        )
        x = plan_t.x0
        plan_t.masks(
            plan_t.grid_masks,
            st["ctx_valid"].view(torch.uint8),
            plan.cs,
            plan_t.bias_buf,
            plan_t.ls,
            plan_t.cnt,
            plan_t.csm,
            rows,
            s,
            n_enc,
            plan_t.sbr,
            plan_t.sbi,
            self._inv_ref,
            self._inv_lref,
        )
        # The head's part that needs the history only starts when the embedding is done and runs beside the layers. It starts after the
        # embedding because the graph dispatched the head's kernels first when both were ready, and a transfer inside the embedding's
        # cuBLAS call (a memset, for some shapes) then waited for 330 us; it is recorded after the layers (nodes recorded first go first).
        forked = torch.cuda.Event()
        forked.record(main)
        c = SimpleNamespace(
            bias=plan_t.bias6,
            vbias=stat.gbias.expand(b * s, 6, v, v),
            cos=plan.cos.view(s, 32),
            sin=plan.sin.view(s, 32),
            ls=plan_t.ls,
            cnt=plan_t.cnt,
            csm=plan_t.csm,
        )
        y = None
        for i in range(len(self.blocks)):
            x, y = tri.block_forward(
                plan_t, self.ta_w[i], self.ga_w.get(i), self.ff_w[i], c, x, y
            )
        plan_t.final_norm(
            plan_t.grid_final,
            x,
            y,
            self.final_w,
            plan_t.h_dec,
            plan_t.hlo,
            plan_t.h0lo,
            st["p_loc"],
            st["p_scale"],
            st["p_last_val"],
            self.surgical_copy._k64(device),
            plan_t.argz,
            plan_t.r_dec,
            s,
            n_enc,
            v,
            self.final_norm.eps,
        )
        z_last64 = torch.asinh(plan_t.argz).view(
            b, v, 1
        )  # float64; the decode rounds it
        base_z_last = tri.decode_forward(self, plan_t.hlo, z_last64, b, v)
        side.wait_event(forked)
        with torch.cuda.stream(side):
            tri._STREAM[0] = side.cuda_stream
            pre = self.surgical_copy.pre(
                st["x_padded"][..., :last_s_steps],
                st["obs_padded"][..., :last_s_steps],
                loc_last,
                scale_last,
                stat.var_mask,
                stat.valid_j_f,
                device,
            )
        tri._STREAM[0] = main.cuda_stream
        main.wait_stream(side)
        return self.surgical_copy.post(pre, None, base_z_last, plan_t.h0lo, final=True)

    def _compute_causal_patch_features(self, context: torch.Tensor):
        # the first Triton launches of a forward that does not go through `_forward_fast` (single-variate requests run the pure
        # forward with the Triton features stage): they have to follow the stream of the caller, not that of a last capture
        tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
        if not self.tri:
            return super()._compute_causal_patch_features(context)
        return features_forward_full(self, context)

    # -----------------------------------------------------------------------------------------------------
    # filling the page-locked input of a graph
    # -----------------------------------------------------------------------------------------------------
    @staticmethod
    def _fill_one_call(
        buf: np.ndarray, ctx: np.ndarray, cov: np.ndarray | None
    ) -> None:
        """buf (2, V, N): the mirror pair [+x, -x] of the history, padded on the left with NaN to the patch grid, as the model
        pads a context itself (the NaN of the pad is the positive one in both rows); the last N steps of a longer history."""
        n = buf.shape[-1]
        ln = min(ctx.shape[0], n)
        pad = n - ln
        if pad:
            buf[:, :, :pad] = _NAN
        buf[0, 0, pad:] = ctx[-ln:]
        if cov is None:
            buf[0, 1:, pad:] = _NAN
        else:
            buf[0, 1:, pad:] = cov[:, -ln:]
        np.negative(buf[0, :, pad:], out=buf[1, :, pad:])

    # -----------------------------------------------------------------------------------------------------
    # capture
    # -----------------------------------------------------------------------------------------------------
    def _make_body(self, ent: _Entry):
        """The device part of one request, as a function without arguments: it reads the page-locked input of `ent` and writes
        the page-locked result of `ent`."""
        amp = tri._AMP[0]
        if amp is None:
            amp = tri._AMP[0] = torch.amp.autocast("cuda", dtype=torch.bfloat16)
        vm2 = ent.vm2
        if ent.kind == "one":

            def body():
                if not ent.zero:
                    ent.io_in.copy_(ent.host_in, non_blocking=True)
                with amp:
                    q2 = self(ent.io_in, vm2)  # (2, V, 112, 9)
                tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
                tri._kernel(tri._k_finish, 2, 2, BR=128)(
                    (tri._cdiv(112, 128),), q2, ent.io_out, 1, q2.shape[1], 112
                )
                if not ent.zero:
                    ent.host_out.copy_(ent.io_out, non_blocking=True)

            return body

        w = pt.UPSAMPLE_W

        def body():  # the three model calls of a short history: `basin_tiny_pytorch.predict_batch` for one request
            if not ent.zero:
                ent.io_in.copy_(ent.host_in, non_blocking=True)
                ent.io_up.copy_(ent.host_up, non_blocking=True)
            pack = ent.io_in
            main = torch.cuda.current_stream()
            first = self._call_stream if ent.overlap else None
            if first is not None:
                started = torch.cuda.Event()
                started.record(main)
            # the chain of the second and third call (the one that decides the time) is recorded first, then the call on the history itself,
            # which does not depend on them and runs beside them
            self._head_stream = self._head_streams[1]
            with amp:
                q1_all = self(ent.io_up, vm2)
            q1 = 0.5 * (q1_all[:1] - q1_all[1:].flip(dims=[-1]))
            q1_true = q1[:, :, 1::2, :]
            med1_true = q1_true[..., 4]
            inp2 = torch.cat([pack[:1], med1_true], dim=-1)
            up2 = pt._upsample_2x_tensor(inp2)
            with amp:
                q2_all = self(torch.cat([up2, -up2], dim=0), vm2)[:, 0]
            q2 = 0.5 * (q2_all[:1] - q2_all[1:].flip(dims=[-1]))
            q2_true = q2[:, 1::2, :]
            if first is not None:
                first.wait_event(started)
                self._head_stream = self._head_streams[0]
            with (
                torch.cuda.stream(first)
                if first is not None
                else torch.cuda.stream(main)
            ):
                with amp:
                    q2h = self(pack, vm2)[:, 0]
                q = 0.5 * (q2h[:1] - q2h[1:].flip(dims=[-1]))
            self._head_stream = self._head_streams[1]
            if first is not None:
                main.wait_stream(first)
            q_up = torch.cat([q1_true[:, 0], q2_true], dim=1)
            q = (1.0 - w) * q + w * q_up
            q = q.cummax(dim=-1).values
            tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
            _kernel(_k_copy, 2, 2, BLK=1024)(
                (_cdiv(q.numel(), 1024),), q, ent.io_out, q.numel()
            )
            if not ent.zero:
                ent.host_out.copy_(ent.io_out, non_blocking=True)

        return body

    def _capture(self, key, ent: _Entry, fill) -> bool:
        """Run the request of `ent` eagerly (shape set-up, calibrations, the self-check of the shape), record it as a graph, and
        compare a replay with the eager run. Returns whether the graph can be used; `ent.host_out` holds the eager result."""
        shapes = self._call_shapes(ent)
        ent.overlap = (
            self.concurrent_head
            and self.overlap_calls
            and ent.kind == "multi"
            and len(set(shapes)) == len(shapes)
            and all(mode == "kernels" for mode in ent.modes)
        )  # calls that share a plan share its buffers: they must not run at the same time
        body = self._make_body(ent)
        side = self._side
        cur = torch.cuda.current_stream()
        side.wait_stream(cur)
        self._conc = self.concurrent_head
        try:
            with torch.cuda.stream(side), torch.inference_mode():
                fill()
                body()
                body()
                side.synchronize()
                eager = ent.host_out.clone()
                # a call that runs the kernels needs its plan (a call that runs plain PyTorch needs nothing)
                if not self._shape_ok(ent):
                    self.graph_failures[key] = "a call has no plan of its kernels"
                    return False
                # the graph addresses the buffers of the shape plans: the entry holds them (the cache of plans drops old ones)
                ent.plans = [
                    self._tplans[k]
                    for k, mode in zip(self._call_shapes(ent), ent.modes)
                    if mode == "kernels"
                ]
                graph = torch.cuda.CUDAGraph()
                before = self._cache_sizes()
                with torch.cuda.graph(graph, pool=self._pool, stream=side):
                    body()
                after = self._cache_sizes()
                if after != before:
                    # something was created while recording (it would live in the memory pool of this graph): not a graph
                    self.graph_failures[key] = (
                        f"caches grew during the capture: {before} -> {after}"
                    )
                    return False
                ent.host_out.zero_()
                graph.replay()
                side.synchronize()
                same = bool(
                    torch.equal(ent.host_out.view(torch.int32), eager.view(torch.int32))
                )
            ent.host_out.copy_(eager)  # the result of the request that made the capture
        except Exception as exc:  # noqa: BLE001 - whatever stops a capture: this shape runs eagerly
            torch.cuda.synchronize()
            self.graph_failures[key] = f"{type(exc).__name__}: {str(exc)[:200]}"
            return False
        finally:
            self._conc = False
            tri._STREAM[0] = (
                cur.cuda_stream
            )  # the Triton launches follow the caller's stream again
            cur.wait_stream(side)
        if not same:
            self.graph_failures[key] = "the replay differs from the eager run"
            return False
        ent.graph = graph
        return True

    def _cache_sizes(self) -> tuple:
        """Sizes of the caches of constants of the model and its head (they must not grow while a graph is recorded)."""
        sc = self.surgical_copy
        return (
            tuple(
                len(c)
                for c in (
                    self._plans,
                    self._kc,
                    self._statics,
                    self._tplans,
                    sc._tc,
                    sc._wc,
                    sc._kc,
                    sc._tk,
                )
            )
            + (len(self._tplans),)
            + tuple(
                sum(len(v) for v in p.arena.pools.values())
                for p in list(self._tplans.values())
            )
        )

    def _probe_zero_copy(self, device: torch.device) -> bool:
        """Whether a kernel can read and write page-locked host memory directly on this system (it can with unified addressing; where
        it cannot, the graphs use staging buffers on the device and transfers of the copy engine, which cost about 150 us here)."""
        try:
            h_in = torch.arange(1024, dtype=torch.float32).pin_memory()
            h_out = torch.zeros(1024, dtype=torch.float32).pin_memory()
            a_in, a_out = _host_alias(h_in, device), _host_alias(h_out, device)
            tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
            _kernel(_k_copy, 2, 2, BLK=1024)((1,), a_in, a_out, 1024)
            torch.cuda.synchronize()
            return bool(torch.equal(h_out, h_in))
        except Exception:  # noqa: BLE001 - no zero copy on this system
            return False

    def _call_shapes(self, ent: _Entry) -> list[tuple[int, int, int]]:
        """(rows, variates, context patches) of every model call of the request of `ent`."""
        return self._shapes_of(ent.kind, ent.io_in.shape)

    def _shapes_of(self, kind: str, shape_in) -> list[tuple[int, int, int]]:
        """(rows, variates, context patches) of every model call of a request of this kind with an input of this shape."""
        b, v, n_hist = shape_in
        lengths = [n_hist]
        if kind == "multi":
            # the upsampled history, and the history with the first forecast appended, upsampled
            lengths = [n_hist, 2 * n_hist - 1, 2 * (n_hist + 56) - 1]
        hist_max = self.cfg.max_context_patches * self.cfg.patch_size
        p = self.cfg.patch_size
        return [(b, v, -(-min(n, hist_max) // p)) for n in lengths]

    def _modes_of(self, kind: str, shape_in, vm2, device) -> list[str]:
        """How every model call of a request runs ("kernels", "hybrid" or "pure", see `BasinTinyTriton._mode`; the first request of
        a shape makes the exactness check of its calls here)."""
        return [
            self._mode(b, v, n_enc, vm2, device)
            for b, v, n_enc in self._shapes_of(kind, shape_in)
        ]

    def _shape_ok(self, ent: _Entry) -> bool:
        """Whether every model call of this request that runs the Triton kernels has its plan in the cache. A call that runs the
        pure PyTorch forward (its shape is not covered, or the kernels do not give plain PyTorch's bits for it on this GPU) is
        recorded as well: the graph replays the very kernels of that forward."""
        for (b, v, n_enc), mode in zip(self._call_shapes(ent), ent.modes):
            if mode == "kernels" and self._tplans.get((b, v, n_enc)) is None:
                return False
        return True

    # -----------------------------------------------------------------------------------------------------
    # requests
    # -----------------------------------------------------------------------------------------------------
    def _graph_entry(self, key):
        ent = self._graphs.get(key)
        if ent is not None:
            self._graphs.move_to_end(key)
        return ent

    def _store(self, key, ent: _Entry):
        self._graphs[key] = ent

    def clear_graphs(self):
        """Drop every graph, their plans and the memory pool at once (when the cache is full, or to free the memory).

        Graphs are never dropped one at a time: destroying a graph and freeing the buffers of its shape while other graphs are
        alive made later replays of those other graphs fail with an illegal memory access in the tests (with the allocator's
        expandable segments on; the cause was not found), whereas dropping all of them together never did."""
        if not self.tri:
            return
        torch.cuda.synchronize()
        n = len(self._graphs)
        entries = list(self._graphs.values())
        self._graphs.clear()
        for ent in entries:  # the graphs first, then what they addressed
            ent.graph = None
        del entries
        self._pool = torch.cuda.graph_pool_handle()
        self._bad.clear()
        self.graph_stats["dropped"] += n
        torch.cuda.synchronize()

    def graph_request(
        self, ctx: np.ndarray, cov: np.ndarray | None, multi: bool
    ) -> np.ndarray | None:
        """(1, 9, 112) float32 quantiles before the guard for one request, or None if the request is not one for a graph.
        ctx (L,), cov (K, L) or None (a request without covariates: one masked NaN covariate row)."""
        found = self._lookup(ctx, cov, multi)
        if found is None:
            return None
        key, v, ent = found
        if ent is not None:
            return self._replay(ent, ctx, cov, multi)
        return self._first(key, ctx, cov, multi, v)

    def forecast_request(
        self, ctx: np.ndarray, cov: np.ndarray | None, multi: bool
    ) -> np.ndarray | None:
        """(9, 112) float32 guarded quantiles for one request (what `basin_tiny_pytorch.forecast_one` returns), or None if the
        request is not one for a graph. The bounds of the guard, which depend on the history only, are formed on the host while
        the GPU runs the request; the result is clamped straight from the page-locked buffer."""
        found = self._lookup(ctx, cov, multi)
        if found is None:
            return None
        key, v, ent = found
        if ent is None:
            q = self._first(key, ctx, cov, multi, v)
            return None if q is None else pt.guard_np(q[0], ctx)
        self._fill(ent, ctx, cov, multi)
        ent.graph.replay()
        try:
            lower, upper = _guard_bounds(ctx)
        finally:  # the request must be finished before its page-locked buffers are used again, whatever happened on the host
            torch.cuda.current_stream().synchronize()
        self.graph_stats["replays"] += 1
        out = ent.host_out_np
        return _guard_apply(out[0].T if multi else out[0], lower, upper)

    def _lookup(self, ctx: np.ndarray, cov: np.ndarray | None, multi: bool):
        """(key, number of variates, graph entry or None) of a request for a graph, or None if it is not one."""
        n_len = ctx.shape[0]
        if (
            not self.use_graphs
            or not self.tri
            or n_len < 2
            or not _is_float_array(ctx)
            or (
                cov is not None
                and (
                    not _is_float_array(cov)
                    or cov.ndim != 2
                    or cov.shape[0] == 0
                    or cov.shape[1] != n_len
                )
            )
        ):
            return None
        k = 0 if cov is None else cov.shape[0]
        v = k + 1 if k else 2
        hist_max = self.cfg.max_context_patches * self.cfg.patch_size
        if multi:
            key = ("multi", n_len, v, cov is None)
        else:
            n_enc = -(-min(n_len, hist_max) // self.cfg.patch_size)
            key = ("one", n_enc, v, cov is None)
        return key, v, self._graph_entry(key)

    def _first(self, key, ctx, cov, multi: bool, v: int) -> np.ndarray | None:
        """The first request of a shape: run it eagerly and record its graph (None if the shape cannot be recorded)."""
        if self._bad.get(key, 0) >= 2:
            return None
        if len(self._graphs) >= self.graph_cache:
            self.clear_graphs()
        return self._build(key, ctx, cov, multi, v)

    def _fill(self, ent: _Entry, ctx, cov, multi: bool):
        if not multi:
            self._fill_one_call(ent.host_in_np, ctx, cov)
            return
        n_len = ctx.shape[0]
        inp = np.empty((1, ent.host_in_np.shape[1], n_len), dtype=np.float32)
        inp[0, 0] = ctx
        if cov is None:
            inp[0, 1:] = _NAN
        else:
            inp[0, 1:] = cov
        np.concatenate([inp, -inp], axis=0, out=ent.host_in_np)
        up = pt._upsample_2x_np(inp)
        np.concatenate([up, -up], axis=0, out=ent.host_up_np)

    def _replay(self, ent: _Entry, ctx, cov, multi: bool) -> np.ndarray:
        self._fill(ent, ctx, cov, multi)
        ent.graph.replay()
        torch.cuda.current_stream().synchronize()
        self.graph_stats["replays"] += 1
        out = ent.host_out_np
        return out.copy() if not multi else out.transpose(0, 2, 1).copy()

    def _build(self, key, ctx, cov, multi: bool, v: int) -> np.ndarray | None:
        device = next(self.parameters()).device
        ent = _Entry()
        ent.kind = "multi" if multi else "one"
        ent.graph = None
        ent.plans = None
        ent.overlap = False
        vm = _NO_COV_MASK if cov is None else None
        ent.vm2 = None if vm is None else np.tile(vm, (2, 1))
        n_len = ctx.shape[0]
        if multi:
            shape_in, shape_up = (2, v, n_len), (2, v, 2 * n_len - 1)
            shape_out = (1, 112, 9)
        else:
            n_pad = key[1] * self.cfg.patch_size
            shape_in, shape_up = (2, v, n_pad), None
            shape_out = (1, 9, 112)
        ent.modes = self._modes_of(ent.kind, shape_in, ent.vm2, device)
        # The kernels read the history from page-locked host memory directly (each value is read once); plain PyTorch reads it many
        # times, so a request with a call that runs it uses a staging buffer on the device and a transfer of the copy engine.
        ent.zero = self.zero_copy and all(mode == "kernels" for mode in ent.modes)
        ent.host_in = torch.empty(shape_in, dtype=torch.float32).pin_memory()
        ent.host_in_np = ent.host_in.numpy()
        if shape_up is not None:
            ent.host_up = torch.empty(shape_up, dtype=torch.float32).pin_memory()
            ent.host_up_np = ent.host_up.numpy()
        else:
            ent.host_up = ent.host_up_np = None
        if ent.zero:
            ent.io_in = _host_alias(ent.host_in, device)
            ent.io_up = (
                None if ent.host_up is None else _host_alias(ent.host_up, device)
            )
        else:  # staging buffers on the device and transfers of the copy engine
            ent.io_in = torch.empty(shape_in, dtype=torch.float32, device=device)
            ent.io_up = (
                None
                if shape_up is None
                else torch.empty(shape_up, dtype=torch.float32, device=device)
            )
        ent.host_out = torch.empty(shape_out, dtype=torch.float32).pin_memory()
        if ent.zero:
            ent.io_out = _host_alias(ent.host_out, device)
        else:
            ent.io_out = torch.empty(shape_out, dtype=torch.float32, device=device)
        ent.host_out_np = ent.host_out.numpy()
        ok = self._capture(key, ent, lambda: self._fill(ent, ctx, cov, multi))
        if not ok:
            self._bad[key] = self._bad.get(key, 0) + 1
            self.graph_stats["fallbacks"] += 1
            return None
        self.graph_stats["captures"] += 1
        if not all(mode == "kernels" for mode in ent.modes):
            self.graph_stats["plain_captures"] += 1  # a graph of plain PyTorch calls
        self._store(key, ent)
        out = ent.host_out_np
        return out.copy() if not multi else out.transpose(0, 2, 1).copy()


def load_model(ckpt_path, device: torch.device) -> BasinTinyFull:
    """Load the champion checkpoint (EMA weights) as an eval-mode model on `device`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # nosec B614 - this project's own checkpoint
    assert ckpt.get("model_version") == "v9", ckpt.get("model_version")  # nosec B101
    model = BasinTinyFull(pt.BasinTinyConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["state_dict"], strict=True)
    model.eval()
    model.prepare(device)
    if model.tri:
        # the graphs are dropped together, before the interpreter tears the CUDA context down
        atexit.register(
            lambda ref=weakref.ref(model): ref() is not None and ref().clear_graphs()
        )
    return model


@torch.inference_mode()
def predict_batch(
    model,
    ctx_np: np.ndarray,  # (B, 1, L) float32
    cov_np: np.ndarray | None,  # (B, K, L) float32 or None
    device: torch.device,
    *,
    var_mask_np: np.ndarray | None = None,
    upsample_max_len: int = pt.UPSAMPLE_MAX_LEN,
    upsample_w: float = pt.UPSAMPLE_W,
    use_bf16: bool = True,
) -> np.ndarray:
    """Quantiles (B, 9, 112) float32, before the guard: `basin_tiny_triton.predict_batch`, with single requests replayed from
    CUDA graphs."""
    b, c, l_len = ctx_np.shape
    if (
        b == 1
        and c == 1
        and use_bf16
        and device.type == "cuda"
        and isinstance(model, BasinTinyFull)
        and model.use_graphs
        and upsample_w == pt.UPSAMPLE_W
        and upsample_max_len in (0, pt.UPSAMPLE_MAX_LEN)
    ):
        multi = upsample_max_len > 0 and l_len <= upsample_max_len
        ctx1 = ctx_np[0, 0]
        if cov_np is None:
            # (the pipeline of the pure version): no covariates and no mask is a single variate, which is not a graph request
            out = None
        elif var_mask_np is None:
            out = model.graph_request(ctx1, cov_np[0], multi)
        elif (
            cov_np.shape[1] == 1
            and np.asarray(var_mask_np).shape == (1, 2)
            and np.array_equal(var_mask_np, _NO_COV_MASK)
            and bool(np.isnan(cov_np).all())
        ):
            out = model.graph_request(ctx1, None, multi)  # a request without covariates
        else:
            out = None
        if out is not None:
            return out
    return tri.predict_batch(
        model,
        ctx_np,
        cov_np,
        device,
        var_mask_np=var_mask_np,
        upsample_max_len=upsample_max_len,
        upsample_w=upsample_w,
        use_bf16=use_bf16,
    )


def forecast_one(
    model, device: torch.device, ctx: np.ndarray, cov: np.ndarray | None
) -> np.ndarray:
    """One request: ctx (L,) float32 (NaN = missing), cov (K, L) float32 or None -> guarded quantiles (9, 112)
    (`basin_tiny_pytorch.forecast_one` through the graphs of this module)."""
    if (
        device.type == "cuda"
        and isinstance(model, BasinTinyFull)
        and model.use_graphs
        and ctx.ndim == 1
    ):
        no_cov = cov is None or cov.shape[0] == 0
        multi = ctx.shape[0] <= pt.UPSAMPLE_MAX_LEN
        q = model.forecast_request(ctx, None if no_cov else cov, multi)
        if q is not None:
            return q
    return tri.forecast_one(model, device, ctx, cov)
