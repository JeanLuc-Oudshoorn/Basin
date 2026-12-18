"""Basin-Tiny with custom Triton kernels: the same forecasts as `basin_tiny_pytorch.py`, bit for bit, on an NVIDIA GPU.

The pure PyTorch version is launch-bound on a GPU (about 1,600 small kernels per forecast, the GPU is idle most of the time).
This version fuses the work of many small operations into few Triton kernels that reproduce the rounding of the PyTorch
operations they replace exactly:

  * element-wise math uses the same formulas and the same libdevice functions (`exp`, `log`, ...), division and square
    root with IEEE rounding, and no fused multiply-add (kernels are compiled with `enable_fp_fusion=False`);
  * a sum is formed in the order of the CUDA reduction kernel (`_tree32` and friends);
  * the bf16 matrix products accumulate in the order of cuBLAS (one accumulator over the whole K range, or the 8 K-slices
    of 128 that cuBLAS uses for some shapes), see `_splitk_rows`.

Everything that is not (yet) a Triton kernel is the code of `basin_tiny_pytorch.py`; the model falls back to it for
configurations the kernels were not verified for.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import basin_tiny_pytorch as pt  # noqa: E402

# re-exported so that the benchmark and test tools can drive this file like the pure PyTorch one
BasinTinyConfig = pt.BasinTinyConfig
guard = pt.guard
guard_np = pt.guard_np
predict_batch = pt.predict_batch
forecast_one = pt.forecast_one

# ---------------------------------------------------------------------------------------------------------
# Launching
# ---------------------------------------------------------------------------------------------------------
_STREAM = [0]  # handle of the stream the kernels run on, refreshed once per forward


class _TK:
    """A Triton kernel with fixed compile-time values, launched through the C launcher of its compiled binary.

    `kernel[grid](...)` of the JIT function costs about 10 us of Python per call, this about 5 us. The integer arguments
    of the kernels are declared `do_not_specialize`, so the binary compiled on the first call serves every value."""

    __slots__ = ("fn", "consts", "warps", "stages", "run", "func", "meta")

    def __init__(self, fn, warps: int = 4, stages: int = 3, **consts):
        self.fn, self.consts, self.warps, self.stages = fn, consts, warps, stages
        self.run = None

    def _compile(self, grid, args):
        ck = self.fn.warmup(
            *args,
            grid=grid,
            num_warps=self.warps,
            num_stages=self.stages,
            enable_fp_fusion=False,
            **self.consts,
        )
        ck._init_handles()
        self.run, self.func, self.meta = ck.run, ck.function, ck.packed_metadata

    def __call__(self, grid, *args):
        if self.run is None:
            self._compile(grid, args)
        gy = grid[1] if len(grid) > 1 else 1
        gz = grid[2] if len(grid) > 2 else 1
        self.run(
            grid[0], gy, gz, _STREAM[0], self.func, self.meta, None, None, None, *args
        )


# ---------------------------------------------------------------------------------------------------------
# Building blocks that reproduce the arithmetic of PyTorch operations
# ---------------------------------------------------------------------------------------------------------
@triton.jit
def _tree32(v):
    """Sum of the 32 lanes of v [R, 32] in the order of the warp-shuffle reduction of the CUDA reduce kernel (measured with
    `reduce_order.py`): lane i takes lane i + 16, then i + 8, 4, 2 and 1, so lane 0 ends with
    ((((v0 + v16) + (v8 + v24)) + ((v4 + v20) + (v12 + v28))) + ...)."""
    v = tl.sum(tl.reshape(v, [v.shape[0], 2, 16]), axis=1)
    v = tl.sum(tl.reshape(v, [v.shape[0], 2, 8]), axis=1)
    v = tl.sum(tl.reshape(v, [v.shape[0], 2, 4]), axis=1)
    v = tl.sum(tl.reshape(v, [v.shape[0], 2, 2]), axis=1)
    return tl.sum(v, axis=1)


def reduce_config(n: int, outputs: int) -> tuple[bool, int, int]:
    """(vectorised, lanes, chunks) of torch's CUDA `sum(-1)` over `outputs` contiguous rows of n values with n a multiple of 4
    (or < 128): the lane count and the number of vectors (or values) each lane adds up. Derived from ReduceConfig in
    ATen/native/cuda/Reduce.cuh and checked against the real kernel for rows of 4 to 2052 values and 1 to 100 outputs
    (emu_sum.py): rows of 128 or more values are read as vectors of 4, the block is up to 512 threads wide, ... see the test."""

    def last_pow2(v: int) -> int:
        p = 1
        while p * 2 <= v:
            p *= 2
        return p

    vec = n >= 128
    dim0 = n // 4 if vec else n
    d0 = last_pow2(dim0) if dim0 < 512 else 512
    d1 = last_pow2(outputs) if outputs < 512 else 512
    bw = min(d0, 32)
    bh = min(d1, 512 // bw)
    bw = min(d0, 512 // bh)
    count = dim0
    chunks = -(-count // bw)
    return vec, bw, chunks


@triton.jit
def _pick(x, axis: tl.constexpr, idx: tl.constexpr, size: tl.constexpr):
    """x[..., idx, ...] along `axis` as a masked sum (the other entries add exact zeros)."""
    if axis == 1:
        sel = tl.arange(0, size)[None, :, None]
    elif axis == 2:
        sel = tl.arange(0, size)[None, None, :]
    return tl.sum(tl.where(sel == idx, x, 0.0), axis=axis)


@triton.jit
def _lsum(x, R: tl.constexpr, K: tl.constexpr, L: tl.constexpr, VEC: tl.constexpr):
    """Sum over the last axis of x [R, K * L * (4 if VEC else 1)] in the order of torch's CUDA reduce kernel for a
    configuration (VEC, L lanes, K chunks per lane) = `reduce_config`: the values are dealt to L lanes (VEC: in vectors of 4,
    chunk k of lane t holding vector k * L + t; otherwise value k * L + t), a lane adds its chunks up in four interleaved
    accumulators (VEC: one per vector element, otherwise chunk k to accumulator k % 4), the accumulators are added in order,
    and the lanes are combined from the far end (lane t + L/2, then L/4, ... 1). Zero-padded entries add exact zeros."""
    if VEC:
        x4 = tl.reshape(x, [R, K, L, 4])
        if K == 1:
            acc = tl.reshape(x4, [R, L, 4])
        else:
            acc = _pick4(x4, 0, K)
            for k in tl.static_range(1, K):
                acc = acc + _pick4(x4, k, K)
        v = _pick(acc, 2, 0, 4)
        v = v + _pick(acc, 2, 1, 4)
        v = v + _pick(acc, 2, 2, 4)
        v = v + _pick(acc, 2, 3, 4)
    else:
        x3 = tl.reshape(x, [R, K, L])
        if K == 1:
            v = tl.reshape(x3, [R, L])
        else:
            a0 = _pick(x3, 1, 0, K)
            if K > 1:
                a1 = _pick(x3, 1, 1, K)
            if K > 2:
                a2 = _pick(x3, 1, 2, K)
            if K > 3:
                a3 = _pick(x3, 1, 3, K)
            for k in tl.static_range(4, K):
                if k % 4 == 0:
                    a0 = a0 + _pick(x3, 1, k, K)
                elif k % 4 == 1:
                    a1 = a1 + _pick(x3, 1, k, K)
                elif k % 4 == 2:
                    a2 = a2 + _pick(x3, 1, k, K)
                else:
                    a3 = a3 + _pick(x3, 1, k, K)
            v = a0 + a1
            if K > 2:
                v = v + a2
            if K > 3:
                v = v + a3
    if L >= 512:
        v = tl.sum(tl.reshape(v, [R, 2, L // 2]), axis=1)
    if L >= 256:
        v = tl.sum(tl.reshape(v, [R, 2, 128]), axis=1)
    if L >= 128:
        v = tl.sum(tl.reshape(v, [R, 2, 64]), axis=1)
    if L >= 64:
        v = tl.sum(tl.reshape(v, [R, 2, 32]), axis=1)
    if L >= 32:
        v = tl.sum(tl.reshape(v, [R, 2, 16]), axis=1)
    if L >= 16:
        v = tl.sum(tl.reshape(v, [R, 2, 8]), axis=1)
    if L >= 8:
        v = tl.sum(tl.reshape(v, [R, 2, 4]), axis=1)
    if L >= 4:
        v = tl.sum(tl.reshape(v, [R, 2, 2]), axis=1)
    if L >= 2:
        v = tl.sum(v, axis=1)
    else:
        v = tl.reshape(v, [R])
    return v


@triton.jit
def _pick4(x4, k: tl.constexpr, size: tl.constexpr):
    """x4[:, k] of a [R, K, L, 4] tensor (a masked sum over the chunk axis)."""
    sel = tl.arange(0, size)[None, :, None, None]
    return tl.sum(tl.where(sel == k, x4, 0.0), axis=1)


@triton.jit
def _silu_bf16(u):
    """F.silu of a bf16 tensor given as float32 values: computed in float32, rounded to bf16 (returned as float32)."""
    s = tl.div_rn(u, 1.0 + libdevice.exp(-u))
    return s.to(tl.bfloat16).to(tl.float32)


# ---------------------------------------------------------------------------------------------------------
# Feed-forward block: x + W3 (gate * silu(up)),  [gate | up] = W12 (rmsnorm(x) * w)
# ---------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------
# Time attention: rmsnorm + [q | k | v | gate] projection, q/k norm + RoPE + length scale + value residual, attention
# (PyTorch's memory-efficient kernel, called directly), gated output projection + residual
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["M", "S", "eps"])
def _k_qkv_prep(
    qg_ptr,
    cos_ptr,
    sin_ptr,
    ls_ptr,
    qkw_ptr,
    alpha_ptr,
    oma_ptr,
    vfirst_ptr,
    out_ptr,
    vout_ptr,
    M,
    S,
    eps,
    LAYER0: tl.constexpr,
    BR: tl.constexpr,
):
    """From the [q | k | v | gate] projection qg (M, 1536) bf16 to q, k, v (3, M, 384) bf16 in (row, head, channel) order:
    q, k: RMSNorm per head (rounded to bf16), times the weight, partial RoPE on the first 32 channels, q times the length
          scale of its token, rounded to bf16;
    v:    layer 0 unchanged, later layers bf16(bf16((1 - a) * v) + bf16(a * v_first)) with a the layer's per-head gate."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kind = pid_h // 6
    h = pid_h % 6
    rm = pid_m * BR + tl.arange(0, BR)
    mm = rm < M
    c = tl.arange(0, 64)
    base_in = qg_ptr + rm[:, None] * 1536 + kind * 384 + h * 64
    out_base = out_ptr + kind * M * 384 + rm[:, None] * 384 + h * 64
    if kind < 2:
        t = tl.arange(0, 32)
        a0 = tl.load(base_in + t[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        a1 = tl.load(base_in + 32 + t[None, :], mask=mm[:, None], other=0.0).to(
            tl.float32
        )
        ss = _tree32(a0 * a0 + a1 * a1)
        rms = tl.rsqrt(ss * 0.015625 + eps)
        w = tl.load(qkw_ptr + kind * 64 + c)
        f = tl.load(base_in + c[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        z = (f * rms[:, None]).to(tl.bfloat16).to(tl.float32) * w[None, :]
        cp = tl.where(c < 32, (c + 16) % 32, c)
        fp = tl.load(base_in + cp[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        wp = tl.load(qkw_ptr + kind * 64 + cp)
        zp = (fp * rms[:, None]).to(tl.bfloat16).to(tl.float32) * wp[None, :]
        srow = rm % S
        rmask = mm[:, None] & (c[None, :] < 32)
        cs = tl.load(cos_ptr + srow[:, None] * 32 + c[None, :], mask=rmask, other=0.0)
        sn = tl.load(sin_ptr + srow[:, None] * 32 + c[None, :], mask=rmask, other=0.0)
        val = tl.where(c[None, :] < 32, z * cs + zp * sn, z)
        if kind == 0:
            ls = tl.load(ls_ptr + rm, mask=mm, other=1.0)
            val = val * ls[:, None]
        tl.store(out_base + c[None, :], val.to(tl.bfloat16), mask=mm[:, None])
    else:
        v = tl.load(base_in + c[None, :], mask=mm[:, None], other=0.0)
        vout = vout_ptr + rm[:, None] * 384 + h * 64
        if LAYER0:
            tl.store(vout + c[None, :], v, mask=mm[:, None])
        else:
            a = tl.load(alpha_ptr + h)
            o = tl.load(oma_ptr + h)
            vf = tl.load(
                vfirst_ptr + rm[:, None] * 384 + h * 64 + c[None, :],
                mask=mm[:, None],
                other=0.0,
            ).to(tl.float32)
            t1 = (v.to(tl.float32) * o).to(tl.bfloat16).to(tl.float32)
            t2 = (a * vf).to(tl.bfloat16).to(tl.float32)
            tl.store(vout + c[None, :], (t1 + t2).to(tl.bfloat16), mask=mm[:, None])


def _splitk_rows(m: int) -> bool:
    """Rows for which cuBLAS computes the K = 992 product in eight bf16-rounded slices of 128 (RTX 5070, cuBLAS of torch
    2.12 + CUDA 13; measured by `triton_unit.py`, which re-checks it)."""
    return 17 <= m <= 48


_KERNELS: dict = {}


def _kernel(fn, warps: int, stages: int, **consts) -> _TK:
    """The launcher of `fn` for these compile-time values (compiled on first use)."""
    key = (fn, warps, stages, tuple(sorted(consts.items())))
    k = _KERNELS.get(key)
    if k is None:
        k = _KERNELS[key] = _TK(fn, warps, stages, **consts)
    return k


class TimeAttnWeights:
    """The weights of one time-attention layer in the layouts the kernels read."""

    def __init__(self, ta, layer_idx: int):
        self.layer0 = layer_idx == 0
        self.eps = ta.eps
        self.norm_w = ta.norm_w.contiguous()
        self.qkvg_w = ta.qkvg_w.contiguous()  # (1536, 384) bf16
        self.out_w = ta.out_w.contiguous()  # (384, 384) bf16
        self.qk_w = ta.qk_w.reshape(2, 64).contiguous()  # (2, 64) fp32
        if self.layer0:
            self.alpha = self.oma = self.qk_w  # unused
        else:
            self.alpha = ta.alpha.reshape(6).float().contiguous()
            self.oma = ta.one_minus_alpha.reshape(6).float().contiguous()


# ---------------------------------------------------------------------------------------------------------
# Group attention (attention over the variates of one token with the causal SeriesPhase rotation)
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["R", "N", "S", "eps"])
def _k_phase_in(x_ptr, y_ptr, R, N, S, eps, LANES64: tl.constexpr, BM: tl.constexpr):
    """y[i] = x_enc[i] * rsqrt(mean(x_enc[i]^2) + eps) for the encoder tokens i = (b, v, n) of x (B, V, S, 384)."""
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = i < R
    xr = (i // N) * S + (i % N)
    xp = x_ptr + xr * 384
    rstd = tl.rsqrt(
        _sumsq_xy(xp, xp, mm, BM, False, LANES64) * 0.0026041667442768812 + eps
    )
    c = tl.arange(0, 128)
    for k in range(0, 384, 128):
        xt = tl.load(
            x_ptr + xr[:, None] * 384 + (k + c)[None, :], mask=mm[:, None], other=0.0
        )
        tl.store(
            y_ptr + i[:, None] * 384 + (k + c)[None, :],
            xt * rstd[:, None],
            mask=mm[:, None],
        )


@triton.jit(do_not_specialize=["B", "V", "N", "S"])
def _k_phase(u_ptr, csm_ptr, cnt_ptr, ph_ptr, B, V, N, S):
    """The causal (cos, sin) of every token for one (batch, variate, head): the running sum over the encoder patches of
    u * (cos, -sin)(clock), divided by the running count, +1 on the real part, normalised; pairs that are not turned keep (1, 0).
    ph[b, token, head, variate, {cos, sin}, 32]; the decoder tokens take the phase of the last encoder patch."""
    pid = tl.program_id(0)
    h = pid % 6
    bv = pid // 6
    v = bv % V
    b = bv // V
    c = tl.arange(0, 32)
    turned = (c % 2) == 1
    cum_re = tl.zeros((32,), dtype=tl.float32)
    cum_im = tl.zeros((32,), dtype=tl.float32)
    for i in range(0, N):
        u = tl.load(u_ptr + (bv * N + i) * 6 + h)
        cre = tl.load(csm_ptr + (bv * N + i) * 32 + c)
        cim = tl.load(csm_ptr + ((B * V + bv) * N + i) * 32 + c)
        cum_re = cum_re + u * cre
        cum_im = cum_im + u * cim
        cnt = tl.load(cnt_ptr + bv * N + i)
        ri_re = tl.div_rn(cum_re, cnt) + 1.0
        ri_im = tl.div_rn(cum_im, cnt)
        r2 = ri_re * ri_re + ri_im * ri_im
        inv = tl.rsqrt(tl.where(r2 < 1e-12, 1e-12, r2))
        cos_v = tl.where((r2 > 0) & turned, ri_re * inv, 1.0)
        sin_v = tl.where(turned, ri_im * inv, 0.0)
        base = (((b * S + i) * 6 + h) * V + v) * 64
        tl.store(ph_ptr + base + c, cos_v)
        tl.store(ph_ptr + base + 32 + c, sin_v)
        if i == N - 1:
            for t in range(N, S):
                base = (((b * S + t) * 6 + h) * V + v) * 64
                tl.store(ph_ptr + base + c, cos_v)
                tl.store(ph_ptr + base + 32 + c, sin_v)


@triton.jit(do_not_specialize=["M", "V", "eps"])
def _k_group_prep(qg_ptr, ph_ptr, qkw_ptr, out_ptr, M, V, eps, BR: tl.constexpr):
    """q and k of the group attention (M, 384) bf16 from the projection qg (M, 1536): RMSNorm per head (rounded to bf16), times
    the weight, rotated by the phase of its token / head / variate (both halves of the 64 channels use the 32 phases)."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kind = pid_h // 6
    h = pid_h % 6
    rm = pid_m * BR + tl.arange(0, BR)
    mm = rm < M
    c = tl.arange(0, 64)
    base_in = qg_ptr + rm[:, None] * 1536 + kind * 384 + h * 64
    t = tl.arange(0, 32)
    a0 = tl.load(base_in + t[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    a1 = tl.load(base_in + 32 + t[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    ss = _tree32(a0 * a0 + a1 * a1)
    rms = tl.rsqrt(ss * 0.015625 + eps)
    w = tl.load(qkw_ptr + kind * 64 + c)
    f = tl.load(base_in + c[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    z = (f * rms[:, None]).to(tl.bfloat16).to(tl.float32) * w[None, :]
    cp = (c + 32) % 64
    fp = tl.load(base_in + cp[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    wp = tl.load(qkw_ptr + kind * 64 + cp)
    zp = (fp * rms[:, None]).to(tl.bfloat16).to(tl.float32) * wp[None, :]
    zp = tl.where(c[None, :] < 32, -zp, zp)
    pbase = ph_ptr + (((rm // V) * 6 + h) * V + (rm % V)) * 64
    cs = tl.load(pbase[:, None] + (c % 32)[None, :], mask=mm[:, None], other=0.0)
    sn = tl.load(pbase[:, None] + 32 + (c % 32)[None, :], mask=mm[:, None], other=0.0)
    val = z * cs + zp * sn
    tl.store(
        out_ptr + kind * M * 384 + rm[:, None] * 384 + h * 64 + c[None, :],
        val.to(tl.bfloat16),
        mask=mm[:, None],
    )


class GroupAttnWeights:
    """The weights of one group-attention layer in the layouts the kernels read."""

    def __init__(self, ga):
        self.eps = ga.eps
        self.norm_w = ga.norm_w.contiguous()
        self.qkvg_w = ga.qkvg_w.contiguous()
        self.out_w = ga.out_w.contiguous()
        self.qk_w = ga.qk_w.reshape(2, 64).contiguous()
        self.signal32 = ga.signal32.contiguous()  # (6, 384) float32


# ---------------------------------------------------------------------------------------------------------
# Layers: small kernels (residual add + norm, plain projections). A projection with the norm in its prologue recomputed
# the statistics of its rows in every output tile (8 to 150 us); a norm kernel of its own takes 2 us and the projection
# 2 to 17 us.
# ---------------------------------------------------------------------------------------------------------
@triton.jit
def _grow(r, V, S, MAP: tl.constexpr):
    """Row of the (batch, token, variate)-ordered matrices of the group attention for row r of the (batch, variate,
    token)-ordered residual stream (MAP), or r itself."""
    if MAP:
        rem = r % (V * S)
        return (r // (V * S) * S + rem % S) * V + rem // S
    else:
        return r


@triton.jit
def _ldxy(xp, yp, m2, off, HAS_Y: tl.constexpr):
    """float32 x (+ float(y) when HAS_Y) at element offsets `off` of the rows xp / yp."""
    x = tl.load(xp[:, None] + off, mask=m2, other=0.0)
    if HAS_Y:
        x = x + tl.load(yp[:, None] + off, mask=m2, other=0.0).to(tl.float32)
    return x


@triton.jit
def _sumsq_xy(xp, yp, mm, BM: tl.constexpr, HAS_Y: tl.constexpr, LANES64: tl.constexpr):
    """Sum of squares of rows of 384 values x (+ y) in the order of torch's `pow(2).mean(-1)` (see `_sumsq384`)."""
    if LANES64:
        t = tl.arange(0, 64)
        m2 = mm[:, None] & (t < 32)[None, :]
        for j in tl.static_range(4):
            a0 = _ldxy(xp, yp, mm[:, None], 4 * t[None, :] + j, HAS_Y)
            a1 = _ldxy(xp, yp, m2, 4 * (t[None, :] + 64) + j, HAS_Y)
            sj = a0 * a0 + a1 * a1
            if j == 0:
                total = sj
            else:
                total = total + sj
        return _tree32(tl.sum(tl.reshape(total, [BM, 2, 32]), axis=1))
    else:
        t = tl.arange(0, 32)
        for j in tl.static_range(4):
            a0 = _ldxy(xp, yp, mm[:, None], 4 * t[None, :] + j, HAS_Y)
            a1 = _ldxy(xp, yp, mm[:, None], 128 + 4 * t[None, :] + j, HAS_Y)
            a2 = _ldxy(xp, yp, mm[:, None], 256 + 4 * t[None, :] + j, HAS_Y)
            sj = (a0 * a0 + a1 * a1) + a2 * a2
            if j == 0:
                total = sj
            else:
                total = total + sj
        return _tree32(total)


@triton.jit(do_not_specialize=["M", "V", "S", "eps"])
def _k_add_norm(
    x_ptr,
    y_ptr,
    nw_ptr,
    xo_ptr,
    h_ptr,
    M,
    V,
    S,
    eps,
    HAS_Y: tl.constexpr,
    YG: tl.constexpr,
    HG: tl.constexpr,
    STORE_X: tl.constexpr,
    LANES64: tl.constexpr,
    BM: tl.constexpr,
):
    """For the rows r of x (B, V, S, 384) float32: x1 = x + float(y) (y bf16, row `_grow(r)` if YG), stored to xo (STORE_X),
    and h = bf16((x1 * rsqrt(mean(x1^2) + eps)) * norm_w) stored to row `_grow(r)` of h (HG)."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = r < M
    xp = x_ptr + r * 384
    yp = y_ptr + _grow(r, V, S, YG) * 384
    ss = _sumsq_xy(xp, yp, mm, BM, HAS_Y, LANES64)
    rstd = tl.rsqrt(ss * 0.0026041667442768812 + eps)
    hr = _grow(r, V, S, HG)
    c = tl.arange(0, 128)
    for k in range(0, 384, 128):
        off = (k + c)[None, :]
        x1 = _ldxy(xp, yp, mm[:, None], off, HAS_Y)
        if STORE_X:
            tl.store(xo_ptr + r[:, None] * 384 + off, x1, mask=mm[:, None])
        wn = tl.load(nw_ptr + k + c)
        h = ((x1 * rstd[:, None]) * wn[None, :]).to(tl.bfloat16)
        tl.store(h_ptr + hr[:, None] * 384 + off, h, mask=mm[:, None])


@triton.jit(do_not_specialize=["M"])
def _k_gemm(
    a_ptr,
    w_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """out = bf16(a @ W^T) for a (M, K) bf16, W (N, K) bf16: one fp32 accumulator over K in order, as cuBLAS does it."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(w_ptr + rn[:, None] * K + rk[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(
        out_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None]
    )


@triton.jit(do_not_specialize=["M"])
def _k_gate_gemm(
    att_ptr,
    qg_ptr,
    w_ptr,
    out_ptr,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """out = bf16(gated @ Wout^T), gated = bf16(attended * bf16(sigmoid(gate))), gate = qg[:, 1152:1536] (K = N = 384)."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, 384, BK):
        rk = k + tl.arange(0, BK)
        att = tl.load(
            att_ptr + rm[:, None] * 384 + rk[None, :], mask=mm[:, None], other=0.0
        ).to(tl.float32)
        g = tl.load(
            qg_ptr + rm[:, None] * 1536 + 1152 + rk[None, :],
            mask=mm[:, None],
            other=0.0,
        ).to(tl.float32)
        sg = tl.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
        a = (att * sg).to(tl.bfloat16)
        b = tl.load(w_ptr + rn[:, None] * 384 + rk[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(
        out_ptr + rm[:, None] * 384 + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None]
    )


@triton.jit(do_not_specialize=["M"])
def _k_up_swiglu(
    a_ptr,
    w_ptr,
    out_ptr,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """out[m, j] = bf16(gate * bf16(silu(up))) with gate = bf16(a @ W12[j]), up = bf16(a @ W12[992 + j]); K = 384."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    rj = tl.program_id(1) * BN + tl.arange(0, BN)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, 384, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(
            a_ptr + rm[:, None] * 384 + rk[None, :], mask=mm[:, None], other=0.0
        )
        bg = tl.load(w_ptr + rj[:, None] * 384 + rk[None, :])
        bu = tl.load(w_ptr + (rj[:, None] + 992) * 384 + rk[None, :])
        acc_g = tl.dot(a, tl.trans(bg), acc_g)
        acc_u = tl.dot(a, tl.trans(bu), acc_u)
    g = acc_g.to(tl.bfloat16).to(tl.float32)
    s = _silu_bf16(acc_u.to(tl.bfloat16).to(tl.float32))
    tl.store(
        out_ptr + rm[:, None] * 992 + rj[None, :],
        (g * s).to(tl.bfloat16),
        mask=mm[:, None],
    )


@triton.jit(do_not_specialize=["M"])
def _k_down(
    a_ptr,
    w_ptr,
    out_ptr,
    M,
    SPLITK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """out = bf16(a @ W3^T), K = 992, N = 384. With SPLITK the sum is formed the way cuBLAS does for 17 to 48 rows: eight
    K-slices of 128 (the last one 96), each rounded to bf16, added in order in float32, rounded to bf16 once more."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    if SPLITK:
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for c in tl.static_range(8):
            k_end = c * 128 + 128
            if c == 7:
                k_end = 992
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k in range(c * 128, k_end, BK):
                rk = k + tl.arange(0, BK)
                a = tl.load(
                    a_ptr + rm[:, None] * 992 + rk[None, :], mask=mm[:, None], other=0.0
                )
                b = tl.load(w_ptr + rn[:, None] * 992 + rk[None, :])
                acc = tl.dot(a, tl.trans(b), acc)
            p = acc.to(tl.bfloat16).to(tl.float32)
            if c == 0:
                total = p
            else:
                total = total + p
        y = total.to(tl.bfloat16)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, 992, BK):
            rk = k + tl.arange(0, BK)
            a = tl.load(
                a_ptr + rm[:, None] * 992 + rk[None, :], mask=mm[:, None], other=0.0
            )
            b = tl.load(w_ptr + rn[:, None] * 992 + rk[None, :])
            acc = tl.dot(a, tl.trans(b), acc)
        y = acc.to(tl.bfloat16)
    tl.store(out_ptr + rm[:, None] * 384 + rn[None, :], y, mask=mm[:, None])


@triton.jit(do_not_specialize=["R", "S", "NE", "eps"])
def _k_final_norm(
    x_ptr,
    y_ptr,
    fw_ptr,
    out_ptr,
    R,
    S,
    NE,
    eps,
    HP: tl.constexpr,
    LANES64: tl.constexpr,
    BM: tl.constexpr,
):
    """The decoder tokens of x + y (token NE .. NE + HP - 1 of every sequence of S): out = (x1 * rsqrt(mean(x1^2) + eps)) *
    final_norm_w in float32, rows ordered (sequence, token)."""
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = i < R
    xr = (i // HP) * S + NE + (i % HP)
    xp = x_ptr + xr * 384
    yp = y_ptr + xr * 384
    ss = _sumsq_xy(xp, yp, mm, BM, True, LANES64)
    rstd = tl.rsqrt(ss * 0.0026041667442768812 + eps)
    c = tl.arange(0, 128)
    for k in range(0, 384, 128):
        off = (k + c)[None, :]
        x1 = _ldxy(xp, yp, mm[:, None], off, True)
        fw = tl.load(fw_ptr + k + c)
        tl.store(
            out_ptr + i[:, None] * 384 + off,
            (x1 * rstd[:, None]) * fw[None, :],
            mask=mm[:, None],
        )


class FfnWeights:
    def __init__(self, ffn):
        self.eps = ffn.eps
        self.norm_w = ffn.norm_w.contiguous()
        self.w12_w = ffn.w12_w.contiguous()  # (1984, 384) bf16: [gate; up]
        self.w3_w = ffn.w3_w.contiguous()  # (384, 992) bf16


def _tiles(m: int) -> tuple[int, int]:
    """(BM, warps) of the projection kernels for m rows."""
    return (16, 4) if m <= 128 else ((32, 4) if m <= 400 else (64, 4))


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def make_plan(b: int, v: int, n_enc: int, hp: int, device) -> SimpleNamespace:
    """Everything the layer kernels need that depends only on the shape (batch, variates, context patches): the launchers with
    their compile-time values, the launch grids and the intermediate buffers, which the layers reuse one after the other (the
    kernels of a stream run in order, so a buffer can be written again once its last reader has been queued)."""
    s = n_enc + hp
    m = b * v * s
    bm, wp = _tiles(m)
    r_in = b * v * n_enc
    f32, bf = torch.float32, torch.bfloat16

    def buf(*shape, dtype=bf):
        return torch.empty(shape, dtype=dtype, device=device)

    p = SimpleNamespace(b=b, v=v, s=s, m=m, n_enc=n_enc, hp=hp)
    nm = _cdiv(m, 8)
    p.add_norm_first = _kernel(
        _k_add_norm,
        2,
        2,
        HAS_Y=False,
        YG=False,
        HG=False,
        STORE_X=False,
        LANES64=m < 16,
        BM=8,
    )
    p.add_norm = _kernel(
        _k_add_norm,
        2,
        2,
        HAS_Y=True,
        YG=False,
        HG=False,
        STORE_X=True,
        LANES64=m < 16,
        BM=8,
    )
    p.add_norm_to_group = _kernel(
        _k_add_norm,
        2,
        2,
        HAS_Y=True,
        YG=False,
        HG=True,
        STORE_X=True,
        LANES64=m < 16,
        BM=8,
    )
    p.add_norm_from_group = _kernel(
        _k_add_norm,
        2,
        2,
        HAS_Y=True,
        YG=True,
        HG=False,
        STORE_X=True,
        LANES64=m < 16,
        BM=8,
    )
    p.grid_norm = (nm,)
    gm = _cdiv(m, bm)
    p.gemm_qkvg = _kernel(_k_gemm, wp, 3, N=1536, K=384, BM=bm, BN=64, BK=64)
    p.grid_qkvg = (gm, 1536 // 64)
    p.prep0 = _kernel(_k_qkv_prep, 4, 3, LAYER0=True, BR=16)
    p.prep = _kernel(_k_qkv_prep, 4, 3, LAYER0=False, BR=16)
    p.grid_prep = (_cdiv(m, 16), 18)
    p.gate_gemm = _kernel(_k_gate_gemm, wp, 3, BM=bm, BN=64, BK=64)
    p.grid_out = (gm, 384 // 64)
    p.up = _kernel(_k_up_swiglu, wp, 3, BM=bm, BN=32, BK=64)
    p.grid_up = (gm, 992 // 32)
    p.down = _kernel(_k_down, wp, 3, SPLITK=_splitk_rows(m), BM=bm, BN=64, BK=32)
    p.grid_down = (gm, 384 // 64)
    p.phase_in = _kernel(_k_phase_in, 4, 3, LANES64=r_in < 16, BM=16)
    p.grid_phase_in = (_cdiv(r_in, 16),)
    p.phase = _kernel(_k_phase, 2, 2)
    p.grid_phase = (b * v * 6,)
    p.group_prep = _kernel(_k_group_prep, 4, 3, BR=16)
    p.grid_gprep = (_cdiv(m, 16), 12)
    r_dec = b * v * hp
    p.r_dec = r_dec
    p.final_norm = _kernel(_k_final_norm, 2, 2, HP=hp, LANES64=r_dec < 16, BM=8)
    p.grid_final = (_cdiv(r_dec, 8),)
    # buffers
    p.xa, p.xb, p.xc = (
        torch.empty((b, v, s, 384), dtype=f32, device=device) for _ in range(3)
    )
    p.h, p.hg, p.hf = buf(m, 384), buf(m, 384), buf(m, 384)
    p.qg, p.qgg = buf(m, 1536), buf(m, 1536)
    p.qkv, p.qk = buf(3, m, 384), buf(2, m, 384)
    p.ya, p.yg, p.yf = buf(m, 384), buf(m, 384), buf(m, 384)
    p.sw = buf(m, 992)
    p.yin = buf(r_in, 384, dtype=f32)
    p.ph = buf(b * s * 6 * v * 64, dtype=f32)
    p.vfirst = buf(m, 384)
    p.h_dec = buf(r_dec, 384, dtype=f32)
    p.q4 = p.qkv[0].view(b * v, s, 6, 64)
    p.k4 = p.qkv[1].view(b * v, s, 6, 64)
    p.v4 = p.qkv[2].view(b * v, s, 6, 64)
    p.v4_first = p.vfirst.view(b * v, s, 6, 64)
    p.vplane = p.qkv[2]
    p.r_in = r_in
    p.q4g = p.qk[0].view(b * s, v, 6, 64)
    p.k4g = p.qk[1].view(b * s, v, 6, 64)
    p.v4g = p.qgg[:, 768:1152].view(b * s, v, 6, 64)
    p.yin4 = p.yin.view(b, v, n_enc, 384)
    return p


def block_forward(p, tw: TimeAttnWeights, gw, fw: FfnWeights, c, x, y_prev):
    """One block of x (b, v, s, 384) float32 + y_prev (m, 384) bf16 (the output of the previous block is x + y; None for the
    first block). Returns (x2, y) with the output of this block x2 + y."""
    m, v, s = p.m, p.v, p.s
    # residual add of the previous block, norm of this attention layer
    if y_prev is None:
        x1 = x
        p.add_norm_first(p.grid_norm, x, x, tw.norm_w, x, p.h, m, v, s, tw.eps)
    else:
        x1 = p.xb
        p.add_norm(p.grid_norm, x, y_prev, tw.norm_w, x1, p.h, m, v, s, tw.eps)
    qg = p.qg
    p.gemm_qkvg(p.grid_qkvg, p.h, tw.qkvg_w, qg, m)
    if tw.layer0:
        p.prep0(
            p.grid_prep,
            qg,
            c.cos,
            c.sin,
            c.ls,
            tw.qk_w,
            tw.alpha,
            tw.oma,
            p.vfirst,
            p.qkv,
            p.vfirst,
            m,
            s,
            tw.eps,
        )
        v4 = p.v4_first
    else:
        p.prep(
            p.grid_prep,
            qg,
            c.cos,
            c.sin,
            c.ls,
            tw.qk_w,
            tw.alpha,
            tw.oma,
            p.vfirst,
            p.qkv,
            p.vplane,
            m,
            s,
            tw.eps,
        )
        v4 = p.v4
    att = torch.ops.aten._efficient_attention_forward(
        p.q4, p.k4, v4, c.bias, None, None, None, None, 0.0, 0, False
    )[0]
    p.gate_gemm(p.grid_out, att, qg, tw.out_w, p.ya, m)
    x2 = p.xa
    if gw is None:
        p.add_norm(p.grid_norm, x1, p.ya, fw.norm_w, x2, p.hf, m, v, s, fw.eps)
    else:
        x1g = p.xc
        p.add_norm_to_group(
            p.grid_norm, x1, p.ya, gw.norm_w, x1g, p.hg, m, v, s, gw.eps
        )
        p.phase_in(p.grid_phase_in, x1g, p.yin, p.r_in, p.n_enc, s, gw.eps)
        with torch.autocast(
            "cuda", enabled=False
        ):  # a float32 product, as in the PyTorch version
            u = torch.einsum("bvnd,hd->bvnh", p.yin4, gw.signal32)
        p.phase(p.grid_phase, u, c.csm, c.cnt, p.ph, p.b, v, p.n_enc, s)
        p.gemm_qkvg(p.grid_qkvg, p.hg, gw.qkvg_w, p.qgg, m)
        p.group_prep(p.grid_gprep, p.qgg, p.ph, gw.qk_w, p.qk, m, v, gw.eps)
        attg = torch.ops.aten._efficient_attention_forward(
            p.q4g, p.k4g, p.v4g, c.vbias, None, None, None, None, 0.0, 0, False
        )[0]
        p.gate_gemm(p.grid_out, attg, p.qgg, gw.out_w, p.yg, m)
        p.add_norm_from_group(
            p.grid_norm, x1g, p.yg, fw.norm_w, x2, p.hf, m, v, s, fw.eps
        )
    p.up(p.grid_up, p.hf, fw.w12_w, p.sw, m)
    p.down(p.grid_down, p.sw, fw.w3_w, p.yf, m)
    return x2, p.yf


# ---------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------
class BasinTinyTriton(pt.BasinTiny):
    """`BasinTiny` whose layers run as Triton kernels (GPU, bf16). Configurations the kernels were not verified for (CPU,
    a single variate, very small or very large batches) run the code of the pure PyTorch version."""

    MAX_ROWS = 1024  # rows of a projection (rows x tokens) the matrix-product kernels were compared with cuBLAS for
    marks = None  # a list: forward appends (label, time) at the stage boundaries (for the CPU-time breakdown of profile_triton.py)

    def _mark(self, label: str):
        if self.marks is not None:
            self.marks.append((label, time.perf_counter()))

    def prepare(self, device: torch.device, use_bf16: bool = True):
        super().prepare(device, use_bf16)
        self.tri = device.type == "cuda" and self.ld == torch.bfloat16
        if self.tri:
            self.ta_w = [
                TimeAttnWeights(blk.time_attn, i) for i, blk in enumerate(self.blocks)
            ]
            self.ga_w = {
                i: GroupAttnWeights(blk.group_attn)
                for i, blk in enumerate(self.blocks)
                if blk.group_attn is not None
            }
            self.ff_w = [FfnWeights(blk.ffn) for blk in self.blocks]
            self._tplans = pt._Cache(16)

    def _tri_ok(self, b: int, v: int, s: int) -> bool:
        rows = b * v
        return (
            self.tri and v > 1 and 16 <= rows * s <= self.MAX_ROWS and b * s * v >= 16
        )

    def _sdpa_bias(self, time_bias, rows: int, s: int):
        return time_bias.expand(rows, 6, s, s)

    def forward(
        self, context: torch.Tensor, var_mask_np: np.ndarray | None = None
    ) -> torch.Tensor:
        b, v, _ = context.shape
        if not self.tri:
            return super().forward(context, var_mask_np)
        cfg = self.cfg
        device = context.device
        hp = self.n_out_patches

        self._mark("start")
        st = self._compute_causal_patch_features(context)
        self._mark("features")
        n_enc = st["n_enc"]
        s = n_enc + hp
        if not self._tri_ok(b, v, s):
            return super().forward(context, var_mask_np)
        stat = self._static_for(b, v, n_enc, var_mask_np, device)
        plan = stat.plan
        rows = b * v
        _STREAM[0] = torch.cuda.current_stream().cuda_stream

        x_enc = self.patch_embed.forward(st["patches"]) + stat.role_emb[:, :, None, :]
        ori_summary = self.origin_stats_proj.forward(st["frame_stats"][:, :, -1:])
        x_dec = stat.x_dec_base + 0.25 * ori_summary[:, :, :, None, :]
        x = torch.cat([x_enc, x_dec.reshape(b, v, hp, cfg.d_model)], dim=2)

        valid = st["ctx_valid"]
        key_valid = torch.cat((valid.view(rows, 1, 1, n_enc), stat.ones_dec), dim=-1)
        time_bias = pt._padded_bias_buffer(rows, s, self.ld, device)
        torch.where(key_valid | plan.diag, plan.static_bias, self.ninf, out=time_bias)
        ref = float(cfg.logn_ref_time)
        cum_valid = valid.float().cumsum(dim=-1).clamp_min(1.0)
        n_eff = cum_valid.index_select(2, plan.full_idx)
        ls = (
            (1.0 + torch.log(n_eff / ref) / math.log(ref))
            .clamp(0.5, 2.0)
            .reshape(rows * s)
        )

        grp = None
        if v > 1:
            m_ctx = valid.float()[..., None]
            grp = SimpleNamespace(
                n_enc=n_enc,
                cnt=m_ctx.cumsum(dim=2).clamp_min(1.0)[None, ..., None],
                csm=plan.cs * m_ctx[None, ..., None],
                full_idx=plan.full_idx,
                vmask=stat.gbias,
            )

        plan_t = self._tplans.get((b, v, n_enc))
        if plan_t is None:
            plan_t = self._tplans[(b, v, n_enc)] = make_plan(b, v, n_enc, hp, device)
        c = SimpleNamespace(
            bias=self._sdpa_bias(time_bias, rows, s),
            vbias=stat.gbias.expand(b * s, 6, v, v),
            cos=plan.cos.view(s, 32),
            sin=plan.sin.view(s, 32),
            ls=ls,
            cnt=grp.cnt,
            csm=grp.csm,
        )
        y = None
        for i in range(len(self.blocks)):
            x, y = block_forward(
                plan_t, self.ta_w[i], self.ga_w.get(i), self.ff_w[i], c, x, y
            )
        self._mark("layers")
        plan_t.final_norm(
            plan_t.grid_final,
            x,
            y,
            self.final_w,
            plan_t.h_dec,
            plan_t.r_dec,
            s,
            n_enc,
            self.final_norm.eps,
        )
        h_dec = plan_t.h_dec.view(b, v, 1, hp, cfg.d_model)

        anc_loc = st["p_loc"][:, :, -1:]
        anc_scale = st["p_scale"][:, :, -1:]
        anc_last = st["p_last_val"][:, :, -1:]
        z_last = torch.asinh(
            ((anc_last - anc_loc) / anc_scale.clamp_min(1e-12)).clamp(-1e5, 1e5)
        ).float()

        self._mark("final norm")
        base_z_last = self._decode_asinh_quantiles(h_dec, z_last)[:, :, -1]
        self._mark("decode")
        loc_last = anc_loc[:, :, -1]
        scale_last = anc_scale[:, :, -1]
        last_s_steps = n_enc * cfg.patch_size

        fused_z_last = self.surgical_copy.forward(
            h_dec[:, :, -1].mean(dim=2),
            base_z_last,
            st["x_padded"][..., :last_s_steps],
            st["obs_padded"][..., :last_s_steps],
            loc_last,
            scale_last,
            stat.var_mask,
            stat.valid_j_f,
        )
        self._mark("copy/trend head")
        q9 = self._invert_asinh(fused_z_last[..., 4:37:4], loc_last, scale_last)
        out = q9.cummax(dim=-1).values
        self._mark("sinh decode")
        return out


def load_model(ckpt_path, device: torch.device) -> BasinTinyTriton:
    """Load the champion checkpoint (EMA weights) as an eval-mode Triton model on `device`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # nosec B614 - this project's own checkpoint
    assert ckpt.get("model_version") == "v9", ckpt.get("model_version")  # nosec B101
    model = BasinTinyTriton(pt.BasinTinyConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["state_dict"], strict=True)
    model.eval()
    model.prepare(device)
    return model


@triton.jit
def _lsum_test_kernel(
    x_ptr,
    out_ptr,
    R: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    VEC: tl.constexpr,
    N: tl.constexpr,
    DT: tl.constexpr,
):
    """Test kernel of `_lsum`: row sums of a zero-padded [R, N] matrix."""
    r = tl.arange(0, R)
    c = tl.arange(0, N)
    x = tl.load(x_ptr + r[:, None] * N + c[None, :])
    tl.store(out_ptr + r, _lsum(x, R, K, L, VEC))
