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
import torch.nn.functional as F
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
_mul_to, _div_to, _square_to = pt._mul_to, pt._div_to, pt._square_to

# ---------------------------------------------------------------------------------------------------------
# Launching
# ---------------------------------------------------------------------------------------------------------
_STREAM = [0]  # handle of the stream the kernels run on, refreshed once per forward


class _Arena:
    """The scratch tensors of the forwards of one shape, kept between the forwards: the n-th request for a (shape, dtype) in a
    forward returns the n-th tensor of that kind created so far. The order of the requests of a forward depends on the shapes
    only, so the buffers (and their addresses) are the same in every forward of a shape, and nothing is allocated after the
    first one. A tensor of a forward is dead when the next forward of this shape starts (the kernels of a stream run in order)."""

    __slots__ = ("pools", "pos")

    def __init__(self):
        self.pools: dict = {}
        self.pos: dict = {}

    def reset(self):
        self.pos = {}

    def empty(self, shape, dtype, device):
        key = (shape, dtype)
        i = self.pos.get(key, 0)
        self.pos[key] = i + 1
        pool = self.pools.get(key)
        if pool is None:
            pool = self.pools[key] = []
        if i < len(pool):
            return pool[i]
        t = torch.empty(shape, dtype=dtype, device=device)
        pool.append(t)
        return t


_ARENA = [
    None
]  # the arena of the forward in progress (None outside a forward: plain allocations)


def _empty(shape, dtype, device):
    """torch.empty of a scratch tensor that lives until the end of the forward."""
    a = _ARENA[0]
    if a is None:
        return torch.empty(shape, dtype=dtype, device=device)
    return a.empty(shape, dtype, device)


# ---------------------------------------------------------------------------------------------------------
# Calibration. The Triton products add up in the order of a sequential chain of 16-wide tensor-core steps, which is what cuBLAS
# does for the shapes below on the hardware / library versions this was written for, but it may pick another order for other
# shapes (split K, other instruction shapes). So a Triton product replaces an ATen one only for a shape (M, N, K, ...) for which
# it has been seen to give the same bits on random inputs: decided once per shape, in the first forward that meets it.
# ---------------------------------------------------------------------------------------------------------
_CAL: dict = {}


def _rand_bf16(shape, g, device):
    """Random bf16 values with a wide spread of exponents (every row scaled by a power of two between 2^-6 and 2^6)."""
    x = torch.randn(shape, generator=g, device=device)
    e = torch.randint(-6, 7, (*shape[:-1], 1), generator=g, device=device).float()
    return (x * torch.exp2(e)).to(torch.bfloat16)


def _same_bits(a, b) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    ints = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[a.dtype]
    return bool(torch.equal(a.contiguous().view(ints), b.contiguous().view(ints)))


# ---------------------------------------------------------------------------------------------------------
# Tolerance. The kernels add up in the order of the cuBLAS kernels of the GPU they were written on (RTX 5070), and there they give
# the bits of plain PyTorch. Another GPU type (an RTX 4090, say) adds up in another order: plain PyTorch itself gives other bits
# there: plain PyTorch on an RTX 4090 and on an RTX 5070 differs by a median of 5e-4 of the history's standard deviation over 250
# NASA cases, per case up to 7e-3 for short histories (whose three model calls feed a forecast back in). So where the bits differ,
# the kernels are accepted when the typical value agrees to 3 significant digits and no more than 1% of the values are far off:
#     median |fast - pure| / std(history) <= tolerance  and  99th percentile <= TAIL * tolerance.
# Plain PyTorch between the two GPU types meets this in 244 of the 250 cases. A kernel that computes something else gives
# differences of the order of the series' spread, far outside it.
# ---------------------------------------------------------------------------------------------------------
TOLERANCE = 5e-3
TAIL = 10


def close_enough(median: float, p99: float, tolerance) -> bool:
    return bool(tolerance) and median <= tolerance and p99 <= TAIL * tolerance


def relative_difference(fast, ref, context, var_mask_np):
    """(median, 99th percentile) of |fast - ref| / std of the history of the variate, over the forecasts (B, V, H, Q) of the
    variates present; None when the NaN patterns differ."""
    f, r = fast.double(), ref.double()
    if f.shape != r.shape or not torch.equal(torch.isnan(f), torch.isnan(r)):
        return None
    x = context.double()
    mean = torch.nanmean(x, dim=-1, keepdim=True)
    scale = torch.nanmean((x - mean) ** 2, dim=-1).sqrt()  # (B, V)
    present = torch.isfinite(scale) & (scale > 0)
    if var_mask_np is not None:
        present &= torch.from_numpy(np.asarray(var_mask_np, dtype=bool)).to(
            present.device
        )
    d = (f - r).abs() / torch.where(present, scale, 1.0)[:, :, None, None]
    d = d[present]
    d = d[torch.isfinite(d)]
    if d.numel() == 0:
        return 0.0, 0.0
    return float(d.median()), float(torch.quantile(d.float(), 0.99))


def _romerge_pair(b, k, s, p):
    """make_pair for the read-out products: first and second as one product against the two as separate products (float32
    outputs, which show a change of the order of the sums that a bf16 output hides)."""

    def pair(g):
        dev = "cuda"
        wt = _rand_bf16((b, k, s), g, dev)
        m1 = _rand_bf16((b, s, p), g, dev)
        m2 = _rand_bf16((b, s, p), g, dev)
        sep = torch.cat(
            [
                torch.bmm(wt, m1, out_dtype=torch.float32),
                torch.bmm(wt, m2, out_dtype=torch.float32),
            ],
            dim=-1,
        )
        mer = torch.bmm(wt, torch.cat([m1, m2], dim=-1), out_dtype=torch.float32)
        return sep, mer

    return pair


def _calibrated(key, make_pair, device) -> bool:
    """Whether the candidate of `make_pair(g)` -> (reference, candidate) gives the reference's bits for random inputs; cached."""
    ok = _CAL.get(key)
    if ok is None:
        saved, _ARENA[0] = _ARENA[0], None
        try:
            g = torch.Generator(device=device)
            g.manual_seed(20261218)
            ok = True
            for _ in range(4):
                ref, got = make_pair(g)
                if not _same_bits(ref, got):
                    ok = False
                    break
        finally:
            _ARENA[0] = saved
        _CAL[key] = ok
    return ok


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
    # PyTorch's accumulators start at +0.0, so a sum of only -0.0 values is +0.0
    return v + 0.0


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
# Layer constants and weights. A block runs as: residual add + norm, [q | k | v | gate] projection with the q/k preparation
# (norm, RoPE, length scale, value residual) in its epilogue, attention (PyTorch's memory-efficient kernel, called directly),
# gated output projection; then the group attention the same way for every other block, and the feed-forward block
# x + W3 (gate * silu(up)), [gate | up] = W12 (rmsnorm(x) * w)
# ---------------------------------------------------------------------------------------------------------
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


@triton.jit(do_not_specialize=["R", "N", "S", "eps"])
def _k_phase_u(
    x_ptr,
    sig_ptr,
    u_ptr,
    z_ptr,
    R,
    N,
    S,
    eps,
    NS: tl.constexpr,
    LANES64: tl.constexpr,
    BM: tl.constexpr,
):
    """u[i, h] = sum_k yin[i, k] * sig[h, k] for the encoder tokens i = (b, v, n) of x (B, V, S, 384), yin = x * rsqrt(mean(x^2) + eps)
    (`_k_phase_in` followed by the float32 product of the group attention's phase). The sum has the order of the cuBLAS kernel for
    this shape: NS slices of 384 / NS values, each a sequential chain of fused multiply-adds (an fp32 `tl.dot` over chunks of 32 in
    order), the slices added in order. The accumulator of a slice starts from a value read from memory (z_ptr, zero): with a
    constant zero Triton rewrites `u + dot(a, b, 0)` into `dot(a, b, u)`, which continues the chain of the previous slices."""
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = i < R
    xr = (i // N) * S + (i % N)
    xp = x_ptr + xr * 384
    rstd = tl.rsqrt(
        _sumsq_xy(xp, xp, mm, BM, False, LANES64) * 0.0026041667442768812 + eps
    )
    kk = tl.arange(0, 32)
    hh = tl.arange(0, 16)
    u = tl.zeros((BM, 16), dtype=tl.float32)
    for j in tl.static_range(NS):
        acc = tl.zeros((BM, 16), dtype=tl.float32) + tl.load(z_ptr)
        for c in tl.static_range(12 // NS):
            k0 = (j * (12 // NS) + c) * 32
            xt = tl.load(
                x_ptr + xr[:, None] * 384 + (k0 + kk)[None, :],
                mask=mm[:, None],
                other=0.0,
            )
            sg = tl.load(
                sig_ptr + hh[None, :] * 384 + (k0 + kk)[:, None],
                mask=hh[None, :] < 6,
                other=0.0,
            )
            acc = tl.dot(xt * rstd[:, None], sg, acc, input_precision="ieee")
        if j == 0:
            u = acc
        else:
            u = u + acc
    tl.store(
        u_ptr + i[:, None] * 6 + hh[None, :], u, mask=mm[:, None] & (hh[None, :] < 6)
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


# ---------------------------------------------------------------------------------------------------------
# Projection [q | k | v | gate] with the preparation of q and k in the epilogue: a program computes one head of one kind (64
# columns) for BM rows, so everything the preparation needs (the norm over the head, the partner channels of the rotation)
# is in its registers; the partner channels come from a second accumulator over the permuted weight rows (the same
# arithmetic as the column itself, so the same bits)
# ---------------------------------------------------------------------------------------------------------
@triton.jit
def _gemm_rows(
    a_ptr,
    w_ptr,
    rm,
    mm,
    wrow,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Float32 accumulator [BM, BN] of the rows rm of a (M, K) bf16 times the rows `wrow` of W (N, K) bf16, K in order."""
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(w_ptr + wrow[:, None] * K + rk[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    return acc


@triton.jit(do_not_specialize=["M"])
def _k_lin(
    a_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SILU: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """out = bf16(a @ W^T + b) (a: (M, K) bf16, W: (N, K) bf16), the bias added to the float32 accumulator before the one rounding
    (the cuBLAS epilogue); with SILU out = bf16(silu(that))."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = _gemm_rows(a_ptr, w_ptr, rm, mm, rn, K, BM, BN, BK)
    u = (acc + tl.load(b_ptr + rn).to(tl.float32)[None, :]).to(tl.bfloat16)
    if SILU:
        u = _silu_bf16(u.to(tl.float32)).to(tl.bfloat16)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], u, mask=mm[:, None])


@triton.jit(do_not_specialize=["M"])
def _k_lin_pair(
    h_ptr,
    w2_ptr,
    b2_ptr,
    x_ptr,
    ws_ptr,
    bs_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """out = bf16(bf16(h @ W2^T + b2) + bf16(x @ Ws^T + bs)): the two linear layers of a residual MLP and their sum."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    a2 = _gemm_rows(h_ptr, w2_ptr, rm, mm, rn, K1, BM, BN, BK)
    a3 = _gemm_rows(x_ptr, ws_ptr, rm, mm, rn, K2, BM, BN, BK)
    y2 = (a2 + tl.load(b2_ptr + rn).to(tl.float32)[None, :]).to(tl.bfloat16)
    y3 = (a3 + tl.load(bs_ptr + rn).to(tl.float32)[None, :]).to(tl.bfloat16)
    tl.store(
        out_ptr + rm[:, None] * N + rn[None, :],
        (y2.to(tl.float32) + y3.to(tl.float32)).to(tl.bfloat16),
        mask=mm[:, None],
    )


@triton.jit(do_not_specialize=["M"])
def _k_lin_cat(
    a_ptr,
    w_ptr,
    b_ptr,
    lg_ptr,
    nar_ptr,
    M,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """The two output layers of the mixer in one product: columns 0 .. 159 of [W_mix; W_nar] go to lg (M, 160), 160 .. 175 to
    nar (M, 16), each bf16(a @ W^T + b)."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = _gemm_rows(a_ptr, w_ptr, rm, mm, rn, K, BM, BN, BK)
    u = (acc + tl.load(b_ptr + rn).to(tl.float32)[None, :]).to(tl.bfloat16)
    tl.store(
        lg_ptr + rm[:, None] * 160 + rn[None, :],
        u,
        mask=mm[:, None] & (rn[None, :] < 160),
    )
    tl.store(
        nar_ptr + rm[:, None] * 16 + (rn[None, :] - 160),
        u,
        mask=mm[:, None] & (rn[None, :] >= 160),
    )


def _lin(a, w, b, silu: bool, n_split_bn: int = 64):
    """Triton form of F.linear(a, w, b) (+ silu): a (M, K) bf16 contiguous, w (N, K) bf16, b (N,) bf16."""
    m, k = a.shape
    n = w.shape[0]
    bm, wp = _tiles(m)
    out = _empty((m, n), dtype=torch.bfloat16, device=a.device)
    bk = 64 if k % 64 == 0 else 32
    _kernel(_k_lin, wp, 3, N=n, K=k, SILU=silu, BM=bm, BN=n_split_bn, BK=bk)(
        (_cdiv(m, bm), n // n_split_bn), a, w, b, out, m
    )
    return out


def _lin_ok(a, w, b, silu: bool, bn: int) -> bool:
    """Whether `_lin` gives the bits of F.linear (+ silu) for the shape of a, w."""
    m, k = a.shape
    n = w.shape[0]
    device = a.device

    def pair(g):
        x = _rand_bf16((m, k), g, device)
        ref = F.linear(x, w, b)
        if silu:
            ref = F.silu(ref)
        return ref, _lin(x, w, b, silu, bn)

    return _acc_ok(m, k, n, device) and _calibrated(
        ("lin", m, n, k, silu), pair, device
    )


@triton.jit(do_not_specialize=["M"])
def _k_acc32(
    a_ptr,
    w_ptr,
    o_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """The float32 accumulators of a (M, K) x (N, K)^T bf16 product: one chain over K, no bias, no rounding."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = _gemm_rows(a_ptr, w_ptr, rm, mm, rn, K, BM, BN, BK)
    tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc, mask=mm[:, None])


def _acc_ok(m: int, k: int, n: int, device) -> bool:
    """Whether the Triton chain over K gives the float32 accumulators of cuBLAS for a product of m rows (K = k, N = n). A bf16
    result hides a different order of the additions in all but about one element in 65,000, a float32 one does not
    (`mm(out_dtype=float32)`). For one row cuBLAS runs a gemv kernel in another order than the chain; the other row counts
    tested (1 to 1,024) match."""
    key = ("acc", m, k, n)
    ok = _CAL.get(key)
    if ok is None:

        def pair(g):
            x = _rand_bf16((m, k), g, device)
            w = _rand_bf16((n, k), g, device)
            ref = torch.mm(x, w.t(), out_dtype=torch.float32)
            out = torch.empty((m, n), dtype=torch.float32, device=device)
            bm, wp = _tiles(m)
            bn = 64 if n % 64 == 0 else 16
            _kernel(
                _k_acc32, wp, 3, N=n, K=k, BM=bm, BN=bn, BK=64 if k % 64 == 0 else 32
            )((_cdiv(m, bm), n // bn), x, w, out, m)
            return ref, out

        try:
            ok = _calibrated(key, pair, device)
        except Exception:  # a torch without `out_dtype` for mm: no Triton linear layers
            ok = _CAL[key] = False
    return ok


@triton.jit
def _head_rms(f, eps, BM: tl.constexpr):
    """rsqrt(mean(f^2) + eps) per row of the head f [BM, 64] (float32 values of bf16), summed in the order of `_tree32`: lane t
    holds channels t and 32 + t."""
    x3 = tl.reshape(f, [BM, 2, 32])
    sel = tl.arange(0, 2)[None, :, None]
    a0 = tl.sum(tl.where(sel == 0, x3, 0.0), axis=1)
    a1 = tl.sum(tl.where(sel == 1, x3, 0.0), axis=1)
    ss = _tree32(a0 * a0 + a1 * a1)
    return tl.rsqrt(ss * 0.015625 + eps)


@triton.jit(do_not_specialize=["M", "S", "eps"])
def _k_qkvg_time(
    a_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    ls_ptr,
    qkw_ptr,
    alpha_ptr,
    oma_ptr,
    vfirst_ptr,
    qkv_ptr,
    vout_ptr,
    g_ptr,
    M,
    S,
    eps,
    LAYER0: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """h (M, 384) bf16 -> q, k, v (3, M, 384) in (row, head, channel) order and the gate (columns 1152 .. 1535 of g, M x 1536):
    q, k: bf16 projection, RMSNorm per head (rounded to bf16), times the weight, partial RoPE on the first 32 channels, q times
          the length scale of its token, rounded to bf16;
    v:    layer 0 the bf16 projection, later layers bf16(bf16((1 - a) * v) + bf16(a * v_first)), a the layer's per-head gate;
    gate: the bf16 projection."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    kind = pid_n // 6
    h = pid_n % 6
    rm = pid_m * BM + tl.arange(0, BM)
    mm = rm < M
    c = tl.arange(0, 64)
    acc = _gemm_rows(a_ptr, w_ptr, rm, mm, pid_n * 64 + c, 384, BM, 64, BK)
    f_bf = acc.to(tl.bfloat16)
    if kind < 2:
        cp = tl.where(c < 32, (c + 16) % 32, c)
        acc_p = _gemm_rows(a_ptr, w_ptr, rm, mm, pid_n * 64 + cp, 384, BM, 64, BK)
        f = f_bf.to(tl.float32)
        fp = acc_p.to(tl.bfloat16).to(tl.float32)
        rms = _head_rms(f, eps, BM)
        w = tl.load(qkw_ptr + kind * 64 + c)
        z = (f * rms[:, None]).to(tl.bfloat16).to(tl.float32) * w[None, :]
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
        tl.store(
            qkv_ptr + kind * M * 384 + rm[:, None] * 384 + h * 64 + c[None, :],
            val.to(tl.bfloat16),
            mask=mm[:, None],
        )
    elif kind == 2:
        vout = vout_ptr + rm[:, None] * 384 + h * 64
        if LAYER0:
            tl.store(vout + c[None, :], f_bf, mask=mm[:, None])
        else:
            a = tl.load(alpha_ptr + h)
            o = tl.load(oma_ptr + h)
            vf = tl.load(
                vfirst_ptr + rm[:, None] * 384 + h * 64 + c[None, :],
                mask=mm[:, None],
                other=0.0,
            ).to(tl.float32)
            t1 = (f_bf.to(tl.float32) * o).to(tl.bfloat16).to(tl.float32)
            t2 = (a * vf).to(tl.bfloat16).to(tl.float32)
            tl.store(vout + c[None, :], (t1 + t2).to(tl.bfloat16), mask=mm[:, None])
    else:
        tl.store(
            g_ptr + rm[:, None] * 1536 + pid_n * 64 + c[None, :],
            f_bf,
            mask=mm[:, None],
        )


@triton.jit(do_not_specialize=["M", "V", "eps"])
def _k_qkvg_group(
    a_ptr,
    w_ptr,
    ph_ptr,
    qkw_ptr,
    qk_ptr,
    qgg_ptr,
    M,
    V,
    eps,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Group attention: h (M, 384) bf16 -> q and k (2, M, 384) (RMSNorm per head rounded to bf16, times the weight, rotated by the
    phase of the row's token / head / variate) and the raw bf16 projection of v and the gate in columns 768 .. 1535 of qgg."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    kind = pid_n // 6
    h = pid_n % 6
    rm = pid_m * BM + tl.arange(0, BM)
    mm = rm < M
    c = tl.arange(0, 64)
    acc = _gemm_rows(a_ptr, w_ptr, rm, mm, pid_n * 64 + c, 384, BM, 64, BK)
    f_bf = acc.to(tl.bfloat16)
    if kind < 2:
        cp = (c + 32) % 64
        acc_p = _gemm_rows(a_ptr, w_ptr, rm, mm, pid_n * 64 + cp, 384, BM, 64, BK)
        f = f_bf.to(tl.float32)
        fp = acc_p.to(tl.bfloat16).to(tl.float32)
        rms = _head_rms(f, eps, BM)
        w = tl.load(qkw_ptr + kind * 64 + c)
        z = (f * rms[:, None]).to(tl.bfloat16).to(tl.float32) * w[None, :]
        wp = tl.load(qkw_ptr + kind * 64 + cp)
        zp = (fp * rms[:, None]).to(tl.bfloat16).to(tl.float32) * wp[None, :]
        zp = tl.where(c[None, :] < 32, -zp, zp)
        pbase = ph_ptr + (((rm // V) * 6 + h) * V + (rm % V)) * 64
        cs = tl.load(pbase[:, None] + (c % 32)[None, :], mask=mm[:, None], other=0.0)
        sn = tl.load(
            pbase[:, None] + 32 + (c % 32)[None, :], mask=mm[:, None], other=0.0
        )
        val = z * cs + zp * sn
        tl.store(
            qk_ptr + kind * M * 384 + rm[:, None] * 384 + h * 64 + c[None, :],
            val.to(tl.bfloat16),
            mask=mm[:, None],
        )
    else:
        tl.store(
            qgg_ptr + rm[:, None] * 1536 + pid_n * 64 + c[None, :],
            f_bf,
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
        self.sig_t3 = self.signal32.t().unsqueeze(
            0
        )  # (1, 384, 6): operand of the phase product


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


@triton.jit
def _ginv(rg, V, S):
    """Row of the (batch, variate, token)-ordered residual stream for row rg of the (batch, token, variate)-ordered matrices of the
    group attention (the inverse of `_grow`)."""
    rem = rg % (V * S)
    return (rg // (V * S) * V + rem % V) * S + rem // V


@triton.jit
def _rstd3(x0, x1, x2, eps, BM: tl.constexpr):
    """rsqrt(mean(x^2) + eps) of rows of 384 values given as three chunks of 128 [BM, 128], summed in the order of torch's
    `pow(2).mean(-1)` (see `_sumsq_xy`, which reads the same values from memory): lane t holds the elements 4 t + j of the three
    chunks, adds the chunks in order for each j, the four j are added in order, the 32 lanes combined by `_tree32`."""
    sj = (
        tl.reshape(x0 * x0, [BM, 32, 4]) + tl.reshape(x1 * x1, [BM, 32, 4])
    ) + tl.reshape(x2 * x2, [BM, 32, 4])
    sel = tl.arange(0, 4)[None, None, :]
    t = tl.sum(tl.where(sel == 0, sj, 0.0), axis=2)
    t = t + tl.sum(tl.where(sel == 1, sj, 0.0), axis=2)
    t = t + tl.sum(tl.where(sel == 2, sj, 0.0), axis=2)
    t = t + tl.sum(tl.where(sel == 3, sj, 0.0), axis=2)
    return tl.rsqrt(_tree32(t) * 0.0026041667442768812 + eps)


@triton.jit(do_not_specialize=["M", "V", "S", "eps"])
def _k_gate_norm(
    att_ptr,
    qg_ptr,
    w_ptr,
    x_ptr,
    nw_ptr,
    xo_ptr,
    h_ptr,
    M,
    V,
    S,
    eps,
    YG: tl.constexpr,
    HG: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Gated output projection of an attention layer and the residual add and norm after it, one program per BM rows and all 384
    columns (three accumulators of 128): y = bf16(bf16(att * bf16(sigmoid(gate))) @ Wout^T) for the rows rm of att / the gate
    (columns 1152 .. 1535 of qg); then for the row r of the residual stream x that belongs to it (r = rm, or the inverse of the
    group order when YG): x1 = x + float(y) is stored to xo and h = bf16((x1 * rsqrt(mean(x1^2) + eps)) * norm_w) to row r of h
    (row `_grow(r)` when HG)."""
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    n = tl.arange(0, 128)
    acc0 = tl.zeros((BM, 128), dtype=tl.float32)
    acc1 = tl.zeros((BM, 128), dtype=tl.float32)
    acc2 = tl.zeros((BM, 128), dtype=tl.float32)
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
        b0 = tl.load(w_ptr + n[:, None] * 384 + rk[None, :])
        b1 = tl.load(w_ptr + (128 + n)[:, None] * 384 + rk[None, :])
        b2 = tl.load(w_ptr + (256 + n)[:, None] * 384 + rk[None, :])
        acc0 = tl.dot(a, tl.trans(b0), acc0)
        acc1 = tl.dot(a, tl.trans(b1), acc1)
        acc2 = tl.dot(a, tl.trans(b2), acc2)
    if YG:
        r = _ginv(rm, V, S)
    else:
        r = rm
    xo0 = tl.load(x_ptr + r[:, None] * 384 + n[None, :], mask=mm[:, None], other=0.0)
    xo1 = tl.load(
        x_ptr + r[:, None] * 384 + 128 + n[None, :], mask=mm[:, None], other=0.0
    )
    xo2 = tl.load(
        x_ptr + r[:, None] * 384 + 256 + n[None, :], mask=mm[:, None], other=0.0
    )
    x10 = xo0 + acc0.to(tl.bfloat16).to(tl.float32)
    x11 = xo1 + acc1.to(tl.bfloat16).to(tl.float32)
    x12 = xo2 + acc2.to(tl.bfloat16).to(tl.float32)
    tl.store(xo_ptr + r[:, None] * 384 + n[None, :], x10, mask=mm[:, None])
    tl.store(xo_ptr + r[:, None] * 384 + 128 + n[None, :], x11, mask=mm[:, None])
    tl.store(xo_ptr + r[:, None] * 384 + 256 + n[None, :], x12, mask=mm[:, None])
    rstd = _rstd3(x10, x11, x12, eps, BM)
    hr = _grow(r, V, S, HG)
    h0 = ((x10 * rstd[:, None]) * tl.load(nw_ptr + n)[None, :]).to(tl.bfloat16)
    h1 = ((x11 * rstd[:, None]) * tl.load(nw_ptr + 128 + n)[None, :]).to(tl.bfloat16)
    h2 = ((x12 * rstd[:, None]) * tl.load(nw_ptr + 256 + n)[None, :]).to(tl.bfloat16)
    tl.store(h_ptr + hr[:, None] * 384 + n[None, :], h0, mask=mm[:, None])
    tl.store(h_ptr + hr[:, None] * 384 + 128 + n[None, :], h1, mask=mm[:, None])
    tl.store(h_ptr + hr[:, None] * 384 + 256 + n[None, :], h2, mask=mm[:, None])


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


@triton.jit(do_not_specialize=["R", "S", "NE", "V", "eps"])
def _k_final_norm(
    x_ptr,
    y_ptr,
    fw_ptr,
    out_ptr,
    hlo_ptr,
    h0_ptr,
    loc_ptr,
    scale_ptr,
    last_ptr,
    k64_ptr,
    arg_ptr,
    R,
    S,
    NE,
    V,
    eps,
    HP: tl.constexpr,
    LANES64: tl.constexpr,
    BM: tl.constexpr,
):
    """The decoder tokens of x + y (token NE .. NE + HP - 1 of every sequence of S): out = (x1 * rsqrt(mean(x1^2) + eps)) *
    final_norm_w in float32 (and as bf16 in hlo), rows ordered (sequence, token). BM = HP: one program per sequence, which also
    writes the mean over the HP tokens (four accumulators added in order, times 1/HP) as bf16 for the first variate of every batch
    row (h0, the input of the state projection)."""
    pid = tl.program_id(0)
    # the argument of the asinh of the origin value of this sequence: clamp((last - loc) / max(scale, 1e-12), +-1e5) in float64
    o = pid * NE + NE - 1
    a_cl = _clamp_min(tl.load(scale_ptr + o), tl.load(k64_ptr + 0))
    big = tl.load(k64_ptr + 1)
    tl.store(
        arg_ptr + pid,
        _clampf((tl.load(last_ptr + o) - tl.load(loc_ptr + o)) / a_cl, -big, big),
    )
    i = pid * BM + tl.arange(0, BM)
    mm = i < R
    xr = (i // HP) * S + NE + (i % HP)
    xp = x_ptr + xr * 384
    yp = y_ptr + xr * 384
    ss = _sumsq_xy(xp, yp, mm, BM, True, LANES64)
    rstd = tl.rsqrt(ss * 0.0026041667442768812 + eps)
    c = tl.arange(0, 128)
    ridx = tl.arange(0, BM)[:, None]
    for k in range(0, 384, 128):
        off = (k + c)[None, :]
        x1 = _ldxy(xp, yp, mm[:, None], off, True)
        fw = tl.load(fw_ptr + k + c)
        val = (x1 * rstd[:, None]) * fw[None, :]
        tl.store(out_ptr + i[:, None] * 384 + off, val, mask=mm[:, None])
        tl.store(
            hlo_ptr + i[:, None] * 384 + off, val.to(tl.bfloat16), mask=mm[:, None]
        )
        if pid % V == 0:
            a0 = 0.0 + tl.sum(tl.where(ridx == 0, val, 0.0), axis=0)
            a1 = 0.0 + tl.sum(tl.where(ridx == 1, val, 0.0), axis=0)
            a2 = 0.0 + tl.sum(tl.where(ridx == 2, val, 0.0), axis=0)
            a3 = 0.0 + tl.sum(tl.where(ridx == 3, val, 0.0), axis=0)
            mean = (((a0 + a1) + a2) + a3) * 0.25
            tl.store(h0_ptr + (pid // V) * 384 + k + c, mean.to(tl.bfloat16))


class FfnWeights:
    def __init__(self, ffn):
        self.eps = ffn.eps
        self.norm_w = ffn.norm_w.contiguous()
        self.w12_w = ffn.w12_w.contiguous()  # (1984, 384) bf16: [gate; up]
        self.w3_w = ffn.w3_w.contiguous()  # (384, 992) bf16


# Tile shapes of the layer kernels measured by `tune_tiles.py` (RTX 5070): row count m -> (BM, BN, BK, warps, stages).
# Every configuration gives the same bits (the tool checks each one); only the time differs.
_TILES = {
    "down": {
        16: (16, 32, 32, 2, 4),
        24: (16, 32, 32, 2, 4),
        32: (16, 32, 32, 2, 4),
        48: (16, 32, 32, 2, 4),
        64: (16, 32, 32, 2, 4),
        96: (32, 32, 32, 4, 4),
        128: (32, 32, 32, 4, 4),
        160: (32, 32, 32, 4, 4),
        224: (32, 32, 32, 4, 4),
        288: (32, 32, 32, 4, 3),
        384: (32, 32, 32, 4, 4),
        544: (32, 32, 32, 4, 4),
        800: (64, 64, 32, 4, 2),
        1024: (64, 64, 32, 4, 2),
    },
    "up": {
        16: (16, 32, 32, 4, 4),
        24: (16, 32, 32, 4, 4),
        32: (16, 32, 32, 4, 4),
        48: (16, 32, 32, 4, 4),
        64: (16, 32, 32, 4, 4),
        96: (16, 32, 32, 4, 3),
        128: (64, 16, 32, 4, 3),
        160: (32, 16, 32, 2, 3),
        224: (32, 16, 32, 2, 3),
        288: (32, 32, 32, 2, 3),
        384: (64, 32, 32, 4, 3),
        544: (32, 32, 32, 2, 3),
        800: (64, 16, 32, 4, 3),
        1024: (64, 32, 32, 4, 3),
    },
    "qkvg_time": {
        16: (16, 64, 32, 4, 4),
        24: (16, 64, 64, 4, 4),
        32: (16, 64, 32, 4, 4),
        48: (16, 64, 32, 4, 4),
        64: (16, 64, 32, 4, 4),
        96: (32, 64, 32, 4, 4),
        128: (32, 64, 32, 4, 4),
        160: (32, 64, 64, 4, 4),
        224: (64, 64, 32, 4, 4),
        288: (64, 64, 64, 4, 3),
        384: (64, 64, 32, 4, 4),
        544: (64, 64, 32, 4, 3),
        800: (64, 64, 32, 4, 4),
        1024: (64, 64, 32, 4, 3),
    },
    "qkvg_group": {
        16: (16, 64, 32, 4, 4),
        24: (16, 64, 32, 4, 4),
        32: (16, 64, 32, 4, 4),
        48: (16, 64, 32, 4, 4),
        64: (16, 64, 32, 4, 4),
        96: (32, 64, 32, 4, 4),
        128: (32, 64, 32, 4, 4),
        160: (32, 64, 64, 4, 4),
        224: (64, 64, 32, 4, 3),
        288: (32, 64, 64, 4, 3),
        384: (32, 64, 32, 4, 4),
        544: (64, 64, 32, 4, 3),
        800: (64, 64, 32, 4, 3),
        1024: (64, 64, 32, 4, 3),
    },
}


# the fused out-projection + residual + norm (tune_tiles.py --kernels gate_norm; 12.6 us whatever the row count up to 544)
_TILES["gate_norm"] = {
    16: (16, 384, 32, 4, 3),
    544: (16, 384, 32, 4, 3),
    800: (16, 384, 32, 4, 2),
    1024: (16, 384, 32, 4, 2),
}


def _tile_cfg(kind: str, m: int) -> tuple[int, int, int, int, int]:
    """(BM, BN, BK, warps, stages) of a layer kernel for m rows: the entry of `_TILES` nearest to m."""
    t = _TILES[kind]
    key = min(t, key=lambda k: abs(math.log(k / m)))
    return t[key]


def _tiles(m: int) -> tuple[int, int]:
    """(BM, warps) of the projection kernels for m rows."""
    return (16, 4) if m <= 128 else ((32, 4) if m <= 400 else (64, 4))


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


# ---------------------------------------------------------------------------------------------------------
# Prelude: masks and scales of the attention layers, the clock table of the group attention, the token matrix
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["R", "S", "NE", "sbr", "sbi", "inv_ref", "inv_lref"])
def _k_masks(
    valid_ptr,
    cs_ptr,
    bias_ptr,
    ls_ptr,
    cnt_ptr,
    csm_ptr,
    R,
    S,
    NE,
    sbr,
    sbi,
    inv_ref,
    inv_lref,
    BS: tl.constexpr,
    BI: tl.constexpr,
):
    """Everything the layers need of the validity mask of one row r (batch * variates) of NE context patches and S = NE + 4 tokens:
    the attention bias (0 where the key is valid or the query itself and the causal structure allows it, else -inf; rows
    i of this program's block), the length scale of the queries (1 + log(n / ref) / log(ref), clamped to [0.5, 2], n = valid
    patches up to the token, the decoder tokens take the last one), the running count of valid patches (at least 1) and the
    clock table times the mask (cos and -sin parts)."""
    r = tl.program_id(0)
    ib = tl.program_id(1)
    j = tl.arange(0, BS)
    v = tl.load(valid_ptr + r * NE + j, mask=j < NE, other=0).to(tl.float32)
    i = ib * BI + tl.arange(0, BI)
    kv = tl.where(j < NE, v > 0.5, True)
    diag = i[:, None] == j[None, :]
    struct = (i[:, None] >= NE) | (i[:, None] >= j[None, :])
    keep = (kv[None, :] | diag) & (struct | diag)
    bias = tl.where(keep, 0.0, float("-inf")).to(tl.bfloat16)
    tl.store(
        bias_ptr + r * sbr + i[:, None] * sbi + j[None, :],
        bias,
        mask=(i[:, None] < S) & (j[None, :] < S),
    )
    if ib == 0:
        cum = tl.cumsum(v, axis=0)
        cum = tl.where(cum < 1.0, 1.0, cum)
        tot = tl.sum(v, axis=0)
        tot = tl.where(tot < 1.0, 1.0, tot)
        n_eff = tl.where(j < NE, cum, tot)
        ls = 1.0 + libdevice.log(n_eff * inv_ref) * inv_lref
        ls = _clampf(ls, 0.5, 2.0)
        tl.store(ls_ptr + r * S + j, ls, mask=j < S)
        tl.store(cnt_ptr + r * NE + j, cum, mask=j < NE)
        col = tl.arange(0, 32)
        m2 = j[:, None] < NE
        for c in tl.static_range(2):
            cs = tl.load(
                cs_ptr + (c * NE + j[:, None]) * 32 + col[None, :], mask=m2, other=0.0
            )
            tl.store(
                csm_ptr + ((c * R + r) * NE + j[:, None]) * 32 + col[None, :],
                cs * v[:, None],
                mask=m2,
            )


@triton.jit(do_not_specialize=["NE", "S"])
def _k_embed(xe_ptr, role_ptr, ori_ptr, xdb_ptr, x_ptr, NE, S, HP: tl.constexpr):
    """The token matrix x (R, S, 384) float32: the context tokens are float(xe) + role (xe: the patch embedding, bf16), the
    decoder tokens x_dec_base + float(bf16(0.25 * ori)) (ori: the origin summary, bf16)."""
    r = tl.program_id(0)
    t = tl.program_id(1)
    c = tl.arange(0, 512)
    mc = c < 384
    if t < NE:
        xe = tl.load(xe_ptr + (r * NE + t) * 384 + c, mask=mc, other=0.0).to(tl.float32)
        val = xe + tl.load(role_ptr + r * 384 + c, mask=mc, other=0.0)
    else:
        ori = tl.load(ori_ptr + r * 384 + c, mask=mc, other=0.0).to(tl.float32)
        o4 = (0.25 * ori).to(tl.bfloat16).to(tl.float32)
        val = tl.load(xdb_ptr + (r * HP + (t - NE)) * 384 + c, mask=mc, other=0.0) + o4
    tl.store(x_ptr + (r * S + t) * 384 + c, val, mask=mc)


def _next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1)).bit_length()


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

    p = SimpleNamespace(b=b, v=v, s=s, m=m, n_enc=n_enc, hp=hp, arena=_Arena())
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
    p.grid_norm = (nm,)
    qb, _, qk_, qw, qs = _tile_cfg("qkvg_time", m)
    p.qkvg0 = _kernel(_k_qkvg_time, qw, qs, LAYER0=True, BM=qb, BK=qk_)
    p.qkvg = _kernel(_k_qkvg_time, qw, qs, LAYER0=False, BM=qb, BK=qk_)
    p.grid_qkvg = (_cdiv(m, qb), 1536 // 64)
    gb, _, gk, gw_, gs = _tile_cfg("qkvg_group", m)
    p.qkvg_group = _kernel(_k_qkvg_group, gw_, gs, BM=gb, BK=gk)
    p.grid_qkvg_group = (_cdiv(m, gb), 1536 // 64)
    ab, _, ak, aw, ast = _tile_cfg("gate_norm", m)
    p.gate_norm = _kernel(_k_gate_norm, aw, ast, YG=False, HG=False, BM=ab, BK=ak)
    p.gate_norm_to_group = _kernel(
        _k_gate_norm, aw, ast, YG=False, HG=True, BM=ab, BK=ak
    )
    p.gate_norm_from_group = _kernel(
        _k_gate_norm, aw, ast, YG=True, HG=False, BM=ab, BK=ak
    )
    p.grid_gn = (_cdiv(m, ab),)
    ub, un, uk, uw, us_ = _tile_cfg("up", m)
    p.up = _kernel(_k_up_swiglu, uw, us_, BM=ub, BN=un, BK=uk)
    p.grid_up = (_cdiv(m, ub), 992 // un)
    db, dn, dk, dw, ds = _tile_cfg("down", m)
    p.down = _kernel(_k_down, dw, ds, SPLITK=_splitk_rows(m), BM=db, BN=dn, BK=dk)
    p.grid_down = (_cdiv(m, db), 384 // dn)
    p.phase_in = _kernel(_k_phase_in, 4, 3, LANES64=r_in < 16, BM=16)
    p.grid_phase_in = (_cdiv(r_in, 16),)
    p.phase = _kernel(_k_phase, 2, 2)
    # the float32 phase product inside the norm kernel: the number of K slices of the cuBLAS kernel depends on the row count
    # (12 slices of 32 for 17 .. 250 rows, 6 for 257 .. 400, ...); `_phase_u_setup` finds it by comparison on first use
    p.phase_u = None
    p.fuse_u = None
    p.zero1 = torch.zeros(1, dtype=f32, device=device)
    p.grid_phase = (b * v * 6,)
    r_dec = b * v * hp
    p.r_dec = r_dec
    p.final_norm = _kernel(_k_final_norm, 2, 2, HP=hp, LANES64=r_dec < 16, BM=hp)
    p.grid_final = (_cdiv(r_dec, hp),)
    # buffers
    p.xa, p.xb, p.xc = (
        torch.empty((b, v, s, 384), dtype=f32, device=device) for _ in range(3)
    )
    p.h, p.hg, p.hf = buf(m, 384), buf(m, 384), buf(m, 384)
    p.qg, p.qgg = buf(m, 1536), buf(m, 1536)
    p.qkv, p.qk = buf(3, m, 384), buf(2, m, 384)
    p.yf = buf(m, 384)
    p.sw = buf(m, 992)
    p.yin = buf(r_in, 384, dtype=f32)
    p.ph = buf(b * s * 6 * v * 64, dtype=f32)
    p.vfirst = buf(m, 384)
    p.h_dec = buf(r_dec, 384, dtype=f32)
    p.hlo = buf(r_dec, 384)
    p.h0lo = buf(b, 384)
    p.argz = buf(b * v, dtype=torch.float64)
    p.q4 = p.qkv[0].view(b * v, s, 6, 64)
    p.k4 = p.qkv[1].view(b * v, s, 6, 64)
    p.v4 = p.qkv[2].view(b * v, s, 6, 64)
    p.v4_first = p.vfirst.view(b * v, s, 6, 64)
    p.vplane = p.qkv[2]
    p.r_in = r_in
    p.q4g = p.qk[0].view(b * s, v, 6, 64)
    p.k4g = p.qk[1].view(b * s, v, 6, 64)
    p.v4g = p.qgg[:, 768:1152].view(b * s, v, 6, 64)
    p.yin3 = p.yin.view(1, r_in, 384)
    p.u3 = buf(1, r_in, 6, dtype=f32)
    # prelude: token matrix, attention bias (key dimension padded to 16 bytes), length scale, counts, clock table
    p.x0 = buf(b, v, s, 384, dtype=f32)
    p.embed = _kernel(_k_embed, 4, 2, HP=hp)
    p.grid_embed = (b * v, s)
    p.bias_buf = pt._padded_bias_buffer(b * v, s, bf, device)
    p.bias6 = p.bias_buf.expand(b * v, 6, s, s)
    p.sbr, p.sbi = p.bias_buf.stride(0), p.bias_buf.stride(2)
    p.ls = buf(b * v * s, dtype=f32)
    p.cnt = buf(b, v, n_enc, dtype=f32)
    p.csm = buf(2, b, v, n_enc, 32, dtype=f32)
    p.masks = _kernel(_k_masks, 4, 2, BS=_next_pow2(s), BI=16)
    p.grid_masks = (b * v, _cdiv(s, 16))
    return p


def _phase_u_setup(p, gw, s: int) -> bool:
    """Choose the slice count of `_k_phase_u` that gives the bits of `_k_phase_in` + bmm (float32 results) for the row count of
    this plan; False if none does (up to 16 rows cuBLAS uses another kernel), then the ATen product stays."""
    dev = p.xa.device
    r = p.r_in
    if r <= 16:
        return False
    order = (12, 6, 4, 3, 2, 1) if r <= 254 else (6, 4, 3, 12, 2, 1)
    for ns in order:
        launcher = _kernel(_k_phase_u, 4, 3, NS=ns, LANES64=r < 16, BM=16)

        def pair(g):
            x = torch.randn((p.b * p.v * s, 384), generator=g, device=dev)
            yin = torch.empty((r, 384), dtype=torch.float32, device=dev)
            p.phase_in(p.grid_phase_in, x, yin, r, p.n_enc, s, gw.eps)
            ref = torch.empty((1, r, 6), dtype=torch.float32, device=dev)
            torch.bmm(
                yin.view(1, r, 384), gw.sig_t3, out=ref
            )  # out= is no autocast operation
            got = torch.empty_like(ref)
            launcher(
                p.grid_phase_in, x, gw.signal32, got, p.zero1, r, p.n_enc, s, gw.eps
            )
            return ref, got

        if _calibrated(("phase_u", r, ns), pair, dev):
            p.phase_u = launcher
            return True
    return False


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
    if tw.layer0:
        p.qkvg0(
            p.grid_qkvg,
            p.h,
            tw.qkvg_w,
            c.cos,
            c.sin,
            c.ls,
            tw.qk_w,
            tw.alpha,
            tw.oma,
            p.vfirst,
            p.qkv,
            p.vfirst,
            qg,
            m,
            s,
            tw.eps,
        )
        v4 = p.v4_first
    else:
        p.qkvg(
            p.grid_qkvg,
            p.h,
            tw.qkvg_w,
            c.cos,
            c.sin,
            c.ls,
            tw.qk_w,
            tw.alpha,
            tw.oma,
            p.vfirst,
            p.qkv,
            p.vplane,
            qg,
            m,
            s,
            tw.eps,
        )
        v4 = p.v4
    att = torch.ops.aten._efficient_attention_forward(
        p.q4, p.k4, v4, c.bias, None, None, None, None, 0.0, 0, False
    )[0]
    x2 = p.xa
    if gw is None:
        p.gate_norm(
            p.grid_gn, att, qg, tw.out_w, x1, fw.norm_w, x2, p.hf, m, v, s, fw.eps
        )
    else:
        x1g = p.xc
        p.gate_norm_to_group(
            p.grid_gn, att, qg, tw.out_w, x1, gw.norm_w, x1g, p.hg, m, v, s, gw.eps
        )
        if p.fuse_u is None:
            p.fuse_u = _phase_u_setup(p, gw, s)
        if p.fuse_u:
            p.phase_u(
                p.grid_phase_in,
                x1g,
                gw.signal32,
                p.u3,
                p.zero1,
                p.r_in,
                p.n_enc,
                s,
                gw.eps,
            )
        else:
            p.phase_in(p.grid_phase_in, x1g, p.yin, p.r_in, p.n_enc, s, gw.eps)
            # the float32 product of the PyTorch version (an einsum, which runs as this bmm); the out= form is no autocast operation
            torch.bmm(p.yin3, gw.sig_t3, out=p.u3)
        p.phase(p.grid_phase, p.u3, c.csm, c.cnt, p.ph, p.b, v, p.n_enc, s)
        p.qkvg_group(
            p.grid_qkvg_group,
            p.hg,
            gw.qkvg_w,
            p.ph,
            gw.qk_w,
            p.qk,
            p.qgg,
            m,
            v,
            gw.eps,
        )
        attg = torch.ops.aten._efficient_attention_forward(
            p.q4g, p.k4g, p.v4g, c.vbias, None, None, None, None, 0.0, 0, False
        )[0]
        p.gate_norm_from_group(
            p.grid_gn, attg, p.qgg, gw.out_w, x1g, fw.norm_w, x2, p.hf, m, v, s, fw.eps
        )
    p.up(p.grid_up, p.hf, fw.w12_w, p.sw, m)
    p.down(p.grid_down, p.sw, fw.w3_w, p.yf, m)
    return x2, p.yf


# ---------------------------------------------------------------------------------------------------------
# Copy/trend head: the three trend candidates (linear 32, damped linear 128, quadratic) with their hold-out self-checks
# ---------------------------------------------------------------------------------------------------------
@triton.jit
def _lsumc(x, R: tl.constexpr, CFG: tl.constexpr):
    """`_lsum` with the configuration packed as ((vectorised * 4096 + lanes) * 64 + chunks)."""
    return _lsum(x, R, CFG % 64, (CFG // 64) % 4096, (CFG // 262144) == 1)


@triton.jit
def _s1(v, N: tl.constexpr, CFG: tl.constexpr):
    """Sum of the vector v [N] in the order of configuration CFG (a scalar)."""
    return tl.sum(_lsumc(tl.reshape(v, [1, N]), 1, CFG), axis=0)


@triton.jit
def _clampf(x, lo, hi):
    """torch.clamp(x, lo, hi): NaN stays NaN."""
    return tl.where(x < lo, lo, tl.where(x > hi, hi, x))


@triton.jit
def _clamp_min(x, lo):
    return tl.where(x < lo, lo, x)


@triton.jit
def _maximum(a, b):
    """torch.maximum: NaN if either is NaN."""
    r = tl.where(a > b, a, b)
    r = tl.where(a != a, a, r)
    return tl.where(b != b, b, r)


@triton.jit
def _solve3(a00, a01, a02, a11, a12, a22, b0, b1, b2, one, zero, tiny):
    """Symmetric 3x3 solve by cofactors (`SurgicalCopyTrend._solve3`)."""
    c00 = a11 * a22 - a12 * a12
    c01 = a12 * a02 - a01 * a22
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    det = (a00 * c00 + a01 * c01) + a02 * c02
    ok = tl.abs(det) > tiny
    inv = tl.where(ok, one / tl.where(ok, det, one), zero)
    x0 = ((c00 * b0 + c01 * b1) + c02 * b2) * inv
    x1 = ((c01 * b0 + c11 * b1) + c12 * b2) * inv
    x2 = ((c02 * b0 + c12 * b1) + c22 * b2) * inv
    return x0, x1, x2


@triton.jit
def _fit(
    y,
    m,
    tidx,
    wm,
    u1,
    u2,
    e0,
    e1,
    e2,
    kc,
    N: tl.constexpr,
    C_A: tl.constexpr,
    C_B: tl.constexpr,
    C_C: tl.constexpr,
):
    """`SurgicalCopyTrend._fit` of one row: the vectors y, m, tidx, u1, u2 [N] (zero outside the window), the two window masks wm
    [2, N]. Returns (ok2[2], b2[2], a2[2], r2[2], s0, ok_q, wy_s, coef0, coef1, coef2). C_A, C_B, C_C: configurations of the
    sums over 2n, 6n and n outputs."""
    one = tl.load(kc + 7)
    eps12 = tl.load(kc + 0)
    ridx = tl.arange(0, 2)[:, None]
    w2 = m[None, :] * wm
    n2 = tl.sum(w2, axis=1)
    ok2 = n2 >= 8.0
    n2c = _clamp_min(n2, one)
    t_mu = tl.sum(w2 * tidx[None, :], axis=1) / n2c
    y_mu = _lsumc(w2 * y[None, :], 2, C_A) / n2c
    dt = (tidx[None, :] - t_mu[:, None]) * w2
    dy = (y[None, :] - y_mu[:, None]) * w2
    sp0 = _lsumc(dt * dt, 2, C_B)
    sp1 = _lsumc(dt * dy, 2, C_B)
    sp2 = _lsumc(dy * dy, 2, C_B)
    vt = _clamp_min(sp0, eps12)
    vy = _clamp_min(sp2, eps12)
    b2 = sp1 / vt
    a2 = y_mu - b2 * t_mu
    r2 = _clampf((sp1 * sp1) / (vt * vy), tl.load(kc + 8), one)
    s0 = tl.sum(m, axis=0)
    ok_q = s0 >= 20.0
    mu1 = m * u1
    mu2 = m * u2
    s12 = _lsumc(tl.where(ridx == 0, mu1[None, :], mu2[None, :]), 2, C_A)
    s34 = _lsumc(tl.where(ridx == 0, (mu2 * u1)[None, :], (mu2 * u2)[None, :]), 2, C_A)
    a_s12_0 = tl.sum(tl.where(tl.arange(0, 2) == 0, s12, 0.0), axis=0)
    a_s12_1 = tl.sum(tl.where(tl.arange(0, 2) == 1, s12, 0.0), axis=0)
    a_s34_0 = tl.sum(tl.where(tl.arange(0, 2) == 0, s34, 0.0), axis=0)
    a_s34_1 = tl.sum(tl.where(tl.arange(0, 2) == 1, s34, 0.0), axis=0)
    wy = m * y
    wy_s = _s1(wy, N, C_C)
    wyu = _lsumc(tl.where(ridx == 0, (wy * u1)[None, :], (wy * u2)[None, :]), 2, C_A)
    wyu0 = tl.sum(tl.where(tl.arange(0, 2) == 0, wyu, 0.0), axis=0)
    wyu1 = tl.sum(tl.where(tl.arange(0, 2) == 1, wyu, 0.0), axis=0)
    c0, c1, c2 = _solve3(
        s0 + e0,
        a_s12_0,
        a_s12_1,
        a_s12_1 + e1,
        a_s34_0,
        a_s34_1 + e2,
        wy_s,
        wyu0,
        wyu1,
        one,
        tl.load(kc + 9),
        tl.load(kc + 2),
    )
    return ok2, b2, a2, r2, s0, ok_q, wy_s, c0, c1, c2


@triton.jit(do_not_specialize=["T", "SX", "w", "ws", "LS"])
def _k_trends(
    x_ptr,
    o_ptr,
    loc_ptr,
    scale_ptr,
    kc,
    tidx_ptr,
    wm_ptr,
    ua_ptr,
    hs_ptr,
    uf_ptr,
    cdamp_ptr,
    uf2_ptr,
    tsc_ptr,
    wms_ptr,
    uas_ptr,
    hgs_ptr,
    ufs_ptr,
    ufs2_ptr,
    arg_ptr,
    meta_ptr,
    r3_ptr,
    pass_ptr,
    T,
    SX,
    w,
    ws,
    LS,
    W: tl.constexpr,
    WS: tl.constexpr,
    BATCHED: tl.constexpr,
    C_A: tl.constexpr,
    C_B: tl.constexpr,
    C_C: tl.constexpr,
    C_AS: tl.constexpr,
    C_BS: tl.constexpr,
    C_CS: tl.constexpr,
    C_DD: tl.constexpr,
):
    """One program per row: the three trend paths (as the argument of the asinh that maps them into the model's space), their
    R^2, hold-out ratios and gates. Constants kc: [1e-12, 1e-6, 1e-18, 0.88, 0.68, 0.92, 1e5, 1, 0, 0, 10, 2, .5, 8, reg e0 e1 e2,
    reg_s e0 e1 e2]; the 32-value sums (hold-out window) are always 32 lanes."""
    r = tl.program_id(0)
    xr = x_ptr + r * SX
    orr = o_ptr + r * SX
    eps12 = tl.load(kc + 0)
    eps6 = tl.load(kc + 1)
    one = tl.load(kc + 7)
    zero = tl.load(kc + 9)
    two = tl.load(kc + 11)
    ten = tl.load(kc + 10)
    # --- effective scale: max(anchor scale, std of the last 32 steps)
    i32 = tl.arange(0, 32)
    o32 = (tl.load(orr + T - 32 + i32) != 0).to(tl.float64)
    x32 = tl.load(xr + T - 32 + i32)
    n32 = _clamp_min(tl.sum(o32, axis=0), one)
    mu32 = _s1(x32 * o32, 32, 32 * 64 + 1) / n32
    d32 = x32 - mu32
    sd32 = tl.sqrt(_clamp_min(_s1((d32 * d32) * o32, 32, 32 * 64 + 1) / n32, zero))
    scale = tl.load(scale_ptr + r * LS)
    loc = tl.load(loc_ptr + r * LS)
    sc_eff = _clamp_min(_maximum(scale, sd32), eps12)
    # --- last observed value
    last_i = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0)
    has_last = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0) > 0
    for blk in range(0, T, 256):
        idx = blk + tl.arange(0, 256)
        ob = (tl.load(orr + idx, mask=idx < T, other=0) != 0) & (idx < T)
        last_i = tl.maximum(last_i, tl.max(tl.where(ob, idx, 0), axis=0))
        has_last = has_last | (tl.sum(ob.to(tl.int32), axis=0) > 0)
    last_raw = tl.load(xr + last_i)
    # --- main fit window [T - w, T)
    iw = tl.arange(0, W)
    mw = iw < w
    pos = T - w + iw
    xm = tl.load(xr + pos, mask=mw, other=0.0)
    om = (tl.load(orr + pos, mask=mw, other=0) != 0) & mw
    ym = tl.where(om, (xm - last_raw) / sc_eff, zero)
    mm = om.to(tl.float64)
    tidx = tl.load(tidx_ptr + iw, mask=mw, other=0.0)
    wm = tl.load(
        wm_ptr + tl.arange(0, 2)[:, None] * w + iw[None, :], mask=mw[None, :], other=0.0
    )
    u1 = tl.load(ua_ptr + iw, mask=mw, other=0.0)
    u2 = tl.load(ua_ptr + w + iw, mask=mw, other=0.0)
    ok2, b2, a2, r2_2, s0, ok_q, wy_s, k0, k1, k2 = _fit(
        ym,
        mm,
        tidx,
        wm,
        u1,
        u2,
        tl.load(kc + 14),
        tl.load(kc + 15),
        tl.load(kc + 16),
        kc,
        W,
        C_A,
        C_B,
        C_C,
    )
    # --- hold-out window: the last 32 steps (true values) and the fit of the window before them
    t_true = tl.where(o32 != 0, (x32 - last_raw) / sc_eff, zero)
    y33 = tl.where(
        tl.load(orr + T - 33) != 0, (tl.load(xr + T - 33) - last_raw) / sc_eff, zero
    )
    n_sc = _clamp_min(tl.sum(o32, axis=0), one)
    naive = _clamp_min(_s1(tl.abs(t_true - y33) * o32, 32, 32 * 64 + 1) / n_sc, eps6)
    iws = tl.arange(0, WS)
    mws = iws < ws
    poss = T - 32 - ws + iws
    xs = tl.load(xr + poss, mask=mws, other=0.0)
    os_ = (tl.load(orr + poss, mask=mws, other=0) != 0) & mws
    ys = tl.where(os_, (xs - last_raw) / sc_eff, zero)
    ms = os_.to(tl.float64)
    if BATCHED:
        tidx_s = tl.load(tidx_ptr + iws, mask=mws, other=0.0)
        wm_s = tl.load(
            wm_ptr + tl.arange(0, 2)[:, None] * w + iws[None, :],
            mask=mws[None, :],
            other=0.0,
        )
        u1s = tl.load(ua_ptr + iws, mask=mws, other=0.0)
        u2s = tl.load(ua_ptr + w + iws, mask=mws, other=0.0)
        e0s = tl.load(kc + 14)
        e1s = tl.load(kc + 15)
        e2s = tl.load(kc + 16)
    else:
        tidx_s = tl.load(tsc_ptr + iws, mask=mws, other=0.0)
        wm_s = tl.load(
            wms_ptr + tl.arange(0, 2)[:, None] * ws + iws[None, :],
            mask=mws[None, :],
            other=0.0,
        )
        u1s = tl.load(uas_ptr + iws, mask=mws, other=0.0)
        u2s = tl.load(uas_ptr + ws + iws, mask=mws, other=0.0)
        e0s = tl.load(kc + 17)
        e1s = tl.load(kc + 18)
        e2s = tl.load(kc + 19)
    oks2, bs2, as2, _r2s, _s0s, ok_qs, _wys, q0, q1, q2 = _fit(
        ys, ms, tidx_s, wm_s, u1s, u2s, e0s, e1s, e2s, kc, WS, C_AS, C_BS, C_CS
    )
    # --- paths of the two linear fits
    k2i = tl.arange(0, 2)
    lo = tl.where(k2i == 0, -2.5, -2.0)
    hi = tl.where(k2i == 0, 2.5, 2.0)
    b2c = _clampf(b2, lo, hi)
    anc = tl.where(has_last, 0.5 * a2, a2)
    h112 = tl.arange(0, 128)
    mh = h112 < 112
    hs = tl.load(
        hs_ptr + k2i[:, None] * 112 + h112[None, :], mask=mh[None, :], other=0.0
    )
    raw2 = last_raw + (anc[:, None] + b2c[:, None] * hs) * sc_eff
    # --- quadratic fit: prediction and R^2
    pred = (k0 + k1 * u1) + k2 * u2
    ymu_q = wy_s / _clamp_min(s0, one)
    d_p = ym - pred
    d_m = ym - ymu_q
    dd = tl.where(
        tl.arange(0, 2)[:, None] == 0,
        ((d_p * d_p) * mm)[None, :],
        ((d_m * d_m) * mm)[None, :],
    )
    ssv = _lsumc(dd, 2, C_DD)
    ss0 = tl.sum(tl.where(k2i == 0, ssv, 0.0), axis=0)
    ss1 = tl.sum(tl.where(k2i == 1, ssv, 0.0), axis=0)
    r2_q = _clampf(one - ss0 / _clamp_min(ss1, eps12), zero, one)
    anc_q = tl.where(has_last, 0.5 * k0, k0)
    cq0 = _clampf(k1, -25.0, 25.0)
    cq1 = _clampf(k2, -12.0, 12.0)
    uf = tl.load(uf_ptr + h112, mask=mh, other=0.0)
    cdp = tl.load(cdamp_ptr + h112, mask=mh, other=0.0)
    uf2 = tl.load(uf2_ptr + h112, mask=mh, other=0.0)
    raw_q = last_raw + ((anc_q + cq0 * uf) + (cq1 * cdp) * uf2) * sc_eff
    # --- arguments of the asinh: clamp((raw - loc) / scale, +-1e5)
    big = tl.load(kc + 6)
    a0 = _clampf(
        (tl.sum(tl.where(k2i[:, None] == 0, raw2, 0.0), axis=0) - loc) / scale,
        -big,
        big,
    )
    a1 = _clampf(
        (tl.sum(tl.where(k2i[:, None] == 1, raw2, 0.0), axis=0) - loc) / scale,
        -big,
        big,
    )
    a2q = _clampf((raw_q - loc) / scale, -big, big)
    tl.store(arg_ptr + (r * 3 + 0) * 112 + h112, a0, mask=mh)
    tl.store(arg_ptr + (r * 3 + 1) * 112 + h112, a1, mask=mh)
    tl.store(arg_ptr + (r * 3 + 2) * 112 + h112, a2q, mask=mh)
    # --- hold-out checks of the three fits
    hg = tl.load(hgs_ptr + i32)
    uf_s = tl.load(ufs_ptr + i32)
    uf_s2 = tl.load(ufs2_ptr + i32)
    bsc = _clampf(bs2, lo, hi)
    ok_n = n_sc >= 8.0
    ratio0 = 0.0
    ratio1 = 0.0
    for k in tl.static_range(2):
        a_k = tl.sum(tl.where(k2i == k, as2, 0.0), axis=0)
        b_k = tl.sum(tl.where(k2i == k, bsc, 0.0), axis=0)
        p_s = a_k + b_k * hg
        e_s = _s1(tl.abs(p_s - t_true) * o32, 32, 32 * 64 + 1) / n_sc
        rat = _clampf(e_s / naive, zero, ten)
        okk = tl.sum(tl.where(k2i == k, oks2.to(tl.float64), 0.0), axis=0) != 0
        rr = tl.where(okk & ok_n, rat, two)
        if k == 0:
            ratio0 = rr
        else:
            ratio1 = rr
    cqs0 = _clampf(q1, -25.0, 25.0)
    cqs1 = _clampf(q2, -12.0, 12.0)
    p_qs = (q0 + cqs0 * uf_s) + cqs1 * uf_s2
    e_qs = _s1(tl.abs(p_qs - t_true) * o32, 32, 32 * 64 + 1) / n_sc
    sc_q = tl.where(ok_qs & ok_n, _clampf(e_qs / naive, zero, ten), two)
    # --- gates
    ok2_0 = tl.sum(tl.where(k2i == 0, ok2.to(tl.float64), 0.0), axis=0) != 0
    ok2_1 = tl.sum(tl.where(k2i == 1, ok2.to(tl.float64), 0.0), axis=0) != 0
    r20 = tl.sum(tl.where(k2i == 0, r2_2, 0.0), axis=0)
    r21 = tl.sum(tl.where(k2i == 1, r2_2, 0.0), axis=0)
    half = tl.load(kc + 12)
    p0 = ok2_0 & (r20 > half) & (ratio0 < tl.load(kc + 3))
    p1 = ok2_1 & (r21 > half) & (ratio1 < tl.load(kc + 3))
    pq = (
        ok_q
        & (r2_q > tl.load(kc + 3))
        & (sc_q < tl.load(kc + 4))
        & (sc_q < tl.load(kc + 5) * ratio1)
    )
    tl.store(meta_ptr + r * 8 + 0, r20)
    tl.store(meta_ptr + r * 8 + 1, r21)
    tl.store(meta_ptr + r * 8 + 2, r2_q)
    tl.store(meta_ptr + r * 8 + 3, ratio0)
    tl.store(meta_ptr + r * 8 + 4, ratio1)
    tl.store(meta_ptr + r * 8 + 5, sc_q)
    tl.store(r3_ptr + r * 3 + 0, ratio0)
    tl.store(r3_ptr + r * 3 + 1, ratio1)
    tl.store(r3_ptr + r * 3 + 2, sc_q)
    tl.store(pass_ptr + r * 4 + 0, p0.to(tl.int8))
    tl.store(pass_ptr + r * 4 + 1, p1.to(tl.int8))
    tl.store(pass_ptr + r * 4 + 2, pq.to(tl.int8))
    tl.store(pass_ptr + r * 4 + 3, (p0 | p1 | pq).to(tl.int8))


@triton.jit
def _k_trends_out(z3_ptr, l1p_ptr, meta_ptr, pass_ptr, paths_ptr, conf_ptr, valid_ptr):
    """The trend outputs in the layout the mixing stage reads: tr_paths (R, 7, 3, 16) float32 (candidate, lead, step), tr_conf
    (R, 7, 7) float32 [R^2 of the three fits, log1p of the three hold-out ratios, any gate passed], valid_tr (R, 7, 3) bool."""
    r = tl.program_id(0)
    lead = tl.arange(0, 8)
    ml = lead < 7
    st = tl.arange(0, 16)
    for cnd in tl.static_range(3):
        z = tl.load(
            z3_ptr + (r * 3 + cnd) * 112 + lead[:, None] * 16 + st[None, :],
            mask=ml[:, None],
            other=0.0,
        )
        tl.store(
            paths_ptr + ((r * 7 + lead[:, None]) * 3 + cnd) * 16 + st[None, :],
            z.to(tl.float32),
            mask=ml[:, None],
        )
    c7 = tl.arange(0, 8)
    mc = c7 < 7
    # conf: [r2_0, r2_1, r2_q, log1p(sc0), log1p(sc1), log1p(sc_q), any]
    v_r2 = tl.load(
        meta_ptr + r * 8 + tl.where(c7 < 3, c7, 0), mask=mc & (c7 < 3), other=0.0
    )
    v_l1p = tl.load(
        l1p_ptr + r * 3 + tl.where((c7 >= 3) & (c7 < 6), c7 - 3, 0),
        mask=mc & (c7 >= 3) & (c7 < 6),
        other=0.0,
    )
    v_any = tl.load(pass_ptr + r * 4 + 3).to(tl.float64)
    val = tl.where(c7 < 3, v_r2, tl.where(c7 < 6, v_l1p, v_any))
    for ld_ in tl.static_range(7):
        tl.store(conf_ptr + (r * 7 + ld_) * 7 + c7, val.to(tl.float32), mask=mc)
    for cnd in tl.static_range(3):
        pv = tl.load(pass_ptr + r * 4 + cnd)
        for ld_ in tl.static_range(7):
            tl.store(valid_ptr + (r * 7 + ld_) * 3 + cnd, pv)


def _cfg(n: int, outputs: int) -> int:
    """Packed `reduce_config` for the kernels: ((vectorised * 4096 + lanes) * 64 + chunks), chunks rounded up to a power of 2."""
    vec, lanes, chunks = reduce_config(n, outputs)
    k = 1
    while k < chunks:
        k *= 2
    if k >= 64:
        raise NotImplementedError(
            f"reduction of {n} values with {outputs} rows needs {k} chunks per lane"
        )
    return ((1 if vec else 0) * 4096 + lanes) * 64 + k


def trends_forward(sct, x, obs, loc, scale):
    """`SurgicalCopyTrend._compute_unchoked_trends` for x (R, T) float64, obs (R, T) bool, loc and scale (R,) float64: returns
    (tr_paths (R, 7, 3, 16) float32, tr_conf (R, 7, 7) float32, valid_tr (R, 7, 3) bool)."""
    rows, steps = x.shape
    dev = x.device
    c = sct._trend_consts(steps, dev)
    batched = steps >= 160
    w, ws = c.w, (c.w_sc if steps >= 56 else 0)
    n_fit = 2 * rows if batched else rows
    key = ("trend_k", steps, dev)
    kc = sct._kc.get(key)
    if kc is None:
        e0, e1, e2 = c.reg
        e0s, e1s, e2s = c.reg_s if steps >= 56 else (0.0, 0.0, 0.0)
        kc = sct._kc[key] = torch.tensor(
            [
                1e-12,
                1e-6,
                1e-18,
                0.88,
                0.68,
                0.92,
                1e5,
                1.0,
                0.0,
                0.0,
                10.0,
                2.0,
                0.5,
                8.0,
                e0,
                e1,
                e2,
                e0s,
                e1s,
                e2s,
            ],
            dtype=torch.float64,
            device=dev,
        )
    pw = 64 if w <= 64 else 128
    pws = 32 if ws <= 32 else (64 if ws <= 64 else 128)
    for n_, o_, pad_ in ((w, n_fit, pw), (ws if not batched else w, n_fit, pws)):
        for mult in (1, 2, 6):
            vec_, lanes_, chunks_ = reduce_config(n_, mult * o_)
            k_ = 1
            while k_ < chunks_:
                k_ *= 2
            if k_ * lanes_ * (4 if vec_ else 1) != pad_:
                raise NotImplementedError(
                    f"trend sums: tile {pad_} does not match the reduction layout of {n_} values"
                )
    arg = _empty((rows, 3, 112), dtype=torch.float64, device=dev)
    meta = _empty((rows, 8), dtype=torch.float64, device=dev)
    r3 = _empty(
        (rows, 3), dtype=torch.float64, device=dev
    )  # the three ratios that go through log1p
    passed = _empty((rows, 4), dtype=torch.int8, device=dev)
    if loc.stride() != scale.stride():
        loc, scale = loc.contiguous(), scale.contiguous()
    zero_c = c.t_idx  # unused pointers in the batched case
    k = _kernel(
        _k_trends,
        4,
        2,
        W=pw,
        WS=pws,
        BATCHED=batched,
        C_A=_cfg(w, 2 * n_fit),
        C_B=_cfg(w, 6 * n_fit),
        C_C=_cfg(w, n_fit),
        C_AS=_cfg(ws if not batched else w, 2 * n_fit),
        C_BS=_cfg(ws if not batched else w, 6 * n_fit),
        C_CS=_cfg(ws if not batched else w, n_fit),
        C_DD=_cfg(w, 2 * rows),
    )
    k(
        (rows,),
        x,
        obs.view(torch.uint8),
        loc,
        scale,
        kc,
        c.t_idx,
        c.win_masks,
        c.ua,
        c.h_stack,
        c.uf,
        c.curv_damp,
        c.uf2,
        c.ts if not batched else zero_c,
        c.wm_s if not batched else zero_c,
        c.uas if not batched else zero_c,
        c.hg_sc,
        c.uf_s,
        c.uf_s2,
        arg,
        meta,
        r3,
        passed,
        steps,
        x.stride(0),
        w,
        ws,
        loc.stride(0),
    )
    z3 = torch.asinh(arg)
    l1p = torch.log1p(r3)
    paths = _empty((rows, 7, 3, 16), dtype=torch.float32, device=dev)
    conf = _empty((rows, 7, 7), dtype=torch.float32, device=dev)
    valid = _empty((rows, 7, 3), dtype=torch.bool, device=dev)
    _kernel(_k_trends_out, 2, 2)(
        (rows,), z3, l1p, meta, passed, paths, conf, valid.view(torch.int8)
    )
    return paths, conf, valid


# ---------------------------------------------------------------------------------------------------------
# Analog read-out: for every lead the candidate positions are weighted by a softmax of their match scores
# ---------------------------------------------------------------------------------------------------------
@triton.jit(
    do_not_specialize=[
        "S",
        "us_s0",
        "cs0",
        "cs1",
        "cs2",
        "us_ptr",
        "comp_ptr",
        "lend_ptr",
        "valid_ptr",
        "notok_ptr",
    ]
)
def _k_ro_valid(
    us_ptr,
    us_s0,
    comp_ptr,
    cs0,
    cs1,
    cs2,
    lend_ptr,
    valid_ptr,
    notok_ptr,
    S,
    BS: tl.constexpr,
):
    """ok[r, l, s] = usable[r, s] & complete[r, l, s] & lead_end[l, s]; valid[r, l] = any_s ok; not_ok = ~ok. One program per (r, l)."""
    pid = tl.program_id(0)
    r = pid // 7
    ld_ = pid % 7
    anyok = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0)
    for s0 in range(0, S, BS):
        s = s0 + tl.arange(0, BS)
        m = s < S
        us = tl.load(us_ptr + r * us_s0 + s, mask=m, other=0) != 0
        cp = tl.load(comp_ptr + r * cs0 + ld_ * cs1 + s * cs2, mask=m, other=0) != 0
        le = tl.load(lend_ptr + ld_ * S + s, mask=m, other=0) != 0
        ok = us & cp & le & m
        anyok = tl.maximum(anyok, tl.max(ok.to(tl.int32), axis=0))
        tl.store(notok_ptr + pid * S + s, (~ok).to(tl.int8), mask=m)
    tl.store(valid_ptr + pid, (anyok > 0).to(tl.int8))


@triton.jit(do_not_specialize=["steps", "ys0", "os0"])
def _k_ro_prep(y_ptr, ys0, obs_ptr, os0, ypad_ptr, comp_ptr, steps, BS: tl.constexpr):
    """The read-out cache of one row r: ypad = [y, 112 zeros] (the values the analog windows are cut from) and
    complete[r, l, s] = all 16 steps s + 16 l .. s + 16 l + 15 observed (steps past the end count as missing), s = 0 .. steps."""
    r = tl.program_id(0)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    n_s = steps + 1
    y = tl.load(y_ptr + r * ys0 + s, mask=s < steps, other=0.0)
    tl.store(ypad_ptr + r * (steps + 112) + s, y, mask=s < steps + 112)
    j = tl.arange(0, 128)
    pos = s[:, None] + j[None, :]
    o = tl.load(
        obs_ptr + r * os0 + pos,
        mask=(pos < steps) & (j[None, :] < 112) & (s[:, None] < n_s),
        other=0.0,
    )
    cnt = tl.sum(tl.reshape(o, [BS, 8, 16]), axis=2)
    l8 = tl.arange(0, 8)
    tl.store(
        comp_ptr + (r * 7 + l8[None, :]) * n_s + s[:, None],
        (cnt == 16.0).to(tl.int8),
        mask=(s[:, None] < n_s) & (l8[None, :] < 7),
    )


@triton.jit(
    do_not_specialize=[
        "S",
        "a_s0",
        "l_s0",
        "ahead_ptr",
        "level_ptr",
        "back_ptr",
        "mo_ptr",
        "lvl_lo_ptr",
        "back_lo_ptr",
    ]
)
def _k_ro_moved(
    ahead_ptr,
    a_s0,
    level_ptr,
    l_s0,
    back_ptr,
    mo_ptr,
    lvl_lo_ptr,
    back_lo_ptr,
    S,
    BS: tl.constexpr,
):
    """moved[r, s, l, p] = ahead[r, s, 16 l + p] - level[r, s]; bf16 of it (columns 0 .. 15) and of its square (16 .. 31) of the
    32 columns of mo[r, l, s]; bf16 of level and of back."""
    r = tl.program_id(0)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    ms = s < S
    j = tl.arange(0, 128)
    mj = j < 112
    lvl = tl.load(level_ptr + r * l_s0 + s, mask=ms, other=0.0)
    a = tl.load(
        ahead_ptr + r * a_s0 + s[:, None] + j[None, :],
        mask=ms[:, None] & mj[None, :],
        other=0.0,
    )
    moved = a - lvl[:, None]
    m2 = ms[:, None] & mj[None, :]
    # stored as (row, lead, position, step): the contractions are then plain batched products
    o = ((r * 7 + j[None, :] // 16) * S + s[:, None]) * 32 + j[None, :] % 16
    tl.store(mo_ptr + o, moved.to(tl.bfloat16), mask=m2)
    tl.store(mo_ptr + o + 16, (moved * moved).to(tl.bfloat16), mask=m2)
    tl.store(lvl_lo_ptr + r * S + s, lvl.to(tl.bfloat16), mask=ms)
    if r == 0:
        bk = tl.load(back_ptr + s, mask=ms, other=0.0)
        tl.store(back_lo_ptr + s, bk.to(tl.bfloat16), mask=ms)


@triton.jit(
    do_not_specialize=[
        "S",
        "sc_s0",
        "sc_s1",
        "sc_ptr",
        "notok_ptr",
        "sharp_ptr",
        "t_ptr",
        "n_s0",
        "n_s1",
        "n_s2",
    ]
)
def _k_ro_t(
    sc_ptr,
    sc_s0,
    sc_s1,
    notok_ptr,
    n_s0,
    n_s1,
    n_s2,
    sharp_ptr,
    t_ptr,
    S,
    K: tl.constexpr,
    BS: tl.constexpr,
):
    """t[r, l, k, s] = (-sharp[k]) * (masked - nearest) with masked = where(not_ok[r, l, s], 1e9, scored[r, k, s]) and nearest the
    minimum of masked over s. One program per (r, l, k)."""
    pid = tl.program_id(0)
    k = pid % K
    rl = pid // K
    r = rl // 7
    lead = rl % 7
    big = 1e9
    near = tl.full((BS,), 1e30, dtype=tl.float32)
    nanf = tl.zeros((BS,), dtype=tl.int32)
    for s0 in range(0, S, BS):
        s = s0 + tl.arange(0, BS)
        m = s < S
        sc = tl.load(sc_ptr + r * sc_s0 + k * sc_s1 + s, mask=m, other=0.0)
        no = (
            tl.load(notok_ptr + r * n_s0 + lead * n_s1 + s * n_s2, mask=m, other=0) != 0
        )
        mk = tl.where(no, big, sc)
        near = tl.minimum(near, tl.where(m, mk, near))
        nanf = nanf | ((mk != mk) & m).to(tl.int32)
    nearest = tl.where(tl.max(nanf, axis=0) > 0, float("nan"), tl.min(near, axis=0))
    sh = -tl.load(sharp_ptr + k)
    for s0 in range(0, S, BS):
        s = s0 + tl.arange(0, BS)
        m = s < S
        sc = tl.load(sc_ptr + r * sc_s0 + k * sc_s1 + s, mask=m, other=0.0)
        no = (
            tl.load(notok_ptr + r * n_s0 + lead * n_s1 + s * n_s2, mask=m, other=0) != 0
        )
        mk = tl.where(no, big, sc)
        tl.store(t_ptr + pid * S + s, sh * (mk - nearest), mask=m)


@triton.jit(
    do_not_specialize=[
        "S",
        "sc_s0",
        "sc_s1",
        "sm_ptr",
        "valid_ptr",
        "sc_ptr",
        "wlo_ptr",
        "pn_ptr",
        "pm_ptr",
    ]
)
def _k_ro_wt(
    sm_ptr,
    valid_ptr,
    sc_ptr,
    sc_s0,
    sc_s1,
    wlo_ptr,
    pn_ptr,
    pm_ptr,
    S,
    K: tl.constexpr,
    BS: tl.constexpr,
):
    """wt = softmax * valid; wt as bf16; the products wt * log(max(wt, 1e-12)) and wt * scored that are summed over s."""
    pid = tl.program_id(0)
    k = pid % K
    rl = pid // K
    r = rl // 7
    v = tl.load(valid_ptr + rl).to(tl.float32)
    for s0 in range(0, S, BS):
        s = s0 + tl.arange(0, BS)
        m = s < S
        wt = tl.load(sm_ptr + pid * S + s, mask=m, other=0.0) * v
        tl.store(wlo_ptr + pid * S + s, wt.to(tl.bfloat16), mask=m)
        lg = libdevice.log(tl.where(wt < 1e-12, 1e-12, wt))
        tl.store(pn_ptr + pid * S + s, wt * lg, mask=m)
        sc = tl.load(sc_ptr + r * sc_s0 + k * sc_s1 + s, mask=m, other=0.0)
        tl.store(pm_ptr + pid * S + s, wt * sc, mask=m)


@triton.jit
def _bf(x):
    """Round a float32 value to bf16 and back (the result of a bf16 PyTorch operation computed in float32)."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["R", "lvl_s0", "lvl_ptr"])
def _k_ro_out(
    fs_ptr,
    bl_ptr,
    mb_ptr,
    nsum_ptr,
    msc_ptr,
    lvl_ptr,
    lvl_s0,
    valid_ptr,
    rel_ptr,
    abs_ptr,
    spr_ptr,
    conf_ptr,
    R,
    K: tl.constexpr,
):
    """The outputs of one read-out from the three contractions and the two sums. One program per (r, l, k)."""
    pid = tl.program_id(0)
    rl = pid // K
    r = rl // 7
    j = tl.arange(0, 16)
    f = tl.load(fs_ptr + pid * 32 + j).to(tl.float32)
    s2 = tl.load(fs_ptr + pid * 32 + 16 + j).to(tl.float32)
    bl = tl.load(bl_ptr + pid).to(tl.float32)
    level_at = tl.load(lvl_ptr + r * lvl_s0)
    tl.store(rel_ptr + pid * 16 + j, f + level_at)
    tl.store(abs_ptr + pid * 16 + j, (f + bl).to(tl.bfloat16))
    sq = (
        f * f
    )  # `square` is a float32 operation under autocast: the whole chain is float32
    d = s2 - sq
    cm = tl.where(d < 1e-10, 1e-10, d)
    tl.store(spr_ptr + pid * 16 + j, libdevice.log1p(tl.sqrt_rn(cm)))
    msc = tl.load(msc_ptr + pid)
    n_eff = libdevice.exp(-tl.load(nsum_ptr + pid))
    mb = tl.load(mb_ptr + pid).to(tl.float32)
    q = _bf(
        tl.div_rn(mb, 16.0)
    )  # a bf16 division; log1p is a float32 operation under autocast
    # tensor / 5.0 is a multiplication by float32(1 / 5) in PyTorch (division by a CPU scalar)
    c2 = libdevice.log1p(q) * 0.20000000298023224
    v = tl.load(valid_ptr + rl).to(tl.float32)
    tl.store(conf_ptr + pid * 4 + 0, libdevice.log1p(msc))
    tl.store(conf_ptr + pid * 4 + 1, libdevice.log(n_eff))
    tl.store(conf_ptr + pid * 4 + 2, c2)
    tl.store(conf_ptr + pid * 4 + 3, v)


# ---------------------------------------------------------------------------------------------------------
# Body of the copy/trend head: the origin's asinh space and the calmness features
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["T", "V", "ls0", "ls1", "x_ptr", "loc_ptr", "scale_ptr"])
def _k_z1(
    x_ptr, loc_ptr, scale_ptr, ls0, ls1, kc, arg_ptr, acl_ptr, T, V, BLK: tl.constexpr
):
    """arg = clamp((x - loc) / max(scale, 1e-12), +-1e5) for rows (b, v) of x (B, V, T) float64; acl = max(scale, 1e-12)."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    b = row // V
    v = row % V
    i = blk * BLK + tl.arange(0, BLK)
    m = i < T
    loc = tl.load(loc_ptr + b * ls0 + v * ls1)
    scale = tl.load(scale_ptr + b * ls0 + v * ls1)
    a_cl = _clamp_min(scale, tl.load(kc + 0))
    x = tl.load(x_ptr + row * T + i, mask=m, other=0.0)
    big = tl.load(kc + 1)
    tl.store(arg_ptr + row * T + i, _clampf((x - loc) / a_cl, -big, big), mask=m)
    if blk == 0:
        tl.store(acl_ptr + row, a_cl)


@triton.jit(do_not_specialize=["T"])
def _k_z2(az_ptr, o_ptr, z_ptr, of_ptr, T, BLK: tl.constexpr):
    """z = where(obs, asinh(arg), 0) as float32 and the observed flags as float32."""
    row = tl.program_id(0)
    i = tl.program_id(1) * BLK + tl.arange(0, BLK)
    m = i < T
    az = tl.load(az_ptr + row * T + i, mask=m, other=0.0)
    ob = tl.load(o_ptr + row * T + i, mask=m, other=0) != 0
    tl.store(z_ptr + row * T + i, tl.where(ob, az, 0.0).to(tl.float32), mask=m)
    tl.store(of_ptr + row * T + i, ob.to(tl.float32), mask=m)


@triton.jit(do_not_specialize=["T", "V"])
def _k_calm(x_ptr, o_ptr, acl_ptr, kc, calm_ptr, ncp_ptr, T, V):
    """Calmness of the target variate of every batch row: the standard deviation of its last 16 and 32 steps over the anchor
    scale, as (clamp 2, clamp 2, log1p(20 x) / 3) and the flag of the calm plateau (calm32 >= 0.06)."""
    b = tl.program_id(0)
    xr = x_ptr + b * V * T
    orr = o_ptr + b * V * T
    one = tl.load(kc + 2)
    zero = tl.load(kc + 3)
    ten = tl.load(kc + 4)
    i16 = tl.arange(0, 16)
    i32 = tl.arange(0, 32)
    o16 = (tl.load(orr + T - 16 + i16) != 0).to(tl.float64)
    x16 = tl.load(xr + T - 16 + i16)
    o32 = (tl.load(orr + T - 32 + i32) != 0).to(tl.float64)
    x32 = tl.load(xr + T - 32 + i32)
    n16 = _clamp_min(tl.sum(o16, axis=0), one)
    n32 = _clamp_min(tl.sum(o32, axis=0), one)
    m16 = _s1(x16 * o16, 16, 16 * 64 + 1) / n16
    m32 = _s1(x32 * o32, 32, 32 * 64 + 1) / n32
    d16 = x16 - m16
    d32 = x32 - m32
    sd16 = tl.sqrt(_clamp_min(_s1((d16 * d16) * o16, 16, 16 * 64 + 1) / n16, zero))
    sd32 = tl.sqrt(_clamp_min(_s1((d32 * d32) * o32, 32, 32 * 64 + 1) / n32, zero))
    asw = tl.load(acl_ptr + b * V)
    calm16 = _clampf(sd16 / asw, zero, ten).to(tl.float32)
    calm32 = _clampf(sd32 / asw, zero, ten).to(tl.float32)
    tl.store(calm_ptr + b * 3 + 0, tl.where(calm16 > 2.0, 2.0, calm16))
    tl.store(calm_ptr + b * 3 + 1, tl.where(calm32 > 2.0, 2.0, calm32))
    # log1p(calm32 * 20) / 3: PyTorch divides by a Python scalar as a multiplication by float32(1 / 3)
    tl.store(calm_ptr + b * 3 + 2, libdevice.log1p(calm32 * 20.0) * 0.3333333432674408)
    tl.store(ncp_ptr + b, (calm32 >= 0.06).to(tl.int8))


# ---------------------------------------------------------------------------------------------------------
# Mixing of the candidates: feature assembly, softmax-weighted sum, narrowing, decode of the reported quantiles
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["bs0"])
def _k_feats(
    state_ptr,
    leadw_ptr,
    base_ptr,
    bs0,
    rel_a_ptr,
    abs_a_ptr,
    spr_a_ptr,
    conf_a_ptr,
    rel_b_ptr,
    spr_b_ptr,
    conf_b_ptr,
    trp_ptr,
    trc_ptr,
    vu_ptr,
    vmv_ptr,
    vtr_ptr,
    sc_ptr,
    calm_ptr,
    feats_ptr,
    dall_ptr,
):
    """The 332 inputs of the mixing network of one (batch row, lead) as bf16, and the candidate moves d_all (9 x 16) as float32.
    Candidates: 0-2 univariate relative read-outs, 3 the absolute one, 4-5 multivariate, 6-8 the trend fits."""
    pid = tl.program_id(0)
    r = pid // 7
    ld_ = pid % 7
    out = feats_ptr + pid * 332
    j = tl.arange(0, 16)
    c64 = tl.arange(0, 64)
    st = tl.load(state_ptr + r * 48 + c64, mask=c64 < 48, other=0.0).to(tl.float32)
    tl.store(out + c64, st.to(tl.bfloat16), mask=c64 < 48)
    lw = tl.load(leadw_ptr + ld_ * 12 + j, mask=j < 12, other=0.0)
    tl.store(out + 48 + j, lw.to(tl.bfloat16), mask=j < 12)
    med = tl.load(base_ptr + r * bs0 + (16 * ld_ + j) * 41 + 20)
    tl.store(out + 60 + j, _clampf(med, -10.0, 10.0).to(tl.bfloat16))
    vu = tl.load(vu_ptr + pid).to(tl.float32)
    vmv = tl.load(vmv_ptr + pid).to(tl.float32)
    for k in tl.static_range(9):
        if k < 3:
            cand = tl.load(rel_a_ptr + (pid * 3 + k) * 16 + j)
            vk = vu
        elif k == 3:
            cand = tl.load(abs_a_ptr + (pid * 3 + 2) * 16 + j).to(tl.float32)
            vk = vu
        elif k < 6:
            cand = tl.load(rel_b_ptr + (pid * 2 + (k - 4)) * 16 + j)
            vk = vmv
        else:
            cand = tl.load(trp_ptr + (pid * 3 + (k - 6)) * 16 + j)
            vk = tl.load(vtr_ptr + pid * 3 + (k - 6)).to(tl.float32)
        d = _clampf((cand - med) * vk, -8.0, 8.0)
        tl.store(dall_ptr + (pid * 9 + k) * 16 + j, d)
        if k < 3:
            off = 76 + k * 16
        elif k == 3:
            off = 124
        elif k < 6:
            off = 200 + (k - 4) * 16
        else:
            off = 272 + (k - 6) * 16
        tl.store(out + off + j, d.to(tl.bfloat16))
    for k in tl.static_range(3):
        spr = tl.load(spr_a_ptr + (pid * 3 + k) * 16 + j) * vu
        tl.store(out + 140 + k * 16 + j, spr.to(tl.bfloat16))
    c4 = tl.arange(0, 16)
    conf = tl.load(conf_a_ptr + pid * 12 + c4, mask=c4 < 12, other=0.0)
    tl.store(out + 188 + c4, conf.to(tl.bfloat16), mask=c4 < 12)
    for k in tl.static_range(2):
        spr = tl.load(spr_b_ptr + (pid * 2 + k) * 16 + j) * vmv
        tl.store(out + 232 + k * 16 + j, spr.to(tl.bfloat16))
    conf_b = tl.load(conf_b_ptr + pid * 8 + c4, mask=c4 < 8, other=0.0)
    tl.store(out + 264 + c4, conf_b.to(tl.bfloat16), mask=c4 < 8)
    trc = tl.load(trc_ptr + pid * 7 + c4, mask=c4 < 7, other=0.0)
    tl.store(out + 320 + c4, trc.to(tl.bfloat16), mask=c4 < 7)
    scv = tl.load(sc_ptr + r * 2 + c4, mask=c4 < 2, other=0.0)
    tl.store(out + 327 + c4, scv.to(tl.bfloat16), mask=c4 < 2)
    cv = tl.load(calm_ptr + r * 3 + c4, mask=c4 < 3, other=0.0)
    tl.store(out + 329 + c4, cv.to(tl.bfloat16), mask=c4 < 3)


@triton.jit
def _cand_ok(k: tl.constexpr, vu, vmv, vtr_ptr, pid):
    """Whether candidate k (0 base, 1-4 univariate, 5-6 multivariate, 7-9 trends) is valid."""
    if k == 0:
        return vu * 0 + 1
    elif k < 5:
        return vu
    elif k < 7:
        return vmv
    else:
        return tl.load(vtr_ptr + pid * 3 + (k - 7))


@triton.jit
def _wd(k: tl.constexpr, logits_ptr, dall_ptr, pid, j, ok, neg, mx, ssum):
    """0 + softmax_weight(k) * move(k - 1): the term of the sums over the candidates (each accumulator starts at 0)."""
    x = tl.load(logits_ptr + (pid * 10 + k) * 16 + j).to(tl.float32)
    w = tl.div_rn(libdevice.exp(tl.where(ok != 0, x, neg) - mx), ssum)
    return 0.0 + w * tl.load(dall_ptr + (pid * 9 + (k - 1)) * 16 + j)


@triton.jit
def _k_mix(
    logits_ptr,
    nar_ptr,
    dall_ptr,
    vu_ptr,
    vmv_ptr,
    vtr_ptr,
    base_ptr,
    bs0,
    out_ptr,
):
    """Softmax over the ten candidates (the invalid ones at -1e9 in bf16), the weighted sum of the moves, the narrowing towards
    the median, and the fused quantiles (16 steps x 41) of one (batch row, lead)."""
    pid = tl.program_id(0)
    r = pid // 7
    ld_ = pid % 7
    j = tl.arange(0, 16)
    neg = tl.full((1,), -1e9, dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
    vu = tl.load(vu_ptr + pid)
    vmv = tl.load(vmv_ptr + pid)
    mx = tl.full((16,), float("-inf"), dtype=tl.float32)
    for k in tl.static_range(10):
        ok = _cand_ok(k, vu, vmv, vtr_ptr, pid)
        x = tl.load(logits_ptr + (pid * 10 + k) * 16 + j).to(tl.float32)
        mx = tl.maximum(mx, tl.where(ok != 0, x, neg))
    ssum = tl.zeros((16,), dtype=tl.float32)
    for k in tl.static_range(10):
        ok = _cand_ok(k, vu, vmv, vtr_ptr, pid)
        x = tl.load(logits_ptr + (pid * 10 + k) * 16 + j).to(tl.float32)
        e = libdevice.exp(tl.where(ok != 0, x, neg) - mx)
        if k == 0:
            ssum = e
        else:
            ssum = ssum + e
    a0 = _wd(
        1,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(1, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    a1 = _wd(
        2,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(2, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    a2 = _wd(
        3,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(3, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    a3 = _wd(
        4,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(4, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    a4 = _wd(
        5,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(5, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    a5 = _wd(
        6,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(6, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    a6 = _wd(
        7,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(7, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    a7 = _wd(
        8,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(8, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    a8 = _wd(
        9,
        logits_ptr,
        dall_ptr,
        pid,
        j,
        _cand_ok(9, vu, vmv, vtr_ptr, pid),
        neg,
        mx,
        ssum,
    )
    # sum(dim=2) of the groups of 3, 1, 2 and 3 candidates: four accumulators added in order, the missing ones are 0
    g0 = ((a0 + a1) + a2) + 0.0
    g1 = ((a3 + 0.0) + 0.0) + 0.0
    g2 = ((a4 + a5) + 0.0) + 0.0
    g3 = ((a6 + a7) + a8) + 0.0
    move = ((g0 + g1) + g2) + g3
    vt0 = tl.load(vtr_ptr + pid * 3 + 0)
    vt1 = tl.load(vtr_ptr + pid * 3 + 1)
    vt2 = tl.load(vtr_ptr + pid * 3 + 2)
    anyact = tl.maximum(tl.maximum(vu, vmv), tl.maximum(vt0, tl.maximum(vt1, vt2))).to(
        tl.float32
    )
    nl = tl.load(nar_ptr + pid * 16 + j).to(tl.float32)
    g_nar = tl.div_rn(1.0, 1.0 + libdevice.exp(-nl)).to(tl.bfloat16).to(tl.float32)
    narrow = (anyact * g_nar) * 0.800000011920929
    q = tl.arange(0, 64)
    mq = q < 41
    row = 16 * ld_ + j
    base = tl.load(
        base_ptr + r * bs0 + row[:, None] * 41 + q[None, :], mask=mq[None, :], other=0.0
    )
    med = tl.load(base_ptr + r * bs0 + row * 41 + 20)
    fused = (base + move[:, None]) - narrow[:, None] * (base - med[:, None])
    tl.store(
        out_ptr + (r * 112 + row[:, None]) * 41 + q[None, :], fused, mask=mq[None, :]
    )


@triton.jit(do_not_specialize=["R", "V", "ls0", "ls1"])
def _k_decode(
    fused_ptr, base_ptr, loc_ptr, scale_ptr, ls0, ls1, out_ptr, R, V, BR: tl.constexpr
):
    """The 9 reported quantiles (columns 4, 8, ..., 36 of the 41) of every (batch, variate, step): float64 sinh(clamp(z, +-12)) *
    scale + loc, as float32, made monotone with a running maximum. Variate 0 is read from the fused quantiles, the others from
    the base ones. Rows i = (b * V + v) * 112 + step."""
    i = tl.program_id(0) * BR + tl.arange(0, BR)
    mi = i < R
    bv = i // 112
    step = i % 112
    v = bv % V
    b = bv // V
    loc = tl.load(loc_ptr + b * ls0 + v * ls1, mask=mi, other=0.0)
    scale = tl.load(scale_ptr + b * ls0 + v * ls1, mask=mi, other=0.0)
    run = tl.zeros((BR,), dtype=tl.float32)
    for c in tl.static_range(9):
        zf = tl.load(
            fused_ptr + (b * 112 + step) * 41 + 4 + 4 * c, mask=mi & (v == 0), other=0.0
        )
        zb = tl.load(base_ptr + i * 41 + 4 + 4 * c, mask=mi & (v != 0), other=0.0)
        z = tl.where(v == 0, zf, zb).to(tl.float64)
        z = tl.where(z < -12.0, -12.0, tl.where(z > 12.0, 12.0, z))
        qv = (libdevice.sinh(z) * scale + loc).to(tl.float32)
        if c == 0:
            run = qv
        else:
            take = (qv != qv) | ((run == run) & (qv >= run))
            run = tl.where(take, qv, run)
        tl.store(out_ptr + i * 9 + c, run, mask=mi)


# ---------------------------------------------------------------------------------------------------------
# Causal per-patch features of the context (float64 statistics, odd-symmetric asinh channels)
# ---------------------------------------------------------------------------------------------------------
@triton.jit
def _max_combine(a, b):
    return tl.maximum(a, b)


@triton.jit(do_not_specialize=["V", "PAD", "LP", "cs0", "cs1", "L"])
def _k_f1(
    ctx_ptr,
    cs0,
    cs1,
    V,
    L,
    PAD,
    LP,
    obs_ptr,
    xd_ptr,
    xo_ptr,
    cw_ptr,
    lsi_ptr,
    BLK: tl.constexpr,
):
    """One program per row: the observed flags, the zero-filled values, their product (input of the running sum), the running count
    of observed values (integers: the scan is exact) and the running last observed index. The left padding of the context is NaN."""
    row = tl.program_id(0)
    b = row // V
    v = row % V
    carry_w = tl.sum(tl.zeros((1,), dtype=tl.float64), axis=0)
    carry_i = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0)
    for s0 in range(0, LP, BLK):
        i = s0 + tl.arange(0, BLK)
        m = i < LP
        src = i - PAD
        x = tl.load(
            ctx_ptr + b * cs0 + v * cs1 + src, mask=(src >= 0) & m, other=float("nan")
        ).to(tl.float64)
        obs = (x - x) == 0.0
        xd = tl.where(obs, x, 0.0)
        od = obs.to(tl.float64)
        cw = tl.cumsum(od, axis=0) + carry_w
        carry_w = carry_w + tl.sum(tl.where(m, od, 0.0), axis=0)
        li = tl.maximum(
            tl.associative_scan(tl.where(obs, i, 0), 0, _max_combine), carry_i
        )
        carry_i = tl.max(tl.where(m, li, 0), axis=0)
        o = row * LP + i
        tl.store(obs_ptr + o, obs.to(tl.int8), mask=m)
        tl.store(xd_ptr + o, xd, mask=m)
        tl.store(xo_ptr + o, xd * od, mask=m)
        tl.store(cw_ptr + o, cw, mask=m)
        tl.store(lsi_ptr + o, li, mask=m)


@triton.jit(do_not_specialize=["LP"])
def _k_f2(
    cx_ptr, cw_ptr, xd_ptr, obs_ptr, m2_ptr, da_ptr, dc_ptr, LP, BLK: tl.constexpr
):
    """Inputs of the running sums of squares and of absolute steps, and the running count of valid steps (exact)."""
    row = tl.program_id(0)
    carry = tl.sum(tl.zeros((1,), dtype=tl.float64), axis=0)
    for s0 in range(0, LP, BLK):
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
        dc = tl.cumsum(both_d, axis=0) + carry
        carry = carry + tl.sum(tl.where(m, both_d, 0.0), axis=0)
        tl.store(dc_ptr + o, dc, mask=m)


@triton.jit(do_not_specialize=["LP", "N", "R"])
def _k_f3(
    cx_ptr,
    cw_ptr,
    m2_ptr,
    da_ptr,
    dc_ptr,
    lsi_ptr,
    xd_ptr,
    obs_ptr,
    kc,
    args_ptr,
    loc_ptr,
    scale_ptr,
    last_ptr,
    fs_ptr,
    valid_ptr,
    LP,
    N,
    R,
    PB: tl.constexpr,
):
    """Per patch (one program per row and block of PB patches): the end-of-patch statistics (running mean, standard deviation,
    mean absolute step, last value), the local statistics of its 32 values, the arguments of the four asinh channels and the
    frame statistics that do not need an asinh. args[row, patch, :] = [causal value 32 | causal step 32 | local value 32 | location shift]."""
    row = tl.program_id(0)
    pn = tl.program_id(1) * PB + tl.arange(0, PB)
    mp_ = pn < N
    eps = tl.load(kc + 0)
    big = tl.load(kc + 1)
    big4 = tl.load(kc + 2)
    one = tl.load(kc + 3)
    zero = tl.load(kc + 4)
    five = tl.load(kc + 5)
    six = tl.load(kc + 6)
    third = tl.load(kc + 7)
    fourth = tl.load(kc + 8)
    eighth = tl.load(kc + 9)
    k32 = tl.arange(0, 32)
    # end-of-patch statistics for patch n (cur) and for the previous patch (prv: patch 0 uses itself)
    prev_n = tl.where(pn > 0, pn - 1, pn)
    for which in tl.static_range(2):
        if which == 0:
            e = row * LP + pn * 32 + 31
        else:
            e = row * LP + prev_n * 32 + 31
        cx = tl.load(cx_ptr + e, mask=mp_, other=0.0)
        cw = tl.load(cw_ptr + e, mask=mp_, other=1.0)
        m2 = tl.load(m2_ptr + e, mask=mp_, other=0.0)
        da = tl.load(da_ptr + e, mask=mp_, other=0.0)
        dcn = tl.load(dc_ptr + e, mask=mp_, other=1.0)
        den = _clamp_min(cw, one)
        loc_w = cx / den
        var = _clamp_min(m2 / _clamp_min(den - one, one), zero)
        raw_std = tl.sqrt(var)
        raw_mase = da / _clamp_min(dcn, one)
        scale_w = tl.where(raw_std > eps, raw_std, one)
        mase_w = tl.where(raw_mase > eps, raw_mase, scale_w)
        if which == 0:
            p_loc = loc_w
            p_scale = scale_w
            p_mase = mase_w
            p_cum = cw
            li = tl.load(lsi_ptr + e, mask=mp_, other=0)
            lv = tl.load(xd_ptr + row * LP + li, mask=mp_, other=0.0)
            last_val = tl.where(cw > 0, lv, zero)
        else:
            prev_loc = loc_w
            prev_scale = scale_w
    # the 32 values of the patch
    pos = pn[:, None] * 32 + k32[None, :]
    o = row * LP + pos
    m2d = mp_[:, None]
    xp = tl.load(xd_ptr + o, mask=m2d, other=0.0)
    ob = (tl.load(obs_ptr + o, mask=m2d, other=0) != 0) & m2d
    od = ob.to(tl.float64)
    mprev = m2d & (pos >= 1)
    xprev = tl.load(xd_ptr + o - 1, mask=mprev, other=0.0)
    obprev = (tl.load(obs_ptr + o - 1, mask=mprev, other=0) != 0) & mprev
    both = ob & obprev
    df = tl.where(both, xp - xprev, zero)
    np_obs = _clamp_min(tl.sum(od, axis=1), one)
    lmean = tl.reshape(_lsumc(xp * od, PB, 32 * 64 + 1), [PB]) / np_obs
    dl = xp - lmean[:, None]
    lvar = _clamp_min(
        tl.reshape(_lsumc((dl * dl) * od, PB, 32 * 64 + 1), [PB]) / np_obs, zero
    )
    lstd = tl.sqrt(lvar)
    lsc = _clamp_min(_maximum(lstd, p_mase), eps)
    base = args_ptr + (row * N + pn[:, None]) * 128
    sc = p_scale[:, None]
    tl.store(
        base + k32[None, :], _clampf((xp - p_loc[:, None]) / sc, -big, big), mask=m2d
    )
    tl.store(base + 32 + k32[None, :], _clampf(df / sc, -big, big), mask=m2d)
    tl.store(
        base + 64 + k32[None, :],
        _clampf((xp - lmean[:, None]) / lsc[:, None], -big, big),
        mask=m2d,
    )
    ls_arg = _clampf((p_loc - prev_loc) / (p_scale + eps), -big4, big4)
    tl.store(args_ptr + (row * N + pn) * 128 + 96, ls_arg, mask=mp_)
    ro = row * N + pn
    tl.store(loc_ptr + ro, p_loc, mask=mp_)
    tl.store(scale_ptr + ro, p_scale, mask=mp_)
    tl.store(last_ptr + ro, last_val, mask=mp_)
    # frame statistics (float64 arithmetic, then rounded to float32); tensor / 3.0 is a multiplication by the reciprocal
    lsd = (
        _clampf(libdevice.log((p_scale + eps) / (prev_scale + eps)), -five, five)
        * third
    )
    snr = _clampf(libdevice.log((p_scale + eps) / (p_mase + eps)), -six, six) * fourth
    calm = _clampf(libdevice.log((lstd + eps) / (p_scale + eps)), -six, six) * fourth
    nob = libdevice.log1p(p_cum) * eighth
    tl.store(fs_ptr + ro * 5 + 0, lsd.to(tl.float32), mask=mp_)
    tl.store(fs_ptr + ro * 5 + 2, snr.to(tl.float32), mask=mp_)
    tl.store(fs_ptr + ro * 5 + 3, calm.to(tl.float32), mask=mp_)
    tl.store(fs_ptr + ro * 5 + 4, nob.to(tl.float32), mask=mp_)
    tl.store(valid_ptr + ro, (tl.sum(od, axis=1) > 0).to(tl.int8), mask=mp_)


@triton.jit(do_not_specialize=["LP", "N"])
def _k_f4(az_ptr, xd_ptr, obs_ptr, kc, fs_ptr, patches_ptr, plo_ptr, fslo_ptr, LP, N):
    """The patch features (B, V, N, 133) float32: the four value channels (asinh of the arguments where observed) and the five frame
    statistics, the location shift (asinh / 3) being the one that needed the asinh."""
    pid = tl.program_id(0)
    row = pid // N
    n = pid % N
    third = tl.load(kc + 7)
    k32 = tl.arange(0, 32)
    pos = n * 32 + k32
    o = row * LP + pos
    ob = tl.load(obs_ptr + o) != 0
    prevok = pos >= 1
    obp = (tl.load(obs_ptr + o - 1, mask=prevok, other=0) != 0) & prevok
    both = ob & obp
    base_az = az_ptr + pid * 128
    out = patches_ptr + pid * 133
    lo = plo_ptr + pid * 133
    v0 = tl.where(ob, tl.load(base_az + k32), 0.0).to(tl.float32)
    tl.store(out + k32, v0)
    tl.store(lo + k32, v0.to(tl.bfloat16))
    v1 = tl.where(both, tl.load(base_az + 32 + k32), 0.0).to(tl.float32)
    tl.store(out + 32 + k32, v1)
    tl.store(lo + 32 + k32, v1.to(tl.bfloat16))
    v2 = tl.where(ob, tl.load(base_az + 64 + k32), 0.0).to(tl.float32)
    tl.store(out + 64 + k32, v2)
    tl.store(lo + 64 + k32, v2.to(tl.bfloat16))
    v3 = ob.to(tl.float32)
    tl.store(out + 96 + k32, v3)
    tl.store(lo + 96 + k32, v3.to(tl.bfloat16))
    c8 = tl.arange(0, 8)
    ms = c8 < 5
    fs = tl.load(fs_ptr + pid * 5 + c8, mask=ms, other=0.0)
    shift = (tl.load(base_az + 96) * third).to(tl.float32)
    fs = tl.where(c8 == 1, shift, fs)
    tl.store(fs_ptr + pid * 5 + c8, fs, mask=ms)
    tl.store(out + 128 + c8, fs, mask=ms)
    tl.store(lo + 128 + c8, fs.to(tl.bfloat16), mask=ms)
    if n == N - 1:
        tl.store(fslo_ptr + row * 5 + c8, fs.to(tl.bfloat16), mask=ms)


def features_forward(model, context: torch.Tensor) -> dict:
    """`BasinTiny._compute_causal_patch_features` for context (B, V, L) float32 (NaN = missing): the strictly causal float64
    statistics per patch and the patch features. The running sums of float64 values that are not integers (the three
    `cumsum` calls) stay ATen calls, the counts are scanned in the kernels (integers add exactly in any order)."""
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
    _kernel(_k_f1, 4, 2, BLK=1024)(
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
    _kernel(_k_f2, 4, 2, BLK=1024)((rows,), cx, cw, xd, obs8, m2in, dain, dc, lp)
    m2 = m2in.cumsum(dim=-1)
    cda = dain.cumsum(dim=-1)
    args = _empty((b, v, n, 128), dtype=f64, device=dev)
    loc = _empty((b, v, n), dtype=f64, device=dev)
    scale = _empty((b, v, n), dtype=f64, device=dev)
    last = _empty((b, v, n), dtype=f64, device=dev)
    fs = _empty((b, v, n, 5), dtype=torch.float32, device=dev)
    valid = _empty((b, v, n), dtype=torch.bool, device=dev)
    pb = 8
    _kernel(_k_f3, 4, 2, PB=pb)(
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
    _kernel(_k_f4, 2, 2)(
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


# ---------------------------------------------------------------------------------------------------------
# Coupling of the variates: recent-vs-global gated cross-variate correlation of the (z, observed) series
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["Lw", "OFF", "LZ", "z_ptr", "m_ptr"])
def _k_c_pair(
    z_ptr,
    m_ptr,
    OFF,
    LZ,
    Lw,
    yn_ptr,
    dyn_ptr,
    std_ptr,
    N: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
):
    """`_corr_pair` of the window [OFF, OFF + Lw) of one row of z and m (length LZ), with every sum in the order of PyTorch's CUDA
    reduction: the normalised centred series yn (bf16, Lw values), the normalised centred differences dyn (bf16, Lw - 1 values) and
    the standard deviation. C1: configuration of the sums over Lw values, C2 over Lw - 1."""
    row = tl.program_id(0)
    i = tl.arange(0, N)
    mk = i < Lw
    z = tl.where(mk, tl.load(z_ptr + row * LZ + OFF + i, mask=mk, other=0.0), 0.0)
    m = tl.where(mk, tl.load(m_ptr + row * LZ + OFF + i, mask=mk, other=0.0), 0.0)
    n_m = _clamp_min(tl.sum(m, axis=0), 1.0)
    mu = tl.div_rn(_s1(z * m, N, C1), n_m)
    yc = tl.where(mk, (z - mu) * m, 0.0)
    ss = _s1(yc * yc, N, C1)
    den = _clamp_min(tl.sqrt_rn(ss), 1e-6)
    tl.store(yn_ptr + row * Lw + i, tl.div_rn(yc, den).to(tl.bfloat16), mask=mk)
    tl.store(std_ptr + row, tl.sqrt_rn(tl.div_rn(ss, n_m)))
    # differences
    md = i < Lw - 1
    z0 = tl.load(z_ptr + row * LZ + OFF + i, mask=md, other=0.0)
    z1 = tl.load(z_ptr + row * LZ + OFF + i + 1, mask=md, other=0.0)
    m0 = tl.load(m_ptr + row * LZ + OFF + i, mask=md, other=0.0)
    m1 = tl.load(m_ptr + row * LZ + OFF + i + 1, mask=md, other=0.0)
    dm = tl.where(md, m1 * m0, 0.0)
    dy = tl.where(md, (z1 - z0) * dm, 0.0)
    dmu = tl.div_rn(_s1(dy, N, C2), _clamp_min(tl.sum(dm, axis=0), 1.0))
    dyc = tl.where(md, (dy - dmu) * dm, 0.0)
    dss = _s1(dyc * dyc, N, C2)
    dden = _clamp_min(tl.sqrt_rn(dss), 1e-6)
    tl.store(
        dyn_ptr + row * (Lw - 1) + i, tl.div_rn(dyc, dden).to(tl.bfloat16), mask=md
    )


@triton.jit(do_not_specialize=["L", "z_ptr", "m_ptr"])
def _k_c_g1(
    z_ptr,
    m_ptr,
    yn_ptr,
    dy_ptr,
    dms_ptr,
    std_ptr,
    L,
    N: tl.constexpr,
    C1: tl.constexpr,
):
    """First part of the global `_corr_pair` for a long window (the sums over L - 1 values stay ATen calls): yn, the standard
    deviation, the differences dy and the count of valid differences."""
    row = tl.program_id(0)
    i = tl.arange(0, N)
    mk = i < L
    z = tl.where(mk, tl.load(z_ptr + row * L + i, mask=mk, other=0.0), 0.0)
    m = tl.where(mk, tl.load(m_ptr + row * L + i, mask=mk, other=0.0), 0.0)
    n_m = _clamp_min(tl.sum(m, axis=0), 1.0)
    mu = tl.div_rn(_s1(z * m, N, C1), n_m)
    yc = tl.where(mk, (z - mu) * m, 0.0)
    ss = _s1(yc * yc, N, C1)
    den = _clamp_min(tl.sqrt_rn(ss), 1e-6)
    tl.store(yn_ptr + row * L + i, tl.div_rn(yc, den).to(tl.bfloat16), mask=mk)
    tl.store(std_ptr + row, tl.sqrt_rn(tl.div_rn(ss, n_m)))
    md = i < L - 1
    z0 = tl.load(z_ptr + row * L + i, mask=md, other=0.0)
    z1 = tl.load(z_ptr + row * L + i + 1, mask=md, other=0.0)
    m0 = tl.load(m_ptr + row * L + i, mask=md, other=0.0)
    m1 = tl.load(m_ptr + row * L + i + 1, mask=md, other=0.0)
    dm = tl.where(md, m1 * m0, 0.0)
    tl.store(dy_ptr + row * (L - 1) + i, tl.where(md, (z1 - z0) * dm, 0.0), mask=md)
    tl.store(dms_ptr + row, tl.sum(dm, axis=0))


@triton.jit(do_not_specialize=["L", "m_ptr", "dy_ptr"])
def _k_c_g2(m_ptr, dy_ptr, s3_ptr, dms_ptr, p4_ptr, L, N: tl.constexpr):
    """dyc = (dy - mean) * dm and its square (the product that is summed over the L - 1 differences)."""
    row = tl.program_id(0)
    i = tl.arange(0, N)
    md = i < L - 1
    m0 = tl.load(m_ptr + row * L + i, mask=md, other=0.0)
    m1 = tl.load(m_ptr + row * L + i + 1, mask=md, other=0.0)
    dm = tl.where(md, m1 * m0, 0.0)
    dy = tl.load(dy_ptr + row * (L - 1) + i, mask=md, other=0.0)
    dmu = tl.div_rn(tl.load(s3_ptr + row), _clamp_min(tl.load(dms_ptr + row), 1.0))
    dyc = tl.where(md, (dy - dmu) * dm, 0.0)
    tl.store(p4_ptr + row * (L - 1) + i, dyc * dyc, mask=md)


@triton.jit(do_not_specialize=["L", "m_ptr", "dy_ptr"])
def _k_c_g3(m_ptr, dy_ptr, s3_ptr, dms_ptr, s4_ptr, dyn_ptr, L, N: tl.constexpr):
    """dyn = bf16(dyc / max(sqrt(sum of squares), 1e-6))."""
    row = tl.program_id(0)
    i = tl.arange(0, N)
    md = i < L - 1
    m0 = tl.load(m_ptr + row * L + i, mask=md, other=0.0)
    m1 = tl.load(m_ptr + row * L + i + 1, mask=md, other=0.0)
    dm = tl.where(md, m1 * m0, 0.0)
    dy = tl.load(dy_ptr + row * (L - 1) + i, mask=md, other=0.0)
    dmu = tl.div_rn(tl.load(s3_ptr + row), _clamp_min(tl.load(dms_ptr + row), 1.0))
    dyc = (dy - dmu) * dm
    den = _clamp_min(tl.sqrt_rn(tl.load(s4_ptr + row)), 1e-6)
    tl.store(dyn_ptr + row * (L - 1) + i, tl.div_rn(dyc, den).to(tl.bfloat16), mask=md)


@triton.jit
def _clamp01_abs(x):
    """abs(x).clamp(0, 1) of a bf16 value held in float32."""
    a = tl.abs(x)
    return tl.where(a > 1.0, 1.0, a)


@triton.jit
def _maxnan(a, b):
    r = tl.where(a > b, a, b)
    r = tl.where(a != a, a, r)
    return tl.where(b != b, b, r)


@triton.jit
def _minnan(a, b):
    r = tl.where(a < b, a, b)
    r = tl.where(a != a, a, r)
    return tl.where(b != b, b, r)


@triton.jit(do_not_specialize=["V"])
def _k_c_combine(
    clg_ptr,
    cdg_ptr,
    stdg_ptr,
    clr_ptr,
    cdr_ptr,
    stdr_ptr,
    vj_ptr,
    out_ptr,
    V,
    HAS_R: tl.constexpr,
    VP: tl.constexpr,
):
    """w_pair[b, i, j] = 0.5 * (corr_max * valid[b, i, j])^2 with corr_max the larger of the level and the difference correlation of
    the whole history, lowered towards the recent one where the variate is active recently (all in bf16 as PyTorch computes it)."""
    b = tl.program_id(0)
    ii = tl.arange(0, VP)
    mi = ii < V
    m2 = mi[:, None] & mi[None, :]
    off = b * V * V + ii[:, None] * V + ii[None, :]
    clg = tl.load(clg_ptr + off, mask=m2, other=0.0).to(tl.float32)
    cdg = tl.load(cdg_ptr + off, mask=m2, other=0.0).to(tl.float32)
    cmax = _maxnan(_clamp01_abs(clg), _clamp01_abs(cdg))
    if HAS_R:
        clr = tl.load(clr_ptr + off, mask=m2, other=0.0).to(tl.float32)
        cdr = tl.load(cdr_ptr + off, mask=m2, other=0.0).to(tl.float32)
        crmax = _maxnan(_clamp01_abs(clr), _clamp01_abs(cdr))
        sg = tl.load(stdg_ptr + b * V + ii, mask=mi, other=0.0)
        sr = tl.load(stdr_ptr + b * V + ii, mask=mi, other=0.0)
        active = sr > 0.2 * _clamp_min(sg, 1e-6)
        mixed = (0.25 * cmax).to(tl.bfloat16).to(tl.float32) + (0.75 * crmax).to(
            tl.bfloat16
        ).to(tl.float32)
        mixed = mixed.to(tl.bfloat16).to(tl.float32)
        cmax = tl.where(active[None, :], _minnan(cmax, mixed), cmax)
    vj = tl.load(vj_ptr + off, mask=m2, other=0.0)
    t = cmax * vj
    tl.store(out_ptr + off, 0.5 * (t * t), mask=m2)


def _tile_of(n: int, outputs: int) -> int:
    """Width of the tile `_lsum` needs for rows of n values summed with `outputs` rows: chunks * lanes (* 4 when vectorised)."""
    vec, lanes, chunks = reduce_config(n, outputs)
    kk = 1
    while kk < chunks:
        kk *= 2
    return kk * lanes * (4 if vec else 1)


def coupling_forward(y_bv, m, valid_j_f):
    """`SurgicalCopyTrend._compute_cov_coupling` for z values y_bv (B, V, L) and observed flags m (B, V, L), float32, V > 1: the
    gated correlation of the variates of every batch row, (B, V, V) float32. Returns None when the layout of the sums is not covered."""
    b, v, l = y_bv.shape  # noqa: E741
    dev = y_bv.device
    rows = b * v
    n1 = _tile_of(l, rows)
    if n1 < l or (l - 1 < 128 and _tile_of(l - 1, rows) != n1) or n1 > 2048:
        return None
    c1 = _cfg(l, rows)
    bf = torch.bfloat16
    yn_g = _empty((b, v, l), dtype=bf, device=dev)
    dyn_g = _empty((b, v, l - 1), dtype=bf, device=dev)
    std_g = _empty((b, v), dtype=torch.float32, device=dev)
    if l - 1 < 128:
        _kernel(_k_c_pair, 4, 2, N=n1, C1=c1, C2=_cfg(l - 1, rows))(
            (rows,), y_bv, m, 0, l, l, yn_g, dyn_g, std_g
        )
    else:
        dy = _empty((b, v, l - 1), dtype=torch.float32, device=dev)
        dms = _empty((b, v), dtype=torch.float32, device=dev)
        _kernel(_k_c_g1, 4, 2, N=n1, C1=c1)((rows,), y_bv, m, yn_g, dy, dms, std_g, l)
        s3 = dy.sum(dim=-1, keepdim=True)
        p4 = _empty((b, v, l - 1), dtype=torch.float32, device=dev)
        _kernel(_k_c_g2, 4, 2, N=n1)((rows,), m, dy, s3, dms, p4, l)
        s4 = p4.sum(dim=-1, keepdim=True)
        _kernel(_k_c_g3, 4, 2, N=n1)((rows,), m, dy, s3, dms, s4, dyn_g, l)
    cl_g = torch.bmm(yn_g, yn_g.transpose(1, 2))
    cd_g = torch.bmm(dyn_g, dyn_g.transpose(1, 2))
    has_r = l >= 128
    if l > 128:
        n2 = _tile_of(128, rows)
        if _tile_of(127, rows) != n2:
            return None
        yn_r = _empty((b, v, 128), dtype=bf, device=dev)
        dyn_r = _empty((b, v, 127), dtype=bf, device=dev)
        std_r = _empty((b, v), dtype=torch.float32, device=dev)
        _kernel(_k_c_pair, 4, 2, N=n2, C1=_cfg(128, rows), C2=_cfg(127, rows))(
            (rows,), y_bv, m, l - 128, l, 128, yn_r, dyn_r, std_r
        )
        cl_r = torch.bmm(yn_r, yn_r.transpose(1, 2))
        cd_r = torch.bmm(dyn_r, dyn_r.transpose(1, 2))
    else:
        cl_r, cd_r, std_r = cl_g, cd_g, std_g
    out = _empty((b, v, v), dtype=torch.float32, device=dev)
    vp = 1
    while vp < v:
        vp *= 2
    _kernel(_k_c_combine, 2, 2, HAS_R=has_r, VP=vp)(
        (b,), cl_g, cd_g, std_g, cl_r, cd_r, std_r, valid_j_f, out, v
    )
    return out


# ---------------------------------------------------------------------------------------------------------
# Pattern lookup: log-spaced multi-resolution windows of the history and the distance of every earlier position to the last one
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["T", "z_ptr", "of_ptr"])
def _k_p_cnt(z_ptr, of_ptr, z64_ptr, cnt_ptr, T, BLK: tl.constexpr):
    """One program per row: z as float64 (input of the running sum, an ATen call) and the running count of observed values with a
    leading zero (integers: exact in any order). cnt[0] = 0, cnt[i] = number of observed values among the first i."""
    row = tl.program_id(0)
    carry = tl.sum(tl.zeros((1,), dtype=tl.float64), axis=0)
    tl.store(cnt_ptr + row * (T + 1), carry)
    for s0 in range(0, T, BLK):
        i = s0 + tl.arange(0, BLK)
        m = i < T
        z = tl.load(z_ptr + row * T + i, mask=m, other=0.0)
        of = tl.load(of_ptr + row * T + i, mask=m, other=0.0).to(tl.float64)
        tl.store(z64_ptr + row * T + i, z.to(tl.float64), mask=m)
        c = tl.cumsum(of, axis=0) + carry
        carry = carry + tl.sum(tl.where(m, of, 0.0), axis=0)
        tl.store(cnt_ptr + row * (T + 1) + i + 1, c, mask=m)


@triton.jit(do_not_specialize=["T", "cs_ptr", "cnt_ptr"])
def _k_p_wm(cs_ptr, cnt_ptr, mean_ptr, seen_ptr, lvl_ptr, rec_ptr, T, BS: tl.constexpr):
    """The pooled means (float32) and the 'seen' flags of the three resolutions (spans 1, 4, 16) at every position s = 0 .. T:
    mean = (sum over the span / max(count, 1)), seen = count >= span / 2; the level (mean of the 16-step resolution) and the count."""
    row = tl.program_id(0)
    S = T + 1
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    ms = s < S
    # running sums with the leading zero: tn0[i] = 0 (i = 0), cs[i - 1] otherwise
    t0s = tl.where(
        s > 0, tl.load(cs_ptr + row * T + s - 1, mask=ms & (s > 0), other=0.0), 0.0
    )
    n1s = tl.load(cnt_ptr + row * S + s, mask=ms, other=0.0)
    for k in tl.static_range(3):
        span = 1 if k == 0 else (4 if k == 1 else 16)
        first = tl.where(s - span > 0, s - span, 0)
        t0f = tl.where(
            first > 0,
            tl.load(cs_ptr + row * T + first - 1, mask=ms & (first > 0), other=0.0),
            0.0,
        )
        n1f = tl.load(cnt_ptr + row * S + first, mask=ms, other=0.0)
        d0 = t0s - t0f
        d1 = n1s - n1f
        mean = (d0 / _clamp_min(d1, 1.0)).to(tl.float32)
        cnt_f = d1.to(tl.float32)
        half = 0.5 if k == 0 else (2.0 if k == 1 else 8.0)
        seen = (cnt_f >= half).to(tl.float32)
        tl.store(mean_ptr + (row * 3 + k) * S + s, mean, mask=ms)
        tl.store(seen_ptr + (row * 3 + k) * S + s, seen, mask=ms)
        if k == 2:
            tl.store(lvl_ptr + row * S + s, mean, mask=ms)
            tl.store(rec_ptr + row * S + s, cnt_f, mask=ms)


@triton.jit(
    do_not_specialize=[
        "T",
        "mean_ptr",
        "seen_ptr",
        "lvl_ptr",
        "gidx_ptr",
        "km_ptr",
        "sq_ptr",
        "ft_ptr",
    ]
)
def _k_p_win(
    mean_ptr,
    seen_ptr,
    lvl_ptr,
    gidx_ptr,
    km_ptr,
    sq_ptr,
    ft_ptr,
    T,
    BS: tl.constexpr,
    BJ: tl.constexpr,
):
    """The window matrix at every position and its three bf16 operands of the distance products, stored transposed (row, window
    element, position): key mask, f squared and f, with f = (window - level) * mask."""
    row = tl.program_id(0)
    S = T + 1
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    j = tl.program_id(2) * BJ + tl.arange(0, BJ)
    ms = s < S
    mj = j < 160
    m2 = ms[:, None] & mj[None, :]
    idx = tl.load(gidx_ptr + s[:, None] * 160 + j[None, :], mask=m2, other=0)
    wm = tl.load(mean_ptr + row * 3 * S + idx, mask=m2, other=0.0)
    wk = tl.load(seen_ptr + row * 3 * S + idx, mask=m2, other=0.0)
    lvl = tl.load(lvl_ptr + row * S + s, mask=ms, other=0.0)
    f = (wm - lvl[:, None]) * wk
    o = row * 160 * S + j[None, :] * S + s[:, None]
    tl.store(km_ptr + o, wk.to(tl.bfloat16), mask=m2)
    tl.store(ft_ptr + o, f.to(tl.bfloat16), mask=m2)
    tl.store(sq_ptr + o, (f * f).to(tl.bfloat16), mask=m2)


@triton.jit(
    do_not_specialize=[
        "T",
        "ROWMUL",
        "Q",
        "mean_ptr",
        "seen_ptr",
        "lvl_ptr",
        "gidx_ptr",
        "lagw_ptr",
    ]
)
def _k_p_q(
    mean_ptr,
    seen_ptr,
    lvl_ptr,
    gidx_ptr,
    lagw_ptr,
    w_ptr,
    own_ptr,
    twg_ptr,
    sums_ptr,
    T,
    ROWMUL,
    Q,
    CFG: tl.constexpr,
    N: tl.constexpr,
):
    """The query of the distance products at position Q of row (program * ROWMUL): the weights (mask times the lag weights), the
    weighted own energy and the weighted cross term as bf16 vectors of 160 values, and the two float32 sums over them
    (sums[row] = [own sum, weight sum])."""
    pr = tl.program_id(0)
    row = pr * ROWMUL
    S = T + 1
    j = tl.arange(0, N)
    mj = j < 160
    idx = tl.load(gidx_ptr + Q * 160 + j, mask=mj, other=0)
    wm = tl.load(mean_ptr + row * 3 * S + idx, mask=mj, other=0.0)
    wk = tl.load(seen_ptr + row * 3 * S + idx, mask=mj, other=0.0)
    lvl = tl.load(lvl_ptr + row * S + Q)
    g = tl.where(mj, (wm - lvl) * wk, 0.0)
    weighted = tl.where(mj, wk * tl.load(lagw_ptr + j, mask=mj, other=0.0), 0.0)
    own = weighted * (g * g)
    twg = (weighted * g) * 2.0
    tl.store(w_ptr + pr * 160 + j, weighted.to(tl.bfloat16), mask=mj)
    tl.store(own_ptr + pr * 160 + j, own.to(tl.bfloat16), mask=mj)
    tl.store(twg_ptr + pr * 160 + j, twg.to(tl.bfloat16), mask=mj)
    tl.store(sums_ptr + pr * 2 + 0, _s1(own, N, CFG))
    tl.store(sums_ptr + pr * 2 + 1, _s1(weighted, N, CFG))


@triton.jit(
    do_not_specialize=[
        "T",
        "sh_ptr",
        "t1_ptr",
        "t2_ptr",
        "ok_ptr",
        "sums_ptr",
        "lvl_ptr",
        "rec_ptr",
    ]
)
def _k_p_dist(
    sh_ptr,
    t1_ptr,
    t2_ptr,
    ok_ptr,
    sums_ptr,
    lvl_ptr,
    rec_ptr,
    rel_ptr,
    ext_ptr,
    us_ptr,
    T,
    BS: tl.constexpr,
):
    """From the four products (bf16 (rows, 1, S): weights x mask, own energy x mask, weights x f^2, 2 w g x f): the distance
    relative to the energy of the query, the extra level distance and the 'usable' flag of every position (all float32 except the
    bf16 intermediate sums of the products, exactly as the PyTorch expression rounds them)."""
    row = tl.program_id(0)
    S = T + 1
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    ms = s < S
    shared = tl.load(sh_ptr + row * S + s, mask=ms, other=0.0).to(tl.float32)
    own_km = tl.load(ok_ptr + row * S + s, mask=ms, other=0.0).to(tl.float32)
    t1 = tl.load(t1_ptr + row * S + s, mask=ms, other=0.0).to(tl.float32)
    t2 = tl.load(t2_ptr + row * S + s, mask=ms, other=0.0).to(tl.float32)
    own_sum = tl.load(sums_ptr + row * 2 + 0)
    every = tl.load(sums_ptr + row * 2 + 1)
    fill = 0.25
    lacking = own_sum - own_km
    a = (t1 - t2).to(tl.bfloat16).to(tl.float32)
    b = (a + own_km).to(tl.bfloat16).to(tl.float32)
    num = b + fill * lacking
    den = _clamp_min(shared + fill * (every - shared), 1e-6)
    dist = tl.div_rn(num, den)
    energy = tl.div_rn(own_sum, _clamp_min(every, 1e-6))
    floor = energy + 1e-4
    rel = tl.div_rn(_clamp_min(dist, 0.0), floor)
    lvl = tl.load(lvl_ptr + row * S + s, mask=ms, other=0.0)
    lvl_at = tl.load(lvl_ptr + row * S + S - 1)
    dl = lvl - lvl_at
    ext = tl.div_rn(dl * dl, floor)
    rec = tl.load(rec_ptr + row * S + s, mask=ms, other=0.0)
    rec_at = tl.load(rec_ptr + row * S + S - 1)
    usable = (shared >= 0.02 * every) & (rec >= 1.0) & (s >= 16) & (rec_at >= 1.0)
    tl.store(rel_ptr + row * S + s, rel, mask=ms)
    tl.store(ext_ptr + row * S + s, ext, mask=ms)
    tl.store(us_ptr + row * S + s, usable.to(tl.int8), mask=ms)


def pattern_forward(sct, y, obs_f):
    """The pattern lookup for rows y (R, T) float32 (z values) and obs_f (R, T): returns a namespace with the distances
    `relative` and `extra` (R, S), `level` and `recent` (R, S), `usable` (R, S) bool (S = T + 1) and the transposed bf16 operands
    of the products (R, 160, S) for the self-check, the pooled means and flags and the constants."""
    rows, steps = y.shape
    dev = y.device
    c = sct._wconsts(steps, dev)
    s_len = c.s
    f32, f64, bf = torch.float32, torch.float64, torch.bfloat16
    z64 = _empty((rows, steps), dtype=f64, device=dev)
    cnt = _empty((rows, s_len), dtype=f64, device=dev)
    _kernel(_k_p_cnt, 4, 2, BLK=1024)((rows,), y, obs_f, z64, cnt, steps)
    cs = z64.cumsum(dim=-1)
    mean = _empty((rows, 3, s_len), dtype=f32, device=dev)
    seen = _empty((rows, 3, s_len), dtype=f32, device=dev)
    level = _empty((rows, s_len), dtype=f32, device=dev)
    recent = _empty((rows, s_len), dtype=f32, device=dev)
    _kernel(_k_p_wm, 4, 2, BS=256)(
        (rows, _cdiv(s_len, 256)), cs, cnt, mean, seen, level, recent, steps
    )
    km = _empty((rows, 160, s_len), dtype=bf, device=dev)
    sq = _empty((rows, 160, s_len), dtype=bf, device=dev)
    ft = _empty((rows, 160, s_len), dtype=bf, device=dev)
    _kernel(_k_p_win, 4, 2, BS=32, BJ=64)(
        (rows, _cdiv(s_len, 32), 3), mean, seen, level, c.gidx, km, sq, ft, steps
    )
    n160 = _tile_of(160, rows)
    cfg160 = _cfg(160, rows)
    lagw = sct.lag_weights
    w_lo = _empty((rows, 1, 160), dtype=bf, device=dev)
    own_lo = _empty((rows, 1, 160), dtype=bf, device=dev)
    twg_lo = _empty((rows, 1, 160), dtype=bf, device=dev)
    sums = _empty((rows, 2), dtype=f32, device=dev)
    _kernel(_k_p_q, 4, 2, CFG=cfg160, N=n160)(
        (rows,),
        mean,
        seen,
        level,
        c.gidx,
        lagw,
        w_lo,
        own_lo,
        twg_lo,
        sums,
        steps,
        1,
        s_len - 1,
    )
    shared = torch.bmm(w_lo, km)
    own_km = torch.bmm(own_lo, km)
    t1 = torch.bmm(w_lo, sq)
    t2 = torch.bmm(twg_lo, ft)
    rel = _empty((rows, s_len), dtype=f32, device=dev)
    ext = _empty((rows, s_len), dtype=f32, device=dev)
    us = _empty((rows, s_len), dtype=torch.bool, device=dev)
    _kernel(_k_p_dist, 4, 2, BS=256)(
        (rows, _cdiv(s_len, 256)),
        shared,
        t1,
        t2,
        own_km,
        sums,
        level,
        recent,
        rel,
        ext,
        us.view(torch.int8),
        steps,
    )
    return SimpleNamespace(
        relative=rel,
        extra=ext,
        level=level,
        recent=recent,
        usable=us,
        km=km,
        sq=sq,
        ft=ft,
        mean=mean,
        seen=seen,
        consts=c,
        s=s_len,
    )


# ---------------------------------------------------------------------------------------------------------
# Coupled scores, self-check of the pattern lookup and the gates of the analog candidates
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["S", "V", "rel_ptr", "ext_ptr", "wp_ptr"])
def _k_mv1(
    rel_ptr,
    ext_ptr,
    wp_ptr,
    relc_ptr,
    extc_ptr,
    wlo_ptr,
    wsum_ptr,
    S,
    V,
    NV: tl.constexpr,
    CFGV: tl.constexpr,
    BS: tl.constexpr,
):
    """For every batch row: the scores clamped to 1e4 as bf16 (operands of the coupling products), the coupling weights of the target
    variate as bf16 and their sum (float32, in the order of the CUDA sum over V values)."""
    b = tl.program_id(0)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    ms = s < S
    for v in range(0, V):
        r = tl.load(rel_ptr + (b * V + v) * S + s, mask=ms, other=0.0)
        e = tl.load(ext_ptr + (b * V + v) * S + s, mask=ms, other=0.0)
        tl.store(
            relc_ptr + (b * V + v) * S + s,
            tl.where(r > 1e4, 1e4, r).to(tl.bfloat16),
            mask=ms,
        )
        tl.store(
            extc_ptr + (b * V + v) * S + s,
            tl.where(e > 1e4, 1e4, e).to(tl.bfloat16),
            mask=ms,
        )
    if tl.program_id(1) == 0:
        j = tl.arange(0, NV)
        w = tl.load(wp_ptr + b * V * V + j, mask=j < V, other=0.0)
        tl.store(wlo_ptr + b * V + j, w.to(tl.bfloat16), mask=j < V)
        tl.store(wsum_ptr + b, _s1(w, NV, CFGV))


@triton.jit(
    do_not_specialize=[
        "S",
        "V",
        "rel_ptr",
        "ext_ptr",
        "mr_ptr",
        "me_ptr",
        "wsum_ptr",
        "lw_ptr",
        "sc_ptr",
        "hm_ptr",
    ]
)
def _k_mv2(
    rel_ptr,
    ext_ptr,
    mr_ptr,
    me_ptr,
    wsum_ptr,
    lw_ptr,
    sc_ptr,
    hm_ptr,
    S,
    V,
    BS: tl.constexpr,
):
    """The five scores (three univariate sharpnesses and two coupled): clamp(rel + level_weight * ext, 0, 1e6)."""
    b = tl.program_id(0)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    ms = s < S
    wsum = tl.load(wsum_ptr + b)
    denom = 1.0 + wsum
    ru = tl.load(rel_ptr + b * V * S + s, mask=ms, other=0.0)
    eu = tl.load(ext_ptr + b * V * S + s, mask=ms, other=0.0)
    rmv = tl.div_rn(
        ru + tl.load(mr_ptr + b * S + s, mask=ms, other=0.0).to(tl.float32), denom
    )
    emv = tl.div_rn(
        eu + tl.load(me_ptr + b * S + s, mask=ms, other=0.0).to(tl.float32), denom
    )
    for k in tl.static_range(5):
        lw = tl.load(lw_ptr + k)
        if k < 3:
            x = ru + lw * eu
        else:
            x = rmv + lw * emv
        tl.store(sc_ptr + (b * 5 + k) * S + s, _clampf(x, 0.0, 1e6), mask=ms)
    if tl.program_id(1) == 0:
        tl.store(hm_ptr + b, (wsum > 0.04).to(tl.int8))


@triton.jit(
    do_not_specialize=[
        "T", "V", "Q", "HOR", "sh_ptr", "ok_ptr", "t1_ptr", "t2_ptr", "sums_ptr", "lvl_ptr", "z_ptr", "msc_ptr",
        "ncp_ptr", "hm_ptr", "vr_ptr", "sc_out_ptr", "vu_ptr", "vmv_ptr"
    ]
)  # fmt: skip
def _k_gate(
    sh_ptr,
    ok_ptr,
    t1_ptr,
    t2_ptr,
    sums_ptr,
    lvl_ptr,
    z_ptr,
    msc_ptr,
    ncp_ptr,
    hm_ptr,
    vr_ptr,
    sc_out_ptr,
    vu_ptr,
    vmv_ptr,
    T,
    V,
    Q,
    HOR,
    DO_SC: tl.constexpr,
    CFG112: tl.constexpr,
    N112: tl.constexpr,
    BS: tl.constexpr,
):
    """Hold-out self-check of the pattern lookup at position Q = T - 112 (best earlier position, its forecast of the next 112 steps
    against the truth, relative to the naive step error) and the validity flags of the analog candidates of every lead:
    valid_u = valid & calm & pass, valid_mv = valid & coupled & calm & pass."""
    bi = tl.program_id(0)
    S = T + 1
    pass_t = tl.load(msc_ptr + (bi * 7) * 3 + 2) < 0.12
    has_sc = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0) > 0
    sc_pass = pass_t
    err = tl.sum(tl.zeros((1,), dtype=tl.float32), axis=0)
    if DO_SC:
        own_sum = tl.load(sums_ptr + bi * 2 + 0)
        every = tl.load(sums_ptr + bi * 2 + 1)
        en = tl.div_rn(own_sum, _clamp_min(every, 1e-6))
        best_v = tl.sum(tl.zeros((1,), dtype=tl.float32), axis=0) + 1e30
        best_i = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0)
        for s0 in range(0, S, BS):
            s = s0 + tl.arange(0, BS)
            m = s < S
            shared = tl.load(sh_ptr + bi * S + s, mask=m, other=0.0).to(tl.float32)
            own_km = tl.load(ok_ptr + bi * S + s, mask=m, other=0.0).to(tl.float32)
            t1 = tl.load(t1_ptr + bi * S + s, mask=m, other=0.0).to(tl.float32)
            t2 = tl.load(t2_ptr + bi * S + s, mask=m, other=0.0).to(tl.float32)
            lacking = own_sum - own_km
            a = (t1 - t2).to(tl.bfloat16).to(tl.float32)
            bb = (a + own_km).to(tl.bfloat16).to(tl.float32)
            num = bb + 0.25 * lacking
            den = _clamp_min(shared + 0.25 * (every - shared), 1e-6)
            d_sc = tl.div_rn(num, den)
            rel = tl.div_rn(_clamp_min(d_sc, 0.0), en + 1e-4)
            ok = (shared >= 0.02 * every) & (s + HOR <= Q) & (s >= 16) & m
            has_sc = has_sc | (tl.sum(ok.to(tl.int32), axis=0) > 0)
            masked = tl.where(ok, rel, 1e9)
            masked = tl.where(m, masked, 3e38)
            bv = tl.min(masked, axis=0)
            bidx = tl.min(tl.where(masked == bv, s, 2147483647), axis=0)
            take = bv < best_v
            best_i = tl.where(take, bidx, best_i)
            best_v = tl.where(take, bv, best_v)
        j = tl.arange(0, N112)
        mj = j < HOR
        zr = z_ptr + bi * V * T
        lvl_best = tl.load(lvl_ptr + bi * V * S + best_i)
        lvl_at = tl.load(lvl_ptr + bi * V * S + Q)
        ahead = tl.load(zr + best_i + j, mask=mj, other=0.0)
        pred = (ahead - lvl_best) + lvl_at
        true = tl.load(zr + Q + j, mask=mj, other=0.0)
        prev = tl.load(zr + Q - 1)
        inv112 = 0.008928571827709675  # float32(1 / 112): the factor of the mean over 112 values
        naive = _clamp_min(
            _s1(tl.where(mj, tl.abs(true - prev), 0.0), N112, CFG112) * inv112, 1e-4
        )
        mae = _s1(tl.where(mj, tl.abs(pred - true), 0.0), N112, CFG112) * inv112
        err = tl.div_rn(mae, naive)
        sc_pass = (has_sc & (err < 0.90)) | (tl.load(msc_ptr + (bi * 7) * 3 + 2) < 0.08)
        e10 = tl.where(err < 0.0, 0.0, tl.where(err > 10.0, 10.0, err))
        tl.store(sc_out_ptr + bi * 2 + 0, tl.where(has_sc, libdevice.log1p(e10), 0.0))
        tl.store(sc_out_ptr + bi * 2 + 1, has_sc.to(tl.float32))
    else:
        tl.store(sc_out_ptr + bi * 2 + 0, 0.0 * err)
        tl.store(sc_out_ptr + bi * 2 + 1, 0.0 * err)
    gate = (tl.load(ncp_ptr + bi) != 0) & sc_pass
    hm = tl.load(hm_ptr + bi) != 0
    ld_ = tl.arange(0, 8)
    ml = ld_ < 7
    vr = tl.load(vr_ptr + bi * 7 + ld_, mask=ml, other=0) != 0
    tl.store(vu_ptr + bi * 7 + ld_, (vr & gate).to(tl.int8), mask=ml)
    tl.store(vmv_ptr + bi * 7 + ld_, (vr & hm & gate).to(tl.int8), mask=ml)


@triton.jit
def _softplus(x):
    """F.softplus(x) (beta 1, threshold 20) of a float32 tensor."""
    e = libdevice.exp(x)
    # libdevice's log1p flushes subnormal arguments (CUDA's returns them): for those log1p(e) = e
    return tl.where(x > 20.0, x, tl.where(e < 1.17549435e-38, e, libdevice.log1p(e)))


@triton.jit
def _sklansky20(
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    x7,
    x8,
    x9,
    x10,
    x11,
    x12,
    x13,
    x14,
    x15,
    x16,
    x17,
    x18,
    x19,
):
    """Inclusive scan of 20 vectors in the association of PyTorch's CUDA cumsum over the last dimension (Sklansky network)."""
    x1 = x1 + x0
    x3 = x3 + x2
    x5 = x5 + x4
    x7 = x7 + x6
    x9 = x9 + x8
    x11 = x11 + x10
    x13 = x13 + x12
    x15 = x15 + x14
    x17 = x17 + x16
    x19 = x19 + x18
    x2 = x2 + x1
    x3 = x3 + x1
    x6 = x6 + x5
    x7 = x7 + x5
    x10 = x10 + x9
    x11 = x11 + x9
    x14 = x14 + x13
    x15 = x15 + x13
    x18 = x18 + x17
    x19 = x19 + x17
    x4 = x4 + x3
    x5 = x5 + x3
    x6 = x6 + x3
    x7 = x7 + x3
    x12 = x12 + x11
    x13 = x13 + x11
    x14 = x14 + x11
    x15 = x15 + x11
    x8 = x8 + x7
    x9 = x9 + x7
    x10 = x10 + x7
    x11 = x11 + x7
    x12 = x12 + x7
    x13 = x13 + x7
    x14 = x14 + x7
    x15 = x15 + x7
    x16 = x16 + x15
    x17 = x17 + x15
    x18 = x18 + x15
    x19 = x19 + x15
    return (
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        x6,
        x7,
        x8,
        x9,
        x10,
        x11,
        x12,
        x13,
        x14,
        x15,
        x16,
        x17,
        x18,
        x19,
    )


@triton.jit(do_not_specialize=["R", "z_ptr", "y_ptr", "dw_ptr", "uw_ptr", "out_ptr"])
def _k_decode_q(y_ptr, z_ptr, dw_ptr, uw_ptr, out_ptr, R, BR: tl.constexpr):
    """The 41 monotone quantiles of every (batch, variate, step) from the head output y (rows of 32 steps x 42 bf16 values): the median
    is sigmoid(a) * z_last + delta, the steps down and up are softplus(logits) * weights summed outwards (the cumsum of PyTorch's CUDA
    kernel, a Sklansky network, over the reversed series for the lower half). Row i = (b * V + v) * 112 + step."""
    i = tl.program_id(0) * BR + tl.arange(0, BR)
    mi = i < R
    bv = i // 112
    step = i % 112
    yrow = (bv * 4 + step // 32) * 1344 + (step % 32) * 42
    z_last = tl.load(z_ptr + bv, mask=mi, other=0.0).to(tl.float32)
    a = tl.load(y_ptr + yrow, mask=mi, other=0.0).to(tl.float32)
    delta = tl.load(y_ptr + yrow + 1, mask=mi, other=0.0).to(tl.float32)
    g = tl.div_rn(1.0, 1.0 + libdevice.exp(-a))
    z_med = g * z_last + delta
    u0 = _softplus(
        tl.load(y_ptr + yrow + 22, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 0)
    u1 = _softplus(
        tl.load(y_ptr + yrow + 23, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 1)
    u2 = _softplus(
        tl.load(y_ptr + yrow + 24, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 2)
    u3 = _softplus(
        tl.load(y_ptr + yrow + 25, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 3)
    u4 = _softplus(
        tl.load(y_ptr + yrow + 26, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 4)
    u5 = _softplus(
        tl.load(y_ptr + yrow + 27, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 5)
    u6 = _softplus(
        tl.load(y_ptr + yrow + 28, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 6)
    u7 = _softplus(
        tl.load(y_ptr + yrow + 29, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 7)
    u8 = _softplus(
        tl.load(y_ptr + yrow + 30, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 8)
    u9 = _softplus(
        tl.load(y_ptr + yrow + 31, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 9)
    u10 = _softplus(
        tl.load(y_ptr + yrow + 32, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 10)
    u11 = _softplus(
        tl.load(y_ptr + yrow + 33, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 11)
    u12 = _softplus(
        tl.load(y_ptr + yrow + 34, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 12)
    u13 = _softplus(
        tl.load(y_ptr + yrow + 35, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 13)
    u14 = _softplus(
        tl.load(y_ptr + yrow + 36, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 14)
    u15 = _softplus(
        tl.load(y_ptr + yrow + 37, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 15)
    u16 = _softplus(
        tl.load(y_ptr + yrow + 38, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 16)
    u17 = _softplus(
        tl.load(y_ptr + yrow + 39, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 17)
    u18 = _softplus(
        tl.load(y_ptr + yrow + 40, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 18)
    u19 = _softplus(
        tl.load(y_ptr + yrow + 41, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(uw_ptr + 19)
    (
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        c9,
        c10,
        c11,
        c12,
        c13,
        c14,
        c15,
        c16,
        c17,
        c18,
        c19,
    ) = _sklansky20(
        u0,
        u1,
        u2,
        u3,
        u4,
        u5,
        u6,
        u7,
        u8,
        u9,
        u10,
        u11,
        u12,
        u13,
        u14,
        u15,
        u16,
        u17,
        u18,
        u19,
    )
    d0 = _softplus(
        tl.load(y_ptr + yrow + 21, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 19)
    d1 = _softplus(
        tl.load(y_ptr + yrow + 20, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 18)
    d2 = _softplus(
        tl.load(y_ptr + yrow + 19, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 17)
    d3 = _softplus(
        tl.load(y_ptr + yrow + 18, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 16)
    d4 = _softplus(
        tl.load(y_ptr + yrow + 17, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 15)
    d5 = _softplus(
        tl.load(y_ptr + yrow + 16, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 14)
    d6 = _softplus(
        tl.load(y_ptr + yrow + 15, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 13)
    d7 = _softplus(
        tl.load(y_ptr + yrow + 14, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 12)
    d8 = _softplus(
        tl.load(y_ptr + yrow + 13, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 11)
    d9 = _softplus(
        tl.load(y_ptr + yrow + 12, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 10)
    d10 = _softplus(
        tl.load(y_ptr + yrow + 11, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 9)
    d11 = _softplus(
        tl.load(y_ptr + yrow + 10, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 8)
    d12 = _softplus(
        tl.load(y_ptr + yrow + 9, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 7)
    d13 = _softplus(
        tl.load(y_ptr + yrow + 8, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 6)
    d14 = _softplus(
        tl.load(y_ptr + yrow + 7, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 5)
    d15 = _softplus(
        tl.load(y_ptr + yrow + 6, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 4)
    d16 = _softplus(
        tl.load(y_ptr + yrow + 5, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 3)
    d17 = _softplus(
        tl.load(y_ptr + yrow + 4, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 2)
    d18 = _softplus(
        tl.load(y_ptr + yrow + 3, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 1)
    d19 = _softplus(
        tl.load(y_ptr + yrow + 2, mask=mi, other=0.0).to(tl.float32)
    ) * tl.load(dw_ptr + 0)
    (
        e0,
        e1,
        e2,
        e3,
        e4,
        e5,
        e6,
        e7,
        e8,
        e9,
        e10,
        e11,
        e12,
        e13,
        e14,
        e15,
        e16,
        e17,
        e18,
        e19,
    ) = _sklansky20(
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
        d8,
        d9,
        d10,
        d11,
        d12,
        d13,
        d14,
        d15,
        d16,
        d17,
        d18,
        d19,
    )
    o = out_ptr + i * 41
    tl.store(o + 0, z_med - e19, mask=mi)
    tl.store(o + 1, z_med - e18, mask=mi)
    tl.store(o + 2, z_med - e17, mask=mi)
    tl.store(o + 3, z_med - e16, mask=mi)
    tl.store(o + 4, z_med - e15, mask=mi)
    tl.store(o + 5, z_med - e14, mask=mi)
    tl.store(o + 6, z_med - e13, mask=mi)
    tl.store(o + 7, z_med - e12, mask=mi)
    tl.store(o + 8, z_med - e11, mask=mi)
    tl.store(o + 9, z_med - e10, mask=mi)
    tl.store(o + 10, z_med - e9, mask=mi)
    tl.store(o + 11, z_med - e8, mask=mi)
    tl.store(o + 12, z_med - e7, mask=mi)
    tl.store(o + 13, z_med - e6, mask=mi)
    tl.store(o + 14, z_med - e5, mask=mi)
    tl.store(o + 15, z_med - e4, mask=mi)
    tl.store(o + 16, z_med - e3, mask=mi)
    tl.store(o + 17, z_med - e2, mask=mi)
    tl.store(o + 18, z_med - e1, mask=mi)
    tl.store(o + 19, z_med - e0, mask=mi)
    tl.store(o + 20, z_med, mask=mi)
    tl.store(o + 21, z_med + c0, mask=mi)
    tl.store(o + 22, z_med + c1, mask=mi)
    tl.store(o + 23, z_med + c2, mask=mi)
    tl.store(o + 24, z_med + c3, mask=mi)
    tl.store(o + 25, z_med + c4, mask=mi)
    tl.store(o + 26, z_med + c5, mask=mi)
    tl.store(o + 27, z_med + c6, mask=mi)
    tl.store(o + 28, z_med + c7, mask=mi)
    tl.store(o + 29, z_med + c8, mask=mi)
    tl.store(o + 30, z_med + c9, mask=mi)
    tl.store(o + 31, z_med + c10, mask=mi)
    tl.store(o + 32, z_med + c11, mask=mi)
    tl.store(o + 33, z_med + c12, mask=mi)
    tl.store(o + 34, z_med + c13, mask=mi)
    tl.store(o + 35, z_med + c14, mask=mi)
    tl.store(o + 36, z_med + c15, mask=mi)
    tl.store(o + 37, z_med + c16, mask=mi)
    tl.store(o + 38, z_med + c17, mask=mi)
    tl.store(o + 39, z_med + c18, mask=mi)
    tl.store(o + 40, z_med + c19, mask=mi)


def _residual_mlp_ref(head, x):
    return F.linear(F.silu(F.linear(x, head.w1, head.b1)), head.w2, head.b2) + F.linear(
        x, head.ws, head.bs
    )


def _residual_mlp_tri(head, x):
    """A ResidualMLP (384 -> 768 -> 1344 and the 384 -> 1344 skip) of the decoder tokens x (M, 384) bf16 as two kernels."""
    m = x.shape[0]
    bm, wp = _tiles(m)
    hid = _empty((m, 768), dtype=torch.bfloat16, device=x.device)
    _kernel(_k_lin, wp, 3, N=768, K=384, SILU=True, BM=bm, BN=64, BK=64)(
        (_cdiv(m, bm), 12), x, head.w1, head.b1, hid, m
    )
    y = _empty((m, 1344), dtype=torch.bfloat16, device=x.device)
    _kernel(_k_lin_pair, wp, 3, N=1344, K1=768, K2=384, BM=bm, BN=64, BK=64)(
        (_cdiv(m, bm), 21), hid, head.w2, head.b2, x, head.ws, head.bs, y, m
    )
    return y


def _residual_mlp_2(head, x):
    m = x.shape[0]
    device = x.device

    def pair(g):
        xr = _rand_bf16((m, 384), g, device)
        return _residual_mlp_ref(head, xr), _residual_mlp_tri(head, xr)

    if (
        _acc_ok(m, 384, 768, device)
        and _acc_ok(m, 768, 1344, device)
        and _acc_ok(m, 384, 1344, device)
        and _calibrated(("mlp2", m), pair, device)
    ):
        return _residual_mlp_tri(head, x)
    return _residual_mlp_ref(head, x)


def decode_forward(model, hlo, z_last, b: int, v: int):
    """`BasinTiny._decode_asinh_quantiles`: the 41 monotone quantiles (B, V, 112, 41) of the base forecast from the final-normed decoder
    tokens hlo (B * V * 4, 384) bf16 and the last z value (B, V, 1)."""
    head = model.head
    y = _residual_mlp_2(head, hlo)
    out = _empty((b, v, 112, 41), dtype=torch.float32, device=hlo.device)
    n = b * v * 112
    _kernel(_k_decode_q, 4, 2, BR=128)(
        (_cdiv(n, 128),), y, z_last, model.down_w, model.up_w, out, n
    )
    return out


class FusedHead(pt.SurgicalCopyTrend):
    """The copy/trend head with the stages that have Triton kernels replaced one by one (the other stages and the order of
    the stages are the PyTorch code)."""

    marks = None  # a list the profile tool shares with the model: (label, time) at the stage boundaries of the head

    def _mark(self, label: str):
        if self.marks is not None:
            self.marks.append((label, time.perf_counter()))

    def _triton_ok(self, steps: int, device) -> bool:
        return device.type == "cuda" and self.ld == torch.bfloat16 and steps >= 64

    @torch.no_grad()
    def _compute_cov_coupling(self, y_bv, m, var_mask, valid_j_f=None):
        if (
            valid_j_f is not None
            and self._triton_ok(y_bv.shape[-1], y_bv.device)
            and y_bv.shape[1] > 1
        ):
            out = coupling_forward(y_bv, m, valid_j_f)
            if out is not None:
                return out
        return super()._compute_cov_coupling(y_bv, m, var_mask, valid_j_f)

    def _compute_unchoked_trends(self, x_raw_work, obs_work, anchor_loc, anchor_scale):
        if not self._triton_ok(x_raw_work.shape[1], x_raw_work.device):
            return super()._compute_unchoked_trends(
                x_raw_work, obs_work, anchor_loc, anchor_scale
            )
        return trends_forward(self, x_raw_work, obs_work, anchor_loc, anchor_scale)

    def _pure_forward(
        self,
        h_origin,
        base_z_q,
        x_ctx,
        obs_ctx,
        anchor_loc,
        anchor_scale,
        var_mask,
        valid_j_f,
        final,
    ):
        fused = super().forward(
            h_origin,
            base_z_q,
            x_ctx,
            obs_ctx,
            anchor_loc,
            anchor_scale,
            var_mask,
            valid_j_f,
        )
        if not final:
            return fused
        q9 = pt.BasinTiny._invert_asinh(fused[..., 4:37:4], anchor_loc, anchor_scale)
        return q9.cummax(dim=-1).values

    def _k64(self, device):
        k = getattr(self, "_k64_cache", None)
        if k is None:
            k = self._k64_cache = torch.tensor(
                [1e-12, 1e5, 1.0, 0.0, 10.0], dtype=torch.float64, device=device
            )
        return k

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
        final: bool = False,
        h0_lo: torch.Tensor
        | None = None,  # (B, D) bf16: the pooled state of the target variate, in place of h_origin (then None)
    ) -> torch.Tensor:
        """Inference only: the fused forecast is computed for the target variate (the others keep the base forecast). With `final` the
        result is the model's output, the nine reported quantiles of every variate (B, V, 112, 9) after the decode and cummax."""
        b, v, steps = x_ctx.shape
        device = base_z_q.device
        if not self._triton_ok(steps, device) or v < 2:
            return self._pure_forward(
                h_origin,
                base_z_q,
                x_ctx,
                obs_ctx,
                anchor_loc,
                anchor_scale,
                var_mask,
                valid_j_f,
                final,
            )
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

    def _mixer_out(self, h0, m):
        """logits (M, 160) and nar (M, 16) of the mixer from its first hidden layer h0 (M, 192) bf16."""
        device = h0.device
        cat = getattr(self, "_mix_cat", None)
        if cat is None:
            cat = self._mix_cat = (
                torch.cat([self.w_mix, self.w_nar]).contiguous(),
                torch.cat([self.b_mix, self.b_nar]).contiguous(),
            )

        def ref(x):
            hid = F.silu(F.linear(x, self.w_m1, self.b_m1))
            return F.linear(hid, self.w_mix, self.b_mix), F.linear(
                hid, self.w_nar, self.b_nar
            )

        def tri(x):
            bm, wp = _tiles(m)
            hid = _lin(x, self.w_m1, self.b_m1, True)
            lg = _empty((m, 160), dtype=torch.bfloat16, device=device)
            nar = _empty((m, 16), dtype=torch.bfloat16, device=device)
            _kernel(_k_lin_cat, wp, 3, K=192, BM=bm, BN=16, BK=64)(
                (_cdiv(m, bm), 11), hid, cat[0], cat[1], lg, nar, m
            )
            return lg, nar

        def pair(g):
            x = _rand_bf16((m, 192), g, device)
            r, t = ref(x), tri(x)
            return torch.cat([r[0], r[1]], dim=1), torch.cat([t[0], t[1]], dim=1)

        if (
            _acc_ok(m, 192, 192, device)
            and _acc_ok(m, 192, 176, device)
            and _calibrated(("mixer", m), pair, device)
        ):
            return tri(h0)
        return ref(h0)

    @torch.no_grad()
    def _prep_readout_cache(self, y, obs_f):
        rows, steps = y.shape
        if not self._triton_ok(steps, y.device):
            return super()._prep_readout_cache(y, obs_f)
        c = self._wconsts(steps, y.device)
        p, leads = self.patch, self.leads
        s = steps + 1
        ypad = _empty((rows, steps + leads * p), dtype=torch.float32, device=y.device)
        complete = _empty((rows, leads, s), dtype=torch.bool, device=y.device)
        _kernel(_k_ro_prep, 4, 2, BS=32)(
            (rows, _cdiv(steps + leads * p, 32)),
            y,
            y.stride(0),
            obs_f,
            obs_f.stride(0),
            ypad,
            complete.view(torch.int8),
            steps,
        )
        ahead = ypad.unfold(1, leads * p, 1)
        return ahead, ahead.view(rows, s, leads, p), complete, c.lead_end, c.back

    @torch.no_grad()
    def _readout_shared(self, cache, level, usable):
        ahead, ahead_p, complete, lead_end, back = cache
        rows, s, leads, p = ahead_p.shape
        if not self._triton_ok(s - 1, level.device):
            return super()._readout_shared(cache, level, usable)
        dev = level.device
        valid = _empty((rows, leads), dtype=torch.bool, device=dev)
        not_ok = _empty((rows, leads, 1, s), dtype=torch.bool, device=dev)
        us = usable.view(torch.uint8)
        cp = complete.view(torch.uint8)
        _kernel(_k_ro_valid, 2, 2, BS=512)(
            (rows * leads,),
            us,
            us.stride(0),
            cp,
            cp.stride(0),
            cp.stride(1),
            cp.stride(2),
            lead_end.view(torch.uint8),
            valid.view(torch.int8),
            not_ok.view(torch.int8),
            s,
        )
        mm_t = _empty((rows, leads, s, 2 * p), dtype=torch.bfloat16, device=dev)
        moved_t, moved2_t = mm_t[..., :p], mm_t[..., p:]
        level_lo = _empty((rows, s), dtype=torch.bfloat16, device=dev)
        back_lo = _empty((s,), dtype=torch.bfloat16, device=dev)
        _kernel(_k_ro_moved, 4, 2, BS=16)(
            (rows, _cdiv(s, 16)),
            ahead,
            ahead.stride(0),
            level,
            level.stride(0),
            back,
            mm_t,
            level_lo,
            back_lo,
            s,
        )
        return SimpleNamespace(
            valid=valid,
            not_ok=not_ok,
            moved_lo=moved_t.permute(
                0, 2, 1, 3
            ),  # (row, position, lead, step), the layout of the PyTorch version, as a view
            moved2_lo=moved2_t.permute(0, 2, 1, 3),
            moved_t=moved_t,
            moved2_t=moved2_t,
            mm_t=mm_t,
            level_lo=level_lo,
            back_lo=back_lo,
        )

    @torch.no_grad()
    def _readout_all(self, cache, scored, level, usable, sharp, shared=None):
        ahead, ahead_p, complete, lead_end, back = cache
        rows, s, leads, p = ahead_p.shape
        if not self._triton_ok(s - 1, level.device):
            return super()._readout_all(cache, scored, level, usable, sharp, shared)
        k_cnt = scored.shape[1]
        dev = level.device
        if shared is None:
            shared = self._readout_shared(cache, level, usable)
        valid = shared.valid
        t = _empty((rows, leads, k_cnt, s), dtype=torch.float32, device=dev)
        n_rows = rows * leads * k_cnt
        _kernel(_k_ro_t, 4, 2, K=k_cnt, BS=512)(
            (n_rows,),
            scored,
            scored.stride(0),
            scored.stride(1),
            shared.not_ok.view(torch.uint8),
            shared.not_ok.stride(0),
            shared.not_ok.stride(1),
            shared.not_ok.stride(3),
            sharp,
            t,
            s,
        )
        sm = torch.softmax(t, dim=-1)
        wt_lo = _empty((rows, leads, k_cnt, s), dtype=torch.bfloat16, device=dev)
        pn = _empty((rows, leads, k_cnt, s), dtype=torch.float32, device=dev)
        pm = _empty((rows, leads, k_cnt, s), dtype=torch.float32, device=dev)
        _kernel(_k_ro_wt, 4, 2, K=k_cnt, BS=512)(
            (n_rows,),
            sm,
            valid.view(torch.int8),
            scored,
            scored.stride(0),
            scored.stride(1),
            wt_lo,
            pn,
            pm,
            s,
        )
        # the four contractions of the PyTorch version are einsums, which run as these batched products (bit-identical, tested)
        moved_t = getattr(shared, "moved_t", None)
        if moved_t is None:
            moved_t = shared.moved_lo.permute(0, 2, 1, 3).contiguous()
            moved2_t = shared.moved2_lo.permute(0, 2, 1, 3).contiguous()
        else:
            moved2_t = shared.moved2_t
        wt3 = wt_lo.view(rows * leads, k_cnt, s)
        mm_t = getattr(shared, "mm_t", None)
        if mm_t is None:
            mm_t = torch.cat([moved_t, moved2_t], dim=-1)
        # first and second are one product of the weights with [moved | moved2]: the same bits as two products (calibrated)
        if _calibrated(
            ("romerge", rows * leads, k_cnt, s),
            _romerge_pair(rows * leads, k_cnt, s, p),
            dev,
        ):
            fs = torch.bmm(wt3, mm_t.view(rows * leads, s, 2 * p))
        else:
            fs = torch.cat(
                [
                    torch.bmm(wt3, moved_t.reshape(rows * leads, s, p)),
                    torch.bmm(wt3, moved2_t.reshape(rows * leads, s, p)),
                ],
                dim=-1,
            )
        base_lvl = torch.bmm(
            wt_lo.view(rows, leads * k_cnt, s), shared.level_lo.view(rows, s, 1)
        ).view(rows, leads, k_cnt)
        mean_back = torch.bmm(
            wt_lo.view(1, rows * leads * k_cnt, s), shared.back_lo.view(1, s, 1)
        ).view(rows, leads, k_cnt)
        nsum = pn.sum(dim=-1)
        mean_score = pm.sum(dim=-1)
        level_at = level[:, -1:]
        rel_out = _empty((rows, leads, k_cnt, p), dtype=torch.float32, device=dev)
        abs_out = _empty((rows, leads, k_cnt, p), dtype=torch.bfloat16, device=dev)
        spread_out = _empty((rows, leads, k_cnt, p), dtype=torch.float32, device=dev)
        conf_out = _empty((rows, leads, k_cnt, 4), dtype=torch.float32, device=dev)
        _kernel(_k_ro_out, 2, 2, K=k_cnt)(
            (n_rows,),
            fs,
            base_lvl,
            mean_back,
            nsum,
            mean_score,
            level_at,
            level_at.stride(0),
            valid.view(torch.int8),
            rel_out,
            abs_out,
            spread_out,
            conf_out,
            rows,
        )
        return rel_out, abs_out, spread_out, conf_out, valid, ahead, mean_score


# ---------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------
class BasinTinyTriton(pt.BasinTiny):
    """`BasinTiny` whose layers run as Triton kernels (GPU, bf16). Configurations the kernels were not verified for (CPU,
    a single variate, very small or very large batches) run the code of the pure PyTorch version."""

    MAX_ROWS = 1024  # rows of a projection (rows x tokens) the matrix-product kernels were compared with cuBLAS for
    # The first forward of every shape (batch, variates, patches, variate mask) is also run through the pure PyTorch code on two
    # synthetic series and the results compared bit for bit; a shape that differs runs the pure code from then on. The kernels
    # add up in the order of the cuBLAS kernels of the GPU they were written on (RTX 5070, torch 2.12, CUDA 13): on another GPU
    # or library version this finds out whether that still holds. It costs about 50 ms once per shape; set to False to skip it.
    self_check = True
    # Where the bits differ (another GPU type rounds differently: plain PyTorch itself gives other bits there), a shape still runs
    # the kernels when the differences are within this tolerance (`close_enough`); None or 0 = only the same bits.
    tolerance = TOLERANCE
    marks = None  # a list: forward appends (label, time) at the stage boundaries (for the CPU-time breakdown of profile_triton.py)

    def _mark(self, label: str):
        if self.marks is not None:
            self.marks.append((label, time.perf_counter()))

    def __init__(self, cfg: pt.BasinTinyConfig = pt.BasinTinyConfig()):
        super().__init__(cfg)
        self.surgical_copy.__class__ = FusedHead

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
            self._verified = {}
            self.verify_counts = {}  # "exact" / "close" / "differs" -> number of shapes
            self.verify_worst = (
                0.0,
                0.0,
            )  # largest (median, p99) of the shapes accepted as "close"
            ref = float(self.cfg.logn_ref_time)
            # tensor / python scalar multiplies by the float32 reciprocal of the scalar
            self._inv_ref = float(np.float32(1.0) / np.float32(ref))
            self._inv_lref = float(np.float32(1.0) / np.float32(math.log(ref)))

    def _compute_causal_patch_features(self, context: torch.Tensor):
        if not self.tri:
            return super()._compute_causal_patch_features(context)
        return features_forward(self, context)

    def _tri_ok(self, b: int, v: int, s: int) -> bool:
        rows = b * v
        return (
            self.tri and v > 1 and 16 <= rows * s <= self.MAX_ROWS and b * s * v >= 16
        )

    def _pure_forward_of(self, context, var_mask_np):
        """The forward of `basin_tiny_pytorch.py` (no Triton kernel at all), whatever the state of this model."""
        saved = (self.tri, self.surgical_copy.__class__)
        self.tri, self.surgical_copy.__class__ = False, pt.SurgicalCopyTrend
        try:
            return pt.BasinTiny.forward(self, context, var_mask_np)
        finally:
            self.tri, self.surgical_copy.__class__ = saved

    def _verify(self, b: int, v: int, n_enc: int, var_mask_np, device) -> tuple:
        """Compare the Triton forward with the pure forward on two synthetic series of this shape (a wave with noise, a random walk
        with a padded start), the variates of the mask absent. Returns (usable, "exact" | "close" | "differs", median, p99): the
        same bits, or (when `tolerance` is set) differences within the tolerance (see `close_enough`); median and p99 are those of
        |Triton - pure| / standard deviation of the history (0 when exact)."""
        g = torch.Generator(device=device)
        g.manual_seed(8675309 + 1009 * b + 31 * v + n_enc)
        p = self.cfg.patch_size
        exact, worst = True, (0.0, 0.0)
        for kind, pad in (("wave", 0), ("walk", 11)):
            n = n_enc * p - pad
            t = torch.arange(n, device=device, dtype=torch.float32)
            noise = torch.randn((b, v, n), generator=g, device=device)
            if kind == "wave":
                amp = 1.0 + torch.rand((b, v, 1), generator=g, device=device)
                ctx = amp * torch.sin(0.21 * t)[None, None, :] + 0.1 * noise
            else:
                ctx = torch.cumsum(noise, dim=-1)
            if var_mask_np is not None:
                absent = torch.from_numpy(~np.asarray(var_mask_np, dtype=bool)).to(
                    device
                )
                ctx = torch.where(absent[:, :, None], torch.nan, ctx)
            ctx = ctx.contiguous()
            fast = self._forward_fast(ctx, var_mask_np)
            ref = self._pure_forward_of(ctx, var_mask_np)
            if _same_bits(fast, ref):
                continue
            exact = False
            diff = relative_difference(fast, ref, ctx, var_mask_np)
            if diff is None:  # different NaN pattern
                return False, "differs", float("inf"), float("inf")
            worst = (max(worst[0], diff[0]), max(worst[1], diff[1]))
        if exact:
            return True, "exact", 0.0, 0.0
        ok = close_enough(*worst, self.tolerance)
        return ok, "close" if ok else "differs", *worst

    def forward(
        self, context: torch.Tensor, var_mask_np: np.ndarray | None = None
    ) -> torch.Tensor:
        b, v, _ = context.shape
        if not self.tri:
            return super().forward(context, var_mask_np)
        cfg = self.cfg
        # the number of context patches (the features stage truncates to the longest context)
        n_enc = -(
            -min(context.shape[-1], cfg.max_context_patches * cfg.patch_size)
            // cfg.patch_size
        )
        if not self._tri_ok(b, v, n_enc + self.n_out_patches):
            return super().forward(context, var_mask_np)
        if self.self_check:
            key = (
                b,
                v,
                n_enc,
                None if var_mask_np is None else var_mask_np.tobytes(),
            )
            ok = self._verified.get(key)
            if ok is None:
                if len(self._verified) > 4096:
                    self._verified.clear()
                ok, kind, med, p99 = self._verify(
                    b, v, n_enc, var_mask_np, context.device
                )
                self._verified[key] = ok
                self.verify_counts[kind] = self.verify_counts.get(kind, 0) + 1
                if kind == "close":
                    self.verify_worst = (
                        max(self.verify_worst[0], med),
                        max(self.verify_worst[1], p99),
                    )
            if not ok:
                return self._pure_forward_of(context, var_mask_np)
        return self._forward_fast(context, var_mask_np)

    def _forward_fast(self, context: torch.Tensor, var_mask_np) -> torch.Tensor:
        b, v, _ = context.shape
        cfg = self.cfg
        device = context.device
        hp = self.n_out_patches

        self._mark("start")
        n_enc = -(
            -min(context.shape[-1], cfg.max_context_patches * cfg.patch_size)
            // cfg.patch_size
        )
        s = n_enc + hp
        _STREAM[0] = torch.cuda.current_stream().cuda_stream
        plan_t = self._tplans.get((b, v, n_enc))
        if plan_t is None:
            plan_t = self._tplans[(b, v, n_enc)] = make_plan(b, v, n_enc, hp, device)
        plan_t.arena.reset()
        _ARENA[0] = plan_t.arena
        try:
            return self._forward_planned(context, var_mask_np, plan_t, b, v, n_enc, s)
        finally:
            _ARENA[0] = None

    def _forward_planned(self, context, var_mask_np, plan_t, b, v, n_enc, s):
        cfg = self.cfg
        device = context.device
        hp = self.n_out_patches
        st = self._compute_causal_patch_features(context)
        self._mark("features")
        assert st["n_enc"] == n_enc  # nosec B101
        stat = self._static_for(b, v, n_enc, var_mask_np, device)
        plan = stat.plan
        rows = b * v
        self._mark("static")
        x_enc = self.patch_embed.forward(st["patches_lo"])
        self._mark("patch embed")
        ori_summary = self.origin_stats_proj.forward(st["frame_stats_last_lo"])
        self._mark("origin stats")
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
        self._mark("masks")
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

        anc_loc = st["p_loc"][:, :, -1:]
        anc_scale = st["p_scale"][:, :, -1:]
        z_last64 = torch.asinh(plan_t.argz).view(
            b, v, 1
        )  # float64; the decode rounds it to float32

        self._mark("final norm")
        last_s_steps = n_enc * cfg.patch_size
        if self.surgical_copy._triton_ok(last_s_steps, device):  # (v > 1 here)
            base_z_last = decode_forward(self, plan_t.hlo, z_last64, b, v)
            h_origin, h0_lo = None, plan_t.h0lo
        else:
            h_dec = plan_t.h_dec.view(b, v, 1, hp, cfg.d_model)
            base_z_last = self._decode_asinh_quantiles(h_dec, z_last64.float())[
                :, :, -1
            ]
            h_origin, h0_lo = h_dec[:, :, -1].mean(dim=2), None
        self._mark("decode")
        loc_last = anc_loc[:, :, -1]
        scale_last = anc_scale[:, :, -1]

        out = self.surgical_copy.forward(
            h_origin,
            base_z_last,
            st["x_padded"][..., :last_s_steps],
            st["obs_padded"][..., :last_s_steps],
            loc_last,
            scale_last,
            stat.var_mask,
            stat.valid_j_f,
            final=True,
            h0_lo=h0_lo,
        )
        self._mark("copy/trend head")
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


# ---------------------------------------------------------------------------------------------------------
# The request pipeline of a context longer than the upsampling limit (one model call): the combination of the mirror pair and
# the running maximum over the levels are one kernel that writes the (B, 9, 112) layout the caller gets
# ---------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["B", "V", "N"])
def _k_finish(q2_ptr, out_ptr, B, V, N, BR: tl.constexpr):
    """out[b, k, step] = running maximum over the levels j <= k of 0.5 * (q2[b, 0, step, j] - q2[B + b, 0, step, 8 - j]) for
    q2 (2 B, V, 112, 9) float32: the odd-symmetric combination of the mirror pair and `cummax` (NaN stays NaN)."""
    i = tl.program_id(0) * BR + tl.arange(0, BR)
    mi = i < N
    b = i // 112
    st = i % 112
    run = tl.zeros((BR,), dtype=tl.float32)
    for k in tl.static_range(9):
        a = tl.load(q2_ptr + ((b * V) * 112 + st) * 9 + k, mask=mi, other=0.0)
        m = tl.load(
            q2_ptr + (((B + b) * V) * 112 + st) * 9 + (8 - k), mask=mi, other=0.0
        )
        q = 0.5 * (a - m)
        if k == 0:
            run = q
        else:
            run = tl.where((run >= q) | (run != run), run, q)
        tl.store(out_ptr + (b * 9 + k) * 112 + st, run, mask=mi)


_AMP = [None]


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
    """Quantiles (B, 9, 112) float32, before the guard: `basin_tiny_pytorch.predict_batch`, with the end of the single-call case
    (contexts longer than `upsample_max_len`) in one kernel."""
    b, _, l_len = ctx_np.shape
    one_call = not (
        upsample_max_len > 0 and upsample_w > 0.0 and l_len <= upsample_max_len
    )
    if not (one_call and use_bf16 and getattr(model, "tri", False)):
        return pt.predict_batch(
            model,
            ctx_np,
            cov_np,
            device,
            var_mask_np=var_mask_np,
            upsample_max_len=upsample_max_len,
            upsample_w=upsample_w,
            use_bf16=use_bf16,
        )
    inp_np = ctx_np if cov_np is None else np.concatenate([ctx_np, cov_np], axis=1)
    inp_np = np.ascontiguousarray(inp_np, dtype=np.float32)
    vm2 = (
        None
        if var_mask_np is None
        else np.tile(np.asarray(var_mask_np, dtype=bool), (2, 1))
    )
    amp = _AMP[0]
    if amp is None:
        amp = _AMP[0] = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    pack = pt._mirror_pack(inp_np, device)
    with amp:
        q2 = model(pack, vm2)  # (2B, V, 112, 9)
    _STREAM[0] = torch.cuda.current_stream().cuda_stream
    q = torch.empty((b, 9, 112), dtype=torch.float32, device=device)
    n = b * 112
    _kernel(_k_finish, 2, 2, BR=128)((_cdiv(n, 128),), q2, q, b, q2.shape[1], n)
    host = pt._staging("down", (b, 9, 112))
    host.copy_(q, non_blocking=True)
    torch.cuda.current_stream(device).synchronize()
    return host.numpy().copy()


def forecast_one(
    model, device: torch.device, ctx: np.ndarray, cov: np.ndarray | None
) -> np.ndarray:
    """One request: ctx (L,) float32 (NaN = missing), cov (K, L) float32 or None -> guarded quantiles (9, 112)
    (`basin_tiny_pytorch.forecast_one` through this module's `predict_batch`)."""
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
