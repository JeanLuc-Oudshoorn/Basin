"""Basin-215M with custom Triton kernels: the same forecasts as `basin_215m_pytorch.py`, bit for bit, on an NVIDIA GPU.

The pure PyTorch version is launch-bound on a GPU (about 1,600 small kernels per forecast, the GPU is idle half of the time).
This version fuses the work of many small operations into few Triton kernels that reproduce the rounding of the PyTorch
operations they replace exactly:

  * element-wise math uses the same formulas and the same libdevice functions (`exp`, `rsqrt`, ...), division with IEEE rounding,
    and no fused multiply-add (kernels are compiled with `enable_fp_fusion=False`);
  * what has a reduction order that is not reproduced (the matrix products of cuBLAS, the fused RMS norm, the memory-efficient
    attention, sums over long rows) stays a call of PyTorch / cuBLAS: the float32 matrix products are 70% of the GPU time and a
    Triton product is both slower and not in the order of the cuBLAS kernels for most shapes.

Everything that is not (yet) a Triton kernel is the code of `basin_215m_pytorch.py`, and the model falls back to it on a CPU.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import basin_215m_pytorch as pt  # noqa: E402
import fuse_group  # noqa: E402
import tape  # noqa: E402

# re-exported so that the test and benchmark tools can drive this file like the pure PyTorch one
Basin215MConfig = pt.Basin215MConfig
guard_np = pt.guard_np
predict_batch = pt.predict_batch
forecast_one = pt.forecast_one
GUARD_REACH = pt.GUARD_REACH

# ---------------------------------------------------------------------------------------------------------------------
# Launching
# ---------------------------------------------------------------------------------------------------------------------
_STREAM = [0]  # handle of the stream the kernels run on, refreshed once per forward
_KERNELS: dict = {}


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


def _kernel(fn, warps: int = 4, stages: int = 3, **consts) -> _TK:
    """The launcher of `fn` for these compile-time values (compiled on first use)."""
    key = (fn, warps, stages, tuple(sorted(consts.items())))
    k = _KERNELS.get(key)
    if k is None:
        k = _KERNELS[key] = _TK(fn, warps, stages, **consts)
    return k


# ---------------------------------------------------------------------------------------------------------------------
# Kernels of the layers (all element-wise: every output element is computed from the same inputs with the same operations,
# in the same order, as the PyTorch code of `basin_215m_pytorch.py`)
# ---------------------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["S"])
def _k_prep_time(
    qkv_ptr,  # (R*S, 3*D) projection output: q, k, v of every head
    qkn_ptr,  # (R*S, 3*D) the same, every row of 64 values RMS-normalised
    wqk_ptr,  # (2, HD) weights of the q and k norms
    cos_ptr,  # (S, HALF) rotary cosines
    sin_ptr,  # (S, HALF) signed rotary sines
    qs_ptr,  # (R, 2) scale of q and k
    oma_ptr,  # (H,) 1 - alpha of the value residual
    alpha_ptr,  # (H,) alpha
    vf_ptr,  # the first layer's v: row stride 3*D
    qk_ptr,  # out (R*S, 2*D)
    v_ptr,  # out (R*S, D) (only if MIX)
    S,
    D: tl.constexpr,
    HD: tl.constexpr,
    HALF: tl.constexpr,
    MIX: tl.constexpr,
    BQK: tl.constexpr,
    BV: tl.constexpr,
):
    m = tl.program_id(0)  # row = series * S + position
    pos = m % S
    r = m // S
    e = tl.arange(0, BQK)
    ok = e < 2 * D
    which = e // D  # 0: q, 1: k
    rem = e % D
    h = rem // HD
    dd = rem % HD
    base = m * 3 * D + which * D + h * HD
    qn = tl.load(qkn_ptr + base + dd, mask=ok, other=0.0)
    w = tl.load(wqk_ptr + which * HD + dd, mask=ok, other=0.0)
    a = qn * w
    # the first HALF values of a head are rotated in pairs (x[d], x[(d + HALF/2) % HALF])
    rope = dd < HALF
    ddp = (dd + HALF // 2) % HALF
    qn2 = tl.load(qkn_ptr + base + ddp, mask=ok & rope, other=0.0)
    w2 = tl.load(wqk_ptr + which * HD + ddp, mask=ok & rope, other=0.0)
    b = qn2 * w2
    c = tl.load(cos_ptr + pos * HALF + dd, mask=ok & rope, other=0.0)
    sn = tl.load(sin_ptr + pos * HALF + dd, mask=ok & rope, other=0.0)
    rot = a * c + b * sn
    val = tl.where(rope, rot, a)
    qs = tl.load(qs_ptr + r * 2 + which, mask=ok, other=1.0)
    tl.store(qk_ptr + m * 2 * D + e, val * qs, mask=ok)
    if MIX:
        ev = tl.arange(0, BV)
        okv = ev < D
        hv = ev // HD
        v_raw = tl.load(qkv_ptr + m * 3 * D + 2 * D + ev, mask=okv, other=0.0)
        vf = tl.load(vf_ptr + m * 3 * D + ev, mask=okv, other=0.0)
        om = tl.load(oma_ptr + hv, mask=okv, other=0.0)
        al = tl.load(alpha_ptr + hv, mask=okv, other=0.0)
        tl.store(v_ptr + m * D + ev, om * v_raw + al * vf, mask=okv)


@triton.jit
def _sigmoid(g):
    """PyTorch's sigmoid kernel: 1 / (1 + exp(-g)) with IEEE division."""
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-g))


@triton.jit(do_not_specialize=["n"])
def _k_gate_mul(att_ptr, g_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """out = attended * sigmoid(gate)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    a = tl.load(att_ptr + i, mask=ok, other=0.0)
    g = tl.load(g_ptr + i, mask=ok, other=0.0)
    tl.store(out_ptr + i, a * _sigmoid(g), mask=ok)


@triton.jit(do_not_specialize=["M"])
def _k_swiglu(ug_ptr, out_ptr, M, F: tl.constexpr, BLOCK: tl.constexpr):
    """out[m, j] = silu(u[m, j]) * g[m, j] with u and g the two halves of a row of the up projection."""
    m = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = j < F
    u = tl.load(ug_ptr + m * 2 * F + j, mask=ok, other=0.0)
    g = tl.load(ug_ptr + m * 2 * F + F + j, mask=ok, other=0.0)
    silu = tl.div_rn(u, 1.0 + libdevice.exp(-u))
    tl.store(out_ptr + m * F + j, silu * g, mask=ok)


# ---------------------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------------------
class Basin215MTriton(pt.Basin215M):
    """`Basin215M` with the layer glue as Triton kernels; the matrix products, the attention and the norms stay ATen calls."""

    PRECOMPUTE_ALPHA_VFIRST = True  # as the pure model: what the tape records
    USE_HAND_KERNELS = (
        False  # the layer kernels written by hand (replaced by the generated ones)
    )
    _fuse = (
        fuse_group  # the element-wise fuser of the tape compiler (None: replay only)
    )
    HEAD_ORDER = "asis"  # where the head's operations go in the plan: asis, first, late

    def prepare(self, device: torch.device):
        super().prepare(device)
        self._triton = device.type == "cuda"
        self._plans = {}
        self._pure_layers = False
        self._tag_head()
        if not self._triton:
            return
        cfg = self.cfg
        self._d = cfg.d_model
        self._h = cfg.num_heads
        self._hd = cfg.d_model // cfg.num_heads
        for lay in self.layers:
            if lay.alpha is not None:
                lay.alpha_flat = lay.alpha.reshape(-1).contiguous()
                lay.oma_flat = lay.oma.reshape(-1).contiguous()
            lay.wqk_flat = lay.wqk.reshape(2, self._hd).contiguous()

    # -------------------------------------------------------------------------------------------------------------
    def _time_attention(self, lay, x, v_first, T, bias, qscale, alpha_vfirst=None):
        if not self._triton or self._pure_layers or not self.USE_HAND_KERNELS:
            return super()._time_attention(
                lay, x, v_first, T, bias, qscale, alpha_vfirst
            )
        cfg = self.cfg
        b, v, s, d = x.shape
        r = b * v
        H, hd = self._h, self._hd
        ta = lay.ta
        x2 = x.view(r, s, d)
        h = F.rms_norm(x2, (d,), ta.norm.weight, cfg.norm_eps)
        qkv = F.linear(h, ta.qkv.weight)  # (r, s, 3d)
        qkn = F.rms_norm(qkv.view(r, s, 3, H, hd), (hd,), None, cfg.norm_eps)
        qk = torch.empty((r, s, 2, H, hd), dtype=torch.float32, device=x.device)
        mix = v_first is not None and lay.alpha is not None
        val_raw = qkv.view(r, s, 3, H, hd)[:, :, 2]
        if mix:
            v_buf = torch.empty((r, s, H, hd), dtype=torch.float32, device=x.device)
            vf = v_first
        else:
            v_buf = qk  # unused
            vf = qkv
        half = T.rope_cos.shape[-1]
        _kernel(_k_prep_time, 4, 3, D=d, HD=hd, HALF=half, MIX=mix, BQK=2048, BV=1024)(
            (r * s,),
            qkv,
            qkn,
            lay.wqk_flat,
            T.rope_cos,
            T.rope_sin_signed,
            qscale,
            lay.oma_flat if mix else qkv,
            lay.alpha_flat if mix else qkv,
            vf,
            qk,
            v_buf,
            s,
        )
        if mix:
            val = v_buf.transpose(1, 2)
        else:
            val = val_raw.transpose(1, 2)
        if v_first is None:
            v_first = val
        attended = F.scaled_dot_product_attention(
            qk[:, :, 0].transpose(1, 2),
            qk[:, :, 1].transpose(1, 2),
            val,
            attn_mask=bias,
        )
        attended = attended.transpose(1, 2).reshape(r, s, d)
        g = F.linear(h, ta.gate.weight)
        gated = torch.empty_like(g)
        n = r * s * d
        _kernel(_k_gate_mul, 4, 3, BLOCK=1024)(
            ((n + 1023) // 1024,), attended, g, gated, n
        )
        return (x2 + F.linear(gated, ta.out_proj.weight)).view(b, v, s, d), v_first

    def _ffn(self, blk, x):
        if not self._triton or self._pure_layers or not self.USE_HAND_KERNELS:
            return super()._ffn(blk, x)
        cfg = self.cfg
        ffn = blk.ffn
        d, f = cfg.d_model, cfg.d_ff
        h = F.rms_norm(x, (d,), ffn.norm.weight, cfg.norm_eps)
        ug = F.linear(h, ffn.w12.weight)  # (..., 2f)
        m = ug.numel() // (2 * f)
        act = torch.empty(ug.shape[:-1] + (f,), dtype=torch.float32, device=x.device)
        _kernel(_k_swiglu, 4, 3, F=f, BLOCK=1024)((m, (f + 1023) // 1024), ug, act, m)
        return x + F.linear(act, ffn.w3.weight)

    def _tag_head(self):
        """Label the operations of the head's feature sections for the tape (they are issued between the layers)."""
        head = self.surgical_copy
        if getattr(head, "_tagged", False):
            return
        orig = head._features_iter

        def tagged(*args, **kwargs):
            gen = orig(*args, **kwargs)
            while True:
                tape.REGION[0] = "head"
                try:
                    step = next(gen)
                except StopIteration as stop:
                    tape.REGION[0] = None
                    return stop.value
                finally:
                    tape.REGION[0] = None
                yield step

        head._features_iter = tagged
        head._tagged = True

    # -------------------------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def _pure(self):
        """The layer methods of the pure PyTorch model (what the tape records)."""
        saved, self._pure_layers = self._pure_layers, True
        try:
            yield
        finally:
            self._pure_layers = saved

    @torch.no_grad()
    def forward(self, context, vm, vm_key):
        if not self._triton:
            return super().forward(context, vm, vm_key)
        _STREAM[0] = fuse_group.STREAM[0] = torch.cuda.current_stream(
            context.device
        ).cuda_stream
        key = (tuple(context.shape), vm_key)
        state = self._plans.get(key)
        if (
            state is None
        ):  # first sight of this shape: the pure forward builds the shape's caches
            self._plans[key] = "warm"
            with self._pure():
                return super().forward(context, vm, vm_key)
        if state == "warm":  # second: record it, compile it, check it
            return self._compile(key, context, vm, vm_key)
        if state == "pure":
            with self._pure():
                return super().forward(context, vm, vm_key)
        return state.fn(context)[0]

    def _compile(self, key, context, vm, vm_key):
        tr = tape.Tracer(dynamic_inputs=[context])
        with self._pure(), tr:
            out = super().forward(context, vm, vm_key)
        other = torch.where(torch.isnan(context), context, context * 1.5 + 0.25)
        with self._pure():
            want_other = super().forward(other, vm, vm_key)
        chosen = "pure"
        for fuser in (self._fuse, None) if self._fuse is not None else (None,):
            try:
                plan = tape.build(
                    tr,
                    {"context": context},
                    [out],
                    fuse=fuser,
                    order=tape.move_region("head", self.HEAD_ORDER),
                )
                ok = _bits_equal(plan.fn(context)[0], out) and _bits_equal(
                    plan.fn(other)[0], want_other
                )
            except Exception as exc:  # noqa: BLE001 - a plan that does not run is a plan that is not used
                self.compile_errors = getattr(self, "compile_errors", [])
                self.compile_errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
                ok = False
            if ok:
                self._plans[key] = plan
                chosen = "fused" if fuser is not None else "replay"
                break
        else:
            self._plans[key] = "pure"
        del tr  # the trace holds every intermediate tensor of the forward
        self.compile_log = getattr(self, "compile_log", [])
        self.compile_log.append(chosen)
        return out


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(
        (a.contiguous().view(torch.int32) == b.contiguous().view(torch.int32)).all()
    )


def load_model(ckpt_path, device: torch.device) -> Basin215MTriton:
    """The checkpoint on `device` as the Triton model (the same loader as the pure version, another class)."""
    return pt.load_model(ckpt_path, device, model_class=Basin215MTriton)
