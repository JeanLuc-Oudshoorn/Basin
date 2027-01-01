"""Basin-Tiny with generated Triton kernels: the same forecasts as `basin_tiny_v2_pytorch.py`, bit for bit, on an NVIDIA GPU.

The pure PyTorch version is launch-bound on a GPU (about 1,600 small kernels per forecast, the GPU is idle half of the time).
This version records the ATen operations of one forward pass per shape (`tape.py`), keeps what has to stay an ATen call
(the cuBLAS matrix products, the fused RMS norm, the memory-efficient attention, the sums, scans and softmax whose order is not
reproduced) and fuses everything element-wise around it into Triton kernels that are generated from the recording (`fuse.py`,
`fuse_group.py`) and that reproduce the rounding of the PyTorch operations they replace exactly:

  * the same formulas and the same libdevice functions (`exp`, `rsqrt`, ...), division and square root with IEEE rounding, a clamp
    and a maximum that let a NaN through, a division by a Python scalar as multiplication by its reciprocal, and no fused
    multiply-add (kernels are compiled with `enable_fp_fusion=False`);
  * data movement (concatenation, stacking, flips, copies, index_select) is read by the kernel from where the values are.

Before a shape's plan is used, it is run on two inputs and compared, bit for bit, with the recorded pure forward; a shape whose
fused plan differs is replayed without fusion, and one whose replay differs runs the pure code. On a CPU the model is the pure one.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import basin_tiny_v2_pytorch as pt  # noqa: E402
import fuse_group  # noqa: E402
import tape  # noqa: E402

# re-exported so that the test and benchmark tools can drive this file like the pure PyTorch one
BasinTinyV2Config = pt.BasinTinyV2Config
guard_np = pt.guard_np
predict_batch = pt.predict_batch
forecast_one = pt.forecast_one
GUARD_REACH = pt.GUARD_REACH


# ---------------------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------------------
class BasinTinyV2Triton(pt.BasinTinyV2):
    """`BasinTinyV2` run from a recording of its ATen operations, with the element-wise work fused into generated Triton kernels."""

    PRECOMPUTE_ALPHA_VFIRST = True  # as the pure model: what the tape records
    FUNCTIONAL_OPS = (
        True  # RoPE and the phase without in-place writes: what the tape fuses best
    )
    _fuse = (
        fuse_group  # the element-wise fuser of the tape compiler (None: replay only)
    )
    HEAD_ORDER = "asis"  # where the head's operations go in the plan: asis, first, late
    BRANCH_HEAD = False  # the head's history-only features on a second stream beside the layers (tape.build `branch`): only for graphs

    def prepare(self, device: torch.device):
        super().prepare(device)
        self._triton = device.type == "cuda"
        self._plans = _PlanCache(MAX_PLANS)
        self._branch_stream = torch.cuda.Stream(device) if self._triton else None
        self._pure_layers = False
        self._tag_head()

    # -------------------------------------------------------------------------------------------------------------
    def _tag_head(self):
        """Label the operations of the model's sections for the tape: the head's feature sections (issued between the
        layers) as "head", everything else by the method that issues it."""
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

        def label(obj, name, tag):
            fn = getattr(obj, name)

            def wrapped(*a, **k):
                saved = tape.SECTION[0]
                tape.SECTION[0] = tag
                try:
                    return fn(*a, **k)
                finally:
                    tape.SECTION[0] = saved

            setattr(obj, name, wrapped)

        for name in (
            "_patch_features",
            "_boundary_inputs",
            "_time_attention",
            "_group_attention",
            "_phase",
            "_ffn",
            "_boundary_head",
        ):
            label(self, name, name.strip("_"))
        for name in (
            "_calm",
            "_coupling",
            "_pattern_distances",
            "_readout",
            "_self_check",
            "_trends",
            "fuse",
        ):
            label(head, name, "head." + name.strip("_"))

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
        fuse_group.STREAM[0] = torch.cuda.current_stream(context.device).cuda_stream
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
                    branch="head"
                    if self.BRANCH_HEAD and self._branch_stream is not None
                    else None,
                    branch_ns={"side": self._branch_stream, "S": fuse_group.STREAM},
                )
                ok = _bits_equal(plan.fn(context)[0], out) and _bits_equal(
                    plan.fn(other)[0], want_other
                )
            except Exception as exc:  # noqa: BLE001 - a plan that does not run is a plan that is not used
                # the failed run may have left kernels on the branch stream: let them end before another plan runs, and point the
                # generated kernels back at this stream
                torch.cuda.synchronize(context.device)
                fuse_group.STREAM[0] = torch.cuda.current_stream(
                    context.device
                ).cuda_stream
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


MAX_PLANS = 256  # shapes whose plans are kept (the least recently used one goes first)


class _PlanCache(dict):
    """A dict that drops its least recently used entry beyond `limit` items."""

    def __init__(self, limit: int):
        super().__init__()
        self.limit = limit

    def get(self, key, default=None):
        value = super().get(key, default)
        if value is not default and key in self:
            super().__delitem__(key)
            super().__setitem__(key, value)  # most recently used goes last
        return value

    def __setitem__(self, key, value):
        if key in self:
            super().__delitem__(key)
        elif len(self) >= self.limit:
            super().__delitem__(next(iter(self)))
        super().__setitem__(key, value)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(
        (a.contiguous().view(torch.int32) == b.contiguous().view(torch.int32)).all()
    )


def load_model(ckpt_path, device: torch.device) -> BasinTinyV2Triton:
    """The checkpoint on `device` as the Triton model (the same loader as the pure version, another class)."""
    return pt.load_model(ckpt_path, device, model_class=BasinTinyV2Triton)
