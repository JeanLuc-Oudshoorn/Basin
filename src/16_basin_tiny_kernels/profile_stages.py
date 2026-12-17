"""Where do the operations and the CPU time of one forecast go? Per stage: ATen operations and inclusive CPU time.

The forward is launch-bound (the GPU waits for the CPU), so CPU time per stage is the cost that matters.

    python profile_stages.py --device cuda --length 256 --covariates 3
"""

import argparse
import inspect
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import CKPT, load_module  # noqa: E402

VIEW_OPS = {
    "view",
    "permute",
    "transpose",
    "unsqueeze",
    "squeeze",
    "expand",
    "slice",
    "select",
    "unbind",
    "split",
    "chunk",
    "alias",
    "detach",
    "t",
    "as_strided",
    "narrow",
    "diagonal",
    "unfold",
    "_unsafe_view",
    "view_as",
    "lift_fresh",
    "expand_as",
    "movedim",
    "swapaxes",
    "unflatten",
    "reshape",
}


class Counter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.stack = ["total"]
        self.ops = defaultdict(int)
        self.kernels = defaultdict(int)
        self.by_op = defaultdict(lambda: defaultdict(int))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        for region in set(self.stack):
            self.ops[region] += 1
            if name not in VIEW_OPS:
                self.kernels[region] += 1
                self.by_op[region][name] += 1
        return func(*args, **(kwargs or {}))


class Timer:
    def __init__(self):
        self.stack = []
        self.t = defaultdict(float)
        self.calls = defaultdict(int)

    def push(self, name):
        self.stack.append((name, time.perf_counter_ns()))

    def pop(self):
        name, t0 = self.stack.pop()
        self.t[name] += (time.perf_counter_ns() - t0) / 1e6
        self.calls[name] += 1


def instrument(model, mod, hook):
    """Wrap sub-modules and a few methods with push/pop region markers."""

    def wrap_module(m, name):
        orig = m.forward

        def wrapped(*a, **k):
            hook.push(name)
            try:
                return orig(*a, **k)
            finally:
                hook.pop()

        m.forward = wrapped  # the model calls .forward directly

    for i, blk in enumerate(model.blocks):
        wrap_module(blk.time_attn, "block.time_attn")
        wrap_module(blk.ffn, "block.ffn")
        if blk.group_attn is not None:
            wrap_module(blk.group_attn, "block.group_attn")
    wrap_module(model.patch_embed, "patch_embed")
    wrap_module(model.origin_stats_proj, "origin_stats_proj")
    wrap_module(model.final_norm, "final_norm")
    wrap_module(model.head, "head")
    wrap_module(model.surgical_copy, "surgical_copy")
    wrap_module(model, "model.forward")

    cls = type(model)
    for meth in ("_compute_causal_patch_features", "_decode_asinh_quantiles"):
        orig = getattr(cls, meth, None)
        if orig is None:
            continue

        def make(orig, meth):
            def wrapped(self, *a, **k):
                hook.push(meth)
                try:
                    return orig(self, *a, **k)
                finally:
                    hook.pop()

            return wrapped

        setattr(cls, meth, make(orig, meth))
    sct = type(model.surgical_copy)
    for meth in (
        "_pattern_distances",
        "_prep_readout_cache",
        "_readout_all",
        "_compute_cov_coupling",
        "_compute_unchoked_trends",
        "_log_windows",
    ):
        orig = getattr(sct, meth, None)
        if orig is None:
            continue

        def make2(orig, meth, static):
            def wrapped(self, *a, **k):
                hook.push("sct." + meth)
                try:
                    return orig(self, *a, **k)
                finally:
                    hook.pop()

            def wrapped_static(*a, **k):
                hook.push("sct." + meth)
                try:
                    return orig(*a, **k)
                finally:
                    hook.pop()

            return staticmethod(wrapped_static) if static else wrapped

        static = isinstance(inspect.getattr_static(sct, meth), staticmethod)
        setattr(sct, meth, make2(orig, meth, static))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_pytorch.py"))
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--covariates", type=int, default=3)
    ap.add_argument(
        "--top",
        type=int,
        default=0,
        help="print the N most frequent ATen ops of the total",
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.4)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    rng = np.random.default_rng(0)
    n = args.length
    t = np.linspace(0, 10, n, dtype=np.float32)
    ctx = (t + 0.1 * rng.standard_normal(n)).astype(np.float32)
    cov = (
        rng.standard_normal((args.covariates, n)).astype(np.float32)
        if args.covariates
        else None
    )
    for _ in range(10):
        mod.forecast_one(model, device, ctx, cov)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # wall time of the whole forecast, uninstrumented
    ts = []
    for _ in range(30):
        t0 = time.perf_counter_ns()
        mod.forecast_one(model, device, ctx, cov)
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    print(f"forecast_one (uninstrumented): median {np.median(ts):.2f} ms")

    timer = Timer()
    instrument(model, mod, timer)
    for _ in range(5):
        mod.forecast_one(model, device, ctx, cov)
    timer.t.clear()
    timer.calls.clear()
    counter = Counter()
    # separate pass for the times (hooks only), then one for the op counts (dispatch mode)
    reps = 20
    t0 = time.perf_counter_ns()
    for _ in range(reps):
        mod.forecast_one(model, device, ctx, cov)
    total_ms = (time.perf_counter_ns() - t0) / 1e6 / reps
    print(
        f"forecast_one (hooks on): {total_ms:.2f} ms per request; inclusive CPU time per stage (per request):"
    )
    for name, v in sorted(timer.t.items(), key=lambda kv: -kv[1]):
        print(
            f"  {name:36s} {v / reps:8.3f} ms  ({timer.calls[name] // reps:3d} calls)"
        )

    timer.t.clear()
    with counter:
        counter.stack.append("predict_batch")
        # regions inside the model through the hooks: reuse Timer's names by wrapping push/pop
        orig_push, orig_pop = timer.push, timer.pop

        def push(name):
            counter.stack.append(name)
            orig_push(name)

        def pop():
            counter.stack.pop()
            orig_pop()

        timer.push, timer.pop = push, pop
        mod.forecast_one(model, device, ctx, cov)
    print("\nATen operations (all / without views) for one request:")
    for name in sorted(counter.ops, key=lambda k: -counter.kernels[k]):
        print(f"  {name:36s} {counter.ops[name]:6d} / {counter.kernels[name]:6d}")
    if args.top:
        print("\nmost frequent non-view ops (whole request):")
        for k, v in sorted(counter.by_op["total"].items(), key=lambda kv: -kv[1])[
            : args.top
        ]:
            print(f"  {k:30s} {v}")


if __name__ == "__main__":
    main()
