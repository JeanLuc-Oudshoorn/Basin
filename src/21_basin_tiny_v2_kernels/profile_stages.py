"""Where do the operations and the CPU time of one forecast of the module go? Per region (innermost): ATen operations that
launch work (views excluded) and exclusive CPU time.

The forward is launch-bound (the GPU waits for the CPU), so the CPU time per region is what matters.

    python profile_stages.py --device cuda --length 256 --covariates 3 [--module basin_tiny_v2_pytorch.py]
"""

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import research  # noqa: E402

VIEW_OPS = {
    "view", "permute", "transpose", "unsqueeze", "squeeze", "expand", "slice", "select", "unbind", "split", "chunk",
    "alias", "detach", "t", "as_strided", "narrow", "diagonal", "unfold", "_unsafe_view", "view_as", "lift_fresh",
    "expand_as", "movedim", "swapaxes", "unflatten", "reshape", "split_with_sizes", "_reshape_alias", "view_as_real",
}  # fmt: skip


class Regions(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.stack = ["outside"]
        self.kernels = defaultdict(int)
        self.by_op = defaultdict(lambda: defaultdict(int))
        self.counting = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.counting:
            name = func.overloadpacket.__name__
            if name not in VIEW_OPS:
                r = self.stack[-1]
                self.kernels[r] += 1
                self.by_op[r][name] += 1
        return func(*args, **(kwargs or {}))


class Timer:
    def __init__(self):
        self.stack = []  # [name, t_start, child_ns]
        self.excl = defaultdict(float)
        self.calls = defaultdict(int)

    def push(self, name):
        self.stack.append([name, time.perf_counter_ns(), 0])

    def pop(self):
        name, t0, child = self.stack.pop()
        dt = time.perf_counter_ns() - t0
        self.excl[name] += (dt - child) / 1e6
        self.calls[name] += 1
        if self.stack:
            self.stack[-1][2] += dt


def wrap(cls, meth, region, regions, timer, static=False):
    orig = getattr(cls, meth)

    def wrapped(*a, **k):
        regions.stack.append(region)
        timer.push(region)
        try:
            return orig(*a, **k)
        finally:
            timer.pop()
            regions.stack.pop()

    setattr(cls, meth, staticmethod(wrapped) if static else wrapped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--covariates", type=int, default=3)
    ap.add_argument(
        "--top", type=int, default=0, help="most frequent ATen ops of the total"
    )
    ap.add_argument("--by-op", default="", help="print the ops of one region")
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    from parity import load_module

    mod = load_module(Path(args.module))
    model = mod.load_model(research.CKPT, device)
    rng = np.random.default_rng(0)
    n = args.length
    ctx = (np.linspace(0, 10, n) + 0.1 * rng.standard_normal(n)).astype(np.float32)
    cov = (
        rng.standard_normal((args.covariates, n)).astype(np.float32)
        if args.covariates
        else None
    )
    fc = lambda: mod.forecast_one(model, device, ctx, cov)  # noqa: E731
    for _ in range(12):
        fc()
    (torch.cuda.synchronize() if device.type == "cuda" else None)
    ts = []
    for _ in range(40):
        t0 = time.perf_counter_ns()
        fc()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    print(f"uninstrumented: median {np.median(ts):.2f} ms (min {min(ts):.2f})")

    regions, timer = Regions(), Timer()
    M = type(model)
    CT = type(model.surgical_copy)
    for meth in dir(M):
        if (
            meth.startswith("_")
            and not meth.startswith("__")
            and callable(getattr(M, meth))
            and meth
            in (
                "_patch_features",
                "_boundary_inputs",
                "_time_attention",
                "_phase",
                "_group_attention",
                "_ffn",
                "_boundary_head",
                "_tables",
                "_static",
                "_bias_buf",
            )
        ):
            wrap(M, meth, "model." + meth.lstrip("_"), regions, timer)
    wrap(M, "forward", "model.forward (rest)", regions, timer)
    wrap(CT, "forward", "copy_trend.forward", regions, timer)
    wrap(CT, "_extract_features", "copy_trend.features", regions, timer)
    for meth in (
        "_calm",
        "_coupling",
        "_pattern_distances",
        "_readout",
        "_self_check",
        "_trends",
    ):
        if hasattr(CT, meth):
            wrap(CT, meth, "  head." + meth.lstrip("_"), regions, timer)
    wrap(mod, "predict_batch", "pipeline (predict_batch rest)", regions, timer)
    wrap(mod, "guard_np", "guard_np", regions, timer)

    for rep in range(2):
        regions.kernels.clear()
        regions.by_op.clear()
        regions.counting = rep == 1
        with regions:
            fc()
            (torch.cuda.synchronize() if device.type == "cuda" else None)
    timer.excl.clear()
    timer.calls.clear()
    reps = 20
    for _ in range(reps):
        fc()
    (torch.cuda.synchronize() if device.type == "cuda" else None)
    total_k = sum(regions.kernels.values())
    print(
        f"L={n}, K={args.covariates}: {total_k} launching ATen ops in total (views excluded)"
    )
    print(f"{'region':40s} {'calls':>6s} {'ops':>6s} {'excl CPU ms':>12s}")
    names = sorted(
        set(regions.kernels) | set(timer.excl), key=lambda r: -regions.kernels.get(r, 0)
    )
    for r in names:
        print(
            f"{r:40s} {timer.calls.get(r, 0) // reps:6d} {regions.kernels.get(r, 0):6d} {timer.excl.get(r, 0.0) / reps:12.2f}"
        )
    if args.by_op:
        print(f"ops of {args.by_op}:")
        for k, v in sorted(regions.by_op[args.by_op].items(), key=lambda kv: -kv[1]):
            print(f"  {v:5d}  {k}")
    if args.top:
        tot = defaultdict(int)
        for r, d in regions.by_op.items():
            for k, v in d.items():
                tot[k] += v
        print("most frequent ATen ops:")
        for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[: args.top]:
            print(f"  {v:5d}  {k}")


if __name__ == "__main__":
    main()
