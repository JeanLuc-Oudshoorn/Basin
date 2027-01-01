"""Where is the GPU behind the CPU? CUDA events at the boundaries of the stages of one forecast.

At each boundary an event is recorded on the stream and the CPU clock is read. After the forecast, the GPU time of the
event (since the first one) is compared with the CPU time at which the boundary was passed: a positive lag means the GPU still
had that much queued work when the CPU moved on. The forecast is not slowed down noticeably (a dozen events), unlike with
the profiler.

    python lag_timeline.py --device cuda --length 256 --covariates 5 [--module basin_tiny_v2_pytorch.py]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import CKPT, load_module  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--covariates", type=int, default=5)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument(
        "--set",
        nargs="*",
        default=[],
        help="Class.attr=int settings applied to the module",
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_per_process_memory_fraction(0.6)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    for spec in args.set:
        target, val = spec.split("=")
        cls, attr = target.split(".")
        setattr(getattr(mod, cls), attr, int(val))
    rng = np.random.default_rng(0)
    n = args.length
    ctx = (np.linspace(0, 10, n) + 0.1 * rng.standard_normal(n)).astype(np.float32)
    cov = (
        rng.standard_normal((args.covariates, n)).astype(np.float32)
        if args.covariates
        else None
    )

    marks: list = []

    def mark(name):
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        marks.append((name, ev, time.perf_counter_ns()))

    M = type(model)
    CT = type(model.surgical_copy)

    def after(cls, meth, label):
        orig = getattr(cls, meth)

        def wrapped(*a, **k):
            r = orig(*a, **k)
            mark(label)
            return r

        setattr(cls, meth, wrapped)

    def before(cls, meth, label):
        orig = getattr(cls, meth)

        def wrapped(*a, **k):
            mark(label)
            return orig(*a, **k)

        setattr(cls, meth, wrapped)

    after(M, "_patch_features", "patch features done")
    after(M, "_boundary_inputs", "boundary inputs done")
    after(M, "_static", "static (cached)")
    # the first and every fourth layer
    state = {"layer": 0}
    orig_ta = M._time_attention

    def ta(self, lay, *a, **k):
        r = orig_ta(self, lay, *a, **k)
        state["layer"] += 1
        if state["layer"] in (1, 4, 8, 12, 16):
            mark(f"after layer {state['layer']} (attention part)")
        return r

    M._time_attention = ta
    before(M, "_boundary_head", "blocks done, head starts")
    after(M, "_boundary_head", "boundary head done")
    for meth in (
        "_calm",
        "_coupling",
        "_pattern_distances",
        "_readout",
        "_self_check",
        "_trends",
    ):
        after(CT, meth, "head." + meth.lstrip("_"))
    after(CT, "forward", "copy/trend head done")

    def one():
        state["layer"] = 0
        marks.clear()
        t0 = time.perf_counter_ns()
        e0 = torch.cuda.Event(enable_timing=True)
        e0.record()
        marks.append(("start", e0, t0))
        mod.forecast_one(model, device, ctx, cov)
        t1 = time.perf_counter_ns()
        torch.cuda.synchronize()
        return list(marks), t0, t1

    for _ in range(15):
        one()
    acc: dict = {}
    order = []
    tot_cpu = []
    for _ in range(args.reps):
        ms, t0, t1 = one()
        e0 = ms[0][1]
        tot_cpu.append((t1 - t0) / 1e6)
        for i, (name, ev, tc) in enumerate(ms):
            key = f"{i:02d} {name}"
            if key not in order:
                order.append(key)
            gpu = e0.elapsed_time(ev)
            cpu = (tc - t0) / 1e6
            acc.setdefault(key, []).append((cpu, gpu))
    print(
        f"L={n}, K={args.covariates}: forecast {np.median(tot_cpu):.2f} ms (CPU clock)"
    )
    print(f"{'boundary':40s} {'CPU ms':>8s} {'GPU ms':>8s} {'GPU behind by':>14s}")
    for key in order:
        c = np.median([x[0] for x in acc[key]])
        g = np.median([x[1] for x in acc[key]])
        print(f"{key:40s} {c:8.2f} {g:8.2f} {g - c:14.2f}")


if __name__ == "__main__":
    main()
