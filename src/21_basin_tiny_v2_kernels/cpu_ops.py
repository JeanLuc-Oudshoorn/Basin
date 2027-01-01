"""Which ATen operations cost the most CPU time in one forecast? (the forward is launch-bound: CPU time is the latency)

    python cpu_ops.py --device cuda --length 256 --covariates 3 [--module basin_tiny_v2_pytorch.py]

Uses the profiler's CPU activity (self CPU time per operation name; the profiler adds some overhead to every operation, so
read the ranking and the shares, not the absolute times).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import CKPT, load_module  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--covariates", type=int, default=3)
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    rng = np.random.default_rng(0)
    n = args.length
    ctx = (np.linspace(0, 10, n) + 0.1 * rng.standard_normal(n)).astype(np.float32)
    cov = (
        rng.standard_normal((args.covariates, n)).astype(np.float32)
        if args.covariates
        else None
    )
    for _ in range(15):
        mod.forecast_one(model, device, ctx, cov)
    if device.type == "cuda":
        torch.cuda.synchronize()
    reps = 10
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(reps):
            mod.forecast_one(model, device, ctx, cov)
        if device.type == "cuda":
            torch.cuda.synchronize()
    rows = [
        (e.key, e.count // reps, e.self_cpu_time_total / reps / 1000.0)
        for e in prof.key_averages()
        if e.self_cpu_time_total > 0
    ]
    total = sum(r[2] for r in rows)
    print(
        f"L={n}, K={args.covariates}: self CPU time per forecast {total:.2f} ms (profiler overhead included)"
    )
    print(
        f"{'aten op':44s} {'calls':>6s} {'self ms':>8s} {'us/call':>8s} {'share':>6s}"
    )
    for name, cnt, ms in sorted(rows, key=lambda r: -r[2])[: args.top]:
        print(
            f"{name[:44]:44s} {cnt:6d} {ms:8.2f} {1000 * ms / max(cnt, 1):8.1f} {100 * ms / total:5.1f}%"
        )


if __name__ == "__main__":
    main()
