"""Where does the GPU lag behind the CPU? Timeline of the GPU kernels of one forecast against the CPU's launches.

For one forecast it prints: the span of the CPU launches, how much the GPU is behind at the end (time from the last launch to
the last kernel's end), and the GPU kernels that run after the last launch (the tail the CPU waits for).

    python tail_timeline.py --device cuda --length 256 --covariates 3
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
    ap.add_argument("--tail", type=int, default=40)
    args = ap.parse_args()
    device = torch.device(args.device)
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
    torch.cuda.synchronize()
    for _ in range(2):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            mod.forecast_one(model, device, ctx, cov)
            torch.cuda.synchronize()
    evs = list(prof.events())
    launches = [
        e
        for e in evs
        if e.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC")
    ]
    kernels = [
        e
        for e in evs
        if e.device_type == torch.autograd.DeviceType.CUDA
        and e.name not in ("Memcpy HtoD (Pinned -> Device)",)
    ]
    # profiler events: time_range.start / end in microseconds
    k = sorted(
        ((e.time_range.start, e.time_range.end, e.name) for e in kernels),
        key=lambda t: t[0],
    )
    l_start = min(e.time_range.start for e in launches)
    l_end = max(e.time_range.start for e in launches)
    k_start = k[0][0]
    k_end = max(t[1] for t in k)
    busy = sum(t[1] - t[0] for t in k)
    print(
        f"CPU launches: first at 0, last at {(l_end - l_start) / 1000:.2f} ms ({len(launches)} launches)"
    )
    print(
        f"GPU: first kernel at {(k_start - l_start) / 1000:.2f} ms, last kernel ends at {(k_end - l_start) / 1000:.2f} ms, busy {busy / 1000:.2f} ms"
    )
    print(f"the GPU finishes {(k_end - l_end) / 1000:.2f} ms after the last launch")
    print("\nkernels that end after the last launch (the tail), by duration:")
    tail = [t for t in k if t[1] > l_end]
    for s, e, name in sorted(tail, key=lambda t: -(t[1] - t[0]))[:12]:
        print(
            f"  start {(s - l_start) / 1000:7.2f} ms  dur {(e - s):7.1f} us  {name[:90]}"
        )
    # lag over time: at the launch time of every 100th kernel, how far is the GPU behind?
    print(
        "\nGPU position over the forecast (ms of CPU time -> ms of GPU time at the same kernel index):"
    )
    ls = sorted(e.time_range.start for e in launches if e.name == "cudaLaunchKernel")
    ks = [t[0] for t in k]
    m = min(len(ls), len(ks))
    for i in range(0, m, max(m // 12, 1)):
        print(
            f"  kernel #{i:4d}: launched at {(ls[i] - l_start) / 1000:6.2f} ms, starts on the GPU at {(ks[i] - l_start) / 1000:6.2f} ms (lag {(ks[i] - ls[i]) / 1000:5.2f} ms)"
        )


if __name__ == "__main__":
    main()
