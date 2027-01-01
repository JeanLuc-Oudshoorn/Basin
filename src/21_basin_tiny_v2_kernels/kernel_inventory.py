"""What does one forecast launch on the GPU? Kernel count and GPU time by kind, for one request.

python kernel_inventory.py --device cuda --length 256 --covariates 3 [--module research.py]
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import CKPT, load_module  # noqa: E402


def kind(name: str) -> str:
    """Coarse family of a CUDA kernel from its (mangled) name."""
    n = name.lower()
    if "fmha" in n or "flash_fwd" in n or "attention" in n:
        return "attention (fused kernel)"
    if any(s in n for s in ("gemm", "cublas", "cutlass", "xmma", "gemv", "sgemm")):
        return "matrix products"
    if "conv" in n or "cudnn" in n:
        return "convolutions"
    if "copy_kernel" in n or "catarray" in n or "direct_copy" in n:
        return "copies, casts, concatenation"
    if "reduce_kernel" in n or "cunn_" in n or "softmax" in n or "norm" in n:
        return "reductions, softmax, norms"
    if "scan" in n or "cumsum" in n or "cummax" in n:
        return "scans (cumsum, cummax)"
    if "index" in n or "gather" in n or "scatter" in n:
        return "gather / index"
    if "fill" in n:
        return "fills"
    return "element-wise arithmetic"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--covariates", type=int, default=3)
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument(
        "--top", type=int, default=12, help="how many of the longest kernels to list"
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_per_process_memory_fraction(0.6)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    rng = np.random.default_rng(0)
    n = args.length
    y = (np.linspace(0, 10, n) + 0.1 * rng.standard_normal(n)).astype(np.float32)
    c = (
        rng.standard_normal((args.covariates, n)).astype(np.float32)
        if args.covariates
        else None
    )
    import time

    for _ in range(12):
        mod.forecast_one(model, device, y, c)
    torch.cuda.synchronize()
    ts = []
    for _ in range(30):
        t0 = time.perf_counter_ns()
        mod.forecast_one(model, device, y, c)
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    print(
        f"wall time of one forecast (30 runs): median {np.median(ts):.2f} ms, min {min(ts):.2f}"
    )
    for rep in range(
        2
    ):  # the first profiled pass pays the profiler's own start-up cost
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            mod.forecast_one(model, device, y, c)
            torch.cuda.synchronize()
    rows = [
        (e.key, e.count, e.device_time_total)
        for e in prof.key_averages()
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    total_n = sum(r[1] for r in rows)
    total_t = sum(r[2] for r in rows)
    by = defaultdict(lambda: [0, 0.0])
    for name, cnt, t in rows:
        k = kind(name)
        by[k][0] += cnt
        by[k][1] += t
    print(
        f"L={n}, K={args.covariates}: {total_n} kernels, {total_t / 1000:.2f} ms of GPU kernel time"
    )
    print(f"{'kind':40s} {'kernels':>8s} {'GPU ms':>8s}")
    for k, (cnt, t) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"{k:40s} {cnt:8d} {t / 1000:8.2f}")
    print("\nlongest kernels:")
    for name, cnt, t in sorted(rows, key=lambda r: -r[2])[: args.top]:
        print(f"  {t / 1000:7.3f} ms  x{cnt:<4d} {name[:110]}")


if __name__ == "__main__":
    main()
