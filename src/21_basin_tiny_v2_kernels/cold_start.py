"""Start-up cost of the released model: loading, the start-up check, kernel compilation and graph recording.

    python cold_start.py [--release results/basin_tiny_v2_release/basin-tiny]

Runs two fresh processes, each with its own working directory outside the repository (the folder a user downloads is all they
have): the first with empty kernel caches (a first start on a new machine: both the generated kernels of `basin_tiny_v2` and Triton's
own cache are new), the second with the caches the first one filled (every later start). Each reports the time from `import` to a
loaded model, then the first, second and third request of every history length of a small grid (the first runs plain PyTorch and
builds the shape's caches, the second makes the plan and records the graph, the third replays it), the GPU memory, and the size
of the kernel caches.
"""

import argparse
import json
import os
import subprocess  # nosec B404 - runs this script itself
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LENGTHS = (64, 256, 1024, 2048)
COVARIATES = (0, 3)


def child(release: str, backend: str):
    t0 = time.perf_counter()
    sys.path.insert(0, release)
    import numpy as np
    import torch
    from basin_tiny_v2 import _check_request, load_model

    torch.cuda.set_per_process_memory_fraction(0.6)
    t_import = time.perf_counter() - t0
    model = load_model(release, backend=backend)
    torch.cuda.synchronize()
    t_load = time.perf_counter() - t0
    rows = []
    for length in LENGTHS:
        for k in COVARIATES:
            ctx, cov = _check_request(length, k, False, seed=length + k)
            times = []
            for _ in range(3):
                a = time.perf_counter()
                model.forecast(ctx, cov)
                times.append(1000 * (time.perf_counter() - a))
            rows.append(
                {"length": length, "covariates": k, "ms": [round(x, 1) for x in times]}
            )
    first = [r["ms"][0] for r in rows]
    second = [r["ms"][1] for r in rows]
    third = [r["ms"][2] for r in rows]
    print(
        json.dumps(
            {
                "backend": model.backend,
                "check": model.check,
                "tried": model.tried,
                "import_s": round(t_import, 2),
                "ready_s": round(t_load, 2),
                "first_request_ms_median": round(float(np.median(first)), 1),
                "second_request_ms_median": round(float(np.median(second)), 1),
                "second_request_ms_max": round(float(np.max(second)), 1),
                "third_request_ms_median": round(float(np.median(third)), 2),
                "total_s": round(time.perf_counter() - t0, 2),
                "gpu_mib_reserved": round(torch.cuda.memory_reserved() / 2**20),
                "rows": rows,
            }
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--release", default=str(ROOT / "results/basin_tiny_v2_release/basin-tiny")
    )
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--child", action="store_true")
    args = ap.parse_args()
    if args.child:
        child(args.release, args.backend)
        return
    work = tempfile.mkdtemp(prefix="basin_tiny_v2_cold_")
    triton_cache = Path(work) / "triton_cache"
    kernels = Path(work) / "kernels"
    env = {
        **os.environ,
        "TRITON_CACHE_DIR": str(triton_cache),
        "BASIN_KERNEL_DIR": str(kernels),
    }
    for label in ("cold (empty kernel caches)", "warm (the caches of the first run)"):
        t = time.perf_counter()
        out = subprocess.run(  # nosec B603 - this script with fixed arguments
            [
                sys.executable,
                "-W",
                "ignore",
                str(Path(__file__).resolve()),
                "--child",
                "--release",
                args.release,
                "--backend",
                args.backend,
            ],
            env=env,
            cwd=work,  # not the repository: nothing but the release folder is importable
            capture_output=True,
            text=True,
            check=False,
        )
        line = [x for x in out.stdout.splitlines() if x.startswith("{")]
        if not line:
            print(label, "FAILED\n", out.stdout[-2000:], out.stderr[-4000:])
            return
        res = json.loads(line[-1])
        res.pop("rows")
        size = sum(f.stat().st_size for f in triton_cache.rglob("*") if f.is_file())
        files = sum(1 for f in triton_cache.rglob("*") if f.is_file())
        generated = sum(1 for f in kernels.glob("k_*.py"))
        print(
            f"== {label}: {json.dumps(res)} (process {time.perf_counter() - t:.0f} s)"
        )
        print(
            f"   Triton cache: {files} files, {size / 2**20:.1f} MiB; generated kernel sources: {generated} in {kernels}",
            flush=True,
        )


if __name__ == "__main__":
    main()
