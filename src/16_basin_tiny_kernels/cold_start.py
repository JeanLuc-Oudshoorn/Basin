"""Start-up cost of the released model: loading, the start-up check, kernel compilation and graph recording.

    python cold_start.py [--release results/basin_tiny_release/basin-tiny]

Runs two fresh processes: the first with an empty Triton kernel cache (a first start on a new machine), the second with the cache
the first one filled (every later start). Each reports the time from `import` to a loaded model, then the first and the second
request of every history length of the benchmark grid (the first records the graph of its shape, the second replays it), the GPU
memory, and the size of the kernel cache.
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
LENGTHS = (64, 128, 256, 512, 1024, 2048)
COVARIATES = (0, 3)


def child(release: str, backend: str):
    t0 = time.perf_counter()
    sys.path.insert(0, release)
    import numpy as np
    import torch
    from basin_tiny import _check_request, load_model

    torch.cuda.set_per_process_memory_fraction(0.4)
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
                torch.cuda.synchronize()
                a = time.perf_counter()
                model.forecast(ctx, cov)
                torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - a))
            rows.append(
                {"length": length, "covariates": k, "ms": [round(x, 2) for x in times]}
            )
    first = [r["ms"][0] for r in rows]
    later = [r["ms"][2] for r in rows]
    print(
        json.dumps(
            {
                "backend": model.backend,
                "check": model.check,
                "import_s": round(t_import, 2),
                "ready_s": round(t_load, 2),
                "first_request_ms_median": round(float(np.median(first)), 1),
                "first_request_ms_max": round(float(np.max(first)), 1),
                "third_request_ms_median": round(float(np.median(later)), 2),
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
        "--release", default=str(ROOT / "results/basin_tiny_release/basin-tiny")
    )
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--child", action="store_true")
    args = ap.parse_args()
    if args.child:
        child(args.release, args.backend)
        return
    cache = tempfile.mkdtemp(prefix="basin_tiny_triton_cache_")
    env = {**os.environ, "TRITON_CACHE_DIR": cache}
    for label in ("cold (empty kernel cache)", "warm (cache of the first run)"):
        out = subprocess.run(  # nosec B603 - this script with fixed arguments
            [
                sys.executable,
                __file__,
                "--child",
                "--release",
                args.release,
                "--backend",
                args.backend,
            ],
            env=env,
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
        size = sum(f.stat().st_size for f in Path(cache).rglob("*") if f.is_file())
        files = sum(1 for f in Path(cache).rglob("*") if f.is_file())
        print(f"== {label}: {json.dumps(res)}")
        print(
            f"   kernel cache: {files} files, {size / 2**20:.1f} MiB in {cache}",
            flush=True,
        )


if __name__ == "__main__":
    main()
