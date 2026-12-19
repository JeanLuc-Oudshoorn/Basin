"""Build the compiled-kernel cache of the release for this machine's key (Triton version, GPU architecture, CUDA version).

    python make_kernel_cache.py [--release results/basin_tiny_release/basin-tiny]

A fresh process with an empty Triton cache loads the release and forecasts every request shape a single forecast can take: every
history length from 2 to 128 (the three-call path, one graph per length), one length per number of history patches from 5 to 64
(the one-call path, one graph per patch count), a history longer than the model reads, each with 0 to 5 covariates, half of them
with gaps. The kernels it compiled are copied to `<release>/kernel_cache/<key>/` (which `basin_tiny.load_model` installs into
Triton's cache) and zipped next to the release folder as `basin-tiny-kernel-cache-<key>.zip`, for a separate download.
"""

import argparse
import json
import os
import shutil
import subprocess  # nosec B404 - runs this script itself
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def grid():
    lengths = list(range(2, 129)) + [32 * n for n in range(5, 65)] + [300, 1000, 2100]
    return [(length, k) for length in lengths for k in range(6)]


def child(release: str):
    sys.path.insert(0, release)
    import torch
    from basin_tiny import _check_request, kernel_cache_key, load_model

    torch.cuda.set_per_process_memory_fraction(0.4)
    t0 = time.perf_counter()
    model = load_model(release)
    if model.backend != "full":
        raise SystemExit(
            f"the release runs {model.backend!r} here, not the graph implementation"
        )
    shapes = grid()
    for i, (length, k) in enumerate(shapes):
        ctx, cov = _check_request(length, k, gaps=bool(i % 2), seed=1000 + i)
        model.forecast(ctx, cov)
        model.forecast(ctx, cov)  # the replay of the graph
    torch.cuda.synchronize()
    print(
        json.dumps(
            {
                "key": kernel_cache_key(model.device),
                "shapes": len(shapes),
                "seconds": round(time.perf_counter() - t0, 1),
                "graph_stats": dict(model.model.graph_stats),
                "graph_failures": len(model.model.graph_failures),
            }
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--release", default=str(ROOT / "results/basin_tiny_release/basin-tiny")
    )
    ap.add_argument("--child", action="store_true")
    args = ap.parse_args()
    if args.child:
        child(args.release)
        return
    release = Path(args.release)
    cache = Path(tempfile.mkdtemp(prefix="basin_tiny_kernel_build_"))
    out = subprocess.run(  # nosec B603 - this script with fixed arguments
        [sys.executable, __file__, "--child", "--release", str(release)],
        env={**os.environ, "TRITON_CACHE_DIR": str(cache)},
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [x for x in out.stdout.splitlines() if x.startswith("{")]
    if out.returncode or not lines:
        print(out.stdout[-3000:], out.stderr[-6000:])
        raise SystemExit("building the kernel cache failed")
    info = json.loads(lines[-1])
    target = release / "kernel_cache" / info["key"]
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(cache, target)
    # Triton's group files hold absolute paths of the build folder: keep them relative (<hash>/<file>); load_model makes them
    # absolute again where it installs the cache.
    for group in target.glob("*/__grp__*.json"):
        data = json.loads(group.read_text(encoding="utf-8"))
        data["child_paths"] = {
            name: "/".join(Path(p).parts[-2:])
            for name, p in data.get("child_paths", {}).items()
        }
        group.write_text(json.dumps(data), encoding="utf-8")
    files = [f for f in target.rglob("*") if f.is_file()]
    size = sum(f.stat().st_size for f in files) / 2**20
    archive = shutil.make_archive(
        str(release.parent / f"basin-tiny-kernel-cache-{info['key']}"),
        "zip",
        root_dir=release,
        base_dir=f"kernel_cache/{info['key']}",
    )
    shutil.rmtree(cache, ignore_errors=True)
    print(json.dumps(info))
    print(f"{target}: {len(files)} files, {size:.1f} MiB; archive {archive}")


if __name__ == "__main__":
    main()
