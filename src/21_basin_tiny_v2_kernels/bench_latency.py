"""Latency of one Basin-Tiny forecast: history in (numpy), forecast out (numpy), including every transfer and the guard.

Protocol (the one of the Basin-Tiny tables): one table at one origin = one request, 112 steps, steady state after a
warm-up pass; the reported figure is the median over all timed requests of the 120-request real-data set (20 per context
length 64 ... 2048, covariate counts 0 to 5 mixed in). One model call per request (no short-context upsampling).

    python bench_latency.py --device cuda                           the working-tree module alone
    python bench_latency.py --device cuda --ref-module research.py  A/B against the research code (interleaved per request)
    python bench_latency.py --device cuda --ref HEAD                A/B against the committed module
    python bench_latency.py --device cuda --fixed                   the fixed-length probes (L = 128, 256, 1024)
"""

import argparse
import gc
import json
import subprocess  # nosec B404 - runs git on this repository
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import requests_set  # noqa: E402
from parity import CKPT, load_module  # noqa: E402

MODULE = HERE / "basin_tiny_v2_pytorch.py"
REL = "src/21_basin_tiny_v2_kernels/basin_tiny_v2_pytorch.py"


def git_version(rev: str, tag: str, rel: str = REL) -> Path:
    out = requests_set.CACHE / f"module_{tag}.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = subprocess.run(  # nosec B603 B607 - `git show` of a revision named on the command line
        ["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    out.write_bytes(text)
    return out


def stats(ms: np.ndarray) -> dict:
    return {
        "median": float(np.median(ms)),
        "mean": float(ms.mean()),
        "p95": float(np.percentile(ms, 95)),
        "min": float(ms.min()),
        "n": int(ms.size),
    }


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_one(mod, model, device, ctx, cov, plain: bool):
    if not plain:
        mod.forecast_one(model, device, ctx, cov)
        return
    # one mirror-pair model call without the guard
    y = ctx[None, None, :]
    if cov is None or cov.shape[0] == 0:
        mod.predict_batch(
            model,
            y,
            np.full_like(y, np.nan),
            device,
            var_mask_np=np.array([[True, False]]),
        )
    else:
        mod.predict_batch(model, y, cov[None], device)


def time_requests(variants, reqs, device, passes: int, plain: bool = False):
    """variants: {tag: (module, model)}. Returns {tag: ms array (passes, n_req)}, interleaved A/B per request."""
    tags = list(variants)
    times = {t: np.zeros((passes, len(reqs))) for t in tags}
    for p in range(passes):
        for i, (_, ctx, cov) in enumerate(reqs):
            order = tags if (p + i) % 2 == 0 else tags[::-1]
            for t in order:
                mod, model = variants[t]
                t0 = time.perf_counter_ns()
                run_one(mod, model, device, ctx, cov, plain)
                times[t][p, i] = (time.perf_counter_ns() - t0) / 1e6
    return times


def report(times, reqs, tag_names):
    lens = np.array([len(r[1]) for r in reqs])
    for t, arr in times.items():
        s = stats(arr)
        print(
            f"{tag_names.get(t, t):>16s}: median {s['median']:7.2f} ms  mean {s['mean']:7.2f}  p95 {s['p95']:7.2f}  min {s['min']:6.2f}  ({s['n']} samples)"
        )
        by = {int(n): float(np.median(arr[:, lens == n])) for n in sorted(set(lens))}
        print(
            "                   per length (median):",
            "  ".join(f"L={n}: {v:.1f}" for n, v in by.items()),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument(
        "--ref",
        default=None,
        help="git revision of the module to compare against (e.g. HEAD)",
    )
    ap.add_argument(
        "--ref-file",
        default=REL,
        help="file of that revision, relative to the repository",
    )
    ap.add_argument(
        "--ref-module",
        default=None,
        help="path of another module file to compare against (e.g. research.py)",
    )
    ap.add_argument("--module", default=str(MODULE))
    ap.add_argument(
        "--ref-set",
        nargs="*",
        default=[],
        help="Class.attr=int settings applied to the reference module",
    )
    ap.add_argument(
        "--work-set",
        nargs="*",
        default=[],
        help="Class.attr=int settings applied to the working module",
    )
    ap.add_argument("--set", default="bench")
    ap.add_argument(
        "--threads", type=int, default=0, help="CPU threads (0 = leave the default)"
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--min-len",
        type=int,
        default=0,
        help="only requests with at least this many steps",
    )
    ap.add_argument(
        "--min-k",
        type=int,
        default=0,
        help="only requests with at least this many covariates",
    )
    ap.add_argument(
        "--fixed",
        action="store_true",
        help="fixed-length probes instead of the real request set",
    )
    ap.add_argument(
        "--plain",
        action="store_true",
        help="time one mirror-pair model call only (no guard)",
    )
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)

    def apply_settings(mod, specs):
        for spec in specs:
            target, val = spec.split("=")
            cls, attr = target.split(".")
            setattr(
                getattr(mod, cls), attr, int(val) if val.lstrip("-").isdigit() else val
            )

    variants, names = {}, {}
    if args.ref or args.ref_module:
        path = (
            Path(args.ref_module)
            if args.ref_module
            else git_version(args.ref, "ref", args.ref_file)
        )
        a = load_module(path, "basin_tiny_v2_ref")
        apply_settings(a, args.ref_set)
        variants["A"] = (a, a.load_model(CKPT, device))
        names["A"] = f"ref {args.ref_module or args.ref}"[:16]
    b = load_module(Path(args.module), "basin_tiny_v2_work")
    apply_settings(b, args.work_set)
    variants["B"] = (b, b.load_model(CKPT, device))
    names["B"] = "working tree" if "A" in variants else "module"

    if args.fixed:
        rng = np.random.default_rng(0)
        reqs = []
        for n in (128, 256, 1024):
            t = np.linspace(0, 10, n, dtype=np.float32)
            reqs.append(
                (
                    f"fixed_L{n}",
                    (t + 0.1 * rng.standard_normal(n)).astype(np.float32),
                    rng.standard_normal((3, n)).astype(np.float32),
                )
            )
    else:
        reqs = requests_set.load(args.set)
    reqs = [
        r
        for r in reqs
        if len(r[1]) >= args.min_len
        and (0 if r[2] is None else r[2].shape[0]) >= args.min_k
    ]
    if args.limit:
        reqs = reqs[: args.limit]

    gc.collect()
    gc.freeze()
    for mod, model in variants.values():  # warm-up: every request twice, untimed
        for _ in range(2):
            for _, ctx, cov in reqs:
                run_one(mod, model, device, ctx, cov, args.plain)
    sync(device)
    gc.disable()
    times = time_requests(variants, reqs, device, args.passes, args.plain)
    gc.enable()
    print(
        f"device {device}, torch {torch.__version__}, {len(reqs)} requests x {args.passes} passes"
    )
    if args.fixed:
        for t, arr in times.items():
            print(
                f"{names[t]:>16s}:",
                "  ".join(
                    f"{reqs[i][0]}: {np.median(arr[:, i]):.2f} ms"
                    for i in range(len(reqs))
                ),
            )
    else:
        report(times, reqs, names)
    if "A" in variants:
        ratio = np.median(times["B"] / times["A"])
        print(
            f"paired median ratio working/ref = {ratio:.4f}  (time {(ratio - 1) * 100:+.1f}%)"
        )
        per_pass = np.median(times["B"] / times["A"], axis=1)
        print("per-pass ratios:", " ".join(f"{x:.3f}" for x in per_pass))
    if args.json:
        Path(args.json).write_text(
            json.dumps({n: stats(a) for n, a in times.items()}, indent=1)
        )


if __name__ == "__main__":
    main()
