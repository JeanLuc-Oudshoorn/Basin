"""Stress test of the graph versions: request shapes replayed in alternation, thousands of times, each result compared in raw bits with
plain PyTorch (graph replays first, then the eager plans).

    python stress_branch.py [rounds] [module]

`rounds` rounds of the 8 request shapes (default 1,500); `module` is basin_tiny_v2_full (default) or basin_tiny_v2_graph.
Prints the number of mismatches (0 expected)."""

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import basin_tiny_v2_pytorch as pt  # noqa: E402
import tape  # noqa: E402
from research import CKPT  # noqa: E402

SHAPES = [
    (64, 0),
    (96, 1),
    (256, 3),
    (333, 2),
    (512, 4),
    (1024, 5),
    (200, 0),
    (700, 1),
]


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    mod = importlib.import_module(
        sys.argv[2] if len(sys.argv) > 2 else "basin_tiny_v2_full"
    )
    torch.cuda.set_per_process_memory_fraction(0.6)
    dev = torch.device("cuda")
    plain = pt.load_model(CKPT, dev)
    model = mod.load_model(CKPT, dev)
    rng = np.random.default_rng(1)
    reqs = []
    for n, k in SHAPES:
        ctx = (np.cumsum(rng.standard_normal(n)) + 3.0).astype(np.float32)
        cov = rng.standard_normal((k, n)).astype(np.float32) if k else None
        ctx[rng.integers(0, n, 3)] = np.nan
        want = pt.forecast_one(plain, dev, ctx, cov)
        for _ in range(4):  # the shape's caches, its plan and its graph
            pt.forecast_one(model, dev, ctx, cov)
        model.record(ctx, cov)
        model.record(ctx, cov)
        reqs.append((n, k, ctx, cov, want))
    plans = [p for p in model._plans.values() if isinstance(p, tape.Plan)]
    print(
        "plans with a branch:",
        sum(p.branch is not None for p in plans),
        "of",
        len(plans),
        "| graphs:",
        len(model._graphs),
        "failures:",
        model.graph_failures,
        flush=True,
    )
    bad = 0
    t0 = time.time()
    for i in range(rounds):
        for n, k, ctx, cov, want in reqs:
            got = model.forecast_request(ctx, cov)
            if got is None or not same_bits(got, want):
                bad += 1
                if bad < 5:
                    print("MISMATCH at round", i, "shape", (n, k), flush=True)
        if i % 500 == 499:
            print(
                f"  {(i + 1) * len(reqs)} replays, {bad} mismatches, {time.time() - t0:.0f} s",
                flush=True,
            )
    for _ in range(200):  # the eager (non-graph) plans as well
        for n, k, ctx, cov, want in reqs:
            if not same_bits(pt.forecast_one(model, dev, ctx, cov), want):
                bad += 1
    print(f"total mismatches: {bad}", flush=True)


if __name__ == "__main__":
    main()
