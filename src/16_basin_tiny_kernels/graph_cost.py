"""What the graphs of `basin_tiny_full.py` cost: the first request of every shape of the 120-request benchmark set (shape set-up, self-check,
capture, check replay), the memory they hold, and the time to drop them (a measurement tool).

    python graph_cost.py [--set bench]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import requests_set  # noqa: E402
from parity import CKPT, load_module  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=str(HERE / "basin_tiny_full.py"))
    ap.add_argument("--set", default="bench")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    mod = load_module(Path(args.module), "full_cost")
    model = mod.load_model(CKPT, dev)
    torch.cuda.synchronize()
    print(
        f"import and load: {time.perf_counter() - t0:.2f} s; memory after loading: {torch.cuda.memory_allocated() / 2**20:.0f} MiB"
    )
    reqs = requests_set.load(args.set)
    first, later = [], []
    for _, ctx, cov in reqs:  # first pass: every new shape is built
        before = model.graph_stats["captures"]
        t = time.perf_counter()
        mod.forecast_one(model, dev, ctx, cov)
        dt = (time.perf_counter() - t) * 1e3
        (first if model.graph_stats["captures"] > before else later).append(dt)
    print(
        f"first pass over {len(reqs)} requests: {len(first)} new shapes, first request of a shape: median {np.median(first):.0f} ms, max {np.max(first):.0f} ms; "
        f"the other {len(later)} requests (replays): median {np.median(later):.2f} ms"
    )
    torch.cuda.synchronize()
    print(
        f"graphs: {len(model._graphs)}; memory allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB, reserved {torch.cuda.memory_reserved() / 2**20:.0f} MiB, "
        f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB; stats {model.graph_stats}"
    )
    t = time.perf_counter()
    model.clear_graphs()
    torch.cuda.empty_cache()
    print(
        f"dropping all graphs: {(time.perf_counter() - t) * 1e3:.0f} ms; memory allocated afterwards {torch.cuda.memory_allocated() / 2**20:.0f} MiB"
    )


if __name__ == "__main__":
    main()
