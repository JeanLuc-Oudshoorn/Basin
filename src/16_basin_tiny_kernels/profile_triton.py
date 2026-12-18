"""CPU time per stage of one Triton-model forward (GPU launches are asynchronous, so this is the launch cost of the stage).

python profile_triton.py --length 256 --covariates 3
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import CKPT, load_module  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--covariates", type=int, default=3)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    dev = torch.device("cuda")
    mod = load_module(HERE / "basin_tiny_triton.py", "triton_profiled")
    model = mod.load_model(CKPT, dev)
    rng = np.random.default_rng(0)
    t = np.linspace(0, 10, args.length, dtype=np.float32)
    ctx = (t + 0.1 * rng.standard_normal(args.length)).astype(np.float32)
    cov = (
        rng.standard_normal((args.covariates, args.length)).astype(np.float32)
        if args.covariates
        else None
    )
    for _ in range(30):
        mod.forecast_one(model, dev, ctx, cov)
    torch.cuda.synchronize()
    sums, n_calls = defaultdict(float), 0
    for _ in range(args.n):
        model.marks = model.surgical_copy.marks = []
        mod.forecast_one(model, dev, ctx, cov)
        marks = model.marks
        # one forecast of L >= 129 is a single forward; shorter ones have three, the stages are summed over them
        for (a, ta), (b, tb) in zip(marks[:-1], marks[1:]):
            if b != "start":
                sums[b] += tb - ta
        n_calls += 1
    model.marks = model.surgical_copy.marks = None
    total = sum(sums.values())
    print(
        f"L={args.length}, K={args.covariates}: CPU ms per forecast, by stage (sum of forward calls {total / n_calls * 1e3:.2f} ms)"
    )
    for k, v in sums.items():
        print(f"  {k:20s} {v / n_calls * 1e3:7.3f} ms")


if __name__ == "__main__":
    main()
