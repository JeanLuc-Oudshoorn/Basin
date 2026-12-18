"""The replay of every request shape of the benchmark grid: time of the graph, time a kernel is running, sum of the kernel durations and the idle gaps
(a measurement tool for `basin_tiny_full.py`). A shape whose graph schedules badly shows up as a long idle gap or as no overlap (sum equal to busy time).

    python graph_scan.py [--lengths 64,128,256,512,1024,2048] [--covariates 0,1,2,3,4,5]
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
    ap.add_argument("--module", default=str(HERE / "basin_tiny_full.py"))
    ap.add_argument("--lengths", default="64,128,256,512,1024,2048")
    ap.add_argument("--covariates", default="0,1,2,3,4,5")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    dev = torch.device("cuda")
    mod = load_module(Path(args.module), "full_scan")
    model = mod.load_model(CKPT, dev)
    rng = np.random.default_rng(1)
    print(f"{'L':>5} {'K':>2} {'replay us':>10} {'busy':>7} {'sum':>7} {'gaps>4us':>9}")
    for length in [int(a) for a in args.lengths.split(",")]:
        for k in [int(a) for a in args.covariates.split(",")]:
            t = np.arange(length, dtype=np.float32)
            ctx = (np.sin(t * 0.07) * 3 + 0.2 * rng.standard_normal(length)).astype(
                np.float32
            )
            cov = (
                None
                if k == 0
                else (rng.standard_normal((k, length)) * 2 + 1).astype(np.float32)
            )
            mod.forecast_one(model, dev, ctx, cov)  # builds the graph
            mod.forecast_one(model, dev, ctx, cov)
            multi = length <= mod.pt.UPSAMPLE_MAX_LEN
            v = k + 1 if k else 2
            hist_max = model.cfg.max_context_patches * model.cfg.patch_size
            key = (
                ("multi", length, v, cov is None)
                if multi
                else (
                    "one",
                    -(-min(length, hist_max) // model.cfg.patch_size),
                    v,
                    cov is None,
                )
            )
            ent = model._graphs.get(key)
            if ent is None:
                print(f"{length:5d} {k:2d}  no graph")
                continue
            for _ in range(10):
                ent.graph.replay()
            torch.cuda.synchronize()
            e0, e1 = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            e0.record()
            for _ in range(100):
                ent.graph.replay()
            e1.record()
            torch.cuda.synchronize()
            replay = e0.elapsed_time(e1) / 100 * 1e3
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                ent.graph.replay()
                torch.cuda.synchronize()
            ev = sorted(
                (
                    e
                    for e in prof.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA
                ),
                key=lambda e: e.time_range.start,
            )
            t0 = ev[0].time_range.start
            iv = [(e.time_range.start - t0, e.time_range.end - t0) for e in ev]
            busy, cs, ce, gaps = 0.0, iv[0][0], iv[0][1], []
            for a, b in iv[1:]:
                if a > ce:
                    busy += ce - cs
                    if a - ce > 4:
                        gaps.append(round(a - ce))
                    cs, ce = a, b
                else:
                    ce = max(ce, b)
            busy += ce - cs
            print(
                f"{length:5d} {k:2d} {replay:10.0f} {busy:7.0f} {sum(b - a for a, b in iv):7.0f} {len(gaps):9d}  {gaps}",
                flush=True,
            )


if __name__ == "__main__":
    main()
