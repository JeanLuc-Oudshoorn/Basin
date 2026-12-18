"""The kernels of one forecast in launch order, with their GPU durations and the idle time before each (a measurement tool).

Runs one forward of a module's model on a synthetic batch under the profiler (CUDA activities only) and prints the kernels grouped
by name (count, total, mean duration, mean idle gap before the kernel), then the first kernels in order. Under the profiler the
CPU side is slower than usual, so the gaps in the CPU-bound stretches (features, head) are larger than in a real request; in the layer
loop, which is GPU-bound, they are real (about 2 to 3 us between dependent kernels).

    python kernel_timeline.py [--module basin_tiny_triton.py] [--length 256] [--variates 4] [--first 60]
"""

import argparse
import collections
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
    ap.add_argument("--module", default=str(HERE / "basin_tiny_triton.py"))
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--variates", type=int, default=4)
    ap.add_argument(
        "--batch",
        type=int,
        default=2,
        help="rows of the call (a request is a mirror pair: 2)",
    )
    ap.add_argument(
        "--first", type=int, default=60, help="how many kernels to list in launch order"
    )
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    dev = torch.device("cuda")
    mod = load_module(Path(args.module), "tri_timeline")
    model = mod.load_model(CKPT, dev)
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    rng = np.random.default_rng(0)
    t = np.arange(args.length, dtype=np.float32)
    x = np.sin(t * 0.21)[None, None, :] * (
        1 + rng.random((args.batch, args.variates, 1))
    ) + 0.1 * rng.standard_normal((args.batch, args.variates, args.length))
    x = torch.from_numpy(x.astype(np.float32)).to(dev)
    with torch.inference_mode(), amp:
        for _ in range(5):
            model(x, None)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            model(x, None)
            torch.cuda.synchronize()
    events = [
        e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    events.sort(key=lambda e: e.time_range.start)
    rows, prev_end = [], None
    for e in events:
        start, dur = e.time_range.start, e.time_range.elapsed_us()
        rows.append(
            (e.name[:46], dur, (start - prev_end) if prev_end is not None else 0.0)
        )
        prev_end = start + dur
    span = events[-1].time_range.end - events[0].time_range.start
    print(
        f"L={args.length} V={args.variates} B={args.batch}: {len(rows)} kernels, kernel time {sum(r[1] for r in rows):.0f} us, "
        f"first start to last end {span:.0f} us"
    )
    agg = collections.OrderedDict()
    for name, dur, gap in rows:
        a = agg.setdefault(name, [0, 0.0, 0.0])
        a[0] += 1
        a[1] += dur
        a[2] += gap
    print(
        "name                                            n   total us   mean us   mean gap before us"
    )
    for name, (n, dur, gap) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:24]:
        print(f"{name:46s} {n:3d} {dur:9.1f} {dur / n:9.2f} {gap / n:9.2f}")
    print(f"--- the first {args.first} kernels in launch order ---")
    for i, (name, dur, gap) in enumerate(rows[: args.first]):
        print(f"{i:3d} {name:46s} {dur:6.1f} us  gap {gap:5.1f}")


if __name__ == "__main__":
    main()
