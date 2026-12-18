"""The GPU timeline of one graph replay of `basin_tiny_full.py` (a measurement tool).

The torch profiler (CUPTI) sees the kernels of a graph individually: this runs one request shape a few times, takes the last replay and
reports its span, the part of it in which some kernel is running, the idle gaps longer than 4 us, and (with --dump) every kernel with
its start offset and duration in a text file. Nsight Systems does not trace the GPU under WSL2, this does.

    python graph_timeline.py [--length 256] [--covariates 3] [--dump results/.../timeline.txt]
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
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--covariates", type=int, default=3)
    ap.add_argument(
        "--dump",
        default=None,
        help="write every kernel of the last replay (start us, duration us, name) to this file",
    )
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    dev = torch.device("cuda")
    mod = load_module(Path(args.module), "full_timeline")
    model = mod.load_model(CKPT, dev)
    rng = np.random.default_rng(1)
    t = np.arange(args.length, dtype=np.float32)
    ctx = (np.sin(t * 0.07) * 3 + 0.2 * rng.standard_normal(args.length)).astype(
        np.float32
    )
    k = args.covariates
    cov = (
        None
        if k == 0
        else (rng.standard_normal((k, args.length)) * 2 + 1).astype(np.float32)
    )
    for _ in range(5):
        mod.forecast_one(model, dev, ctx, cov)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        for _ in range(3):
            mod.forecast_one(model, dev, ctx, cov)
        torch.cuda.synchronize()
    ev = sorted(
        (e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    last = ev[-(len(ev) // 3) :]  # the three requests have the same number of events
    t0 = last[0].time_range.start
    span = last[-1].time_range.end - t0
    iv = sorted((e.time_range.start - t0, e.time_range.end - t0) for e in last)
    busy, cur_s, cur_e = 0.0, iv[0][0], iv[0][1]
    gaps = []
    for a, b in iv[1:]:
        if a > cur_e:
            busy += cur_e - cur_s
            if a - cur_e > 4.0:
                gaps.append((round(a - cur_e, 1), round(a, 1)))
            cur_s, cur_e = a, b
        else:
            cur_e = max(cur_e, b)
    busy += cur_e - cur_s
    print(
        f"{len(last)} kernels in the last replay; first start to last end {span:.0f} us; a kernel is running for {busy:.0f} us of it"
    )
    print(
        f"sum of the durations {sum(e.time_range.elapsed_us() for e in last):.0f} us (more than the span: branches run at the same time)"
    )
    print("idle gaps over 4 us (length, at offset):", gaps)
    if args.dump:
        Path(args.dump).write_text(
            "\n".join(
                f"{e.time_range.start - t0:8.1f} {e.time_range.elapsed_us():7.1f} {e.name[:90]}"
                for e in last
            ),
            encoding="utf-8",
        )
        print("kernel list written to", args.dump)


if __name__ == "__main__":
    main()
