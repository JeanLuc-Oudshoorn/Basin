"""Kernel timeline of one CUDA-graph replay of Basin-Tiny: span, kernel time, gaps, time by kernel kind (run from the repository root).

python src/21_basin_tiny_v2_kernels/graph_timeline.py

The three replays are cut at the two largest gaps; replays run back to back, so for some shapes a cut falls inside a replay and the sums
cover a different number of replays (compare per replay: divide by the number of operations per replay of the shape).
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

D = Path("src/21_basin_tiny_v2_kernels").resolve()
sys.path.insert(0, str(D))
import basin_tiny_v2_full as full  # noqa: E402
import requests_set  # noqa: E402
from research import CKPT  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.6)
dev = torch.device("cuda")
m = full.load_model(CKPT, dev)
reqs = requests_set.load("bench")
shapes = [(64, 0), (256, 3), (1024, 3), (2048, 5)]


def kind(name: str) -> str:
    n = name.lower()
    if "memcpy" in n or "memset" in n:
        return "memcpy"
    if (
        "gemm" in n
        or "cutlass" in n
        or "sgemm" in n
        or "cublas" in n
        or "nvjet" in n
        or "xmma" in n
    ):
        return "gemm"
    if (
        "fmha" in n
        or "attention" in n
        or "flash" in n
        or "efficient" in n
        or "mem_eff" in n
    ):
        return "attention"
    if n.startswith("kern") or "tape_k" in n or n.startswith("triton"):
        return "triton"
    if "rms" in n or "norm" in n:
        return "norm"
    if "reduce" in n or "sum" in n:
        return "reduce"
    if "scan" in n or "cumsum" in n or "cummax" in n:
        return "scan"
    return "other"


for L, K in shapes:
    cand = [
        r
        for r in reqs
        if len(r[1]) == L
        and ((r[2] is None and K == 0) or (r[2] is not None and r[2].shape[0] == K))
    ]
    if not cand:
        print("no request", L, K)
        continue
    name, ctx, cov = cand[0]
    for _ in range(4):
        full.forecast_one(m, dev, ctx, cov)
    key = m._key(ctx, cov)
    assert key in m._graphs, (key, m.graph_failures)  # nosec B101 - a check of this tool's own data
    ent = m._graphs[key]
    for _ in range(5):
        ent.graph.replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        for _ in range(3):
            ent.graph.replay()
        torch.cuda.synchronize()
    ev = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    ev.sort(key=lambda e: e.time_range.start)
    t0 = ev[0].time_range.start
    # split the three replays at the biggest gaps
    starts = np.array([e.time_range.start for e in ev], dtype=np.float64)
    ends = np.array([e.time_range.end for e in ev], dtype=np.float64)
    gaps = starts[1:] - np.maximum.accumulate(ends)[:-1]
    cut = np.argsort(gaps)[-2:] + 1
    cut = sorted(cut.tolist())
    parts = [ev[: cut[0]], ev[cut[0] : cut[1]], ev[cut[1] :]]
    ev1 = parts[1]  # the middle replay
    s = min(e.time_range.start for e in ev1)
    f = max(e.time_range.end for e in ev1)
    dur = np.array([e.time_range.end - e.time_range.start for e in ev1])
    st = np.array([e.time_range.start for e in ev1])
    en = np.array([e.time_range.end for e in ev1])
    # time covered by at least one kernel
    order = np.argsort(st)
    busy = 0.0
    cur_end = -1e18
    cur_start = None
    for i in order:
        if st[i] > cur_end:
            if cur_start is not None:
                busy += cur_end - cur_start
            cur_start, cur_end = st[i], en[i]
        else:
            cur_end = max(cur_end, en[i])
    busy += cur_end - cur_start
    g = st[order][1:] - np.maximum.accumulate(en[order])[:-1]
    g = np.clip(g, 0, None)
    by = defaultdict(lambda: [0, 0.0])
    for e in ev1:
        k = kind(e.name)
        by[k][0] += 1
        by[k][1] += e.time_range.end - e.time_range.start
    print(
        f"\n=== L={L} K={K} (v={key[1]}): {len(ev1)} GPU operations, span {(f - s) / 1e3:.2f} ms, kernel time sum {dur.sum() / 1e3:.2f} ms, covered {busy / 1e3:.2f} ms, idle {(f - s - busy) / 1e3:.2f} ms"
    )
    print(
        f"    gaps: n={len(g)} mean {g.mean():.2f} us, median {np.median(g):.2f} us, sum {g.sum() / 1e3:.2f} ms, >5us: {(g > 5).sum()} ({g[g > 5].sum() / 1e3:.2f} ms)"
    )
    for k, (n, t) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(
            f"    {k:10s} {n:5d} kernels {t / 1e3:7.2f} ms ({t / dur.sum() * 100:4.1f}%)  mean {t / n:6.1f} us"
        )
    top = defaultdict(lambda: [0, 0.0])
    for e in ev1:
        nm = re.sub(r"\(.*", "", e.name)[:70]
        top[nm][0] += 1
        top[nm][1] += e.time_range.end - e.time_range.start
    for nm, (n, t) in sorted(top.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"      {t / 1e3:6.2f} ms {n:4d}x  {nm}")
