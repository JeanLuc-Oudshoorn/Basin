"""Graph memory and per-shape latency of `basin_tiny_v2_full`: every distinct shape of the bench set, plans first, then graphs; eager Triton replay against graph replay (run from the repository root).

python src/21_basin_tiny_v2_kernels/graph_shapes.py
"""

import statistics
import sys
import time
from pathlib import Path

import torch

D = Path("src/21_basin_tiny_v2_kernels").resolve()
sys.path.insert(0, str(D))
import basin_tiny_v2_full as full  # noqa: E402
import requests_set  # noqa: E402
from research import CKPT  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.6)
dev = torch.device("cuda")
m = full.load_model(CKPT, dev)
m.graph_cache = 512
reqs = requests_set.load("bench")
keys = {}
for name, ctx, cov in reqs:
    k = m._key(ctx, cov)
    keys.setdefault(k, (name, ctx, cov))
order = sorted(keys.items())
print("requests", len(reqs), "distinct shapes", len(order))

# phase 1: plans (graphs recorded here are dropped when the arena grows; whatever is left is dropped below)
m.use_graphs = False
for k, (name, ctx, cov) in order:
    for _ in range(3):
        full.forecast_one(m, dev, ctx, cov)
m.use_graphs = True
m.clear_graphs()
torch.cuda.synchronize()
free0 = torch.cuda.mem_get_info()[0]
print(
    f"plans ready: arena {full.tape.ARENA.buf.numel() / 2**20:.0f} MB, free {free0 / 2**20:.0f} MB, reserved {torch.cuda.memory_reserved() / 2**20:.0f} MB"
)

# phase 2: record the graphs, one shape at a time, and time eager (no graph) and graph replays
rows = []
for i, (k, (name, ctx, cov)) in enumerate(order):
    m.use_graphs = False
    te = []
    for _ in range(12):
        t0 = time.perf_counter()
        full.forecast_one(m, dev, ctx, cov)
        te.append(time.perf_counter() - t0)
    m.use_graphs = True
    f_before = torch.cuda.mem_get_info()[0]
    full.forecast_one(m, dev, ctx, cov)  # eager + record
    f_after = torch.cuda.mem_get_info()[0]
    assert k in m._graphs, (k, m.graph_failures)  # nosec B101 - a check of this tool's own data
    tg = []
    for _ in range(12):
        t0 = time.perf_counter()
        full.forecast_one(m, dev, ctx, cov)
        tg.append(time.perf_counter() - t0)
    rows.append(
        (
            k,
            statistics.median(te[2:]) * 1e3,
            statistics.median(tg[2:]) * 1e3,
            (f_before - f_after) / 2**20,
        )
    )
print(f"{'shape (L_pad, variates, no_cov)':34s} eager ms  graph ms  graph MB")
for k, e, g, mb in rows:
    print(f"{str(k):34s} {e:8.2f}  {g:8.2f}  {mb:8.1f}")
free1 = torch.cuda.mem_get_info()[0]
print(
    f"{len(m._graphs)} graphs: {(free0 - free1) / 2**20:.0f} MB in total ({(free0 - free1) / 2**20 / len(m._graphs):.1f} MB per graph); stats {m.graph_stats}"
)
tg = [r[2] for r in rows]
te = [r[1] for r in rows]
print(
    f"median over shapes: eager {statistics.median(te):.2f} ms, graph {statistics.median(tg):.2f} ms"
)
