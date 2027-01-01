"""How much of a graph request is host work? GPU-only loop (replay + wait) against the whole request (run from the repository root).

python src/21_basin_tiny_v2_kernels/host_overhead.py
"""

import statistics
import sys
import time
from pathlib import Path

import torch

D = Path("src/21_basin_tiny_v2_kernels").resolve()
sys.path.insert(0, str(D))
import basin_tiny_v2_full as full  # noqa: E402
import basin_tiny_v2_pytorch as pt  # noqa: E402
import requests_set  # noqa: E402
from research import CKPT  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.6)
dev = torch.device("cuda")
m = full.load_model(CKPT, dev)
reqs = requests_set.load("bench")


def med(f, n=200, skip=20):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts[skip:]) * 1e3


for L, K in [(64, 0), (256, 3), (1024, 3)]:
    cand = [
        r
        for r in reqs
        if len(r[1]) == L
        and ((r[2] is None and K == 0) or (r[2] is not None and r[2].shape[0] == K))
    ]
    name, ctx, cov = cand[0]
    for _ in range(4):
        full.forecast_one(m, dev, ctx, cov)
    ent = m._graphs[m._key(ctx, cov)]
    stream = torch.cuda.current_stream()

    def gpu_only():
        ent.graph.replay()
        stream.synchronize()

    def launch_only():
        ent.graph.replay()

    def fill_only():
        m._fill(ent, ctx, cov, 2048)

    def guard_only():
        pt.guard_np(ent.host_out_np[0].T.copy(), ctx)

    ev = torch.cuda.Event()

    def gpu_event_poll():
        ent.graph.replay()
        ev.record()
        while not ev.query():
            pass

    def request():
        full.forecast_one(m, dev, ctx, cov)

    t_req = med(request)
    t_gpu = med(gpu_only)
    t_poll = med(gpu_event_poll)
    # launch cost alone (CPU time of replay(), not waiting): queue 20 then sync
    ts = []
    for _ in range(50):
        stream.synchronize()
        t0 = time.perf_counter()
        ent.graph.replay()
        ts.append(time.perf_counter() - t0)
    stream.synchronize()
    t_launch = statistics.median(ts) * 1e3
    t_fill = med(fill_only, 500, 50)
    t_guard = med(guard_only, 500, 50)
    print(
        f"L={L} K={K}: request {t_req:.3f} ms | replay+sync {t_gpu:.3f} | replay+event poll {t_poll:.3f} | replay() call {t_launch:.3f} | fill {t_fill:.3f} | guard {t_guard:.3f} | host extra = {t_req - t_gpu:.3f} ms"
    )
