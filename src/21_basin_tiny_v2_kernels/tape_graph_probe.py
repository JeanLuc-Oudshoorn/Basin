"""Can the replay of a tape plan (ATen calls and generated Triton kernels) be captured into a CUDA graph, and what does it cost?
(A measurement for the next stage, not part of the module.)

For some (history length, covariates) the plan of the Triton model is replayed eagerly and from a captured `torch.cuda.CUDAGraph`; the
results must be identical in every raw bit.

    python tape_graph_probe.py
"""

import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import requests_set  # noqa: E402
from parity import CKPT, load_module  # noqa: E402

dev = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(0.5)
tri = load_module(HERE / "basin_tiny_v2_triton.py", "m215_tri_graph")
model = tri.load_model(CKPT, dev)
reqs = requests_set.load("bench")
fg = tri.fuse_group


def timeit(fn, n=60, reps=4):
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / n)
    return best * 1e3


for L, K in [(64, 0), (256, 3), (512, 5), (1024, 3)]:
    name, ctx, cov = [
        r
        for r in reqs
        if len(r[1]) == L
        and ((r[2] is None and K == 0) or (r[2] is not None and r[2].shape[0] == K))
    ][0]
    captured = {}
    orig_forward = type(model).forward

    def spy(self, c, vm, key):
        captured["args"] = (c, vm, key)
        return orig_forward(self, c, vm, key)

    type(model).forward = spy
    for _ in range(3):
        tri.forecast_one(model, dev, ctx, cov)
    type(model).forward = orig_forward
    c, vm, key = captured["args"]
    state = model._plans.get((tuple(c.shape), key))
    if isinstance(state, str):
        print(L, K, "plan state", state)
        continue
    static_in = c.clone()
    with torch.inference_mode():
        for _ in range(3):
            state.fn(static_in)
        torch.cuda.synchronize()
        eager = timeit(lambda: state.fn(static_in))
        want = state.fn(static_in)[0].clone()
        graph = torch.cuda.CUDAGraph()
        try:
            # warm-up on a side stream as the CUDA graph rules ask, then capture
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fg.STREAM[0] = s.cuda_stream
                for _ in range(2):
                    state.fn(static_in)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                fg.STREAM[0] = torch.cuda.current_stream().cuda_stream
                out = state.fn(static_in)[0]
            fg.STREAM[0] = torch.cuda.current_stream().cuda_stream
        except Exception as exc:
            print(L, K, "capture failed:", type(exc).__name__, str(exc)[:300])
            continue
        graph.replay()
        torch.cuda.synchronize()
        same = bool((out.view(torch.int32) == want.view(torch.int32)).all())
        replay = timeit(graph.replay, n=100)
    print(
        f"L={L:5d} K={K}: items {state.n_live}, eager replay {eager:6.2f} ms, graph replay {replay:6.2f} ms, bits {'identical' if same else 'DIFFERENT'}"
    )
