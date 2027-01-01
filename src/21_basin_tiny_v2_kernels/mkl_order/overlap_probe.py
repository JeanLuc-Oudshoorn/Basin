"""Do two branches of a CUDA graph run at the same time here? A: 300 dependent tiny kernels; B: 60 dependent GEMMs (the layers' shapes)."""

import time

import numpy as np
import torch

torch.cuda.set_per_process_memory_fraction(0.3)
dev = torch.device("cuda")
a = torch.zeros(1024, device=dev)
one = torch.ones(1024, device=dev)
x = torch.randn(184, 384, device=dev)
w1 = torch.randn(1152, 384, device=dev)
w2 = torch.randn(384, 1152, device=dev)
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()


def chain_a():
    for _ in range(300):
        a.add_(one)


def chain_b():
    y = x
    for _ in range(30):
        y = torch.nn.functional.linear(torch.nn.functional.linear(y, w1), w2)


def capture(fns):
    # fns: list of callables, each on its own stream, forked from the capture stream
    g = torch.cuda.CUDAGraph()
    for _ in range(3):
        for f in fns:
            f()
    torch.cuda.synchronize()
    main = torch.cuda.Stream()
    with torch.cuda.graph(g, stream=main):
        ev = torch.cuda.Event()
        ev.record(main)
        streams = [s1, s2][: len(fns)]
        evs = []
        for f, s in zip(fns, streams):
            s.wait_event(ev)
            with torch.cuda.stream(s):
                f()
            e = torch.cuda.Event()
            e.record(s)
            evs.append(e)
        for e in evs:
            main.wait_event(e)
    return g


def time_graph(g, n=200):
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1e3


ga = capture([chain_a])
gb = capture([chain_b])
gab = capture([chain_a, chain_b])
ta, tb, tab = time_graph(ga), time_graph(gb), time_graph(gab)
print(
    f"A alone {ta:.3f} ms | B alone {tb:.3f} ms | A and B as parallel branches {tab:.3f} ms | sum {ta + tb:.3f} | ideal max {max(ta, tb):.3f}"
)
