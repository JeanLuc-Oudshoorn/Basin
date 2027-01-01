"""Two independent float32 products of the layers' shapes in one CUDA graph: one after the other, or on two streams."""

import numpy as np
import torch
import torch.nn.functional as F

torch.cuda.set_per_process_memory_fraction(0.3)
dev = torch.device("cuda")
torch.manual_seed(0)
M = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 184
x = torch.randn(M, 384, device=dev)
wq = torch.randn(1152, 384, device=dev)
wg = torch.randn(384, 384, device=dev)
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
REP = 20


def seq():
    for _ in range(REP):
        F.linear(x, wq)
        F.linear(x, wg)


def par():
    ev = torch.cuda.Event()
    ev.record()
    s1.wait_event(ev)
    s2.wait_event(ev)
    with torch.cuda.stream(s1):
        for _ in range(REP):
            F.linear(x, wq)
    with torch.cuda.stream(s2):
        for _ in range(REP):
            F.linear(x, wg)
    e1 = torch.cuda.Event()
    e2 = torch.cuda.Event()
    e1.record(s1)
    e2.record(s2)
    torch.cuda.current_stream().wait_event(e1)
    torch.cuda.current_stream().wait_event(e2)


def only(wt):
    def f():
        for _ in range(REP):
            F.linear(x, wt)

    return f


def graph_of(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    main = torch.cuda.Stream()
    with torch.cuda.graph(g, stream=main):
        fn()
    return g


def t(g, n=200):
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)
    for _ in range(n):
        st.record()
        g.replay()
        en.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(en))
    return float(np.median(ts)) * 1e3 / REP


print(
    f"M={M}: qkv-shaped product alone {t(graph_of(only(wq))):.1f} us | gate-shaped alone {t(graph_of(only(wg))):.1f} us | one after the other {t(graph_of(seq)):.1f} us (per pair) | on two streams {t(graph_of(par)):.1f} us (per pair)"
)
