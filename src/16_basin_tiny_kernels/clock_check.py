"""Is the GPU clock (%globaltimer, the clock of CUDA events and of the profiler) in step with the host clock?

A graph of: a stamp kernel A, a busy kernel of a chosen length, a stamp kernel B. The stamps write the GPU clock and a flag (behind a system-scope fence) into page-locked
host memory; the host spins on the flags, so it sees A and B when they happen. Prints the time between A and B on the host clock and on the GPU clock for busy kernels of five
lengths (on the RTX 5070 in WSL2 the GPU clock reads 4 to 5% less).

    python clock_check.py
"""

import os
import time

import numpy as np
import torch
import triton
import triton.language as tl

torch.cuda.set_per_process_memory_fraction(0.4)
dev = torch.device("cuda")


@triton.jit
def _k_stamp(ptr, slot, val):
    i = tl.arange(0, 32)
    t = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer; mov.u32 $1, $2;",
        "=l,=r,r",
        [i],
        dtype=(tl.int64, tl.int32),
        is_pure=False,
        pack=1,
    )
    p64 = ptr.to(tl.pointer_type(tl.int64))
    tl.store(p64 + slot * 2 + 1 + i * 0, t[0], mask=i < 1)
    z = tl.inline_asm_elementwise(
        "membar.sys; mov.u32 $0, $1;",
        "=r,r",
        [i],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.store(
        ptr + slot * 4 + i * 0,
        tl.zeros((32,), dtype=tl.float32) + val,
        mask=(i < 1) & (z >= 0),
    )


@triton.jit
def _k_busy(x_ptr, N, REPS: tl.constexpr, BLK: tl.constexpr):
    i = tl.program_id(0) * BLK + tl.arange(0, BLK)
    acc = tl.zeros((BLK,), dtype=tl.float32)
    for _ in range(REPS):
        acc += tl.load(x_ptr + i, mask=i < N, other=0.0)
    tl.store(x_ptr + i, acc, mask=i < 0)


class _HA:
    def __init__(self, t):
        self.__cuda_array_interface__ = {
            "data": (t.data_ptr(), False),
            "shape": tuple(t.shape),
            "typestr": "<f4",
            "version": 2,
            "strides": None,
        }


h = torch.zeros(64, dtype=torch.float32).pin_memory()
hn = h.numpy()
h64 = hn.view(np.int64)
d = torch.as_tensor(_HA(h), device=dev)
x = torch.randn(1 << 22, device=dev)
ns = time.perf_counter_ns
_k_stamp[(1,)](d, 0, 1.0)
_k_stamp[(1,)](d, 1, 1.0)
for r_ in (1, 20, 200, 2000):
    _k_busy[(1024,)](x, 1 << 22, REPS=r_, BLK=1024)
torch.cuda.synchronize()
for reps in (0, 1, 20, 200, 2000):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.graph(g):
        _k_stamp[(1,)](d, 0, 1.0)
        if reps:
            _k_busy[(1024,)](x, 1 << 22, REPS=reps, BLK=1024)
        _k_stamp[(1,)](d, 1, 1.0)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    rows = []
    for i in range(300):
        hn[:] = 0
        a = ns()
        g.replay()
        while hn[0] == 0:
            pass
        b = ns()
        while hn[4] == 0:
            pass
        c = ns()
        torch.cuda.current_stream().synchronize()
        e = ns()
        rows.append(
            ((b - a) / 1e3, (c - b) / 1e3, (h64[3] - h64[1]) / 1e3, (e - c) / 1e3)
        )
    m = np.median(np.array(rows), axis=0)
    print(
        f"busy reps {reps:5d}: host sees A at {m[0]:6.1f} us; B seen {m[1]:7.1f} us after A | GPU clock B-A {m[2]:7.1f} us | difference {m[1] - m[2]:6.1f} us | sync returns {m[3]:5.1f} us after B seen"
    )
os._exit(0)
