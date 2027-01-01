import ctypes
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

lib = ctypes.CDLL(sys.argv[1])
lib.pack_w.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.gemm.argtypes = [
    ctypes.c_void_p,
    ctypes.c_long,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_long,
] + [ctypes.c_int] * 4
NT = 6
torch.set_num_threads(NT)
torch.manual_seed(0)


def med(f, n):
    for _ in range(max(3, n // 10)):
        f()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)) * 1e6


for M, K, N in [
    (184, 384, 1984),
    (184, 384, 1152),
    (184, 384, 384),
    (184, 992, 384),
    (230, 384, 1984),
    (816, 384, 1152),
    (24, 384, 1152),
    (7, 384, 384),
    (13, 992, 384),
    (1000, 384, 1984),
]:
    x = torch.randn(M, K)
    w = torch.randn(N, K) * 0.05
    wp = torch.empty(N // 32, K, 32)
    lib.pack_w(w.data_ptr(), wp.data_ptr(), N, K)
    y = torch.empty(M, N)

    def run():
        return lib.gemm(x.data_ptr(), K, wp.data_ptr(), y.data_ptr(), N, M, N, K, NT)

    run()
    ref = F.linear(x, w)
    same = torch.equal(y.view(torch.int32), ref.view(torch.int32))
    frac = float((y.view(torch.int32) != ref.view(torch.int32)).float().mean() * 100)
    t_mkl = med(lambda: F.linear(x, w), 200)
    t_my = med(run, 200)
    fl = 2 * M * K * N
    print(
        f"M={M:5d} K={K:4d} N={N:4d} bits equal MKL: {same} ({frac:.3f}% differ)  MKL {t_mkl:7.0f} us ({fl / t_mkl / 1e3:5.0f} GF/s)  mine {t_my:7.0f} us ({fl / t_my / 1e3:5.0f} GF/s)  x{t_mkl / t_my:.2f}",
        flush=True,
    )
