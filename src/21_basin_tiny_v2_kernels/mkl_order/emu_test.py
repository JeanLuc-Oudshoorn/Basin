import ctypes
import sys

import numpy as np
import torch
import torch.nn.functional as F

lib = ctypes.CDLL(sys.argv[1])
lib.emu.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5
torch.manual_seed(0)


def emu(x, w, kc, mode):
    M, K = x.shape
    N = w.shape[0]
    y = np.empty((M, N), np.float32)
    lib.emu(
        x.numpy().ctypes.data, w.numpy().ctypes.data, y.ctypes.data, M, N, K, kc, mode
    )
    return y


for M, K, N in [
    (64, 384, 96),
    (230, 384, 128),
    (24, 992, 64),
    (61, 1152, 80),
    (7, 384, 33),
    (230, 992, 384),
    (1000, 384, 40),
    (3, 16, 384),
]:
    x = torch.randn(M, K) * 3
    w = torch.randn(N, K) * 0.05
    ref = F.linear(x, w).numpy().view(np.uint32)
    res = {}
    for mode in (0, 1):
        res[mode] = float((emu(x, w, 192, mode).view(np.uint32) != ref).mean() * 100)
    print(
        f"M={M:5d} K={K:5d} N={N:4d}: differing elements  fma-chain {res[0]:.4f}%   mul+add chain {res[1]:.4f}%",
        flush=True,
    )
