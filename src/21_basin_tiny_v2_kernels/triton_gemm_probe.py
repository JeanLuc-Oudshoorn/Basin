"""Does a Triton `tl.dot(..., input_precision="ieee")` product (a sequential chain of fused multiply-adds) give the bits of cuBLAS's
float32 `F.linear` for the shapes of Basin-Tiny, and how fast is it? (A measurement for the Triton stage, not part of the module.)

    python triton_gemm_probe.py
"""

import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

torch.cuda.set_per_process_memory_fraction(0.4)
dev = torch.device("cuda")


@triton.jit
def gemm_kernel(
    a_ptr, w_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(
            a_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_n[None, :] * K + offs_k[:, None],
            mask=(offs_n[None, :] < N) & (offs_k[:, None] < K),
            other=0.0,
        )
        acc = tl.dot(a, w, acc, input_precision="ieee")
    tl.store(
        c_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def tgemm(a, w, BM, BN, BK, warps):
    M, K = a.shape
    N = w.shape[0]
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    gemm_kernel[grid](
        a, w, c, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=warps, enable_fp_fusion=False
    )
    return c


def gpu_time(fn, n=50, reps=5):
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / n)
    return best * 1000  # us


torch.manual_seed(0)
shapes = {
    "qkv 2688<-896": (2688, 896),
    "gate/out 896<-896": (896, 896),
    "w12 5120<-896": (5120, 896),
    "w3 896<-2560": (896, 2560),
}
configs = [
    (32, 32, 32, 4),
    (64, 32, 32, 4),
    (64, 64, 32, 4),
    (32, 64, 32, 4),
    (16, 64, 32, 4),
    (32, 32, 16, 4),
    (64, 64, 16, 8),
]
Ms = [184, 368, 736, 1620]
for name, (N, K) in shapes.items():
    W = (torch.randn(N, K, device=dev) * 0.05).float()
    for M in Ms:
        a = torch.randn(M, K, device=dev)
        ref = F.linear(a, W)
        t_ref = gpu_time(lambda: F.linear(a, W))
        out = [f"{name:18s} M={M:5d} cublas {t_ref:6.1f} us |"]
        for cfg in configs:
            BM, BN, BK, wp = cfg
            try:
                got = tgemm(a, W, BM, BN, BK, wp)
            except Exception as exc:
                out.append(f" {cfg}: fail {type(exc).__name__}")
                continue
            same = bool((got.view(torch.int32) == ref.view(torch.int32)).all())
            t = gpu_time(lambda: tgemm(a, W, BM, BN, BK, wp))
            out.append(f" {BM}x{BN}x{BK}/{wp}w {t:6.1f}us {'=' if same else 'X'}")
        print("".join(out))
        sys.stdout.flush()
