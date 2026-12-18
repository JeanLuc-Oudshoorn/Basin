"""Tile, warp and stage choices of the layer kernels of `basin_tiny_triton.py`, measured on this GPU.

A matrix kernel adds up its products in one chain over K whatever its tile shape is, so every configuration returns the bits
of every other (checked here for each one); only the time differs. For each row count m of the layer matrices (batch x
variates x tokens) the configuration with the shortest GPU time (profiler kernel durations, median of 30 launches) is printed
as the table `_TILES` of the module.

    python tune_tiles.py [--rows 32 64 96 ...] [--kernels gate down up qkvg_time qkvg_group]
"""

import argparse
import itertools
import statistics
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import load_module  # noqa: E402

ROWS = [16, 24, 32, 48, 64, 96, 128, 160, 224, 288, 384, 544, 800, 1024]


def gpu_time(fn, name_part: str, reps: int = 30) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    d = [
        e.time_range.end - e.time_range.start
        for e in prof.events()
        if e.device_type.name == "CUDA" and name_part in e.name
    ]
    return statistics.median(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=ROWS)
    ap.add_argument(
        "--kernels",
        nargs="+",
        default=["gate_norm", "down", "up", "qkvg_time", "qkvg_group"],
    )
    ap.add_argument("--module", default=str(HERE / "basin_tiny_triton.py"))
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    dev = torch.device("cuda")
    T = load_module(Path(args.module), "tri_tune")
    T._STREAM[0] = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev)
    g.manual_seed(2)

    def r(*shape):
        return (torch.randn(*shape, generator=g, device=dev) * 0.5).to(torch.bfloat16)

    table = {k: {} for k in args.kernels}
    bad = 0
    for m in args.rows:
        sk = T._splitk_rows(m)
        for kname in args.kernels:
            if kname == "gate_norm":
                att, qg, w = r(m, 384), r(m, 1536), r(384, 384)
                xr = torch.randn(m, 384, device=dev)
                nw = torch.rand(384, device=dev) + 0.5
                xo = torch.empty(m, 384, device=dev)
                out0 = torch.zeros(m, 384, dtype=torch.bfloat16, device=dev)

                def run(bm, bn, bk, wp, st, out):
                    T._kernel(T._k_gate_norm, wp, st, YG=False, HG=False, BM=bm, BK=bk)(
                        (T._cdiv(m, bm),), att, qg, w, xr, nw, xo, out, m, 1, 1, 1e-6
                    )

                space = itertools.product(
                    (16, 32), (384,), (16, 32), (2, 4, 8), (2, 3, 4, 5)
                )
                name = "_k_gate_norm"
            elif kname == "down":
                a, w3 = r(m, 992), r(384, 992)
                out0 = torch.empty(m, 384, dtype=torch.bfloat16, device=dev)

                def run(bm, bn, bk, wp, st, out):
                    T._kernel(T._k_down, wp, st, SPLITK=sk, BM=bm, BN=bn, BK=bk)(
                        (T._cdiv(m, bm), 384 // bn), a, w3, out, m
                    )

                # K = 992 = 31 x 32: a K tile of 64 would read past the end of a row
                space = itertools.product(
                    (16, 32, 64), (32, 64, 128), (16, 32), (2, 4), (2, 3, 4)
                )
                name = "_k_down"
            elif kname == "up":
                hf, w12 = r(m, 384), r(1984, 384)
                out0 = torch.empty(m, 992, dtype=torch.bfloat16, device=dev)

                def run(bm, bn, bk, wp, st, out):
                    T._kernel(T._k_up_swiglu, wp, st, BM=bm, BN=bn, BK=bk)(
                        (T._cdiv(m, bm), 992 // bn), hf, w12, out, m
                    )

                space = itertools.product(
                    (16, 32, 64), (16, 32), (32, 64), (2, 4), (2, 3, 4)
                )
                name = "_k_up_swiglu"
            elif kname in ("qkvg_time", "qkvg_group"):
                h, w = r(m, 384), r(1536, 384)
                s_len = max(2, m // 4)
                cos = torch.randn(s_len, 32, device=dev)
                ls = torch.ones(m, device=dev)
                qkw = torch.ones(2, 64, device=dev)
                alpha = torch.full((6,), 0.5, device=dev)
                vfirst = r(m, 384)
                qkv = torch.zeros(
                    3, m, 384, dtype=torch.bfloat16, device=dev
                )  # the v plane is written elsewhere
                vout = torch.empty(m, 384, dtype=torch.bfloat16, device=dev)
                gbuf = torch.empty(m, 1536, dtype=torch.bfloat16, device=dev)
                ph = torch.randn(m * 6 * 64 + 4096, device=dev)
                qk = torch.empty(2, m, 384, dtype=torch.bfloat16, device=dev)
                out0 = qkv

                def run(bm, bn, bk, wp, st, out):
                    if kname == "qkvg_time":
                        T._kernel(T._k_qkvg_time, wp, st, LAYER0=False, BM=bm, BK=bk)(
                            (T._cdiv(m, bm), 24), h, w, cos, cos, ls, qkw, alpha, alpha,
                            vfirst, out, vout, gbuf, m, s_len, 1e-6,
                        )  # fmt: skip
                    else:
                        T._kernel(T._k_qkvg_group, wp, st, BM=bm, BK=bk)(
                            (T._cdiv(m, bm), 24), h, w, ph, qkw, out, gbuf, m, 3, 1e-6
                        )

                space = itertools.product(
                    (16, 32, 64), (64,), (32, 64), (2, 4), (2, 3, 4)
                )
                name = "_k_qkvg_time" if kname == "qkvg_time" else "_k_qkvg_group"
                if kname == "qkvg_group":
                    out0 = qk
            else:
                raise SystemExit(f"unknown kernel {kname}")
            bm0, wp0 = T._tiles(m)
            ref = {
                "gate_norm": (16, 384, 32, 4, 3),
                "down": (bm0, 64, 32, wp0, 3),
                "up": (bm0, 32, 64, wp0, 3),
                "qkvg_time": (bm0, 64, 64, wp0, 3),
                "qkvg_group": (bm0, 64, 64, wp0, 3),
            }[kname]
            res = out0.clone()
            run(*ref, res)
            base = gpu_time(lambda: run(*ref, res), name)
            best = (base, ref)
            for cfg in space:
                bm, bn, bk, wp, st = cfg
                out = torch.zeros_like(out0)
                try:
                    run(bm, bn, bk, wp, st, out)
                except Exception as err:  # a configuration the compiler or the GPU refuses (shared memory)
                    print(f"  skipped {kname} m={m} {cfg}: {type(err).__name__}")
                    continue
                if not torch.equal(out.view(torch.int16), res.view(torch.int16)):
                    bad += 1
                    print(f"  MISMATCH {kname} m={m} {cfg}")
                    continue
                t = gpu_time(lambda: run(bm, bn, bk, wp, st, out), name)
                if t < best[0]:
                    best = (t, cfg)
            table[kname][m] = best[1]
            print(
                f"m={m:5d} {kname:11s} default {base:6.2f} us -> {best[0]:6.2f} us  (BM, BN, BK, warps, stages) = {best[1]}",
                flush=True,
            )
    print(f"configurations that gave other bits: {bad}")
    print("_TILES = {")
    for k, v in table.items():
        print(f"    {k!r}: {v!r},")
    print("}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
