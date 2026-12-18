"""Tests of the graph layer of `basin_tiny_full.py` (the kernels themselves are those of `basin_tiny_triton.py`, tested there).

    python full_unit.py [stress] [streams] [pool] [copyengine] [--module basin_tiny_full.py] [--rounds 6]

stress   a graph keeps reading and writing the buffers it was captured with, so nothing it addresses may be freed or reused: with a
         cache of 4 graphs, a cache of 3 plans, eager requests of other shapes between the replays, and the free GPU memory
         overwritten with NaN before every request, every replay must still give the bits of the eager Triton forecast
streams  eager requests that go through the pure code or the Triton kernels, between replays and after captures, must not be
         disturbed by the stream the graphs were captured on
pool     the graphs of a full cache are dropped together, and the graphs captured after that are not affected
copyengine  the path without zero copy (staging buffers on the device and transfers of the copy engine) gives the same bits
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import CKPT, load_module  # noqa: E402

DEVICE = torch.device("cuda")


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(
        np.array_equal(
            np.ascontiguousarray(a, dtype=np.float32).view(np.uint32),
            np.ascontiguousarray(b, dtype=np.float32).view(np.uint32),
        )
    )


def make_request(rng, length: int, k: int):
    t = np.arange(length, dtype=np.float32)
    ctx = (
        np.sin(t * 0.05 * (1 + rng.random())) * 3 + 0.3 * rng.standard_normal(length)
    ).astype(np.float32)
    if length > 20:
        ctx[rng.integers(0, length, size=max(1, length // 40))] = np.nan
    cov = (
        None
        if k == 0
        else (rng.standard_normal((k, length)) * 2 + 1).astype(np.float32)
    )
    return ctx, cov


def poison():
    """Overwrite most of the free GPU memory of the caching allocator with NaN (a buffer that was freed and is still read or
    written by a graph then shows up as a wrong forecast)."""
    reserved_free = max(
        0, int(torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
    )
    n = min(reserved_free, 1 << 30) // 4
    if n > 0:
        junk = torch.empty(n, dtype=torch.float32, device=DEVICE)
        junk.fill_(float("nan"))
        del junk


def test_stress(mod, model, n_rounds: int) -> bool:
    rng = np.random.default_rng(11)
    model.graph_cache = 4
    model._tplans.limit = 3
    hot = [(300, 3), (64, 0), (900, 1), (130, 2)]  # replayed over and over
    cold = [
        (2100, 4),
        (512, 5),
        (96, 3),
        (1500, 0),
        (257, 6),
        (40, 1),
        (777, 2),
        (2048, 3),
    ]  # run eagerly: they churn the caches
    bad = total = 0
    for rnd in range(n_rounds):
        for length, k in hot:
            ctx, cov = make_request(rng, length, k)
            poison()
            got = mod.forecast_one(model, DEVICE, ctx, cov)
            want = mod.tri.forecast_one(
                model, DEVICE, ctx, cov
            )  # the eager Triton request on the same model
            total += 1
            if not same_bits(got, want):
                bad += 1
                print(f"  MISMATCH round {rnd} hot L={length} K={k}")
        for length, k in cold:
            ctx, cov = make_request(rng, length, k)
            mod.tri.forecast_one(model, DEVICE, ctx, cov)
        poison()
    print(
        f"stress: {total - bad} of {total} replays/captures identical ({model.graph_stats}, failures {model.graph_failures})"
    )
    return bad == 0 and model.graph_stats["replays"] >= len(hot) * (n_rounds - 1)


def test_streams(mod, model, n_rounds: int) -> bool:
    """Requests that run the pure code (a single variate) or the Triton kernels eagerly, between graph requests."""
    rng = np.random.default_rng(5)
    bad = total = 0
    for rnd in range(n_rounds):
        for length, k in ((64, 0), (200, 2), (700, 3)):
            ctx, cov = make_request(rng, length, k)
            got = mod.forecast_one(model, DEVICE, ctx, cov)  # a graph
            # a batch of three single-variate requests (the pure forward with the Triton features stage)
            y = np.stack([make_request(rng, length, 0)[0] for _ in range(3)])[
                :, None, :
            ]
            qb = mod.predict_batch(model, y, None, DEVICE)
            qr = mod.tri.predict_batch(model, y, None, DEVICE)
            want = mod.tri.forecast_one(model, DEVICE, ctx, cov)
            total += 2
            if not same_bits(qb, qr):
                bad += 1
                print(f"  MISMATCH batch round {rnd} L={length}")
            if not same_bits(got, want):
                bad += 1
                print(f"  MISMATCH request round {rnd} L={length} K={k}")
    print(f"streams: {total - bad} of {total} identical")
    return bad == 0


def test_pool(mod, model) -> bool:
    """Capture, drop (cache of 2 graphs), capture again, and compare the forecasts of keys that were rebuilt."""
    rng = np.random.default_rng(3)
    model.graph_cache = 2
    reqs = [
        make_request(rng, n, k)
        for n, k in ((300, 3), (500, 2), (900, 4), (300, 3), (500, 2), (900, 4))
    ]
    ok = True
    for ctx, cov in reqs * 2:
        got = mod.forecast_one(model, DEVICE, ctx, cov)
        want = mod.tri.forecast_one(model, DEVICE, ctx, cov)
        ok &= same_bits(got, want)
    print(f"pool: {'identical' if ok else 'MISMATCH'} ({model.graph_stats})")
    return ok


def test_copy_engine(mod, model) -> bool:
    """Without zero copy (the history and the result move through staging buffers and transfers of the copy engine) the forecasts are the
    same: the path used on systems where a kernel cannot read host memory."""
    print(f"zero copy on this system: {model.zero_copy}")
    model.zero_copy = False
    rng = np.random.default_rng(9)
    bad = total = 0
    for length, k in (
        (64, 0),
        (100, 2),
        (256, 3),
        (700, 0),
        (130, 1),
        (2100, 4),
        (300, 5),
    ):
        ctx, cov = make_request(rng, length, k)
        for _ in range(2):  # the capture and a replay
            got = mod.forecast_one(model, DEVICE, ctx, cov)
            want = mod.tri.forecast_one(model, DEVICE, ctx, cov)
            total += 1
            if not same_bits(got, want):
                bad += 1
                print(f"  MISMATCH L={length} K={k}")
    print(
        f"copy engine: {total - bad} of {total} identical ({model.graph_stats}, failures {model.graph_failures})"
    )
    return bad == 0 and model.graph_stats["replays"] >= 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "tests", nargs="*", default=["stress", "streams", "pool", "copyengine"]
    )
    ap.add_argument("--module", default=str(HERE / "basin_tiny_full.py"))
    ap.add_argument("--rounds", type=int, default=6)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    mod = load_module(Path(args.module), "full_under_test")
    ok = True
    for name in args.tests:
        model = mod.load_model(CKPT, DEVICE)
        if name == "stress":
            ok &= test_stress(mod, model, args.rounds)
        elif name == "streams":
            ok &= test_streams(mod, model, args.rounds)
        elif name == "pool":
            ok &= test_pool(mod, model)
        elif name == "copyengine":
            ok &= test_copy_engine(mod, model)
        else:
            raise SystemExit(f"unknown test {name}")
        del model
        torch.cuda.empty_cache()
    print("FULL UNIT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
