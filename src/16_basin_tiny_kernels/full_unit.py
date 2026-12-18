"""Tests of the graph layer of `basin_tiny_full.py` (the kernels themselves are those of `basin_tiny_triton.py`, tested there).

    python full_unit.py [stress] [streams] [pool] [copyengine] [features] [guard] [--module basin_tiny_full.py] [--rounds 6]

stress   a graph keeps reading and writing the buffers it was captured with, so nothing it addresses may be freed or reused: with a
         cache of 4 graphs, a cache of 3 plans, eager requests of other shapes between the replays, and the free GPU memory
         overwritten with NaN before every request, every replay must still give the bits of the eager Triton forecast
streams  eager requests that go through the pure code or the Triton kernels, between replays and after captures, must not be
         disturbed by the stream the graphs were captured on
pool     the graphs of a full cache are dropped together, and the graphs captured after that are not affected
copyengine  the path without zero copy (staging buffers on the device and transfers of the copy engine) gives the same bits
features the features stage with its second kernel spread over several programs per row gives the bits of the Triton module's
         features for random contexts (gaps, all-missing rows, lengths off the patch grid, over the maximum)
guard    the guard split in two (its bounds formed from the history while the GPU runs the request, the clamp after) gives the bits of
         `basin_tiny_pytorch.guard_np` for random and extreme histories and quantiles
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


def test_features(mod, model) -> bool:
    """`features_forward_full` against `basin_tiny_triton.features_forward`: every tensor of the result, bit for bit."""
    rng = np.random.default_rng(21)
    bad = total = 0
    for b, v, length in (
        (2, 2, 64),
        (2, 4, 256),
        (2, 3, 33),
        (1, 5, 100),
        (2, 6, 1024),
        (2, 2, 2048),
        (2, 3, 2500),
        (2, 7, 31),
        (1, 2, 2),
        (2, 4, 300),
        (3, 2, 512),
    ):
        for gaps in (0.0, 0.2, 0.9):
            ctx = (
                rng.standard_normal((b, v, length)) * 10 ** rng.uniform(-3, 4)
                + rng.uniform(-50, 50)
            ).astype(np.float32)
            ctx[rng.random(ctx.shape) < gaps] = np.nan
            if gaps > 0.5:
                ctx[0, 0, :] = np.nan  # a row without any observed value
            t = torch.from_numpy(ctx).to(DEVICE)
            with torch.inference_mode():
                got = mod.features_forward_full(model, t)
                want = mod.tri.features_forward(model, t)
            torch.cuda.synchronize()
            total += 1
            for key, w in want.items():
                g = got[key]
                if isinstance(w, torch.Tensor):
                    same = (
                        g.shape == w.shape
                        and g.dtype == w.dtype
                        and torch.equal(
                            g.contiguous().view(torch.uint8),
                            w.contiguous().view(torch.uint8),
                        )
                    )
                else:
                    same = g == w
                if not same:
                    bad += 1
                    print(f"  MISMATCH {key} for b={b} v={v} L={length} gaps={gaps}")
                    break
    print(f"features: {total - bad} of {total} identical")
    return bad == 0


def test_guard(mod) -> bool:
    """`_guard_apply(q, *_guard_bounds(ctx))` against `guard_np(q, ctx)`: the same bits for random and extreme histories and quantiles, for
    a C-ordered and for the transposed view of a (112, 9) array the one-call and the three-call results are clamped from."""
    rng = np.random.default_rng(13)
    bad = 0
    n_cases = 4000
    for case in range(n_cases):
        n = int(rng.integers(2, 3000))
        scale = np.float32(10.0 ** rng.uniform(-6, 6))
        ctx = (
            rng.standard_normal(n) * scale
            + np.float32(rng.choice([0.0, 1.0, -7.0]) * scale)
        ).astype(np.float32)
        kind = case % 12
        if kind == 1:
            ctx[:] = np.float32(rng.standard_normal())  # constant
        elif kind == 2:
            ctx[rng.random(n) < 0.5] = np.nan
        elif kind == 3:
            ctx[:] = np.nan
        elif kind == 4:
            ctx[rng.random(n) < 0.1] = np.inf
            ctx[rng.random(n) < 0.1] = -np.inf
        elif kind == 5:
            ctx = np.abs(ctx)  # nothing below zero
        elif kind == 6:
            ctx = -np.abs(ctx)  # nothing above zero
        elif kind == 7:
            ctx = (np.float32(3e38) * rng.choice([-1.0, 1.0], n)).astype(
                np.float32
            )  # the spread overflows
        elif kind == 8:
            ctx[:] = np.inf
        elif kind == 9:
            ctx[:] = 0.0
        elif kind == 10:
            ctx = ctx.astype(np.float64)  # a float64 history, as the callers may pass
        q = (rng.standard_normal((9, 112)) * 10.0 ** rng.uniform(-3, 8)).astype(
            np.float32
        )
        if case % 5 == 0:
            q[rng.random(q.shape) < 0.1] = np.nan
            q[rng.random(q.shape) < 0.05] = np.inf
            q[rng.random(q.shape) < 0.05] = -np.inf
        want = mod.pt.guard_np(q, ctx)
        got = mod._guard_apply(q, *mod._guard_bounds(ctx))
        # the three-call result is the transposed view of a (112, 9) array
        q_t = np.ascontiguousarray(q.T)
        got_t = mod._guard_apply(q_t.T, *mod._guard_bounds(ctx))
        if not (
            same_bits(got, want)
            and same_bits(got_t, want)
            and got.shape == want.shape == (9, 112)
        ):
            bad += 1
            if bad <= 5:
                print(f"  MISMATCH case {case} (kind {kind}, n {n})")
    print(f"guard: {n_cases - bad} of {n_cases} identical")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "tests",
        nargs="*",
        default=["guard", "features", "stress", "streams", "pool", "copyengine"],
    )
    ap.add_argument("--module", default=str(HERE / "basin_tiny_full.py"))
    ap.add_argument("--rounds", type=int, default=6)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    mod = load_module(Path(args.module), "full_under_test")
    ok = True
    for name in args.tests:
        if name == "guard":
            ok &= test_guard(mod)
            continue
        model = mod.load_model(CKPT, DEVICE)
        if name == "stress":
            ok &= test_stress(mod, model, args.rounds)
        elif name == "streams":
            ok &= test_streams(mod, model, args.rounds)
        elif name == "pool":
            ok &= test_pool(mod, model)
        elif name == "copyengine":
            ok &= test_copy_engine(mod, model)
        elif name == "features":
            ok &= test_features(mod, model)
        else:
            raise SystemExit(f"unknown test {name}")
        del model
        torch.cuda.empty_cache()
    print("FULL UNIT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
