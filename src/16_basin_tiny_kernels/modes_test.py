"""Test of the exactness rule of Basin-Tiny: a forecast has the very bits of plain PyTorch on this GPU, whichever way it ran.

    python modes_test.py [--release DIR]

The kernels were written on an RTX 5070 and give plain PyTorch's bits there, so a GPU on which they do not is imitated:

* `force_pure` ("all", "some") makes request shapes run the pure PyTorch forward, as the shape check does after a mismatch: the
  forecasts must still be plain PyTorch's bits, the graphs of those shapes are recorded from plain PyTorch calls, and a replay
  repeats the first run;
* one flipped last bit in the output of the Triton forward must be found by the shape check (`BasinTinyTriton._mode`): the
  shape then runs plain PyTorch, not the kernels, and the forecast has plain PyTorch's bits;
* the start-up check (`basin_tiny.self_check`) fails for an implementation whose forecast differs in one bit from plain
  PyTorch's, and for one that does not repeat itself.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import basin_tiny  # noqa: E402
import basin_tiny_pytorch as pt  # noqa: E402

RELEASE = HERE.parents[1] / "results/basin_tiny_release/basin-tiny"
REQUESTS = (
    (64, 0),
    (96, 2),
    (128, 3),
    (300, 0),
    (513, 3),
    (1100, 1),
    (2048, 5),
    (256, 4),
)


def requests():
    for i, (n, k) in enumerate(REQUESTS):
        yield basin_tiny._check_request(n, k, gaps=bool(i % 2), seed=4242 + i)


def flip_one_bit(a: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(a, np.float32).copy()
    out.view(np.uint32).reshape(-1)[0] ^= 1
    return out


def run_requests(released, ref, device, passes=3) -> int:
    """Number of requests (of `REQUESTS`) whose forecasts, in every pass, are not the bits of plain PyTorch."""
    bad = 0
    for ctx, cov in requests():
        want = pt.forecast_one(
            ref, device, ctx.copy(), None if cov is None else cov.copy()
        )
        for _ in range(passes):
            got = released.forecast(ctx.copy(), None if cov is None else cov.copy())
            if not basin_tiny._same_bits(got, want):
                bad += 1
                break
    return bad


def reset(inner):
    inner._modes.clear()
    inner.mode_counts.clear()
    inner.rejected.clear()
    inner.rejected_shapes.clear()
    inner.clear_graphs()
    for k in inner.graph_stats:
        inner.graph_stats[k] = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=str(RELEASE))
    args = ap.parse_args()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.4)
    released = basin_tiny.load_model(args.release, device)
    assert released.backend == "full", released.backend  # nosec B101
    cfg, state = basin_tiny.read_weights(args.release)
    ref = basin_tiny._build("pytorch", basin_tiny.make_config(cfg), state, device)[0]
    inner = released.model
    failed = []

    def expect(name, ok, detail=""):
        print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}", flush=True)
        if not ok:
            failed.append(name)

    # 1. as shipped: the kernels, on the GPU they were written on
    reset(inner)
    bad = run_requests(released, ref, device)
    expect(
        "kernels as shipped: plain PyTorch's bits",
        bad == 0,
        f"({bad} requests differ) modes {released.shape_modes}",
    )

    # 2. every shape, and a third of the shapes, run plain PyTorch
    for mode in ("all", "some"):
        inner.force_pure = mode
        reset(inner)
        bad = run_requests(released, ref, device)
        stats = dict(inner.graph_stats)
        expect(
            f"force_pure={mode}: plain PyTorch's bits",
            bad == 0,
            f"({bad} requests differ) modes {released.shape_modes}",
        )
        expect(
            f"force_pure={mode}: graphs of plain PyTorch recorded and replayed",
            stats["plain_captures"] > 0
            and stats["replays"] > 0
            and stats["fallbacks"] == 0,
            str(stats),
        )
        modes = released.shape_modes
        expect(
            f"force_pure={mode}: plain PyTorch ran",
            modes.get("pure", 0) > 0,
            str(modes),
        )
        if mode == "all":
            expect(
                "force_pure=all: no kernels",
                modes.get("kernels", 0) == 0 and modes.get("hybrid", 0) == 0,
                str(modes),
            )
    inner.force_pure = None

    # 3. a kernel forward that is off by one last bit is found by the shape check, and its shape runs plain PyTorch
    original = inner._forward_fast

    def off_by_one_bit(context, var_mask_np):
        out = original(context, var_mask_np).contiguous().clone()
        ints = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[out.dtype]
        out.view(-1).view(ints)[0] ^= 1
        return out

    inner._forward_fast = off_by_one_bit
    try:
        reset(inner)
        bad = run_requests(released, ref, device)
        modes = released.shape_modes
        expect(
            "one wrong bit in the kernels: plain PyTorch's bits",
            bad == 0,
            f"({bad} requests differ) modes {modes}",
        )
        expect(
            "one wrong bit in the kernels: found by the shape check",
            inner.rejected.get("kernels", 0) > 0 and modes.get("kernels", 0) == 0,
            f"rejected {inner.rejected}",
        )
    finally:
        inner._forward_fast = original
    reset(inner)

    # 4. the start-up check rejects a forecast that is one bit off, and one that does not repeat itself
    def check_with(forecast):
        return basin_tiny.self_check(
            forecast, released.model, pt.forecast_one, ref, device
        )

    exact = lambda model, dev, ctx, cov: released._forecast(model, dev, ctx, cov)  # noqa: E731
    expect("start-up check passes for the real forecasts", check_with(exact)["passed"])
    expect(
        "start-up check fails for a forecast one bit off",
        not check_with(lambda m, d, c, v: flip_one_bit(exact(m, d, c, v)))["passed"],
    )
    calls = [0]

    def drifting(m, d, c, v):
        calls[0] += 1
        out = exact(m, d, c, v)
        return flip_one_bit(out) if calls[0] % 2 == 0 else out

    expect(
        "start-up check fails for a forecast that does not repeat itself",
        not check_with(drifting)["passed"],
    )
    print("\nALL PASSED" if not failed else f"\nFAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
