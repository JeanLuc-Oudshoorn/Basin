"""The failure path of `_compile`: the first plan of every shape (fused, with the second-stream branch) runs, so that its branch work is
enqueued, and then raises. The fallback plan must be built and give the bits of plain PyTorch, the model must keep working (graphs
included), and the generated kernels must point at the caller's stream again.

    python fail_path_check.py

Prints `FAIL-PATH TEST PASS` when all of that holds."""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import basin_tiny_v2_full as full  # noqa: E402
import basin_tiny_v2_pytorch as pt  # noqa: E402
import fuse_group  # noqa: E402
import tape  # noqa: E402
from research import CKPT  # noqa: E402

SHAPES = [(256, 3), (700, 0), (130, 2)]


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.5)
    dev = torch.device("cuda")
    plain = pt.load_model(CKPT, dev)
    model = full.load_model(CKPT, dev)
    rng = np.random.default_rng(5)
    cases = []
    for n, k in SHAPES:
        ctx = (np.linspace(0, 10, n) + 0.1 * rng.standard_normal(n)).astype(np.float32)
        cov = rng.standard_normal((k, n)).astype(np.float32) if k else None
        cases.append((ctx, cov))

    real_build = tape.build
    state = {"n": 0, "branched": []}

    def flaky_build(*args, **kwargs):
        plan = real_build(*args, **kwargs)
        state["n"] += 1
        if (
            state["n"] % 2 == 1
        ):  # the first attempt of every shape (fused, with the branch) fails after its work is enqueued
            real_raw = plan.raw
            state["branched"].append(plan.branch is not None)

            def boom(*inputs):
                real_raw(*inputs)
                raise RuntimeError("injected")

            plan.raw = boom
        return plan

    tape.build = flaky_build
    bad = 0
    try:
        for ci, (ctx, cov) in enumerate(cases):
            want = pt.forecast_one(plain, dev, ctx, cov)
            for call in range(6):
                got = full.forecast_one(model, dev, ctx, cov)
                if got.view(np.uint32).tobytes() != want.view(np.uint32).tobytes():
                    bad += 1
                    print(f"case {ci} call {call}: DIFFERENT BITS")
    finally:
        tape.build = real_build
    current = torch.cuda.current_stream().cuda_stream
    print("injected failures:", len(model.compile_errors), model.compile_errors[:2])
    print("plans that were branched when they failed:", state["branched"])
    print("compile_log:", model.compile_log)
    print("graph stats:", model.graph_stats, "graph_failures:", model.graph_failures)
    print("STREAM[0] is the caller's stream:", fuse_group.STREAM[0] == current)
    ok = (
        bad == 0
        and len(model.compile_errors) == len(cases)
        and all(x == "replay" for x in model.compile_log)
        and fuse_group.STREAM[0] == current
        and all(state["branched"])
    )
    print(
        "FAIL-PATH TEST", "PASS" if ok else "FAIL", f"({bad} calls with different bits)"
    )


if __name__ == "__main__":
    main()
