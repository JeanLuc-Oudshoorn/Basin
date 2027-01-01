"""Force extreme interleavings of the two streams of the graph versions and check that every forecast keeps the bits of plain PyTorch.

A GPU sleep is put into the generated source of a plan (eager runs and recorded graphs) at four places, for three lengths of time:

  A  on the branch stream, before the branch's first kernel                        (the branch starts late)
  B  on the main stream, right after the fork                                      (the main part starts late)
  C  on the branch stream, after the branch's last kernel, before the join record  (the branch ends late)
  D  on the main stream, before the main stream waits for the join                 (the main part ends late)

    python interleave_check.py

Prints `INTERLEAVE TEST PASS` when no forecast differs in any raw bit."""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import basin_tiny_v2_full as full  # noqa: E402
import basin_tiny_v2_graph as graph_mod  # noqa: E402
import basin_tiny_v2_pytorch as pt  # noqa: E402
import tape  # noqa: E402
from research import CKPT  # noqa: E402

# anchors in the generated source (tape.build writes them once per plan with a branch)
FORK = "    _fork.record()"
WAIT_SIDE = "        _S[0] = _side.cuda_stream"
JOIN_REC = "        _join.record()"
JOIN_WAIT = "    _cur().wait_event(_join)"
SHAPES = [(64, 0), (256, 3), (1000, 5), (2048, 1)]
CYCLES = (200_000, 2_500_000, 10_000_000)  # about 0.08 ms, 1 ms and 4 ms at 2.5 GHz


def mutate(src: str, where: str, cycles: int) -> str:
    """The generated source with a GPU sleep at place A, B, C or D."""
    sleep_main, sleep_side = f"    _sleep({cycles})", f"        _sleep({cycles})"
    for anchor in (FORK, WAIT_SIDE, JOIN_REC, JOIN_WAIT):
        assert src.count(anchor) == 1, (anchor, src.count(anchor))  # nosec B101 - a test of the generated source
    if where == "A":
        return src.replace(WAIT_SIDE, WAIT_SIDE + "\n" + sleep_side)
    if where == "B":
        return src.replace(FORK, FORK + "\n" + sleep_main)
    if where == "C":
        return src.replace(JOIN_REC, sleep_side + "\n" + JOIN_REC)
    if where == "D":
        return src.replace(JOIN_WAIT, sleep_main + "\n" + JOIN_WAIT)
    raise ValueError(where)


def main() -> None:
    torch.cuda.set_per_process_memory_fraction(0.5)
    dev = torch.device("cuda")
    plain = pt.load_model(CKPT, dev)
    rng = np.random.default_rng(11)
    cases = []
    for n, k in SHAPES:
        ctx = (np.linspace(0, 10, n) + 0.1 * rng.standard_normal(n)).astype(np.float32)
        ctx[rng.integers(0, n, 3)] = np.nan
        cov = rng.standard_normal((k, n)).astype(np.float32) if k else None
        cases.append((ctx, cov))
    wants = [pt.forecast_one(plain, dev, c, v) for c, v in cases]
    total = bad = 0
    for label, mod in (("full", full), ("graph", graph_mod)):
        model = mod.load_model(CKPT, dev)
        for (
            ctx,
            cov,
        ) in (
            cases
        ):  # the plans of every shape, unmodified: three calls compile and record
            for _ in range(3):
                mod.forecast_one(model, dev, ctx, cov)
        for ci, (ctx, cov) in enumerate(cases):
            plan = model._plan_of(model._key(ctx, cov))
            if not isinstance(plan, tape.Plan) or plan.branch is None:
                print(
                    f"{label} shape {SHAPES[ci]}: no branched plan ({type(plan).__name__}), skipped"
                )
                continue
            orig_raw, orig_src = plan.raw, plan.source
            for where in "ABCD":
                for cycles in CYCLES:
                    plan.ns["_sleep"] = torch.cuda._sleep
                    exec(
                        compile(
                            mutate(orig_src, where, cycles), "<tape-mutated>", "exec"
                        ),
                        plan.ns,
                    )  # nosec B102 - a test of the generated source
                    plan.raw = plan.ns["replay"]
                    model.clear_graphs()  # the graphs of the mutated plan are recorded again
                    for call in range(
                        5
                    ):  # call 1 runs the plan eagerly, then its graph is recorded; calls 2 to 5 replay it
                        got = mod.forecast_one(model, dev, ctx, cov)
                        total += 1
                        if (
                            got.view(np.uint32).tobytes()
                            != wants[ci].view(np.uint32).tobytes()
                        ):
                            bad += 1
                            print(
                                f"{label} shape {SHAPES[ci]} sleep {where} {cycles} call {call}: DIFFERENT BITS"
                            )
                    plan.raw = orig_raw
                    plan.ns["replay"] = orig_raw
            model.clear_graphs()
            print(
                f"{label} shape {SHAPES[ci]}: 12 mutations x 5 calls done, graph stats {model.graph_stats}",
                flush=True,
            )
    print(
        f"INTERLEAVE TEST {'PASS' if bad == 0 else 'FAIL'}: {total} forecasts, {bad} with different bits"
    )


if __name__ == "__main__":
    main()
