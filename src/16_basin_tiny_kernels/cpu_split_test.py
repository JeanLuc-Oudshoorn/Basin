"""Unit test of cpu_split.py: the split products are `F.linear`'s bits for every kind of call, and the safety paths work.

python cpu_split_test.py [--shapes 400]        (CPU only; needs at least 2 threads)
"""

import argparse
import sys
import threading
import types
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cpu_split  # noqa: E402


def bits_equal(a, b) -> bool:
    return a.shape == b.shape and bool(
        torch.equal(a.view(torch.int32), b.view(torch.int32))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", type=int, default=400)
    args = ap.parse_args()
    torch.set_num_threads(max(2, torch.get_num_threads()))
    rng = np.random.default_rng(7)
    fake = types.SimpleNamespace(F=F)
    split = cpu_split.install(
        fake, min_flops=2e6
    )  # a low threshold so that small products take the split path too
    failures = []

    def check(name, ok):
        if not ok:
            failures.append(name)

    check(
        "install: a copy of F whose other functions are F's, installed once",
        fake.F is not F and fake.F.silu is F.silu and cpu_split.install(fake) is split,
    )

    # 1. random products of every kind, each shape three times (verify, split, split), NaN / inf in some inputs
    with torch.inference_mode():
        for i in range(args.shapes):
            m = int(rng.integers(1, 700))
            k = int(rng.choice([1, 5, 64, 384, 992, 1024]))
            n = int(rng.choice([8, 100, 384, 992, 1984, 5120]))
            lead = [
                (m,),
                (int(rng.integers(1, 5)), m),
                (2, int(rng.integers(1, 4)), m),
            ][int(rng.integers(0, 3))]
            x = torch.randn(*lead, k) * float(10.0 ** int(rng.integers(-3, 4)))
            if i % 17 == 0:
                x.view(-1)[int(rng.integers(0, x.numel()))] = float("nan")
            if i % 23 == 0:
                x.view(-1)[int(rng.integers(0, x.numel()))] = float("inf")
            w = torch.randn(n, k) * 0.05
            b = torch.randn(n) if i % 2 else None
            want = F.linear(x, w, b)
            with split.active():
                for rep in range(3):
                    got = fake.F.linear(x, w, b)
                    check(
                        f"random {i} rep {rep} {tuple(x.shape)}x{(n, k)} bias={b is not None}",
                        bits_equal(got, want),
                    )
    stats = dict(split.counts)
    print("random products:", stats, "failures so far:", len(failures))
    check("some products were split", stats["split"] > 20)

    # 2. outside `active()` and for unsupported inputs the plain function runs
    x = torch.randn(512, 384)
    w = torch.randn(1984, 384)
    with torch.inference_mode():
        before = dict(split.counts)
        check(
            "outside active: plain",
            bits_equal(fake.F.linear(x, w), F.linear(x, w)) and split.counts == before,
        )
        with split.active():
            xt = torch.randn(384, 512).t()  # a non-contiguous view
            check(
                "non-contiguous input",
                bits_equal(fake.F.linear(xt, w), F.linear(xt, w)),
            )
            check(
                "float64",
                bits_equal(
                    fake.F.linear(x.double(), w.double()).float(),
                    F.linear(x.double(), w.double()).float(),
                ),
            )
    check(
        "not in inference mode: plain", bits_equal(fake.F.linear(x, w), F.linear(x, w))
    )

    # 3. two threads at once: both exact, the one that finds the helper busy runs whole
    out = {}

    def worker(tag):
        with torch.inference_mode(), split.active():
            out[tag] = [
                bits_equal(fake.F.linear(x, w), F.linear(x, w)) for _ in range(20)
            ]

    ts = [threading.Thread(target=worker, args=(t,)) for t in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    check("concurrent callers", all(all(v) for v in out.values()))

    # 4. calibration
    gain, same = split.calibrate((256, 384, 1984), reps=3)
    print(
        f"calibration (256, 384, 1984): split is {gain:.2f}x the whole product, same bits {same}"
    )
    check("calibration bits", same)

    # 5. a helper that fails: the forecast still gets the right answer, and the split is given up
    broken = types.SimpleNamespace(F=F)
    sp2 = cpu_split.install(broken, min_flops=2e6)
    real_part = cpu_split._part
    cpu_split._part = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        with torch.inference_mode(), sp2.active():
            got = broken.F.linear(x, w)
    finally:
        cpu_split._part = real_part
    check("failing helper: right answer", bits_equal(got, F.linear(x, w)))
    check("failing helper: given up", sp2.failure is not None and "boom" in sp2.failure)
    with torch.inference_mode(), sp2.active():
        check(
            "after giving up: plain", bits_equal(broken.F.linear(x, w), F.linear(x, w))
        )

    print("FAILED:" if failures else "ALL PASSED", failures[:10] if failures else "")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
