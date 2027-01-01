"""Shadow tests of the Triton model against the pure PyTorch model, call by call, on real forecasts.

Every method of `BasinTinyV2Triton` that replaces a method of `BasinTinyV2` is run next to it, on the very same inputs inside a
real forecast; the raw bits of the two results are compared (+0.0 and -0.0 differ, NaN equals NaN) and the forecast goes on with
the result of the pure method, so that one error cannot hide behind another.

    python triton_unit.py [--set parity] [--n 120] [--methods _time_attention _ffn ...]
"""

import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import requests_set  # noqa: E402
from parity import CKPT, load_module  # noqa: E402

METHODS = ["_time_attention", "_group_attention", "_ffn"]


def bits_equal(a, b) -> bool:
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(bits_equal(x, y) for x, y in zip(a, b))
    if not isinstance(a, torch.Tensor):
        return a == b
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.contiguous(), b.contiguous()
    if a.dtype == torch.bool:
        return bool((a == b).all())
    view = torch.int64 if a.dtype == torch.float64 else torch.int32
    return bool((a.view(view) == b.view(view)).all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_triton.py"))
    ap.add_argument("--set", default="parity")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument(
        "--stride",
        type=int,
        default=0,
        help="every k-th request instead of the first n",
    )
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.6)
    dev = torch.device("cuda")
    mod = load_module(Path(args.module), "m215_tri_unit")
    pt = mod.pt
    model = mod.load_model(CKPT, dev)
    reqs = requests_set.load(args.set)
    if args.stride:
        reqs = reqs[:: args.stride]
    reqs = reqs[: args.n]
    stats = {m: [0, 0] for m in args.methods}  # calls, mismatches
    for name in args.methods:
        new = getattr(model, name)
        ref = getattr(pt.BasinTinyV2, name)

        def shadow(*a, _name=name, _new=new, _ref=ref, **k):
            want = _ref(model, *a, **k)
            got = _new(*a, **k)
            stats[_name][0] += 1
            if not bits_equal(want, got):
                stats[_name][1] += 1
            return want

        setattr(model, name, shadow)
    t0 = time.time()
    for _, ctx, cov in reqs:
        mod.forecast_one(model, dev, ctx, cov)
    for name, (calls, bad) in stats.items():
        print(
            f"{name:20s} {calls - bad:6d} of {calls:6d} calls identical in every raw bit"
            + (f"   ({bad} DIFFER)" if bad else "")
        )
    print(f"{len(reqs)} forecasts, {time.time() - t0:.0f} s")
    if any(bad for _, bad in stats.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
