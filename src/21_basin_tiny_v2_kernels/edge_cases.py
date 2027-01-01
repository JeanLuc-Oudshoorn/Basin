"""Odd inputs: the module and the research code must behave alike (the same raw bits, or both reject the request).

Float64 and non-contiguous arrays, contexts of 1 and 2 steps, a context longer than the model's maximum, all-NaN contexts,
infinities, a NaN at the last step, a covariate with an infinity.

    python edge_cases.py --device cuda [--module basin_tiny_v2_pytorch.py]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import research  # noqa: E402
from parity import CKPT, compare, load_module  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="calls of the module per case (the Triton model replays a shape from its third call)",
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    orig = research.load_model(CKPT, device)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    rng = np.random.default_rng(5)

    def attempt(fn):
        try:
            return fn(), None
        except Exception as exc:  # the research code may reject a request
            return None, f"{type(exc).__name__}: {str(exc)[:70]}"

    def check(name, ctx, cov):
        want, e1 = attempt(lambda: research.forecast_one(orig, device, ctx, cov))
        for _ in range(args.repeat - 1):
            attempt(lambda: mod.forecast_one(model, device, ctx, cov))
        got, e2 = attempt(lambda: mod.forecast_one(model, device, ctx, cov))
        if e1 or e2:
            ok = bool(e1) and bool(e2)
            print(
                f"{name:34s} research code: {e1 or 'ok'} | module: {e2 or 'ok'} -> {'both reject' if ok else 'DIFFERENT'}"
            )
            return ok
        ok = bool(
            compare(np.asarray(got, np.float32), np.asarray(want, np.float32))[1].all()
        )
        print(f"{name:34s} {'identical' if ok else 'MISMATCH'}")
        return ok

    base = (np.sin(np.arange(300) / 7.0) + 0.1 * rng.standard_normal(300)).astype(
        np.float32
    )
    cov = rng.standard_normal((2, 300)).astype(np.float32)
    results = [check("normal", base, cov)]
    results.append(
        check("float64 input", base.astype(np.float64), cov.astype(np.float64))
    )
    results.append(
        check("Fortran-ordered context", np.asfortranarray(base[None])[0], cov)
    )
    strided = np.zeros((2, 600), np.float32)
    strided[:, ::2] = cov
    results.append(check("strided covariates", base, strided[:, ::2]))
    results.append(check("length 1", base[:1], None))
    results.append(check("length 2", base[:2], None))
    results.append(check("length 16", base[:16], cov[:, :16]))
    results.append(
        check("all NaN context", np.full(100, np.nan, np.float32), cov[:, :100])
    )
    results.append(
        check("all NaN context, no covariates", np.full(100, np.nan, np.float32), None)
    )
    x = base.copy()
    x[10] = np.inf
    results.append(check("infinity in the context", x, cov))
    x = base.copy()
    x[-1] = np.nan
    results.append(check("NaN at the last step", x, cov))
    bad_cov = np.where(np.arange(300) == 5, np.inf, cov).astype(np.float32)
    results.append(check("covariate with an infinity", base, bad_cov))
    results.append(
        check("length 5000 (over the maximum)", np.tile(base, 17)[:5000].copy(), None)
    )
    results.append(check("constant context", np.full(300, 4.5, np.float32), cov))
    results.append(check("zeros, no covariates", np.zeros(256, np.float32), None))
    print("ALL OK" if all(results) else "SOME DIFFER")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
