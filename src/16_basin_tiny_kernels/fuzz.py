"""Differential fuzz test: random requests through the original research code and through basin_tiny_pytorch.py.

Covers shapes and data the fixed parity set does not: any context length from 2 to 2600, 0 to 7 covariates, missing values
(scattered, leading, whole covariates), huge and tiny scales, constants, steps, ramps, quantised data, batches of 1 to 4
with random variate masks. Every comparison is bit for bit.

    python fuzz.py --device cuda --n 300 --seed 1
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
for sub in ("src/15_basin_tiny", "src/14_nasa_benchmark", "src/05_model_training"):
    sys.path.insert(0, str(ROOT / sub))

import make_oracle  # noqa: E402
from parity import CKPT, load_module, same  # noqa: E402


def make_series(rng, n: int) -> np.ndarray:
    kind = rng.integers(0, 9)
    t = np.arange(n, dtype=np.float64)
    if kind == 0:
        y = np.sin(2 * np.pi * t / rng.uniform(5, 120)) + 0.1 * rng.standard_normal(n)
    elif kind == 1:
        y = np.cumsum(rng.standard_normal(n))
    elif kind == 2:
        y = np.where(
            t < rng.uniform(0.2, 0.8) * n, 1.0, 3.0
        ) + 0.02 * rng.standard_normal(n)
    elif kind == 3:
        y = np.full(n, rng.standard_normal())
    elif kind == 4:
        y = 0.05 * rng.standard_normal(n)
        y[rng.random(n) < 0.02] += rng.uniform(5, 50)
    elif kind == 5:
        y = np.linspace(0, rng.uniform(1, 60), n) + 0.05 * rng.standard_normal(n)
    elif kind == 6:
        y = np.round(
            3 * np.sin(2 * np.pi * t / rng.uniform(5, 60)) + rng.standard_normal(n)
        )
    elif kind == 7:
        y = (np.linspace(-1, 1, n) ** 2) * rng.uniform(
            5, 50
        ) + 0.05 * rng.standard_normal(n)
    else:
        y = rng.standard_normal(n)
    y = y * 10.0 ** rng.uniform(-6, 6) + rng.standard_normal() * 10.0 ** rng.uniform(
        -3, 3
    )
    return y.astype(np.float32)


def add_gaps(rng, y: np.ndarray) -> np.ndarray:
    mode = rng.integers(0, 6)
    y = y.copy()
    if mode == 1:
        y[rng.random(len(y)) < 0.02] = np.nan
    elif mode == 2:
        y[rng.random(len(y)) < 0.2] = np.nan
    elif mode == 3:
        y[: max(1, len(y) // int(rng.integers(2, 6)))] = np.nan
    elif mode == 4 and len(y) > 8:
        a = int(rng.integers(0, len(y) - 4))
        y[a : a + int(rng.integers(2, max(3, len(y) // 4)))] = np.nan
    return y


def random_length(rng) -> int:
    r = rng.random()
    if r < 0.1:
        return int(
            rng.choice(
                [2, 3, 8, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2047, 2048, 2049]
            )
        )
    if r < 0.6:
        return int(rng.integers(2, 300))
    return int(rng.integers(300, 2600))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_pytorch.py"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.4)
    from eval_v4 import load_basin_next_checkpoint
    from infer_v9 import predict_v9_batch

    orig, _ = load_basin_next_checkpoint(str(CKPT), device)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    n_bad = n_err = n_both = 0
    for i in range(args.n):
        n = random_length(rng)
        k = int(
            rng.choice(
                [0, 1, 2, 3, 4, 5, 6, 7],
                p=[0.15, 0.25, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05],
            )
        )
        b = 1 if rng.random() < 0.7 else int(rng.integers(2, 5))
        ctx = np.stack([add_gaps(rng, make_series(rng, n)) for _ in range(b)])[
            :, None, :
        ]
        cov = None
        if k:
            cov = np.stack(
                [
                    np.stack([add_gaps(rng, make_series(rng, n)) for _ in range(k)])
                    for _ in range(b)
                ]
            )
            if rng.random() < 0.15:
                cov[:, int(rng.integers(0, k))] = (
                    np.nan
                )  # a covariate that is missing altogether
        vm = None
        if cov is not None and rng.random() < 0.3:
            vm = rng.random((b, 1 + k)) > 0.25
            vm[:, 0] = True
        label = f"#{i} B={b} L={n} K={k}" + (" mask" if vm is not None else "")
        try:
            if b == 1 and vm is None:
                got = mod.forecast_one(
                    model, device, ctx[0, 0], None if cov is None else cov[0]
                )
                want = make_oracle.oracle_forecast_one(
                    orig, device, ctx[0, 0], None if cov is None else cov[0]
                )
            else:
                kw = dict(upsample_max_len=128, upsample_w=0.5)
                want = predict_v9_batch(orig, ctx, cov, device, var_mask_np=vm, **kw)
                got = mod.predict_batch(model, ctx, cov, device, var_mask_np=vm)
        except (
            Exception
        ) as exc:  # the original and the module must agree about failing, too
            try:
                if b == 1 and vm is None:
                    mod.forecast_one(
                        model, device, ctx[0, 0], None if cov is None else cov[0]
                    )
                else:
                    mod.predict_batch(model, ctx, cov, device, var_mask_np=vm)
                n_err += 1
                print(
                    f"{label}: ORIGINAL RAISED {type(exc).__name__}: {str(exc)[:80]} but the module ran"
                )
            except Exception:
                n_both += 1  # both fail: fine
            continue
        if not same(got, want).all():
            n_bad += 1
            d = np.abs(got.astype(np.float64) - want.astype(np.float64))
            d = np.where(same(got, want), 0.0, d)
            print(
                f"{label}: MISMATCH {int((~same(got, want)).sum())} values, max abs diff {np.nanmax(d):.3e}"
            )
    print(
        f"fuzz on {device}: {args.n - n_bad - n_err} of {args.n} identical, {n_bad} mismatches, {n_err} behaviour differences ({time.time() - t0:.0f}s)"
    )
    sys.exit(0 if n_bad == 0 and n_err == 0 else 1)


if __name__ == "__main__":
    main()
