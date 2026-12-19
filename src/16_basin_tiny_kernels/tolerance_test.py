"""Test of the tolerance rule of Basin-Tiny (basin_tiny.TOLERANCE): small differences pass, wrong kernels fail.

    python tolerance_test.py [--release DIR]

On a GPU whose kernels give the bits of plain PyTorch (the RTX 5070 they were written on) no difference ever arises, so the
differences of another GPU type are imitated: the Triton forward (or the whole forecast) gets a perturbation added, of a chosen
size in units of the history's standard deviation. Expected:

* the shape check (`BasinTinyTriton._verify`): 1e-5 and 2e-3 -> "close" (used), 2e-2 and 0.1 -> "differs" (plain PyTorch);
* the start-up check (`basin_tiny.self_check`): the same, and a perturbation that changes from call to call fails (the replay of a
  graph has to repeat the eager run exactly);
* tolerance 0: any perturbation fails;
* the unperturbed model: "exact" everywhere.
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
SHAPES = (
    (2, 2, 8),
    (2, 4, 40),
    (2, 2, 128),
)  # (rows, variates, context patches): mirror pairs of short to full histories


def perturbed_forward(model, size, fixed=True):
    """Replace the Triton forward of `model` by one that adds size x std(history) x noise (noise fixed per shape, or new each call)."""
    original = model._forward_fast
    calls = [0]

    def forward(context, var_mask_np):
        out = original(context, var_mask_np)
        x = context.double()
        mean = torch.nanmean(x, dim=-1, keepdim=True)
        std = torch.nanmean((x - mean) ** 2, dim=-1).sqrt().nan_to_num(1.0)
        calls[0] += 1
        g = torch.Generator(device=out.device)
        g.manual_seed(1234 + context.shape[-1] + (0 if fixed else calls[0]))
        noise = torch.randn(out.shape, generator=g, device=out.device)
        return (out + (size * std[:, :, None, None] * noise).to(out.dtype)).to(
            out.dtype
        )

    model._forward_fast = forward
    return original


def shape_checks(model, device):
    kinds = []
    for b, v, n_enc in SHAPES:
        mask = np.ones((b, v), dtype=bool)
        mask[:, -1] = False  # one absent variate, as in a request without covariates
        # as in a forecast: inference mode, bf16 autocast (predict_batch)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ok, kind, med, p99 = model._verify(b, v, n_enc, mask, device)
        kinds.append((kind, f"{med:.1e}", f"{p99:.1e}"))
    return kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=str(RELEASE))
    args = ap.parse_args()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.4)
    config, state = basin_tiny.read_weights(args.release)
    cfg = basin_tiny.make_config(config)
    ref = basin_tiny._build("pytorch", cfg, state, device)[0]
    failures = 0

    def expect(label, got, want):
        nonlocal failures
        good = got == want
        failures += not good
        print(f"{'ok  ' if good else 'FAIL'} {label}: {got} (expected {want})")

    # 1. shape check of the Triton implementation
    model, forecast_fn = basin_tiny._build("triton", cfg, state, device)
    kinds = shape_checks(model, device)
    print("unperturbed shape checks:", kinds)
    expect("unperturbed shapes", {k for k, *_ in kinds}, {"exact"})
    for size, want, tol in (
        (1e-5, "close", basin_tiny.TOLERANCE),
        (2e-3, "close", basin_tiny.TOLERANCE),
        (2e-2, "differs", basin_tiny.TOLERANCE),
        (1e-1, "differs", basin_tiny.TOLERANCE),
        (1e-5, "differs", 0),
    ):
        model.tolerance = tol
        original = perturbed_forward(model, size)
        kinds = shape_checks(model, device)
        model._forward_fast = original
        expect(
            f"shapes, perturbation {size:g}, tolerance {tol:g}: {kinds}",
            {k for k, *_ in kinds},
            {want},
        )

    # 2. start-up check of the whole forecast (the full implementation: graphs)
    full, full_fn = basin_tiny._build("full", cfg, state, device)
    rep = basin_tiny.self_check(
        full_fn, full, pt.forecast_one, ref, device, basin_tiny.TOLERANCE
    )
    expect(
        "start-up check unperturbed: passed, exact",
        (rep["passed"], rep["exact"]),
        (True, True),
    )

    def perturbed(size, fixed=True):
        calls = [0]

        def fn(m, dev, ctx, cov):
            out = full_fn(m, dev, ctx, cov)
            calls[0] += 1
            rng = np.random.default_rng(len(ctx) + (0 if fixed else calls[0]))
            std = float(np.nanstd(ctx))
            return (out + size * std * rng.standard_normal(out.shape)).astype(
                np.float32
            )

        return fn

    for size, fixed, tol, want in (
        (1e-5, True, basin_tiny.TOLERANCE, (True, False)),
        (2e-3, True, basin_tiny.TOLERANCE, (True, False)),
        (2e-2, True, basin_tiny.TOLERANCE, (False, False)),
        (1e-1, True, basin_tiny.TOLERANCE, (False, False)),
        (1e-5, False, basin_tiny.TOLERANCE, (False, False)),
        (1e-5, True, 0, (False, False)),
    ):
        rep = basin_tiny.self_check(
            perturbed(size, fixed), full, pt.forecast_one, ref, device, tol
        )
        expect(
            f"start-up check, perturbation {size:g} ({'fixed' if fixed else 'new every call'}), tolerance {tol:g}: "
            f"median {rep['median']:.1e}, p99 {rep['p99']:.1e}; passed, exact",
            (rep["passed"], rep["exact"]),
            want,
        )
    print("all as expected" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
