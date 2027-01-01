"""End-to-end check on the real benchmark data: every case of the NASA benchmark (4,985), the operational benchmark (4,330),
the validation set val_add_v5 (3,991) and, if asked, val_add_v4.

For each case the research code and the module forecast the same request (one request at a time, the latency protocol);
the two forecasts are compared on their raw bits and the benchmark scores (nMASE, nCRPS) are computed from both. With
`--reproduce` the research code is also run the way `eval_220m_full.py --no-up128` runs it (batches of up to 16 cases) with the
history bound at reach 10 and at reach 4, to show which of the two gives the published NASA score of 0.7128.

    python full_eval.py --device cuda --sets nasa ops val5 [--limit N] [--module basin_tiny_v2_pytorch.py] [--reproduce]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import research  # noqa: E402
from parity import CKPT, compare, load_module  # noqa: E402

PATHS = {
    "nasa": ROOT / "data/05_benchmarks/NASA_processed",
    "ops": ROOT / "data/05_benchmarks/OPS_processed",
    "val5": ROOT / "data/05_benchmarks/val_add_v5",
    "val4": ROOT / "data/05_benchmarks/val_add_v4",
}


def report_mismatch(name, i, ctx, cov, orig, mod, model, device, want, got):
    """Say which case differs, by how much, and whether either side gives the same answer when asked again."""
    eq, bits, diff = compare(got, want)
    bad = ~bits
    print(
        f"MISMATCH {name}[{i}]: length {len(ctx)}, {0 if cov is None else cov.shape[0]} covariates, "
        f"{int(bad.sum())} of {bad.size} values differ, max abs diff {np.nanmax(np.where(bad, diff, 0.0)):.3g}, "
        f"quantile rows {np.flatnonzero(bad.any(axis=1)).tolist()}, steps {np.flatnonzero(bad.any(axis=0))[:6].tolist()}...",
        flush=True,
    )
    want2 = research.forecast_one(orig, device, ctx, cov)
    got2 = mod.forecast_one(model, device, ctx, cov)
    print(
        f"  asked again: research code repeats itself: {bool(compare(want2, want)[1].all())}, "
        f"module repeats itself: {bool(compare(got2, got)[1].all())}, module now equals the research code: "
        f"{bool(compare(got2, want2)[1].all())}",
        flush=True,
    )
    out = ROOT / "results/basin_tiny_v2_kernels" / f"mismatch_{name}_{i}.npz"
    np.savez(
        out,
        ctx=ctx,
        cov=np.zeros((0, len(ctx)), np.float32) if cov is None else cov,
        want=want,
        got=got,
    )
    print(f"  saved {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sets", nargs="+", default=["nasa", "ops", "val5"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="calls of the module per request, the last one is compared (the Triton model replays a shape from its third call)",
    )
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument(
        "--reproduce",
        action="store_true",
        help="also run the research code as the benchmark does (batched)",
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    from eval_220m_full import predict_cases
    from eval_utils_220m import guarded_all, summarize_nasa
    from nasa_scoring import score_model

    orig = research.load_model(CKPT, device)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    ok_all = True
    for name in args.sets:
        cases = pd.read_parquet(PATHS[name] / "cases.parquet")
        if args.limit:
            cases = cases.iloc[: args.limit]
        lengths = cases["context_length"].to_numpy()
        counts = cases["covariates"].apply(len).to_numpy()
        values, covs = cases["values"].to_numpy(), cases["covariate_values"].to_numpy()
        want = np.empty((len(cases), 9, 112), np.float32)
        got = np.empty_like(want)
        contexts = []
        t0 = time.time()
        n_bad = 0
        for i in range(len(cases)):
            n, k = int(lengths[i]), int(counts[i])
            ctx = np.asarray(values[i][:n], dtype=np.float32)
            cov = np.asarray(covs[i], dtype=np.float32).reshape(k, n) if k else None
            contexts.append(ctx)
            want[i] = research.forecast_one(orig, device, ctx, cov)
            for _ in range(args.repeat):
                got[i] = mod.forecast_one(model, device, ctx, cov)
            if not compare(got[i], want[i])[1].all():
                n_bad += 1
                if n_bad <= 5:
                    report_mismatch(
                        name, i, ctx, cov, orig, mod, model, device, want[i], got[i]
                    )
        same = compare(got, want)[1].reshape(len(cases), -1).all(axis=1)
        n_same = int(same.sum())
        print(
            f"{name}: {n_same}/{len(cases)} forecasts identical in every raw bit ({time.time() - t0:.0f}s)",
            flush=True,
        )
        ok_all &= n_same == len(cases)
        last = np.array([c[-1] if len(c) else np.nan for c in contexts])
        naive = score_model(
            cases,
            np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
            np.zeros(len(cases)),
        )
        for label, q in (("research code", want), ("module", got)):
            s = summarize_nasa(cases, q, naive)
            print(
                f"  {name} {label:14s} nMASE {s['nMASE']:.6f}  nCRPS {s['nCRPS']:.6f}  median-case {s['median_case']:.6f}",
                flush=True,
            )
        if args.reproduce:
            t0 = time.time()
            raw = predict_cases(orig, cases, device, batch_size=16, up128=False)
            for reach in (10.0, 4.0):
                q = guarded_all(raw, contexts, reach=reach)
                s = summarize_nasa(cases, q, naive)
                print(
                    f"  {name} research code, batched as eval_220m_full.py, guard reach {reach:4.1f}: nMASE {s['nMASE']:.6f}  "
                    f"nCRPS {s['nCRPS']:.6f} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
