"""End-to-end check on the real benchmark data: every NASA case (4,985), every operational-benchmark case (4,330) and every
validation case (3,058).

For each case the research code and the module forecast the same request (one request at a time, the latency protocol);
the two forecasts are compared bit for bit and the benchmark scores (nMASE, nCRPS) are computed from both. The scores that come
out of this single-request protocol differ a little from the reported ones (batched, other rounding), which is why both are
printed from the same protocol. `--repeat N` asks the module N times per request (the first call of a request shape records its
graph, the later ones replay it) and compares every call with the research code.

    python full_eval.py --device cuda --sets nasa ops val4 [--limit N] [--repeat 3] [--module basin_tiny_triton.py]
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


def load_cases(name: str):
    import pandas as pd
    from nasa_cases import load_cases as load_nasa

    if name == "nasa":
        cases, _ = load_nasa(ROOT / "data/05_benchmarks/NASA_processed")
    elif name == "ops":
        cases = pd.read_parquet(ROOT / "data/05_benchmarks/OPS_processed/cases.parquet")
    else:
        cases = pd.read_parquet(ROOT / "data/05_benchmarks/val_add_v4/cases.parquet")
    return cases


def report_mismatch(name, i, ctx, cov, orig, mod, model, device, want, got):
    """Say which case differs, by how much, and whether either side gives the same answer when asked again."""
    bad = ~same(got, want)
    diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
    print(
        f"MISMATCH {name}[{i}]: length {len(ctx)}, {0 if cov is None else cov.shape[0]} covariates, "
        f"{int(bad.sum())} of {bad.size} values differ, max abs diff {np.nanmax(np.where(bad, diff, 0.0)):.3g}, "
        f"quantile rows {np.flatnonzero(bad.any(axis=1)).tolist()}, steps {np.flatnonzero(bad.any(axis=0))[:6].tolist()}...",
        flush=True,
    )
    want2 = make_oracle.oracle_forecast_one(orig, device, ctx, cov)
    got2 = mod.forecast_one(model, device, ctx, cov)
    print(
        f"  asked again: research code repeats itself: {bool(same(want2, want).all())}, "
        f"module repeats itself: {bool(same(got2, got).all())}, module now equals the research code: "
        f"{bool(same(got2, want2).all())}",
        flush=True,
    )
    out = (
        Path(__file__).resolve().parents[2]
        / "results/basin_tiny_kernels"
        / f"mismatch_{name}_{i}.npz"
    )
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
    ap.add_argument("--sets", nargs="+", default=["nasa", "ops", "val4"])
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--module", default=str(HERE / "basin_tiny_pytorch.py"))
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.4)
    from eval_nasa import summarize_nasa
    from eval_v4 import load_basin_next_checkpoint
    from nasa_scoring import score_model

    orig, _ = load_basin_next_checkpoint(str(CKPT), device)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    ok_all = True
    stamp = (
        f"{CKPT.stat().st_size}-{int(CKPT.stat().st_mtime)}-{torch.__version__}-"
        f"{torch.cuda.get_device_name(device) if device.type == 'cuda' else f'cpu{torch.get_num_threads()}'}"
    )
    cache_dir = ROOT / "results/basin_tiny_kernels/full_eval_oracle"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        cases = load_cases(name)
        if args.limit:
            cases = cases.iloc[: args.limit]
        lengths = cases["context_length"].to_numpy()
        counts = cases["covariates"].apply(len).to_numpy()
        values, covs = cases["values"].to_numpy(), cases["covariate_values"].to_numpy()
        want = np.empty((len(cases), 9, 112), np.float32)
        got = np.empty_like(want)
        contexts = []
        bad = {}
        cache = cache_dir / f"{name}_{args.limit}.npz"
        cached = None
        if cache.is_file():
            with np.load(cache) as saved:
                if str(saved["stamp"]) == stamp and saved["want"].shape == want.shape:
                    cached = saved["want"]
        t0 = time.time()
        for i in range(len(cases)):
            n, k = int(lengths[i]), int(counts[i])
            ctx = np.asarray(values[i][:n], dtype=np.float32)
            cov = np.asarray(covs[i], dtype=np.float32).reshape(k, n) if k else None
            contexts.append(ctx)
            if cached is None:
                want[i] = make_oracle.oracle_forecast_one(orig, device, ctx, cov)
            else:
                want[i] = cached[i]
            ok = True
            for _ in range(args.repeat):
                got[i] = mod.forecast_one(model, device, ctx, cov)
                ok &= bool(same(got[i], want[i]).all())
            if not ok:
                bad[i] = True
                if len(bad) <= 5:
                    report_mismatch(
                        name, i, ctx, cov, orig, mod, model, device, want[i], got[i]
                    )
        if cached is None:
            np.savez(cache, want=want, stamp=stamp)
        n_same = len(cases) - len(bad)
        print(
            f"{name}: {n_same}/{len(cases)} forecasts bit-identical ({time.time() - t0:.0f}s)",
            flush=True,
        )
        ok_all &= n_same == len(cases)
        last = np.array([c[-1] if len(c) else np.nan for c in contexts])
        zero = np.zeros(len(cases))
        naive = score_model(
            cases,
            np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
            zero,
        )
        for label, q in (("research code", want), ("module", got)):
            s = summarize_nasa(cases, q, naive)
            print(
                f"  {name} {label:14s} nMASE {s['nMASE']:.6f}  nCRPS {s['nCRPS']:.6f}  median-case {s['median_case']:.6f}"
            )
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
