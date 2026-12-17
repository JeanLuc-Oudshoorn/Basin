"""End-to-end check on the real benchmark data: every NASA case (4,985) and every validation case (3,058).

For each case the research code and the module forecast the same request (one request at a time, the latency protocol);
the two forecasts are compared bit for bit and the benchmark scores (nMASE, nCRPS of the NASA benchmark) are computed from
both. The scores that come out of this single-request protocol differ a little from the reported ones (batched, other
rounding), which is why both are printed from the same protocol.

    python full_eval.py --device cuda --sets nasa val4 [--limit N]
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
    else:
        cases = pd.read_parquet(ROOT / "data/05_benchmarks/val_add_v4/cases.parquet")
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sets", nargs="+", default=["nasa", "val4"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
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
    mod = load_module(HERE / "basin_tiny_pytorch.py")
    model = mod.load_model(CKPT, device)
    ok_all = True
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
        t0 = time.time()
        for i in range(len(cases)):
            n, k = int(lengths[i]), int(counts[i])
            ctx = np.asarray(values[i][:n], dtype=np.float32)
            cov = np.asarray(covs[i], dtype=np.float32).reshape(k, n) if k else None
            contexts.append(ctx)
            want[i] = make_oracle.oracle_forecast_one(orig, device, ctx, cov)
            got[i] = mod.forecast_one(model, device, ctx, cov)
        eq = same(got, want)
        n_same = int(eq.reshape(len(cases), -1).all(axis=1).sum())
        print(
            f"{name}: {n_same}/{len(cases)} forecasts bit-identical ({time.time() - t0:.0f}s)"
        )
        ok_all &= n_same == len(cases)
        if name == "nasa":
            last = np.array([c[-1] for c in contexts])
            zero = np.zeros(len(cases))
            naive = score_model(
                cases,
                np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
                zero,
            )
            for label, q in (("research code", want), ("module", got)):
                s = summarize_nasa(cases, q, naive)
                print(
                    f"  NASA {label:14s} nMASE {s['nMASE']:.6f}  nCRPS {s['nCRPS']:.6f}  median-case {s['median_case']:.6f}"
                )
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
