"""The released Basin-Tiny on another GPU: 250 random NASA cases and 250 random operational-benchmark cases, forecast here and there.

    python cross_gpu_check.py make  [--release DIR] [--out cases.npz]   # on the reference machine: cases + its forecasts
    python cross_gpu_check.py check [--release DIR] [--cases cases.npz] [--save f.npz]   # on the other machine

`make` draws 250 NASA cases and 250 cases of the operational benchmark (fixed seed) and stores their histories and covariates
together with the forecasts of the released model (`basin_tiny.load_model`, default implementation) and of the research code
(src/15_basin_tiny, the benchmark's recipe). `check` forecasts the same cases with both on the machine it runs on and reports:

* the released model against the research code on this machine (the guarantee: identical, bit for bit, on every GPU);
* both against the reference machine's forecasts (another GPU type, CUDA or torch version rounds differently, plain PyTorch
  included; reported as the number of identical forecasts and the differences relative to the spread of the history);
* how the request shapes ran on this machine (`shape_modes`: the Triton kernels, or plain PyTorch where the kernels do not give
  its bits), the graphs, the start-up check and the time of one forecast.

The research model is built from the release folder's weights, so the other machine needs the release folder, this repository's
src/15_basin_tiny and src/05_model_training, and the cases file only. `score_cross_gpu.py` scores the saved forecasts.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for sub in ("src/15_basin_tiny", "src/14_nasa_benchmark", "src/05_model_training"):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(HERE))

RELEASE = ROOT / "results/basin_tiny_release/basin-tiny"
CASES = ROOT / "results/basin_tiny_release/cross_gpu_cases.npz"
N_CASES = 250  # per benchmark
SEED = 20261219
SETS = {
    "nasa": "data/05_benchmarks/NASA_processed",
    "ops": "data/05_benchmarks/OPS_processed",
}


def machine():
    return {
        "gpu": torch.cuda.get_device_name(0),
        "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }


def research_model(release: Path, device):
    """The research code's model (src/15_basin_tiny/model_v9.py) with the release folder's weights."""
    import basin_tiny
    from model_v9 import BasinNextV9, BasinNextV9Config

    config, state = basin_tiny.read_weights(release)
    cfg = BasinNextV9Config(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in config.items()}
    )
    model = BasinNextV9(cfg).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def forecasts(release: Path, ctxs, covs, device):
    import basin_tiny
    from make_oracle import oracle_forecast_one

    released = basin_tiny.load_model(release, device)
    research = research_model(release, device)
    fast = np.stack([released.forecast(c, v) for c, v in zip(ctxs, covs)])
    ref = np.stack(
        [oracle_forecast_one(research, device, c, v) for c, v in zip(ctxs, covs)]
    )
    again = np.stack([released.forecast(c, v) for c, v in zip(ctxs, covs)])
    times = []
    for c, v in zip(ctxs[:100], covs[:100]):
        torch.cuda.synchronize()
        t = time.perf_counter()
        released.forecast(c, v)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t))
    inner = released.model
    info = {
        "backend": released.backend,
        "check": released.check,
        "tried": released.tried,
        "shape_modes": released.shape_modes,
        "kernel_modes_rejected": getattr(inner, "rejected", None),
        "rejected_shapes": getattr(inner, "rejected_shapes", None),
        "graphs": getattr(inner, "graph_stats", None),
        "graph_failures": len(getattr(inner, "graph_failures", {}) or {}),
        "second_pass_identical_to_first": bool(
            np.array_equal(again.view(np.uint32), fast.view(np.uint32))
        ),
        "median_ms_100_repeats": round(float(np.median(times)), 3),
    }
    return fast, ref, info


def pack(ctxs, covs):
    lengths = np.array([len(c) for c in ctxs])
    counts = np.array([0 if v is None else v.shape[0] for v in covs])
    flat_ctx = np.concatenate(ctxs).astype(np.float32)
    flat_cov = np.concatenate(
        [v.ravel() for v in covs if v is not None] or [np.zeros(0, np.float32)]
    ).astype(np.float32)
    return lengths, counts, flat_ctx, flat_cov


def unpack(d):
    ctxs, covs, a, b = [], [], 0, 0
    for n, k in zip(d["lengths"], d["counts"]):
        ctxs.append(d["flat_ctx"][a : a + n].copy())
        a += n
        covs.append(
            None if k == 0 else d["flat_cov"][b : b + k * n].reshape(k, n).copy()
        )
        b += k * n
    return ctxs, covs


def same(a, b):
    return np.array_equal(
        np.ascontiguousarray(a, np.float32).view(np.uint32),
        np.ascontiguousarray(b, np.float32).view(np.uint32),
    )


def compare(name, got, want, ctxs):
    """Identical forecasts, and the differences of the values in units of the history's standard deviation: per case the
    largest, and over all values the median, the 99th percentile and the share within 1e-3 (3 digits) and 1e-4 (4 digits)."""
    ident = sum(same(g, w) for g, w in zip(got, want))
    std = np.array([max(float(np.nanstd(c)), 1e-12) for c in ctxs])[:, None, None]
    d = np.abs(np.asarray(got, np.float64) - np.asarray(want, np.float64)) / std
    per_case = np.nanmax(d.reshape(len(d), -1), axis=1)
    return {
        "comparison": name,
        "identical": f"{ident}/{len(got)}",
        "largest_difference_in_history_std": float(np.max(per_case)),
        "median_case_largest_difference": float(np.median(per_case)),
        "median_value_difference": float(np.nanmedian(d)),
        "p99_value_difference": float(np.nanpercentile(d, 99)),
        "values_within_1e-3": round(float(np.mean(d <= 1e-3)), 4),
        "values_within_1e-4": round(float(np.mean(d <= 1e-4)), 4),
    }


def draw_cases():
    """250 cases of every benchmark: (case ids, set labels, histories, covariates)."""
    import pandas as pd
    from nasa_cases import load_cases

    ids, labels, ctxs, covs = [], [], [], []
    for label, folder in SETS.items():
        if label == "nasa":
            cases, _ = load_cases(ROOT / folder)
        else:
            cases = pd.read_parquet(ROOT / folder / "cases.parquet")
        pick = np.sort(
            np.random.default_rng(SEED).choice(len(cases), N_CASES, replace=False)
        )
        for i in pick:
            row = cases.iloc[i]
            n, k = int(row.context_length), len(row.covariates)
            ids.append(str(row["case"]))
            labels.append(label)
            ctxs.append(np.asarray(row["values"], dtype=np.float32)[:n].copy())
            covs.append(
                np.asarray(row.covariate_values, dtype=np.float32).reshape(k, n).copy()
                if k
                else None
            )
    return np.array(ids), np.array(labels), ctxs, covs


def report_sets(fast, ref, labels, ctxs, extra=None):
    """The comparison of released model and research code, per benchmark."""
    out = []
    for label in SETS:
        sel = [i for i, s in enumerate(labels) if s == label]
        out.append(
            compare(
                f"{label}: released model vs research code, both on this machine",
                [fast[i] for i in sel],
                [ref[i] for i in sel],
                [ctxs[i] for i in sel],
            )
        )
        if extra is not None:
            for name, other in extra:
                out.append(
                    compare(
                        f"{label}: {name}",
                        [fast[i] for i in sel],
                        [other[i] for i in sel],
                        [ctxs[i] for i in sel],
                    )
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "check"])
    ap.add_argument("--release", default=str(RELEASE))
    ap.add_argument("--cases", default=str(CASES))
    ap.add_argument(
        "--save", default=None, help="check: write this machine's forecasts here (.npz)"
    )
    args = ap.parse_args()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.4)
    release = Path(args.release)
    if args.mode == "make":
        ids, labels, ctxs, covs = draw_cases()
        fast, ref, info = forecasts(release, ctxs, covs, device)
        lengths, counts, flat_ctx, flat_cov = pack(ctxs, covs)
        np.savez_compressed(
            args.cases,
            case=ids,
            set=labels,
            lengths=lengths,
            counts=counts,
            flat_ctx=flat_ctx,
            flat_cov=flat_cov,
            fast=fast,
            research=ref,
            meta=json.dumps({**machine(), **info}),
        )
        print(
            json.dumps(
                {**machine(), **info, "results": report_sets(fast, ref, labels, ctxs)},
                indent=1,
            )
        )
        print(f"wrote {args.cases}")
        return
    d = np.load(args.cases)
    ctxs, covs = unpack(d)
    labels = d["set"]
    fast, ref, info = forecasts(release, ctxs, covs, device)
    if args.save:
        np.savez_compressed(
            args.save, fast=fast, research=ref, case=d["case"], set=labels
        )
    report = {
        "this_machine": machine(),
        "reference_machine": json.loads(str(d["meta"])),
        "released_model": info,
        "results": report_sets(
            fast,
            ref,
            labels,
            ctxs,
            extra=[
                ("released model: this machine vs reference machine", d["fast"]),
                (
                    "released model vs the reference machine's research code",
                    d["research"],
                ),
            ],
        ),
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
