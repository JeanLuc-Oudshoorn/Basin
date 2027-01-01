"""The released Basin-Tiny on another GPU: 250 random NASA cases, forecast with the three implementations and the research code.

    python cross_gpu_check.py cases   [--cases cases.npz]                       # once, where the NASA data is: draw the cases
    python cross_gpu_check.py check   [--release DIR] [--cases cases.npz] [--save f.npz] [--report f.json]   # on every machine
    python cross_gpu_check.py compare A.npz B.npz --cases cases.npz              # forecasts of two machines against each other

`cases` draws 250 NASA cases (fixed seed) and stores their histories and covariates. `check` forecasts them on the machine it runs
on with the research code and with each implementation of the released model (`basin_tiny_v2.load_model(backend=...)`), and reports

* each implementation against the research code on this machine (the guarantee: identical, bit for bit, on one machine);
* the median, mean and 95th percentile of the time of one forecast, per implementation (a forecast = a call of `model.forecast`,
  history in, quantiles out, batch size 1; the first passes over the cases build the plans and record the graphs, the last one is
  timed), and what each implementation did (plans, graphs, start-up check);

and saves the forecasts. `compare` sets the forecasts of two machines side by side (another GPU type, CUDA or torch version rounds
differently, plain PyTorch included): the number of identical forecasts and the difference in units of the standard deviation of
the history.

The research model is built from the release folder's weights, so the other machine needs the release folder, this repository's
src/ (python files) and the cases file only.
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
for sub in (
    "src/18_basin_220m",
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(HERE))

RELEASE = ROOT / "results/basin_tiny_v2_release/basin-tiny"
CASES = ROOT / "results/basin_tiny_v2_release/cross_gpu_cases.npz"
N_CASES = 250
SEED = 20261227
PASSES = 3  # the first passes build plans and record graphs; the last one is timed


def machine():
    cpu = ""
    try:
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
    except Exception:  # noqa: BLE001  # nosec B110 - the CPU name is only a label
        pass
    import triton

    return {
        "gpu": torch.cuda.get_device_name(0),
        "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "cpu": cpu,
        "torch_threads": torch.get_num_threads(),
    }


def research_model(release: Path, device):
    """The research code's model (src/18_basin_220m/model_220m.py) with the release folder's weights."""
    import basin_tiny_v2
    from model_220m import Basin220M, Basin220MConfig

    config, state = basin_tiny_v2.read_weights(release)
    names = set(Basin220MConfig.__dataclass_fields__)
    cfg = Basin220MConfig(
        **{
            k: (tuple(v) if isinstance(v, list) else v)
            for k, v in config.items()
            if k in names
        }
    )
    model = Basin220M(cfg, grad_checkpoint=False).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def run_all(release: Path, ctxs, covs, device, with_research: bool = True):
    """{name: (forecasts (N, 9, 112), seconds per forecast (N,), info)} for the research code and the three implementations."""
    import basin_tiny_v2
    import research

    out = {}
    if with_research:
        model = research_model(release, device)
        ref = np.stack(
            [research.forecast_one(model, device, c, v) for c, v in zip(ctxs, covs)]
        )
        times = []
        for c, v in zip(ctxs, covs):
            t = time.perf_counter()
            research.forecast_one(model, device, c, v)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        out["research"] = (ref, np.array(times), {})
        del model
        torch.cuda.empty_cache()
    for name in basin_tiny_v2.BACKENDS:
        try:
            m = basin_tiny_v2.load_model(release, device, backend=name)
        except Exception as exc:  # noqa: BLE001 - recorded: that implementation does not run here
            out[name] = (None, None, {"error": f"{type(exc).__name__}: {exc}"})
            continue
        for _ in range(PASSES - 1):
            fast = np.stack([m.forecast(c, v) for c, v in zip(ctxs, covs)])
        times = []
        fast = []
        for c, v in zip(ctxs, covs):
            t = time.perf_counter()
            fast.append(m.forecast(c, v))
            times.append(time.perf_counter() - t)
        inner = m.model
        info = {
            "backend": m.backend,
            "check": m.check,
            "tried": m.tried,
            "plans": {
                k: getattr(inner, "compile_log", []).count(k)
                for k in ("fused", "replay", "pure")
            },
            "compile_errors": len(getattr(inner, "compile_errors", [])),
            "graphs": getattr(inner, "graph_stats", None),
            "graph_failures": len(getattr(inner, "graph_failures", {}) or {}),
        }
        out[name] = (np.stack(fast), np.array(times), info)
        if hasattr(inner, "clear_graphs"):
            inner.clear_graphs()
        del m, inner
        torch.cuda.empty_cache()
    return out


def pack(ctxs, covs):
    lengths = np.array([len(c) for c in ctxs])
    counts = np.array([0 if v is None else v.shape[0] for v in covs])
    flat_ctx = np.concatenate(ctxs).astype(np.float32)
    flat_cov = np.concatenate(
        [v.ravel() for v in covs if v is not None] or [np.zeros(0, np.float32)]
    ).astype(np.float32)
    return lengths, counts, flat_ctx, flat_cov


def unpack(d):
    lengths, counts = d["lengths"], d["counts"]
    flat_ctx, flat_cov = (
        d["flat_ctx"],
        d["flat_cov"],
    )  # read once: every access of an npz decompresses the array again
    ctxs, covs, a, b = [], [], 0, 0
    for n, k in zip(lengths, counts):
        ctxs.append(flat_ctx[a : a + n].copy())
        a += n
        covs.append(None if k == 0 else flat_cov[b : b + k * n].reshape(k, n).copy())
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


def timing(t):
    ms = 1000 * np.asarray(t)
    return {
        "median_ms": round(float(np.median(ms)), 3),
        "mean_ms": round(float(np.mean(ms)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "min_ms": round(float(np.min(ms)), 3),
    }


def draw_cases(everything: bool = False):
    from nasa_cases import load_cases

    cases, _ = load_cases(ROOT / "data/05_benchmarks/NASA_processed")
    pick = (
        np.arange(len(cases))
        if everything
        else np.sort(
            np.random.default_rng(SEED).choice(len(cases), N_CASES, replace=False)
        )
    )
    ctxs, covs = [], []
    for i in pick:
        row = cases.iloc[i]
        n, k = int(row.context_length), len(row.covariates)
        ctxs.append(np.asarray(row["values"], dtype=np.float32)[:n].copy())
        covs.append(
            np.asarray(row.covariate_values, dtype=np.float32).reshape(k, n).copy()
            if k
            else None
        )
    return cases["case"].to_numpy()[pick], ctxs, covs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cases", "check", "compare"])
    ap.add_argument("files", nargs="*", help="compare: the two forecast files")
    ap.add_argument("--release", default=str(RELEASE))
    ap.add_argument("--cases", default=str(CASES))
    ap.add_argument(
        "--save", default=None, help="check: write this machine's forecasts here (.npz)"
    )
    ap.add_argument(
        "--report", default=None, help="check: write the report here (.json)"
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="check: only the first N cases (a smoke test)",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="cases: every NASA case instead of the 250 random ones",
    )
    ap.add_argument(
        "--skip-research",
        action="store_true",
        help="check: do not run the research code (timing only)",
    )
    args = ap.parse_args()
    if args.mode == "cases":
        names, ctxs, covs = draw_cases(args.all)
        lengths, counts, flat_ctx, flat_cov = pack(ctxs, covs)
        np.savez_compressed(
            args.cases,
            case=names,
            lengths=lengths,
            counts=counts,
            flat_ctx=flat_ctx,
            flat_cov=flat_cov,
        )
        print(f"wrote {args.cases}: {len(ctxs)} cases")
        return
    d = np.load(args.cases)
    ctxs, covs = unpack(d)
    if args.limit:
        ctxs, covs = ctxs[: args.limit], covs[: args.limit]
    if args.mode == "compare":
        a, b = (np.load(f) for f in args.files)
        meta = [json.loads(str(x["meta"])) for x in (a, b)]
        rows = [
            compare(
                f"{k}: {Path(args.files[0]).stem} vs {Path(args.files[1]).stem}",
                a[f"fc_{k}"],
                b[f"fc_{k}"],
                ctxs,
            )
            for k in ("research", "pytorch", "triton", "full")
            if f"fc_{k}" in a and f"fc_{k}" in b
        ]
        print(json.dumps({"machines": meta, "results": rows}, indent=1))
        return
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.6)
    release = Path(args.release)
    results = run_all(release, ctxs, covs, device, not args.skip_research)
    forecasts = {k: v[0] for k, v in results.items() if v[0] is not None}
    report = {
        "machine": machine(),
        "implementations": {
            k: {**v[2], **(timing(v[1]) if v[1] is not None else {})}
            for k, v in results.items()
        },
        "against_research_code_here": [
            compare(
                f"{k} vs research code, both on this machine",
                f,
                forecasts["research"],
                ctxs,
            )
            for k, f in forecasts.items()
            if k != "research" and "research" in forecasts
        ],
    }
    if args.save:
        np.savez_compressed(
            args.save,
            case=d["case"][: len(ctxs)],
            meta=json.dumps(report["machine"]),
            **{f"fc_{k}": v for k, v in forecasts.items()},
        )
    text = json.dumps(report, indent=1, default=str)
    print(text)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
