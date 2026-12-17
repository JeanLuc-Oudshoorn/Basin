"""Evaluate BasinNext (and optionally Chronos-3 tiny / Timestral-28M) on the NASA hold-out benchmark.

ONLY run this AFTER BasinNext beats Chronos-3 tiny and Timestral-28M on Dev Set v4!
Never tunes on NASA; strictly evaluates and reports exact nMASE, nCRPS, median case,
per-dataset nMASE, and un-graphed single-request latency (ms).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))
sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
sys.path.insert(0, str(ROOT / "src/05_model_training"))
sys.path.insert(0, str(ROOT / "src/09_fakebench"))

from eval_ensemble import benchmark_ensemble_latency_ungraphed, predict_ensemble_batch  # noqa: E402
from eval_v4 import guarded_all, load_basin_next_checkpoint  # noqa: E402
from model import count_parameters  # noqa: E402
from nasa_cases import load_cases  # noqa: E402
from nasa_scoring import geometric_mean, score_model  # noqa: E402


def summarize_nasa(cases: pd.DataFrame, q: np.ndarray, naive_df: pd.DataFrame) -> dict:
    zero = np.zeros(len(cases))
    fr = score_model(cases, q, zero)
    groups = cases["dataset"].to_numpy()
    names = sorted(set(groups))
    per_m, per_c, per_r = {}, {}, {}
    for g in names:
        idx = np.flatnonzero(groups == g)
        mase = fr["mase"].to_numpy()[idx]
        base = naive_df["mase"].to_numpy()[idx]
        crps = fr["crps"].to_numpy()[idx]
        base_c = naive_df["crps"].to_numpy()[idx]
        ok = np.isfinite(mase) & np.isfinite(base) & (base > 0)
        mase, base, crps, base_c = mase[ok], base[ok], crps[ok], base_c[ok]
        ratio = np.maximum(mase, 1e-6) / np.maximum(base, 1e-6)
        per_m[g] = float(mase.mean() / base.mean())
        per_c[g] = float(crps.mean() / base_c.mean())
        per_r[g] = float(np.median(ratio))
    return {
        "nMASE": geometric_mean(per_m.values()),
        "nCRPS": geometric_mean(per_c.values()),
        "median_case": geometric_mean(per_r.values()),
        "per_dataset_nMASE": per_m,
        "per_dataset_nCRPS": per_c,
        "per_dataset_median": per_r,
    }


def eval_published_small_on_nasa(
    cases: pd.DataFrame, cache_dir: Path, batch_size: int = 16
) -> dict[str, np.ndarray]:
    """Run Chronos-3 tiny and Timestral-28M on NASA (cached to disk so they only run once)."""
    import fakebench
    from transform import load_config

    cache_dir.mkdir(parents=True, exist_ok=True)
    small_json = Path(
        "/mnt/c/Users/Stardustnuke/AppData/Local/Temp/claude/db8258c23eb28c7c/adc6cc26-268a-40e1-8350-27ffa4fd0fdf/scratchpad/small_models.json"
    )
    small_revs = json.loads(small_json.read_text()) if small_json.exists() else {}
    config = load_config(str(ROOT / "results/221m_model_epoch3/config.json"))

    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    groups = cases.groupby([lengths, counts]).indices

    specs = {
        "chronos3_tiny": ("chronos3", "amazon/chronos-3-tiny"),
        "timestral_28m": ("timestral", "mistralai/Timestral-28M"),
    }
    out_map = {}
    for name, (build_as, repo) in specs.items():
        cache_file = cache_dir / f"nasa_{name}.npz"
        if cache_file.exists():
            out_map[name] = np.load(cache_file)["quantiles"]
            continue
        t0 = time.time()
        rev = small_revs.get(repo, {}).get("revision")
        config["holdout"][build_as]["model_id"] = repo
        if rev:
            config["holdout"][build_as]["revision"] = rev
        batched = fakebench.build(build_as, config, batch_size=batch_size)
        takes = getattr(batched, "uses_covariates", False)
        out = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
        for (length, count), members in sorted(groups.items()):
            for start in range(0, len(members), batch_size):
                part = members[start : start + batch_size]
                ctxs = [np.asarray(values[i][:length], dtype=np.float32) for i in part]
                if takes and count:
                    given = np.stack(
                        [
                            np.asarray(cov_values[i], dtype=np.float32).reshape(
                                count, length
                            )
                            for i in part
                        ]
                    )
                    q = batched(ctxs, 112, past_covariates=given)
                else:
                    q = batched(ctxs, 112)
                out[part] = np.asarray(q, dtype=np.float32)
        np.savez(cache_file, quantiles=out, case=cases["case"].to_numpy())
        print(
            f"Cached NASA predictions for {name} in {time.time() - t0:.1f}s", flush=True
        )
        out_map[name] = out
        del batched
        torch.cuda.empty_cache()
    return out_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--mode", default="sym", choices=["raw", "sym", "sym_trend"])
    ap.add_argument("--recent-crop-w", type=float, default=0.0)
    ap.add_argument("--nocov-w", type=float, default=0.0)
    ap.add_argument("--agg", default="mean", choices=["mean", "median"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--include-published", action="store_true")
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases, _ = load_cases(ROOT / "data/05_benchmarks/NASA_processed")
    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    contexts = [np.asarray(v, dtype=np.float32)[:n] for v, n in zip(values, lengths)]
    zero = np.zeros(len(cases))
    last = np.array([c[-1] for c in contexts])
    naive_df = score_model(
        cases, np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2), zero
    )

    models = []
    total_params = 0
    for cp in args.checkpoints:
        m, _ = load_basin_next_checkpoint(cp, device)
        np_ = count_parameters(m)
        total_params += np_
        print(f"BasinNext [{cp}] params={np_:,} ({np_ / 1e6:.2f}M)", flush=True)
        models.append(m)
    print(f"TOTAL PARAMS: {total_params:,} ({total_params / 1e6:.2f}M)", flush=True)
    weights = (
        [float(x) for x in args.weights.split(",")]
        if args.weights
        else [1.0] * len(models)
    )

    groups = cases.groupby([lengths, counts]).indices
    preds = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
    t0 = time.time()
    mir = args.mode in ("sym", "sym_trend")
    tr = args.mode == "sym_trend"
    for (length, count), members in sorted(groups.items()):
        for start in range(0, len(members), args.batch):
            part = members[start : start + args.batch]
            ctx_b = np.stack(
                [np.asarray(values[i][:length], dtype=np.float32) for i in part]
            )[:, None, :]
            cov_b = (
                np.stack(
                    [
                        np.asarray(cov_values[i], dtype=np.float32).reshape(
                            count, length
                        )
                        for i in part
                    ]
                )
                if count > 0
                else None
            )
            preds[part] = predict_ensemble_batch(
                models,
                weights,
                ctx_b,
                cov_b,
                device,
                mirror=mir,
                trend_diff=tr,
                recent_crop_w=args.recent_crop_w,
                nocov_w=args.nocov_w,
                agg=args.agg,
            )
    q_g = (
        np.nan_to_num(preds, nan=0.0, posinf=1e6, neginf=-1e6)
        if args.no_guard
        else guarded_all(preds, contexts)
    )
    dt = time.time() - t0
    lat = benchmark_ensemble_latency_ungraphed(
        models,
        weights,
        device,
        mirror=mir,
        recent_crop_w=args.recent_crop_w,
        nocov_w=args.nocov_w,
    )

    results = {"basin_next": summarize_nasa(cases, q_g, naive_df)}
    if args.include_published:
        pub = eval_published_small_on_nasa(
            cases, ROOT / "results/basin_next/nasa_cache"
        )
        for k, q in pub.items():
            results[k] = summarize_nasa(cases, q, naive_df)

    print(
        f"\n=== NASA HOLD-OUT BENCHMARK ({len(cases)} cases, mode={args.mode}, eval={dt:.1f}s) ==="
    )
    print(
        f"Total params: {total_params:,} ({total_params / 1e6:.2f}M) | Ungraphed latency: {lat}"
    )
    ov = {
        k: {"nMASE": v["nMASE"], "nCRPS": v["nCRPS"], "median_case": v["median_case"]}
        for k, v in results.items()
    }
    print(pd.DataFrame(ov).T.round(4).to_string())
    if "chronos3_tiny" in results and "timestral_28m" in results:
        best_pub = min(
            results["chronos3_tiny"]["nMASE"], results["timestral_28m"]["nMASE"]
        )
        rel_beat = (best_pub - results["basin_next"]["nMASE"]) / best_pub * 100.0
        print(
            f"\n>>> NASA nMASE vs next best published ({best_pub:.4f}): {results['basin_next']['nMASE']:.4f} ({rel_beat:+.2f}% improvement; target >= +10.0%) <<<"
        )
    per_ds = {k: v["per_dataset_nMASE"] for k, v in results.items()}
    print("\n=== PER-DATASET nMASE ===")
    print(pd.DataFrame(per_ds).round(4).to_string())

    stem = Path(args.checkpoints[0])
    tag = f"_{args.tag}" if args.tag else ""
    out_json = stem.with_suffix(f".nasa_{args.mode}{tag}.json")
    out_json.write_text(
        json.dumps(
            {
                "total_params": total_params,
                "checkpoints": args.checkpoints,
                "latency_ungraphed": lat,
                "results": results,
            },
            indent=2,
        )
    )
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
