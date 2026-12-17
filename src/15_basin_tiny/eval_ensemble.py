"""Unified Ensemble & Fair-TTA Evaluator for BasinNext (V1/V2/V3, 1..N checkpoints <= 30M total).

Supports:
  - Single model or multi-checkpoint ensemble (e.g., p=16 + p=8 totaling <= 30.0M params)
  - Fair test-time views: mirror, trend_diff, recent_crop (for L >= 1024)
  - Exact combined un-graphed single-request latency measurement (L256 & L1024)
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

from eval_v4 import guarded_all, load_basin_next_checkpoint, predict_batch, score_subset  # noqa: E402
from model import count_parameters  # noqa: E402
from nasa_cases import load_cases  # noqa: E402
from nasa_scoring import score_model  # noqa: E402


@torch.inference_mode()
def predict_ensemble_batch(
    models: list[torch.nn.Module],
    weights: list[float],
    ctx_np: np.ndarray,
    cov_np: np.ndarray | None,
    device: torch.device,
    *,
    mirror: bool = True,
    trend_diff: bool = False,
    recent_crop_w: float = 0.0,
    nocov_w: float = 0.0,
    agg: str = "mean",
) -> np.ndarray:
    """Return ensemble quantiles (B, 9, 112) float32."""
    w_arr = np.asarray(weights, dtype=np.float32)
    w_arr = w_arr / w_arr.sum()
    preds_list = []
    for m in models:
        q = predict_batch(
            m, ctx_np, cov_np, device, mirror=mirror, trend_diff=trend_diff
        )
        if recent_crop_w > 0.0 and ctx_np.shape[-1] >= 1024:
            crop_len = 512
            q_crop = predict_batch(
                m,
                ctx_np[..., -crop_len:],
                cov_np[..., -crop_len:] if cov_np is not None else None,
                device,
                mirror=mirror,
                trend_diff=False,
            )
            q = (1.0 - recent_crop_w) * q + recent_crop_w * q_crop
        if nocov_w > 0.0 and cov_np is not None:
            q_nc = predict_batch(
                m, ctx_np, None, device, mirror=mirror, trend_diff=False
            )
            q = (1.0 - nocov_w) * q + nocov_w * q_nc
        preds_list.append(q)

    if len(preds_list) == 1:
        return preds_list[0]
    stacked = np.stack(preds_list, axis=0)  # (M, B, 9, 112)
    if agg == "median":
        return np.median(stacked, axis=0).astype(np.float32)
    return np.tensordot(w_arr, stacked, axes=([0], [0])).astype(np.float32)


@torch.inference_mode()
def benchmark_ensemble_latency_ungraphed(
    models: list[torch.nn.Module],
    weights: list[float],
    device: torch.device,
    *,
    mirror: bool = True,
    recent_crop_w: float = 0.0,
    nocov_w: float = 0.0,
) -> dict[str, float]:
    """Measure exact combined single-request latency WITHOUT CUDA graphs."""
    results = {}
    for length in (256, 1024):
        x = np.random.randn(1, 1, length).astype(np.float32)
        cov = np.random.randn(1, 3, length).astype(np.float32)
        for _ in range(12):
            _ = predict_ensemble_batch(
                models,
                weights,
                x,
                cov,
                device,
                mirror=mirror,
                trend_diff=False,
                recent_crop_w=recent_crop_w,
                nocov_w=nocov_w,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = predict_ensemble_batch(
                models,
                weights,
                x,
                cov,
                device,
                mirror=mirror,
                trend_diff=False,
                recent_crop_w=recent_crop_w,
                nocov_w=nocov_w,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        results[f"L{length}_ms"] = round(float(np.median(times)), 2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--weights", default=None, help="Comma-separated ensemble weights")
    ap.add_argument("--mirror", action="store_true", default=True)
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--trend-diff", action="store_true")
    ap.add_argument("--recent-crop-w", type=float, default=0.0)
    ap.add_argument("--nocov-w", type=float, default=0.0)
    ap.add_argument("--agg", default="mean", choices=["mean", "median"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    total_params = 0
    for p in args.checkpoints:
        m, _ = load_basin_next_checkpoint(p, device)
        np_ = count_parameters(m)
        total_params += np_
        print(f"Loaded {p} | params={np_:,} ({np_ / 1e6:.2f}M)", flush=True)
        models.append(m)
    print(
        f"TOTAL ENSEMBLE PARAMS: {total_params:,} ({total_params / 1e6:.2f}M)",
        flush=True,
    )

    weights = (
        [float(x) for x in args.weights.split(",")]
        if args.weights
        else [1.0] * len(models)
    )
    assert len(weights) == len(models)  # nosec B101 - shape and argument checks during research runs

    cases, _ = load_cases(ROOT / "data/05_benchmarks/development_v4")
    v4_meta = pd.read_parquet(
        ROOT / "results/model/dataset_similarity/development_v4/development_v4.parquet"
    )
    split = json.loads((ROOT / "experiments/neon/real_source_split.json").read_text())
    unseen_set = set(split["unseen_sources"])
    unseen_mask = (
        (cases["source"] if "source" in cases.columns else v4_meta["source"])
        .isin(unseen_set)
        .to_numpy()
    )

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

    groups = cases.groupby([lengths, counts]).indices
    preds = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
    t0 = time.time()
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
                mirror=args.mirror,
                trend_diff=args.trend_diff,
                recent_crop_w=args.recent_crop_w,
                nocov_w=args.nocov_w,
                agg=args.agg,
            )
    elapsed = time.time() - t0
    q_g = guarded_all(preds, contexts)
    full_s = score_subset(cases, q_g, naive_df, mask=None)
    unseen_s = score_subset(cases, q_g, naive_df, mask=unseen_mask)
    lat = benchmark_ensemble_latency_ungraphed(
        models,
        weights,
        device,
        mirror=args.mirror,
        recent_crop_w=args.recent_crop_w,
        nocov_w=args.nocov_w,
    )
    print(f"\nEvaluated in {elapsed:.1f}s | Ungraphed latency: {lat}")
    print(
        f"FULL:     nMASE={full_s['nMASE']:.4f} | nCRPS={full_s['nCRPS']:.4f} | med={full_s['median_case']:.4f} | act11={full_s['active11_nMASE']:.4f}\n"
        f"UNSEEN20: nMASE={unseen_s['nMASE']:.4f} | nCRPS={unseen_s['nCRPS']:.4f} | med={unseen_s['median_case']:.4f} | act11={unseen_s['active11_nMASE']:.4f}"
    )
    if args.save:
        np.savez(args.save, quantiles=q_g, raw=preds, case=cases["case"].to_numpy())
        print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
