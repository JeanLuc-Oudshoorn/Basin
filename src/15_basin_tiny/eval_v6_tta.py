"""Model Soup (SWA) + Single-Pass Multi-View Batched TTA Evaluator for BasinNext V6 (<=30M, Fast Un-Graphed).

Zero extra parameters:
  1. Averages EMA weights across saved snapshots (e.g. step 70k, 80k, 90k, 100k) -> Model Soup (SWA).
  2. Packs 4 views into ONE single GPU batch: [+x, -x, +x_recent, -x_recent] (masking oldest `crop_frac`
     with NaN for L >= 256 so all 4 views run in ONE forward pass at ~0-2 ms extra latency!).
  3. Evaluates on Dev Set v4 or NASA Hold-Out AND reports exact un-graphed single-request latency (ms).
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

from eval_nasa import eval_published_small_on_nasa, summarize_nasa  # noqa: E402
from eval_v4 import guarded_all, load_basin_next_checkpoint  # noqa: E402
from model import count_parameters  # noqa: E402
from nasa_cases import load_cases  # noqa: E402
from nasa_scoring import score_model  # noqa: E402


def load_soup_model(ckpt_paths: list[str], device: torch.device):
    """Load 1 checkpoint or average EMA weights across N snapshots (Model Soup / SWA)."""
    model, base_ckpt = load_basin_next_checkpoint(ckpt_paths[0], device)
    if len(ckpt_paths) == 1:
        return model
    sds = []
    for p in ckpt_paths:
        c = torch.load(p, map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
        sds.append(c.get("ema_state_dict") or c["state_dict"])
    avg_sd = {}
    for k in sds[0].keys():
        if sds[0][k].is_floating_point():
            avg_sd[k] = sum(sd[k].float() for sd in sds) / len(sds)
        else:
            avg_sd[k] = sds[0][k]
    model.load_state_dict(avg_sd, strict=True)
    model.eval()
    return model


@torch.inference_mode()
def predict_multiview_single_pass(
    model: torch.nn.Module,
    ctx_np: np.ndarray,
    cov_np: np.ndarray | None,
    device: torch.device,
    *,
    crop_w: float = 0.0,
    crop_frac: float = 0.35,
    use_bf16: bool = True,
) -> np.ndarray:
    """Single-pass batched mirror (2 views) or mirror + recent-crop (4 views) in ONE GPU call!"""
    b, _, l_len = ctx_np.shape
    x = torch.from_numpy(ctx_np).to(device=device, dtype=torch.float32)
    if cov_np is not None:
        cov = torch.from_numpy(cov_np).to(device=device, dtype=torch.float32)
        inp = torch.cat([x, cov], dim=1)
    else:
        inp = x
    v = inp.shape[1]
    roles = torch.zeros(b, v, dtype=torch.long, device=device)
    if v > 1:
        roles[:, 1:] = 1
    vmask = torch.ones(b, v, dtype=torch.bool, device=device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )

    if crop_w > 0.0 and l_len >= 256:
        cut = int(l_len * crop_frac)
        inp_c = inp.clone()
        inp_c[..., :cut] = float("nan")
        inp_4 = torch.cat([inp, -inp, inp_c, -inp_c], dim=0)
        r4 = roles.repeat(4, 1)
        v4 = vmask.repeat(4, 1)
        with amp_ctx:
            q4 = model(inp_4, roles=r4, var_mask=v4)["quantiles"][:, 0]  # (4B, 112, 9)
        q_full = 0.5 * (q4[:b] - q4[b : 2 * b].flip(dims=[-1]))
        q_crop = 0.5 * (q4[2 * b : 3 * b] - q4[3 * b :].flip(dims=[-1]))
        q = (1.0 - crop_w) * q_full + crop_w * q_crop
    else:
        inp_2 = torch.cat([inp, -inp], dim=0)
        with amp_ctx:
            q2 = model(inp_2, roles=roles.repeat(2, 1), var_mask=vmask.repeat(2, 1))[
                "quantiles"
            ][:, 0]
        q = 0.5 * (q2[:b] - q2[b:].flip(dims=[-1]))

    return q.permute(0, 2, 1).float().cpu().numpy()


@torch.inference_mode()
def benchmark_latency_mv(
    model, device, *, crop_w: float = 0.0, crop_frac: float = 0.35
):
    res = {}
    for length in (256, 1024):
        x = np.random.randn(1, 1, length).astype(np.float32)
        cov = np.random.randn(1, 3, length).astype(np.float32)
        for _ in range(15):
            _ = predict_multiview_single_pass(
                model, x, cov, device, crop_w=crop_w, crop_frac=crop_frac
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(60):
            t0 = time.perf_counter()
            _ = predict_multiview_single_pass(
                model, x, cov, device, crop_w=crop_w, crop_frac=crop_frac
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        res[f"L{length}_ms"] = round(float(np.median(ts)), 2)
    return res


@torch.inference_mode()
def _upsample_2x_predict(
    model,
    ctx_np: np.ndarray,
    cov_np: np.ndarray | None,
    device: torch.device,
    use_bf16: bool = True,
) -> np.ndarray:
    """Chronos-3 style 2x context upsampling for short histories (L <= 128):
    Linearly upsamples context 2x -> forecasts 112 half-steps (= 56 true steps) -> appends & forecasts 56 more true steps!"""
    b, _, L = ctx_np.shape
    x = torch.from_numpy(ctx_np).to(device=device, dtype=torch.float32)
    inp = (
        torch.cat(
            [x, torch.from_numpy(cov_np).to(device=device, dtype=torch.float32)], dim=1
        )
        if cov_np is not None
        else x
    )
    v = inp.shape[1]
    roles = torch.zeros(b, v, dtype=torch.long, device=device)
    if v > 1:
        roles[:, 1:] = 1
    vmask = torch.ones(b, v, dtype=torch.bool, device=device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )

    def _up2(t: torch.Tensor) -> torch.Tensor:
        # Linear 2x upsampling preserving NaNs cleanly via midpoint averaging
        mid = 0.5 * (t[..., :-1] + t[..., 1:])
        out = torch.empty(
            t.shape[0], t.shape[1], 2 * t.shape[2] - 1, dtype=t.dtype, device=t.device
        )
        out[..., 0::2] = t
        out[..., 1::2] = mid
        return out

    # Pass 1: 2x upsampled context -> 112 half-steps -> take odd indices [1, 3, ..., 111] = true steps 1..56!
    up1 = _up2(inp)
    up1_2 = torch.cat([up1, -up1], dim=0)
    with amp_ctx:
        q1_all = model(up1_2, roles=roles.repeat(2, 1), var_mask=vmask.repeat(2, 1))[
            "quantiles"
        ]  # (2B, V, 112, 9)
    q1 = 0.5 * (q1_all[:b] - q1_all[b:].flip(dims=[-1]))  # (B, V, 112, 9)
    q1_true = q1[:, :, 1::2, :]  # (B, V, 56, 9)
    med1_true = q1_true[..., 4]  # (B, V, 56)

    # Pass 2: append predicted 56 true steps -> 2x upsample -> take odd indices = true steps 57..112!
    inp2 = torch.cat([inp, med1_true], dim=-1)
    up2 = _up2(inp2)
    up2_2 = torch.cat([up2, -up2], dim=0)
    with amp_ctx:
        q2_all = model(up2_2, roles=roles.repeat(2, 1), var_mask=vmask.repeat(2, 1))[
            "quantiles"
        ][:, 0]  # (2B, 112, 9)
    q2 = 0.5 * (q2_all[:b] - q2_all[b:].flip(dims=[-1]))  # (B, 112, 9)
    q2_true = q2[:, 1::2, :]  # (B, 56, 9)

    q_full = torch.cat([q1_true[:, 0], q2_true], dim=1)  # (B, 112, 9)
    return q_full.permute(0, 2, 1).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "checkpoints",
        nargs="+",
        help="1 checkpoint or multiple snapshots to SWA-average",
    )
    ap.add_argument(
        "--dataset", default="nasa", choices=["nasa", "dev_v4", "val_add_v2"]
    )
    ap.add_argument("--crop-w", type=float, default=0.0)
    ap.add_argument("--crop-frac", type=float, default=0.35)
    ap.add_argument(
        "--upsample-short-w",
        type=float,
        default=0.0,
        help="Blend weight for 2x upsampled forecast on L<=128",
    )
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--include-published", action="store_true")
    ap.add_argument("--tag", default="v8_swa")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_soup_model(args.checkpoints, device)
    n_params = count_parameters(model)
    print(
        f"Loaded SWA/Model ({len(args.checkpoints)} ckpts) | params={n_params:,} ({n_params / 1e6:.2f}M)",
        flush=True,
    )

    if args.dataset == "val_add_v2":
        cases = pd.read_parquet(ROOT / "data/05_benchmarks/val_add_v2/cases.parquet")
    else:
        bench_dir = ROOT / (
            "data/05_benchmarks/NASA_processed"
            if args.dataset == "nasa"
            else "data/05_benchmarks/development_v4"
        )
        cases, _ = load_cases(bench_dir)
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
            q_mv = predict_multiview_single_pass(
                model,
                ctx_b,
                cov_b,
                device,
                crop_w=args.crop_w,
                crop_frac=args.crop_frac,
            )
            if args.upsample_short_w > 0.0 and length <= 128:
                q_up = _upsample_2x_predict(model, ctx_b, cov_b, device)
                q_mv = (
                    1.0 - args.upsample_short_w
                ) * q_mv + args.upsample_short_w * q_up
            preds[part] = q_mv
    q_g = guarded_all(preds, contexts)
    dt = time.time() - t0
    lat = benchmark_latency_mv(
        model, device, crop_w=args.crop_w, crop_frac=args.crop_frac
    )

    results = {"basin_next": summarize_nasa(cases, q_g, naive_df)}
    fr_bn = score_model(cases, q_g, zero)
    base_m = naive_df["mase"].to_numpy()
    ok_b = np.isfinite(fr_bn["mase"].to_numpy()) & np.isfinite(base_m) & (base_m > 0)
    results["basin_next"]["case_geomean"] = float(
        np.exp(
            np.mean(
                np.log(np.maximum(fr_bn["mase"].to_numpy()[ok_b], 1e-6) / base_m[ok_b])
            )
        )
    )
    pub_frames = {}
    if args.include_published and args.dataset == "nasa":
        pub = eval_published_small_on_nasa(
            cases, ROOT / "results/basin_next/nasa_cache"
        )
        for k, q in pub.items():
            results[k] = summarize_nasa(cases, q, naive_df)
            fr_p = score_model(cases, q, zero)
            pub_frames[k] = fr_p
            ok_p = (
                np.isfinite(fr_p["mase"].to_numpy())
                & np.isfinite(base_m)
                & (base_m > 0)
            )
            results[k]["case_geomean"] = float(
                np.exp(
                    np.mean(
                        np.log(
                            np.maximum(fr_p["mase"].to_numpy()[ok_p], 1e-6)
                            / base_m[ok_p]
                        )
                    )
                )
            )
    elif args.include_published and args.dataset == "val_add_v2":
        from eval_val_add_v2 import eval_published_on_val_add_v2

        pub = eval_published_on_val_add_v2(
            cases, ROOT / "results/basin_next/val_add_v2_cache"
        )
        for k, q in pub.items():
            results[k] = summarize_nasa(cases, q, naive_df)
            fr_p = score_model(cases, q, zero)
            pub_frames[k] = fr_p
            ok_p = (
                np.isfinite(fr_p["mase"].to_numpy())
                & np.isfinite(base_m)
                & (base_m > 0)
            )
            results[k]["case_geomean"] = float(
                np.exp(
                    np.mean(
                        np.log(
                            np.maximum(fr_p["mase"].to_numpy()[ok_p], 1e-6)
                            / base_m[ok_p]
                        )
                    )
                )
            )

    print(
        f"\n=== {args.dataset.upper()} [{args.tag}] ({len(cases)} cases, eval={dt:.1f}s) ==="
    )
    print(f"Params: {n_params:,} ({n_params / 1e6:.2f}M) | Ungraphed latency: {lat}")
    ov = {
        k: {
            "nMASE": v["nMASE"],
            "nCRPS": v["nCRPS"],
            "median_case": v["median_case"],
            "case_geomean": v.get("case_geomean", float("nan")),
        }
        for k, v in results.items()
    }
    print(pd.DataFrame(ov).T.round(4).to_string())
    if pub_frames:
        bn_m = fr_bn["mase"].to_numpy()
        for pk, fr_p in pub_frames.items():
            pm = fr_p["mase"].to_numpy()
            ok = np.isfinite(bn_m) & np.isfinite(pm)
            wr = float((bn_m[ok] < pm[ok]).mean() * 100.0)
            print(
                f"  Pairwise Win Rate vs {pk:14s}: {wr:.2f}% ({int((bn_m[ok] < pm[ok]).sum())}/{int(ok.sum())} cases)"
            )
    if "chronos3_tiny" in results and "timestral_28m" in results:
        best_pub = min(
            results["chronos3_tiny"]["nMASE"], results["timestral_28m"]["nMASE"]
        )
        rel_beat = (best_pub - results["basin_next"]["nMASE"]) / best_pub * 100.0
        print(
            f"\n>>> NASA nMASE vs next best published ({best_pub:.4f}): {results['basin_next']['nMASE']:.4f} ({rel_beat:+.2f}% improvement; target >= +10.0%) <<<"
        )
    print("\n=== PER-DATASET nMASE ===")
    print(
        pd.DataFrame({k: v["per_dataset_nMASE"] for k, v in results.items()})
        .round(4)
        .to_string()
    )

    out_json = Path(args.checkpoints[0]).with_suffix(f".{args.dataset}_{args.tag}.json")
    out_json.write_text(
        json.dumps(
            {
                "total_params": n_params,
                "checkpoints": args.checkpoints,
                "latency_ungraphed": lat,
                "results": results,
            },
            indent=2,
        )
    )
    out_npz = Path(args.checkpoints[0]).with_suffix(f".{args.dataset}_{args.tag}.npz")
    np.savez(out_npz, quantiles=q_g, raw=preds, case=cases["case"].to_numpy())
    print(f"Saved {out_json} and {out_npz}")


if __name__ == "__main__":
    main()
