"""Full Parity Evaluator for Basin-215M Checkpoints on val_add_v4, NASA PCoE (14), and OPS (16).

Supports:
  - Native 1-pass mirror symmetry (`--no-up128`) AND exact Basin-Tiny parity (`--up128`: 2x upsampling on L<=128).
  - Diagnostic modes: `fused` (default), `--use-base` (pure Transformer), `--mask-cov` (masked covariates),
    and `--mix-cov` (50/50 blend of cov + masked-cov).
  - Exact per-dataset breakdown, Group A / Group B / weighted `w`, horizon segments (`h=1..16, 17..56, 57..112`),
    and head-to-head Datasets Won against cached 200M/473M competitors.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in (
    "src/18_basin_220m",
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
):
    sys.path.insert(0, str(ROOT / sub))

from eval_utils_220m import guarded_all, summarize_nasa  # noqa: E402
from infer_v9 import predict_v9_batch  # noqa: E402
from model_220m import Basin220M, Basin220MConfig, count_parameters  # noqa: E402
from nasa_scoring import score_model  # noqa: E402

BENCH_PATHS = {
    "val4": ROOT / "data/05_benchmarks/val_add_v4",
    "val5": ROOT / "data/05_benchmarks/val_add_v5",
    "nasa": ROOT / "data/05_benchmarks/NASA_processed",
    "ops": ROOT / "data/05_benchmarks/OPS_processed",
}


def geometric_mean(values) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr))))


def load_basin_215m(ckpt_path: Path, device: torch.device) -> tuple[Basin220M, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # nosec B614
    cfg_dict = ckpt["config"]
    valid_fields = set(Basin220MConfig.__dataclass_fields__.keys())
    cfg = Basin220MConfig(**{k: v for k, v in cfg_dict.items() if k in valid_fields})
    model = Basin220M(cfg, grad_checkpoint=False).to(device)
    sd = ckpt.get("ema_state_dict") or ckpt["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, ckpt


@torch.inference_mode()
def predict_cases(
    model: Basin220M,
    cases: pd.DataFrame,
    device: torch.device,
    *,
    batch_size: int = 16,
    up128: bool = True,
    upsample_w: float = 0.50,
    upsample_one_call: bool = False,
    repeat_factor: int = 1,
    repeat_max_len: int = 1024,
    repeat_blend_w: float = 1.0,
    lin_factor: int = 1,
    lin_max_len: int = 1024,
    lin_blend_w: float = 1.0,
    use_base: bool = False,
    mask_cov: bool = False,
) -> np.ndarray:
    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    groups = cases.groupby([lengths, counts]).indices

    preds = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
    for (ln, cn), mem in sorted(groups.items()):
        bs = max(4, batch_size // 2) if (ln >= 1024 or cn >= 4) else batch_size
        for s0 in range(0, len(mem), bs):
            pt = mem[s0 : s0 + bs]
            b_sz = len(pt)
            cb = np.stack([np.asarray(values[i][:ln], dtype=np.float32) for i in pt])[
                :, None, :
            ]
            if cn > 0:
                if mask_cov:
                    kv = np.full((b_sz, cn, ln), np.nan, dtype=np.float32)
                    vm = np.zeros((b_sz, 1 + cn), dtype=bool)
                    vm[:, 0] = True
                else:
                    kv = np.stack(
                        [
                            np.asarray(cov_values[i], dtype=np.float32).reshape(cn, ln)
                            for i in pt
                        ]
                    )
                    vm = np.ones((b_sz, 1 + cn), dtype=bool)
            else:
                # Exact Basin-Tiny univariate padding parity: 1 masked NaN covariate row
                kv = np.full((b_sz, 1, ln), np.nan, dtype=np.float32)
                vm = np.zeros((b_sz, 2), dtype=bool)
                vm[:, 0] = True

            preds[pt] = predict_v9_batch(
                model,
                cb,
                kv,
                device,
                upsample_max_len=(128 if up128 else 0),
                upsample_w=upsample_w,
                upsample_one_call=upsample_one_call,
                repeat_factor=repeat_factor,
                repeat_max_len=repeat_max_len,
                repeat_blend_w=repeat_blend_w,
                lin_factor=lin_factor,
                lin_max_len=lin_max_len,
                lin_blend_w=lin_blend_w,
                use_base=use_base,
                use_bf16=False,
                var_mask_np=vm,
            )
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", default="val5", choices=["val4", "val5", "nasa", "ops"])
    ap.add_argument("--bench-dir", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--up128", action="store_true", default=True)
    ap.add_argument("--no-up128", dest="up128", action="store_false")
    ap.add_argument("--upsample-w", type=float, default=0.50)
    ap.add_argument(
        "--upsample-one-call",
        action="store_true",
        help="Single-call left-padded up128 (zero covariate rollout)",
    )
    ap.add_argument(
        "--repeat-factor",
        type=int,
        default=1,
        help="Chronos-3-style repeat_interleave factor (1, 2, or 4)",
    )
    ap.add_argument("--repeat-max-len", type=int, default=1024)
    ap.add_argument("--repeat-blend-w", type=float, default=1.0)
    ap.add_argument(
        "--lin-factor",
        type=int,
        default=1,
        help="Smooth linear-interpolated multi-scale factor (1, 2, or 4)",
    )
    ap.add_argument("--lin-max-len", type=int, default=1024)
    ap.add_argument("--lin-blend-w", type=float, default=1.0)
    ap.add_argument("--use-base", action="store_true")
    ap.add_argument("--mask-cov", action="store_true")
    ap.add_argument(
        "--mix-cov", action="store_true", help="50/50 blend of cov and mask-cov"
    )
    ap.add_argument(
        "--compare-json",
        default="",
        help="Optional competitors_200m_summary.json for val4 dataset-win audit",
    )
    ap.add_argument("--save-npz", default="")
    ap.add_argument("--save-json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    model, ckpt = load_basin_215m(Path(args.ckpt), device)
    print(
        f"Loaded {args.ckpt} | version={ckpt.get('model_version')} step={ckpt.get('step')} "
        f"orig={ckpt.get('origins_seen', 0) / 1e6:.2f}M | params={count_parameters(model) / 1e6:.2f}M | "
        f"bench={args.bench} up128={args.up128} base={args.use_base} mask_cov={args.mask_cov} mix={args.mix_cov}",
        flush=True,
    )

    bdir = Path(args.bench_dir) if args.bench_dir else BENCH_PATHS[args.bench]
    cases = pd.read_parquet(bdir / "cases.parquet")
    contexts = [
        np.asarray(v, dtype=np.float32)[:n]
        for v, n in zip(cases["values"], cases["context_length"])
    ]
    last = np.array([c[-1] for c in contexts])
    naive_df = score_model(
        cases,
        np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
        np.zeros(len(cases)),
    )

    if args.mix_cov:
        p_cov = predict_cases(
            model,
            cases,
            device,
            batch_size=args.batch_size,
            up128=args.up128,
            upsample_w=args.upsample_w,
            upsample_one_call=args.upsample_one_call,
            repeat_factor=args.repeat_factor,
            repeat_max_len=args.repeat_max_len,
            repeat_blend_w=args.repeat_blend_w,
            lin_factor=args.lin_factor,
            lin_max_len=args.lin_max_len,
            lin_blend_w=args.lin_blend_w,
            use_base=args.use_base,
            mask_cov=False,
        )
        p_msk = predict_cases(
            model,
            cases,
            device,
            batch_size=args.batch_size,
            up128=args.up128,
            upsample_w=args.upsample_w,
            upsample_one_call=args.upsample_one_call,
            repeat_factor=args.repeat_factor,
            repeat_max_len=args.repeat_max_len,
            repeat_blend_w=args.repeat_blend_w,
            lin_factor=args.lin_factor,
            lin_max_len=args.lin_max_len,
            lin_blend_w=args.lin_blend_w,
            use_base=args.use_base,
            mask_cov=True,
        )
        preds_raw = 0.5 * (p_cov + p_msk)
    else:
        preds_raw = predict_cases(
            model,
            cases,
            device,
            batch_size=args.batch_size,
            up128=args.up128,
            upsample_w=args.upsample_w,
            upsample_one_call=args.upsample_one_call,
            repeat_factor=args.repeat_factor,
            repeat_max_len=args.repeat_max_len,
            repeat_blend_w=args.repeat_blend_w,
            lin_factor=args.lin_factor,
            lin_max_len=args.lin_max_len,
            lin_blend_w=args.lin_blend_w,
            use_base=args.use_base,
            mask_cov=args.mask_cov,
        )

    preds = guarded_all(preds_raw, contexts)
    rep = summarize_nasa(cases, preds, naive_df)
    per_m = rep["per_dataset_nMASE"]
    per_c = rep.get("per_dataset_nCRPS", {})

    if args.bench in ("val4", "val5") and (bdir / "sources.json").exists():
        sources_meta = json.loads((bdir / "sources.json").read_text(encoding="utf-8"))
        grp_a = [k for k, v in sources_meta.items() if v["pair"] is None and k in per_m]
        grp_b = [
            k for k, v in sources_meta.items() if v["pair"] is not None and k in per_m
        ]
        ws = np.array([sources_meta[k]["weight"] for k in per_m], dtype=np.float64)
        rep["nMASE_all14"] = float(rep["nMASE"])
        rep["nMASE_w"] = float(
            np.exp((ws * np.log([per_m[k] for k in per_m])).sum() / ws.sum())
        )
        rep["nMASE_groupA"] = geometric_mean(per_m[k] for k in grp_a)
        rep["nMASE_groupB"] = geometric_mean(per_m[k] for k in grp_b)
        extra = ""
        if "alfa" in per_m:
            rep["nMASE_alfa"] = float(per_m["alfa"])
            rep["nMASE_all14_v4"] = geometric_mean(
                per_m[k] for k in per_m if k != "alfa"
            )
            rep["nMASE_groupB6"] = geometric_mean(
                per_m[k] for k in grp_b if k != "alfa"
            )
            extra = f" (v4={rep['nMASE_all14_v4']:.4f}, B6={rep['nMASE_groupB6']:.4f}, alfa={rep['nMASE_alfa']:.4f})"
        print(
            f"\n[{args.bench.upper()}] all={rep['nMASE_all14']:.4f} | w={rep['nMASE_w']:.4f} | "
            f"GroupA({len(grp_a)})={rep['nMASE_groupA']:.4f} | GroupB({len(grp_b)})={rep['nMASE_groupB']:.4f}{extra} | "
            f"nCRPS={rep['nCRPS']:.4f} | med={rep['median_case']:.4f} | dt={time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    else:
        print(
            f"\n[{args.bench.upper()}] nMASE={rep['nMASE']:.4f} | nCRPS={rep['nCRPS']:.4f} | "
            f"med={rep['median_case']:.4f} | dt={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    print(f"\n{'dataset':26s} {'nMASE':>8s} {'nCRPS':>8s}")
    for k in sorted(per_m):
        print(f"{k:26s} {per_m[k]:8.4f} {per_c.get(k, float('nan')):8.4f}")

    if args.compare_json and Path(args.compare_json).exists():
        comp = json.loads(Path(args.compare_json).read_text(encoding="utf-8"))
        wins = 0
        print("\nHead-to-head vs cached 200M+ competitors:")
        for ds in sorted(per_m):
            best_comp = min(
                v["per_dataset_nMASE"][ds]
                for v in comp.values()
                if ds in v.get("per_dataset_nMASE", {})
            )
            if per_m[ds] < best_comp:
                wins += 1
        print(
            f"  Datasets beaten vs ALL 6 larger published models (156M-473M): {wins}/{len(per_m)}"
        )

    if args.save_npz:
        Path(args.save_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_npz, quantiles=preds.astype(np.float32))
    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
