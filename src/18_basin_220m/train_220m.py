"""GPU-Saturated Trainer for Basin-220M (RunPod & Local).

Key upgrades over Basin-Tiny's `train_v9.py`:
  1. Zero-sync training loop (0 `.item()` calls per step; logs transfer to CPU once per `--log-every`).
  2. `torch.compile`-clean 220M backbone + FP32-backward multi-origin `asinh` loss + fused `FastEMA`.
  3. Fixed `(L_bucket, V_bucket)` batch shapes (`V in {1, 3, 6}`) -> 0 recompiles after warmup.
  4. Fast memmap + CDF `searchsorted` + C-speed `scipy.signal.lfilter` data pipeline (`data_220m.py`).
  5. WSD (Warmup-Stable-Decay) LR schedule so architecture/data trials compare apples-to-apples at
     constant peak LR and can be cut early via 2-point log-linear trajectory extrapolation!
  6. Periodic evaluation on ALL 14 unseen sources of `val_add_v4` (`all14`, `w`, `Group A`, `Group B`).
  7. Built-in `--bench-steps N` mode to measure real end-to-end GPU utilization & $/M-origins on RunPod.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
for sub in (
    "src/18_basin_220m",
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
):
    sys.path.insert(0, str(ROOT / sub))

from data_220m import (  # noqa: E402
    ALL_LENGTH_BUCKETS,
    ALL_LENGTH_PROBS,
    BIDIR_LENGTH_BUCKETS,
    BIDIR_LENGTH_PROBS,
    LENGTH_BUCKETS,
    LENGTH_PROBS,
    ORIGIN_POOLS_P16,
    ORIGIN_POOLS_P32,
    V_BUCKETS,
    FastRealPool,
    FixedBucketOperationalDataset,
    KDBucketSampler,
)
from eval_utils_220m import guarded_all, summarize_nasa  # noqa: E402
from model_220m import (  # noqa: E402
    Basin220M,
    Basin220MConfig,
    FastEMA,
    FastMultiOriginLoss,
    count_parameters,
    make_param_groups,
)
from nasa_scoring import score_model  # noqa: E402


def lr_schedule(
    step: int,
    total_steps: int,
    warmup: int,
    max_lr: float,
    min_lr: float,
    mode: str = "wsd",
    decay_frac: float = 0.20,
) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    if mode == "cosine":
        prog = min(max((step - warmup) / max(1, total_steps - warmup), 0.0), 1.0)
        return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
    # WSD: Warmup -> Stable Plateau -> Cosine Decay tail (last `decay_frac` of steps)
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup, total_steps - decay_steps)
    if step < decay_start:
        return max_lr
    prog = min(max((step - decay_start) / max(1, total_steps - decay_start), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def geometric_mean(values) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr))))


@torch.inference_mode()
def eval_val4_fast(
    model: Basin220M,
    cases: pd.DataFrame,
    contexts: list[np.ndarray],
    naive_df: pd.DataFrame,
    sources_meta: dict,
    device: torch.device,
    batch_size: int = 16,
    use_bf16: bool = True,
) -> tuple[dict, dict]:
    """Evaluate FUSED and BASE on all 14 sources of `val_add_v4` (3,058 cases) with batched mirror symmetry."""
    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    groups = cases.groupby([lengths, counts]).indices

    p_f = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
    p_b = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)

    amp_ctx = torch.amp.autocast(
        "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and use_bf16)
    )
    for (ln, cn), mem in sorted(groups.items()):
        bs = max(4, batch_size // 2) if (ln >= 1024 or cn >= 4) else batch_size
        for s0 in range(0, len(mem), bs):
            pt = mem[s0 : s0 + bs]
            cb = np.stack([np.asarray(values[i][:ln], dtype=np.float32) for i in pt])[
                :, None, :
            ]
            x = torch.from_numpy(cb).to(device)
            if cn > 0:
                kv = np.stack(
                    [
                        np.asarray(cov_values[i], dtype=np.float32).reshape(cn, ln)
                        for i in pt
                    ]
                )
                inp = torch.cat([x, torch.from_numpy(kv).to(device)], dim=1)
                b_sz, v_sz = inp.shape[0], inp.shape[1]
                roles = torch.ones(b_sz, v_sz, dtype=torch.long, device=device)
                roles[:, 0] = 0
                vm = torch.ones(b_sz, v_sz, dtype=torch.bool, device=device)
            else:
                # Univariate padded with 1 masked NaN covariate row (exact Basin-Tiny parity!)
                inp = torch.cat([x, torch.full_like(x, float("nan"))], dim=1)
                b_sz, v_sz = inp.shape[0], 2
                roles = torch.tensor([[0, 1]], dtype=torch.long, device=device).expand(
                    b_sz, 2
                )
                vm = torch.tensor(
                    [[True, False]], dtype=torch.bool, device=device
                ).expand(b_sz, 2)

            inp2 = torch.cat([inp, -inp], dim=0)
            with amp_ctx:
                # Run uncompiled core at eval to avoid compiling variable eval shapes!
                saved_u = model.use_compiled
                model.use_compiled = False
                try:
                    o2 = model(
                        inp2,
                        roles=roles.repeat(2, 1),
                        var_mask=vm.repeat(2, 1),
                        return_raw=True,
                    )
                finally:
                    model.use_compiled = saved_u
            qf = 0.5 * (
                o2["quantiles"][:b_sz, 0] - o2["quantiles"][b_sz:, 0].flip(dims=[-1])
            )
            qb = 0.5 * (
                o2["base_quantiles"][:b_sz, 0]
                - o2["base_quantiles"][b_sz:, 0].flip(dims=[-1])
            )
            p_f[pt] = qf.permute(0, 2, 1).float().cpu().numpy()
            p_b[pt] = qb.permute(0, 2, 1).float().cpu().numpy()

    def _pack(preds):
        q_g = guarded_all(preds, contexts)
        rep = summarize_nasa(cases, q_g, naive_df)
        per_m = rep["per_dataset_nMASE"]
        grp_a = [k for k, v in sources_meta.items() if v["pair"] is None and k in per_m]
        grp_b = [
            k for k, v in sources_meta.items() if v["pair"] is not None and k in per_m
        ]
        ws = np.array([sources_meta[k]["weight"] for k in per_m], dtype=np.float64)
        rep["n_sources"] = len(per_m)
        rep["nMASE_all14"] = float(rep["nMASE"])
        rep["nMASE_arith14"] = float(np.mean(list(per_m.values())))
        rep["nMASE_w"] = float(
            np.exp((ws * np.log([per_m[k] for k in per_m])).sum() / ws.sum())
        )
        rep["nMASE_groupA"] = geometric_mean(per_m[k] for k in grp_a)
        rep["nMASE_groupB"] = geometric_mean(per_m[k] for k in grp_b)
        if "alfa" in per_m:
            non_alfa = [k for k in per_m if k != "alfa"]
            grp_b6 = [k for k in grp_b if k != "alfa"]
            rep["nMASE_alfa"] = float(per_m["alfa"])
            rep["nMASE_all14_v4"] = geometric_mean(per_m[k] for k in non_alfa)
            rep["nMASE_groupB6"] = geometric_mean(per_m[k] for k in grp_b6)
        # Zero-leakage diagnostic slices on val_add_v5 (calm32<0.05, h=1..16, |zL|>=2.5, L>=1024)
        ds_arr = cases["dataset"].to_numpy()
        nv_m = naive_df["mase"].to_numpy()
        m_full = np.full(len(cases), np.nan, dtype=np.float64)
        m_h16 = np.full(len(cases), np.nan, dtype=np.float64)
        nv_h16 = np.full(len(cases), np.nan, dtype=np.float64)
        calm_m = np.zeros(len(cases), dtype=bool)
        hiz_m = np.zeros(len(cases), dtype=bool)
        for i in range(len(cases)):
            ln = int(lengths[i])
            v_arr = np.asarray(values[i], dtype=np.float64)
            c, f = v_arr[:ln], v_arr[ln : ln + 112]
            sc = float(np.mean(np.abs(np.diff(c))))
            if sc > 0 and np.isfinite(sc):
                ae = np.abs(q_g[i, 4].astype(np.float64) - f)
                m_full[i] = float(np.nanmean(ae) / sc)
                m_h16[i] = float(np.nanmean(ae[:16]) / sc)
                nv_h16[i] = float(np.nanmean(np.abs(f[:16] - c[-1])) / sc)
            fin = c[np.isfinite(c)]
            if len(fin) >= 8:
                sd = max(float(np.std(fin)), 1e-12)
                c32 = c[-min(32, ln) :]
                calm_m[i] = (float(np.nanstd(c32)) / sd) < 0.05
                hiz_m[i] = abs(float(fin[-1] - np.mean(fin)) / sd) >= 2.5

        def _gm_slice(ma, na, sm):
            rs = []
            for ds in sorted(per_m):
                ok = sm & (ds_arr == ds) & np.isfinite(ma) & np.isfinite(na) & (na > 0)
                if ok.sum() >= 3:
                    rs.append(float(ma[ok].mean() / na[ok].mean()))
            return geometric_mean(rs) if rs else float("nan")

        rep["nMASE_calm32"] = _gm_slice(m_full, nv_m, calm_m)
        rep["nMASE_h16"] = _gm_slice(m_h16, nv_h16, np.ones(len(cases), dtype=bool))
        rep["nMASE_hiZ"] = _gm_slice(m_full, nv_m, hiz_m)
        rep["nMASE_L1k"] = _gm_slice(m_full, nv_m, lengths >= 1024)
        return rep

    return _pack(p_f), _pack(p_b)


def project_log_linear(
    history: list[tuple[float, float]], target_origins_m: float
) -> tuple[float, float] | None:
    """2-to-N point log-linear extrapolation V(N) = a + b * ln(N); returns (projected_val, log_slope_b)."""
    if len(history) < 2:
        return None
    xs = np.log(np.array([h[0] for h in history], dtype=np.float64))
    ys = np.array([h[1] for h in history], dtype=np.float64)
    coef = np.polyfit(xs, ys, 1)
    return float(np.polyval(coef, math.log(target_origins_m))), float(coef[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "results/basin_220m"))
    ap.add_argument(
        "--real-pool-dir", default=str(ROOT / "data/02_processed/basin_220m_real")
    )
    ap.add_argument("--scm-pool-dir", default=str(ROOT / "data/02_processed/neon_scm"))
    ap.add_argument(
        "--synth-v2-pool-dir",
        default="",
        help="Optional Top-5% descriptor-matched synth_ops_v2 pool dir",
    )
    ap.add_argument(
        "--kd-dir", default="", help="Optional 5-teacher truth-gated KD shard directory"
    )
    ap.add_argument(
        "--kd-batch-prob",
        type=float,
        default=0.0,
        help="Prob of drawing a static-(L,V) KD microbatch",
    )
    ap.add_argument(
        "--kd-batch-prob-end",
        type=float,
        default=-1.0,
        help="Optional final KD batch prob at end of WSD decay (-1=constant)",
    )
    ap.add_argument(
        "--kd-weight",
        type=float,
        default=0.45,
        help="Blend weight of truth-gated 5-teacher KD loss on KD batches",
    )
    ap.add_argument("--val4-dir", default=str(ROOT / "data/05_benchmarks/val_add_v4"))
    # Architecture (default ~215M balanced proportional scale: d=896, h=14, L=16, ff=2560, ge=2)
    ap.add_argument("--d-model", type=int, default=896)
    ap.add_argument("--num-heads", type=int, default=14)
    ap.add_argument("--d-ff", type=int, default=2560)
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--group-every", type=int, default=2)
    ap.add_argument("--patch-size", type=int, default=32)
    ap.add_argument("--max-context-len", type=int, default=2048)
    ap.add_argument(
        "--max-output-patches",
        type=int,
        default=0,
        help=">0 enables native 2x/4x multi-horizon (e.g. 28 -> H=448)",
    )
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--analog-dropout", type=float, default=0.50)
    ap.add_argument("--no-surgical-copy", action="store_true")
    ap.add_argument(
        "--use-logv-self-bias",
        action="store_true",
        help="Scale-invariant Log-V target self-attention bias in cross-variate layers",
    )
    ap.add_argument("--self-bias-floor", type=float, default=0.0)
    ap.add_argument("--logv-bias-scale", type=float, default=1.0)
    ap.add_argument(
        "--use-dec-cov-iso",
        action="store_true",
        help="Isolate variates in decoder cross-variate attention (encoder-only cov mixing)",
    )
    ap.add_argument(
        "--use-dec-self-bias",
        action="store_true",
        help="Learnable per-head decoder self-bias (unlocks decoder cross-variate attention smoothly)",
    )
    ap.add_argument(
        "--dec-self-bias-init",
        type=float,
        default=1.2,
        help="Initial value of learnable dec_self_bias (1.2 default, 3.5 safe high-floor v9)",
    )
    ap.add_argument(
        "--kd-near-boost",
        type=float,
        default=0.65,
        help="Near-horizon exponential boost on KD loss (0.65 v8, 0.15 flat v9)",
    )
    ap.add_argument(
        "--kd-per-sample-gate",
        action="store_true",
        help="Scale batch KD weight by mean(g_kd) so g_kd=0 high-sigma rows get 100% GT!",
    )
    ap.add_argument(
        "--kd-no-jac",
        action="store_true",
        help="Disable cosh(z) Jacobian weighting on KD loss (keep pure GT Jacobian only)",
    )
    ap.add_argument(
        "--use-causal-conv-stem",
        action="store_true",
        help="Add strictly causal k=3/7 Conv1d stem before patch projection",
    )
    ap.add_argument(
        "--use-multiscale-conv-stem",
        action="store_true",
        help="Add zero-init k=15/31 Conv1d branches to conv_stem for T=4..36 cycles",
    )
    ap.add_argument(
        "--use-lag-group-attn",
        action="store_true",
        help="Add zero-init causal 1-patch & 2-patch cross-variate lag SDPA in group_attn",
    )
    ap.add_argument(
        "--use-last-patch-skip",
        action="store_true",
        help="Project origin's last encoded patch directly into future queries (sharpens h=1..16)",
    )
    ap.add_argument(
        "--use-local-boundary-head",
        action="store_true",
        help="Add scale-decoupled LocalBoundaryHead for h=1..32 in exact local step-scale units",
    )
    ap.add_argument(
        "--use-bidirectional-global",
        action="store_true",
        help="Full-context global InstanceNorm + bidirectional encoder + full-context SeriesPhase (single-origin)",
    )
    ap.add_argument(
        "--near16-weight",
        type=float,
        default=0.0,
        help="Weight of local-step-scale normalized h=1..16 boundary loss",
    )
    ap.add_argument(
        "--pinball-jacobian",
        type=float,
        default=0.0,
        help="Exponent of cosh(z) Jacobian weighting on 41-quantile pinball loss (0.0=off, 0.75=v3)",
    )
    ap.add_argument(
        "--rel-crps-mix",
        type=float,
        default=0.0,
        help="Blend share of relative CRPS (crps_z/naive_z) into l_rel (0.0=MASE only, 0.5=50/50)",
    )
    ap.add_argument(
        "--local-head-lr-mult",
        type=float,
        default=1.0,
        help="Optional LR multiplier for local_boundary params (useful on warm-start)",
    )
    ap.add_argument(
        "--dec-sb-lr-mult",
        type=float,
        default=1.0,
        help="Optional LR multiplier for learnable dec_self_bias scalars (e.g. 15.0 for v9)",
    )
    # Optimization & schedule
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument(
        "--bs-1920",
        type=int,
        default=24,
        help="Base microbatch size for L=1920, V=3 (scales automatically for other buckets)",
    )
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--lr-schedule", default="wsd", choices=["wsd", "cosine"])
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument(
        "--near-h-boost",
        type=float,
        default=0.45,
        help="Near-horizon exponential loss weight boost (0.45 v1, 0.15/0.0 balanced)",
    )
    ap.add_argument(
        "--w-smooth-l1",
        type=float,
        default=0.20,
        help="Weight of smooth-boosted median L1 term (0.20 v1, 0.08 balanced)",
    )
    ap.add_argument(
        "--smooth-cap",
        type=float,
        default=4.0,
        help="Max smooth-series multiplier in l_sm (4.0 v1, 2.0 balanced)",
    )
    ap.add_argument(
        "--extrap-cap",
        type=float,
        default=3.5,
        help="Max cosh(z) multiplier in l_sm (3.5 v1, 1.0 disables tilt)",
    )
    ap.add_argument(
        "--w-linear-mase",
        type=float,
        default=0.0,
        help="Weight of exact normalized linear-space sinh(z)/naive_lin loss (GT + KD + dual_cov)",
    )
    ap.add_argument(
        "--linear-z-cap",
        type=float,
        default=4.0,
        help="Asinh clamp cap for linear-space sinh(z) loss (4.0=27sigma, 5.5=122sigma)",
    )
    ap.add_argument(
        "--dual-cov-prob",
        type=float,
        default=0.0,
        help="Prob of online covariate-regret hedging pass on multivariate batches",
    )
    ap.add_argument(
        "--dual-cov-weight",
        type=float,
        default=0.35,
        help="Weight of conditional covariate-regret hinge penalty",
    )
    # Data mix
    ap.add_argument(
        "--all-lengths",
        action="store_true",
        help="Train on all 5 buckets L in {128, 256, 512, 1024, 1920} (fixes short-L SurgicalCopyTrend OOD)",
    )
    ap.add_argument("--real-share", type=float, default=0.48)
    ap.add_argument("--kernel-share", type=float, default=0.20)
    ap.add_argument("--scm-share", type=float, default=0.14)
    ap.add_argument(
        "--rough-share",
        type=float,
        default=0.0,
        help="Share of rough/dynamic/bursty operational synthetic telemetry (synth_rough_ops)",
    )
    ap.add_argument(
        "--machinery-share",
        type=float,
        default=0.0,
        help="Share of v8/v9 machinery prior",
    )
    ap.add_argument(
        "--machinery-version",
        type=int,
        default=8,
        help="Machinery generator version (8 or 9)",
    )
    ap.add_argument(
        "--switching-share",
        type=float,
        default=0.0,
        help="Share of periodic switching/PWM/thermal synth_switching prior",
    )
    ap.add_argument(
        "--synth-v2-share",
        type=float,
        default=0.0,
        help="Share of Top-5% descriptor-matched synth_ops_v2 pool",
    )
    ap.add_argument("--battery-cap-share", type=float, default=0.25)
    ap.add_argument(
        "--dynamic-boost",
        type=float,
        default=0.0,
        help="Intrinsic dynamic-regime weighting exp(boost * dynamic_z) in FastRealPool",
    )
    ap.add_argument("--distractor-prob", type=float, default=0.10)
    ap.add_argument("--decoupled-prob", type=float, default=0.08)
    ap.add_argument(
        "--cov-tail-shock-prob",
        type=float,
        default=0.0,
        help="Prob of sudden last-k-step step shock on 1 covariate (target unchanged)",
    )
    ap.add_argument(
        "--zoh-prob",
        type=float,
        default=0.0,
        help="Prob of multi-rate Zero-Order-Hold staircase augmentation",
    )
    ap.add_argument(
        "--multi-scale-prob",
        type=float,
        default=0.0,
        help="Prob of 2x/4x multi-horizon training batches (H=224/448)",
    )
    ap.add_argument(
        "--multi-scale-mode",
        default="linear",
        choices=["linear", "repeat"],
        help="Smooth linear interpolation (recommended) vs repeat_interleave",
    )
    # System / performance
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--use-memmap",
        action="store_true",
        help="Use np.memmap for real/SCM pools (zero worker RAM duplication on local NVMe)",
    )
    ap.add_argument(
        "--compile-mode",
        default="default",
        choices=["default", "reduce-overhead", "none"],
    )
    ap.add_argument(
        "--precision",
        default="bf16",
        choices=["bf16", "tf32", "fp32"],
        help="Compute precision: bf16 AMP, tf32 (full FP32 activations + TF32 Tensor Cores), or pure IEEE fp32",
    )
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument(
        "--save-eval-snaps",
        action="store_true",
        help="Also save ema-only step_XXXX.pt at every eval for SWA/WiSE soup",
    )
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument(
        "--target-origins-m",
        type=float,
        default=60.0,
        help="Target cumulative origins (M) for 215M trajectory projection",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default="")
    ap.add_argument(
        "--allow-partial-init",
        action="store_true",
        help="Allow newly added scalar params (e.g. self_bias) on --init-from",
    )
    ap.add_argument(
        "--backup-dir",
        default="",
        help="Optional persistent backup dir (e.g. Global Volume /data/basin_215m_runs/<name>)",
    )
    ap.add_argument(
        "--bench-steps",
        type=int,
        default=0,
        help="If >0, run N timed training steps + report throughput & exit",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    use_tf32 = args.precision in ("bf16", "tf32")
    use_bf16 = args.precision == "bf16"
    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    torch.backends.cudnn.allow_tf32 = use_tf32
    torch.set_float32_matmul_precision("high" if use_tf32 else "highest")
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.automatic_dynamic_shapes = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.jsonl"

    cfg = Basin220MConfig(
        patch_size=args.patch_size,
        max_context_patches=args.max_context_len // args.patch_size,
        max_output_patches=args.max_output_patches,
        logn_ref_time=float(2048 // args.patch_size),
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        group_every=args.group_every,
        dropout=args.dropout,
        use_surgical_copy=(not args.no_surgical_copy),
        analog_dropout=args.analog_dropout,
        safe_quad_trend=(not args.no_surgical_copy),
        use_logv_self_bias=args.use_logv_self_bias,
        self_bias_floor=args.self_bias_floor,
        logv_bias_scale=args.logv_bias_scale,
        use_dec_cov_iso=args.use_dec_cov_iso,
        use_dec_self_bias=args.use_dec_self_bias,
        dec_self_bias_init=args.dec_self_bias_init,
        use_causal_conv_stem=args.use_causal_conv_stem,
        use_multiscale_conv_stem=args.use_multiscale_conv_stem,
        use_lag_group_attn=args.use_lag_group_attn,
        use_last_patch_skip=args.use_last_patch_skip,
        use_local_boundary_head=args.use_local_boundary_head,
        use_bidirectional_global=args.use_bidirectional_global,
    )
    model = Basin220M(cfg, grad_checkpoint=args.grad_checkpoint).to(device)
    n_params = count_parameters(model)
    print(
        f"=== Basin-215M [{args.name}] | GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} "
        f"| params={n_params:,} ({n_params / 1e6:.2f}M) | p={cfg.patch_size} L={cfg.num_layers} d={cfg.d_model} h={cfg.num_heads} ff={cfg.d_ff} "
        f"| logv={cfg.use_logv_self_bias} dec_iso={cfg.use_dec_cov_iso} conv={cfg.use_causal_conv_stem} lps={cfg.use_last_patch_skip} lbh={cfg.use_local_boundary_head} bidir={cfg.use_bidirectional_global} allL={args.all_lengths} "
        f"| nhb={args.near_h_boost} wsm={args.w_smooth_l1} smcap={args.smooth_cap} excap={args.extrap_cap} n16={args.near16_weight} jac={args.pinball_jacobian} rcm={args.rel_crps_mix} dualcov={args.dual_cov_prob} rough={args.rough_share} dyn={args.dynamic_boost} | prec={args.precision} compile={args.compile_mode} ckpt={args.grad_checkpoint} sched={args.lr_schedule} ===",
        flush=True,
    )

    loss_mod = FastMultiOriginLoss(
        model.dense_levels,
        model.dense_med_idx,
        w_smooth_l1=args.w_smooth_l1,
        smooth_cap=args.smooth_cap,
        extrap_cap=args.extrap_cap,
        near_h_boost=args.near_h_boost,
        near16_weight=args.near16_weight,
        pinball_jacobian=args.pinball_jacobian,
        rel_crps_mix=args.rel_crps_mix,
        w_linear_mase=args.w_linear_mase,
        linear_z_cap=args.linear_z_cap,
    ).to(device)
    if args.compile_mode != "none" and device.type == "cuda":
        model.compile_core(mode=args.compile_mode, dynamic=False)
        loss_fn = torch.compile(loss_mod, mode=args.compile_mode, dynamic=False)
    else:
        loss_fn = loss_mod

    if args.init_from and not args.resume:
        ickpt = torch.load(args.init_from, map_location="cpu", weights_only=False)  # nosec B614
        sd_init = dict(ickpt.get("ema_state_dict") or ickpt["state_dict"])
        fq_key = "core.future_queries"
        if (
            fq_key in sd_init
            and sd_init[fq_key].shape != model.core.future_queries.shape
        ):
            old_fq = sd_init[fq_key]
            new_n, d_m = model.core.future_queries.shape
            old_n = old_fq.shape[0]
            expanded = torch.empty((new_n, d_m), dtype=old_fq.dtype)
            expanded[: min(old_n, new_n)] = old_fq[: min(old_n, new_n)]
            if new_n > old_n:
                g_tmp = torch.Generator().manual_seed(args.seed + 13)
                # Smooth continuation from last trained query + small break-symmetry noise
                expanded[old_n:] = old_fq[-1:].expand(
                    new_n - old_n, d_m
                ) + 0.01 * torch.randn(
                    (new_n - old_n, d_m), generator=g_tmp, dtype=old_fq.dtype
                )
            sd_init[fq_key] = expanded
            print(
                f"  [WARM-START] Expanded {fq_key}: {tuple(old_fq.shape)} -> {tuple(expanded.shape)}",
                flush=True,
            )
        res_ld = model.load_state_dict(sd_init, strict=(not args.allow_partial_init))
        print(
            f"Warm-started from {args.init_from} (step={ickpt.get('step')}, "
            f"missing={res_ld.missing_keys}, unexpected={res_ld.unexpected_keys})",
            flush=True,
        )

    ema = FastEMA(model, decay=args.ema_decay)
    pgroups = make_param_groups(model, args.lr, args.wd)
    lb_ids = (
        {id(p) for n, p in model.named_parameters() if "local_boundary" in n}
        if (args.local_head_lr_mult != 1.0 and cfg.use_local_boundary_head)
        else set()
    )
    sb_ids = (
        {id(p) for n, p in model.named_parameters() if n.endswith("dec_self_bias")}
        if (args.dec_sb_lr_mult != 1.0 and cfg.use_dec_self_bias)
        else set()
    )
    if lb_ids or sb_ids:
        new_pgs = []
        for pg in pgroups:
            main_p = [
                p for p in pg["params"] if id(p) not in lb_ids and id(p) not in sb_ids
            ]
            lb_p = [p for p in pg["params"] if id(p) in lb_ids]
            sb_p = [p for p in pg["params"] if id(p) in sb_ids]
            if main_p:
                new_pgs.append({**pg, "params": main_p, "lr_mult": 1.0})
            if lb_p:
                new_pgs.append(
                    {
                        **pg,
                        "params": lb_p,
                        "lr": pg["lr"] * args.local_head_lr_mult,
                        "lr_mult": args.local_head_lr_mult,
                    }
                )
            if sb_p:
                new_pgs.append(
                    {
                        **pg,
                        "params": sb_p,
                        "lr": pg["lr"] * args.dec_sb_lr_mult,
                        "lr_mult": args.dec_sb_lr_mult,
                    }
                )
        pgroups = new_pgs
    else:
        for pg in pgroups:
            pg["lr_mult"] = 1.0
    opt = torch.optim.AdamW(
        pgroups,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    start_step = 0
    origins_seen = 0
    best_val4 = 1e9
    best_grpB = 1e9
    eval_history: list[tuple[float, float]] = []
    eval_history_base: list[tuple[float, float]] = []

    resume_path = out_dir / "latest.pt"
    if args.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)  # nosec B614
        model.load_state_dict(ckpt["state_dict"], strict=True)
        ema.load_state_dict(ckpt["ema_state_dict"])
        start_step = int(ckpt["step"])
        ema.steps = start_step
        origins_seen = int(ckpt.get("origins_seen", 0))
        if "opt_state_dict" in ckpt:
            opt.load_state_dict(ckpt["opt_state_dict"])
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    if "eval_step" in rec and "val4_fused" in rec.get("report", {}):
                        om = rec["origins"] / 1e6
                        eval_history.append(
                            (om, rec["report"]["val4_fused"]["nMASE_all14"])
                        )
                        eval_history_base.append(
                            (om, rec["report"]["val4_base"]["nMASE_all14"])
                        )
                        best_val4 = min(
                            best_val4, rec["report"]["val4_fused"]["nMASE_all14"]
                        )
                        best_grpB = min(
                            best_grpB, rec["report"]["val4_fused"]["nMASE_groupB"]
                        )
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
        print(
            f"Resumed from step {start_step:,} (origins={origins_seen / 1e6:.2f}M, best_val4={best_val4:.4f})",
            flush=True,
        )

    # Load real & SCM pools
    real_pool = (
        FastRealPool(
            Path(args.real_pool_dir),
            battery_cap_share=args.battery_cap_share,
            dynamic_boost=args.dynamic_boost,
            use_memmap=args.use_memmap,
        )
        if args.real_share > 0 and (Path(args.real_pool_dir) / "real_pool.f32").exists()
        else None
    )
    scm_pool = (
        FastRealPool(
            Path(args.scm_pool_dir),
            meta_name="scm_pool_meta.parquet",
            bin_name="scm_pool.f32",
            battery_cap_share=0.0,
            use_memmap=args.use_memmap,
        )
        if args.scm_share > 0 and (Path(args.scm_pool_dir) / "scm_pool.f32").exists()
        else None
    )
    synth_v2_pool = (
        FastRealPool(
            Path(args.synth_v2_pool_dir),
            meta_name="synth_v2_meta.parquet",
            bin_name="synth_v2_pool.f32",
            battery_cap_share=0.0,
            use_memmap=args.use_memmap,
        )
        if args.synth_v2_pool_dir
        and args.synth_v2_share > 0
        and (Path(args.synth_v2_pool_dir) / "synth_v2_pool.f32").exists()
        else None
    )

    b1920 = args.bs_1920
    bs_map = {
        64: int(b1920 * 3),
        128: int(b1920 * 3),
        256: int(b1920 * 2.5),
        512: int(b1920 * 2),
        1024: int(b1920 * 1.5),
        1920: b1920,
        2048: b1920,
    }
    kd_sampler = (
        KDBucketSampler(
            Path(args.kd_dir), bs_map, patch_size=args.patch_size, seed=args.seed + 555
        )
        if args.kd_dir
        and args.kd_batch_prob > 0.0
        and (Path(args.kd_dir) / "windows_manifest.json").exists()
        else None
    )
    if args.use_bidirectional_global and args.all_lengths:
        l_buckets = BIDIR_LENGTH_BUCKETS
        l_probs = BIDIR_LENGTH_PROBS
    else:
        l_buckets = ALL_LENGTH_BUCKETS if args.all_lengths else LENGTH_BUCKETS
        l_probs = ALL_LENGTH_PROBS if args.all_lengths else LENGTH_PROBS
    ori_pools = ORIGIN_POOLS_P16 if args.patch_size == 16 else ORIGIN_POOLS_P32
    ds = FixedBucketOperationalDataset(
        real_pool,
        scm_pool,
        synth_v2_pool=synth_v2_pool,
        batch_size_by_len=bs_map,
        length_buckets=l_buckets,
        length_probs=l_probs,
        patch_size=args.patch_size,
        real_share=args.real_share,
        kernel_share=args.kernel_share,
        scm_share=args.scm_share,
        rough_share=args.rough_share,
        machinery_share=args.machinery_share,
        machinery_version=args.machinery_version,
        switching_share=args.switching_share,
        synth_v2_share=args.synth_v2_share,
        distractor_prob=args.distractor_prob,
        decoupled_prob=args.decoupled_prob,
        cov_tail_shock_prob=args.cov_tail_shock_prob,
        zoh_prob=args.zoh_prob,
        multi_scale_prob=args.multi_scale_prob,
        multi_scale_mode=args.multi_scale_mode,
        single_origin=args.use_bidirectional_global,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        prefetch_factor=(4 if args.workers > 0 else None),
    )
    it = iter(loader)

    # Load val_add_v4 once (21.9 MB)
    val4_dir = Path(args.val4_dir)
    val4_cases = val4_contexts = val4_naive = val4_sources = None
    if args.bench_steps == 0 and (val4_dir / "cases.parquet").exists():
        val4_cases = pd.read_parquet(val4_dir / "cases.parquet")
        val4_sources = json.loads(
            (val4_dir / "sources.json").read_text(encoding="utf-8")
        )
        val4_contexts = [
            np.asarray(v, dtype=np.float32)[:n]
            for v, n in zip(val4_cases["values"], val4_cases["context_length"])
        ]
        last = np.array([c[-1] for c in val4_contexts])
        val4_naive = score_model(
            val4_cases,
            np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
            np.zeros(len(val4_cases)),
        )

    total_steps = args.bench_steps if args.bench_steps > 0 else args.steps
    decay_start_step = (
        max(args.warmup, args.steps - max(1, int(round(args.steps * args.decay_frac))))
        if args.lr_schedule == "wsd"
        else -1
    )
    pre_decay_saved = (out_dir / "pre_decay.pt").exists()
    model.train()
    if args.compile_mode != "none" and device.type == "cuda":
        # Deterministically warm up & compile all static (L, V, hp) buckets BEFORE training starts
        t_warm = time.perf_counter()
        warm_specs: list[tuple[int, int, int, int]] = []
        for l_b in l_buckets:
            for v_b in V_BUCKETS:
                bs_w = bs_map[l_b] if v_b == 6 else bs_map[l_b] * 2
                warm_specs.append((l_b, v_b, bs_w, cfg.output_patches))
        if args.use_bidirectional_global and args.multi_scale_prob > 0.0:
            for up_f in (2, 4):
                hp_w = (112 * up_f) // args.patch_size
                if args.multi_scale_mode == "linear":
                    orig_ls = (
                        (64, 128, 256, 512, 1024) if up_f == 2 else (64, 128, 256, 512)
                    )
                else:
                    orig_ls = (128, 256, 512, 1024)
                for orig_l in orig_ls:
                    l_eff = orig_l * up_f
                    base_bs = bs_map.get(l_eff, max(4, bs_map[2048] // 2))
                    if up_f == 4 and l_eff >= 2048:
                        base_bs = max(4, base_bs // 2)
                    elif up_f == 2 and l_eff >= 2048:
                        base_bs = max(6, int(base_bs * 0.75))
                    for v_b in V_BUCKETS:
                        bs_w = base_bs if v_b == 6 else base_bs * 2
                        warm_specs.append((l_eff, v_b, bs_w, hp_w))
        for l_b, v_b, bs_w, hp_w in warm_specs:
            ori_w = (
                (l_b // args.patch_size,)
                if args.use_bidirectional_global
                else ori_pools[l_b][0]
            )
            h_w = 112 if hp_w == cfg.output_patches else hp_w * args.patch_size
            ctx_w = torch.randn(bs_w, v_b, l_b, device=device)
            futs_w = torch.randn(bs_w, v_b, len(ori_w), h_w, device=device)
            roles_w = torch.ones(bs_w, v_b, dtype=torch.long, device=device)
            roles_w[:, 0] = 0
            vm_w = torch.ones(bs_w, v_b, dtype=torch.bool, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out_w = model(
                    ctx_w,
                    roles=roles_w,
                    var_mask=vm_w,
                    origins=ori_w,
                    num_output_patches=hp_w,
                    return_raw=False,
                )
                loss_w, _ = loss_fn(out_w, futs_w, roles_w, vm_w)
            loss_w.backward()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        warm_vram = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
        bad_keys = [k for k in model.state_dict().keys() if "_orig_mod" in k]
        if bad_keys:
            raise RuntimeError(
                f"Compiled wrapper leaked into state_dict: {bad_keys[:3]}"
            )
        print(
            f"[WARMUP] Compiled all {len(warm_specs)} static (L, V, hp) buckets in {time.perf_counter() - t_warm:.1f}s "
            f"(peak_vram={warm_vram:.2f}GiB, 0 _orig_mod keys)",
            flush=True,
        )

    metrics_acc = torch.zeros(6, device=device)
    data_wait_s = 0.0
    t_start = time.perf_counter()
    t_window = t_start
    orig_window = 0

    for step in range(start_step + 1, start_step + total_steps + 1):
        cur_lr = lr_schedule(
            step - 1,
            args.steps,
            args.warmup,
            args.lr,
            args.min_lr,
            args.lr_schedule,
            args.decay_frac,
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)
        if (
            args.kd_batch_prob_end >= 0.0
            and decay_start_step > 0
            and step > decay_start_step
        ):
            prog_kd = min(
                1.0, (step - decay_start_step) / max(1, args.steps - decay_start_step)
            )
            cur_kd_prob = args.kd_batch_prob + prog_kd * (
                args.kd_batch_prob_end - args.kd_batch_prob
            )
        else:
            cur_kd_prob = args.kd_batch_prob

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            td0 = time.perf_counter()
            use_kd_mb = kd_sampler is not None and np.random.random() < cur_kd_prob
            if use_kd_mb:
                ctx, futs_all, roles, vmask, origins, q_star, g_kd = (
                    kd_sampler.sample_batch(
                        multi_scale_prob=args.multi_scale_prob,
                        multi_scale_mode=args.multi_scale_mode,
                    )
                )
            else:
                ctx, futs_all, roles, vmask, origins = next(it)
                q_star = g_kd = None
            hp_cur = max(cfg.output_patches, futs_all.shape[-1] // args.patch_size)
            data_wait_s += time.perf_counter() - td0
            n_orig = ctx.shape[0] * len(origins)
            origins_seen += n_orig
            orig_window += n_orig

            ctx = ctx.to(device, non_blocking=True)
            futs_all = futs_all.to(device, non_blocking=True)
            roles = roles.to(device, non_blocking=True)
            vmask = vmask.to(device, non_blocking=True)
            if use_kd_mb:
                q_star = q_star.to(device, non_blocking=True)
                g_kd = g_kd.to(device, non_blocking=True)

            with torch.amp.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and use_bf16),
            ):
                out = model(
                    ctx,
                    roles=roles,
                    var_mask=vmask,
                    origins=origins,
                    num_output_patches=hp_cur,
                    return_raw=False,
                )
                loss, met_gpu = loss_fn(out, futs_all, roles, vmask)
                if use_kd_mb and args.kd_weight > 0.0:
                    # Truth-Gated 5-Elite-Teacher KD with near-horizon boost, bounded Jacobian, & direct near-16 LBH supervision!
                    with torch.no_grad():
                        loc_t = out["anc_loc"][:, 0, -1, None, None]
                        sc_t = out["anc_scale"][:, 0, -1, None, None].clamp_min(1e-12)
                        qt = q_star.transpose(1, 2).double()  # (B, H, 9)
                        z_kd = torch.asinh(
                            ((qt - loc_t) / sc_t).clamp(-1e5, 1e5)
                        ).float()
                        y0 = futs_all[:, 0, -1].double().nan_to_num(0.0)
                        z_true0 = torch.asinh(
                            ((y0 - loc_t[..., 0]) / sc_t[..., 0]).clamp(-1e5, 1e5)
                        ).float()
                        valid0 = torch.isfinite(futs_all[:, 0, -1]).float()
                        naive_z0 = (
                            (
                                (z_true0 - out["z_last"][:, 0, -1, None]).abs() * valid0
                            ).sum(dim=-1)
                            / valid0.sum(dim=-1).clamp_min(1.0)
                        ).clamp_min(0.15)
                        h_kd = z_kd.shape[1]
                        t_kd = torch.arange(h_kd, device=device, dtype=torch.float32)
                        sw_kd = 1.0 + float(args.kd_near_boost) * torch.exp(
                            -t_kd / (14.0 * (float(h_kd) / 112.0))
                        )
                        sw_kd = (sw_kd / sw_kd.mean())[None, :]  # (1, H)
                        if args.pinball_jacobian > 0.0 and not args.kd_no_jac:
                            jac_kd = (
                                torch.cosh(z_true0.clamp(-3.0, 3.0))
                                .clamp_max(args.extrap_cap)
                                .pow(args.pinball_jacobian)
                            )
                            jac_kd = jac_kd / jac_kd.mean().clamp_min(1.0)
                            hw_kd = sw_kd * jac_kd  # (B, H)
                        else:
                            hw_kd = sw_kd.expand(z_kd.shape[0], h_kd)
                        hw_kd_sum = hw_kd.sum(dim=-1).clamp_min(1e-6)
                        # Exact local step-scale u-space targets for h=1..16 (supervises LocalBoundaryHead directly on Q*!)
                        has_loc_kd = (
                            args.near16_weight > 0.0
                            and h_kd >= 16
                            and "anc_s_loc" in out
                            and "anc_last" in out
                        )
                        if has_loc_kd:
                            sl_kd = out["anc_s_loc"][:, 0, -1, None, None].clamp_min(
                                1e-12
                            )
                            al_kd = out["anc_last"][:, 0, -1, None, None]
                            u_kd16 = torch.asinh(
                                ((qt[:, :16, :] - al_kd) / sl_kd).clamp(-1e4, 1e4)
                            ).float()
                            u_tr16 = torch.asinh(
                                ((y0[:, :16] - al_kd[..., 0]) / sl_kd[..., 0]).clamp(
                                    -1e4, 1e4
                                )
                            ).float()
                            nv_u16 = (
                                (u_tr16.abs() * valid0[:, :16]).sum(dim=-1)
                                / valid0[:, :16].sum(dim=-1).clamp_min(1.0)
                            ).clamp_min(0.15)
                            rl_kd = (
                                (
                                    out["anc_s_loc"][:, 0, -1]
                                    / out["anc_scale"][:, 0, -1].clamp_min(1e-12)
                                )
                                .clamp(1e-6, 1.0)
                                .float()
                            )
                            zl_kd = out["z_last"][:, 0, -1].float().clamp(-10.0, 10.0)
                            t16_kd = torch.arange(
                                16, device=device, dtype=torch.float32
                            )
                            sw16_kd = 1.0 + 2.0 * torch.exp(-t16_kd / 4.0)
                            sw16_kd = (sw16_kd / sw16_kd.mean())[None, :]
                        lzc = float(args.linear_z_cap)
                        y_kd_lin = torch.sinh(z_kd.clamp(-lzc, lzc))
                        y_true_lin0 = torch.sinh(z_true0.clamp(-lzc, lzc))
                        y_last_lin0 = torch.sinh(
                            out["z_last"][:, 0, -1].float().clamp(-lzc, lzc)
                        )[:, None]
                        naive_lin0 = (
                            ((y_true_lin0 - y_last_lin0).abs() * valid0).sum(dim=-1)
                            / valid0.sum(dim=-1).clamp_min(1.0)
                        ).clamp_min(0.15)
                        w_kd_s = g_kd.float() * vmask[:, 0].float()
                        w_kd_sum = w_kd_s.sum().clamp_min(1e-6)

                    def _kd_loss_41(z_pred_41: torch.Tensor) -> torch.Tensor:
                        zq9 = z_pred_41.float().index_select(-1, model.eval_q_idx)
                        diff = (zq9 - z_kd).abs()
                        diff_c = torch.where(
                            diff < 4.0,
                            diff,
                            4.0 + torch.log1p((diff - 4.0).clamp_min(0.0)),
                        )
                        l_all9 = (diff_c.mean(dim=-1) * hw_kd).sum(dim=-1) / (
                            hw_kd_sum * naive_z0
                        )
                        l_med = (diff_c[..., 4] * hw_kd).sum(dim=-1) / (
                            hw_kd_sum * naive_z0
                        )
                        l_z = ((0.70 * l_all9 + 0.30 * l_med) * w_kd_s).sum() / w_kd_sum
                        if has_loc_kd:
                            zp16 = zq9[:, :16, :].clamp(-12.0, 12.0)
                            zl_e = zl_kd[:, None, None]
                            dy_sc = (
                                2.0
                                * torch.cosh((0.5 * (zp16 + zl_e)).clamp(-10.0, 10.0))
                                * torch.sinh((0.5 * (zp16 - zl_e)).clamp(-10.0, 10.0))
                            )
                            u_p16 = torch.asinh(
                                (dy_sc / rl_kd[:, None, None]).clamp(-1e4, 1e4)
                            )
                            du = (u_p16 - u_kd16).abs()
                            du_c = torch.where(
                                du < 4.0,
                                du,
                                4.0 + torch.log1p((du - 4.0).clamp_min(0.0)),
                            )
                            lu_9 = (du_c.mean(dim=-1) * sw16_kd).sum(dim=-1) / (
                                16.0 * nv_u16
                            )
                            lu_m = (du_c[..., 4] * sw16_kd).sum(dim=-1) / (
                                16.0 * nv_u16
                            )
                            l_u16 = (
                                (0.65 * lu_9 + 0.35 * lu_m) * w_kd_s
                            ).sum() / w_kd_sum
                            l_z = l_z + 0.25 * l_u16
                        if args.w_linear_mase > 0.0:
                            yp9 = torch.sinh(zq9.clamp(-lzc, lzc))
                            dlin = (yp9 - y_kd_lin).abs() / naive_lin0[:, None, None]
                            dlin_c = torch.where(
                                dlin < 5.0,
                                dlin,
                                5.0 + torch.log1p((dlin - 5.0).clamp_min(0.0)),
                            )
                            l_lin9 = dlin_c.mean(dim=(-1, -2))
                            l_linm = dlin_c[..., 4].mean(dim=-1)
                            l_lin = (
                                (0.70 * l_lin9 + 0.30 * l_linm) * w_kd_s
                            ).sum() / w_kd_sum
                            return (
                                1.0 - args.w_linear_mase
                            ) * l_z + args.w_linear_mase * l_lin
                        return l_z

                    if out["fused_z_last"] is not out["base_z_all"][:, :, -1]:
                        l_kd = 0.65 * _kd_loss_41(
                            out["base_z_all"][:, 0, -1]
                        ) + 0.35 * _kd_loss_41(out["fused_z_last"][:, 0])
                    else:
                        l_kd = _kd_loss_41(out["base_z_all"][:, 0, -1])
                    if args.kd_per_sample_gate:
                        eff_kd_w = args.kd_weight * (
                            w_kd_s.sum() / vmask[:, 0].float().sum().clamp_min(1.0)
                        )
                        loss = (1.0 - eff_kd_w) * loss + eff_kd_w * l_kd
                    else:
                        loss = (1.0 - args.kd_weight) * loss + args.kd_weight * l_kd
                if (
                    args.dual_cov_prob > 0.0
                    and ctx.shape[1] > 1
                    and np.random.random() < args.dual_cov_prob
                ):
                    # Conditional Covariate-Regret Hedging: penalize target forecast ONLY where covariates hurt vs masked-cov!
                    vm_uni = vmask.clone()
                    vm_uni[:, 1:] = False
                    with torch.no_grad():
                        out_uni = model(
                            ctx,
                            roles=roles,
                            var_mask=vm_uni,
                            origins=origins,
                            num_output_patches=hp_cur,
                            return_raw=False,
                        )
                        valid_t = torch.isfinite(futs_all[:, 0]).float()
                        yd_t = futs_all[:, 0].double().nan_to_num(0.0)
                        sc_t = out["anc_scale"][:, 0].clamp_min(1e-12)
                        z_true_t = torch.asinh(
                            (
                                (yd_t - out["anc_loc"][:, 0, :, None]) / sc_t[..., None]
                            ).clamp(-1e5, 1e5)
                        ).float()
                        n_vt = valid_t.sum(dim=-1).clamp_min(1.0)
                        z_uni_q = out_uni["base_z_all"][:, 0].float()
                        err_uni = (
                            (z_uni_q[..., model.dense_med_idx] - z_true_t).abs()
                            * valid_t
                        ).sum(dim=-1) / n_vt
                        if args.w_linear_mase > 0.0:
                            lzc = float(args.linear_z_cap)
                            yt_lin = torch.sinh(z_true_t.clamp(-lzc, lzc))
                            yl_lin = torch.sinh(
                                out["z_last"][:, 0].float().clamp(-lzc, lzc)
                            )[..., None]
                            nv_lin = (
                                ((yt_lin - yl_lin).abs() * valid_t).sum(dim=-1) / n_vt
                            ).clamp_min(0.15)
                            err_uni_lin = (
                                (
                                    torch.sinh(
                                        z_uni_q[..., model.dense_med_idx].clamp(
                                            -lzc, lzc
                                        )
                                    )
                                    - yt_lin
                                ).abs()
                                * valid_t
                            ).sum(dim=-1) / (n_vt * nv_lin)
                    z_cov_q = out["base_z_all"][:, 0].float()
                    err_cov = (
                        (z_cov_q[..., model.dense_med_idx] - z_true_t).abs() * valid_t
                    ).sum(dim=-1) / n_vt
                    has_cov = vmask[:, 1:].any(dim=-1, keepdim=True).float()
                    regret = torch.relu(err_cov - err_uni) * has_cov
                    if args.w_linear_mase > 0.0:
                        err_cov_lin = (
                            (
                                torch.sinh(
                                    z_cov_q[..., model.dense_med_idx].clamp(-lzc, lzc)
                                )
                                - yt_lin
                            ).abs()
                            * valid_t
                        ).sum(dim=-1) / (n_vt * nv_lin)
                        reg_lin = torch.relu(err_cov_lin - err_uni_lin)
                        reg_lin = (
                            torch.where(
                                reg_lin < 5.0,
                                reg_lin,
                                5.0 + torch.log1p((reg_lin - 5.0).clamp_min(0.0)),
                            )
                            * has_cov
                        )
                        regret = (
                            1.0 - args.w_linear_mase
                        ) * regret + args.w_linear_mase * reg_lin
                    # Softly anchor quantile distribution toward univariate only on high-regret (cov-hurt) cases
                    hurt_w = ((err_cov > err_uni).float() * has_cov)[..., None, None]
                    distill_regret = (
                        (z_cov_q - z_uni_q).abs().mean(dim=(-1, -2)) * hurt_w[..., 0, 0]
                    ).sum() / has_cov.sum().clamp_min(1.0)
                    loss = loss + args.dual_cov_weight * (
                        regret.sum() / has_cov.sum().clamp_min(1.0)
                        + 0.35 * distill_regret
                    )
            (loss / args.grad_accum).backward()
            metrics_acc = metrics_acc + (met_gpu / args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update()

        if args.bench_steps > 0 and step == start_step + 3:
            # Skip first 3 steps (allocator + dataloader prefetch steady-state)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t_window = time.perf_counter()
            orig_window = 0
            data_wait_s = 0.0
            metrics_acc.zero_()

        if (
            step % args.log_every == 0
            or step == start_step + 1
            or (args.bench_steps > 0 and step == start_step + total_steps)
        ):
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_win = max(time.perf_counter() - t_window, 1e-6)
            n_steps_win = (
                1
                if step == start_step + 1
                else (
                    args.log_every if args.bench_steps == 0 else max(1, total_steps - 3)
                )
            )
            vals = (metrics_acc / n_steps_win).float().cpu().tolist()
            vram = (
                torch.cuda.max_memory_allocated() / 2**30
                if device.type == "cuda"
                else 0.0
            )
            rate_m_hr = (orig_window / 1e6) / (dt_win / 3600.0)
            ms_step = dt_win * 1000.0 / max(1, n_steps_win)
            data_pct = data_wait_s / dt_win * 100.0
            print(
                f"step {step:6d}/{args.steps} | lr={cur_lr:.2e} | loss={vals[0]:.4f} (pin={vals[1]:.3f} sm={vals[2]:.3f} rel={vals[3]:.3f} tgt={vals[4]:.3f} base={vals[5]:.3f}) "
                f"| {ms_step:.1f}ms/step | orig={origins_seen / 1e6:.2f}M ({rate_m_hr:.1f}M/h) | data_wait={data_pct:.1f}% | vram={vram:.2f}GiB",
                flush=True,
            )
            if args.bench_steps == 0:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": step,
                                "lr": cur_lr,
                                "origins": origins_seen,
                                "loss": round(vals[0], 5),
                                "l_pin": round(vals[1], 5),
                                "l_sm": round(vals[2], 5),
                                "l_rel": round(vals[3], 5),
                                "target_rel": round(vals[4], 5),
                                "base_rel": round(vals[5], 5),
                                "ms_per_step": round(ms_step, 1),
                                "origins_m_per_hr": round(rate_m_hr, 2),
                                "data_wait_pct": round(data_pct, 1),
                            }
                        )
                        + "\n"
                    )
                metrics_acc.zero_()
                t_window = time.perf_counter()
                orig_window = 0
                data_wait_s = 0.0

        if args.bench_steps == 0 and (
            step % args.eval_every == 0 or step == args.steps
        ):
            backup = ema.apply_to(model)
            model.eval()
            rep = {}
            if val4_cases is not None:
                # Always evaluate in TF32/FP32 precision for clean parity across runs
                r_f, r_b = eval_val4_fast(
                    model,
                    val4_cases,
                    val4_contexts,
                    val4_naive,
                    val4_sources,
                    device,
                    use_bf16=False,
                )
                rep["val4_fused"] = r_f
                rep["val4_base"] = r_b
                eval_history.append((origins_seen / 1e6, r_f["nMASE_all14"]))
                eval_history_base.append((origins_seen / 1e6, r_b["nMASE_all14"]))
                proj = project_log_linear(eval_history, args.target_origins_m)
                proj_b = project_log_linear(eval_history_base, args.target_origins_m)
                proj_str = (
                    f" | proj@{args.target_origins_m:.0f}M={proj[0]:.4f}(slope={proj[1]:+.4f})"
                    + (
                        f" base={proj_b[0]:.4f}({proj_b[1]:+.4f})"
                        if proj_b is not None
                        else ""
                    )
                    if proj is not None
                    else ""
                )
                if "nMASE_alfa" in r_f:
                    print(
                        f"  [VAL5 step {step} @ {origins_seen / 1e6:.2f}M orig] "
                        f"FUSED all15={r_f['nMASE_all14']:.4f}(v4={r_f['nMASE_all14_v4']:.4f}) w15={r_f['nMASE_w']:.4f} "
                        f"A={r_f['nMASE_groupA']:.4f} B7={r_f['nMASE_groupB']:.4f}(B6={r_f['nMASE_groupB6']:.4f} alfa={r_f['nMASE_alfa']:.4f}) nCRPS={r_f['nCRPS']:.4f} "
                        f"| DIAG calm={r_f['nMASE_calm32']:.4f} h16={r_f['nMASE_h16']:.4f} hiZ={r_f['nMASE_hiZ']:.4f} L1k={r_f['nMASE_L1k']:.4f} "
                        f"| BASE all15={r_b['nMASE_all14']:.4f} B7={r_b['nMASE_groupB']:.4f}{proj_str}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [VAL4 step {step} @ {origins_seen / 1e6:.2f}M orig] "
                        f"FUSED all14={r_f['nMASE_all14']:.4f} w={r_f['nMASE_w']:.4f} ar14={r_f['nMASE_arith14']:.4f} "
                        f"A={r_f['nMASE_groupA']:.4f} B={r_f['nMASE_groupB']:.4f} nCRPS={r_f['nCRPS']:.4f} "
                        f"| BASE all14={r_b['nMASE_all14']:.4f} B={r_b['nMASE_groupB']:.4f}{proj_str}",
                        flush=True,
                    )
            with torch.no_grad():
                pmap = dict(model.named_parameters())
                for k, v in backup.items():
                    pmap[k].copy_(v)
            model.train()

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"eval_step": step, "origins": origins_seen, "report": rep}
                    )
                    + "\n"
                )

            payload = {
                "model_version": "basin_215m_v1",
                "config": asdict(cfg),
                "args": vars(args),
                "step": step,
                "origins_seen": origins_seen,
                "state_dict": model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "opt_state_dict": opt.state_dict(),
                "eval_report": rep,
            }
            torch.save(payload, out_dir / "latest.pt")
            is_new_best = (
                "val4_fused" in rep and rep["val4_fused"]["nMASE_all14"] < best_val4
            )
            if is_new_best:
                best_val4 = rep["val4_fused"]["nMASE_all14"]
                torch.save(
                    {
                        k: payload[k]
                        for k in (
                            "model_version",
                            "config",
                            "step",
                            "origins_seen",
                            "ema_state_dict",
                            "eval_report",
                        )
                    },
                    out_dir / "best_val4.pt",
                )
            is_new_best_b = (
                "val4_fused" in rep and rep["val4_fused"]["nMASE_groupB"] < best_grpB
            )
            if is_new_best_b:
                best_grpB = rep["val4_fused"]["nMASE_groupB"]
                torch.save(
                    {
                        k: payload[k]
                        for k in (
                            "model_version",
                            "config",
                            "step",
                            "origins_seen",
                            "ema_state_dict",
                            "eval_report",
                        )
                    },
                    out_dir / "best_grpB.pt",
                )
            if args.save_eval_snaps:
                snap_name = f"ema_step_{step:06d}.pt"
                torch.save(
                    {
                        k: payload[k]
                        for k in (
                            "model_version",
                            "config",
                            "step",
                            "origins_seen",
                            "ema_state_dict",
                            "eval_report",
                        )
                    },
                    out_dir / snap_name,
                )
                # Keep at most 5 newest ema_step snapshots on NVMe to prevent /tmp overflow
                old_snaps = sorted(out_dir.glob("ema_step_*.pt"))[:-5]
                for old_p in old_snaps:
                    old_p.unlink(missing_ok=True)
                if args.backup_dir and (
                    decay_start_step <= 0 or step >= decay_start_step - args.eval_every
                ):
                    Path(args.backup_dir).mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(
                        out_dir / snap_name, Path(args.backup_dir) / snap_name
                    )

            save_pre_decay = (
                args.lr_schedule == "wsd"
                and not pre_decay_saved
                and decay_start_step > 0
                and step <= decay_start_step < step + args.eval_every
            )
            if save_pre_decay:
                shutil.copyfile(out_dir / "latest.pt", out_dir / "pre_decay.pt")
                pre_decay_saved = True
                print(
                    f"  [WSD] Saved reusable pre-decay plateau checkpoint -> {out_dir / 'pre_decay.pt'} (step={step})",
                    flush=True,
                )

            if args.backup_dir:
                try:
                    bdir = Path(args.backup_dir)
                    bdir.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(log_path, bdir / "train.jsonl")
                    shutil.copyfile(out_dir / "latest.pt", bdir / "latest.pt")
                    if is_new_best and (out_dir / "best_val4.pt").exists():
                        shutil.copyfile(out_dir / "best_val4.pt", bdir / "best_val4.pt")
                    if is_new_best_b and (out_dir / "best_grpB.pt").exists():
                        shutil.copyfile(out_dir / "best_grpB.pt", bdir / "best_grpB.pt")
                    if save_pre_decay and (out_dir / "pre_decay.pt").exists():
                        shutil.copyfile(out_dir / "pre_decay.pt", bdir / "pre_decay.pt")
                    extras = (
                        (" + best_val4.pt" if is_new_best else "")
                        + (" + best_grpB.pt" if is_new_best_b else "")
                        + (" + pre_decay.pt" if save_pre_decay else "")
                    )
                    print(
                        f"  [BACKUP] Synced latest.pt + train.jsonl{extras} -> {bdir}",
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        f"  [BACKUP WARN] Failed to sync to {args.backup_dir}: {exc}",
                        flush=True,
                    )

    print(
        f"=== DONE [{args.name}] in {(time.perf_counter() - t_start) / 60:.1f} min | origins={origins_seen / 1e6:.2f}M ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
