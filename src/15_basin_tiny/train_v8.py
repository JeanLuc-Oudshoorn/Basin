"""Trainer for BasinNext V8 ("Rollout-ARX": 2x56 Autoregressive Rollout + 1x Fast cholesky_ex 7-Prim AnalogARXFull
+ 1e-12 Float64 Scale Invariance + Recent-vs-Global Covariate Coupling Alarm + Domain-Balanced all67)."""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))

import data_pipeline  # noqa: E402
from data_pipeline import RealPool  # noqa: E402
from data_v3 import FourStreamOperationalDataset  # noqa: E402
from eval_v4 import evaluate_model_on_v4  # noqa: E402
from model import count_parameters  # noqa: E402
from model_v8 import BasinNextV8, BasinNextV8Config, v8_dual_loss  # noqa: E402
from train_next import EMA, lr_at, make_param_groups  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--analog-dropout", type=float, default=0.45)
    ap.add_argument("--ema-decay", type=float, default=0.9992)
    ap.add_argument(
        "--real-pool-dir", default="/home/stardustnuke/.cache/basin/neon_real"
    )
    ap.add_argument(
        "--scm-pool-dir", default="/home/stardustnuke/.cache/basin/neon_scm"
    )
    ap.add_argument(
        "--real-split",
        default="all67",
        choices=["train47", "train47_unused", "all_unused", "all67", "none"],
    )
    ap.add_argument("--source-power", type=float, default=-0.80)
    ap.add_argument("--univar-downweight", type=float, default=0.30)
    ap.add_argument(
        "--likeness-beta",
        type=float,
        default=0.0,
        help="56-descriptor NASA likeness exponential decay weight",
    )
    ap.add_argument(
        "--add-v2-boost",
        type=float,
        default=1.0,
        help="Sampling multiplier for real_add_v2 prognostics tables",
    )
    ap.add_argument("--real-share", type=float, default=0.35)
    ap.add_argument("--kernel-share", type=float, default=0.25)
    ap.add_argument("--scm-share", type=float, default=0.15)
    # Remaining 0.25 = upgraded coupled-physics (26% degradation + 12% growing_wave + 15% non-repeat spikes + 12% decoupled covs!)
    ap.add_argument("--tsmixup-prob", type=float, default=0.25)
    ap.add_argument("--cov-weight", type=float, default=0.70)
    ap.add_argument("--base-weight", type=float, default=0.40)
    ap.add_argument(
        "--tf-prob-init",
        type=float,
        default=0.30,
        help="Early teacher-forcing prob for Rollout-2 (anneals to 0 by step 15k)",
    )
    ap.add_argument("--w-bnmase", type=float, default=0.35)
    ap.add_argument("--w-rel", type=float, default=0.25)
    ap.add_argument("--w-mase", type=float, default=0.15)
    ap.add_argument("--w-std", type=float, default=0.10)
    ap.add_argument("--w-pinball", type=float, default=0.15)
    ap.add_argument("--w-diff", type=float, default=0.03)
    ap.add_argument("--patch-size", type=int, default=8, choices=[8, 16])
    ap.add_argument("--num-rollouts", type=int, default=2, choices=[1, 2])
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=576)
    ap.add_argument("--num-heads", type=int, default=9)
    ap.add_argument("--d-ff", type=int, default=2176)
    ap.add_argument("--group-every", type=int, default=2)
    ap.add_argument(
        "--init-from",
        default="",
        help="Optional checkpoint for Stage-2 annealing / warm-start",
    )
    ap.add_argument(
        "--teacher-ckpts", default="", help="Comma-separated teacher checkpoints for KD"
    )
    ap.add_argument("--kd-weight", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-snapshots-from", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    data_pipeline.CONTEXT_LENGTH_PROBS = (0.10, 0.16, 0.16, 0.16, 0.18, 0.24)
    import data_v3

    data_v3.CONTEXT_LENGTH_PROBS = data_pipeline.CONTEXT_LENGTH_PROBS

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total_mem = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(0.90, (11.0 * 2**30) / total_mem), 0
        )

    out_dir = ROOT / "results/basin_next" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.jsonl"

    out_patches = 112 // args.patch_size
    assert out_patches % args.num_rollouts == 0, (  # nosec B101 - shape and argument checks during research runs
        f"output_patches={out_patches} not divisible by num_rollouts={args.num_rollouts}"
    )
    cfg = BasinNextV8Config(
        patch_size=args.patch_size,
        max_context_patches=2048 // args.patch_size,
        rollout_patches=out_patches // args.num_rollouts,
        num_rollouts=args.num_rollouts,
        output_patches=out_patches,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        group_every=args.group_every,
        dropout=args.dropout,
        analog_dropout=args.analog_dropout,
    )
    model = BasinNextV8(cfg).to(device)
    n_params = count_parameters(model)
    print(
        f"=== BasinNextV8 Rollout-{args.num_rollouts}x{112 // args.num_rollouts} [{args.name}] | params={n_params:,} ({n_params / 1e6:.2f}M) | p={cfg.patch_size} d={cfg.d_model} L={cfg.num_layers} ge={cfg.group_every} split={args.real_split} ===",
        flush=True,
    )
    assert n_params <= 30_000_000, f"Parameter cap exceeded: {n_params:,}"  # nosec B101 - shape and argument checks during research runs

    if args.init_from and not args.resume:
        ickpt = torch.load(args.init_from, map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
        sd_init = ickpt.get("ema_state_dict") or ickpt["state_dict"]
        model.load_state_dict(sd_init, strict=True)
        print(
            f"Warm-started {args.name} from {args.init_from} (step={ickpt.get('step')})",
            flush=True,
        )

    teachers = []
    if args.teacher_ckpts and args.kd_weight > 0.0:
        from eval_v4 import load_basin_next_checkpoint

        for tp in [s.strip() for s in args.teacher_ckpts.split(",") if s.strip()]:
            tm, _ = load_basin_next_checkpoint(tp, device)
            for p_t in tm.parameters():
                p_t.requires_grad_(False)
            teachers.append(tm)
        print(
            f"Loaded {len(teachers)} frozen teachers for KD (kd_weight={args.kd_weight})",
            flush=True,
        )

    ema = EMA(model, decay=args.ema_decay)
    opt = torch.optim.AdamW(
        make_param_groups(model, args.lr, args.wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    start_step = 0
    windows_seen = 0
    best_unseen = 1e9
    best_full = 1e9
    best_val2 = 1e9
    val2_path = ROOT / "data/05_benchmarks/val_add_v2/cases.parquet"
    val2_cases = None
    val2_contexts = None
    val2_naive = None
    if val2_path.exists():
        import pandas as pd

        sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
        from nasa_scoring import score_model

        val2_cases = pd.read_parquet(val2_path)
        v2_vals = val2_cases["values"].to_numpy()
        v2_lens = val2_cases["context_length"].to_numpy()
        val2_contexts = [
            np.asarray(v, dtype=np.float32)[:n] for v, n in zip(v2_vals, v2_lens)
        ]
        v2_last = np.array([c[-1] for c in val2_contexts])
        val2_naive = score_model(
            val2_cases,
            np.repeat(np.repeat(v2_last[:, None, None], 9, axis=1), 112, axis=2),
            np.zeros(len(val2_cases)),
        )
    resume_path = out_dir / "latest.pt"
    if args.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
        model.load_state_dict(ckpt["state_dict"], strict=True)
        ema.shadow = {
            k: v.float().to(device) for k, v in ckpt["ema_state_dict"].items()
        }
        start_step = int(ckpt["step"])
        ema.steps = start_step
        windows_seen = int(ckpt.get("windows_seen", 0))
        if "opt_state_dict" in ckpt:
            opt.load_state_dict(ckpt["opt_state_dict"])
        print(
            f"Resumed {args.name} from step {start_step:,} (windows={windows_seen:,})",
            flush=True,
        )

    real_pool = None
    if args.real_split != "none" and args.real_share > 0:
        real_pool = RealPool(
            Path(args.real_pool_dir),
            split_mode=args.real_split,
            split_json=ROOT / "experiments/neon/real_source_split.json",
            source_power=args.source_power,
            univar_downweight=args.univar_downweight,
            likeness_beta=args.likeness_beta,
            add_v2_boost=args.add_v2_boost,
        )
    scm_pool = None
    if (
        args.scm_pool_dir
        and args.scm_share > 0
        and (Path(args.scm_pool_dir) / "scm_pool.f32").exists()
    ):
        scm_pool = RealPool(
            Path(args.scm_pool_dir),
            split_mode="all67",
            meta_name="scm_pool_meta.parquet",
            bin_name="scm_pool.f32",
        )

    ds = FourStreamOperationalDataset(
        real_pool,
        scm_pool,
        batch_size=args.batch_size,
        real_share=args.real_share,
        kernel_share=args.kernel_share,
        scm_share=args.scm_share,
        tsmixup_prob=args.tsmixup_prob,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )
    it = iter(loader)
    rng_tf = np.random.default_rng(args.seed + 999)

    t_start = time.time()
    acc = {
        "loss": 0.0,
        "l_bnmase": 0.0,
        "l_mase": 0.0,
        "l_rel": 0.0,
        "l_std": 0.0,
        "l_q": 0.0,
        "target_rel": 0.0,
        "base_rel": 0.0,
    }

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        cur_lr = lr_at(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Linearly decay teacher-forcing prob from tf_prob_init -> 0.0 over first 15,000 steps (zero exposure bias!)
        tf_prob = args.tf_prob_init * max(0.0, 1.0 - step / 15000.0)

        opt.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in acc}
        for _ in range(args.grad_accum):
            ctx, fut, roles, vmask = next(it)
            windows_seen += ctx.shape[0]
            ctx = ctx.to(device, non_blocking=True)
            fut = fut.to(device, non_blocking=True)
            roles = roles.to(device, non_blocking=True)
            vmask = vmask.to(device, non_blocking=True)
            use_tf = fut if (tf_prob > 0.0 and rng_tf.random() < tf_prob) else None
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                out = model(ctx, roles=roles, var_mask=vmask, future_tf=use_tf)
                loss, m = v8_dual_loss(
                    out,
                    fut,
                    roles,
                    vmask,
                    model.dense_levels,
                    base_weight=args.base_weight,
                    cov_weight=args.cov_weight,
                    w_bnmase=args.w_bnmase,
                    w_rel=args.w_rel,
                    w_mase=args.w_mase,
                    w_std=args.w_std,
                    w_pinball=args.w_pinball,
                    w_diff=args.w_diff,
                )
                if teachers:
                    with torch.no_grad():
                        t_q9 = sum(
                            tm(ctx, roles=roles, var_mask=vmask)["quantiles"]
                            for tm in teachers
                        ) / len(teachers)
                    st = out["stats"]
                    denom_kd = torch.maximum(
                        st["scale_robust"].double(), st["s_mase"].double()
                    ).clamp_min(1e-12)[:, :, None, None]
                    vm_kd = vmask[:, :, None, None].double()
                    kd_f = (
                        (out["quantiles"].double() - t_q9.double()).abs() / denom_kd
                    ).clamp_max(8.0)
                    kd_b = (
                        (out["base_quantiles"].double() - t_q9.double()).abs()
                        / denom_kd
                    ).clamp_max(8.0)
                    l_kd = (0.65 * kd_f + 0.35 * kd_b) * vm_kd
                    l_kd = (
                        l_kd.sum() / (vm_kd.sum() * 112.0 * 9.0).clamp_min(1.0)
                    ).float()
                    loss = (1.0 - args.kd_weight) * loss + args.kd_weight * l_kd
            (loss / args.grad_accum).backward()
            for k in step_m:
                step_m[k] += m[k] / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(grad_norm):
            opt.step()
            ema.update(model)

        for k in acc:
            acc[k] += step_m[k]

        if step % args.log_every == 0 or step == start_step + 1:
            n_avg = 1 if step == start_step + 1 else args.log_every
            avg = {k: round(v / n_avg, 4) for k, v in acc.items()}
            vram = (
                torch.cuda.max_memory_allocated() / 2**30
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"step {step:6d}/{args.steps} | lr={cur_lr:.2e} | loss={avg['loss']:.4f} "
                f"(bnmase={avg['l_bnmase']:.3f} mase={avg['l_mase']:.3f} rel={avg['l_rel']:.3f} tgt={avg['target_rel']:.3f} base={avg['base_rel']:.3f}) "
                f"| gnorm={float(grad_norm):.2f} | win={windows_seen:,} | vram={vram:.2f}GiB",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"step": step, "lr": cur_lr, "windows": windows_seen, **avg}
                    )
                    + "\n"
                )
            acc = {k: 0.0 for k in acc}

        if step % args.eval_every == 0 or step == args.steps:
            backup = ema.apply_to(model)
            modes = ("raw", "nocov", "sym")
            rep = evaluate_model_on_v4(
                model,
                device,
                batch_size=24,
                modes=modes,
                save_prefix=(out_dir / f"v4_step{step}")
                if step == args.steps
                else None,
                measure_latency=(step == args.steps),
                apply_guard=True,
            )
            if val2_cases is not None:
                from eval_nasa import summarize_nasa
                from eval_v4 import guarded_all, predict_batch

                v2_counts = val2_cases["covariates"].apply(len).to_numpy()
                v2_lens = val2_cases["context_length"].to_numpy()
                v2_vals = val2_cases["values"].to_numpy()
                v2_covs = val2_cases["covariate_values"].to_numpy()
                v2_grps = val2_cases.groupby([v2_lens, v2_counts]).indices
                p_v2 = np.full((len(val2_cases), 9, 112), np.nan, dtype=np.float32)
                p_v2_nc = np.full((len(val2_cases), 9, 112), np.nan, dtype=np.float32)
                for (ln, cn), mem in sorted(v2_grps.items()):
                    for s0 in range(0, len(mem), 24):
                        pt = mem[s0 : s0 + 24]
                        cb = np.stack(
                            [np.asarray(v2_vals[i][:ln], dtype=np.float32) for i in pt]
                        )[:, None, :]
                        kv = (
                            np.stack(
                                [
                                    np.asarray(v2_covs[i], dtype=np.float32).reshape(
                                        cn, ln
                                    )
                                    for i in pt
                                ]
                            )
                            if cn > 0
                            else None
                        )
                        p_v2[pt] = predict_batch(
                            model, cb, kv, device, mirror=True, trend_diff=False
                        )
                        p_v2_nc[pt] = predict_batch(
                            model, cb, None, device, mirror=False, trend_diff=False
                        )
                r_v2 = summarize_nasa(
                    val2_cases, guarded_all(p_v2, val2_contexts), val2_naive
                )
                r_v2_nc = summarize_nasa(
                    val2_cases, guarded_all(p_v2_nc, val2_contexts), val2_naive
                )
                rep["val_add_v2"] = r_v2
                rep["val_add_v2_nocov"] = r_v2_nc
                print(
                    f"  [ZERO-SHOT val_add_v2 step {step}] sym nMASE={r_v2['nMASE']:.4f} (med={r_v2['median_case']:.4f}, nCRPS={r_v2['nCRPS']:.4f}) "
                    f"| nocov={r_v2_nc['nMASE']:.4f} (cov_gain={r_v2_nc['nMASE'] - r_v2['nMASE']:+.4f})",
                    flush=True,
                )
            model.load_state_dict(backup, strict=True)
            model.train()

            r_raw, r_noc, r_sym = (
                rep["modes"]["raw"],
                rep["modes"]["nocov"],
                rep["modes"]["sym"],
            )
            cov_g_mase = r_noc["unseen20"]["nMASE"] - r_raw["unseen20"]["nMASE"]
            cov_g_med = (
                r_noc["unseen20"]["median_case"] - r_raw["unseen20"]["median_case"]
            )
            print(
                f"  [EVAL step {step}] raw full={r_raw['full']['nMASE']:.4f} (med={r_raw['full']['median_case']:.4f}, act11={r_raw['full']['active11_nMASE']:.4f}) "
                f"| sym full={r_sym['full']['nMASE']:.4f} (med={r_sym['full']['median_case']:.4f}) "
                f"| sym unseen20={r_sym['unseen20']['nMASE']:.4f} (med={r_sym['unseen20']['median_case']:.4f}) "
                f"| cov_gain_unseen=(nMASE {cov_g_mase:+.4f}, med {cov_g_med:+.4f})",
                flush=True,
            )
            if "latency_ungraphed" in rep:
                print(f"  [LATENCY] {rep['latency_ungraphed']}", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"eval_step": step, "report": rep}) + "\n")

            payload = {
                "model_version": "v8",
                "config": asdict(cfg),
                "args": vars(args),
                "step": step,
                "windows_seen": windows_seen,
                "state_dict": model.state_dict(),
                "ema_state_dict": ema.shadow,
                "opt_state_dict": opt.state_dict(),
                "eval_report": rep,
            }
            torch.save(payload, out_dir / "latest.pt")
            if step >= args.save_snapshots_from:
                torch.save(
                    {
                        k: payload[k]
                        for k in ("model_version", "config", "step", "ema_state_dict")
                    },
                    out_dir / f"snap_step{step}.pt",
                )
            if r_sym["unseen20"]["nMASE"] < best_unseen:
                best_unseen = r_sym["unseen20"]["nMASE"]
                torch.save(payload, out_dir / "best_unseen.pt")
            if r_sym["full"]["nMASE"] < best_full:
                best_full = r_sym["full"]["nMASE"]
                torch.save(payload, out_dir / "best_full.pt")
            if "val_add_v2" in rep and rep["val_add_v2"]["nMASE"] < best_val2:
                best_val2 = rep["val_add_v2"]["nMASE"]
                torch.save(payload, out_dir / "best_val_add_v2.pt")

    print(
        f"=== FINISHED {args.name} in {(time.time() - t_start) / 60:.1f} min | best_unseen={best_unseen:.4f} best_full={best_full:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
