"""Trainer for BasinNext V7 (Wide-512 p=8/16 + 7-Primitive AnalogARXFull + 37-Quantile Dense Head
+ Domain-Balanced all67 count^(-0.80) + Optional Multi-Teacher Knowledge Distillation + SWA snapshots)."""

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
from eval_v4 import evaluate_model_on_v4, load_basin_next_checkpoint  # noqa: E402
from model import count_parameters  # noqa: E402
from model_v7 import BasinNextV7, BasinNextV7Config, v7_dual_loss  # noqa: E402
from train_next import EMA, lr_at, make_param_groups  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=2000)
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
    ap.add_argument("--real-share", type=float, default=0.35)
    ap.add_argument("--kernel-share", type=float, default=0.25)
    ap.add_argument("--scm-share", type=float, default=0.15)
    ap.add_argument("--tsmixup-prob", type=float, default=0.25)
    ap.add_argument("--cov-weight", type=float, default=0.70)
    ap.add_argument("--base-weight", type=float, default=0.40)
    ap.add_argument("--w-bnmase", type=float, default=0.35)
    ap.add_argument("--w-rel", type=float, default=0.25)
    ap.add_argument("--w-mase", type=float, default=0.15)
    ap.add_argument("--w-std", type=float, default=0.10)
    ap.add_argument("--w-pinball", type=float, default=0.15)
    ap.add_argument("--w-diff", type=float, default=0.03)
    ap.add_argument("--patch-size", type=int, default=8, choices=[8, 16])
    ap.add_argument("--num-layers", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1216)
    ap.add_argument("--group-every", type=int, default=1)
    ap.add_argument("--no-analog-arx-full", action="store_true")
    ap.add_argument("--no-conv-stem", action="store_true")
    ap.add_argument("--teacher-ckpts", nargs="*", default=None)
    ap.add_argument("--kd-weight", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-snapshots-from", type=int, default=70000)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default=None)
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

    cfg = BasinNextV7Config(
        patch_size=args.patch_size,
        max_context_patches=2048 // args.patch_size,
        output_patches=112 // args.patch_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        group_every=args.group_every,
        dropout=args.dropout,
        use_analog_arx_full=not args.no_analog_arx_full,
        analog_dropout=args.analog_dropout,
        use_conv_stem=not args.no_conv_stem,
    )
    model = BasinNextV7(cfg).to(device)
    n_params = count_parameters(model)
    print(
        f"=== BasinNextV7 [{args.name}] | params={n_params:,} ({n_params / 1e6:.2f}M) | p={cfg.patch_size} d={cfg.d_model} L={cfg.num_layers} split={args.real_split} ===",
        flush=True,
    )
    assert n_params <= 30_000_000, f"Parameter cap exceeded: {n_params:,}"  # nosec B101 - shape and argument checks during research runs

    teachers = []
    if args.teacher_ckpts and args.kd_weight > 0:
        for tp in args.teacher_ckpts:
            tm, _ = load_basin_next_checkpoint(tp, device)
            for param in tm.parameters():
                param.requires_grad_(False)
            teachers.append(tm)
        print(
            f"Loaded {len(teachers)} teacher(s) for KD (kd_weight={args.kd_weight})",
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
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
        src_sd = ckpt.get("ema_state_dict") or ckpt["state_dict"]
        cur_sd = model.state_dict()
        compat = {
            k: v
            for k, v in src_sd.items()
            if k in cur_sd and cur_sd[k].shape == v.shape
        }
        missing, unexpected = model.load_state_dict(compat, strict=False)
        ema.shadow = {
            k: v.detach().float().clone() for k, v in model.state_dict().items()
        }
        print(
            f"Warm-started from {args.init_from} | loaded={len(compat)} missing={len(missing)}",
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

        opt.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in acc}
        for _ in range(args.grad_accum):
            ctx, fut, roles, vmask = next(it)
            windows_seen += ctx.shape[0]
            ctx = ctx.to(device, non_blocking=True)
            fut = fut.to(device, non_blocking=True)
            roles = roles.to(device, non_blocking=True)
            vmask = vmask.to(device, non_blocking=True)

            teacher_q9 = None
            if teachers:
                with (
                    torch.no_grad(),
                    torch.amp.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
                    ),
                ):
                    tq = sum(
                        tm(ctx, roles=roles, var_mask=vmask)["quantiles"].float()
                        for tm in teachers
                    ) / len(teachers)
                    teacher_q9 = tq

            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                out = model(ctx, roles=roles, var_mask=vmask)
                loss, m = v7_dual_loss(
                    out,
                    fut,
                    roles,
                    vmask,
                    model.dense_levels,
                    base_weight=args.base_weight,
                    teacher_q9=teacher_q9,
                    kd_weight=args.kd_weight,
                    cov_weight=args.cov_weight,
                    w_bnmase=args.w_bnmase,
                    w_rel=args.w_rel,
                    w_mase=args.w_mase,
                    w_std=args.w_std,
                    w_pinball=args.w_pinball,
                    w_diff=args.w_diff,
                )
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
                batch_size=32,
                modes=modes,
                save_prefix=(out_dir / f"v4_step{step}")
                if step == args.steps
                else None,
                measure_latency=(step == args.steps),
                apply_guard=True,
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
                "model_version": "v7",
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

    print(
        f"=== FINISHED {args.name} in {(time.time() - t_start) / 60:.1f} min | best_unseen={best_unseen:.4f} best_full={best_full:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
