"""Fast GPU trainer for BasinNext (<=30M params, WSL RTX 5070, <=11 GiB VRAM).

Features:
  - Hybrid Real Operational (train47 / all_unused / all67) + Coupled-Physics Synthetic stream
  - MASE-first hybrid loss over ALL variates (target + covariates)
  - AdamW (betas=(0.9, 0.95), decoupled weight decay on matrices only) + Warmup-Cosine LR
  - Proper step-matched EMA
  - Periodic automatic Dev Set v4 evaluation (full + unseen-20 + covariate gain + un-graphed latency)
  - Clean JSONL logging & best-unseen checkpoint saving
"""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))

from data_pipeline import HybridOperationalDataset, RealPool  # noqa: E402
from eval_v4 import evaluate_model_on_v4  # noqa: E402
from model import BasinNext, BasinNextConfig, count_parameters, mase_hybrid_loss  # noqa: E402


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.decay = decay
        self.shadow = {
            k: v.detach().float().clone() for k, v in model.state_dict().items()
        }
        self.steps = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].lerp_(v.detach().float(), 1.0 - d)
            else:
                self.shadow[k].copy_(v)

    def apply_to(self, model: torch.nn.Module):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(
            {k: v.to(backup[k].dtype) for k, v in self.shadow.items()}, strict=True
        )
        return backup


def make_param_groups(model: torch.nn.Module, lr: float, wd: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not name.endswith(
            (
                "role_embed.weight",
                "lead_emb.weight",
                "self_bias",
                "v_res_logit",
                "sink_token",
                "reg_token",
                "future_queries",
            )
        ):
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay, "lr": lr, "weight_decay": wd},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]


def lr_at(step: int, total: int, warmup: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument(
        "--real-pool-dir", default=str(ROOT / "data/02_processed/neon_real")
    )
    ap.add_argument(
        "--real-split",
        default="train47",
        choices=["train47", "train47_unused", "all_unused", "all67", "none"],
    )
    ap.add_argument("--real-share", type=float, default=0.65)
    ap.add_argument("--scm-pool-dir", default=None)
    ap.add_argument("--scm-share", type=float, default=0.0)
    ap.add_argument("--tsmixup-prob", type=float, default=0.30)
    ap.add_argument("--cov-weight", type=float, default=0.50)
    ap.add_argument("--w-mase", type=float, default=0.45)
    ap.add_argument("--w-rel", type=float, default=0.35)
    ap.add_argument("--w-pinball", type=float, default=0.20)
    ap.add_argument("--w-diff", type=float, default=0.05)
    ap.add_argument("--num-layers", type=int, default=10)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--group-every", type=int, default=1)
    ap.add_argument("--use-analog-ar", action="store_true")
    ap.add_argument("--use-conv-stem", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Strict <= 11 GiB VRAM cap
        total_mem = torch.cuda.get_device_properties(0).total_memory
        frac = min(0.90, (11.0 * 2**30) / total_mem)
        torch.cuda.set_per_process_memory_fraction(frac, 0)

    out_dir = ROOT / "results/basin_next" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.jsonl"

    cfg = BasinNextConfig(
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        group_every=args.group_every,
        use_analog_ar=args.use_analog_ar,
        use_conv_stem=args.use_conv_stem,
    )
    model = BasinNext(cfg).to(device)
    n_params = count_parameters(model)
    print(
        f"=== BasinNext [{args.name}] | params={n_params:,} ({n_params / 1e6:.2f}M) | device={device} ===",
        flush=True,
    )
    assert n_params <= 30_000_000, f"Parameter cap exceeded: {n_params:,}"  # nosec B101 - shape and argument checks during research runs

    run_model = (
        torch.compile(model, dynamic=True)
        if (args.compile and device.type == "cuda")
        else model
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
        missing, unexpected = model.load_state_dict(src_sd, strict=False)
        ema.shadow = {
            k: v.detach().float().clone() for k, v in model.state_dict().items()
        }
        print(
            f"Loaded init weights from {args.init_from} | missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )

    real_pool = None
    if args.real_split != "none":
        real_pool = RealPool(
            Path(args.real_pool_dir),
            split_mode=args.real_split,
            split_json=ROOT / "experiments/neon/real_source_split.json",
        )

    scm_pool = None
    if args.scm_pool_dir and args.scm_share > 0:
        scm_pool = RealPool(
            Path(args.scm_pool_dir),
            split_mode="all67",
            meta_name="scm_pool_meta.parquet",
            bin_name="scm_pool.f32",
        )

    ds = HybridOperationalDataset(
        real_pool,
        scm_pool=scm_pool,
        batch_size=args.batch_size,
        real_share=args.real_share,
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
    t_log = t_start
    acc_metrics = {
        "loss": 0.0,
        "l_mase": 0.0,
        "l_rel": 0.0,
        "l_q": 0.0,
        "target_rel": 0.0,
    }

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        cur_lr = lr_at(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_m = {
            "loss": 0.0,
            "l_mase": 0.0,
            "l_rel": 0.0,
            "l_q": 0.0,
            "target_rel": 0.0,
        }
        for _ in range(args.grad_accum):
            ctx, fut, roles, vmask = next(it)
            windows_seen += ctx.shape[0]
            ctx = ctx.to(device, non_blocking=True)
            fut = fut.to(device, non_blocking=True)
            roles = roles.to(device, non_blocking=True)
            vmask = vmask.to(device, non_blocking=True)

            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                out = run_model(ctx, roles=roles, var_mask=vmask)
                loss, m = mase_hybrid_loss(
                    out,
                    fut,
                    roles,
                    vmask,
                    model.levels,
                    cov_weight=args.cov_weight,
                    w_mase=args.w_mase,
                    w_rel=args.w_rel,
                    w_pinball=args.w_pinball,
                    w_diff=args.w_diff,
                )
                loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            for k in step_m:
                step_m[k] += m[k] / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(grad_norm):
            opt.step()
            ema.update(model)

        for k in acc_metrics:
            acc_metrics[k] += step_m[k]

        if step % args.log_every == 0 or step == 1:
            dt = max(1e-3, time.time() - t_log)  # noqa: F841
            n_avg = 1 if step == 1 else args.log_every
            avg = {k: round(v / n_avg, 4) for k, v in acc_metrics.items()}
            wps = windows_seen / max(1e-3, time.time() - t_start)
            vram = (
                torch.cuda.max_memory_allocated() / 2**30
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"step {step:6d}/{args.steps} | lr={cur_lr:.2e} | loss={avg['loss']:.4f} "
                f"(mase={avg['l_mase']:.3f} rel={avg['l_rel']:.3f} q={avg['l_q']:.3f} tgt={avg['target_rel']:.3f}) "
                f"| gnorm={float(grad_norm):.2f} | {wps:.0f} win/s | win={windows_seen:,} | vram={vram:.2f}GiB",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"step": step, "lr": cur_lr, "windows": windows_seen, **avg}
                    )
                    + "\n"
                )
            acc_metrics = {k: 0.0 for k in acc_metrics}
            t_log = time.time()

        if step % args.eval_every == 0 or step == args.steps:
            backup = ema.apply_to(model)
            modes = (
                ("raw", "nocov", "sym", "sym_trend")
                if step == args.steps
                else ("raw", "nocov", "sym")
            )
            rep = evaluate_model_on_v4(
                model,
                device,
                batch_size=32,
                modes=modes,
                save_prefix=(out_dir / f"v4_step{step}")
                if step == args.steps
                else None,
                measure_latency=(step == args.steps),
            )
            model.load_state_dict(backup, strict=True)
            model.train()

            r_raw = rep["modes"]["raw"]
            r_noc = rep["modes"]["nocov"]
            r_sym = rep["modes"]["sym"]
            cov_g = r_noc["unseen20"]["median_case"] - r_raw["unseen20"]["median_case"]
            print(
                f"  [EVAL step {step}] raw full={r_raw['full']['nMASE']:.4f} (med={r_raw['full']['median_case']:.4f}, act11={r_raw['full']['active11_nMASE']:.4f}) "
                f"| unseen20={r_raw['unseen20']['nMASE']:.4f} (med={r_raw['unseen20']['median_case']:.4f}) "
                f"| sym unseen20={r_sym['unseen20']['nMASE']:.4f} (med={r_sym['unseen20']['median_case']:.4f}) "
                f"| cov_gain_unseen_med={cov_g:+.4f}",
                flush=True,
            )
            if "sym_trend" in rep["modes"]:
                rst = rep["modes"]["sym_trend"]
                print(
                    f"  [EVAL step {step} sym+trend] full={rst['full']['nMASE']:.4f} (med={rst['full']['median_case']:.4f}, nCRPS={rst['full']['nCRPS']:.4f}) "
                    f"| unseen20={rst['unseen20']['nMASE']:.4f} (med={rst['unseen20']['median_case']:.4f}) "
                    f"| latency={rep.get('latency_ungraphed')}",
                    flush=True,
                )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"eval_step": step, "report": rep}) + "\n")

            payload = {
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
