"""Flagship Multi-Origin Trainer for BasinNext V9.4-PRO (p=32 & p=16):
- Causal Conv1d Stem (`k=3, k=7`) + Causal Covariate Coupling Alarm
- Learnable Per-Head Diagonal `self_bias` (`+2.0`) in Causal SeriesPhase GroupAttention (kills 5-cov drag!)
- Direct Last-Patch Decoder Skip (`use_last_patch_skip`) + Continuity Anchor (`anchor_init_bias = 2.2`)
- Includes L=64 directly in multi-origin buckets (trains SurgicalCopyTrend explicitly on L=64..1920!)
- `all_distractor_prob = 0.12` + `decoupled_prob = 0.10` + `cov_weight = 0.40` (rock-solid zero-drag covariates!)
- Balanced Loss (no far-horizon starvation, no `quad128` overshoot!)
- Optional Multi-Paradigm 41-Quantile Mirror-Symmetrized KD (`--teacher-ckpts --kd-weight`) & warm-start (`--init-from`)!
"""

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

from data_pipeline import RealPool  # noqa: E402
from eval_v4 import evaluate_model_on_v4, load_basin_next_checkpoint  # noqa: E402
from model import count_parameters  # noqa: E402
from model_v9 import BasinNextV9, BasinNextV9Config, v9_multi_origin_loss  # noqa: E402
from train_next import EMA, lr_at, make_param_groups  # noqa: E402
from train_v9 import eval_val_add_v2_v9  # noqa: E402
from train_v9_bidir import teacher_ensemble_raw41  # noqa: E402
from train_v9_kd import MultiOriginKDOperationalDataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--analog-dropout", type=float, default=0.50)
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument(
        "--real-pool-dir", default="/home/stardustnuke/.cache/basin/neon_real_v3_final"
    )
    ap.add_argument(
        "--scm-pool-dir", default="/home/stardustnuke/.cache/basin/neon_scm"
    )
    ap.add_argument("--source-power", type=float, default=-0.75)
    ap.add_argument("--univar-downweight", type=float, default=0.35)
    ap.add_argument("--likeness-beta", type=float, default=0.42)
    ap.add_argument("--add-v2-boost", type=float, default=1.85)
    ap.add_argument("--real-share", type=float, default=0.48)
    ap.add_argument("--kernel-share", type=float, default=0.20)
    ap.add_argument("--scm-share", type=float, default=0.14)
    ap.add_argument("--tsmixup-prob", type=float, default=0.35)
    ap.add_argument("--cov-dropout-prob", type=float, default=0.18)
    ap.add_argument("--distractor-prob", type=float, default=0.14)
    ap.add_argument("--decoupled-prob", type=float, default=0.10)
    ap.add_argument("--all-distractor-prob", type=float, default=0.12)
    ap.add_argument("--calm-decouple-prob", type=float, default=0.0)
    ap.add_argument("--diff-aug-prob", type=float, default=0.06)
    ap.add_argument("--cov-weight", type=float, default=0.40)
    ap.add_argument("--fused-weight", type=float, default=0.35)
    ap.add_argument("--w-pinball", type=float, default=0.72)
    ap.add_argument("--w-smooth-l1", type=float, default=0.16)
    ap.add_argument("--w-rel", type=float, default=0.12)
    ap.add_argument("--near-h-boost", type=float, default=0.65)
    ap.add_argument("--near-h-tau", type=float, default=14.0)
    ap.add_argument("--smooth-cap", type=float, default=3.5)
    ap.add_argument("--extrap-cap", type=float, default=3.0)
    ap.add_argument("--patch-size", type=int, default=32, choices=[16, 32])
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--num-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=960)
    ap.add_argument("--group-every", type=int, default=2)
    ap.add_argument("--anchor-init-bias", type=float, default=2.2)
    ap.add_argument("--use-enc-only-group", action="store_true")
    ap.add_argument("--use-logv-self-bias", action="store_true")
    ap.add_argument("--self-bias-floor", type=float, default=0.0)
    ap.add_argument("--use-calm-cov-gate", action="store_true")
    ap.add_argument("--no-last-patch-skip", action="store_true")
    ap.add_argument("--use-quad-trend", action="store_true")
    ap.add_argument("--safe-quad-trend", action="store_true")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--teacher-ckpts", default="")
    ap.add_argument("--teacher-weights", default="")
    ap.add_argument("--kd-weight", type=float, default=0.0)
    ap.add_argument("--kd-mirror", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=15000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-snapshots-from", type=int, default=90000)
    ap.add_argument("--seed", type=int, default=94)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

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

    cfg = BasinNextV9Config(
        patch_size=args.patch_size,
        max_context_patches=2048 // args.patch_size,
        logn_ref_time=float(2048 // args.patch_size),
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        group_every=args.group_every,
        dropout=args.dropout,
        use_surgical_copy=True,
        analog_dropout=args.analog_dropout,
        use_causal_conv_stem=True,
        use_causal_cov_alarm=True,
        use_quad_trend=args.use_quad_trend,
        safe_quad_trend=args.safe_quad_trend,
        use_self_bias=True,
        use_logv_self_bias=args.use_logv_self_bias,
        self_bias_floor=args.self_bias_floor,
        use_calm_cov_gate=args.use_calm_cov_gate,
        use_last_patch_skip=(not args.no_last_patch_skip),
        use_sink_token=True,
        use_enc_only_group=args.use_enc_only_group,
        anchor_init_bias=args.anchor_init_bias,
    )
    model = BasinNextV9(cfg).to(device)
    n_params = count_parameters(model)
    print(
        f"=== BasinNextV9-PRO [{args.name}] | params={n_params:,} ({n_params / 1e6:.2f}M) "
        f"| p={cfg.patch_size} L={cfg.num_layers} d={cfg.d_model} ff={cfg.d_ff} logv_sb={cfg.use_logv_self_bias} last_skip={cfg.use_last_patch_skip} enc_only_grp={cfg.use_enc_only_group} safe_q={cfg.safe_quad_trend} anc_b={cfg.anchor_init_bias} ===",
        flush=True,
    )
    assert n_params <= 30_000_000, f"Parameter cap exceeded: {n_params:,}"  # nosec B101 - shape and argument checks during research runs

    if args.init_from and not args.resume:
        ickpt = torch.load(args.init_from, map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
        model.load_state_dict(
            ickpt.get("ema_state_dict") or ickpt["state_dict"], strict=True
        )
        print(
            f"Warm-started {args.name} from {args.init_from} (step={ickpt.get('step')})",
            flush=True,
        )

    teachers, teacher_weights = [], []
    if args.teacher_ckpts and args.kd_weight > 0.0:
        tpaths = [s.strip() for s in args.teacher_ckpts.split(",") if s.strip()]
        tweights = (
            [float(x) for x in args.teacher_weights.split(",") if x.strip()]
            if args.teacher_weights
            else [1.0] * len(tpaths)
        )
        assert len(tweights) == len(tpaths)  # nosec B101 - shape and argument checks during research runs
        for tp in tpaths:
            tm, _ = load_basin_next_checkpoint(tp, device)
            for p_t in tm.parameters():
                p_t.requires_grad_(False)
            teachers.append(tm)
        teacher_weights = tweights
        print(
            f"Loaded {len(teachers)} teachers for 41-q KD (w={teacher_weights}, kd_w={args.kd_weight}, mirror={args.kd_mirror})",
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
    origins_seen = 0
    best_val2 = 1e9
    best_full = 1e9

    val2_path = ROOT / "data/05_benchmarks/val_add_v2/cases.parquet"
    val2_cases = val2_contexts = val2_naive = None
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
        origins_seen = int(ckpt.get("origins_seen", 0))
        if "opt_state_dict" in ckpt:
            opt.load_state_dict(ckpt["opt_state_dict"])
        print(
            f"Resumed {args.name} from step {start_step:,} (origins={origins_seen:,})",
            flush=True,
        )

    real_pool = RealPool(
        Path(args.real_pool_dir),
        split_mode="all67",
        split_json=ROOT / "experiments/neon/real_source_split.json",
        source_power=args.source_power,
        univar_downweight=args.univar_downweight,
        likeness_beta=args.likeness_beta,
        add_v2_boost=args.add_v2_boost,
    )
    scm_pool = (
        RealPool(
            Path(args.scm_pool_dir),
            split_mode="all67",
            meta_name="scm_pool_meta.parquet",
            bin_name="scm_pool.f32",
        )
        if (Path(args.scm_pool_dir) / "scm_pool.f32").exists()
        else None
    )

    ds = MultiOriginKDOperationalDataset(
        real_pool,
        scm_pool,
        patch_size=cfg.patch_size,
        batch_size=args.batch_size,
        real_share=args.real_share,
        kernel_share=args.kernel_share,
        scm_share=args.scm_share,
        tsmixup_prob=args.tsmixup_prob,
        cov_dropout_prob=args.cov_dropout_prob,
        distractor_prob=args.distractor_prob,
        decoupled_prob=args.decoupled_prob,
        all_distractor_prob=args.all_distractor_prob,
        calm_decouple_prob=args.calm_decouple_prob,
        diff_aug_prob=args.diff_aug_prob,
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
        "l_pin": 0.0,
        "l_sm": 0.0,
        "l_rel": 0.0,
        "target_rel": 0.0,
        "base_rel": 0.0,
        "l_kd": 0.0,
    }

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        cur_lr = lr_at(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in acc}
        for _ in range(args.grad_accum):
            ctx, futs_all, roles, vmask, origins = next(it)
            origins_seen += ctx.shape[0] * len(origins)
            ctx = ctx.to(device, non_blocking=True)
            futs_all = futs_all.to(device, non_blocking=True)
            roles = roles.to(device, non_blocking=True)
            vmask = vmask.to(device, non_blocking=True)

            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                out = model(ctx, roles=roles, var_mask=vmask, origins=origins)
                loss, m = v9_multi_origin_loss(
                    out,
                    futs_all,
                    roles,
                    vmask,
                    model.dense_levels,
                    model.dense_med_idx,
                    cov_weight=args.cov_weight,
                    fused_weight=args.fused_weight,
                    w_pinball=args.w_pinball,
                    w_smooth_l1=args.w_smooth_l1,
                    w_rel=args.w_rel,
                    near_h_boost=args.near_h_boost,
                    near_h_tau=args.near_h_tau,
                    smooth_cap=args.smooth_cap,
                    extrap_cap=args.extrap_cap,
                )
                l_kd_val = 0.0
                if teachers:
                    t_raw41 = teacher_ensemble_raw41(
                        teachers,
                        teacher_weights,
                        ctx,
                        roles,
                        vmask,
                        mirror=args.kd_mirror,
                    )
                    loc_l = out["anc_loc"][:, :, -1, None, None]
                    sc_l = out["anc_scale"][:, :, -1, None, None].clamp_min(1e-12)
                    mase_l = out["anc_mase"][:, :, -1].clamp_min(1e-12)
                    t_z41 = torch.asinh(((t_raw41 - loc_l) / sc_l).clamp(-1e5, 1e5))
                    s_z_b = out["base_z_all"][:, :, -1].double()
                    s_z_f = out["fused_z_last"].double()
                    mi = model.dense_med_idx
                    rw_kd = (
                        torch.where(
                            roles == 0,
                            torch.ones_like(roles, dtype=torch.float64),
                            torch.full_like(
                                roles, args.cov_weight, dtype=torch.float64
                            ),
                        )
                        * vmask.double()
                    )
                    sb_kd = (
                        sc_l[..., 0, 0]
                        / torch.maximum(
                            mase_l, (1.0 / args.smooth_cap) * sc_l[..., 0, 0]
                        )
                    ).clamp(1.0, args.smooth_cap)
                    err_q_b = (s_z_b - t_z41).abs().clamp_max(5.0).mean(dim=(-1, -2))
                    err_m_b = (
                        (s_z_b[..., mi] - t_z41[..., mi])
                        .abs()
                        .clamp_max(5.0)
                        .mean(dim=-1)
                    )
                    err_q_f = (s_z_f - t_z41).abs().clamp_max(5.0).mean(dim=(-1, -2))
                    err_m_f = (
                        (s_z_f[..., mi] - t_z41[..., mi])
                        .abs()
                        .clamp_max(5.0)
                        .mean(dim=-1)
                    )
                    kd_per_s = (
                        2.0
                        * (
                            0.55 * (0.50 * err_q_b + 0.50 * err_m_b)
                            + 0.45 * (0.50 * err_q_f + 0.50 * err_m_f)
                        )
                        * sb_kd
                    )
                    l_kd = (
                        (kd_per_s * rw_kd).sum() / rw_kd.sum().clamp_min(1.0)
                    ).float()
                    l_kd_val = float(l_kd.item())
                    loss = (1.0 - args.kd_weight) * loss + args.kd_weight * l_kd

            (loss / args.grad_accum).backward()
            m["l_kd"] = l_kd_val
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
            elapsed_m = (time.time() - t_start) / 60.0
            rate_m_hr = (origins_seen / 1e6) / max(elapsed_m / 60.0, 1e-4)
            print(
                f"step {step:6d}/{args.steps} | lr={cur_lr:.2e} | loss={avg['loss']:.4f} "
                f"(pin={avg['l_pin']:.3f} sm={avg['l_sm']:.3f} rel={avg['l_rel']:.3f} kd={avg['l_kd']:.3f} tgt={avg['target_rel']:.3f} base={avg['base_rel']:.3f}) "
                f"| gnorm={float(grad_norm):.2f} | orig={origins_seen / 1e6:.2f}M ({rate_m_hr:.1f}M/h) | vram={vram:.2f}GiB",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"step": step, "lr": cur_lr, "origins": origins_seen, **avg}
                    )
                    + "\n"
                )
            acc = {k: 0.0 for k in acc}

        if step % args.eval_every == 0 or step == args.steps:
            backup = ema.apply_to(model)
            model.eval()
            rep = {}
            if val2_cases is not None:
                r_f, r_b, r_nc = eval_val_add_v2_v9(
                    model, val2_cases, val2_contexts, val2_naive, device, batch_size=32
                )
                rep["val_add_v2"] = r_f
                rep["val_add_v2_base"] = r_b
                rep["val_add_v2_nocov"] = r_nc
                print(
                    f"  [ZERO-SHOT val_add_v2 step {step}] FUSED nMASE={r_f['nMASE']:.4f} (med={r_f['median_case']:.4f}, nCRPS={r_f['nCRPS']:.4f}) "
                    f"| BASE={r_b['nMASE']:.4f} (med={r_b['median_case']:.4f}) "
                    f"| nocov={r_nc['nMASE']:.4f} (cov_gain={r_nc['nMASE'] - r_f['nMASE']:+.4f}) "
                    f"| vs TS(0.4221): {(0.4221 - r_f['nMASE']) / 0.4221 * 100:+.2f}%",
                    flush=True,
                )
            if step == args.steps or step % (2 * args.eval_every) == 0:
                v4_rep = evaluate_model_on_v4(
                    model,
                    device,
                    batch_size=32,
                    modes=("raw", "nocov", "sym"),
                    save_prefix=(out_dir / f"v4_step{step}")
                    if step == args.steps
                    else None,
                    measure_latency=(step == args.steps),
                    apply_guard=True,
                )
                rep["dev_v4"] = v4_rep
                r_s = v4_rep["modes"]["sym"]
                print(
                    f"  [DEV v4 step {step}] sym full={r_s['full']['nMASE']:.4f} (med={r_s['full']['median_case']:.4f}) "
                    f"| unseen20={r_s['unseen20']['nMASE']:.4f} (med={r_s['unseen20']['median_case']:.4f})",
                    flush=True,
                )
                if "latency_ungraphed" in v4_rep:
                    print(f"  [LATENCY] {v4_rep['latency_ungraphed']}", flush=True)
            model.load_state_dict(backup, strict=True)
            model.train()

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"eval_step": step, "origins": origins_seen, "report": rep}
                    )
                    + "\n"
                )

            payload = {
                "model_version": "v9",
                "config": asdict(cfg),
                "args": vars(args),
                "step": step,
                "origins_seen": origins_seen,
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
            if "val_add_v2" in rep and rep["val_add_v2"]["nMASE"] < best_val2:
                best_val2 = rep["val_add_v2"]["nMASE"]
                torch.save(payload, out_dir / "best_val_add_v2.pt")
            if (
                "dev_v4" in rep
                and rep["dev_v4"]["modes"]["sym"]["full"]["nMASE"] < best_full
            ):
                best_full = rep["dev_v4"]["modes"]["sym"]["full"]["nMASE"]
                torch.save(payload, out_dir / "best_full.pt")

    print(
        f"=== FINISHED {args.name} in {(time.time() - t_start) / 60:.1f} min | orig={origins_seen / 1e6:.2f}M | best_val2={best_val2:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
