"""BasinNext V11b Bidirectional p=16 Mixed-Covariate Mirror KD Trainer (`train_v11_bidir_kd.py`):
- Warm-starts from BasinNextV9Bidir (29.26M, p=16, 27.0-27.7 ms un-graphed across L=128/256/1024, ZERO up128!).
- Upgrades native V=1 gated self-projection (`--apply-v1-self`, 0 extra params, exact pad=True parity).
- Mixed-Covariate Mirror KD from heterogeneous Causal (p=32 & p=16) teachers into Bidirectional Global-InstanceNorm p=16:
    * For L >= 256: uses `--teacher-weights` & `--kd-weight` (full super-teacher consensus!)
    * For L <= 128: uses `--short-teacher-weights` & `--short-kd-weight` (protects sharp native p=16 resolution from p=32 blur!)
- End-to-End Dual-Pass Calibration Loss (`--dual-cal-prob`): packs [ctx_cov, ctx_off] in ONE pass.
- Strict zero-shot `val_add_v4` (14 unseen sources, NO up128!) audit every `--eval-every` steps.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))
sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
sys.path.insert(0, str(ROOT / "src/05_model_training"))
sys.path.insert(0, str(ROOT / "experiments/neon"))

import eval_candidate as ec  # noqa: E402
from data_pipeline import RealPool  # noqa: E402
from eval_v4 import load_basin_next_checkpoint  # noqa: E402
from model import count_parameters  # noqa: E402
from model_v9 import _asinh_single_loss, v9_multi_origin_loss  # noqa: E402
from model_v9_bidir import BasinNextV9Bidir, BasinNextV9BidirConfig  # noqa: E402
from train_next import EMA, lr_at, make_param_groups  # noqa: E402
from train_v9_bidir import BidirOperationalDataset, teacher_ensemble_raw41  # noqa: E402


def _eval_val4_native(
    model, v4_cases, v4_ctx, v4_naive, pub_ts, pub_c3, device, pad=True
):
    """Evaluate strictly zero-shot on val_add_v4 at NATIVE p=16 resolution (NO 3-call up128 hack!)."""
    ec.device = device
    ts_m, c3_m = pub_ts["_mase"], pub_c3["_mase"]
    ts_pd, c3_pd = pub_ts["per_dataset_nMASE"], pub_c3["per_dataset_nMASE"]
    from backtest_gate import predict_pair

    q_cov, q_off = predict_pair(
        model, v4_cases, v4_ctx, pad=pad, upsample_max_len=0, upsample_w=0.0
    )
    q_mix = (0.5 * q_cov + 0.5 * q_off).astype(np.float32)
    out = {}
    for k, q in (("cov", q_cov), ("off", q_off), ("mix", q_mix)):
        r = ec.score(v4_cases, v4_ctx, v4_naive, q, with_cases=True)
        m = r.pop("_mase")
        ok_ts = np.isfinite(m) & np.isfinite(ts_m)
        ok_c3 = np.isfinite(m) & np.isfinite(c3_m)
        r["WR_TS"] = float((m[ok_ts] < ts_m[ok_ts]).mean() * 100.0)
        r["WR_C3"] = float((m[ok_c3] < c3_m[ok_c3]).mean() * 100.0)
        r["best_ds"] = int(
            sum(1 for g in ts_pd if r["per_dataset_nMASE"][g] < min(ts_pd[g], c3_pd[g]))
        )
        r["vsTS_ds"] = int(
            sum(1 for g in ts_pd if r["per_dataset_nMASE"][g] < ts_pd[g])
        )
        out[k] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.4e-4)
    ap.add_argument("--min-lr", type=float, default=8e-6)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--ema-decay", type=float, default=0.9988)
    ap.add_argument("--apply-v1-self", action="store_true")
    # Data & augmentations
    ap.add_argument(
        "--real-pool-dir", default="/home/stardustnuke/.cache/basin/neon_real_v3_final"
    )
    ap.add_argument(
        "--scm-pool-dir", default="/home/stardustnuke/.cache/basin/neon_scm"
    )
    ap.add_argument("--source-power", type=float, default=-0.80)
    ap.add_argument("--univar-downweight", type=float, default=0.35)
    ap.add_argument("--likeness-beta", type=float, default=0.35)
    ap.add_argument("--add-v2-boost", type=float, default=1.60)
    ap.add_argument("--real-share", type=float, default=0.44)
    ap.add_argument("--kernel-share", type=float, default=0.20)
    ap.add_argument("--scm-share", type=float, default=0.14)
    ap.add_argument("--tsmixup-prob", type=float, default=0.35)
    ap.add_argument("--cov-dropout-prob", type=float, default=0.16)
    ap.add_argument("--distractor-prob", type=float, default=0.08)
    ap.add_argument("--decoupled-prob", type=float, default=0.05)
    ap.add_argument("--all-distractor-prob", type=float, default=0.08)
    ap.add_argument("--calm-decouple-prob", type=float, default=0.05)
    ap.add_argument("--diff-aug-prob", type=float, default=0.0)
    # Balanced loss
    ap.add_argument("--cov-weight", type=float, default=0.50)
    ap.add_argument("--fused-weight", type=float, default=0.35)
    ap.add_argument("--w-pinball", type=float, default=0.70)
    ap.add_argument("--w-smooth-l1", type=float, default=0.20)
    ap.add_argument("--w-rel", type=float, default=0.10)
    ap.add_argument("--near-h-boost", type=float, default=0.45)
    ap.add_argument("--near-h-tau", type=float, default=20.0)
    ap.add_argument("--smooth-cap", type=float, default=4.0)
    ap.add_argument("--extrap-cap", type=float, default=3.5)
    # Dual-pass calibration
    ap.add_argument("--dual-cal-prob", type=float, default=0.25)
    ap.add_argument("--off-loss-weight", type=float, default=0.18)
    ap.add_argument("--mix-loss-weight", type=float, default=0.27)
    # Mixed-Covariate Mirror KD with short-context p=16 protection
    ap.add_argument("--teacher-ckpts", required=True)
    ap.add_argument("--teacher-weights", required=True)
    ap.add_argument("--short-teacher-weights", default="")
    ap.add_argument("--kd-weight", type=float, default=0.55)
    ap.add_argument("--short-kd-weight", type=float, default=0.38)
    ap.add_argument("--kd-mirror", action="store_true")
    ap.add_argument("--teacher-cov-mix", type=float, default=0.62)
    # Bookkeeping
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-snapshots-from", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=311)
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

    ickpt = torch.load(args.init_from, map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
    cfg_d = dict(ickpt["config"])
    if args.apply_v1_self:
        cfg_d["apply_v1_self"] = True
    cfg = BasinNextV9BidirConfig(**cfg_d)
    model = BasinNextV9Bidir(cfg).to(device)
    src_sd = ickpt.get("ema_state_dict") or ickpt["state_dict"]
    model.load_state_dict(src_sd, strict=True)

    n_params = count_parameters(model)
    assert n_params <= 30_000_000, f"Over 30M cap: {n_params:,}"  # nosec B101 - shape and argument checks during research runs
    print(
        f"=== V11b Bidir-p16 Grand KD [{args.name}] | warm={args.init_from} | params={n_params:,} ({n_params / 1e6:.2f}M) ===",
        flush=True,
    )
    print(
        f"    cfg: p={cfg.patch_size} v1_self={cfg.apply_v1_self} enc_only={cfg.use_enc_only_group} quad={cfg.use_quad_trend} safeq={cfg.safe_quad_trend}",
        flush=True,
    )

    tpaths = [s.strip() for s in args.teacher_ckpts.split(",") if s.strip()]
    tweights_long = [float(x) for x in args.teacher_weights.split(",") if x.strip()]
    tweights_short = (
        [float(x) for x in args.short_teacher_weights.split(",") if x.strip()]
        if args.short_teacher_weights
        else tweights_long
    )
    assert len(tweights_long) == len(tpaths) == len(tweights_short)  # nosec B101 - shape and argument checks during research runs
    teachers = []
    for tp in tpaths:
        tm, _ = load_basin_next_checkpoint(tp, device)
        if hasattr(tm, "blocks"):
            for blk in tm.blocks:
                if getattr(blk, "group_attn", None) is not None and hasattr(
                    blk.group_attn, "apply_v1_self"
                ):
                    blk.group_attn.apply_v1_self = True
        for p_t in tm.parameters():
            p_t.requires_grad_(False)
        teachers.append(tm)
    print(
        f"Loaded {len(teachers)} teachers | long_w={tweights_long} (kd={args.kd_weight}) | short_w={tweights_short} (kd={args.short_kd_weight}) | mirror={args.kd_mirror} cov_mix={args.teacher_cov_mix}",
        flush=True,
    )

    ema = EMA(model, decay=args.ema_decay)
    opt = torch.optim.AdamW(
        make_param_groups(model, args.lr, args.wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    # Load strictly zero-shot val_add_v4 + cached published baselines (ZERO NASA!)
    val_dir = ROOT / "data/05_benchmarks/val_add_v4"
    v4_cases = pd.read_parquet(val_dir / "cases.parquet")
    ec.WEIGHTS.update(
        {
            k: (v["weight"], v["pair"])
            for k, v in json.loads((val_dir / "sources.json").read_text()).items()
        }
    )
    v4_ctx = [
        np.asarray(v, np.float32)[:n]
        for v, n in zip(v4_cases["values"], v4_cases["context_length"])
    ]
    v4_naive = ec.naive_of(v4_cases, v4_ctx)
    pub_ts = ec.score(
        v4_cases,
        v4_ctx,
        v4_naive,
        np.load(
            ROOT / "results/basin_next/val_add_v4_cache/val_add_v4_timestral_28m.npz"
        )["quantiles"],
        with_cases=True,
    )
    pub_c3 = ec.score(
        v4_cases,
        v4_ctx,
        v4_naive,
        np.load(
            ROOT / "results/basin_next/val_add_v4_cache/val_add_v4_chronos3_tiny.npz"
        )["quantiles"],
        with_cases=True,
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

    ds = BidirOperationalDataset(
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

    loss_kw = dict(
        w_pinball=args.w_pinball,
        w_smooth_l1=args.w_smooth_l1,
        w_rel=args.w_rel,
        near_h_boost=args.near_h_boost,
        near_h_tau=args.near_h_tau,
        smooth_cap=args.smooth_cap,
        extrap_cap=args.extrap_cap,
    )
    rng_step = np.random.default_rng(args.seed + 991)
    t_start = time.time()
    windows_seen = 0
    best_w_cov = 1e9
    best_w_mix = 1e9
    acc = {
        "loss": 0.0,
        "l_pin": 0.0,
        "l_off": 0.0,
        "l_mix": 0.0,
        "l_kd": 0.0,
        "target_rel": 0.0,
        "base_rel": 0.0,
    }

    model.train()
    for step in range(1, args.steps + 1):
        cur_lr = lr_at(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in acc}
        for _ in range(args.grad_accum):
            ctx, futs_all, roles, vmask = next(it)
            b_sz, v_sz, l_cur = ctx.shape
            # Respect VRAM budget on p=16 (BidirOperationalDataset floors L>=512 at 36 and L>=1024 at 24)
            max_b = (
                12
                if l_cur >= 1920
                else (
                    16 if l_cur >= 1024 else (24 if l_cur >= 512 else args.batch_size)
                )
            )
            if b_sz > max_b:
                ctx = ctx[:max_b]
                futs_all = futs_all[:max_b]
                roles = roles[:max_b]
                vmask = vmask[:max_b]
                b_sz = max_b
            windows_seen += b_sz
            ctx = ctx.to(device, non_blocking=True)
            futs_all = futs_all.to(device, non_blocking=True)
            roles = roles.to(device, non_blocking=True)
            vmask = vmask.to(device, non_blocking=True)

            do_dual = (
                (v_sz > 1)
                and (args.dual_cal_prob > 0.0)
                and (rng_step.random() < args.dual_cal_prob)
                and (b_sz * v_sz * l_cur <= 130_000)
            )
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                if do_dual:
                    ctx_off = ctx.clone()
                    ctx_off[:, 1:] = float("nan")
                    vm_off = vmask.clone()
                    vm_off[:, 1:] = False
                    out2 = model(
                        torch.cat([ctx, ctx_off], dim=0),
                        roles=roles.repeat(2, 1),
                        var_mask=torch.cat([vmask, vm_off], dim=0),
                    )
                    out_c = {
                        k: (v[:b_sz] if isinstance(v, torch.Tensor) else v)
                        for k, v in out2.items()
                    }
                    loss_c, m = v9_multi_origin_loss(
                        out_c,
                        futs_all,
                        roles,
                        vmask,
                        model.dense_levels,
                        model.dense_med_idx,
                        cov_weight=args.cov_weight,
                        fused_weight=args.fused_weight,
                        **loss_kw,
                    )
                    tw_last = torch.ones((b_sz,), dtype=torch.float64, device=device)
                    y_tgt = futs_all[:, 0, -1]
                    loc_t = out_c["anc_loc"][:, 0, -1]
                    sc_t = out_c["anc_scale"][:, 0, -1]
                    mase_t = out_c["anc_mase"][:, 0, -1]
                    zl_t = out_c["z_last"][:, 0, -1]

                    zb_c, zb_o = (
                        out2["base_z_all"][:b_sz, 0, -1],
                        out2["base_z_all"][b_sz:, 0, -1],
                    )
                    zf_c, zf_o = (
                        out2["fused_z_last"][:b_sz, 0],
                        out2["fused_z_last"][b_sz:, 0],
                    )

                    l_off_b, *_ = _asinh_single_loss(
                        zb_o,
                        y_tgt,
                        loc_t,
                        sc_t,
                        mase_t,
                        zl_t,
                        tw_last,
                        model.dense_levels,
                        model.dense_med_idx,
                        **loss_kw,
                    )
                    l_off_f, *_ = _asinh_single_loss(
                        zf_o,
                        y_tgt,
                        loc_t,
                        sc_t,
                        mase_t,
                        zl_t,
                        tw_last,
                        model.dense_levels,
                        model.dense_med_idx,
                        **loss_kw,
                    )
                    l_off = (
                        1.0 - args.fused_weight
                    ) * l_off_b + args.fused_weight * l_off_f

                    zb_m = 0.5 * (zb_c + zb_o)
                    zf_m = 0.5 * (zf_c + zf_o)
                    l_mix_b, *_ = _asinh_single_loss(
                        zb_m,
                        y_tgt,
                        loc_t,
                        sc_t,
                        mase_t,
                        zl_t,
                        tw_last,
                        model.dense_levels,
                        model.dense_med_idx,
                        **loss_kw,
                    )
                    l_mix_f, *_ = _asinh_single_loss(
                        zf_m,
                        y_tgt,
                        loc_t,
                        sc_t,
                        mase_t,
                        zl_t,
                        tw_last,
                        model.dense_levels,
                        model.dense_med_idx,
                        **loss_kw,
                    )
                    l_mix = (
                        1.0 - args.fused_weight
                    ) * l_mix_b + args.fused_weight * l_mix_f

                    w_cov = 1.0 - args.off_loss_weight - args.mix_loss_weight
                    loss = (
                        w_cov * loss_c
                        + args.off_loss_weight * l_off
                        + args.mix_loss_weight * l_mix
                    )
                    m["l_off"] = float(l_off.item())
                    m["l_mix"] = float(l_mix.item())
                    out_for_kd = out_c
                    out_off_kd = {"base_z_last": zb_o, "fused_z_last": zf_o}
                else:
                    out = model(ctx, roles=roles, var_mask=vmask)
                    loss, m = v9_multi_origin_loss(
                        out,
                        futs_all,
                        roles,
                        vmask,
                        model.dense_levels,
                        model.dense_med_idx,
                        cov_weight=args.cov_weight,
                        fused_weight=args.fused_weight,
                        **loss_kw,
                    )
                    m["l_off"] = 0.0
                    m["l_mix"] = 0.0
                    out_for_kd = out
                    out_off_kd = None

                # Smart length-aware Mixed-Covariate Mirror KD!
                tw_cur = tweights_short if l_cur <= 128 else tweights_long
                kdw_cur = args.short_kd_weight if l_cur <= 128 else args.kd_weight
                t_cov = teacher_ensemble_raw41(
                    teachers, tw_cur, ctx, roles, vmask, mirror=args.kd_mirror
                )
                t_off = None
                if v_sz > 1 and (args.teacher_cov_mix < 1.0 or out_off_kd is not None):
                    ctx_o_t = ctx.clone()
                    ctx_o_t[:, 1:] = float("nan")
                    vm_o_t = vmask.clone()
                    vm_o_t[:, 1:] = False
                    t_off = teacher_ensemble_raw41(
                        teachers, tw_cur, ctx_o_t, roles, vm_o_t, mirror=args.kd_mirror
                    )
                t_raw41 = t_cov.clone()
                if t_off is not None and args.teacher_cov_mix < 1.0:
                    t_raw41[:, 0] = (
                        args.teacher_cov_mix * t_cov[:, 0]
                        + (1.0 - args.teacher_cov_mix) * t_off[:, 0]
                    )

                loc_l = out_for_kd["anc_loc"][:, :, -1, None, None]
                sc_l = out_for_kd["anc_scale"][:, :, -1, None, None].clamp_min(1e-12)
                mase_l = out_for_kd["anc_mase"][:, :, -1].clamp_min(1e-12)
                t_z41 = torch.asinh(((t_raw41 - loc_l) / sc_l).clamp(-1e5, 1e5))
                s_z_b = out_for_kd["base_z_all"][:, :, -1].double()
                s_z_f = out_for_kd["fused_z_last"].double()
                mi = model.dense_med_idx
                rw_kd = (
                    torch.where(
                        roles == 0,
                        torch.ones_like(roles, dtype=torch.float64),
                        torch.full_like(roles, args.cov_weight, dtype=torch.float64),
                    )
                    * vmask.double()
                )
                sb_kd = (
                    sc_l[..., 0, 0]
                    / torch.maximum(mase_l, (1.0 / args.smooth_cap) * sc_l[..., 0, 0])
                ).clamp(1.0, args.smooth_cap)
                err_q_b = (s_z_b - t_z41).abs().clamp_max(5.0).mean(dim=(-1, -2))
                err_m_b = (
                    (s_z_b[..., mi] - t_z41[..., mi]).abs().clamp_max(5.0).mean(dim=-1)
                )
                err_q_f = (s_z_f - t_z41).abs().clamp_max(5.0).mean(dim=(-1, -2))
                err_m_f = (
                    (s_z_f[..., mi] - t_z41[..., mi]).abs().clamp_max(5.0).mean(dim=-1)
                )
                kd_per_s = (
                    2.0
                    * (
                        0.55 * (0.50 * err_q_b + 0.50 * err_m_b)
                        + 0.45 * (0.50 * err_q_f + 0.50 * err_m_f)
                    )
                    * sb_kd
                )
                l_kd = ((kd_per_s * rw_kd).sum() / rw_kd.sum().clamp_min(1.0)).float()
                if out_off_kd is not None and t_off is not None:
                    t_off_z = torch.asinh(
                        ((t_off[:, 0] - loc_l[:, 0]) / sc_l[:, 0]).clamp(-1e5, 1e5)
                    )
                    so_b = out_off_kd["base_z_last"].double()
                    so_f = out_off_kd["fused_z_last"].double()
                    sb_t = sb_kd[:, 0]
                    eo_b = 0.50 * (so_b - t_off_z).abs().clamp_max(5.0).mean(
                        dim=(-1, -2)
                    ) + 0.50 * (so_b[..., mi] - t_off_z[..., mi]).abs().clamp_max(
                        5.0
                    ).mean(dim=-1)
                    eo_f = 0.50 * (so_f - t_off_z).abs().clamp_max(5.0).mean(
                        dim=(-1, -2)
                    ) + 0.50 * (so_f[..., mi] - t_off_z[..., mi]).abs().clamp_max(
                        5.0
                    ).mean(dim=-1)
                    l_kd_off = (2.0 * (0.55 * eo_b + 0.45 * eo_f) * sb_t).mean().float()
                    l_kd = 0.70 * l_kd + 0.30 * l_kd_off
                m["l_kd"] = float(l_kd.item())
                loss = (1.0 - kdw_cur) * loss + kdw_cur * l_kd

            (loss / args.grad_accum).backward()
            for k in step_m:
                step_m[k] += m[k] / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(grad_norm):
            opt.step()
            ema.update(model)

        for k in acc:
            acc[k] += step_m[k]

        if step % args.log_every == 0 or step == 1:
            n_avg = 1 if step == 1 else args.log_every
            avg = {k: round(v / n_avg, 4) for k, v in acc.items()}
            vram = (
                torch.cuda.max_memory_allocated() / 2**30
                if device.type == "cuda"
                else 0.0
            )
            elapsed_m = (time.time() - t_start) / 60.0
            rate_m_hr = (windows_seen / 1e6) / max(elapsed_m / 60.0, 1e-4)
            print(
                f"step {step:6d}/{args.steps} | lr={cur_lr:.2e} | loss={avg['loss']:.4f} "
                f"(pin={avg['l_pin']:.3f} kd={avg['l_kd']:.3f} off={avg['l_off']:.3f} mix={avg['l_mix']:.3f} tgt={avg['target_rel']:.3f}) "
                f"| gnorm={float(grad_norm):.2f} | win={windows_seen / 1e6:.2f}M ({rate_m_hr:.2f}M/h) | vram={vram:.2f}GiB",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"step": step, "lr": cur_lr, "origins": windows_seen, **avg}
                    )
                    + "\n"
                )
            acc = {k: 0.0 for k in acc}

        if step % args.eval_every == 0 or step == args.steps:
            backup = ema.apply_to(model)
            model.eval()
            rep = _eval_val4_native(
                model, v4_cases, v4_ctx, v4_naive, pub_ts, pub_c3, device, pad=True
            )
            for tag_k in ("cov", "off", "mix"):
                r = rep[tag_k]
                print(
                    f"  [val_add_v4 NATIVE step {step:6d} {tag_k:3s}] w={r['nMASE_w']:.4f} old8={r['nMASE_old8']:.4f} new6={r['nMASE_new']:.4f} "
                    f"7src={r['nMASE_7']:.4f} nCRPS={r['nCRPS']:.4f} med={r['median_case']:.4f} geom={r['case_geomean']:.4f} "
                    f"WR={r['WR_TS']:.1f}%/{r['WR_C3']:.1f}% best={r['best_ds']}/14 vsTS={r['vsTS_ds']}/14",
                    flush=True,
                )
            model.load_state_dict(backup, strict=True)
            model.train()

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"eval_step": step, "origins": windows_seen, "val_add_v4": rep}
                    )
                    + "\n"
                )

            payload = {
                "model_version": "v9_bidir",
                "config": asdict(cfg),
                "args": vars(args),
                "step": step,
                "origins_seen": windows_seen,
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
            if rep["cov"]["nMASE_w"] < best_w_cov:
                best_w_cov = rep["cov"]["nMASE_w"]
                torch.save(
                    {
                        k: payload[k]
                        for k in ("model_version", "config", "step", "ema_state_dict")
                    },
                    out_dir / "best_val4_cov.pt",
                )
            if rep["mix"]["nMASE_w"] < best_w_mix:
                best_w_mix = rep["mix"]["nMASE_w"]
                torch.save(
                    {
                        k: payload[k]
                        for k in ("model_version", "config", "step", "ema_state_dict")
                    },
                    out_dir / "best_val4_mix.pt",
                )

    print(
        f"=== FINISHED {args.name} in {(time.time() - t_start) / 60:.1f} min | win={windows_seen / 1e6:.2f}M | best_cov={best_w_cov:.4f} best_mix={best_w_mix:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
