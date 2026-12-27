"""Stage-3 Frozen-Backbone SurgicalCopyTrend + SafeQ Calibration Across ALL Lengths (L=64..1920).

Freezes 100% of `model.core.*` (214.6M params, held in `.eval()` mode with `@torch.no_grad()`),
and calibrates ONLY `model.surgical_copy.*` (~185K params) with `analog_dropout = 0.0` across
ALL context lengths `L in {64, 128, 256, 512, 1024, 1920}` so `SurgicalCopyTrend` learns both:
  - Short-context (`L < 224`) regime where self-check switches to tight match gating
  - Long-context (`L >= 256`) exact copy + un-choked linear / damped / SafeQ trends

Because the 214.6M backbone never runs backward, 2,500 steps finish in ~2-4 minutes (~$0.05 on RTX 4090)!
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
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parents[2]
for sub in (
    "src/18_basin_220m",
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
):
    sys.path.insert(0, str(ROOT / sub))

from data_220m import HORIZON, FastRealPool, FixedBucketOperationalDataset  # noqa: E402
from eval_220m_full import load_basin_215m, predict_cases  # noqa: E402
from eval_utils_220m import guarded_all, summarize_nasa  # noqa: E402
from model_220m import Basin220M, FastEMA, FastMultiOriginLoss  # noqa: E402
from nasa_scoring import score_model  # noqa: E402

ALL_LENGTH_BUCKETS = (64, 128, 256, 512, 1024, 2048)
ALL_LENGTH_PROBS = (0.08, 0.22, 0.22, 0.20, 0.16, 0.12)


class AllLengthHeadDataset(IterableDataset):
    """Samples single-origin batches across ALL operational lengths L in {64, 128, 256, 512, 1024, 1920}."""

    def __init__(
        self,
        real_pool: FastRealPool | None,
        scm_pool: FastRealPool | None,
        *,
        bs_by_len: dict[int, int] | None = None,
        real_share: float = 0.44,
        rough_share: float = 0.06,
        machinery_share: float = 0.14,
        machinery_version: int = 9,
        switching_share: float = 0.04,
        kernel_share: float = 0.12,
        scm_share: float = 0.08,
        zoh_prob: float = 0.05,
        seed: int = 123,
    ):
        super().__init__()
        self.base = FixedBucketOperationalDataset(
            real_pool,
            scm_pool,
            real_share=real_share,
            rough_share=rough_share,
            machinery_share=machinery_share,
            machinery_version=machinery_version,
            switching_share=switching_share,
            kernel_share=kernel_share,
            scm_share=scm_share,
            zoh_prob=zoh_prob,
            seed=seed,
        )
        self.bs_by_len = bs_by_len or {
            64: 64,
            128: 64,
            256: 48,
            512: 32,
            1024: 24,
            2048: 16,
        }
        self.seed = seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(
            self.seed + 10007 * wid + np.random.randint(0, 1_000_000)
        )
        while True:
            ctx_len = int(rng.choice(ALL_LENGTH_BUCKETS, p=ALL_LENGTH_PROBS))
            v_bucket = int(rng.choice((2, 6), p=[0.40, 0.60]))
            bs = (
                self.bs_by_len[ctx_len]
                if v_bucket == 6
                else min(96, self.bs_by_len[ctx_len] * 2)
            )
            v_cap_eff = 1 if (v_bucket == 2 and rng.random() < 0.40) else v_bucket

            windows = [
                self.base._sample_one(rng, ctx_len, v_cap_eff) for _ in range(bs)
            ]
            full = np.full((bs, v_bucket, ctx_len + HORIZON), np.nan, dtype=np.float32)
            roles = np.ones((bs, v_bucket), dtype=np.int64)
            roles[:, 0] = 0
            vmask = np.zeros((bs, v_bucket), dtype=bool)
            for i, w in enumerate(windows):
                v = w.shape[0]
                full[i, :v] = w
                vmask[i, :v] = True

            if ctx_len >= 128 and rng.random() < 0.20:
                pad_sim = int(rng.integers(1, 32))
                full[:, :, :pad_sim] = np.nan

            ctx_b = full[:, :, :ctx_len].copy()
            fut_b = full[:, :, ctx_len : ctx_len + HORIZON][:, :, None, :].copy()
            yield (
                torch.from_numpy(ctx_b),
                torch.from_numpy(fut_b),
                torch.from_numpy(roles),
                torch.from_numpy(vmask),
            )


def _eval_val4(
    model: Basin220M, cases, contexts, naive_df, sources_meta, device, up128: bool
):
    preds = guarded_all(
        predict_cases(model, cases, device, batch_size=16, up128=up128, use_base=False),
        contexts,
    )
    rep = summarize_nasa(cases, preds, naive_df)
    per_m = rep["per_dataset_nMASE"]
    grp_a = [k for k, v in sources_meta.items() if v["pair"] is None and k in per_m]
    grp_b = [k for k, v in sources_meta.items() if v["pair"] is not None and k in per_m]
    ws = np.array([sources_meta[k]["weight"] for k in per_m], dtype=np.float64)
    rep["nMASE_all14"] = float(rep["nMASE"])
    rep["nMASE_w"] = float(
        np.exp((ws * np.log([per_m[k] for k in per_m])).sum() / ws.sum())
    )
    rep["nMASE_groupA"] = float(np.exp(np.mean(np.log([per_m[k] for k in grp_a]))))
    rep["nMASE_groupB"] = float(np.exp(np.mean(np.log([per_m[k] for k in grp_b]))))
    if "alfa" in per_m:
        rep["nMASE_alfa"] = float(per_m["alfa"])
        rep["nMASE_all14_v4"] = float(
            np.exp(np.mean(np.log([per_m[k] for k in per_m if k != "alfa"])))
        )
        rep["nMASE_groupB6"] = float(
            np.exp(np.mean(np.log([per_m[k] for k in grp_b if k != "alfa"])))
        )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backup-dir", default="")
    ap.add_argument("--real-pool-dir", required=True)
    ap.add_argument("--scm-pool-dir", required=True)
    ap.add_argument("--val4-dir", required=True)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--reset-gates",
        action="store_true",
        help="Reset mix_logits/narrow_gate before calibrating",
    )
    ap.add_argument(
        "--w-linear-mase",
        type=float,
        default=0.0,
        help="Exact linear-space sinh(z)/naive_lin loss weight",
    )
    ap.add_argument("--use-memmap", action="store_true")
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_basin_215m(Path(args.ckpt), device)
    if model.surgical_copy is None:
        raise ValueError("Checkpoint has no surgical_copy head")
    model.surgical_copy.analog_dropout = 0.0
    if args.reset_gates:
        model.surgical_copy.reset_gates()

    # Freeze 100% of backbone; calibrate ONLY surgical_copy!
    for p in model.core.parameters():
        p.requires_grad_(False)
    for p in model.surgical_copy.parameters():
        p.requires_grad_(True)
    model.core.eval()
    model.surgical_copy.train()
    n_train = sum(p.numel() for p in model.surgical_copy.parameters())
    print(
        f"=== Stage-3 Head Calibration | ckpt={args.ckpt} | trainable={n_train:,} params | steps={args.steps} ===",
        flush=True,
    )

    # Pure fused loss (fused_weight=1.0), aligned with Basin-Tiny's proven v13 SafeQ head calibration recipe
    loss_fn = FastMultiOriginLoss(
        model.dense_levels,
        model.dense_med_idx,
        fused_weight=1.0,
        w_smooth_l1=0.14,
        smooth_cap=3.5,
        extrap_cap=5.0,
        near_h_boost=0.25,
        near16_weight=0.0,
        pinball_jacobian=0.55,
        rel_crps_mix=0.50,
        w_linear_mase=args.w_linear_mase,
    ).to(device)
    opt = torch.optim.AdamW(
        model.surgical_copy.parameters(),
        lr=args.lr,
        weight_decay=args.wd,
        betas=(0.9, 0.95),
    )
    head_ema = FastEMA(model.surgical_copy, decay=0.995)

    real_pool = FastRealPool(
        Path(args.real_pool_dir),
        battery_cap_share=0.25,
        dynamic_boost=0.0,
        use_memmap=args.use_memmap,
    )
    scm_pool = FastRealPool(
        Path(args.scm_pool_dir),
        meta_name="scm_pool_meta.parquet",
        bin_name="scm_pool.f32",
        battery_cap_share=0.0,
        use_memmap=args.use_memmap,
    )
    ds = AllLengthHeadDataset(real_pool, scm_pool, seed=args.seed)
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        prefetch_factor=4,
    )
    it = iter(loader)

    val4_dir = Path(args.val4_dir)
    cases = pd.read_parquet(val4_dir / "cases.parquet")
    sources_meta = json.loads((val4_dir / "sources.json").read_text(encoding="utf-8"))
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

    # Step-0 baseline eval (native-only for bidirectional models trained on L=64..2048!)
    native_only = bool(model.cfg.use_bidirectional_global)
    model.eval()
    r0_nat = _eval_val4(
        model, cases, contexts, naive_df, sources_meta, device, up128=False
    )
    r0_up = (
        r0_nat
        if native_only
        else _eval_val4(
            model, cases, contexts, naive_df, sources_meta, device, up128=True
        )
    )
    b0_floor = r0_nat["nMASE_groupB"] + 0.0012
    best_score = r0_nat["nMASE_all14"] if native_only else r0_up["nMASE_all14"]
    print(
        f"[STEP 0] native={r0_nat['nMASE_all14']:.4f} (w={r0_nat['nMASE_w']:.4f} A={r0_nat['nMASE_groupA']:.4f} B={r0_nat['nMASE_groupB']:.4f} nCRPS={r0_nat['nCRPS']:.4f})"
        + (
            ""
            if native_only
            else f" | up128={r0_up['nMASE_all14']:.4f} (w={r0_up['nMASE_w']:.4f} A={r0_up['nMASE_groupA']:.4f} B={r0_up['nMASE_groupB']:.4f} nCRPS={r0_up['nCRPS']:.4f})"
        ),
        flush=True,
    )
    model.surgical_copy.train()

    t0 = time.perf_counter()
    loss_acc = 0.0
    for step in range(1, args.steps + 1):
        # Warmup 200 -> cosine decay to 0.05*lr
        if step <= 200:
            cur_lr = args.lr * step / 200.0
        else:
            prog = (step - 200) / max(1, args.steps - 200)
            cur_lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        ctx, futs, roles, vmask = next(it)
        ctx = ctx.to(device, non_blocking=True)
        futs = futs.to(device, non_blocking=True)
        roles = roles.to(device, non_blocking=True)
        vmask = vmask.to(device, non_blocking=True)

        # Backbone forward strictly under no_grad!
        with torch.no_grad():
            (
                patches,
                frame_stats,
                ctx_valid,
                p_loc,
                p_scale,
                p_mase,
                p_last_val,
                xd,
                obs,
                diffs_full,
                both_full,
                n_enc,
            ) = model._compute_causal_patch_features(ctx)
            ori_tuple = (n_enc,)
            (
                ori_idx,
                struct,
                diag,
                dec_origin_idx,
                rope_cos,
                rope_sin,
                clock_cos,
                clock_sin,
                prev1_idx,
                prev2_idx,
            ) = model._get_origin_tables(n_enc, ori_tuple, device)
            anc_loc = p_loc.index_select(2, ori_idx)
            anc_scale = p_scale.index_select(2, ori_idx)
            anc_mase = p_mase.index_select(2, ori_idx)
            anc_last = p_last_val.index_select(2, ori_idx)
            z_last = torch.asinh(
                ((anc_last - anc_loc) / anc_scale.clamp_min(1e-12)).clamp(-1e5, 1e5)
            ).float()
            u_loc, ratio_loc, anc_s_loc = model._extract_local_boundary_inputs(
                xd,
                obs,
                diffs_full,
                both_full,
                anc_last,
                anc_scale,
                anc_mase,
                ori_tuple,
                k_win=32,
            )
            if model.cfg.use_local_boundary_head:
                if model.cfg.use_lag_group_attn:
                    base_z_all, h_ori_pool, _ = model.core(
                        patches,
                        frame_stats,
                        ctx_valid,
                        roles,
                        vmask,
                        z_last,
                        ori_idx,
                        struct,
                        diag,
                        dec_origin_idx,
                        rope_cos,
                        rope_sin,
                        clock_cos,
                        clock_sin,
                        u_loc,
                        ratio_loc,
                        prev1_idx,
                        prev2_idx,
                    )
                else:
                    base_z_all, h_ori_pool, _ = model.core(
                        patches,
                        frame_stats,
                        ctx_valid,
                        roles,
                        vmask,
                        z_last,
                        ori_idx,
                        struct,
                        diag,
                        dec_origin_idx,
                        rope_cos,
                        rope_sin,
                        clock_cos,
                        clock_sin,
                        u_loc,
                        ratio_loc,
                    )
            else:
                base_z_all, h_ori_pool, _ = model.core(
                    patches,
                    frame_stats,
                    ctx_valid,
                    roles,
                    vmask,
                    z_last,
                    ori_idx,
                    struct,
                    diag,
                    dec_origin_idx,
                    rope_cos,
                    rope_sin,
                    clock_cos,
                    clock_sin,
                )

        opt.zero_grad(set_to_none=True)
        fused_z_last = model.surgical_copy(
            h_ori_pool,
            base_z_all[:, :, -1],
            xd,
            obs,
            anc_loc[:, :, -1],
            anc_scale[:, :, -1],
            vmask,
        )
        out = {
            "base_z_all": base_z_all,
            "fused_z_last": fused_z_last,
            "anc_loc": anc_loc,
            "anc_scale": anc_scale,
            "anc_mase": anc_mase,
            "anc_last": anc_last,
            "anc_s_loc": anc_s_loc,
            "z_last": z_last,
        }
        loss, _ = loss_fn(out, futs, roles, vmask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.surgical_copy.parameters(), 1.0)
        opt.step()
        head_ema.update()
        loss_acc += float(loss.detach())

        if step % 200 == 0:
            print(
                f"  step {step:4d}/{args.steps} | lr={cur_lr:.2e} | loss={loss_acc / 200:.4f} | dt={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            loss_acc = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            backup = head_ema.apply_to(model.surgical_copy)
            model.eval()
            rn = _eval_val4(
                model, cases, contexts, naive_df, sources_meta, device, up128=False
            )
            ru = (
                rn
                if native_only
                else _eval_val4(
                    model, cases, contexts, naive_df, sources_meta, device, up128=True
                )
            )
            cand_score = rn["nMASE_all14"] if native_only else ru["nMASE_all14"]
            cand_b = rn["nMASE_groupB"] if native_only else ru["nMASE_groupB"]
            is_best = (cand_score < best_score) and (cand_b <= b0_floor)
            if is_best:
                best_score = cand_score
                save_payload = {
                    "model_version": f"{ckpt.get('model_version', 'basin_215m')}_headcal",
                    "config": asdict(model.cfg),
                    "step": ckpt.get("step", 0),
                    "head_cal_step": step,
                    "origins_seen": ckpt.get("origins_seen", 0),
                    "ema_state_dict": model.state_dict(),
                    "eval_report": {"val4_native": rn, "val4_up128": ru},
                }
                torch.save(save_payload, out_dir / "best_head.pt")
                if args.backup_dir:
                    Path(args.backup_dir).mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(
                        out_dir / "best_head.pt", Path(args.backup_dir) / "best_head.pt"
                    )
            print(
                f"  [EVAL {step}] native={rn['nMASE_all14']:.4f} (w={rn['nMASE_w']:.4f} A={rn['nMASE_groupA']:.4f} B={rn['nMASE_groupB']:.4f} nCRPS={rn['nCRPS']:.4f})"
                + (
                    ""
                    if native_only
                    else f" | up128={ru['nMASE_all14']:.4f} (w={ru['nMASE_w']:.4f} A={ru['nMASE_groupA']:.4f} B={ru['nMASE_groupB']:.4f} nCRPS={ru['nCRPS']:.4f})"
                )
                + (" *BEST*" if is_best else ""),
                flush=True,
            )
            with torch.no_grad():
                pmap = dict(model.surgical_copy.named_parameters())
                for k, v in backup.items():
                    pmap[k].copy_(v)
            model.surgical_copy.train()

    print(
        f"=== HEAD CALIBRATION DONE in {(time.perf_counter() - t0) / 60:.1f} min | best={best_score:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
