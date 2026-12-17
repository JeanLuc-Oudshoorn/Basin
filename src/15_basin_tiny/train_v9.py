"""Trainer for BasinNext V9 ("ChronoStral-DHF": Deep 12-Layer Multi-Origin Causal asinh->sinh Transformer
+ 50% Partial RoPE + Causal SeriesPhase + 41-Quantile Gaussian Pinball + Zero-Jitter SurgicalCopyTrend).

Trains on ALL 92 clean operational real sources (`neon_real_v3_final`) + 60k Basin SCM + Coupled KernelSynth
+ Coupled Operational Physics, supervising M=2..4 forecast origins per series in ONE single GPU pass!
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))

from data_pipeline import HORIZON, RealPool  # noqa: E402
from data_v3 import FourStreamOperationalDataset  # noqa: E402
from eval_v4 import evaluate_model_on_v4, guarded_all  # noqa: E402
from model import count_parameters  # noqa: E402
from model_v9 import BasinNextV9, BasinNextV9Config, v9_multi_origin_loss  # noqa: E402
from train_next import EMA, lr_at, make_param_groups  # noqa: E402

# Exact multiples of BOTH 32 and 16 (and <= 2048 when +112)!
V9_LENGTH_BUCKETS = (128, 256, 512, 1024, 1920)
V9_LENGTH_PROBS = (0.06, 0.12, 0.18, 0.30, 0.34)


class MultiOriginOperationalDataset(IterableDataset):
    """Wraps FourStreamOperationalDataset to emit aligned multi-origin training batches (B, V, L + 112)."""

    def __init__(
        self,
        real_pool: RealPool | None,
        scm_pool: RealPool | None,
        *,
        patch_size: int = 32,
        batch_size: int = 32,
        real_share: float = 0.42,
        kernel_share: float = 0.22,
        scm_share: float = 0.14,
        jitter_share: float = 0.0,
        switch_share: float = 0.0,
        tsmixup_prob: float = 0.35,
        cov_dropout_prob: float = 0.16,
        distractor_prob: float = 0.08,
        decoupled_prob: float = 0.05,
        seed: int = 41,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.seed = seed
        self.base_ds = FourStreamOperationalDataset(
            real_pool,
            scm_pool,
            batch_size=batch_size,
            real_share=real_share,
            kernel_share=kernel_share,
            scm_share=scm_share,
            jitter_share=jitter_share,
            switch_share=switch_share,
            tsmixup_prob=tsmixup_prob,
            cov_dropout_prob=cov_dropout_prob,
            distractor_prob=distractor_prob,
            decoupled_prob=decoupled_prob,
            seed=seed,
        )

    def _pick_origins(self, rng: np.random.Generator, ctx_len: int) -> list[int]:
        """Return strictly increasing origin patch counts s_m in [min_p .. ctx_len//p] ending at ctx_len//p."""
        p = self.patch_size
        n_tot = ctx_len // p
        min_p = max(2, 64 // p)  # at least 64 steps of context (matches NASA L=64!)
        if ctx_len <= 128:
            cands = sorted(set([min_p, n_tot]))
            return cands
        if ctx_len <= 256:
            mid = int(rng.integers(min_p + 1, n_tot)) if n_tot > min_p + 1 else min_p
            return sorted(set([min_p, mid, n_tot]))
        # For L=512, 1024, 1920 -> M=4 diverse origins spanning short (64-128), med, long, and full context!
        o1 = int(rng.integers(min_p, min(n_tot - 2, max(min_p + 1, 160 // p + 1))))
        o2_lo, o2_hi = max(o1 + 1, n_tot // 6), max(o1 + 2, n_tot // 3 + 1)
        o2 = int(rng.integers(o2_lo, min(n_tot - 1, o2_hi)))
        o3_lo, o3_hi = max(o2 + 1, n_tot // 2), max(o2 + 2, (3 * n_tot) // 4 + 1)
        o3 = int(rng.integers(o3_lo, min(n_tot, o3_hi)))
        return sorted(set([o1, o2, o3, n_tot]))

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng(
            self.seed + 10007 * wid + np.random.randint(0, 1_000_000)
        )
        p = self.patch_size

        while True:
            ctx_len = int(rng.choice(V9_LENGTH_BUCKETS, p=V9_LENGTH_PROBS))
            if ctx_len >= 1920:
                bs = (
                    max(12, self.batch_size // 2)
                    if p == 32
                    else max(8, self.batch_size // 3)
                )
            elif ctx_len >= 1024:
                bs = (
                    max(16, (3 * self.batch_size) // 4)
                    if p == 32
                    else max(12, self.batch_size // 2)
                )
            else:
                bs = self.batch_size

            windows = [self.base_ds._sample_one(rng, ctx_len) for _ in range(bs)]
            v_max = max(w.shape[0] for w in windows)
            full_batch = np.full(
                (bs, v_max, ctx_len + HORIZON), np.nan, dtype=np.float32
            )
            roles = np.ones((bs, v_max), dtype=np.int64)
            roles[:, 0] = 0
            vmask = np.zeros((bs, v_max), dtype=bool)
            for i, w in enumerate(windows):
                v = w.shape[0]
                full_batch[i, :v] = w
                vmask[i, :v] = True

            # 25% of batches simulate partial left-padding (1..p-1 leading NaNs, like NASA L=1936 where pad_left=16!)
            if rng.random() < 0.25 and p > 1:
                pad_sim = int(rng.integers(1, p))
                full_batch[:, :, :pad_sim] = np.nan

            origins = self._pick_origins(rng, ctx_len)
            ctx_batch = full_batch[:, :, :ctx_len].copy()
            futs_all = np.stack(
                [full_batch[:, :, s_m * p : s_m * p + HORIZON] for s_m in origins],
                axis=2,
            )  # (B, V, M, 112)

            yield (
                torch.from_numpy(ctx_batch),
                torch.from_numpy(futs_all),
                torch.from_numpy(roles),
                torch.from_numpy(vmask),
                origins,
            )


@torch.inference_mode()
def eval_val_add_v2_v9(
    model: BasinNextV9,
    val2_cases,
    val2_contexts,
    val2_naive,
    device: torch.device,
    batch_size: int = 32,
):
    """Evaluate BOTH fused (SurgicalCopyTrend) AND base_only (pure Transformer) AND nocov on zero-shot val_add_v2."""
    from eval_nasa import summarize_nasa

    v2_counts = val2_cases["covariates"].apply(len).to_numpy()
    v2_lens = val2_cases["context_length"].to_numpy()
    v2_vals = val2_cases["values"].to_numpy()
    v2_covs = val2_cases["covariate_values"].to_numpy()
    v2_grps = val2_cases.groupby([v2_lens, v2_counts]).indices

    p_f = np.full((len(val2_cases), 9, 112), np.nan, dtype=np.float32)
    p_b = np.full((len(val2_cases), 9, 112), np.nan, dtype=np.float32)
    p_nc = np.full((len(val2_cases), 9, 112), np.nan, dtype=np.float32)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    for (ln, cn), mem in sorted(v2_grps.items()):
        for s0 in range(0, len(mem), batch_size):
            pt = mem[s0 : s0 + batch_size]
            cb = np.stack([np.asarray(v2_vals[i][:ln], dtype=np.float32) for i in pt])[
                :, None, :
            ]
            kv = (
                np.stack(
                    [
                        np.asarray(v2_covs[i], dtype=np.float32).reshape(cn, ln)
                        for i in pt
                    ]
                )
                if cn > 0
                else None
            )
            x = torch.from_numpy(cb).to(device)
            inp = (
                torch.cat([x, torch.from_numpy(kv).to(device)], dim=1)
                if kv is not None
                else x
            )
            b_sz, v_sz = inp.shape[0], inp.shape[1]
            roles = torch.zeros(b_sz, v_sz, dtype=torch.long, device=device)
            if v_sz > 1:
                roles[:, 1:] = 1
            vm = torch.ones(b_sz, v_sz, dtype=torch.bool, device=device)
            inp2 = torch.cat([inp, -inp], dim=0)
            with amp_ctx:
                o2 = model(inp2, roles=roles.repeat(2, 1), var_mask=vm.repeat(2, 1))
            qf = 0.5 * (
                o2["quantiles"][:b_sz, 0] - o2["quantiles"][b_sz:, 0].flip(dims=[-1])
            )
            qb = 0.5 * (
                o2["base_quantiles"][:b_sz, 0]
                - o2["base_quantiles"][b_sz:, 0].flip(dims=[-1])
            )
            p_f[pt] = qf.permute(0, 2, 1).float().cpu().numpy()
            p_b[pt] = qb.permute(0, 2, 1).float().cpu().numpy()

            x2 = torch.cat([x, -x], dim=0)
            r1 = torch.zeros(2 * b_sz, 1, dtype=torch.long, device=device)
            v1 = torch.ones(2 * b_sz, 1, dtype=torch.bool, device=device)
            with amp_ctx:
                on = model(x2, roles=r1, var_mask=v1)["quantiles"][:, 0]
            qn = 0.5 * (on[:b_sz] - on[b_sz:].flip(dims=[-1]))
            p_nc[pt] = qn.permute(0, 2, 1).float().cpu().numpy()

    return (
        summarize_nasa(val2_cases, guarded_all(p_f, val2_contexts), val2_naive),
        summarize_nasa(val2_cases, guarded_all(p_b, val2_contexts), val2_naive),
        summarize_nasa(val2_cases, guarded_all(p_nc, val2_contexts), val2_naive),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--analog-dropout", type=float, default=0.50)
    ap.add_argument("--ema-decay", type=float, default=0.9993)
    ap.add_argument(
        "--real-pool-dir", default="/home/stardustnuke/.cache/basin/neon_real_v3_final"
    )
    ap.add_argument(
        "--scm-pool-dir", default="/home/stardustnuke/.cache/basin/neon_scm"
    )
    ap.add_argument(
        "--real-split",
        default="all67",
        choices=["train47", "all_unused", "all67", "none"],
    )
    ap.add_argument("--source-power", type=float, default=-0.75)
    ap.add_argument("--univar-downweight", type=float, default=0.35)
    ap.add_argument("--likeness-beta", type=float, default=0.40)
    ap.add_argument("--add-v2-boost", type=float, default=1.80)
    ap.add_argument("--real-share", type=float, default=0.42)
    ap.add_argument("--kernel-share", type=float, default=0.22)
    ap.add_argument("--scm-share", type=float, default=0.14)
    ap.add_argument("--tsmixup-prob", type=float, default=0.35)
    ap.add_argument("--cov-dropout-prob", type=float, default=0.16)
    ap.add_argument("--distractor-prob", type=float, default=0.08)
    ap.add_argument("--decoupled-prob", type=float, default=0.05)
    ap.add_argument("--cov-weight", type=float, default=0.65)
    ap.add_argument("--fused-weight", type=float, default=0.35)
    ap.add_argument("--w-pinball", type=float, default=0.70)
    ap.add_argument("--w-smooth-l1", type=float, default=0.20)
    ap.add_argument("--w-rel", type=float, default=0.10)
    ap.add_argument("--near-h-boost", type=float, default=0.45)
    ap.add_argument("--near-h-tau", type=float, default=20.0)
    ap.add_argument("--smooth-cap", type=float, default=4.0)
    ap.add_argument("--extrap-cap", type=float, default=3.5)
    ap.add_argument("--patch-size", type=int, default=32, choices=[16, 32])
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--num-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=992)
    ap.add_argument("--group-every", type=int, default=2)
    ap.add_argument("--use-causal-conv-stem", action="store_true")
    ap.add_argument("--use-causal-cov-alarm", action="store_true")
    ap.add_argument("--use-quad-trend", action="store_true")
    ap.add_argument("--no-surgical-copy", action="store_true")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--teacher-ckpts", default="")
    ap.add_argument("--kd-weight", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-snapshots-from", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument(
        "--jitter-share",
        type=float,
        default=0.0,
        help="share of shared-jitter synthetic tables (synth_jitter), out of the coupled share",
    )
    ap.add_argument(
        "--switch-share",
        type=float,
        default=0.0,
        help="share of periodic switching tables (synth_switching), out of the coupled share",
    )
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
        use_surgical_copy=(not args.no_surgical_copy),
        analog_dropout=args.analog_dropout,
        use_causal_conv_stem=args.use_causal_conv_stem,
        use_causal_cov_alarm=args.use_causal_cov_alarm,
        use_quad_trend=args.use_quad_trend,
    )
    model = BasinNextV9(cfg).to(device)
    n_params = count_parameters(model)
    print(
        f"=== BasinNextV9 ChronoStral-DHF [{args.name}] | params={n_params:,} ({n_params / 1e6:.2f}M) "
        f"| p={cfg.patch_size} L={cfg.num_layers} d={cfg.d_model} ff={cfg.d_ff} ge={cfg.group_every} copy={cfg.use_surgical_copy} ===",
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
            f"Loaded {len(teachers)} frozen teachers for asinh-space KD (kd_weight={args.kd_weight})",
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

    ds = MultiOriginOperationalDataset(
        real_pool,
        scm_pool,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        real_share=args.real_share,
        kernel_share=args.kernel_share,
        scm_share=args.scm_share,
        jitter_share=args.jitter_share,
        switch_share=args.switch_share,
        tsmixup_prob=args.tsmixup_prob,
        cov_dropout_prob=args.cov_dropout_prob,
        distractor_prob=args.distractor_prob,
        decoupled_prob=args.decoupled_prob,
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
                if teachers:
                    # Distill teacher ensemble 9-quantile consensus on the last origin in clean asinh space!
                    with torch.no_grad():
                        t_q9 = sum(
                            tm(ctx, roles=roles, var_mask=vmask)["quantiles"].double()
                            for tm in teachers
                        ) / len(teachers)
                        loc_l = out["anc_loc"][:, :, -1, None, None]
                        sc_l = out["anc_scale"][:, :, -1, None, None].clamp_min(1e-12)
                        t_z9 = torch.asinh(((t_q9 - loc_l) / sc_l).clamp(-1e5, 1e5))
                    s_z9_b = (
                        out["base_z_all"][:, :, -1]
                        .index_select(-1, model.eval_q_idx)
                        .double()
                    )
                    s_z9_f = (
                        out["fused_z_last"].index_select(-1, model.eval_q_idx).double()
                    )
                    vm_kd = vmask[:, :, None, None].double()
                    kd_err = 0.5 * (s_z9_b - t_z9).abs().clamp_max(5.0) + 0.5 * (
                        s_z9_f - t_z9
                    ).abs().clamp_max(5.0)
                    l_kd = (
                        (kd_err * vm_kd).sum()
                        / (vm_kd.sum() * 112.0 * 9.0).clamp_min(1.0)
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
            elapsed_m = (time.time() - t_start) / 60.0
            rate_m_hr = (origins_seen / 1e6) / max(elapsed_m / 60.0, 1e-4)
            print(
                f"step {step:6d}/{args.steps} | lr={cur_lr:.2e} | loss={avg['loss']:.4f} "
                f"(pin={avg['l_pin']:.3f} sm={avg['l_sm']:.3f} rel={avg['l_rel']:.3f} tgt={avg['target_rel']:.3f} base={avg['base_rel']:.3f}) "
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
        f"=== FINISHED {args.name} in {(time.time() - t_start) / 60:.1f} min | origins={origins_seen / 1e6:.2f}M | best_val2={best_val2:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
