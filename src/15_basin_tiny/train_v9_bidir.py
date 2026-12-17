"""Trainer for BasinNext V9.3-Bidir ("ChronoBasin-Bidir": <=30M Deep 12-Layer Bidirectional
Global-InstanceNorm asinh->sinh Transformer + [REG] Token + Global SeriesPhase + SurgicalCopyTrend(quad128))
with Online First-Difference Augmentation (`--diff-aug-prob`), L=64 inclusion, AND Full 41-Quantile
Mirror-Symmetrized Multi-Teacher Knowledge Distillation (`--teacher-ckpts --kd-weight`)!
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
from eval_v4 import evaluate_model_on_v4, load_basin_next_checkpoint  # noqa: E402
from model import count_parameters  # noqa: E402
from model_v9 import v9_multi_origin_loss  # noqa: E402
from model_v9_bidir import BasinNextV9Bidir, BasinNextV9BidirConfig  # noqa: E402
from train_next import EMA, lr_at, make_param_groups  # noqa: E402
from train_v9 import eval_val_add_v2_v9  # noqa: E402

# Includes L=64 directly so BOTH Transformer AND SurgicalCopyTrend master L=64..1920!
BIDIR_LENGTH_BUCKETS = (64, 128, 256, 512, 1024, 1920)
BIDIR_LENGTH_PROBS = (0.10, 0.14, 0.16, 0.18, 0.22, 0.20)


def _is_trending_np(ctx_1d: np.ndarray, min_r2: float = 0.65) -> bool:
    fin = np.isfinite(ctx_1d)
    if fin.sum() < 12:
        return False
    y = ctx_1d[fin].astype(np.float64)
    t = np.nonzero(fin)[0].astype(np.float64)
    dt = t - t.mean()
    dy = y - y.mean()
    tot = float(np.dot(dy, dy))
    if tot <= 1e-24:
        return False
    r2 = float(np.dot(dt, dy) ** 2 / max(float(np.dot(dt, dt)) * tot, 1e-24))
    if r2 >= min_r2:
        return True
    d = np.diff(ctx_1d)
    vd = np.isfinite(d)
    if vd.sum() >= 8:
        ds = d[vd]
        if (np.all(ds >= 0) or np.all(ds <= 0)) and (
            np.count_nonzero(ds) * 2 >= len(ds)
        ):
            return True
    return False


class BidirOperationalDataset(IterableDataset):
    """Wraps FourStreamOperationalDataset for single-origin Bidirectional training across L=64..1920
    with optional Online First-Difference Augmentation (diffing trending targets/channels while keeping
    stationary stress covariates as levels — matches Diff-View TTA physics!)."""

    def __init__(
        self,
        real_pool: RealPool | None,
        scm_pool: RealPool | None,
        *,
        patch_size: int = 16,
        batch_size: int = 64,
        real_share: float = 0.48,
        kernel_share: float = 0.20,
        scm_share: float = 0.14,
        tsmixup_prob: float = 0.35,
        cov_dropout_prob: float = 0.18,
        distractor_prob: float = 0.14,
        decoupled_prob: float = 0.10,
        all_distractor_prob: float = 0.12,
        calm_decouple_prob: float = 0.0,
        diff_aug_prob: float = 0.08,
        seed: int = 73,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.all_distractor_prob = all_distractor_prob
        self.calm_decouple_prob = calm_decouple_prob
        self.diff_aug_prob = diff_aug_prob
        self.seed = seed
        self.base_ds = FourStreamOperationalDataset(
            real_pool,
            scm_pool,
            batch_size=batch_size,
            real_share=real_share,
            kernel_share=kernel_share,
            scm_share=scm_share,
            tsmixup_prob=tsmixup_prob,
            cov_dropout_prob=cov_dropout_prob,
            distractor_prob=distractor_prob,
            decoupled_prob=decoupled_prob,
            seed=seed,
        )

    def _maybe_all_distractor(
        self, rng: np.random.Generator, win: np.ndarray, ctx_len: int
    ) -> np.ndarray:
        """With prob all_distractor_prob, replace ALL covariates with pure noise, random walks,
        or discrete switching pulses — teaches 100% zero-drag covariate gating when no cov helps!"""
        if (
            win.shape[0] <= 1
            or self.all_distractor_prob <= 0.0
            or rng.random() >= self.all_distractor_prob
        ):
            return win
        out = win.copy()
        n = out.shape[1]
        for c in range(1, out.shape[0]):
            kind = int(rng.integers(0, 3))
            if kind == 0:
                out[c] = rng.normal(0.0, 1.0, n).astype(np.float32)
            elif kind == 1:
                out[c] = np.cumsum(rng.normal(0.0, 0.2, n)).astype(np.float32)
            else:
                # Discrete switching / binary pulse (simulates satellite shadow flag / HIRF pulse!)
                s = np.zeros(n, dtype=np.float32)
                for _ in range(int(rng.integers(1, 5))):
                    p0 = int(rng.integers(0, max(1, n - 16)))
                    p1 = min(n, p0 + int(rng.integers(8, max(9, n // 4))))
                    s[p0:p1] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0))
                out[c] = s + rng.normal(0.0, 0.03, n).astype(np.float32)
        return out

    def _maybe_calm_decouple(
        self, rng: np.random.Generator, win: np.ndarray, ctx_len: int
    ) -> np.ndarray:
        """With prob calm_decouple_prob, settle target onto a calm flat plateau from cut..end while
        keeping covariates active/switching -> permanently cures calm-plateau covariate jump hallucinations!"""
        if (
            win.shape[0] <= 1
            or ctx_len < 128
            or self.calm_decouple_prob <= 0.0
            or rng.random() >= self.calm_decouple_prob
        ):
            return win
        y0 = win[0]
        fin = np.isfinite(y0[:ctx_len])
        if fin.sum() < 48:
            return win
        std_y = float(np.nanstd(y0[:ctx_len]))
        if not np.isfinite(std_y) or std_y < 1e-12:
            return win
        cut = int(rng.uniform(0.22, 0.72) * ctx_len)
        cut = min(cut, ctx_len - 32)
        if cut < 16 or not np.isfinite(y0[cut - 1]):
            return win
        out = win.copy()
        lvl = float(y0[cut - 1])
        tiny_sd = float(np.exp(rng.uniform(np.log(5e-4), np.log(8e-3)))) * std_y
        out[0, cut:] = (lvl + rng.normal(0.0, tiny_sd, out.shape[1] - cut)).astype(
            np.float32
        )
        return out

    def _maybe_diff_augment(
        self, rng: np.random.Generator, win: np.ndarray, ctx_len: int
    ) -> np.ndarray:
        """With prob diff_aug_prob, transform a trending window into its first-difference forecast task!"""
        if self.diff_aug_prob <= 0.0 or rng.random() >= self.diff_aug_prob:
            return win
        if not _is_trending_np(win[0, :ctx_len], min_r2=0.65):
            return win
        out = win.copy()
        # Always difference trending target; difference covariates only if they also trend (keep stationary loads as levels!)
        diff_mode_all = rng.random() < 0.35
        for c in range(out.shape[0]):
            if (
                c == 0
                or diff_mode_all
                or _is_trending_np(out[c, :ctx_len], min_r2=0.72)
            ):
                d = np.empty_like(out[c])
                d[0] = np.nan
                d[1:] = out[c, 1:] - out[c, :-1]
                # Guard against all-zero degenerate target diffs
                if c == 0 and np.nanstd(d[:ctx_len]) < 1e-12:
                    return win
                out[c] = d
        return out

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng(
            self.seed + 10007 * wid + np.random.randint(0, 1_000_000)
        )
        p = self.patch_size

        while True:
            ctx_len = int(rng.choice(BIDIR_LENGTH_BUCKETS, p=BIDIR_LENGTH_PROBS))
            if ctx_len >= 1920:
                bs = max(14, self.batch_size // 4)
            elif ctx_len >= 1024:
                bs = max(24, self.batch_size // 2)
            elif ctx_len >= 512:
                bs = max(36, (3 * self.batch_size) // 4)
            else:
                bs = self.batch_size

            windows = [
                self._maybe_diff_augment(
                    rng,
                    self._maybe_calm_decouple(
                        rng,
                        self._maybe_all_distractor(
                            rng, self.base_ds._sample_one(rng, ctx_len), ctx_len
                        ),
                        ctx_len,
                    ),
                    ctx_len,
                )
                for _ in range(bs)
            ]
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

            # 20% partial left-padding simulation (handles non-multiples of p cleanly!)
            if rng.random() < 0.20 and p > 1 and ctx_len >= 128:
                pad_sim = int(rng.integers(1, p))
                full_batch[:, :, :pad_sim] = np.nan

            ctx_batch = full_batch[:, :, :ctx_len].copy()
            futs_all = full_batch[:, :, ctx_len : ctx_len + HORIZON][
                :, :, None, :
            ].copy()  # (B, V, 1, 112)
            yield (
                torch.from_numpy(ctx_batch),
                torch.from_numpy(futs_all),
                torch.from_numpy(roles),
                torch.from_numpy(vmask),
            )


@torch.no_grad()
def teacher_ensemble_raw41(
    teachers: list[torch.nn.Module],
    teacher_weights: list[float],
    ctx: torch.Tensor,
    roles: torch.Tensor,
    vmask: torch.Tensor,
    mirror: bool = True,
) -> torch.Tensor:
    """Frame-agnostic 41-quantile raw-space teacher ensemble consensus (B, V, 112, 41) float64!"""
    b = ctx.shape[0]
    acc = None
    w_sum = sum(teacher_weights)
    for tm, tw in zip(teachers, teacher_weights):
        if mirror:
            c2 = torch.cat([ctx, -ctx], dim=0)
            r2 = roles.repeat(2, 1)
            v2 = vmask.repeat(2, 1)
            o2 = tm(c2, roles=r2, var_mask=v2)
            fz = o2["fused_z_last"].double().clamp(-12.0, 12.0)
            loc = o2["anc_loc"][:, :, -1, None, None]
            sc = o2["anc_scale"][:, :, -1, None, None].clamp_min(1e-12)
            raw2 = torch.sinh(fz) * sc + loc
            raw = 0.5 * (raw2[:b] - raw2[b:].flip(dims=[-1]))
        else:
            o = tm(ctx, roles=roles, var_mask=vmask)
            fz = o["fused_z_last"].double().clamp(-12.0, 12.0)
            loc = o["anc_loc"][:, :, -1, None, None]
            sc = o["anc_scale"][:, :, -1, None, None].clamp_min(1e-12)
            raw = torch.sinh(fz) * sc + loc
        w_n = tw / w_sum
        acc = raw * w_n if acc is None else (acc + raw * w_n)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=120000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6.5e-4)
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
    ap.add_argument("--likeness-beta", type=float, default=0.45)
    ap.add_argument("--add-v2-boost", type=float, default=2.00)
    ap.add_argument("--real-share", type=float, default=0.48)
    ap.add_argument("--kernel-share", type=float, default=0.20)
    ap.add_argument("--scm-share", type=float, default=0.14)
    ap.add_argument("--tsmixup-prob", type=float, default=0.35)
    ap.add_argument("--cov-dropout-prob", type=float, default=0.18)
    ap.add_argument("--distractor-prob", type=float, default=0.14)
    ap.add_argument("--decoupled-prob", type=float, default=0.10)
    ap.add_argument("--all-distractor-prob", type=float, default=0.12)
    ap.add_argument("--calm-decouple-prob", type=float, default=0.0)
    ap.add_argument("--diff-aug-prob", type=float, default=0.08)
    ap.add_argument("--cov-weight", type=float, default=0.40)
    ap.add_argument("--fused-weight", type=float, default=0.35)
    ap.add_argument("--w-pinball", type=float, default=0.72)
    ap.add_argument("--w-smooth-l1", type=float, default=0.16)
    ap.add_argument("--w-rel", type=float, default=0.12)
    ap.add_argument("--near-h-boost", type=float, default=0.65)
    ap.add_argument("--near-h-tau", type=float, default=14.0)
    ap.add_argument("--smooth-cap", type=float, default=3.5)
    ap.add_argument("--extrap-cap", type=float, default=3.0)
    ap.add_argument("--use-quad-trend", action="store_true")
    ap.add_argument("--safe-quad-trend", action="store_true")
    ap.add_argument("--use-enc-only-group", action="store_true")
    ap.add_argument("--use-logv-self-bias", action="store_true")
    ap.add_argument("--self-bias-floor", type=float, default=0.0)
    ap.add_argument("--anchor-init-bias", type=float, default=1.0)
    ap.add_argument("--patch-size", type=int, default=16, choices=[16, 32])
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--num-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--group-every", type=int, default=2)
    ap.add_argument("--init-from", default="")
    ap.add_argument("--teacher-ckpts", default="")
    ap.add_argument("--teacher-weights", default="")
    ap.add_argument("--kd-weight", type=float, default=0.0)
    ap.add_argument("--kd-mirror", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=15000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-snapshots-from", type=int, default=75000)
    ap.add_argument("--seed", type=int, default=73)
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

    cfg = BasinNextV9BidirConfig(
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
        use_conv_stem=True,
        use_cov_alarm=True,
        use_quad_trend=args.use_quad_trend,
        safe_quad_trend=args.safe_quad_trend,
        use_enc_only_group=args.use_enc_only_group,
        use_logv_self_bias=args.use_logv_self_bias,
        self_bias_floor=args.self_bias_floor,
        anchor_init_bias=args.anchor_init_bias,
    )
    model = BasinNextV9Bidir(cfg).to(device)
    n_params = count_parameters(model)
    print(
        f"=== BasinNextV9Bidir [{args.name}] | params={n_params:,} ({n_params / 1e6:.2f}M) "
        f"| p={cfg.patch_size} L={cfg.num_layers} d={cfg.d_model} ff={cfg.d_ff} enc_only={cfg.use_enc_only_group} logv={cfg.use_logv_self_bias} safe_q={cfg.safe_quad_trend} ===",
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
            f"Loaded {len(teachers)} frozen teachers for 41-quantile asinh KD (w={args.kd_weight}, mirror={args.kd_mirror})",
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
        windows_seen = int(ckpt.get("origins_seen", 0))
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

    ds = BidirOperationalDataset(
        real_pool,
        scm_pool,
        patch_size=args.patch_size,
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
    }

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        cur_lr = lr_at(step - 1, args.steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in acc}
        for _ in range(args.grad_accum):
            ctx, futs_all, roles, vmask = next(it)
            windows_seen += ctx.shape[0]
            ctx = ctx.to(device, non_blocking=True)
            futs_all = futs_all.to(device, non_blocking=True)
            roles = roles.to(device, non_blocking=True)
            vmask = vmask.to(device, non_blocking=True)

            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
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
                    w_pinball=args.w_pinball,
                    w_smooth_l1=args.w_smooth_l1,
                    w_rel=args.w_rel,
                    near_h_boost=args.near_h_boost,
                    near_h_tau=args.near_h_tau,
                    smooth_cap=args.smooth_cap,
                    extrap_cap=args.extrap_cap,
                )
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
                    t_z41 = torch.asinh(((t_raw41 - loc_l) / sc_l).clamp(-1e5, 1e5))
                    s_z_b = out["base_z_all"][:, :, -1].double()
                    s_z_f = out["fused_z_last"].double()
                    # Focus 2x on target channel + near-horizon weighting in 41-quantile asinh KD!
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
                    kd_err = 0.55 * (s_z_b - t_z41).abs().clamp_max(5.0) + 0.45 * (
                        s_z_f - t_z41
                    ).abs().clamp_max(5.0)
                    l_kd = (
                        (kd_err.mean(dim=(-1, -2)) * rw_kd).sum()
                        / rw_kd.sum().clamp_min(1.0)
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
            rate_m_hr = (windows_seen / 1e6) / max(elapsed_m / 60.0, 1e-4)
            print(
                f"step {step:6d}/{args.steps} | lr={cur_lr:.2e} | loss={avg['loss']:.4f} "
                f"(pin={avg['l_pin']:.3f} sm={avg['l_sm']:.3f} rel={avg['l_rel']:.3f} tgt={avg['target_rel']:.3f} base={avg['base_rel']:.3f}) "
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
                        {"eval_step": step, "origins": windows_seen, "report": rep}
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
        f"=== FINISHED {args.name} in {(time.time() - t_start) / 60:.1f} min | win={windows_seen / 1e6:.2f}M | best_val2={best_val2:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
