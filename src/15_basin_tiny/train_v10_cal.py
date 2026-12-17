"""BasinNext V10 Covariate-Isolated & Dual-Pass Calibrated Trainer (`train_v10_cal.py`):
- Seamlessly warm-starts from any V9 checkpoint (B, V9.6-p32, V9.7-KD, V9.5-p16-EncCov, V9.2-p16)
  with optional zero/36-param architectural upgrades (`--use-dec-cov-iso`, `--apply-v1-self`,
  `--use-logv-self-bias`, `--self-bias-floor`, `--use-calm-cov-gate`).
- Targeted covariate-robustness augmentations:
    1. `all_distractor_prob`: replaces all covariates with random walks / noise / step pulses.
    2. `calm_decouple_prob`: settles target tail onto a calm flat plateau while covariates keep switching.
    3. `shared_shock_prob`: (a) zero-lead shared acquisition ripple in context + independent future noise,
       and (b) late context-only covariate step/burst while target continues smoothly.
- End-to-End Dual-Pass Covariate Calibration (`--dual-cal-prob`):
    Packs `[ctx_cov, ctx_masked]` in ONE forward pass on multivariate batches and supervises:
      L = (1 - w_off - w_mix) * L(cov) + w_off * L(masked) + w_mix * L(0.5*cov + 0.5*masked)
    directly strengthening q_cov, q_off, and their calibrated blend simultaneously!
- Evaluates strictly zero-shot on `data/05_benchmarks/val_add_v4` (all 14 unseen sources, reporting
  weighted, old8, new6, 7src, nCRPS, med, geomean, WR vs TS/C3, and exact datasets won X/14)!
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
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))
sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
sys.path.insert(0, str(ROOT / "src/05_model_training"))
sys.path.insert(0, str(ROOT / "experiments/neon"))

import eval_candidate as ec  # noqa: E402
from data_pipeline import HORIZON, RealPool  # noqa: E402
from data_v3 import FourStreamOperationalDataset  # noqa: E402
from eval_v4 import load_basin_next_checkpoint  # noqa: E402
from model import count_parameters  # noqa: E402
from model_v9 import (  # noqa: E402
    BasinNextV9,
    BasinNextV9Config,
    _asinh_single_loss,
    v9_multi_origin_loss,
)
from train_next import EMA, lr_at, make_param_groups  # noqa: E402
from train_v9_bidir import teacher_ensemble_raw41  # noqa: E402

V10_LENGTH_BUCKETS = (64, 128, 256, 512, 1024, 1920)
V10_LENGTH_PROBS = (0.06, 0.10, 0.14, 0.18, 0.24, 0.28)


class CalibratedMultiOriginDataset(IterableDataset):
    """Multi-origin operational dataset with L=64 inclusion & targeted covariate-calibration stress augmentations."""

    def __init__(
        self,
        real_pool: RealPool | None,
        scm_pool: RealPool | None,
        *,
        patch_size: int = 32,
        batch_size: int = 36,
        real_share: float = 0.42,
        kernel_share: float = 0.22,
        scm_share: float = 0.14,
        tsmixup_prob: float = 0.35,
        cov_dropout_prob: float = 0.16,
        distractor_prob: float = 0.08,
        decoupled_prob: float = 0.05,
        all_distractor_prob: float = 0.10,
        calm_decouple_prob: float = 0.06,
        shared_shock_prob: float = 0.10,
        seed: int = 101,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.all_distractor_prob = all_distractor_prob
        self.calm_decouple_prob = calm_decouple_prob
        self.shared_shock_prob = shared_shock_prob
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

    def _stress_augment(
        self, rng: np.random.Generator, win: np.ndarray, ctx_len: int
    ) -> np.ndarray:
        if win.shape[0] <= 1:
            return win
        u = rng.random()
        p_all = self.all_distractor_prob
        p_calm = p_all + self.calm_decouple_prob
        p_shock = p_calm + self.shared_shock_prob

        if u < p_all:
            # Replace ALL covariates with unrelated noise / random walk / switching pulses
            out = win.copy()
            n = out.shape[1]
            for c in range(1, out.shape[0]):
                kind = int(rng.integers(0, 3))
                if kind == 0:
                    out[c] = rng.normal(0.0, 1.0, n).astype(np.float32)
                elif kind == 1:
                    out[c] = np.cumsum(rng.normal(0.0, 0.2, n)).astype(np.float32)
                else:
                    s = np.zeros(n, dtype=np.float32)
                    for _ in range(int(rng.integers(1, 5))):
                        p0 = int(rng.integers(0, max(1, n - 16)))
                        p1 = min(n, p0 + int(rng.integers(8, max(9, n // 4))))
                        s[p0:p1] = float(
                            rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0)
                        )
                    out[c] = s + rng.normal(0.0, 0.03, n).astype(np.float32)
            return out

        if u < p_calm and ctx_len >= 128:
            # Calm-tail plateau target under active switching covariates
            y0 = win[0]
            if np.isfinite(y0[:ctx_len]).sum() < 48:
                return win
            std_y = float(np.nanstd(y0[:ctx_len]))
            if not np.isfinite(std_y) or std_y < 1e-12:
                return win
            cut = min(int(rng.uniform(0.22, 0.72) * ctx_len), ctx_len - 32)
            if cut < 16 or not np.isfinite(y0[cut - 1]):
                return win
            out = win.copy()
            lvl = float(y0[cut - 1])
            tiny_sd = float(np.exp(rng.uniform(np.log(5e-4), np.log(8e-3)))) * std_y
            out[0, cut:] = (lvl + rng.normal(0.0, tiny_sd, out.shape[1] - cut)).astype(
                np.float32
            )
            return out

        if u < p_shock and ctx_len >= 96:
            out = win.copy()
            n = out.shape[1]
            y_ctx = out[0, :ctx_len]
            if np.isfinite(y_ctx).sum() < 32:
                return win
            sd_y = float(np.nanstd(y_ctx))
            if not np.isfinite(sd_y) or sd_y < 1e-12:
                return win
            if rng.random() < 0.50:
                # (a) Shared same-instant acquisition jitter / ripple in context + independent future noise!
                amp = float(rng.uniform(0.15, 0.45))
                z_ctx = rng.normal(0.0, 1.0, ctx_len).astype(np.float32)
                if rng.random() < 0.4:
                    # Add brief alternating ripple / EMI bursts
                    per = float(rng.uniform(2.2, 9.0))
                    z_ctx = 0.65 * z_ctx + 0.35 * np.sin(
                        2.0 * np.pi * np.arange(ctx_len) / per + rng.uniform(0, 6.28)
                    ).astype(np.float32)
                z_fut = rng.normal(0.0, 1.0, n - ctx_len).astype(np.float32)
                out[0, :ctx_len] += (amp * sd_y) * z_ctx
                out[0, ctx_len:] += (amp * sd_y) * z_fut
                k_hit = int(rng.integers(1, out.shape[0]))
                hit_cols = rng.choice(
                    np.arange(1, out.shape[0]), size=k_hit, replace=False
                )
                for c in hit_cols:
                    sd_c = float(np.nanstd(out[c, :ctx_len]))
                    if np.isfinite(sd_c) and sd_c > 1e-12:
                        sgn = float(rng.choice([-1.0, 1.0]))
                        out[c, :ctx_len] += (
                            sgn * float(rng.uniform(0.35, 0.85)) * sd_c
                        ) * z_ctx
            else:
                # (b) Late context-only covariate step / switching surge while target stays untouched!
                tail_len = int(rng.integers(12, min(65, max(13, ctx_len // 2))))
                cut = ctx_len - tail_len
                k_hit = int(rng.integers(1, out.shape[0]))
                hit_cols = rng.choice(
                    np.arange(1, out.shape[0]), size=k_hit, replace=False
                )
                for c in hit_cols:
                    sd_c = float(np.nanstd(out[c, :ctx_len]))
                    if np.isfinite(sd_c) and sd_c > 1e-12:
                        shift = (
                            float(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 2.8))
                            * sd_c
                        )
                        out[c, cut:ctx_len] += shift
            return out
        return win

    def _pick_origins(self, rng: np.random.Generator, ctx_len: int) -> list[int]:
        p = self.patch_size
        n_tot = ctx_len // p
        min_p = max(2, 64 // p)
        if ctx_len <= 64:
            return [n_tot]
        if ctx_len <= 128:
            return sorted(set([min_p, n_tot]))
        if ctx_len <= 256:
            mid = int(rng.integers(min_p + 1, n_tot)) if n_tot > min_p + 1 else min_p
            return sorted(set([min_p, mid, n_tot]))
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
            ctx_len = int(rng.choice(V10_LENGTH_BUCKETS, p=V10_LENGTH_PROBS))
            if ctx_len >= 1920:
                bs = (
                    max(10, self.batch_size // 3)
                    if p == 16
                    else max(12, self.batch_size // 2)
                )
            elif ctx_len >= 1024:
                bs = (
                    max(14, self.batch_size // 2)
                    if p == 16
                    else max(18, (3 * self.batch_size) // 4)
                )
            else:
                bs = self.batch_size

            windows = [
                self._stress_augment(
                    rng, self.base_ds._sample_one(rng, ctx_len), ctx_len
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

            if rng.random() < 0.25 and p > 1 and ctx_len >= 128:
                pad_sim = int(rng.integers(1, p))
                full_batch[:, :, :pad_sim] = np.nan

            origins = self._pick_origins(rng, ctx_len)
            ctx_batch = full_batch[:, :, :ctx_len].copy()
            futs_all = np.stack(
                [full_batch[:, :, s_m * p : s_m * p + HORIZON] for s_m in origins],
                axis=2,
            )

            yield (
                torch.from_numpy(ctx_batch),
                torch.from_numpy(futs_all),
                torch.from_numpy(roles),
                torch.from_numpy(vmask),
                origins,
            )


def _eval_val4(model, v4_cases, v4_ctx, v4_naive, pub_ts, pub_c3, device, pad=True):
    ec.device = device
    ts_m, c3_m = pub_ts["_mase"], pub_c3["_mase"]
    ts_pd, c3_pd = pub_ts["per_dataset_nMASE"], pub_c3["per_dataset_nMASE"]
    from backtest_gate import predict_pair

    up_max = 0 if getattr(model.cfg, "patch_size", 32) <= 16 else 128
    up_w = 0.0 if up_max == 0 else 0.50
    q_cov, q_off = predict_pair(
        model, v4_cases, v4_ctx, pad=pad, upsample_max_len=up_max, upsample_w=up_w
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
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=36)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr", type=float, default=8e-6)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    # Optional config overrides on top of init-from checkpoint
    ap.add_argument("--use-dec-cov-iso", action="store_true")
    ap.add_argument("--apply-v1-self", action="store_true")
    ap.add_argument("--use-logv-self-bias", action="store_true")
    ap.add_argument("--self-bias-floor", type=float, default=None)
    ap.add_argument("--self-bias-init", type=float, default=0.0)
    ap.add_argument("--use-calm-cov-gate", action="store_true")
    ap.add_argument("--safe-quad-trend", action="store_true")
    ap.add_argument("--copy-lr-mult", type=float, default=1.0)
    ap.add_argument("--analog-dropout", type=float, default=None)
    # Data & loss mix (defaults match B's proven high-diversity train_v9 recipe + stress augmentations)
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
    ap.add_argument("--real-share", type=float, default=0.42)
    ap.add_argument("--kernel-share", type=float, default=0.22)
    ap.add_argument("--scm-share", type=float, default=0.14)
    ap.add_argument("--tsmixup-prob", type=float, default=0.35)
    ap.add_argument("--cov-dropout-prob", type=float, default=0.16)
    ap.add_argument("--distractor-prob", type=float, default=0.08)
    ap.add_argument("--decoupled-prob", type=float, default=0.05)
    ap.add_argument("--all-distractor-prob", type=float, default=0.10)
    ap.add_argument("--calm-decouple-prob", type=float, default=0.06)
    ap.add_argument("--shared-shock-prob", type=float, default=0.10)
    # Loss weights
    ap.add_argument("--cov-weight", type=float, default=0.55)
    ap.add_argument("--fused-weight", type=float, default=0.35)
    ap.add_argument("--w-pinball", type=float, default=0.70)
    ap.add_argument("--w-smooth-l1", type=float, default=0.20)
    ap.add_argument("--w-rel", type=float, default=0.10)
    ap.add_argument("--near-h-boost", type=float, default=0.45)
    ap.add_argument("--near-h-tau", type=float, default=20.0)
    ap.add_argument("--smooth-cap", type=float, default=4.0)
    ap.add_argument("--extrap-cap", type=float, default=3.5)
    # Dual-Pass Calibration Loss
    ap.add_argument("--dual-cal-prob", type=float, default=0.35)
    ap.add_argument("--off-loss-weight", type=float, default=0.20)
    ap.add_argument("--mix-loss-weight", type=float, default=0.30)
    # Multi-Paradigm Mixed-Covariate Mirror KD
    ap.add_argument("--teacher-ckpts", default="")
    ap.add_argument("--teacher-weights", default="")
    ap.add_argument("--short-teacher-weights", default="")
    ap.add_argument("--kd-weight", type=float, default=0.0)
    ap.add_argument("--short-kd-weight", type=float, default=-1.0)
    ap.add_argument("--kd-mirror", action="store_true")
    ap.add_argument(
        "--teacher-cov-mix",
        type=float,
        default=1.0,
        help="Target soft label = w*T(cov) + (1-w)*T(masked_cov)",
    )
    # Bookkeeping
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-snapshots-from", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=101)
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
    if args.use_dec_cov_iso:
        cfg_d["use_dec_cov_iso"] = True
    if args.apply_v1_self:
        cfg_d["apply_v1_self"] = True
    if args.use_logv_self_bias:
        cfg_d["use_logv_self_bias"] = True
    if args.self_bias_floor is not None:
        cfg_d["self_bias_floor"] = float(args.self_bias_floor)
    if args.use_calm_cov_gate:
        cfg_d["use_calm_cov_gate"] = True
    if args.safe_quad_trend:
        cfg_d["safe_quad_trend"] = True
    if args.analog_dropout is not None:
        cfg_d["analog_dropout"] = float(args.analog_dropout)

    cfg = BasinNextV9Config(**cfg_d)
    model = BasinNextV9(cfg).to(device)
    src_sd = dict(ickpt.get("ema_state_dict") or ickpt["state_dict"])
    # Weight-preserving SurgicalCopyTrend upgrade: use_quad_trend=False -> safe_quad_trend=True (0.00e+00 init drift!)
    if args.safe_quad_trend and not (
        ickpt["config"].get("use_quad_trend") or ickpt["config"].get("safe_quad_trend")
    ):
        k_mlp = "surgical_copy.mlp.0.weight"
        k_mw = "surgical_copy.mix_logits.weight"
        k_mb = "surgical_copy.mix_logits.bias"
        if k_mlp in src_sd and src_sd[k_mlp].shape != model.state_dict()[k_mlp].shape:
            old_w = src_sd[k_mlp]
            new_w = torch.zeros_like(
                model.state_dict()[k_mlp], device=old_w.device, dtype=old_w.dtype
            )
            # Exact feature layout: [0..271] prefix, [272..303] tr32+tr128, [304..319] NEW quad128,
            # tr_conf old [304,305,306,307,308] -> new [320,321,(new 322),323,324,(new 325),326],
            # suffix [sc_e(2), cf_e(3)] old [309..313] -> new [327..331]
            assert old_w.shape[1] == 314 and new_w.shape[1] == 332, (  # nosec B101 - shape and argument checks during research runs
                old_w.shape,
                new_w.shape,
            )
            new_w[:, :304] = old_w[:, :304]
            new_w[:, 320:322] = old_w[:, 304:306]
            new_w[:, 323:325] = old_w[:, 306:308]
            new_w[:, 326] = old_w[:, 308]
            new_w[:, 327:332] = old_w[:, 309:314]
            src_sd[k_mlp] = new_w

            old_mw = src_sd[k_mw]
            new_mw = torch.zeros_like(
                model.state_dict()[k_mw], device=old_mw.device, dtype=old_mw.dtype
            )
            assert old_mw.shape[0] == 144 and new_mw.shape[0] == 160, (  # nosec B101 - shape and argument checks during research runs
                old_mw.shape,
                new_mw.shape,
            )
            new_mw[:144] = old_mw
            src_sd[k_mw] = new_mw

            old_mb = src_sd[k_mb]
            new_mb = torch.full_like(
                model.state_dict()[k_mb], -1.8, device=old_mb.device, dtype=old_mb.dtype
            )
            new_mb[:144] = old_mb
            src_sd[k_mb] = new_mb
            print(
                "Upgraded SurgicalCopyTrend -> safe_quad_trend=True with exact weight-preserving feature map!",
                flush=True,
            )
    missing, unexpected = model.load_state_dict(src_sd, strict=False)
    assert not unexpected, (  # nosec B101 - shape and argument checks during research runs
        f"Unexpected keys when loading {args.init_from}: {unexpected}"
    )
    if missing:
        assert all(k.endswith("self_bias") for k in missing), (  # nosec B101 - shape and argument checks during research runs
            f"Unexpected missing keys: {missing}"
        )
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in missing:
                    p.fill_(args.self_bias_init)
        print(
            f"Initialized {len(missing)} new self_bias params at {args.self_bias_init:.2f}",
            flush=True,
        )

    n_params = count_parameters(model)
    assert n_params <= 30_000_000, f"Over 30M cap: {n_params:,}"  # nosec B101 - shape and argument checks during research runs
    print(
        f"=== V10 Calibrated [{args.name}] | warm={args.init_from} | params={n_params:,} ({n_params / 1e6:.2f}M) ===",
        flush=True,
    )
    print(
        f"    cfg: p={cfg.patch_size} enc_only={cfg.use_enc_only_group} dec_iso={cfg.use_dec_cov_iso} v1_self={cfg.apply_v1_self} logv={cfg.use_logv_self_bias} floor={cfg.self_bias_floor} calm_gate={cfg.use_calm_cov_gate} safe_quad={cfg.safe_quad_trend}",
        flush=True,
    )

    teachers, teacher_weights, short_teacher_weights = [], [], []
    if args.teacher_ckpts and args.kd_weight > 0.0:
        tpaths = [s.strip() for s in args.teacher_ckpts.split(",") if s.strip()]
        tweights = (
            [float(x) for x in args.teacher_weights.split(",") if x.strip()]
            if args.teacher_weights
            else [1.0] * len(tpaths)
        )
        stweights = (
            [float(x) for x in args.short_teacher_weights.split(",") if x.strip()]
            if args.short_teacher_weights
            else tweights
        )
        assert len(tweights) == len(tpaths) == len(stweights)  # nosec B101 - shape and argument checks during research runs
        for tp in tpaths:
            tm, _ = load_basin_next_checkpoint(tp, device)
            # Enable native V=1 self-projection on V9 teachers for clean univariate parity
            if hasattr(tm, "blocks"):
                for blk in tm.blocks:
                    if getattr(blk, "group_attn", None) is not None and hasattr(
                        blk.group_attn, "apply_v1_self"
                    ):
                        blk.group_attn.apply_v1_self = True
            for p_t in tm.parameters():
                p_t.requires_grad_(False)
            teachers.append(tm)
        teacher_weights = tweights
        short_teacher_weights = stweights
        skdw = args.short_kd_weight if args.short_kd_weight >= 0.0 else args.kd_weight
        print(
            f"Loaded {len(teachers)} KD teachers (w={teacher_weights} kd={args.kd_weight} | short_w={short_teacher_weights} skd={skdw}, mirror={args.kd_mirror}, cov_mix={args.teacher_cov_mix})",
            flush=True,
        )

    ema = EMA(model, decay=args.ema_decay)
    if args.copy_lr_mult != 1.0:
        decay_main, no_decay_main, decay_copy, no_decay_copy = [], [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_copy = n.startswith("surgical_copy.")
            no_d = (p.ndim < 2) or ("norm" in n.lower()) or ("bias" in n.lower())
            if is_copy:
                (no_decay_copy if no_d else decay_copy).append(p)
            else:
                (no_decay_main if no_d else decay_main).append(p)
        pgroups = [
            {
                "params": decay_main,
                "weight_decay": args.wd,
                "lr": args.lr,
                "lr_mult": 1.0,
            },
            {
                "params": no_decay_main,
                "weight_decay": 0.0,
                "lr": args.lr,
                "lr_mult": 1.0,
            },
            {
                "params": decay_copy,
                "weight_decay": args.wd,
                "lr": args.lr * args.copy_lr_mult,
                "lr_mult": args.copy_lr_mult,
            },
            {
                "params": no_decay_copy,
                "weight_decay": 0.0,
                "lr": args.lr * args.copy_lr_mult,
                "lr_mult": args.copy_lr_mult,
            },
        ]
    else:
        pgroups = [
            dict(g, lr_mult=1.0) for g in make_param_groups(model, args.lr, args.wd)
        ]
    opt = torch.optim.AdamW(
        pgroups, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda")
    )

    # Load zero-shot val_add_v4 + cached published baselines (ZERO NASA!)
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

    ds = CalibratedMultiOriginDataset(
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
        shared_shock_prob=args.shared_shock_prob,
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
    rng_step = np.random.default_rng(args.seed + 777)
    t_start = time.time()
    origins_seen = 0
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
            pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)

        opt.zero_grad(set_to_none=True)
        step_m = {k: 0.0 for k in acc}
        for _ in range(args.grad_accum):
            ctx, futs_all, roles, vmask, origins = next(it)
            b_sz, v_sz = ctx.shape[0], ctx.shape[1]
            s_tot = (ctx.shape[-1] // cfg.patch_size) + len(
                origins
            ) * model.n_out_patches
            # Hard token-budget VRAM guard (keeps peak <= 8.5 GiB even on p=16 L=1920 V=14!)
            max_b_tok = max(4, 17500 // max(1, v_sz * s_tot))
            if b_sz > max_b_tok:
                ctx = ctx[:max_b_tok]
                futs_all = futs_all[:max_b_tok]
                roles = roles[:max_b_tok]
                vmask = vmask[:max_b_tok]
                b_sz = max_b_tok
            origins_seen += b_sz * len(origins)
            ctx = ctx.to(device, non_blocking=True)
            futs_all = futs_all.to(device, non_blocking=True)
            roles = roles.to(device, non_blocking=True)
            vmask = vmask.to(device, non_blocking=True)

            do_dual = (
                (v_sz > 1)
                and (args.dual_cal_prob > 0.0)
                and (rng_step.random() < args.dual_cal_prob)
                and (ctx.shape[-1] <= 1024)
                and (b_sz * v_sz * s_tot <= 8800)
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
                        origins=origins,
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
                    # Masked-covariate target loss + 50/50 calibrated blend target loss (identical causal target frame!)
                    tw = torch.ones(
                        (b_sz, len(origins)), dtype=torch.float64, device=device
                    )
                    tw_last = torch.ones((b_sz,), dtype=torch.float64, device=device)
                    y_tgt = futs_all[:, 0]
                    loc_t = out_c["anc_loc"][:, 0]
                    sc_t = out_c["anc_scale"][:, 0]
                    mase_t = out_c["anc_mase"][:, 0]
                    zl_t = out_c["z_last"][:, 0]

                    zb_c, zb_o = (
                        out2["base_z_all"][:b_sz, 0],
                        out2["base_z_all"][b_sz:, 0],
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
                        tw,
                        model.dense_levels,
                        model.dense_med_idx,
                        **loss_kw,
                    )
                    l_off_f, *_ = _asinh_single_loss(
                        zf_o,
                        y_tgt[:, -1],
                        loc_t[:, -1],
                        sc_t[:, -1],
                        mase_t[:, -1],
                        zl_t[:, -1],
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
                        tw,
                        model.dense_levels,
                        model.dense_med_idx,
                        **loss_kw,
                    )
                    l_mix_f, *_ = _asinh_single_loss(
                        zf_m,
                        y_tgt[:, -1],
                        loc_t[:, -1],
                        sc_t[:, -1],
                        mase_t[:, -1],
                        zl_t[:, -1],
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
                    out_off_kd = {"base_z_last": zb_o[:, -1], "fused_z_last": zf_o}
                else:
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
                        **loss_kw,
                    )
                    m["l_off"] = 0.0
                    m["l_mix"] = 0.0
                    out_for_kd = out
                    out_off_kd = None

                l_kd_val = 0.0
                if teachers:
                    is_short = ctx.shape[-1] <= 128
                    tw_cur = short_teacher_weights if is_short else teacher_weights
                    kdw_cur = (
                        args.short_kd_weight
                        if (is_short and args.short_kd_weight >= 0.0)
                        else args.kd_weight
                    )
                    t_cov = teacher_ensemble_raw41(
                        teachers, tw_cur, ctx, roles, vmask, mirror=args.kd_mirror
                    )
                    t_off = None
                    if v_sz > 1 and (
                        args.teacher_cov_mix < 1.0 or out_off_kd is not None
                    ):
                        ctx_o_t = ctx.clone()
                        ctx_o_t[:, 1:] = float("nan")
                        vm_o_t = vmask.clone()
                        vm_o_t[:, 1:] = False
                        t_off = teacher_ensemble_raw41(
                            teachers,
                            tw_cur,
                            ctx_o_t,
                            roles,
                            vm_o_t,
                            mirror=args.kd_mirror,
                        )
                    t_raw41 = t_cov.clone()
                    if t_off is not None and args.teacher_cov_mix < 1.0:
                        t_raw41[:, 0] = (
                            args.teacher_cov_mix * t_cov[:, 0]
                            + (1.0 - args.teacher_cov_mix) * t_off[:, 0]
                        )

                    loc_l = out_for_kd["anc_loc"][:, :, -1, None, None]
                    sc_l = out_for_kd["anc_scale"][:, :, -1, None, None].clamp_min(
                        1e-12
                    )
                    mase_l = out_for_kd["anc_mase"][:, :, -1].clamp_min(1e-12)
                    t_z41 = torch.asinh(((t_raw41 - loc_l) / sc_l).clamp(-1e5, 1e5))
                    s_z_b = out_for_kd["base_z_all"][:, :, -1].double()
                    s_z_f = out_for_kd["fused_z_last"].double()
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
                        l_kd_off = (
                            (2.0 * (0.55 * eo_b + 0.45 * eo_f) * sb_t).mean().float()
                        )
                        l_kd = 0.70 * l_kd + 0.30 * l_kd_off
                    l_kd_val = float(l_kd.item())
                    loss = (1.0 - kdw_cur) * loss + kdw_cur * l_kd
                m["l_kd"] = l_kd_val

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
            rate_m_hr = (origins_seen / 1e6) / max(elapsed_m / 60.0, 1e-4)
            print(
                f"step {step:6d}/{args.steps} | lr={cur_lr:.2e} | loss={avg['loss']:.4f} "
                f"(pin={avg['l_pin']:.3f} kd={avg['l_kd']:.3f} off={avg['l_off']:.3f} mix={avg['l_mix']:.3f} tgt={avg['target_rel']:.3f}) "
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
            rep = _eval_val4(
                model, v4_cases, v4_ctx, v4_naive, pub_ts, pub_c3, device, pad=True
            )
            for tag_k in ("cov", "off", "mix"):
                r = rep[tag_k]
                print(
                    f"  [val_add_v4 step {step:6d} {tag_k:3s}] w={r['nMASE_w']:.4f} old8={r['nMASE_old8']:.4f} new6={r['nMASE_new']:.4f} "
                    f"7src={r['nMASE_7']:.4f} nCRPS={r['nCRPS']:.4f} med={r['median_case']:.4f} geom={r['case_geomean']:.4f} "
                    f"WR={r['WR_TS']:.1f}%/{r['WR_C3']:.1f}% best={r['best_ds']}/14 vsTS={r['vsTS_ds']}/14",
                    flush=True,
                )
            model.load_state_dict(backup, strict=True)
            model.train()

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"eval_step": step, "origins": origins_seen, "val_add_v4": rep}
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
        f"=== FINISHED {args.name} in {(time.time() - t_start) / 60:.1f} min | orig={origins_seen / 1e6:.2f}M | best_cov={best_w_cov:.4f} best_mix={best_w_mix:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
