"""Build the 190,174-Window 7-Elite-Teacher Anti-Damped Grand KD Corpus (`basin_215m_kd_v9_grand`)
100% locally on RTX 5070 ($0.00 RunPod cost!).

Zero-Leakage Composition (L in {64, 128, 256, 512, 1024, 2048} x V in {2, 6}):
  - Parts A+B+C (140,174 windows): Reused verbatim from `basin_215m_kd_v8_elite` (0% pools_v4!)
      -> 100% ZERO-GPU reuse for `chronos3_base`, `timestral_209m`, `timeh2o_v1` (all 140k)
      -> 100% ZERO-GPU reuse for `basin_tiny` on Parts A+B (~112k from kd_5t_80k + kd_6t_v6_64k)!
  - Part D (50,000 FRESH v9 targeted windows, extra mass on L=64, L=128, L=1024!):
      * 32% `synth_machinery_v9` (8 general-physics families: charge-dwell-discharge RC cycles,
             quiet-start 4..25sigma growing waves, multi-scale trend+ripple, coherent vibration,
             long-baseline transient load-drop rebound, diurnal operational cycles)
      * 26% `synth_coupled` (test_protocol, bounded_cycle, smooth_degradation, coupled_ode)
      *  8% `synth_switching` (periodic PWM/pulse/thermal switching)
      * 34% `REAL_167` with `dynamic_boost=0.0` (restoring composites, bondline, milling, supercap, converters!)

7 Elite Specialist Teachers (covering EVERY SINGLE NASA & OPS regime winner!):
  1. `chronos3_base`  (473M — #1 milling, turbofan, qit_ti_milling, battery_rw)
  2. `chronos3_small` (156M — #1 lap_joint_cracks, bearings_ims, lbnl_building59, rwth_home_storage, #2 cap_stress)
  3. `timestral_209m` (209M — #1 composites, mosfet_aging, turbofan_flights, kit_gas_turbine, ebike_pack, gearbox)
  4. `timeh2o_v1`     (     — #1 emco_turning, reprise_actuator, rotor_bar_fatigue)
  5. `tsfm1_224m`     (224M — #1 battery_hirf transient recovery, kaplan_hydro)
  6. `basin_tiny`     (29.6M — #1 capacitor_stress 0.8503, #1 turbofan 0.7949!)
  7. `basin_v9_init`  (214.7M — #1 igbt_aging 0.6358, battery_aging, femto, satellite_power, cira_pumps, rise, reamed)

Pass 2 Fusion & Mandatory Audit:
  - Sharp margin-masked CDF-mixture fusion (beta=24.0, hard-mask teachers > e_min + 0.15)
  - Anti-Damping `g_kd` gate: gates out damped Q* on >=3sigma windows so 100% pure GT supervises
    whenever teachers flatten a true high-sigma ramp or growing wave!
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in (
    "src/18_basin_220m",
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
    "benchmarks/fakebench-ts/src",
):
    sys.path.insert(0, str(ROOT / sub))

import synth_coupled as _sc  # noqa: E402
import synth_machinery_v9 as _sm9  # noqa: E402
import synth_switching as _ssw  # noqa: E402
from build_kd_corpus_5t import (  # noqa: E402
    CACHE_HF,
    HORIZON,
    Q_LEVELS,
    _clean_ctx_np,
    _fuse_cdf_mixture,
    _group_by_active_covs,
)
from data_220m import FastRealPool  # noqa: E402
from eval_220m_full import load_basin_215m  # noqa: E402
from eval_utils_220m import guarded_all  # noqa: E402
from eval_v4 import load_basin_next_checkpoint  # noqa: E402
from infer_v9 import predict_v9_batch  # noqa: E402

LENGTHS = (64, 128, 256, 512, 1024, 2048)
# Extra emphasis on L=64 (20% -> +10k), L=128 (22% -> +11k), L=1024 (18% -> +9k)!
PART_D_PROBS = (0.20, 0.22, 0.14, 0.14, 0.18, 0.12)

GRAND_TEACHERS = [
    "chronos3_base",
    "timestral_209m",
    "timeh2o_v1",
    "basin_tiny",
    "chronos3_small",
    "tsfm1_224m",
    "basin_v9_init",
]

DIR_KD5 = ROOT / "data/02_processed/basin_215m_kd_5t_80k"
DIR_KD6 = ROOT / "data/02_processed/basin_215m_kd_6t_v6_64k"
DIR_KD8 = ROOT / "data/02_processed/basin_215m_kd_v8_elite"
INIT_V9_CKPT = ROOT / "results/basin_220m/init_v9_blend_70_20_10_sb35.pt"
TINY_CKPT = (
    ROOT / "results/basin_next/bn_v13_v11a_safeq_head/champion_v13_v11a_safeq.pt"
)


def build_shards(out_dir: Path, n_part_d: int = 50000, seed: int = 2099) -> None:
    """Pass 0: Assemble 190,174 clean windows (Parts A+B+C from kd_v8_elite + Part D fresh v9)."""
    man_p = out_dir / "windows_manifest.json"
    if man_p.exists():
        print(f"[PASS 0] Reusing existing manifest -> {man_p}", flush=True)
        return

    t0 = time.time()
    rng = np.random.default_rng(seed)
    probs = np.asarray(PART_D_PROBS, dtype=np.float64)
    probs /= probs.sum()

    # Real pool with dynamic_boost=0.0 so composites, bondline, milling, supercap & converters get full 1.0x weight!
    real_pool = FastRealPool(
        ROOT / "data/02_processed/basin_220m_real",
        battery_cap_share=0.25,
        dynamic_boost=0.0,
        use_memmap=True,
    )
    man8 = json.loads((DIR_KD8 / "windows_manifest.json").read_text(encoding="utf-8"))
    sh8_map = {s["name"]: s for s in man8["shards"]}
    manifest = {"n_total": 0, "shards": []}

    for L, lp in zip(LENGTHS, probs):
        n_d_L = int(round(n_part_d * float(lp)))
        for vb, vp in ((2, 0.40), (6, 0.60)):
            sh_name = f"shard_L{L}_V{vb}"
            s8 = sh8_map[sh_name]
            d8 = np.load(DIR_KD8 / f"{sh_name}_data.npz")
            n8 = int(d8["ctx"].shape[0])
            nA, nB, nC = int(s8["nA"]), int(s8["nB"]), int(s8["nC"])
            idx_b_keep = d8["idx_b_keep"].astype(np.int64)

            # Part D: 50,000 fresh targeted v9 windows!
            nD = int(round(n_d_L * vp))
            ctx_d = np.full((nD, vb, L), np.nan, dtype=np.float32)
            fut_d = np.full((nD, vb, HORIZON), np.nan, dtype=np.float32)
            vm_d = np.zeros((nD, vb), dtype=bool)
            st_d = np.empty(nD, dtype=np.int8)
            for j in range(nD):
                v_eff = 1 if (vb == 2 and rng.random() < 0.35) else vb
                n_cov = max(0, v_eff - 1)
                u = rng.random()
                if u < 0.32:
                    w = _sm9.sample_machinery_v9_table(rng, L + HORIZON, n_cov)
                    st_d[j] = 4  # machinery_v9
                elif u < 0.58:
                    w = _sc.sample_coupled_table(rng, L + HORIZON, n_cov)
                    st_d[j] = 5  # synth_coupled
                elif u < 0.66:
                    w = _ssw.sample_switching_table(rng, L + HORIZON, n_cov)
                    st_d[j] = 6  # synth_switching
                else:
                    w = real_pool.sample_window(
                        rng, L, max_vars=v_eff, p_target_swap=0.45, p_time_warp=0.20
                    )
                    st_d[j] = 7  # real_unboosted
                if rng.random() < 0.50:
                    w = -w
                va = min(w.shape[0], vb)
                ctx_d[j, :va] = w[:va, :L]
                fut_d[j, :va] = w[:va, L : L + HORIZON]
                vm_d[j, :va] = True

            ctx_all = np.concatenate([d8["ctx"].astype(np.float32), ctx_d], axis=0)
            fut_all = np.concatenate([d8["fut"].astype(np.float32), fut_d], axis=0)
            vm_all = np.concatenate([d8["vmask"].astype(bool), vm_d], axis=0)
            st_all = np.concatenate([d8["src_type"].astype(np.int8), st_d], axis=0)
            n_sh = int(ctx_all.shape[0])

            np.savez(
                out_dir / f"{sh_name}_data.npz",
                ctx=ctx_all,
                fut=fut_all,
                vmask=vm_all,
                src_type=st_all,
                idx_b_keep=idx_b_keep,
            )
            manifest["shards"].append(
                {
                    "name": sh_name,
                    "L": L,
                    "V": vb,
                    "n": n_sh,
                    "n8": n8,
                    "nA": nA,
                    "nB": nB,
                    "nC": nC,
                    "nD": nD,
                }
            )
            manifest["n_total"] += n_sh
            print(
                f"  [PASS 0] {sh_name:14s}: n={n_sh:6,d} (v8={n8:5,d} [A={nA}+B={nB}+C={nC}] + D_v9={nD:4,d})",
                flush=True,
            )

    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[PASS 0 DONE] {manifest['n_total']:,} grand v9 windows assembled in {time.time() - t0:.1f}s",
        flush=True,
    )


def _load_teacher_model(teacher_name: str, device: torch.device):
    if teacher_name == "basin_v9_init":
        model, _ = load_basin_215m(INIT_V9_CKPT, device)
        return model
    if teacher_name == "basin_tiny":
        model, _ = load_basin_next_checkpoint(str(TINY_CKPT), device)
        model.eval()
        return model
    if teacher_name == "timeh2o_v1":
        from fakebench_ts.models import QUANTILE_LEVELS
        from h2ofm import TimeH2O

        snaps = sorted((CACHE_HF / "models--h2oai--timeh2o-v1/snapshots").iterdir())
        m_h2o = TimeH2O.from_pretrained(str(snaps[-1]), device="cuda", batch_size=32)

        def _run_h2o(ctxs, horizon):
            results = m_h2o.forecast_many(
                np.asarray(ctxs, dtype=np.float32),
                horizon,
                quantile_levels=list(QUANTILE_LEVELS),
            )
            return np.stack([r.quantiles.T for r in results])

        _run_h2o.uses_covariates = False
        return _run_h2o
    if teacher_name == "timestral_209m":
        from fakebench_ts import models

        return models.timestral(
            model_id="mistralai/Timestral-209M",
            revision="9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
            max_context=2048,
            device="cuda",
            cache_dir=str(CACHE_HF),
        )
    if teacher_name == "chronos3_base":
        from fakebench_ts import models

        return models.chronos3(
            model_id="amazon/chronos-3-base",
            revision=None,
            device="cuda",
            batch_size=32,
            cache_dir=str(CACHE_HF),
        )
    if teacher_name == "chronos3_small":
        from fakebench_ts import models

        return models.chronos3(
            model_id="amazon/chronos-3-small",
            revision="807c03969daac1d7048aa2af2b7dadcee11d4747",
            device="cuda",
            batch_size=32,
            cache_dir=str(CACHE_HF),
        )
    if teacher_name == "tsfm1_224m":
        import predictai_tsfm as tsfm

        snaps = sorted(
            (CACHE_HF / "models--CelMind--predict-ai-tsfm-1/snapshots").iterdir()
        )
        if not snaps:
            raise FileNotFoundError("Missing cached CelMind/predict-ai-tsfm-1 snapshot")
        return tsfm.load_model(
            "tsfm-1-224m",
            checkpoint=snaps[-1] / "tsfm-1-224m-v1",
            device="cuda",
            dtype="bfloat16",
            batch_size=64,
        )
    raise ValueError(teacher_name)


def _infer_slice(
    teacher_name: str,
    model,
    ctx: np.ndarray,
    vmask: np.ndarray,
    L: int,
    device: torch.device,
) -> np.ndarray:
    n = ctx.shape[0]
    if n == 0:
        return np.zeros((0, 9, HORIZON), dtype=np.float32)
    preds = np.full((n, 9, HORIZON), np.nan, dtype=np.float32)

    if teacher_name == "basin_v9_init":
        bs = 32 if L <= 256 else (16 if L <= 512 else (8 if L <= 1024 else 4))
        for s0 in range(0, n, bs):
            sl = slice(s0, min(n, s0 + bs))
            preds[sl] = predict_v9_batch(
                model,
                ctx[sl, :1, :],
                ctx[sl, 1:, :],
                device,
                upsample_max_len=0,
                upsample_w=0.0,
                use_base=False,
                use_bf16=False,
                var_mask_np=vmask[sl],
                upsample_one_call=False,
            )
    elif teacher_name == "basin_tiny":
        bs = 48 if L <= 256 else (24 if L <= 512 else (16 if L <= 1024 else 8))
        for s0 in range(0, n, bs):
            sl = slice(s0, min(n, s0 + bs))
            preds[sl] = predict_v9_batch(
                model,
                ctx[sl, :1, :],
                ctx[sl, 1:, :],
                device,
                upsample_max_len=128,
                upsample_w=0.50,
                use_base=False,
                use_bf16=False,
                var_mask_np=vmask[sl],
                upsample_one_call=False,
            )
    elif teacher_name == "tsfm1_224m":
        # Fast batched univariate TSFM-1-224M inference (captures transient drop recovery & hydro physics cleanly!)
        bs = 64 if L <= 256 else (32 if L <= 1024 else 16)
        arr_2d = np.stack(
            [_clean_ctx_np(ctx[i, :1, :])[0] for i in range(n)], axis=0
        ).astype(np.float32)
        for s0 in range(0, n, bs):
            sl = slice(s0, min(n, s0 + bs))
            res = model.forecast(arr_2d[sl], horizon=HORIZON, batch_size=bs)
            # res.quantiles shape: (B, H, 9) -> transpose to (B, 9, H)
            preds[sl] = np.asarray(res.quantiles, dtype=np.float32).transpose(0, 2, 1)
    elif teacher_name in (
        "timestral_209m",
        "chronos3_base",
        "chronos3_small",
        "timeh2o_v1",
    ):
        takes = getattr(model, "uses_covariates", False)
        groups = _group_by_active_covs(vmask) if takes else {0: np.arange(n)}
        if teacher_name == "timeh2o_v1":
            bs = 32 if L <= 512 else (16 if L <= 1024 else 8)
        elif teacher_name == "timestral_209m":
            bs = 24 if L <= 256 else (12 if L <= 512 else (6 if L <= 1024 else 4))
        elif teacher_name == "chronos3_small":
            bs = 32 if L <= 256 else (16 if L <= 512 else (8 if L <= 1024 else 4))
        else:
            bs = 16 if L <= 256 else (8 if L <= 512 else (4 if L <= 1024 else 2))
        for cn, mem in sorted(groups.items()):
            for s0 in range(0, len(mem), bs):
                pt = mem[s0 : s0 + bs]
                ctxs = [_clean_ctx_np(ctx[i, :1, :])[0] for i in pt]
                if takes and cn > 0:
                    given = np.stack(
                        [_clean_ctx_np(ctx[i, 1 : 1 + cn, :]) for i in pt], axis=0
                    )
                    q = model(ctxs, HORIZON, past_covariates=given)
                else:
                    q = model(ctxs, HORIZON)
                preds[pt] = np.asarray(q, dtype=np.float32)

    ctxs_list = [ctx[i, 0] for i in range(n)]
    return guarded_all(preds, ctxs_list, reach=10.0, hold=None).astype(np.float32)


def run_grand_teacher(out_dir: Path, teacher_name: str, device: torch.device) -> None:
    manifest = json.loads(
        (out_dir / "windows_manifest.json").read_text(encoding="utf-8")
    )
    t_dir = out_dir / f"teacher_{teacher_name}"
    t_dir.mkdir(parents=True, exist_ok=True)
    if all((t_dir / f"{s['name']}.npy").exists() for s in manifest["shards"]):
        print(
            f"[TEACHER {teacher_name}] All shards already cached -> skipping!",
            flush=True,
        )
        return

    print(f"\n=== Grand Teacher: {teacher_name} on {device} ===", flush=True)
    t_all = time.time()
    model = None

    for sh in manifest["shards"]:
        sh_name, L, n = sh["name"], int(sh["L"]), int(sh["n"])
        n8, nA, nB = (
            int(sh["n8"]),
            int(sh["nA"]),
            int(sh["nB"]),
        )
        out_p = t_dir / f"{sh_name}.npy"
        if out_p.exists():
            continue

        t0 = time.time()
        dat = np.load(out_dir / f"{sh_name}_data.npz")
        ctx, vmask, idx_b = dat["ctx"], dat["vmask"], dat["idx_b_keep"]
        preds = np.empty((n, 9, HORIZON), dtype=np.float32)
        reused = 0
        ran = 0

        # Check direct reuse from kd_v8_elite for Parts A+B+C [0 : n8]
        p8 = DIR_KD8 / f"teacher_{teacher_name}" / f"{sh_name}.npy"
        if p8.exists():
            preds[:n8] = np.load(p8).astype(np.float32)
            reused += n8
            run_from = n8
        elif teacher_name == "basin_tiny":
            # Reuse Part A from kd_5t_80k and Part B from kd_6t_v6_64k!
            pA = DIR_KD5 / "teacher_basin_tiny" / f"{sh_name}.npy"
            if nA > 0 and pA.exists():
                preds[:nA] = np.load(pA).astype(np.float32)
                reused += nA
            elif nA > 0:
                if model is None:
                    model = _load_teacher_model(teacher_name, device)
                preds[:nA] = _infer_slice(
                    teacher_name, model, ctx[:nA], vmask[:nA], L, device
                )
                ran += nA
            pB = DIR_KD6 / "teacher_basin_tiny" / f"{sh_name}.npy"
            if nB > 0 and pB.exists():
                preds[nA : nA + nB] = np.load(pB)[idx_b].astype(np.float32)
                reused += nB
            elif nB > 0:
                if model is None:
                    model = _load_teacher_model(teacher_name, device)
                preds[nA : nA + nB] = _infer_slice(
                    teacher_name,
                    model,
                    ctx[nA : nA + nB],
                    vmask[nA : nA + nB],
                    L,
                    device,
                )
                ran += nB
            run_from = nA + nB
        elif teacher_name == "tsfm1_224m":
            # Run TSFM-1-224M on Part C (machinery v8) + Part D (fresh v9 machinery/coupled/switching/real_unboosted = 68k windows)
            # Leaving Part A+B as NaN -> cleanly skipped (err_k=10) during fusion while giving full specialist coverage on Parts C+D!
            preds[: nA + nB] = np.nan
            run_from = nA + nB
        else:
            run_from = 0

        if run_from < n:
            if model is None:
                model = _load_teacher_model(teacher_name, device)
            preds[run_from:] = _infer_slice(
                teacher_name, model, ctx[run_from:], vmask[run_from:], L, device
            )
            ran += n - run_from

        np.save(out_p, preds)
        dt = time.time() - t0
        print(
            f"  [{teacher_name:15s}] {sh_name:14s} (n={n:6d} | reused={reused:5d}, ran={ran:5d}) in {dt:5.1f}s ({max(ran, 1) / max(dt, 1e-3):.1f} ran/s)",
            flush=True,
        )

    if model is not None:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(
        f"=== Teacher {teacher_name} COMPLETE in {(time.time() - t_all) / 60:.1f} min ===",
        flush=True,
    )


def fuse_and_audit(
    out_dir: Path, teachers: list[str], beta: float = 24.0, margin: float = 0.15
) -> None:
    """Pass 2: Sharp Top-Winner Margin-Masked CDF-Mixture Fusion + Anti-Damping `g_kd` Gate + Mandatory Audit!"""
    manifest = json.loads(
        (out_dir / "windows_manifest.json").read_text(encoding="utf-8")
    )
    k_t = len(teachers)
    w_tot = np.zeros(k_t, dtype=np.float64)
    wins = np.zeros(k_t, dtype=np.int64)
    n_tot = 0
    g_sum = 0.0
    e_star_list = []
    e_indiv_sum = np.zeros(k_t, dtype=np.float64)

    nan_q = 0
    calm_cnt = 0
    calm_gt_exp = 0
    calm_q_exp = 0
    r_all, r_z3, r_z5, r_z10 = [], [], [], []

    for sh in manifest["shards"]:
        sh_name, n = sh["name"], int(sh["n"])
        dat = np.load(out_dir / f"{sh_name}_data.npz")
        ctx = dat["ctx"]
        fut = dat["fut"]
        y_true = fut[:, 0, :].astype(np.float64)
        x0 = ctx[:, 0, :].astype(np.float64)
        last_v = np.where(np.isfinite(x0[:, -1]), x0[:, -1], np.nanmean(x0, axis=-1))
        fin_y = np.isfinite(y_true)
        naive_mae = np.where(fin_y, np.abs(y_true - last_v[:, None]), 0.0).sum(
            axis=-1
        ) / np.maximum(fin_y.sum(axis=-1), 1.0)
        scale_ctx = np.nanstd(x0, axis=-1)
        denom = np.maximum(naive_mae, np.maximum(0.05 * scale_ctx, 1e-6))

        q_stack = np.stack(
            [
                np.load(out_dir / f"teacher_{tn}" / f"{sh_name}.npy").astype(np.float64)
                for tn in teachers
            ],
            axis=0,
        )
        err_k = np.full((k_t, n), 10.0, dtype=np.float64)
        for k in range(k_t):
            qk = q_stack[k]
            ok_q = np.isfinite(qk).all(axis=(1, 2))
            med_mae = np.where(fin_y, np.abs(qk[:, 4, :] - y_true), 0.0).sum(
                axis=-1
            ) / np.maximum(fin_y.sum(axis=-1), 1.0)
            diff = y_true[:, None, :] - qk
            pb = 2.0 * np.maximum(
                Q_LEVELS[None, :, None] * diff, (Q_LEVELS[None, :, None] - 1.0) * diff
            ).mean(axis=1)
            crps = np.where(fin_y, pb, 0.0).sum(axis=-1) / np.maximum(
                fin_y.sum(axis=-1), 1.0
            )
            score = (0.60 * med_mae + 0.40 * crps) / denom
            err_k[k] = np.where(
                ok_q & np.isfinite(score), np.clip(score, 0.0, 5.0), 10.0
            )

        # Sharp Top-Winner Margin-Masked Softmax (prevents 6 flat teachers diluting 1 winner!)
        e_min = err_k.min(axis=0, keepdims=True)
        in_margin = (err_k <= e_min + margin) & (err_k < 5.0)
        logits = -beta * (err_k - e_min)
        exp_l = np.exp(np.clip(logits, -30.0, 0.0)) * in_margin
        w = exp_l / np.maximum(exp_l.sum(axis=0, keepdims=True), 1e-12)

        # Replace any 0-weight NaN teacher slices (e.g. tsfm1 on Parts A+B) with best finite teacher before CDF sort!
        best_k = err_k.argmin(axis=0)
        q_best = q_stack[best_k, np.arange(n)]  # (N, 9, H)
        q_stack_clean = np.where(np.isfinite(q_stack), q_stack, q_best[None, :, :, :])
        q_stack_clean = np.nan_to_num(q_stack_clean, nan=0.0, posinf=0.0, neginf=0.0)
        q_star = _fuse_cdf_mixture(q_stack_clean, w)
        med_star = np.where(fin_y, np.abs(q_star[:, 4, :] - y_true), 0.0).sum(
            axis=-1
        ) / np.maximum(fin_y.sum(axis=-1), 1.0)
        e_star = med_star / denom

        # Anti-Damping g_kd Gate:
        g_acc = np.clip((1.05 - e_star) / 0.25, 0.0, 1.0)
        mu_c = np.nanmean(x0, axis=-1)
        sd_c = np.maximum(scale_ctx, 1e-12)
        zmax = np.nanmax(np.abs((y_true - mu_c[:, None]) / sd_c[:, None]), axis=-1)
        pm56 = np.mean(np.abs(q_star[:, 4, 56:] - last_v[:, None]), axis=-1)
        tm56 = np.where(
            fin_y[:, 56:], np.abs(y_true[:, 56:] - last_v[:, None]), 0.0
        ).sum(axis=-1) / np.maximum(fin_y[:, 56:].sum(axis=-1), 1.0)
        mv_rat = np.where(tm56 > 0.05 * sd_c, pm56 / np.maximum(tm56, 1e-12), 1.0)
        g_mv = np.where(zmax >= 3.0, np.clip((mv_rat - 0.35) / 0.35, 0.0, 1.0), 1.0)
        g_kd = (g_acc * g_mv).astype(np.float32)

        bad = ~np.isfinite(q_star).all(axis=(1, 2))
        nan_q += int(bad.sum())
        g_kd[bad] = 0.0
        q_star = np.nan_to_num(q_star, nan=0.0, posinf=0.0, neginf=0.0)
        np.savez(
            out_dir / f"{sh_name}_kd.npz", q_star=q_star.astype(np.float32), g_kd=g_kd
        )

        c32 = np.nanstd(x0[:, -min(32, x0.shape[1]) :], axis=-1) / sd_c
        is_calm = c32 < 0.05
        calm_cnt += int(is_calm.sum())
        if is_calm.any():
            calm_gt_exp += int(
                (
                    np.nanmean(np.abs(y_true[is_calm] - last_v[is_calm, None]), axis=-1)
                    / sd_c[is_calm]
                    > 0.25
                ).sum()
            )
            calm_q_exp += int(
                (
                    np.mean(
                        np.abs(q_star[is_calm, 4, :] - last_v[is_calm, None]), axis=-1
                    )
                    / sd_c[is_calm]
                    > 0.25
                ).sum()
            )

        ok = (scale_ctx > 1e-6) & (tm56 > 0.05 * sd_c) & (g_kd > 0.5)
        if ok.any():
            rc = np.clip(mv_rat[ok], 0.0, 5.0)
            zm = zmax[ok]
            r_all.append(rc)
            r_z3.append(rc[zm >= 3])
            r_z5.append(rc[zm >= 5])
            r_z10.append(rc[zm >= 10])

        w_tot += w.sum(axis=1)
        best_idx = err_k.argmin(axis=0)
        for k in range(k_t):
            wins[k] += int((best_idx == k).sum())
            e_indiv_sum[k] += float(np.clip(err_k[k], 0.0, 3.0).sum())
        n_tot += n
        g_sum += float(g_kd.sum())
        e_star_list.append(e_star)

    e_all = np.concatenate(e_star_list)
    calm_q_pct = 100.0 * calm_q_exp / max(calm_cnt, 1)
    calm_gt_pct = 100.0 * calm_gt_exp / max(calm_cnt, 1)
    med5 = float(np.median(np.concatenate(r_z5))) if r_z5 else 0.0
    med10 = float(np.median(np.concatenate(r_z10))) if r_z10 else 0.0

    report = {
        "n_total": n_tot,
        "teachers": teachers,
        "beta": beta,
        "margin": margin,
        "mean_g_kd": round(g_sum / max(n_tot, 1), 4),
        "med_e_star": round(float(np.median(e_all)), 4),
        "mean_e_star": round(float(np.mean(np.clip(e_all, 0, 3))), 4),
        "audit": {
            "nan_q_star": nan_q,
            "calm32_count": calm_cnt,
            "calm32_gt_explode_pct": round(calm_gt_pct, 2),
            "calm32_qstar_explode_pct": round(calm_q_pct, 2),
            "med_mv_ge5sigma_active": round(med5, 3),
            "med_mv_ge10sigma_active": round(med10, 3),
        },
        "teacher_stats": {
            tn: {
                "weight_share": round(float(w_tot[k] / max(n_tot, 1)), 4),
                "win_share": round(float(wins[k] / max(n_tot, 1)), 4),
                "mean_err": round(float(e_indiv_sum[k] / max(n_tot, 1)), 4),
            }
            for k, tn in enumerate(teachers)
        },
    }
    (out_dir / "kd_fusion_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        "\n================ GRAND 7-TEACHER KD FUSION & MANDATORY AUDIT ================",
        flush=True,
    )
    print(
        f"  Total={n_tot:,} | mean_g_kd={report['mean_g_kd']:.3f} | med_e*={report['med_e_star']:.4f}",
        flush=True,
    )
    print(
        f"  AUDIT: nan={nan_q} | calm32_GT={calm_gt_pct:.1f}% | calm32_Q*={calm_q_pct:.1f}% | >=5sig_mv={med5:.3f} | >=10sig_mv={med10:.3f}",
        flush=True,
    )
    for tn, st in report["teacher_stats"].items():
        print(
            f"    {tn:16s} | w={st['weight_share']:6.1%} | win={st['win_share']:6.1%} | err={st['mean_err']:.4f}",
            flush=True,
        )
    if nan_q != 0:
        raise RuntimeError(f"AUDIT FAILED: {nan_q} NaN windows!")
    if calm_q_pct > 28.0:
        raise RuntimeError(f"AUDIT FAILED: calm32 Q* explode {calm_q_pct:.1f}% > 28%!")
    if med5 < 0.68:
        raise RuntimeError(
            f"AUDIT FAILED: >=5sigma active Q* move ratio {med5:.3f} < 0.68!"
        )
    print("  [AUDIT PASSED 100% — READY FOR PACK & UPLOAD!]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir", default=str(ROOT / "data/02_processed/basin_215m_kd_v9_grand")
    )
    ap.add_argument("--n-part-d", type=int, default=50000)
    ap.add_argument("--beta", type=float, default=24.0)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--teachers", nargs="+", default=GRAND_TEACHERS)
    ap.add_argument("--fuse-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    if not args.fuse_only:
        build_shards(out_dir, n_part_d=args.n_part_d)
        for tn in args.teachers:
            run_grand_teacher(out_dir, tn, device)
    fuse_and_audit(out_dir, args.teachers, beta=args.beta, margin=args.margin)


if __name__ == "__main__":
    main()
