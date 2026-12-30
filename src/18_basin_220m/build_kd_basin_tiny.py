"""Build the 7-Teacher Anti-Damped KD Corpus for Basin-Tiny (29.83M).

Scores all 180,174 strictly clean training windows across the 12 static (L, V)
buckets with Basin-215M (`best_head.pt`, native single-pass) and fuses it with
the six specialist external/internal teachers (`chronos3_base`, `timestral_209m`,
`chronos3_small`, `timeh2o_v1`, `tsfm1_224m`, and the earlier `basin_tiny`
teacher cache) using low-RAM chunked sharp margin-masked CDF-mixture fusion
(`beta = 24.0, margin = 0.15`) and a strict anti-damping audit.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("src/18_basin_220m", "src/15_basin_tiny", "src/14_nasa_benchmark"):
    sys.path.insert(0, str(ROOT / _sub))

from build_kd_v9_grand import HORIZON, Q_LEVELS, _fuse_cdf_mixture  # noqa: E402
from eval_220m_full import load_basin_215m  # noqa: E402
from eval_utils_220m import guarded_all  # noqa: E402
from infer_v9 import predict_v9_batch  # noqa: E402

OTHER_TEACHERS = [
    "chronos3_base",
    "timestral_209m",
    "chronos3_small",
    "timeh2o_v1",
    "tsfm1_224m",
    "basin_tiny",
]
ALL_TEACHERS = ["basin_215m_v9"] + OTHER_TEACHERS


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build 7-teacher KD corpus for Basin-Tiny led by Basin-215M."
    )
    ap.add_argument(
        "--src-kd-dir",
        type=Path,
        default=ROOT / "data/02_processed/basin_215m_kd_v9_grand",
        help="Source KD directory containing windows_manifest.json, *_data.npz, and peer teacher_* caches",
    )
    ap.add_argument(
        "--out-kd-dir",
        type=Path,
        required=True,
        help="Destination directory for the fused 7-teacher Basin-Tiny KD shards",
    )
    ap.add_argument(
        "--teacher-ckpt",
        type=Path,
        default=ROOT / "results/basin_220m/basin_215m_v9_grand/best_head.pt",
        help="Path to the Basin-215M teacher checkpoint",
    )
    ap.add_argument("--chunk-size", type=int, default=4096)
    ap.add_argument("--beta", type=float, default=24.0)
    ap.add_argument("--margin", type=float, default=0.15)
    args = ap.parse_args()

    src_kd: Path = args.src_kd_dir
    out_kd: Path = args.out_kd_dir
    out_kd.mkdir(parents=True, exist_ok=True)

    man_src = src_kd / "windows_manifest.json"
    man = json.loads(man_src.read_text(encoding="utf-8"))
    (out_kd / "windows_manifest.json").write_text(
        man_src.read_text(encoding="utf-8"), encoding="utf-8"
    )

    for sh in man["shards"]:
        fn = f"{sh['name']}_data.npz"
        dst = out_kd / fn
        if not dst.exists():
            try:
                os.symlink(src_kd / fn, dst)
            except OSError:
                shutil.copy2(src_kd / fn, dst)

    t_dir = out_kd / "teacher_basin_215m_v9"
    t_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    need = [sh for sh in man["shards"] if not (t_dir / f"{sh['name']}.npy").exists()]
    if need:
        print(
            f"=== Pass 1: Scoring {len(need)} shards with Basin-215M ({args.teacher_ckpt}) ===",
            flush=True,
        )
        model, _ = load_basin_215m(args.teacher_ckpt, device)
        t_all = time.time()
        for sh in need:
            sh_name, length, n_vars, n_rows = (
                sh["name"],
                int(sh["L"]),
                int(sh["V"]),
                int(sh["n"]),
            )
            t0 = time.time()
            dat = np.load(out_kd / f"{sh_name}_data.npz")
            ctx, vmask = dat["ctx"], dat["vmask"]
            bs = (
                64
                if length <= 128
                else (
                    48
                    if length <= 256
                    else (32 if length <= 512 else (16 if length <= 1024 else 8))
                )
            )
            if n_vars == 6:
                bs = max(4, bs // 2)
            preds = np.empty((n_rows, 9, HORIZON), dtype=np.float32)
            for s0 in range(0, n_rows, bs):
                sl = slice(s0, min(n_rows, s0 + bs))
                preds[sl] = predict_v9_batch(
                    model,
                    ctx[sl, :1, :],
                    ctx[sl, 1:, :],
                    device,
                    upsample_max_len=0,
                    upsample_w=0.0,
                    use_base=False,
                    use_bf16=(device.type == "cuda"),
                    var_mask_np=vmask[sl],
                    upsample_one_call=False,
                )
            ctxs_list = [ctx[i, 0] for i in range(n_rows)]
            preds = guarded_all(preds, ctxs_list, reach=10.0, hold=None).astype(
                np.float32
            )
            np.save(t_dir / f"{sh_name}.npy", preds)
            dt = time.time() - t0
            print(
                f"  [basin_215m_v9] {sh_name:14s} (n={n_rows:6d}, bs={bs:2d}) "
                f"in {dt:5.1f}s ({n_rows / max(dt, 1e-3):.1f} win/s)",
                flush=True,
            )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"=== Pass 1 COMPLETE in {(time.time() - t_all) / 60:.1f} min ===",
            flush=True,
        )

    print(
        f"\n=== Pass 2: Fusing 7 Teachers ({ALL_TEACHERS}) + Anti-Damping Audit ===",
        flush=True,
    )
    beta, margin = float(args.beta), float(args.margin)
    k_t = len(ALL_TEACHERS)
    w_tot = np.zeros(k_t, dtype=np.float64)
    wins = np.zeros(k_t, dtype=np.int64)
    e_indiv_sum = np.zeros(k_t, dtype=np.float64)
    n_tot = 0
    g_sum = 0.0
    e_star_list: list[np.ndarray] = []
    nan_q = calm_cnt = calm_gt_exp = calm_q_exp = 0
    r_z5: list[np.ndarray] = []
    r_z10: list[np.ndarray] = []

    for sh in man["shards"]:
        sh_name, n_rows = sh["name"], int(sh["n"])
        dat = np.load(out_kd / f"{sh_name}_data.npz")
        ctx, fut = dat["ctx"], dat["fut"]
        y_true = fut[:, 0, :].astype(np.float64)
        x0 = ctx[:, 0, :].astype(np.float64)
        last_v = np.where(np.isfinite(x0[:, -1]), x0[:, -1], np.nanmean(x0, axis=-1))
        fin_y = np.isfinite(y_true)
        naive_mae = np.where(fin_y, np.abs(y_true - last_v[:, None]), 0.0).sum(
            axis=-1
        ) / np.maximum(fin_y.sum(axis=-1), 1.0)
        scale_ctx = np.nanstd(x0, axis=-1)
        denom = np.maximum(naive_mae, np.maximum(0.05 * scale_ctx, 1e-6))

        q_list = [np.load(t_dir / f"{sh_name}.npy")]
        for tn in OTHER_TEACHERS:
            q_list.append(np.load(src_kd / f"teacher_{tn}" / f"{sh_name}.npy"))

        q_star = np.empty((n_rows, 9, HORIZON), dtype=np.float32)
        g_kd = np.empty(n_rows, dtype=np.float32)
        e_star_sh = np.empty(n_rows, dtype=np.float64)
        mu_c = np.nanmean(x0, axis=-1)
        sd_c = np.maximum(scale_ctx, 1e-12)
        zmax = np.nanmax(np.abs((y_true - mu_c[:, None]) / sd_c[:, None]), axis=-1)
        tm56 = np.where(
            fin_y[:, 56:], np.abs(y_true[:, 56:] - last_v[:, None]), 0.0
        ).sum(axis=-1) / np.maximum(fin_y[:, 56:].sum(axis=-1), 1.0)

        for c0 in range(0, n_rows, args.chunk_size):
            c1 = min(n_rows, c0 + args.chunk_size)
            cn = c1 - c0
            qs = np.stack([arr[c0:c1].astype(np.float64) for arr in q_list], axis=0)
            yt_c = y_true[c0:c1]
            fy_c = fin_y[c0:c1]
            den_c = denom[c0:c1]
            err_k = np.full((k_t, cn), 10.0, dtype=np.float64)
            for k in range(k_t):
                qk = qs[k]
                ok_q = np.isfinite(qk).all(axis=(1, 2))
                med_mae = np.where(fy_c, np.abs(qk[:, 4, :] - yt_c), 0.0).sum(
                    axis=-1
                ) / np.maximum(fy_c.sum(axis=-1), 1.0)
                diff = yt_c[:, None, :] - qk
                pb = 2.0 * np.maximum(
                    Q_LEVELS[None, :, None] * diff,
                    (Q_LEVELS[None, :, None] - 1.0) * diff,
                ).mean(axis=1)
                crps = np.where(fy_c, pb, 0.0).sum(axis=-1) / np.maximum(
                    fy_c.sum(axis=-1), 1.0
                )
                score = (0.60 * med_mae + 0.40 * crps) / den_c
                err_k[k] = np.where(
                    ok_q & np.isfinite(score), np.clip(score, 0.0, 5.0), 10.0
                )

            e_min = err_k.min(axis=0, keepdims=True)
            in_margin = (err_k <= e_min + margin) & (err_k < 5.0)
            logits = -beta * (err_k - e_min)
            exp_l = np.exp(np.clip(logits, -30.0, 0.0)) * in_margin
            w = exp_l / np.maximum(exp_l.sum(axis=0, keepdims=True), 1e-12)

            best_k = err_k.argmin(axis=0)
            q_best = qs[best_k, np.arange(cn)]
            qs_clean = np.where(np.isfinite(qs), qs, q_best[None, :, :, :])
            qs_clean = np.nan_to_num(qs_clean, nan=0.0, posinf=0.0, neginf=0.0)
            q_st_c = _fuse_cdf_mixture(qs_clean, w)

            med_star = np.where(fy_c, np.abs(q_st_c[:, 4, :] - yt_c), 0.0).sum(
                axis=-1
            ) / np.maximum(fy_c.sum(axis=-1), 1.0)
            e_st_c = med_star / den_c
            e_star_sh[c0:c1] = e_st_c
            g_acc = np.clip((1.05 - e_st_c) / 0.25, 0.0, 1.0)
            pm56 = np.mean(np.abs(q_st_c[:, 4, 56:] - last_v[c0:c1, None]), axis=-1)
            mv_rat_c = np.where(
                tm56[c0:c1] > 0.05 * sd_c[c0:c1],
                pm56 / np.maximum(tm56[c0:c1], 1e-12),
                1.0,
            )
            g_mv = np.where(
                zmax[c0:c1] >= 3.0, np.clip((mv_rat_c - 0.35) / 0.35, 0.0, 1.0), 1.0
            )
            g_c = (g_acc * g_mv).astype(np.float32)

            bad = ~np.isfinite(q_st_c).all(axis=(1, 2))
            nan_q += int(bad.sum())
            g_c[bad] = 0.0
            q_st_c = np.nan_to_num(q_st_c, nan=0.0, posinf=0.0, neginf=0.0)
            q_star[c0:c1] = q_st_c.astype(np.float32)
            g_kd[c0:c1] = g_c

            ok = (
                (scale_ctx[c0:c1] > 1e-6)
                & (tm56[c0:c1] > 0.05 * sd_c[c0:c1])
                & (g_c > 0.5)
            )
            if ok.any():
                rc = np.clip(mv_rat_c[ok], 0.0, 5.0)
                zm = zmax[c0:c1][ok]
                r_z5.append(rc[zm >= 5])
                r_z10.append(rc[zm >= 10])

            w_tot += w.sum(axis=1)
            for k in range(k_t):
                wins[k] += int((best_k == k).sum())
                e_indiv_sum[k] += float(np.clip(err_k[k], 0.0, 3.0).sum())

        np.savez(out_kd / f"{sh_name}_kd.npz", q_star=q_star, g_kd=g_kd)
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
        n_tot += n_rows
        g_sum += float(g_kd.sum())
        e_star_list.append(e_star_sh)
        print(
            f"  [FUSED] {sh_name:14s} n={n_rows:6d} mean_g={g_kd.mean():.3f}",
            flush=True,
        )
        del dat, ctx, fut, y_true, x0, q_list, q_star, g_kd
        gc.collect()

    calm_gt_pct = 100.0 * calm_gt_exp / max(calm_cnt, 1)
    calm_q_pct = 100.0 * calm_q_exp / max(calm_cnt, 1)
    med5 = float(np.median(np.concatenate(r_z5))) if r_z5 else 0.0
    med10 = float(np.median(np.concatenate(r_z10))) if r_z10 else 0.0
    rep = {
        "n_tot": n_tot,
        "mean_g_kd": g_sum / max(n_tot, 1),
        "med_e_star": float(np.median(np.concatenate(e_star_list))),
        "nan_q": nan_q,
        "calm32_gt_pct": calm_gt_pct,
        "calm32_q_pct": calm_q_pct,
        "mv_ratio_z5": med5,
        "mv_ratio_z10": med10,
        "teachers": {
            ALL_TEACHERS[k]: {
                "weight_share": float(w_tot[k] / max(w_tot.sum(), 1e-12)),
                "win_share": float(wins[k] / max(n_tot, 1)),
                "mean_err": float(e_indiv_sum[k] / max(n_tot, 1)),
            }
            for k in range(k_t)
        },
    }
    (out_kd / "fusion_report.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8"
    )
    print(
        f"  Total={n_tot:,} | mean_g_kd={rep['mean_g_kd']:.3f} | med_e*={rep['med_e_star']:.4f}",
        flush=True,
    )
    print(
        f"  AUDIT: nan={nan_q} | calm32_GT={calm_gt_pct:.1f}% | calm32_Q*={calm_q_pct:.1f}% "
        f"| >=5sig={med5:.3f} | >=10sig={med10:.3f}",
        flush=True,
    )
    for tn, st in rep["teachers"].items():
        print(
            f"    {tn:16s} | w={st['weight_share']:6.1%} | win={st['win_share']:6.1%} | err={st['mean_err']:.4f}",
            flush=True,
        )
    if nan_q != 0 or calm_q_pct > 28.0 or med5 < 0.68:
        raise RuntimeError(
            f"KD AUDIT FAILED: nan={nan_q}, calm_q={calm_q_pct}, med5={med5}"
        )
    print("BASIN_TINY_KD_AUDIT_PASSED_100PCT", flush=True)


if __name__ == "__main__":
    main()
