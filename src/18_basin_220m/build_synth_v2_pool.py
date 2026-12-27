"""Build the 56-Descriptor Reverse-kNN Top-5% Matched Synthetic Corpus (`data/02_processed/basin_215m_synth_v2/`).

2-Pass Zero-Waste Pipeline (runs locally across 12 CPU cores in ~3-5 minutes, $0.00!):
  Pass 1: Generates `n_candidates` (default 200,000) full `L=2,160` candidate target trajectories
          across all 10 physics families of `synth_ops_v2.py` with deterministic `(seed, fam_idx)` keys,
          computes the exact 56 operational descriptors on a representative `512`-step window of each,
          and applies **Coverage-Maximizing Reverse-kNN Top-5% Filtering** against every reference
          point in Group B(7) AND Group A(8) — guaranteeing 100% sub-mode diversity across ALL 15 regimes
          while discarding the off-manifold 95%!
  Pass 2: Replays ONLY the kept Top-5% winning `(seed, fam_idx)` keys at full `L=2,160` with `V in {2..6}`
          physically coupled covariates (exact same target draw via `seed`!) and packs them into
          `synth_v2_pool.f32` + `synth_v2_meta.parquet` on E: (~700 MB, compatible with `FastRealPool`!).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src/13_dataset_similarity", "src/18_basin_220m"):
    sys.path.insert(0, str(ROOT / sub))

from series_features import FEATURES, describe  # noqa: E402
from synth_ops_v2 import ALL_V2_GENS, sample_v2_family  # noqa: E402

SIGNED_LOG = ("kurtosis", "diff_kurtosis", "skewness", "diff_skewness", "lumpiness")
FULL_LEN = 2160
# Out-of-sample validated 8-descriptor transfer weights (rho=0.30 vs 0.06 equal-weight)
LEARNED8_WEIGHTS = {
    "acf_64": 0.38,
    "curvature": 0.26,
    "floor_rest_share": 0.18,
    "skewness": 0.08,
    "level_shift": 0.06,
    "diff2_acf_1": 0.01667,
    "quantum_fit": 0.01667,
    "ceiling_rest_share": 0.01667,
}


def _pass1_worker(args):
    worker_id, n_cand, base_seed = args
    n_fams = len(ALL_V2_GENS)
    seeds = np.empty(n_cand, dtype=np.int64)
    fams = np.empty(n_cand, dtype=np.int16)
    vecs = np.empty((n_cand, len(FEATURES)), dtype=np.float32)
    keep = 0
    for i in range(n_cand):
        sd = base_seed + worker_id * 1_000_000 + i
        fi = i % n_fams
        rng = np.random.default_rng(sd)
        # Generate full 2,160-step curve (n_cov=0 fast path) and describe a representative 512-step segment
        arr = sample_v2_family(rng, fi, FULL_LEN, 0)[0].astype(np.float64)
        # Sample segment offset deterministically from sd so all regimes (start/mid/end) are covered
        s0 = int((sd * 2654435761) % (FULL_LEN - 512))
        d = describe(arr[s0 : s0 + 512])
        if d is None:
            continue
        v = np.array([d[f] for f in FEATURES], dtype=np.float64)
        if not np.isfinite(v).all():
            continue
        seeds[keep] = sd
        fams[keep] = fi
        vecs[keep] = v.astype(np.float32)
        keep += 1
    return seeds[:keep], fams[:keep], vecs[:keep]


def _pass2_worker(args):
    chunk_items = args  # list of (seed, fam_idx, group_tag, matched_src, n_cov)
    out = []
    for sd, fi, grp, msrc, n_cov in chunk_items:
        rng = np.random.default_rng(int(sd))
        tbl = sample_v2_family(rng, int(fi), FULL_LEN, int(n_cov))  # (V, 2160) float32
        out.append((tbl, int(fi), grp, msrc))
    return out


def reverse_knn_top_frac(
    Z_cand: np.ndarray, Z_ref: np.ndarray, src_ref: np.ndarray, target_count: int
) -> tuple[np.ndarray, dict[int, str]]:
    """Coverage-maximizing reverse-kNN selection: every reference point claims its nearest candidates!"""
    srcs = sorted(set(src_ref))
    k_per_ref = max(4, int(np.ceil(target_count / max(1, len(Z_ref)) * 1.45)))
    nn = NearestNeighbors(n_neighbors=k_per_ref, n_jobs=-1).fit(Z_cand)
    dists, nbrs = nn.kneighbors(Z_ref)

    # Interleave rank-by-rank (rank 0 for every ref point first, then rank 1, ...) so EVERY source & sub-mode gets equal priority!
    chosen: dict[int, str] = {}
    order_refs = np.arange(len(Z_ref))
    for r in range(k_per_ref):
        # Balance across sources at each rank
        for ds in srcs:
            ds_refs = order_refs[src_ref == ds]
            for ri in ds_refs:
                ci = int(nbrs[ri, r])
                if ci not in chosen:
                    chosen[ci] = str(ds)
                    if len(chosen) >= target_count:
                        return np.array(sorted(chosen.keys()), dtype=np.int64), chosen
    return np.array(sorted(chosen.keys()), dtype=np.int64), chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-candidates", type=int, default=200000)
    ap.add_argument(
        "--keep-b", type=int, default=10000, help="Top ~5% Group B matched tables"
    )
    ap.add_argument(
        "--keep-a", type=int, default=8000, help="Top ~4% Group A matched tables"
    )
    ap.add_argument(
        "--out-dir", default=str(ROOT / "data/02_processed/basin_215m_synth_v2")
    )
    ap.add_argument("--weighting", default="equal", choices=["equal", "learned8"])
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 12))
    ap.add_argument("--seed", type=int, default=90000)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = np.load(
        ROOT / "results/basin_220m/descriptor_v5/val5_manifold_ref.npz",
        allow_pickle=True,
    )
    lo, hi, mu, sd, fw = ref["lo"], ref["hi"], ref["mu"], ref["sd"], ref["fw"]
    Z_B, src_B = ref["Z_bal_B"], ref["src_B"]
    Z_A, src_A = ref["Z_bal_A"], ref["src_A"]
    ref_med = 1.347

    # Pass 1: Generate & describe candidates across all cores
    per_w = args.n_candidates // args.workers
    print(
        f"[PASS 1] Generating & describing {per_w * args.workers:,} full L={FULL_LEN} candidates across {args.workers} workers...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(
            ex.map(_pass1_worker, [(w, per_w, args.seed) for w in range(args.workers)])
        )

    all_seeds = np.concatenate([r[0] for r in res])
    all_fams = np.concatenate([r[1] for r in res])
    X = np.vstack([r[2] for r in res]).astype(np.float64)
    print(
        f"[PASS 1 DONE] {len(X):,} valid candidates described in {time.time() - t0:.1f}s",
        flush=True,
    )

    X_t = X.copy()
    for name in SIGNED_LOG:
        c = FEATURES.index(name)
        X_t[:, c] = np.sign(X_t[:, c]) * np.log1p(np.abs(X_t[:, c]))
    Z_raw = (np.clip(X_t, lo, hi) - mu) / sd
    Z_bal = (Z_raw * fw).astype(np.float32)

    # Choose distance geometry: equal family-balanced 56-D OR out-of-sample validated 8-learned-weight space
    if args.weighting == "learned8":
        w_l8 = np.array(
            [np.sqrt(LEARNED8_WEIGHTS.get(f, 0.0)) for f in FEATURES], dtype=np.float64
        )
        idx8 = np.flatnonzero(w_l8 > 0.0)
        Z_sel_cand = (Z_raw[:, idx8] * w_l8[idx8]).astype(np.float32)
        Z_sel_B = ((Z_B / fw)[:, idx8] * w_l8[idx8]).astype(np.float32)
        Z_sel_A = ((Z_A / fw)[:, idx8] * w_l8[idx8]).astype(np.float32)
        print(
            f"[WEIGHTING] Using 8-learned-descriptor geometry ({[FEATURES[i] for i in idx8]})",
            flush=True,
        )
    else:
        Z_sel_cand, Z_sel_B, Z_sel_A = Z_bal, Z_B, Z_A

    # Reverse-kNN selection for Group B and Group A
    t_sel = time.time()
    idx_B, map_B = reverse_knn_top_frac(
        Z_sel_cand, Z_sel_B, src_B, target_count=args.keep_b
    )
    idx_A, map_A = reverse_knn_top_frac(
        Z_sel_cand, Z_sel_A, src_A, target_count=args.keep_a
    )
    print(
        f"[FILTER:{args.weighting}] Reverse-kNN selected {len(idx_B):,} Group-B ({len(idx_B) / len(X) * 100:.2f}%) + {len(idx_A):,} Group-A ({len(idx_A) / len(X) * 100:.2f}%) in {time.time() - t_sel:.1f}s",
        flush=True,
    )

    # Audit final 5-NN coverage of EVERY val_add_v5 source against the kept Top-5% filtered pool!
    nn_t5_B = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(Z_bal[idx_B])
    nn_t5_A = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(Z_bal[idx_A])
    old_syn = {
        "alfa": 1.25,
        "cmu_m100": 1.11,
        "cmu_vtol": 1.01,
        "gan_dpt_s50": 1.00,
        "kios_m300": 1.31,
        "kios_m300_vo": 1.35,
        "surge_transistors": 1.80,
        "icnc_milling": 0.92,
        "machine_tool_heating": 1.43,
        "orc_turbogenerator": 1.21,
        "redox_flow": 1.47,
        "screw_driving": 1.38,
        "steel_fatigue_dfos": 1.69,
        "supercap_discharge": 1.30,
        "xjtu_sy_bearing": 0.86,
    }
    cov_report = {}
    print(
        f"\n{'val5_source':22s} {'grp':3s} {'old_syn':>8s} {'top5_v2':>9s} {'delta':>8s} {'n_matched':>10s}"
    )
    for g, Zm, sm, nn_t5, mp in [
        ("B", Z_B, src_B, nn_t5_B, map_B),
        ("A", Z_A, src_A, nn_t5_A, map_A),
    ]:
        vc = pd.Series(list(mp.values())).value_counts()
        for ds in sorted(set(sm)):
            mk = sm == ds
            dt5 = float(np.median(nn_t5.kneighbors(Zm[mk])[0].mean(axis=1))) / ref_med
            cov_report[ds] = {
                "group": g,
                "old_syn": old_syn[ds],
                "top5_v2": dt5,
                "n_matched": int(vc.get(ds, 0)),
            }
            print(
                f"{ds:22s} {g:3s} {old_syn[ds]:8.2f} {dt5:9.2f} {dt5 - old_syn[ds]:+8.2f} {int(vc.get(ds, 0)):10d}"
            )

    Z_B_raw, Z_A_raw = Z_B / fw, Z_A / fw
    for lbl, Z_tgt, idx_sel in [
        ("Top-5% B vs Group B(7)", Z_B_raw, idx_B),
        ("Top-5% A vs Group A(8)", Z_A_raw, idx_A),
    ]:
        diff = Z_tgt.mean(axis=0) - Z_raw[idx_sel].mean(axis=0)
        order = np.argsort(-np.abs(diff))[:8]
        print(
            f"[RESIDUAL {lbl}]: "
            + ", ".join(f"{FEATURES[i]}={diff[i]:+.2f}" for i in order)
        )

    fam_names = [f[0] for f in ALL_V2_GENS]
    print(
        "Top-5% B family mix:",
        pd.Series([fam_names[f] for f in all_fams[idx_B]]).value_counts().to_dict(),
    )
    print(
        "Top-5% A family mix:",
        pd.Series([fam_names[f] for f in all_fams[idx_A]]).value_counts().to_dict(),
    )

    # Pass 2: Materialize ONLY the kept winning seeds at full L=2,160 with V in {2..6} coupled covariates!
    t2 = time.time()
    rng_cov = np.random.default_rng(args.seed + 777)
    work_items = []
    seen_sd = set()
    for grp_tag, idxs, mp in [("B", idx_B, map_B), ("A", idx_A, map_A)]:
        for ci in idxs:
            sd = int(all_seeds[ci])
            if sd in seen_sd:
                continue
            seen_sd.add(sd)
            n_cov = int(
                rng_cov.choice([1, 2, 3, 4, 5], p=[0.18, 0.22, 0.25, 0.20, 0.15])
            )
            work_items.append((sd, int(all_fams[ci]), grp_tag, mp[int(ci)], n_cov))

    print(
        f"\n[PASS 2] Materializing {len(work_items):,} deduplicated multivariate L={FULL_LEN} tables...",
        flush=True,
    )
    chunks = [work_items[i :: args.workers] for i in range(args.workers)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        mat_chunks = list(ex.map(_pass2_worker, chunks))

    bin_path = out_dir / "synth_v2_pool.f32"
    meta_rows = []
    offset = 0
    with open(bin_path, "wb") as fbin:
        for ch in mat_chunks:
            for tbl, fi, grp, msrc in ch:
                tbl = np.ascontiguousarray(tbl, dtype=np.float32)
                nv, nr = tbl.shape
                fbin.write(tbl.tobytes())
                meta_rows.append(
                    {
                        "offset": offset,
                        "n_vars": nv,
                        "n_rows": nr,
                        "source": f"syn_{grp}_{msrc}",
                        "family": fam_names[fi],
                        "group": grp,
                        "matched_regime": msrc,
                        "is_battery": False,
                        "nasa_distance": 2.0,
                        "tier_weight": 1.0,
                    }
                )
                offset += nv * nr

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_parquet(out_dir / "synth_v2_meta.parquet", index=False)
    (out_dir / "coverage_report.json").write_text(
        json.dumps(cov_report, indent=2), encoding="utf-8"
    )
    print(
        f"[DONE] Saved {len(meta_df):,} multivariate tables ({bin_path.stat().st_size / 1e9:.3f} GB) -> {out_dir} "
        f"in {time.time() - t0:.1f}s total (Pass 2: {time.time() - t2:.1f}s)!",
        flush=True,
    )


if __name__ == "__main__":
    main()
