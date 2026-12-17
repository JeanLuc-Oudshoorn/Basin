"""Pack a balanced, diverse 60,000-table sample of Basin's existing SCM synthetic corpus
(2026-12-09 + 2026-12-12 process_protocol) into a single compact float32 binary (~0.6 GB)
for zero-I/O in-RAM streaming alongside real operational tables and coupled-physics synthetic data.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("E:/PyCharm/PyCharm Community Edition 2022.2.3/Projects/Basin")


def classify_kind(source_key: str) -> str:
    s = source_key.lower()
    for k in (
        "process_protocol",
        "process_curve",
        "level_shift",
        "fast_cycle",
        "long_cycle",
        "basic_cycle",
        "basic_",
    ):
        if k in s:
            return k
    if any(k in s for k in ("sign_inverted", "coarse", "aggregate")):
        return "copy"
    return "main_scm"


def read_one(args):
    idx, path = args
    df = pd.read_parquet(path)
    cols = ["outcome"] + [c for c in df.columns if c.startswith("covariate_")][:5]
    arr = df[cols].to_numpy(dtype=np.float32)  # (T, V)
    return idx, arr.T.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest", default=str(ROOT / "data/02_processed/two_corpora/manifest.json")
    )
    ap.add_argument(
        "--fallback-manifest",
        default=str(ROOT / "data/02_processed/221m_model_round3/manifest.json"),
    )
    ap.add_argument("--out", default=str(ROOT / "data/02_processed/neon_scm"))
    ap.add_argument("--total", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    mpath = Path(args.manifest)
    if not mpath.exists():
        mpath = Path(args.fallback_manifest)
    print(f"Reading manifest: {mpath}", flush=True)
    tables = json.loads(mpath.read_text(encoding="utf-8"))["tables"]

    by_kind = {}
    for entry in tables:
        k = classify_kind(entry.get("source_key", entry.get("source", "")))
        if k == "copy":
            continue  # we do online sign-flip / time-warp augmentation instead of static copies
        by_kind.setdefault(k, []).append(entry)

    # Balanced operational quotas (heavy on cycles, protocols, curves, level shifts + main SCM!)
    quotas = {
        "main_scm": int(args.total * 0.45),
        "process_protocol": int(args.total * 0.14),
        "process_curve": int(args.total * 0.12),
        "level_shift": int(args.total * 0.10),
        "long_cycle": int(args.total * 0.08),
        "basic_cycle": int(args.total * 0.06),
        "fast_cycle": int(args.total * 0.05),
    }
    rng = np.random.default_rng(args.seed)
    chosen = []
    for k, q in quotas.items():
        pool = by_kind.get(k, [])
        if not pool:
            continue
        take = min(q, len(pool))
        idx = rng.choice(len(pool), size=take, replace=False)
        for i in idx:
            chosen.append((k, pool[int(i)]))
        print(f"  kind={k:18s}: {take:,} / {len(pool):,}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "scm_pool.f32"
    offsets = np.zeros(len(chosen), dtype=np.int64)
    n_vars = np.zeros(len(chosen), dtype=np.int32)
    n_rows = np.zeros(len(chosen), dtype=np.int32)
    kinds = [k for k, _ in chosen]
    paths = [(i, ROOT / e["source"]) for i, (_, e) in enumerate(chosen)]

    t0 = time.time()
    cursor = 0
    chunk = 2000
    with open(bin_path, "wb") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for start in range(0, len(paths), chunk):
            results = list(ex.map(read_one, paths[start : start + chunk]))
            for idx, arr in results:
                v, t = arr.shape
                offsets[idx] = cursor
                n_vars[idx] = v
                n_rows[idx] = t
                f.write(arr.tobytes())
                cursor += v * t
            done = min(start + chunk, len(paths))
            if done % 10000 == 0 or done == len(paths):
                dt = time.time() - t0
                print(
                    f"  packed {done:,}/{len(paths):,} | {cursor * 4 / 1e9:.3f} GB | {dt:.1f}s ({done / dt:.0f} tbl/s)",
                    flush=True,
                )

    meta = pd.DataFrame(
        {
            "source": kinds,
            "offset": offsets,
            "n_vars": n_vars,
            "n_rows": n_rows,
            "in_set": False,
        }
    )
    meta.to_parquet(out_dir / "scm_pool_meta.parquet", index=False)
    print(
        f"DONE! Wrote {bin_path} ({cursor * 4 / 1e9:.3f} GB) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
