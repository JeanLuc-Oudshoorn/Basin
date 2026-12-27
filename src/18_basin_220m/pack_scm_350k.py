"""Fast, balanced packer building a 350,000-table Basin SCM pool from existing `two_corpora` shards.

Reads directly from `E:/.../data/02_processed/two_corpora` (7.80M pre-generated records across 816 shards)
and writes ONLY to `--out-dir` on E: (`data/02_processed/basin_215m_scm350k`) — never C:!
Samples evenly across 160 random shards (~2,190 unique tables/shard) so all SCM families
(main_scm, process_protocol, process_curve, level_shift, long_cycle, basic_cycle, fast_cycle)
are richly represented while keeping HDD read time to ~4-6 minutes.
"""

from __future__ import annotations

import argparse
import gc
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--processed-dir", default=str(ROOT / "data/02_processed/two_corpora")
    )
    ap.add_argument(
        "--out-dir", default=str(ROOT / "data/02_processed/basin_215m_scm350k")
    )
    ap.add_argument("--tar-out", default="")
    ap.add_argument("--max-tables", type=int, default=350000)
    ap.add_argument("--n-shards", type=int, default=65)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    proc = Path(args.processed_dir)
    idx = torch.load(proc / "windows.pt", map_location="cpu", weights_only=False)  # nosec B614
    shards = idx["shards"]
    print(
        f"Found {len(shards)} shards, total records={idx.get('record_count', '?'):,}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    shard_order = rng.permutation(len(shards))
    per_shard = max(
        100, int(np.ceil(args.max_tables / min(len(shards), args.n_shards)))
    )
    print(
        f"Target: {args.max_tables:,} tables (~{per_shard:,}/shard across ~{min(len(shards), args.n_shards)} shards)",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "scm_pool.f32"
    meta_path = out_dir / "scm_pool_meta.parquet"

    offsets, n_vars, n_rows, sources = [], [], [], []
    seen_sources: set[str] = set()
    cursor = 0
    t0 = time.time()
    shards_read = 0

    with open(bin_path, "wb") as f:
        for si in shard_order:
            if len(offsets) >= args.max_tables:
                break
            sp = proc / shards[int(si)]["path"]
            data = torch.load(sp, map_location="cpu", weights_only=False)  # nosec B614
            recs = data["records"]
            shards_read += 1
            pick = rng.permutation(len(recs))
            taken = 0
            for ri in pick:
                rec = recs[int(ri)]
                if rec.get("split") != "train":
                    continue
                src = rec.get("source", "")
                if any(w in src for w in ("sign_inverted", "coarse", "aggregate")):
                    continue
                if src in seen_sources:
                    continue
                b = rec.get("batch")
                if b is None or "context" not in b:
                    continue
                seen_sources.add(src)
                ctx = b["context"][0].float().numpy()  # (1, T)
                pcov = b.get("past_covariates")
                if pcov is not None:
                    cov = pcov[0, :5].float().numpy()  # (K, T)
                    arr = np.concatenate([ctx, cov], axis=0)
                else:
                    arr = ctx
                v, t = arr.shape
                if t < 176:
                    continue
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
                offsets.append(cursor)
                n_vars.append(v)
                n_rows.append(t)
                kind = "main_scm"
                for k in (
                    "process_protocol",
                    "process_curve",
                    "level_shift",
                    "long_cycle",
                    "basic_cycle",
                    "fast_cycle",
                ):
                    if k in src:
                        kind = k
                        break
                sources.append(kind)
                cursor += v * t
                taken += 1
                if taken >= per_shard or len(offsets) >= args.max_tables:
                    break
            del data, recs
            gc.collect()
            if shards_read % 5 == 0 or len(offsets) >= args.max_tables:
                print(
                    f"  shard {shards_read:3d} | packed {len(offsets):7,}/{args.max_tables:,} "
                    f"| {cursor * 4 / 1e9:.3f} GB | {time.time() - t0:.1f}s",
                    flush=True,
                )

    meta = pd.DataFrame(
        {
            "source": sources,
            "offset": np.array(offsets, dtype=np.int64),
            "n_vars": np.array(n_vars, dtype=np.int32),
            "n_rows": np.array(n_rows, dtype=np.int32),
            "in_set": False,
        }
    )
    meta.to_parquet(meta_path, index=False)
    raw_gb = cursor * 4 / 1e9
    print(
        f"\nDONE packing {len(meta):,} SCM tables ({raw_gb:.3f} GB) in {time.time() - t0:.1f}s",
        flush=True,
    )
    print(meta["source"].value_counts().to_string(), flush=True)

    if args.tar_out:
        tar_path = Path(args.tar_out)
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        t1 = time.time()
        print(f"\nCompressing -> {tar_path} (gzip level=1)...", flush=True)
        with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
            tf.add(bin_path, arcname="neon_scm_350k/scm_pool.f32")
            tf.add(meta_path, arcname="neon_scm_350k/scm_pool_meta.parquet")
        print(
            f"Compressed {tar_path.stat().st_size / 1e9:.3f} GB in {time.time() - t1:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
