"""Fast packer reading Basin's ALREADY-PACKED processed binary shards (windows.pt) directly
into a single ~1.5 GB float32 binary (~100,000 diverse SCM + protocol + cycle + curve tables)
in <60 seconds (zero slow NTFS subfolder lookups!)."""

import argparse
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
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tables", type=int, default=80000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    proc = Path(args.processed_dir)
    idx = torch.load(proc / "windows.pt", map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
    shards = idx["shards"]
    print(
        f"Found {len(shards)} shards, total records={idx.get('record_count', '?')}",
        flush=True,
    )

    # Peek at first shard structure
    s0 = torch.load(proc / shards[0]["path"], map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
    r0 = s0["records"][0]
    print(
        "First record keys:",
        list(r0.keys()),
        "batch keys:",
        list(r0["batch"].keys()),
        flush=True,
    )
    print(
        "context shape:",
        r0["batch"]["context"].shape,
        "past_cov:",
        None
        if r0["batch"].get("past_covariates") is None
        else r0["batch"]["past_covariates"].shape,
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    # Sample evenly across shards so we get all kinds (main SCM, curves, level shifts, cycles, process_protocol!)
    shard_order = rng.permutation(len(shards))
    per_shard = max(50, int(np.ceil(args.max_tables / min(len(shards), 80))))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "scm_pool.f32"

    offsets, n_vars, n_rows, sources = [], [], [], []
    seen_sources = set()
    cursor = 0
    t0 = time.time()

    with open(bin_path, "wb") as f:
        for si in shard_order:
            if len(offsets) >= args.max_tables:
                break
            sp = proc / shards[int(si)]["path"]
            data = torch.load(sp, map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
            recs = data["records"]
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
                seen_sources.add(src)
                b = rec["batch"]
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
                # Classify kind for balanced sampling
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
            if len(offsets) % 10000 < per_shard:
                dt = time.time() - t0
                print(
                    f"  packed {len(offsets):,}/{args.max_tables:,} | {cursor * 4 / 1e9:.3f} GB | {dt:.1f}s",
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
    meta.to_parquet(out_dir / "scm_pool_meta.parquet", index=False)
    print(
        f"DONE! Packed {len(meta):,} SCM tables ({cursor * 4 / 1e9:.3f} GB) in {time.time() - t0:.1f}s"
    )
    print(meta["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
