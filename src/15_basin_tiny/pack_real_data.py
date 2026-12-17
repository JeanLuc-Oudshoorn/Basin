"""Pack all 70,631 real operational tables from data/01_real_tables into one compact
memory-mappable float32 binary + index for ultra-fast (<1s load, <1ms batch) training.

Uses bounded CPU workers (default 4) so it doesn't starve background jobs.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("E:/PyCharm/PyCharm Community Edition 2022.2.3/Projects/Basin")


def read_one(args):
    idx, path = args
    df = pd.read_parquet(path)
    cols = ["outcome"] + [c for c in df.columns if c.startswith("covariate_")]
    arr = df[cols].to_numpy(dtype=np.float32)  # (T, V)
    return idx, arr.T.copy()  # (V, T) contiguous


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/02_processed/neon_real"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(
        ROOT
        / "results/model/dataset_similarity/development_v4/tables_by_nearness.parquet"
    )
    print(
        f"Packing {len(pool):,} real tables across {pool['source'].nunique()} sources...",
        flush=True,
    )

    paths = [
        (i, ROOT / col / "tables" / tbl / "data.parquet")
        for i, (col, tbl) in enumerate(zip(pool["collection"], pool["table"]))
    ]
    t0 = time.time()
    bin_path = out_dir / "real_pool.f32"
    offsets = np.zeros(len(pool), dtype=np.int64)
    n_vars = np.zeros(len(pool), dtype=np.int32)
    n_rows = np.zeros(len(pool), dtype=np.int32)
    cursor = 0

    chunk = 2000
    with open(bin_path, "wb") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for start in range(0, len(paths), chunk):
            part = paths[start : start + chunk]
            results = list(ex.map(read_one, part))
            for idx, arr in results:
                v, t = arr.shape
                offsets[idx] = cursor
                n_vars[idx] = v
                n_rows[idx] = t
                f.write(arr.tobytes())
                cursor += v * t
            done = min(start + chunk, len(paths))
            if done % 10000 == 0 or done == len(paths):
                gb = cursor * 4 / 1e9
                dt = time.time() - t0
                print(
                    f"  {done:,}/{len(paths):,} tables | {gb:.3f} GB | {dt:.1f}s ({done / dt:.0f} tbl/s)",
                    flush=True,
                )

    meta = pool[
        [
            "collection",
            "table",
            "source",
            "length",
            "covariates",
            "in_set",
            "nasa_dataset",
        ]
    ].copy()
    meta["offset"] = offsets
    meta["n_vars"] = n_vars
    meta["n_rows"] = n_rows
    meta.to_parquet(out_dir / "real_pool_meta.parquet", index=False)
    print(
        f"DONE! Wrote {bin_path} ({cursor * 4 / 1e9:.3f} GB) and real_pool_meta.parquet in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
