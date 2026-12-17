"""Pack all 5,995 real_add_v2 tables (25 industrial prognostics sources) into a fast float32 binary pool,
annotated with their exact 56-descriptor NASA-likeness distance & nearest NASA dataset."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def read_one(args):
    idx, path = args
    df = pd.read_parquet(path)
    cols = ["outcome"] + [c for c in df.columns if c.startswith("covariate_")]
    arr = df[cols].to_numpy(dtype=np.float32)  # (T, V)
    return idx, arr.T.copy()  # (V, T)


def main():
    coll = ROOT / "data/01_real_tables/real_add_v2"
    out_dir = ROOT / "data/02_processed/real_add_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    tbls = pd.read_parquet(coll / "tables.parquet")
    lik_path = ROOT / "results/basin_next/real_add_v2_likeness.parquet"
    if lik_path.exists():
        lik = pd.read_parquet(lik_path)[
            ["table", "nasa_distance", "nearest_dataset", "is_nasa_like", "beyond_nasa"]
        ]
        tbls = tbls.merge(lik, on="table", how="left")

    print(
        f"Packing {len(tbls):,} real_add_v2 tables across {tbls['source'].nunique()} sources...",
        flush=True,
    )
    paths = [
        (i, coll / "tables" / name / "data.parquet")
        for i, name in enumerate(tbls["table"])
    ]

    t0 = time.time()
    bin_path = out_dir / "real_pool.f32"
    offsets = np.zeros(len(tbls), dtype=np.int64)
    n_vars = np.zeros(len(tbls), dtype=np.int32)
    n_rows = np.zeros(len(tbls), dtype=np.int32)
    cursor = 0

    chunk = 1000
    with open(bin_path, "wb") as f, ThreadPoolExecutor(max_workers=6) as ex:
        for start in range(0, len(paths), chunk):
            part = paths[start : start + chunk]
            for idx, arr in ex.map(read_one, part):
                v, t = arr.shape
                offsets[idx] = cursor
                n_vars[idx] = v
                n_rows[idx] = t
                f.write(arr.tobytes())
                cursor += v * t
            done = min(start + chunk, len(paths))
            print(
                f"  {done:,}/{len(paths):,} | {cursor * 4 / 1e6:.1f} MB | {time.time() - t0:.1f}s",
                flush=True,
            )

    meta = tbls.copy()
    meta["offset"] = offsets
    meta["n_vars"] = n_vars
    meta["n_rows"] = n_rows
    meta["in_set"] = False
    meta.to_parquet(out_dir / "real_pool_meta.parquet", index=False)
    print(
        f"DONE! Wrote {bin_path} ({cursor * 4 / 1e6:.1f} MB) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
