"""Run the ORIGINAL research code (src/18_basin_220m + src/15_basin_tiny/infer_v9) on the parity requests and store its forecasts.

These stored forecasts are what every version of basin_tiny_v2_pytorch.py must reproduce bit for bit. One file per device
(float32 both on the GPU and on the CPU), written to results/basin_tiny_v2_kernels/oracle_<device>.npz. The oracle is run
twice and the two runs are compared: a bit-for-bit check is only meaningful if the original is itself deterministic.

    python make_oracle.py --device cuda      (WSL)
    python make_oracle.py --device cpu --threads 6
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import requests_set  # noqa: E402
import research  # noqa: E402

BATCH = 3  # requests per batched call in the batched parity check


def oracle_batches(model, device, reqs):
    """Batched calls of the original (no guard): requests with the same length and covariate count, BATCH at a time."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (_, ctx, cov) in enumerate(reqs):
        k = 0 if cov is None else cov.shape[0]
        groups.setdefault((len(ctx), k), []).append(i)
    out = {}
    for (n, k), idx in sorted(groups.items()):
        for s in range(0, len(idx), BATCH):
            part = idx[s : s + BATCH]
            if len(part) < 2:
                continue
            y = np.stack([reqs[i][1] for i in part])[:, None, :]
            c = np.stack([reqs[i][2] for i in part]) if k else None
            out[tuple(part)] = research.predict_batch(model, y, c, device)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--threads", type=int, default=0, help="CPU threads (0 = leave the default)"
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            0.6
        )  # 7.3 GB bound: going over is an error, never a spill into shared memory
    model = research.load_model(research.CKPT, device)
    reqs = requests_set.load("parity")
    print(f"{len(reqs)} parity requests on {device}", flush=True)
    runs = []
    for rep in range(2):
        t0 = time.time()
        qs, failed = [], []
        for name, ctx, cov in reqs:
            try:
                qs.append(research.forecast_one(model, device, ctx, cov))
            except (
                Exception
            ) as exc:  # a request the original cannot run is not part of the set
                failed.append((name, f"{type(exc).__name__}: {exc}"))
                qs.append(np.full((9, 112), np.nan, np.float32))
        runs.append(np.stack(qs))
        print(f"  run {rep}: {time.time() - t0:.1f}s, {len(failed)} failed", flush=True)
    same = np.array_equal(
        np.nan_to_num(runs[0], nan=-12345.0).view(np.uint32),
        np.nan_to_num(runs[1], nan=-12345.0).view(np.uint32),
    )
    print("original is deterministic (two runs bit-identical):", same, flush=True)
    for name, msg in failed:
        print("  FAILED in the original:", name, msg)
    batches = oracle_batches(model, device, reqs)
    print(f"{len(batches)} batched calls stored", flush=True)
    out = requests_set.CACHE / f"oracle_{device.type}.npz"
    keys = np.array([",".join(map(str, k)) for k in batches])
    np.savez(
        out,
        q=runs[0],
        deterministic=np.array(same),
        failed=np.array([f[0] for f in failed]),
        batch_keys=keys,
        batch_q=np.concatenate(list(batches.values()), axis=0)
        if batches
        else np.zeros((0, 9, 112), np.float32),
        batch_sizes=np.array([len(k) for k in batches], dtype=np.int64),
        torch_version=np.array(torch.__version__),
    )
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
