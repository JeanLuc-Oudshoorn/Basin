"""Run the ORIGINAL research code (src/15_basin_tiny) on the parity requests and store its forecasts.

These stored forecasts are what every version of basin_tiny_pytorch.py must reproduce bit for bit. One file per
device (the GPU run uses bf16 autocast, the CPU run float32), written to results/basin_tiny_kernels/oracle_<device>.npz.
The oracle is run twice and the two runs are compared: a bit-for-bit check is only meaningful if the original is
itself deterministic.

    python make_oracle.py --device cuda      (WSL)
    python make_oracle.py --device cpu       (Windows or WSL)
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
for sub in ("src/15_basin_tiny", "src/14_nasa_benchmark", "src/05_model_training"):
    sys.path.insert(0, str(ROOT / sub))

import requests_set  # noqa: E402

CKPT = ROOT / "results/basin_next/bn_v13_v11a_safeq_head/champion_v13_v11a_safeq.pt"
BATCH = 3  # requests per batched call in the batched parity check


def oracle_forecast_one(model, device, ctx, cov):
    """The reported recipe, written with the research code: predict_v9_batch (up128, three calls for L <= 128) and
    the benchmark's guard. A request without covariates carries one masked NaN covariate row (predict_pair, pad=True)."""
    from eval_v4 import guarded_all
    from infer_v9 import predict_v9_batch

    y = ctx[None, None, :]
    kw = dict(upsample_max_len=128, upsample_w=0.5)
    if cov is None or cov.shape[0] == 0:
        q = predict_v9_batch(
            model,
            y,
            np.full_like(y, np.nan),
            device,
            var_mask_np=np.array([[True, False]]),
            **kw,
        )
    else:
        q = predict_v9_batch(model, y, cov[None], device, **kw)
    return guarded_all(q, [ctx])[0]


def oracle_batches(model, device, reqs):
    """Batched calls of the original (no guard): requests with the same length and covariate count, BATCH at a time."""
    from infer_v9 import predict_v9_batch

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
            out[tuple(part)] = predict_v9_batch(
                model, y, c, device, upsample_max_len=128, upsample_w=0.5
            )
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
            0.4
        )  # 4.8 GB bound: going over is an error, never a spill into shared memory
    from eval_v4 import load_basin_next_checkpoint

    model, _ = load_basin_next_checkpoint(str(CKPT), device)
    reqs = requests_set.load("parity")
    print(f"{len(reqs)} parity requests on {device}", flush=True)
    runs = []
    for rep in range(2):
        t0 = time.time()
        qs, failed = [], []
        for name, ctx, cov in reqs:
            try:
                qs.append(oracle_forecast_one(model, device, ctx, cov))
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
