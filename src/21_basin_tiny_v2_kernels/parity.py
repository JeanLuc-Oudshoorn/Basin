"""Check that basin_tiny_v2_pytorch.py reproduces the original research code bit for bit.

Compares, for every parity request, the guarded forecast (9 quantiles x 112 steps) of the module under test with the
forecast stored by make_oracle.py, and (with --batched) its batched predict_batch calls with the original one's.

    python parity.py --device cuda      (WSL)      python parity.py --device cpu
    python parity.py --module path/to/other_version.py       (to test a git version of the module)

Exit code 0 only if every compared value is equal (NaN equals NaN, +0 equals -0).
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import requests_set  # noqa: E402
from research import CKPT  # noqa: E402


def load_module(path: Path, name: str = "basin_tiny_v2_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses and decorators look the module up by name
    spec.loader.exec_module(mod)
    return mod


def same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise equality where NaN == NaN."""
    return (a == b) | (np.isnan(a) & np.isnan(b))


def compare(a: np.ndarray, b: np.ndarray):
    eq = same(a, b)
    bits = a.view(np.uint32) == b.view(np.uint32)
    bits |= np.isnan(a) & np.isnan(b)
    diff = np.where(eq, 0.0, np.abs(a.astype(np.float64) - b.astype(np.float64)))
    return eq, bits, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument(
        "--batched",
        action="store_true",
        help="also compare batched predict_batch calls",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    oracle = np.load(requests_set.CACHE / f"oracle_{device.type}.npz")
    reqs = requests_set.load("parity")
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    failed = set(oracle["failed"].tolist())
    n_req = len(reqs) if not args.limit else args.limit
    bad, n_ok, worst = [], 0, 0.0
    t0 = time.time()
    got = np.full_like(oracle["q"], np.nan)
    for i in range(n_req):
        name, ctx, cov = reqs[i]
        if name in failed:
            continue
        got[i] = mod.forecast_one(model, device, ctx, cov)
        eq, bits, diff = compare(got[i], oracle["q"][i])
        if bits.all():  # the same raw bits (NaN counts as equal to NaN), so +0.0 and -0.0 are different
            n_ok += 1
        else:
            worst = max(worst, float(diff.max()))
            bad.append((i, name, int((~bits).sum()), float(diff.max())))
    n_cmp = n_req - len([n for n in failed if n in {r[0] for r in reqs[:n_req]}])
    print(
        f"single requests: {n_ok}/{n_cmp} identical in every raw bit on {device} ({time.time() - t0:.1f}s)"
    )
    for i, name, cnt, mx in bad[:15]:
        print(
            f"  MISMATCH {name:28s} {cnt:4d} of 1008 values differ, max abs diff {mx:.3e}"
        )
    if len(bad) > 15:
        print(f"  ... {len(bad) - 15} more")
    ok = not bad

    if args.batched and len(oracle["batch_keys"]):
        n_b, n_b_ok = 0, 0
        offsets = np.concatenate([[0], np.cumsum(oracle["batch_sizes"])])
        for j, key in enumerate(oracle["batch_keys"]):
            qb = oracle["batch_q"][offsets[j] : offsets[j + 1]]
            idx = [int(s) for s in key.split(",")]
            y = np.stack([reqs[i][1] for i in idx])[:, None, :]
            k = 0 if reqs[idx[0]][2] is None else reqs[idx[0]][2].shape[0]
            c = np.stack([reqs[i][2] for i in idx]) if k else None
            qn = mod.predict_batch(model, y, c, device)
            n_b += 1
            if compare(qn, qb)[1].all():
                n_b_ok += 1
            else:
                _, _, d = compare(qn, qb)
                print(f"  BATCH MISMATCH {key}: max abs diff {d.max():.3e}")
        print(f"batched calls: {n_b_ok}/{n_b} identical in every raw bit")
        ok = ok and n_b_ok == n_b
    print("PARITY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
