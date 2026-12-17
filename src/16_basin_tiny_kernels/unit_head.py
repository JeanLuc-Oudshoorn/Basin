"""Unit check of the copy/trend head functions: replay real inputs through the committed version and the working tree.

Runs the parity requests through a reference module (a git revision of basin_tiny_pytorch.py), records the inputs and
outputs of selected SurgicalCopyTrend methods (under the same autocast context), then calls the working tree's method
with the same inputs and compares every output tensor bit for bit. It localises a mismatch to one function, which the
full parity check cannot.

    python unit_head.py --device cuda --ref HEAD --funcs _compute_unchoked_trends --limit 120
"""

import argparse
import subprocess  # nosec B404 - runs git on this repository
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import requests_set  # noqa: E402
from parity import CKPT, load_module  # noqa: E402

REL = "src/16_basin_tiny_kernels/basin_tiny_pytorch.py"


def tensors_equal(a, b) -> tuple[bool, str]:
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor):
            return False, "type"
        if a.shape != b.shape or a.dtype != b.dtype:
            return (
                False,
                f"shape/dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}",
            )
        if a.is_floating_point():
            same = (a == b) | (torch.isnan(a) & torch.isnan(b))
            if bool(same.all()):
                return True, ""
            diff = (a.double() - b.double()).abs()
            diff = torch.where(same, torch.zeros_like(diff), diff)
            return (
                False,
                f"{int((~same).sum())} of {a.numel()} differ, max abs diff {diff.max().item():.3e}",
            )
        return (
            bool(torch.equal(a, b)),
            "" if torch.equal(a, b) else "integer/bool values differ",
        )
    if isinstance(a, (tuple, list)):
        if len(a) != len(b):
            return False, "length"
        for i, (x, y) in enumerate(zip(a, b)):
            ok, msg = tensors_equal(x, y)
            if not ok:
                return False, f"[{i}] {msg}"
        return True, ""
    return (a == b), ("" if a == b else f"{a} != {b}")


def clone(x):
    if isinstance(x, torch.Tensor):
        return x.detach().clone()
    if isinstance(x, (tuple, list)):
        return type(x)(clone(i) for i in x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--funcs", nargs="+", default=["_compute_unchoked_trends"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--case",
        default=None,
        help="a saved case (.npz with ctx and cov, e.g. mismatch_*.npz of full_eval.py) instead of the parity set",
    )
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.4)

    src = subprocess.run(
        ["git", "show", f"{args.ref}:{REL}"], cwd=ROOT, capture_output=True, check=True
    ).stdout  # nosec B603 B607
    ref_path = requests_set.CACHE / "module_unit_ref.py"
    ref_path.write_bytes(src)
    ref = load_module(ref_path, "unit_ref")
    wrk = load_module(HERE / "basin_tiny_pytorch.py", "unit_wrk")
    mr, mw = ref.load_model(CKPT, device), wrk.load_model(CKPT, device)

    records: dict[str, list] = {f: [] for f in args.funcs}
    cls = type(mr.surgical_copy)
    for name in args.funcs:
        orig = getattr(cls, name)

        def wrapped(self, *a, _orig=orig, _name=name, **k):
            out = _orig(self, *a, **k)
            records[_name].append(
                (clone(a), {kk: clone(vv) for kk, vv in k.items()}, clone(out))
            )
            return out

        setattr(cls, name, wrapped)

    if args.case:
        saved = np.load(args.case)
        reqs = [
            (
                "case",
                saved["ctx"],
                saved["cov"] if saved["cov"].shape[0] else None,
            )
        ]
    else:
        reqs = requests_set.load("parity")
    if args.limit:
        reqs = reqs[: args.limit]
    for _, ctx, cov in reqs:
        ref.forecast_one(mr, device, ctx, cov)
    amp = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    ok_all = True
    with torch.inference_mode(), amp:
        for name in args.funcs:
            fn = getattr(mw.surgical_copy, name)
            n_bad, first = 0, None
            for i, (a, k, out) in enumerate(records[name]):
                new = fn(*a, **k)
                ok, msg = tensors_equal(out, new)
                if not ok:
                    n_bad += 1
                    first = first or (i, msg)
            status = (
                "identical"
                if n_bad == 0
                else f"{n_bad} MISMATCHES, first: call {first[0]}: {first[1]}"
            )
            print(
                f"{name}: {len(records[name]) - n_bad}/{len(records[name])} calls {status}"
            )
            ok_all &= n_bad == 0
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
