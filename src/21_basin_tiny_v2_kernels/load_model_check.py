"""Tests of `load_model()` of a released model (Basin-Tiny or Basin-215M) on the machine it runs on.

    python load_model_check.py --entry basin_tiny_v2 --release results/basin_tiny_v2_release/basin-tiny [--device cuda|cpu] [--report r.json]
    python load_model_check.py --entry basin_215m    --release results/basin_215m_release/basin-215m    [--device cuda|cpu]
    python load_model_check.py --entry basin_tiny --code-dir DIR --release DIR    # DIR = the release folder itself: only its files are imported

`--entry` is the module of the entry point (`basin_tiny_v2` in src/21_basin_tiny_v2_kernels, `basin_215m` in src/19_basin_215m_kernels).

What is checked (every line of the report is PASS or FAIL; the exit code is 0 only if all pass):

1. `load_model(release)` with the default arguments picks an implementation, says which and why the faster ones were not used, and the
   start-up check it ran passed.
2. Every request of a fixed set (lengths 1 to 3,000, 0 to 5 covariates, gaps, constant, negative and very large series, float64 and
   torch inputs) gives the forecast of plain PyTorch (`backend="pytorch"`, loaded beside it) in every raw bit, or raises the same kind of
   exception; the answer has the shape (9, 112), is float32 and finite.
3. The same request twice gives the same bits; requests of different shapes in alternation (plans and graphs are swapped in and out)
   give the same bits as when they are asked alone.
4. Wrong inputs raise a clear `ValueError` (2-D context, covariates of the wrong length).
5. Every explicit backend of this device type loads, passes its own check and matches plain PyTorch.
6. `warmup()` works; load, use and delete cycles do not grow the GPU memory; `check=False` loads.
"""

import argparse
import gc
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if (
    "--code-dir" not in sys.argv
):  # from the repository: every stage folder is importable (the research code is there)
    for sub in sorted((ROOT / "src").iterdir()):
        if sub.is_dir():
            sys.path.insert(0, str(sub))

RESULTS = []


def record(name: str, ok: bool, detail: str = ""):
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    return ok


def bits_equal(a, b) -> bool:
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def make_requests(rng: np.random.Generator):
    """[(label, context, covariates)] of a fixed set."""
    out = []
    lengths = [
        1,
        2,
        3,
        5,
        16,
        31,
        64,
        100,
        127,
        128,
        129,
        255,
        256,
        257,
        512,
        777,
        1000,
        1024,
        2047,
        2048,
        3000,
    ]
    for i, length in enumerate(lengths):
        k = (0, 1, 3, 5)[i % 4]
        t = np.arange(length, dtype=np.float64)
        x = (
            np.sin(t / (3 + i)) * (1 + 0.1 * i)
            + 0.2 * rng.standard_normal(length)
            + 0.01 * t
        )
        cov = rng.standard_normal((k, length)) if k else None
        out.append(
            (
                f"L{length}/K{k}",
                x.astype(np.float32),
                None if cov is None else cov.astype(np.float32),
            )
        )
    base = rng.standard_normal(300).cumsum().astype(np.float32)
    gap = base.copy()
    gap[40:60] = np.nan
    gap[-7:] = np.nan
    out.append(("gaps", gap, None))
    gapcov = rng.standard_normal((2, 300)).astype(np.float32)
    gapcov[0, 100:130] = np.nan
    out.append(("gaps+covariates with gaps", gap, gapcov))
    out.append(("constant", np.full(200, 3.5, dtype=np.float32), None))
    out.append(("zeros", np.zeros(64, dtype=np.float32), None))
    out.append(("negative", -np.abs(base) - 50, None))
    out.append(("large", (base * 1e6 + 1e9).astype(np.float32), None))
    out.append(("tiny values", (base * 1e-6).astype(np.float32), None))
    out.append(
        ("float64 input", base.astype(np.float64), rng.standard_normal((2, 300)))
    )
    out.append(
        (
            "torch input",
            torch.from_numpy(base),
            torch.from_numpy(rng.standard_normal((1, 300)).astype(np.float32)),
        )
    )
    out.append(("covariates 1-D", base, rng.standard_normal(300).astype(np.float32)))
    out.append(("covariates K=0", base, np.zeros((0, 300), dtype=np.float32)))
    return out


def ask(model, ctx, cov):
    """(array, None) or (None, exception class name)."""
    try:
        return np.array(model.forecast(ctx, cov), copy=True), None
    except Exception as exc:  # noqa: BLE001 - recorded, compared with the reference's
        return None, type(exc).__name__


def compare(fast_model, ref_model, requests, label: str):
    bad = []
    for name, ctx, cov in requests:
        r, r_exc = ask(ref_model, ctx, cov)
        for call in range(
            2
        ):  # the first call builds plans / records graphs, the later ones replay them
            f, f_exc = ask(fast_model, ctx, cov)
            if r_exc or f_exc:
                if r_exc != f_exc:
                    bad.append(
                        f"{name}: exception {f_exc} against the reference's {r_exc}"
                    )
                    break
                continue
            if not bits_equal(f, r):
                bad.append(
                    f"{name} (call {call + 1}): bits differ, max abs {np.nanmax(np.abs(f - r)):.3g}"
                )
                break
            if f.shape != (9, 112) or f.dtype != np.float32 or not np.isfinite(f).all():
                bad.append(
                    f"{name}: shape {f.shape} dtype {f.dtype} finite {np.isfinite(f).all()}"
                )
                break
    record(
        label,
        not bad,
        f"{len(requests)} requests" + ("" if not bad else "; " + " | ".join(bad[:6])),
    )
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--entry",
        required=True,
        help="basin_tiny_v2 or basin_215m (basin_tiny in a release folder)",
    )
    ap.add_argument(
        "--code-dir",
        default=None,
        help="import the entry from this folder only, e.g. the release folder itself (as a user does)",
    )
    ap.add_argument("--release", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--seed", type=int, default=20270101)
    args = ap.parse_args()

    if args.code_dir:
        sys.path.insert(0, str(Path(args.code_dir).resolve()))
    else:
        entry_dir = {
            "basin_tiny_v2": "21_basin_tiny_v2_kernels",
            "basin_215m": "19_basin_215m_kernels",
        }[args.entry]
        sys.path.insert(0, str(ROOT / "src" / entry_dir))
    entry = __import__(args.entry)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    rng = np.random.default_rng(args.seed)
    requests = make_requests(rng)
    info = {
        "entry": args.entry,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    print(json.dumps(info), flush=True)

    # 1. default load
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = entry.load_model(args.release, device)
    load_s = time.perf_counter() - t0
    chk = model.check
    passed = chk is None or chk.get("passed", False)
    record(
        "1. load_model(release) default",
        passed,
        f"backend={model.backend!r} in {load_s:.1f} s; check={'not run' if chk is None else 'passed' if passed else chk}; "
        f"not used={model.tried}; warnings={[str(w.message)[:200] for w in caught]}",
    )
    info["auto_backend"] = model.backend
    info["auto_tried"] = [list(map(str, t)) for t in model.tried]
    info["auto_load_seconds"] = round(load_s, 1)
    print(repr(model), flush=True)

    ref = entry.load_model(args.release, device, backend="pytorch")
    record("2a. plain PyTorch reference loads", ref.backend == "pytorch", repr(ref))

    # 2. bit-for-bit against plain PyTorch on a fixed set (also the repeat call: replays)
    compare(model, ref, requests, "2. default model against plain PyTorch, raw bits")

    # 3. determinism and alternation
    short = [
        r
        for r in requests
        if r[0].startswith("L") and r[2] is None or r[0] in ("gaps", "constant")
    ]
    first = {n: ask(model, c, v)[0] for n, c, v in short}
    alt_bad = []
    for rnd in range(3):
        for n, c, v in short if rnd % 2 == 0 else short[::-1]:
            a = ask(model, c, v)[0]
            if (a is None) != (first[n] is None) or (
                a is not None and not bits_equal(a, first[n])
            ):
                alt_bad.append(f"{n} round {rnd}")
    record(
        "3. same request again / shapes in alternation: same bits",
        not alt_bad,
        f"{len(short)} shapes x 3 rounds" + (f"; {alt_bad[:5]}" if alt_bad else ""),
    )

    # 4. wrong inputs
    msgs = []
    for label, ctx, cov in (
        ("2-D context", np.zeros((2, 50), np.float32), None),
        (
            "covariates too short",
            np.zeros(50, np.float32),
            np.zeros((1, 40), np.float32),
        ),
        ("3-D covariates", np.zeros(50, np.float32), np.zeros((1, 1, 50), np.float32)),
    ):
        try:
            model.forecast(ctx, cov)
            msgs.append(f"{label}: no error")
        except ValueError:
            pass
        except Exception as exc:  # noqa: BLE001
            msgs.append(f"{label}: {type(exc).__name__}")
    record("4. wrong inputs raise ValueError", not msgs, "; ".join(msgs))

    # 5. every explicit backend
    cuda = device.type == "cuda"
    names = list(getattr(entry, "BACKENDS", ())) if cuda else ["pytorch"]
    if not cuda and "pytorch-split" in getattr(entry, "CPU_BACKENDS", ()):
        names.append("pytorch-split")
    subset = [
        r
        for r in requests
        if r[0]
        in (
            "L64/K0",
            "L256/K0",
            "L257/K1",
            "L1000/K0",
            "L2048/K0",
            "gaps",
            "gaps+covariates with gaps",
            "constant",
            "L5/K1",
            "L3000/K0",
            "L512/K3",
        )
    ]
    info["explicit"] = {}
    for name in names:
        if name == "pytorch":
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = entry.load_model(args.release, device, backend=name)
            ok_chk = m.check is None or m.check.get("passed", False)
            ok = compare(
                m,
                ref,
                subset,
                f"5. explicit backend {name!r}: loads, matches plain PyTorch",
            )
            record(
                f"5. backend {name!r} start-up check",
                ok_chk,
                str(m.check if not ok_chk else "passed"),
            )
            info["explicit"][name] = bool(ok and ok_chk)
            del m
        except Exception as exc:  # noqa: BLE001
            if name == "pytorch-split" and "does not pay" in str(exc):
                # by design: this backend measures itself at load time and refuses to run unless the split is clearly faster
                # (same bits either way); the measurement varies from load to load
                record(
                    f"5. explicit backend {name!r}: refused by its speed gate (allowed)",
                    True,
                    str(exc)[-150:],
                )
                info["explicit"][name] = "refused by the speed gate"
            else:
                record(
                    f"5. explicit backend {name!r} loads",
                    False,
                    f"{type(exc).__name__}: {exc}",
                )
                info["explicit"][name] = False
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

    # 6. warmup, memory cycles, check=False
    try:
        model.warmup([64, 300], covariates=(0, 2))
        record("6a. warmup()", True, "")
    except Exception as exc:  # noqa: BLE001
        record("6a. warmup()", False, f"{type(exc).__name__}: {exc}")
    del model
    gc.collect()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()  # the reference still lives
    grow = []
    for cycle in range(3):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = entry.load_model(args.release, device, check=(cycle == 0))
        a = ask(m, requests[8][1], requests[8][2])[0]
        b = ask(ref, requests[8][1], requests[8][2])[0]
        same = a is not None and bits_equal(a, b)
        del m
        gc.collect()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            grow.append((torch.cuda.memory_allocated() - base) / 2**20)
        if not same:
            record(f"6b. reload cycle {cycle}", False, "bits differ from plain PyTorch")
    if cuda:
        record(
            "6b. load / use / delete x3: GPU memory returns",
            max(grow) < 64,
            f"left over after each cycle (MiB): {[round(g, 1) for g in grow]}",
        )
    else:
        record("6b. load / use / delete x3", True, "")

    failed = [r for r in RESULTS if not r["pass"]]
    info["passed"] = len(RESULTS) - len(failed)
    info["failed"] = len(failed)
    print(
        f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed"
        + ("" if not failed else "; FAILED: " + ", ".join(r["check"] for r in failed))
    )
    if args.report:
        Path(args.report).write_text(
            json.dumps({"info": info, "checks": RESULTS}, indent=1)
        )
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)
