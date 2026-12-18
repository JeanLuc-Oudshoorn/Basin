"""Differential fuzz of the copy/trend head alone: random inputs of many shapes through the research head and the module's.

Whole-model runs explore few shapes per second. The head's reductions (sums, scans, softmax, small matrix products) can
change their order of additions with the SHAPE of the tensor (row count, row length, memory position of a row), so the
head is called directly with random batch sizes (1 to 16 rows), 1 to 8 variates, 32 to 2,048 context steps (multiples of
32, as the model passes them), gaps, scales, variate masks, and every function of it is compared bit for bit.

    python head_fuzz.py --device cuda --n 2000 --seed 1
    python head_fuzz.py --device cpu --threads 6 --n 300
    python head_fuzz.py --module basin_tiny_triton.py --final-only --n 2000   # the Triton head has other function boundaries
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
for sub in ("src/15_basin_tiny", "src/14_nasa_benchmark", "src/05_model_training"):
    sys.path.insert(0, str(ROOT / sub))

from deep_parity import HEAD_FUNCS, Recorder, compare_logs  # noqa: E402
from parity import CKPT, load_module  # noqa: E402


def instrument_head(sc, is_research: bool) -> Recorder:
    rec = Recorder()
    for name, (research_attr, module_attr) in HEAD_FUNCS.items():
        rec.wrap(sc, research_attr if is_research else module_attr, name)
    return rec


def random_series(rng, rows: int, steps: int) -> np.ndarray:
    t = np.arange(steps, dtype=np.float64)
    out = np.empty((rows, steps))
    for r in range(rows):
        kind = rng.integers(0, 10)
        if kind == 0:
            y = np.sin(2 * np.pi * t / rng.uniform(5, 120)) + 0.1 * rng.standard_normal(
                steps
            )
        elif kind == 1:
            y = np.cumsum(rng.standard_normal(steps))
        elif kind == 2:
            y = np.where(
                t < rng.uniform(0.2, 0.8) * steps, 1.0, 3.0
            ) + 0.02 * rng.standard_normal(steps)
        elif kind == 3:
            y = np.full(steps, rng.standard_normal())
        elif kind == 4:
            y = np.linspace(0, rng.uniform(1, 60), steps) + 0.05 * rng.standard_normal(
                steps
            )
        elif kind == 5:  # repeated pattern: the copy head's home ground
            cyc = rng.uniform(8, 200)
            y = (
                np.sin(2 * np.pi * t / cyc)
                + 0.3 * np.sin(2 * np.pi * t / (cyc / 3.1))
                + 0.02 * rng.standard_normal(steps)
            )
        elif kind == 6:
            y = rng.standard_normal(steps)
        elif (
            kind == 7
        ):  # wide dynamic range: float sums of such values are not exact, their order matters
            y = rng.choice([-1.0, 1.0], steps) * 10.0 ** rng.uniform(-9, 1, steps)
        elif kind == 8:
            y = np.cumsum(
                rng.choice([-1.0, 1.0], steps) * 10.0 ** rng.uniform(-7, 0, steps)
            )
        else:  # a calm plateau with rare large excursions
            y = 1e-6 * rng.standard_normal(steps)
            y[rng.random(steps) < 0.03] += rng.uniform(-5, 5)
        out[r] = y * 10.0 ** rng.uniform(
            -3, 3
        ) + rng.standard_normal() * 10.0 ** rng.uniform(-2, 2)
    return out


def random_z(rng, rows: int, steps: int) -> np.ndarray:
    """Series in the head's own asinh space with a huge dynamic range: float sums of such values are not exact."""
    out = np.empty((rows, steps))
    for r in range(rows):
        kind = rng.integers(0, 5)
        if kind == 0:
            out[r] = rng.choice([-1.0, 1.0], steps) * 10.0 ** rng.uniform(-9, 1, steps)
        elif kind == 1:
            out[r] = np.cumsum(
                rng.choice([-1.0, 1.0], steps) * 10.0 ** rng.uniform(-7, 0, steps)
            )
        elif kind == 2:
            y = 1e-6 * rng.standard_normal(steps)
            y[rng.random(steps) < 0.03] += rng.uniform(-5, 5)
            out[r] = y
        elif kind == 3:
            out[r] = np.cumsum(rng.standard_t(2, steps) * 10.0 ** rng.uniform(-5, 0))
        else:
            cyc = rng.uniform(8, 200)
            out[r] = np.sin(2 * np.pi * np.arange(steps) / cyc) * 10.0 ** rng.uniform(
                -6, 0
            ) + 1e-9 * rng.standard_normal(steps)
    return out


def random_inputs(rng, device):
    if (
        rng.random() < 0.35
    ):  # large inputs: many rows of long histories (scan and reduction algorithms change with size)
        b = int(rng.choice([4, 6, 8, 10, 12, 16, 20]))
        v = int(rng.choice([3, 4, 5, 6, 8]))
        n_enc = int(rng.integers(20, 65))
    else:
        b = int(rng.choice([1, 2, 2, 2, 3, 4, 4, 5, 6, 8, 10, 12, 16]))
        v = int(rng.choice([1, 2, 2, 3, 4, 4, 5, 6, 8]))
        n_enc = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64]))
        if rng.random() < 0.5:
            n_enc = int(rng.integers(1, 65))
    steps = 32 * n_enc
    z_space = rng.random() < 0.5
    if z_space:  # x = scale * sinh(z), anchor loc 0: the head's asinh transform gives z back, wide range included
        scale0 = 10.0 ** rng.uniform(-2, 2, size=(b, v, 1))
        z = np.clip(random_z(rng, b * v, steps), -30, 30).reshape(b, v, steps)
        x = scale0 * np.sinh(z)
    else:
        x = random_series(rng, b * v, steps).reshape(b, v, steps)
    obs = np.ones((b, v, steps), bool)
    gaps = rng.random()
    if gaps < 0.3:
        obs &= rng.random((b, v, steps)) > rng.choice([0.02, 0.2])
    elif gaps < 0.4:
        obs[..., : steps // int(rng.integers(2, 6))] = False
    x = np.where(obs, x, 0.0)
    loc = np.array(
        [
            [x[i, j][obs[i, j]].mean() if obs[i, j].any() else 0.0 for j in range(v)]
            for i in range(b)
        ]
    )
    scale = np.array(
        [
            [x[i, j][obs[i, j]].std() if obs[i, j].sum() > 1 else 0.0 for j in range(v)]
            for i in range(b)
        ]
    )
    scale = np.maximum(scale, 1e-12)
    if z_space:
        loc, scale = np.zeros((b, v)), scale0[..., 0]
    var_mask = np.ones((b, v), bool)
    if v > 1 and rng.random() < 0.3:
        var_mask = rng.random((b, v)) > 0.25
        var_mask[:, 0] = True
    h = (rng.standard_normal((b, v, 384)) * 0.7).astype(np.float32)
    inc = np.log1p(np.exp(rng.standard_normal((b, v, 112, 41)) * 0.5)) * 0.1
    base = (
        np.cumsum(inc, axis=-1)
        - inc.sum(-1, keepdims=True) / 2
        + rng.standard_normal((b, v, 112, 1)) * 0.3
    ).astype(np.float32)

    def t(a, dtype=None):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dtype)

    return dict(
        h=t(h),
        base=t(base),
        x=t(x, torch.float64),
        obs=t(obs),
        loc=t(loc, torch.float64),
        scale=t(scale, torch.float64),
        var_mask=t(var_mask),
    ), f"b={b} v={v} steps={steps}" + (" mask" if not var_mask.all() else "") + (
        "" if obs.all() else " gaps"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_pytorch.py"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-report", type=int, default=15)
    ap.add_argument(
        "--final-only",
        action="store_true",
        help="compare the result of the head only, not the functions inside it (for a module whose functions are not the research code's)",
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.4)
    from eval_v4 import load_basin_next_checkpoint

    orig, _ = load_basin_next_checkpoint(str(CKPT), device)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    sc_r, sc_m = orig.surgical_copy, model.surgical_copy
    rec_r, rec_m = instrument_head(sc_r, True), instrument_head(sc_m, False)
    amp = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    rng = np.random.default_rng(args.seed)
    bad_calls = 0
    totals = Counter()
    n_tensors = 0
    t0 = time.time()
    for i in range(args.n):
        inp, label = random_inputs(rng, device)
        rec_r.log.clear()
        rec_m.log.clear()
        with torch.inference_mode(), amp:
            out_r = sc_r(
                inp["h"],
                inp["base"],
                inp["x"],
                inp["obs"],
                inp["loc"],
                inp["scale"],
                inp["var_mask"],
            )
            v = inp["var_mask"].shape[1]
            valid_j = (
                inp["var_mask"][:, None, :]
                & ~torch.eye(v, dtype=torch.bool, device=device)[None]
            ).float()
            out_m = sc_m.forward(
                inp["h"],
                inp["base"],
                inp["x"],
                inp["obs"],
                inp["loc"],
                inp["scale"],
                inp["var_mask"],
                valid_j,
            )
        if args.final_only:
            same = bool(
                torch.equal(
                    out_r.contiguous().view(torch.int32),
                    out_m.contiguous().view(torch.int32),
                )
            )
            n, bad, first = 1, ({} if same else {"head output": 1}), "head output"
        else:
            n, bad, first = compare_logs(rec_r.log, rec_m.log, device)
        n_tensors += n
        if bad:
            bad_calls += 1
            totals.update(bad)
            if bad_calls <= args.max_report:
                print(f"#{i} {label}: {dict(bad)}; first: {first}")
    print(
        f"head fuzz on {device}: {args.n - bad_calls} of {args.n} random head calls identical in all {n_tensors} compared tensors, "
        f"{bad_calls} differ ({time.time() - t0:.0f}s)"
    )
    if totals:
        print("mismatching tensors by function:", dict(totals.most_common()))
    sys.exit(0 if bad_calls == 0 else 1)


if __name__ == "__main__":
    main()
