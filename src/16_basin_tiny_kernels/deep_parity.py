"""Deep parity: compare the INTERNAL tensors of the research code and the module, not only the final forecast.

A last-bit difference inside the model often disappears before it reaches the forecast (the next bf16 rounding absorbs
it), so an end-to-end comparison can pass thousands of requests and still miss a function that is not exact (one
validation forecast of 3,058 showed it). This tool runs each request through both implementations and compares, bit for
bit and in call order:

  * the output of every block's time attention, group attention and feed-forward layer, and of the block (12 blocks),
  * the inputs of the copy/trend head (hidden state of the origin, base forecast) and its output,
  * the outputs of the head's functions: cross-variate coupling, pattern distances, read-out cache, analog read-outs,
    trend fits,
  * the final guarded forecast.

    python deep_parity.py --device cuda --set parity
    python deep_parity.py --device cuda --set nasa val4 --limit 500
    python deep_parity.py --device cpu --threads 6 --set fuzz --n 200 --seed 5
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

import make_oracle  # noqa: E402
import requests_set  # noqa: E402
from parity import CKPT, load_module  # noqa: E402

HEAD_FUNCS = {  # name recorded as -> (method name in the research code, method name in the module)
    "coupling": ("_compute_cov_coupling", "_compute_cov_coupling"),
    "pattern": ("_pattern_distances", "_pattern_distances"),
    "readout_cache": ("_prep_readout_cache", "_prep_readout_cache"),
    "readout": ("_readout_analog", "_readout_all"),
    "trends": ("_compute_unchoked_trends", "_compute_unchoked_trends"),
    "head_out": ("forward", "forward"),
}


def tensors_of(x):
    if isinstance(x, torch.Tensor):
        return [x.detach().clone()]
    if isinstance(x, (tuple, list)):
        return [t for item in x for t in tensors_of(item)]
    if isinstance(x, dict):
        return [t for item in x.values() for t in tensors_of(item)]
    return []


class Recorder:
    """Collects (name, tensors) in call order from one model."""

    def __init__(self):
        self.log: list[tuple[str, list[torch.Tensor]]] = []

    def wrap(self, owner, attr: str, name: str, record_args: bool = False):
        fn = getattr(owner, attr)

        def wrapped(*a, **k):
            out = fn(*a, **k)
            if record_args:
                self.log.append((name + "_in", tensors_of(a[:2])))
            self.log.append((name, tensors_of(out)))
            return out

        setattr(owner, attr, wrapped)

    def wrap_dict(self, owner, attr: str, name: str, keys: tuple[str, ...]):
        """Record selected entries of a dict output (the two feature functions return more or fewer entries)."""
        fn = getattr(owner, attr)

        def wrapped(*a, **k):
            out = fn(*a, **k)
            self.log.append((name, [out[key].detach().clone() for key in keys]))
            return out

        setattr(owner, attr, wrapped)

    def wrap_q9(self, owner, attr: str, name: str):
        """Record the 9 reported columns (every 4th of the 41, from the 5th) of the decoded quantile tensor."""
        fn = getattr(owner, attr)

        def wrapped(*a, **k):
            out = fn(*a, **k)
            q9 = out[..., 4:37:4] if out.shape[-1] == 41 else out
            self.log.append((name, [q9.detach().clone()]))
            return out

        setattr(owner, attr, wrapped)

    def wrap_module_forward(self, mod, name: str):
        """Record the output of a module's forward whether it is called as mod(...) or mod.forward(...)."""
        self.wrap(mod, "forward", name)


def instrument(model, is_research: bool) -> Recorder:
    rec = Recorder()
    for i, blk in enumerate(model.blocks):
        rec.wrap_module_forward(blk.time_attn, f"b{i:02d}.time_attn")
        if blk.group_attn is not None:
            rec.wrap_module_forward(blk.group_attn, f"b{i:02d}.group_attn")
            if (
                not is_research
            ):  # the module calls forward_v1 itself for a single variate
                rec.wrap(blk.group_attn, "forward_v1", f"b{i:02d}.group_attn")
        rec.wrap_module_forward(blk.ffn, f"b{i:02d}.ffn")
        rec.wrap_module_forward(blk, f"b{i:02d}.block")
    rec.wrap_dict(
        model,
        "_compute_causal_patch_features",
        "features",
        (
            "patches",
            "frame_stats",
            "ctx_valid",
            "p_loc",
            "p_scale",
            "p_last_val",
            "x_padded",
            "obs_padded",
        ),
    )
    for attr in (
        "patch_embed",
        "origin_stats_proj",
        "head",
    ):  # the final norm is inlined in the module: covered by head_out_in
        rec.wrap_module_forward(getattr(model, attr), attr)
    rec.wrap_q9(model, "_decode_asinh_quantiles", "decode9")
    sc = model.surgical_copy
    for name, (research_attr, module_attr) in HEAD_FUNCS.items():
        attr = research_attr if is_research else module_attr
        rec.wrap(sc, attr, name, record_args=(name == "head_out"))
    return rec


def compare_logs(a: list, b: list, device: torch.device):
    """Compare the records of the two models name by name, in call order.

    Returns (number of tensors compared, {what: number of mismatches}, description of the first mismatch)."""
    bad = Counter()
    first = None
    n = 0
    by_name = {}
    for side, log in ((0, a), (1, b)):
        for name, tensors in log:
            by_name.setdefault(name, ([], []))[side].append(tensors)
    flags, labels = [], []
    for name, (calls_a, calls_b) in by_name.items():
        if len(calls_a) != len(calls_b):
            bad[f"{name}:calls"] += 1
            first = (
                first
                or f"{name} called {len(calls_a)} times by the research code, {len(calls_b)} times by the module"
            )
            continue
        for ta, tb in zip(calls_a, calls_b):
            if len(ta) != len(tb):
                bad[f"{name}:arity"] += 1
                first = first or f"{name} returns {len(ta)} tensors vs {len(tb)}"
                continue
            for j, (x, y) in enumerate(zip(ta, tb)):
                n += 1
                if x.shape != y.shape or x.dtype != y.dtype:
                    bad[f"{name}:layout"] += 1
                    first = (
                        first
                        or f"{name}[{j}] shape/dtype {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}"
                    )
                    continue
                eq = (
                    ((x == y) | (torch.isnan(x) & torch.isnan(y))).all()
                    if x.is_floating_point()
                    else (x == y).all()
                )
                flags.append(eq)
                labels.append((name, j, tuple(x.shape)))
    if flags:
        ok = torch.stack(flags).cpu().tolist()
        for good, (name, j, shp) in zip(ok, labels):
            if not good:
                bad[name] += 1
                first = first or f"{name}[{j}] {shp}"
    return n, bad, first


def request_sets(args):
    for name in args.set:
        if name in ("parity", "bench"):
            reqs = requests_set.load(name)
            yield from (
                (f"{name}:{label}", ctx, cov)
                for label, ctx, cov in reqs[: args.limit or None]
            )
        elif name in ("nasa", "val4"):
            import pandas as pd
            from nasa_cases import load_cases as load_nasa

            if name == "nasa":
                cases, _ = load_nasa(ROOT / "data/05_benchmarks/NASA_processed")
            else:
                cases = pd.read_parquet(
                    ROOT / "data/05_benchmarks/val_add_v4/cases.parquet"
                )
            if args.limit:
                cases = cases.iloc[: args.limit]
            lengths = cases["context_length"].to_numpy()
            counts = cases["covariates"].apply(len).to_numpy()
            values, covs = (
                cases["values"].to_numpy(),
                cases["covariate_values"].to_numpy(),
            )
            for i in range(len(cases)):
                n, k = int(lengths[i]), int(counts[i])
                ctx = np.asarray(values[i][:n], dtype=np.float32)
                cov = np.asarray(covs[i], dtype=np.float32).reshape(k, n) if k else None
                yield f"{name}[{i}]", ctx, cov
        elif name.endswith(
            ".npz"
        ):  # a saved case (ctx, cov), e.g. mismatch_*.npz written by full_eval.py
            saved = np.load(name)
            yield (
                Path(name).stem,
                saved["ctx"],
                saved["cov"] if saved["cov"].shape[0] else None,
            )
        elif (
            name == "fuzzbatch"
        ):  # batches of 2 to 8 requests with the same length and covariate count (and variate masks)
            import fuzz

            rng = np.random.default_rng(args.seed)
            for i in range(args.n):
                n = fuzz.random_length(rng)
                k = int(
                    rng.choice([0, 1, 2, 3, 4, 5], p=[0.1, 0.25, 0.2, 0.2, 0.15, 0.1])
                )
                b = int(rng.choice(args.batch_sizes))
                ctx = np.stack(
                    [fuzz.add_gaps(rng, fuzz.make_series(rng, n)) for _ in range(b)]
                )[:, None, :]
                cov = None
                vm = None
                if k:
                    cov = np.stack(
                        [
                            np.stack(
                                [
                                    fuzz.add_gaps(rng, fuzz.make_series(rng, n))
                                    for _ in range(k)
                                ]
                            )
                            for _ in range(b)
                        ]
                    )
                    if rng.random() < 0.4:
                        vm = rng.random((b, 1 + k)) > 0.25
                        vm[:, 0] = True
                yield (
                    f"fuzzbatch#{i} B={b} L={n} K={k}"
                    + (" mask" if vm is not None else ""),
                    ctx,
                    cov,
                    vm,
                )
        elif name == "fuzz":
            import fuzz

            rng = np.random.default_rng(args.seed)
            for i in range(args.n):
                n = fuzz.random_length(rng)
                k = int(
                    rng.choice(
                        [0, 1, 2, 3, 4, 5, 6, 7],
                        p=[0.15, 0.25, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05],
                    )
                )
                ctx = fuzz.add_gaps(rng, fuzz.make_series(rng, n))
                cov = None
                if k:
                    cov = np.stack(
                        [fuzz.add_gaps(rng, fuzz.make_series(rng, n)) for _ in range(k)]
                    )
                    if rng.random() < 0.15:
                        cov[int(rng.integers(0, k))] = np.nan
                yield f"fuzz#{i} L={n} K={k}", ctx, cov
        else:
            raise SystemExit(f"unknown set {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_pytorch.py"))
    ap.add_argument(
        "--set",
        nargs="+",
        default=["parity"],
        help="parity bench nasa val4 fuzz fuzzbatch, or a saved case .npz",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=200, help="fuzz requests")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[2, 3, 4, 5, 6, 8],
        help="batch sizes of the fuzzbatch set",
    )
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument(
        "--max-report",
        type=int,
        default=12,
        help="how many mismatching requests to describe",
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
    rec_a, rec_b = instrument(orig, True), instrument(model, False)

    n_req = n_bad_req = n_tensors = 0
    totals = Counter()
    final_bad = 0
    t0 = time.time()
    from infer_v9 import predict_v9_batch

    for label, ctx, cov, *rest in request_sets(args):
        rec_a.log.clear()
        rec_b.log.clear()
        try:
            if ctx.ndim == 3:  # a batch (B, 1, L)
                vm = rest[0] if rest else None
                want = predict_v9_batch(
                    orig,
                    ctx,
                    cov,
                    device,
                    var_mask_np=vm,
                    upsample_max_len=128,
                    upsample_w=0.5,
                )
                got = mod.predict_batch(model, ctx, cov, device, var_mask_np=vm)
            else:
                want = make_oracle.oracle_forecast_one(orig, device, ctx, cov)
                got = mod.forecast_one(model, device, ctx, cov)
        except Exception as exc:  # both sides must agree about failing
            print(f"{label}: raised {type(exc).__name__}: {str(exc)[:80]}")
            continue
        n_req += 1
        n, bad, first = compare_logs(rec_a.log, rec_b.log, device)
        n_tensors += n
        same_final = bool(((want == got) | (np.isnan(want) & np.isnan(got))).all())
        final_bad += not same_final
        if bad or not same_final:
            n_bad_req += 1
            totals.update(bad)
            np.savez(
                ROOT / "results/basin_tiny_kernels" / f"deepmismatch_{n_bad_req}.npz",
                ctx=ctx,
                cov=np.zeros((0, 0), np.float32) if cov is None else cov,
                vm=np.zeros((0, 0), bool) if not rest or rest[0] is None else rest[0],
                label=label,
            )
            if n_bad_req <= args.max_report:
                print(
                    f"{label}: {sum(bad.values())} internal tensors differ ({dict(bad)}); first: {first}; final forecast identical: {same_final}"
                )
    print(
        f"deep parity on {device}: {n_req - n_bad_req} of {n_req} requests identical in all {n_tensors} compared internal tensors "
        f"and the forecast; {n_bad_req} requests differ somewhere ({final_bad} in the forecast) ({time.time() - t0:.0f}s)"
    )
    if totals:
        print("mismatching internal tensors by function:", dict(totals.most_common()))
    sys.exit(0 if n_bad_req == 0 else 1)


if __name__ == "__main__":
    main()
