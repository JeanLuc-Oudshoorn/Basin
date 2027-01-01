"""Does the eager forward of `basin_tiny_v2_pytorch.py` survive CUDA-graph capture, and what does a replay cost?
(A measurement for the next stage, not part of the module.)

For some (history length, number of covariates) the request tail of the module (one model call on the mirror pair, the
combination of the two halves and the cumulative maximum) is run eagerly, captured into a `torch.cuda.CUDAGraph` and replayed on
new data copied into the captured input tensor. Reported: the time of an eager call and of a replay (both without host-device
transfers), the time of a request-shaped cycle (new data copied in from page-locked memory, replay, result copied out and
synchronised), and whether the replay returns the very bits of the eager call.

    python graph_probe.py [--module basin_tiny_v2_pytorch.py] [--cases 64:0 256:3 512:5 1024:3 2048:5]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import CKPT, load_module  # noqa: E402


def make_pair(rng, v: int, length: int, dev, no_cov: bool) -> torch.Tensor:
    """(2, v, L): the mirror pair [+x, -x] of one request (a request without covariates carries one masked NaN row)."""
    t = np.arange(length, dtype=np.float32)
    x = np.sin(t * 0.21)[None, :] * (
        1 + rng.random((v, 1))
    ) + 0.1 * rng.standard_normal((v, length))
    x = x.astype(np.float32)
    if no_cov:
        x[1:] = np.nan
    return torch.from_numpy(np.stack([x, -x])).to(dev)


def timeit(fn, n: int = 100, reps: int = 5) -> float:
    """Best of `reps` runs of n back-to-back calls, in ms per call (synchronised at both ends)."""
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / n)
    return best * 1e3


def measure(model, dev, length: int, k: int, rng, n_eager: int = 100, reps: int = 5):
    """(eager ms, replay ms, request cycle ms, bits identical) for one history length and number of covariates."""
    no_cov = k == 0
    v = 2 if no_cov else 1 + k
    vm = np.ones((2, v), dtype=bool)
    if no_cov:
        vm[:, 1] = False
    key = vm.tobytes()
    vm_t = model._vm_tensor(vm, key, dev)
    static_in = make_pair(rng, v, length, dev, no_cov)

    def step(x):
        q2 = model(x, vm_t, key)  # (2, 112, 9)
        q = 0.5 * (q2[:1] - q2[1:].flip(dims=[-1]))
        return q.cummax(dim=-1).values

    with torch.inference_mode():
        for _ in range(4):
            step(static_in)
        torch.cuda.synchronize()
        eager = timeit(lambda: step(static_in), n=n_eager, reps=reps)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = step(static_in)
        new_in = make_pair(rng, v, length, dev, no_cov)
        static_in.copy_(new_in)
        graph.replay()
        got = static_out.clone()
        want = step(static_in).clone()
        same = bool((got.view(torch.int32) == want.view(torch.int32)).all())
        replay = timeit(graph.replay, n=2 * n_eager, reps=reps)
        host_in = torch.empty(static_in.shape, dtype=torch.float32).pin_memory()
        host_out = torch.empty(static_out.shape, dtype=torch.float32).pin_memory()
        host_in.copy_(new_in.cpu())

        def cycle():
            static_in.copy_(host_in, non_blocking=True)
            graph.replay()
            host_out.copy_(static_out, non_blocking=True)
            torch.cuda.current_stream().synchronize()

        cyc = timeit(cycle, n=n_eager, reps=reps)
    return eager, replay, cyc, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument(
        "--cases", nargs="+", default=["64:0", "256:3", "512:5", "1024:3", "2048:5"]
    )
    ap.add_argument(
        "--bench-set",
        action="store_true",
        help="measure every (length, covariates) combination of the 120-request benchmark set and report its medians",
    )
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.5)
    dev = torch.device("cuda")
    mod = load_module(Path(args.module), "m215_graph")
    model = mod.load_model(CKPT, dev)
    rng = np.random.default_rng(0)
    if args.bench_set:
        import requests_set

        reqs = requests_set.load("bench")
        combos = [(len(c), 0 if cov is None else cov.shape[0]) for _, c, cov in reqs]
        results = {}
        for length, k in sorted(set(combos)):
            try:
                results[(length, k)] = measure(
                    model, dev, length, k, rng, n_eager=30, reps=3
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"L={length} K={k}: failed: {type(exc).__name__}: {str(exc)[:200]}"
                )
                results[(length, k)] = None
            torch.cuda.empty_cache()
        ok = [r for r in results.values() if r is not None]
        print(
            f"{len(results)} combinations, {sum(r[3] for r in ok)}/{len(ok)} bit-identical to the eager call"
        )
        per_req = [results[c] for c in combos if results[c] is not None]
        for name, idx in (
            ("eager call", 0),
            ("graph replay", 1),
            ("graph request cycle", 2),
        ):
            vals = np.array([r[idx] for r in per_req])
            by = {}
            for c, r in zip(combos, per_req):
                by.setdefault(c[0], []).append(r[idx])
            print(
                f"{name:20s} median over the {len(vals)} requests {np.median(vals):6.2f} ms  mean {vals.mean():6.2f} ms   per length: "
                + "  ".join(f"{n}: {np.median(v):.1f}" for n, v in sorted(by.items()))
            )
        return
    print(f"{'case':>10s} {'eager ms':>9s} {'replay ms':>10s} {'cycle ms':>9s}  bits")
    for case in args.cases:
        length, k = (int(a) for a in case.split(":"))
        try:
            eager, replay, cyc, same = measure(model, dev, length, k, rng)
        except Exception as exc:  # noqa: BLE001
            print(
                f"{case:>10s}  capture failed: {type(exc).__name__}: {str(exc)[:300]}"
            )
            continue
        print(
            f"{case:>10s} {eager:9.2f} {replay:10.2f} {cyc:9.2f}  {'identical' if same else 'DIFFERENT'}"
        )


if __name__ == "__main__":
    main()
