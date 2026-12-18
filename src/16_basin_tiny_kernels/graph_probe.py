"""Does the Triton forward survive CUDA-graph capture, and what does a replay cost? (A measurement, not part of the module.)

For some history lengths the forward of `basin_tiny_triton.py` is run eagerly (calibrations, self-check and scratch buffers are
created by these runs), captured into a `torch.cuda.CUDAGraph`, and replayed on new data copied into the captured input tensor. Reported:
the time of an eager forward and of a replay (both without host-device transfers), the time of a request-shaped cycle (new data
copied in, replay, result copied out and synchronised), and whether the replay returns the very bits of the eager forward.

    python graph_probe.py [--module basin_tiny_triton.py] [--batch 2] [--lengths 128 256 1024 2048]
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


def make_series(rng, b: int, v: int, length: int, dev) -> torch.Tensor:
    t = np.arange(length, dtype=np.float32)
    x = np.sin(t * 0.21)[None, None, :] * (
        1 + rng.random((b, v, 1))
    ) + 0.1 * rng.standard_normal((b, v, length))
    return torch.from_numpy(x.astype(np.float32)).to(dev)


def timeit(fn, n: int = 200, reps: int = 5) -> float:
    """Best of `reps` runs of n calls, in ms per call (synchronised at both ends)."""
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / n)
    return best * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=str(HERE / "basin_tiny_triton.py"))
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--variates", type=int, nargs="+", default=[4])
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 1024, 2048])
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    dev = torch.device("cuda")
    mod = load_module(Path(args.module), "tri_graph")
    model = mod.load_model(CKPT, dev)
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    rng = np.random.default_rng(0)
    for v in args.variates:
        for length in args.lengths:
            b = args.batch
            static_in = make_series(rng, b, v, length, dev)
            with torch.inference_mode(), amp:
                for _ in range(
                    4
                ):  # calibrations, the self-check and the scratch buffers of this shape
                    model(static_in, None)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph):
                        static_out = model(static_in, None)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"L={length} V={v}: capture failed: {type(exc).__name__}: {str(exc)[:200]}"
                    )
                    continue
                new_in = make_series(rng, b, v, length, dev)
                static_in.copy_(new_in)
                graph.replay()
                got = static_out.clone()
                ref = model(new_in.clone(), None).clone()
                same = bool(torch.equal(got.view(torch.int32), ref.view(torch.int32)))
                t_eager = timeit(lambda: model(static_in, None))
                t_graph = timeit(graph.replay)

                def cycle():
                    static_in.copy_(new_in)
                    graph.replay()
                    static_out.cpu()

                t_cycle = timeit(cycle, n=100)
                print(
                    f"L={length:5d} V={v} B={b}: eager forward {t_eager:5.2f} ms, graph replay {t_graph:5.2f} ms "
                    f"({t_eager / t_graph:3.1f}x); copy in + replay + copy out + sync {t_cycle:5.2f} ms; "
                    f"replay equals the eager forward bit for bit: {same}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
