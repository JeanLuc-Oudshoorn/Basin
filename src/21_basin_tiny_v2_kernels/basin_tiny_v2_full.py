"""Basin-Tiny, third implementation level: the Triton version replayed from CUDA graphs.

A request (history in, quantiles out) is recorded once per input shape as one CUDA graph: the copy of the history from a page-locked
host buffer, every kernel of the model (the plan of `basin_tiny_v2_triton.py`: the cuBLAS and attention calls and the generated Triton
kernels), the end of the request (the mirror combination and the cumulative maximum) and the copy of the result to a page-locked host
buffer. Every later request of that shape fills the host buffer, launches the graph (one call instead of about 850 launches) and waits
for the result. A forecast is bit for bit the one of `basin_tiny_v2_triton.py` and so of the pure PyTorch version: a graph replays the very
kernels of the eager plan on the same buffers, and the first replay of every graph is compared with the eager run of the same request (a
graph that differs is not used). See `FULL_LOG.md` for the design and the measurements.

Needs an NVIDIA GPU (Linux / WSL2) and the modules of the Triton version. Requests that cannot be replayed (CPU, batches, a shape whose
capture failed) run the Triton version.

    model = load_model(ckpt_path, torch.device("cuda"))
    quantiles = forecast_one(model, device, ctx, cov)      # (9, 112), guarded by the history

Not thread safe (one model object per thread, as the Triton version).
"""

from __future__ import annotations

import atexit
import sys
import weakref
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import basin_tiny_v2_pytorch as pt  # noqa: E402
import basin_tiny_v2_triton as tri  # noqa: E402
import fuse_group  # noqa: E402
import tape  # noqa: E402

BasinTinyV2Config = pt.BasinTinyV2Config
guard_np = pt.guard_np
GUARD_REACH = pt.GUARD_REACH
_NAN = np.float32("nan")


class _Entry:
    """One request shape: its graph, the plan the graph addresses and the page-locked buffers of the request."""

    __slots__ = (
        "graph",
        "plan",
        "static_in",
        "host_in",
        "host_in_np",
        "host_out",
        "host_out_np",
        "l_pad",
        "v",
        "no_cov",
    )


class BasinTinyV2Full(tri.BasinTinyV2Triton):
    """`BasinTinyV2Triton` that answers single requests from CUDA graphs."""

    use_graphs = True
    # in a graph the head's history-only features run on a second stream beside the layers (the head's operations are put
    # together first, then split off; one launch thread cannot use a second stream, so the eager Triton model does not)
    HEAD_ORDER = "first"
    BRANCH_HEAD = True
    graph_cache = 64  # request shapes kept as graphs (about 2 to 4 MB each); when it is full the next new shape drops all of them

    def prepare(self, device: torch.device):
        super().prepare(device)
        self._graphs: OrderedDict = OrderedDict()
        self._bad: dict = {}  # keys that could not be captured -> number of attempts
        self.graph_failures: dict = {}  # key -> why its last capture failed
        self.graph_stats = {"replays": 0, "captures": 0, "fallbacks": 0, "dropped": 0}
        self._pool = None
        self._side = None
        if self._triton:
            self._pool = torch.cuda.graph_pool_handle()
            self._side = torch.cuda.Stream(device)
            # a graph addresses the arena: when a plan needs a bigger one, every graph goes first
            tape.ARENA.before_replace.append(weakref.WeakMethod(self.clear_graphs))

    # -----------------------------------------------------------------------------------------------------------
    # graphs
    # -----------------------------------------------------------------------------------------------------------
    def clear_graphs(self):
        """Drop every graph and the memory pool at once (the cache is full, or the arena is replaced, or to free the memory).

        Graphs are never dropped one at a time: destroying a graph while others live made later replays fail in the tests of
        Basin-Tiny's graph version (with the allocator's expandable segments on; the cause was not found), whereas dropping all of
        them together never did."""
        if not getattr(self, "_triton", False) or not self._graphs:
            return
        torch.cuda.synchronize()
        n = len(self._graphs)
        entries = list(self._graphs.values())
        self._graphs.clear()
        for ent in entries:  # the graphs first, then what they addressed
            ent.graph = None
        del entries
        self._pool = torch.cuda.graph_pool_handle()
        self._bad.clear()
        self.graph_stats["dropped"] += n
        torch.cuda.synchronize()

    def _key(self, ctx: np.ndarray, cov: np.ndarray | None):
        """(history length in whole patches, variates, no covariates) of a request, or None if it is not one for a graph."""
        n = ctx.shape[0]
        if (
            not self.use_graphs
            or not self._triton
            or n < 2
            or ctx.dtype != np.float32
            or ctx.ndim != 1
        ):
            return None
        if cov is not None:
            if (
                cov.dtype != np.float32
                or cov.ndim != 2
                or cov.shape[0] == 0
                or cov.shape[1] != n
            ):
                return None
        cfg = self.cfg
        l_pad = -(-min(n, cfg.max_context_patches * cfg.patch_size) // cfg.patch_size)
        l_pad *= cfg.patch_size
        v = 2 if cov is None else cov.shape[0] + 1
        return (l_pad, v, cov is None)

    @staticmethod
    def _fill(ent: _Entry, ctx: np.ndarray, cov: np.ndarray | None, max_len: int):
        """The mirror pair [+x, -x] of the request in the page-locked input buffer, left-padded with NaN to whole patches (what
        `basin_tiny_v2_pytorch.predict_batch` stages: the same values, the same negation)."""
        arr = ent.host_in_np
        n = min(ctx.shape[0], max_len)
        pad = ent.l_pad - n
        if pad:
            arr[:, :, :pad] = _NAN
        arr[0, 0, pad:] = ctx[-n:]
        if cov is None:
            arr[0, 1:, pad:] = _NAN
        else:
            arr[0, 1:, pad:] = cov[:, -n:]
        np.negative(arr[0, :, pad:], out=arr[1, :, pad:])

    def _plan_of(self, key):
        """The plan the Triton forward made for the request shape `key` (a `tape.Plan`, or the strings "warm" / "pure", or None)."""
        l_pad, v, no_cov = key
        vm = np.ones((2, v), dtype=bool)
        if no_cov:
            vm[:, 1] = False  # a request without covariates: one masked covariate row
        return self._plans.get(((2, v, l_pad), vm.tobytes()))

    def _build(self, key, ctx: np.ndarray, cov: np.ndarray | None):
        """Record the graph of a request shape (whose plan exists): run the request eagerly, capture it, compare a replay with
        the eager run. Returns the entry, or None if the shape cannot be a graph."""
        plan = self._plan_of(key)
        if not isinstance(plan, tape.Plan):
            return None
        device = next(self.parameters()).device
        l_pad, v, no_cov = key
        cfg = self.cfg
        ent = _Entry()
        ent.graph, ent.plan = None, plan
        ent.l_pad, ent.v, ent.no_cov = l_pad, v, no_cov
        ent.host_in = torch.empty((2, v, l_pad), dtype=torch.float32).pin_memory()
        ent.host_in_np = ent.host_in.numpy()
        ent.host_out = torch.empty((1, 112, 9), dtype=torch.float32).pin_memory()
        ent.host_out_np = ent.host_out.numpy()
        ent.static_in = torch.empty((2, v, l_pad), dtype=torch.float32, device=device)
        max_len = cfg.max_context_patches * cfg.patch_size

        def body():
            ent.static_in.copy_(ent.host_in, non_blocking=True)
            q2 = plan.fn(ent.static_in)[0]  # (2, 112, 9): the mirror pair
            q = 0.5 * (q2[:1] - q2[1:].flip(dims=[-1]))
            q = q.cummax(dim=-1).values
            ent.host_out.copy_(q, non_blocking=True)

        side = self._side
        cur = torch.cuda.current_stream()
        side.wait_stream(cur)
        try:
            with torch.cuda.stream(side), torch.inference_mode():
                self._fill(ent, ctx, cov, max_len)
                fuse_group.STREAM[0] = side.cuda_stream
                body()
                body()
                side.synchronize()
                eager = ent.host_out.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._pool, stream=side):
                    fuse_group.STREAM[0] = torch.cuda.current_stream().cuda_stream
                    body()
                ent.host_out.zero_()
                graph.replay()
                side.synchronize()
                same = bool(
                    torch.equal(ent.host_out.view(torch.int32), eager.view(torch.int32))
                )
        except Exception as exc:  # noqa: BLE001 - whatever stops a capture: this shape runs eagerly
            torch.cuda.synchronize()
            self.graph_failures[key] = f"{type(exc).__name__}: {str(exc)[:200]}"
            return None
        finally:
            fuse_group.STREAM[0] = (
                cur.cuda_stream
            )  # the kernels of the eager path follow the caller's stream again
            cur.wait_stream(side)
        if not same:
            self.graph_failures[key] = "the replay differs from the eager run"
            return None
        ent.host_out.copy_(eager)
        ent.graph = graph
        return ent

    def forecast_request(self, ctx: np.ndarray, cov: np.ndarray | None):
        """(9, 112) float32 guarded quantiles of one request, or None if it is not one for a graph."""
        key = self._key(ctx, cov)
        if key is None:
            return None
        ent = self._graphs.get(key)
        if ent is None:
            return None
        self._graphs.move_to_end(key)
        self._fill(ent, ctx, cov, self.cfg.max_context_patches * self.cfg.patch_size)
        ent.graph.replay()
        torch.cuda.current_stream().synchronize()
        self.graph_stats["replays"] += 1
        return pt.guard_np(ent.host_out_np[0].T.copy(), ctx)

    def record(self, ctx: np.ndarray, cov: np.ndarray | None) -> None:
        """After an eager request: record the graph of its shape if its plan exists and there is none yet."""
        key = self._key(ctx, cov)
        if key is None or key in self._graphs or self._bad.get(key, 0) >= 2:
            return
        if not isinstance(self._plan_of(key), tape.Plan):
            return
        if len(self._graphs) >= self.graph_cache:
            self.clear_graphs()
        ent = self._build(key, ctx, cov)
        if ent is None:
            self._bad[key] = self._bad.get(key, 0) + 1
            self.graph_stats["fallbacks"] += 1
            return
        self.graph_stats["captures"] += 1
        self._graphs[key] = ent


def load_model(ckpt_path, device: torch.device) -> BasinTinyV2Full:
    """The checkpoint on `device` as the graph model (the same loader as the pure version, another class)."""
    model = pt.load_model(ckpt_path, device, model_class=BasinTinyV2Full)
    if getattr(model, "_triton", False):
        # the graphs are dropped together, before the interpreter tears the CUDA context down
        atexit.register(
            lambda ref=weakref.ref(model): ref() is not None and ref().clear_graphs()
        )
    return model


predict_batch = (
    tri.predict_batch
)  # batches and requests with a variate mask run the Triton version


def forecast_one(
    model, device: torch.device, ctx: np.ndarray, cov: np.ndarray | None
) -> np.ndarray:
    """One request: ctx (L,) float32 (NaN = missing), cov (K, L) float32 or None -> guarded quantiles (9, 112)
    (`basin_tiny_v2_pytorch.forecast_one` through the graphs of this module)."""
    if cov is not None and cov.shape[0] == 0:
        cov = None
    if device.type == "cuda" and isinstance(model, BasinTinyV2Full):
        q = model.forecast_request(ctx, cov)
        if q is not None:
            return q
    q = tri.forecast_one(model, device, ctx, cov)
    if device.type == "cuda" and isinstance(model, BasinTinyV2Full):
        model.record(ctx, cov)
    return q
