"""Big float32 matrix products on a CPU, cut in two and run by two thread teams. Bit for bit the products of `F.linear`.

Why. A CPU forecast of Basin-Tiny or Basin-215M spends 60 to 85% of its time in float32 matrix products (`F.linear`, MKL). On a CPU
whose cores run two hardware threads each (SMT), MKL with one thread per core uses only about half of what the core can do: the same
product with twice the threads is up to twice as fast. Raising the thread count of the whole process is not an option, because the
number of threads decides the last bits of the forecast (the element-wise functions that use `exp` (`silu`, `sigmoid`, `softmax`) are cut into
one chunk per thread, and the vectorised body and the scalar tail of a chunk round differently), and the forecast has to stay the
one plain PyTorch gives. The bits of a product do not depend on the number of threads (MKL adds along K in one fixed order for a
shape), so this file keeps the process at its own number of threads and gives every large product a second team: the product is
cut in two at a multiple of 64 rows (or columns), one half runs here, the other half on a helper thread with its own OpenMP team
(the team size is a setting of each thread), and the halves are joined in place.

Exactness does not rest on that argument alone. The first time a shape comes up, the product is computed whole (`F.linear`, which
is what is returned) and split, and the two are compared bit for bit; the shape is split from then on only if they were equal.
Products below `min_flops` (the hand-off to the helper costs 50 to 100 us), non-contiguous or non-float32 inputs, and calls
while another thread uses the helper run whole. `calibrate` times a large product both ways, so that a CPU on which two teams do not
help (no SMT, or one thread per core already saturates it) never uses the split.

    split = cpu_split.install(module)              # module.F becomes a copy of torch.nn.functional whose `linear` is the split one
    gain, same = split.calibrate((512, 896, 5120)) # speed-up of the split over the whole product on this machine, and its bits
    with split.active():                           # the split is used only on threads inside this block
        ... module.forecast_one(...)

`BASIN_CPU_SPLIT=0` turns it off (the entry points then use plain PyTorch on the CPU).
"""

from __future__ import annotations

import os
import queue
import threading
import time
import types

import torch
from torch.nn import functional as _F

MIN_FLOPS = 100e6  # smaller products run whole
ALIGN = 64  # rows or columns at which a product is cut
MIN_SPEEDUP = 1.15  # `calibrate` has to find the split at least this much faster than the whole product
MAX_SHAPES = 4096  # remembered shapes (the verification of a shape is kept for as long as the process runs)

_state = threading.local()  # .on: True on a thread inside `active()`


def disabled_by_environment() -> bool:
    return os.environ.get("BASIN_CPU_SPLIT", "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def _part(x2: torch.Tensor, w: torch.Tensor, b, out: torch.Tensor) -> None:
    """out = x2 @ w.T (+ b), the products `F.linear` makes (mm without a bias, addmm with one)."""
    if b is None:
        torch.mm(x2, w.t(), out=out)
    else:
        torch.addmm(b, x2, w.t(), out=out)


class _Helper(threading.Thread):
    """The second team: runs the second half of a product with the same number of threads as the process has."""

    def __init__(self):
        super().__init__(name="basin-cpu-split", daemon=True)
        self.jobs: queue.SimpleQueue = queue.SimpleQueue()
        self.done: queue.SimpleQueue = queue.SimpleQueue()
        self.threads = torch.get_num_threads()
        self.start()

    def run(self):
        torch.set_num_threads(self.threads)
        with torch.inference_mode():
            while True:
                job = self.jobs.get()
                if job is None:
                    return
                try:
                    _part(*job)
                    self.done.put(None)
                except BaseException as exc:  # noqa: BLE001 - handed to the thread that waits
                    self.done.put(exc)


class _Active:
    """`with split.active():` turns the split on for the current thread, and back to what it was after."""

    __slots__ = ("_before",)

    def __enter__(self):
        self._before = getattr(_state, "on", False)
        _state.on = True

    def __exit__(self, *exc):
        _state.on = self._before
        return False


class SplitLinear:
    """A drop-in for `F.linear` that splits large float32 products over two thread teams (see the module text)."""

    def __init__(self, min_flops: float = MIN_FLOPS, align: int = ALIGN):
        self.min_flops = float(min_flops)
        self.align = int(align)
        self.helper: _Helper | None = None
        self._lock = threading.Lock()
        self._ok: dict = {}  # (rows, K, columns, has bias, cut) -> True / False once verified
        self.counts = {"split": 0, "whole": 0, "verified": 0, "rejected": 0}
        self.failure: str | None = None  # why the helper was given up, if it was
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._reset)

    def _reset(self):
        self.helper = None
        self._lock = threading.Lock()

    def active(self) -> _Active:
        return _Active()

    def _plan(self, m: int, n: int):
        a = self.align
        if m >= 4 * a:
            return ("row", max(a, (m // 2 // a) * a))
        if n >= 4 * a:
            return ("col", max(a, (n // 2 // a) * a))
        return None

    def __call__(self, x, w, b=None):
        if not getattr(_state, "on", False) or self.failure is not None:
            return _F.linear(x, w, b)
        if (
            w.dim() != 2
            or x.dim() < 2
            or x.shape[-1] != w.shape[1]
            or x.dtype is not torch.float32
            or w.dtype is not torch.float32
            or not x.is_contiguous()
            or x.device.type != "cpu"
            or not torch.is_inference_mode_enabled()
        ):
            return _F.linear(x, w, b)
        n, k = w.shape
        m = x.numel() // k
        if (
            2 * m * k * n < self.min_flops
            or (b is not None and (x.dim() > 3 or b.dtype is not torch.float32))
        ):  # F.linear fuses the bias into one addmm for 2-D and contiguous 3-D inputs only
            return _F.linear(x, w, b)
        plan = self._plan(m, n)
        if plan is None:
            return _F.linear(x, w, b)
        key = (m, k, n, b is not None, plan)
        ok = self._ok.get(key)
        if ok is False or not self._lock.acquire(blocking=False):
            self.counts["whole"] += 1
            return _F.linear(
                x, w, b
            )  # rejected shape, or another thread uses the helper
        try:
            if (
                ok is None
            ):  # first use of the shape: the whole product is the answer, the split must reproduce it
                want = _F.linear(x, w, b)
                got = self._run(x, w, b, plan, m, k, n)
                ok = bool(torch.equal(got.view(torch.int32), want.view(torch.int32)))
                if len(self._ok) >= MAX_SHAPES:
                    self._ok.clear()
                self._ok[key] = ok
                self.counts["verified" if ok else "rejected"] += 1
                return want
            self.counts["split"] += 1
            return self._run(x, w, b, plan, m, k, n)
        except Exception as exc:  # noqa: BLE001 - never lose a forecast to the helper
            self.failure = f"{type(exc).__name__}: {exc}"
            return _F.linear(x, w, b)
        finally:
            self._lock.release()

    def _run(self, x, w, b, plan, m, k, n) -> torch.Tensor:
        """x @ w.T (+ b) as two halves: the second one on the helper, the first one here."""
        if self.helper is None or not self.helper.is_alive():
            self.helper = _Helper()
        h = self.helper
        x2 = x.view(m, k)
        out = x.new_empty(m, n)
        kind, cut = plan
        if kind == "row":
            h.jobs.put((x2[cut:], w, b, out[cut:]))
            first = (x2[:cut], w, b, out[:cut])
        else:
            h.jobs.put((x2, w[cut:], None if b is None else b[cut:], out[:, cut:]))
            first = (x2, w[:cut], None if b is None else b[:cut], out[:, :cut])
        try:
            _part(*first)
        finally:
            try:
                err = h.done.get(timeout=120)
            except queue.Empty:
                raise RuntimeError("the helper thread did not answer") from None
        if err is not None:
            raise err
        return out.view(*x.shape[:-1], n)

    def calibrate(
        self, shape=(512, 896, 5120), reps: int = 7, attempts: int = 3
    ) -> tuple[float, bool]:
        """(time of the whole product / time of the split product, same bits) for a product of `shape` = (rows, K, columns) on
        this machine: the median over `attempts` of the ratio of the medians of `reps` timings (one disturbed attempt, which
        happens when the machine is busy for a moment, does not decide)."""
        m, k, n = shape
        g = torch.Generator().manual_seed(20261228)
        x = torch.randn(m, k, generator=g)
        w = torch.randn(n, k, generator=g) * 0.05
        plan = self._plan(m, n)
        ratios, same = [], True
        with torch.inference_mode(), self._lock:
            for _ in range(attempts):
                whole, split = [], []
                for i in range(reps + 2):
                    t = time.perf_counter()
                    want = _F.linear(x, w)
                    t_whole = time.perf_counter() - t
                    t = time.perf_counter()
                    got = self._run(x, w, None, plan, m, k, n)
                    t_split = time.perf_counter() - t
                    same = same and bool(
                        torch.equal(got.view(torch.int32), want.view(torch.int32))
                    )
                    if i >= 2:  # the first two are warm-ups
                        whole.append(t_whole)
                        split.append(t_split)
                whole.sort()
                split.sort()
                ratios.append(whole[len(whole) // 2] / split[len(split) // 2])
        ratios.sort()
        return ratios[len(ratios) // 2], same


def install(module, min_flops: float = MIN_FLOPS) -> SplitLinear:
    """Make `module.F` (the `torch.nn.functional` a pure-PyTorch model file calls) a copy whose `linear` is the split one. The split
    works only on threads inside `split.active()`, so other users of PyTorch in the process, and models of the same file that
    were not asked for it, are not touched. Installing again returns the one installed before."""
    current = getattr(module, "F", None)
    split = getattr(current, "_basin_split", None)
    if split is not None:
        split.min_flops = float(min_flops)
        return split
    if torch.get_num_threads() < 2:
        raise RuntimeError("one thread: nothing to split over")
    split = SplitLinear(min_flops)
    proxy = types.ModuleType("torch.nn.functional (Basin CPU split)")
    proxy.__dict__.update(vars(_F))
    proxy.linear = split
    proxy._basin_split = split
    module.F = proxy
    return split
