"""The CPU backend's native helper: the model's big products on two pinned OpenMP teams (twice the hardware threads).

    sp = two_team_split.load()          # None when it cannot run here (no SMT, not Linux, no compiler, build error)
    sp.linear(x2d, w, out)         # out = x @ w.T, same bits as F.linear (MKL's bits do not depend on column cuts)
    with sp.pinned(): ...          # the calling thread sits on its hardware thread while a forecast runs

The extension is built once with the compiler PyTorch finds (g++ and ninja) and cached by PyTorch. Every product shape is
compared with the plain product before it is used (`verify`), and the split has to win a timing test at load (`calibrate`).
Environment: BASIN_CPU_SPLIT=0 turns it off.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_EXT = None


def _topology(nthreads: int):
    """The (first, second) hardware thread of each of the first `nthreads` cores the process may use, or None."""
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_getaffinity"):
        return None
    allowed = (
        set(range(os.cpu_count()))
        if os.environ.get("BASIN_CPU_SPLIT_FORCE") == "1"
        else os.sched_getaffinity(0)
    )
    cores = set()
    for cpu in sorted(allowed):
        try:
            sib = (
                Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
                .read_text()
                .strip()
            )
        except OSError:
            return None
        cpus = []
        for part in sib.split(","):
            if "-" in part:
                a, b = part.split("-")
                cpus += list(range(int(a), int(b) + 1))
            else:
                cpus.append(int(part))
        cores.add(tuple(sorted(cpus)))
    pairs = sorted(c for c in cores if len(c) == 2 and all(x in allowed for x in c))
    if len(pairs) < nthreads:
        return None
    return pairs[:nthreads]


class Split:
    def __init__(self, ext, nthreads: int, main_masks):
        self.ext = ext
        self.nthreads = nthreads
        self.main_mask = list(main_masks[0])
        self.pin = True
        self.cut = {}  # N -> first column of the helper's half
        self.min_rows = 24
        self.min_cols = 256

    @contextlib.contextmanager
    def pinned(self):
        """The calling thread on its hardware thread (undone afterwards): without it the scheduler may put it on a
        hardware thread a team member sits on."""
        if not self.pin:
            yield
            return
        self.ext.enter(self.main_mask)
        try:
            yield
        finally:
            self.ext.leave()

    def cut_for(self, n: int) -> int:
        c = self.cut.get(n)
        if c is None:
            c = int(round(n / 2 / 32)) * 32
            c = c if 0 < c < n else 0
            self.cut[n] = c
        return c

    def linear(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        self.ext.split_linear(x, w, out, self.cut_for(w.shape[0]))

    def usable(self, rows: int, n: int) -> bool:
        return rows >= self.min_rows and n >= self.min_cols

    def verify(
        self, k: int, n: int, rows=(24, 25, 47, 64, 100, 184, 230, 301, 512, 997)
    ) -> bool:
        """Split product == plain product bit for bit, for these row counts (random data, seeded)."""
        g = torch.Generator().manual_seed(k * 7919 + n)
        w = torch.randn(n, k, generator=g) * 0.05
        for m in rows:
            x = torch.randn(m, k, generator=g) * 2.0
            out = torch.empty(m, n)
            with self.pinned():
                self.linear(x, w, out)
            if not torch.equal(out.view(torch.int32), F.linear(x, w).view(torch.int32)):
                return False
        return True

    def calibrate(self, k: int = 384, n: int = 1152, m: int = 184) -> float:
        """Speed-up of the split over the plain product on a typical product (median of 3 attempts)."""
        x = torch.randn(m, k)
        w = torch.randn(n, k) * 0.05
        out = torch.empty(m, n)
        ratios = []
        with self.pinned():
            for _ in range(3):
                for _ in range(10):
                    self.linear(x, w, out)
                    F.linear(x, w)
                t = []
                for f in (lambda: F.linear(x, w), lambda: self.linear(x, w, out)):
                    ts = []
                    for _ in range(60):
                        t0 = time.perf_counter()
                        f()
                        ts.append(time.perf_counter() - t0)
                    t.append(float(np.median(ts)))
                ratios.append(t[0] / t[1])
        return float(np.median(ratios))


def _build():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
        _EXT = load(
            name="basin_cpu_split",
            sources=[str(HERE / "two_team_split.cpp")],
            extra_cflags=["-O2", "-fopenmp"],
            extra_ldflags=["-fopenmp"],
            verbose=False,
        )
    return _EXT


def load(nthreads: int | None = None, min_speedup: float = 1.15, log=None):
    """The helper, started and checked, or None (the plain products then run as before)."""
    say = log or (lambda *_: None)
    if os.environ.get("BASIN_CPU_SPLIT", "1") == "0":
        return None
    if os.environ.get("BASIN_CPU_SPLIT_FORCE") != "1" and any(
        k in os.environ
        for k in ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY")
    ):
        say("cpu split off: OpenMP thread binding is set in the environment")
        return None
    min_speedup = float(os.environ.get("BASIN_CPU_SPLIT_MIN", min_speedup))
    n = nthreads or torch.get_num_threads()
    topo = _topology(n)
    if topo is None:
        say("cpu split off: no pairs of hardware threads per core to use")
        return None
    try:
        ext = _build()
    except Exception as err:  # no compiler, no ninja, read-only cache, ...
        say(f"cpu split off: the extension does not build ({type(err).__name__})")
        return None
    pin = os.environ.get("BASIN_CPU_SPLIT_PIN", "pair")
    if (
        pin == "pair"
    ):  # both threads of a core allowed for the member of either team: the scheduler pairs them up
        main_masks = helper_masks = [list(p) for p in topo]
    elif (
        pin == "single"
    ):  # a team on the first thread of every core, the other on the second
        main_masks, helper_masks = [[p[0]] for p in topo], [[p[1]] for p in topo]
    else:
        main_masks = helper_masks = []
    ext.start(n, main_masks, helper_masks)
    sp = Split(ext, n, [list(p) for p in topo])
    sp.pin = pin != "none"
    if not all(
        sp.verify(k, nn) for k, nn in ((384, 1984), (384, 1152), (384, 384), (992, 384))
    ):
        say("cpu split off: a split product differs from the plain product")
        ext.stop()
        return None
    speedup = sp.calibrate()
    if speedup < min_speedup:
        say(f"cpu split off: only x{speedup:.2f} on a typical product")
        ext.stop()
        return None
    say(f"cpu split on: x{speedup:.2f} on a typical product")
    return sp
