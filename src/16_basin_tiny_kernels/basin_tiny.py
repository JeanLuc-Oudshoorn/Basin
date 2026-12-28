"""Basin-Tiny: one model, one entry point, the fastest implementation this machine can run.

    from basin_tiny import load_model

    model = load_model("path/to/basin-tiny")          # a release folder (config.json + model.safetensors) or the .pt checkpoint
    quantiles = model.forecast(context, covariates)   # (9, 112): quantiles 0.1 ... 0.9 of the next 112 steps
    model.backend                                     # "full", "triton", "pytorch" or (on a CPU) "pytorch-split"

`context` is a 1-D float array (NaN = missing), `covariates` a (K, L) float array on the same time axis, or None.

The three implementations hold the same weights and give the same forecasts, bit for bit, as plain PyTorch on the device they
run on: on an RTX 5070, on any other NVIDIA GPU, and on the CPU. There is no tolerance anywhere.

* ``full``: Triton kernels replayed from CUDA graphs, one graph per request shape (`basin_tiny_full.py`). NVIDIA GPU, Linux / WSL2.
* ``triton``: the same Triton kernels launched one by one (`basin_tiny_triton.py`). NVIDIA GPU, Linux / WSL2.
* ``pytorch``: plain PyTorch operations (`basin_tiny_pytorch.py`). CPU or GPU, any operating system.
* ``pytorch-split``: the same plain PyTorch on a CPU, with every large matrix product cut in two and run by two thread teams
  (`cpu_split.py`), for histories of 1,024 steps or more (shorter ones have no product large enough and run plain PyTorch). On a CPU
  whose cores run two threads each, MKL with one thread per core leaves about half of a core unused, and the second team uses it:
  2,048 steps take 10 to 20% less time. The bits are the same: each product shape is compared once with the whole product, and a
  timing at load decides whether the split pays on this CPU. ``BASIN_CPU_SPLIT=0`` turns it off.

``backend="auto"`` (the default) takes the first of these that loads and passes the start-up check. The check forecasts a fixed set of
synthetic requests (short histories that take three model calls, long ones, histories longer than the model reads, 0 to 5 covariates,
gaps) with the chosen implementation and with the plain-PyTorch pipeline on the same device, and requires the same bits. A failed
import, an error or a check that fails moves on to the next implementation (with a warning when a GPU was available). On top of that
every new request shape is checked once: the Triton kernels must give the very bits of the plain-PyTorch forward for it on this GPU,
and the graph implementation checks the first replay of every graph against the eager run of the same request (always the same bits).

Other GPU types. The Triton kernels add up in the order cuBLAS uses on the RTX 5070 and there give the bits of plain PyTorch.
Another GPU type adds up in another order (plain PyTorch itself gives other bits there), so the kernels may not match it for some or
all request shapes. The per-shape check finds out: a shape for which the kernels give other bits than plain PyTorch on that GPU runs
the plain-PyTorch forward instead, recorded as a CUDA graph as well (`model.shape_modes` counts the shapes of each kind), which is
exact by construction and about 2 to 4 times slower than the kernels but far faster than launching the operations one by one.

The GPU runs in bf16 (the precision the model was trained and evaluated in), the CPU in float32, so a forecast made on the CPU
differs slightly from the same forecast made on the GPU. On the CPU the last bits of every forecast, plain PyTorch's and the
research code's included, also depend on the number of threads PyTorch uses (`silu`, `sigmoid` and `softmax` are cut into one
chunk per thread); the implementations give the bits of plain PyTorch at the same number of threads (checked at 1, 6 and 12).

The graphs cannot be shipped: a CUDA graph holds addresses in the memory of the process that recorded it. They are recorded on
the first request of every shape (about 70 ms; `warmup` records chosen shapes ahead of time) and kept in GPU memory (about 16 MiB
per shape; when 64 shapes are held, the next new shape drops all of them together). The compiled Triton kernels are cached on
disk by Triton (``TRITON_CACHE_DIR``, by default ``~/.triton/cache``), so only the first start on a machine compiles them (30 to
50 s on an RTX 5070); every later start takes about 5 s.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import basin_tiny_pytorch as pt  # noqa: E402
import cpu_split  # noqa: E402

BACKENDS = ("full", "triton", "pytorch")
CPU_BACKENDS = ("pytorch-split", "pytorch")  # the order `auto` tries on a CPU
SPLIT_MIN_FLOPS = 200e6  # the products of a request that the split takes over (smaller ones run whole)
SPLIT_MIN_LENGTH = 1024  # shorter histories have no product that large: they run plain PyTorch, with nothing to pay for the split
SPLIT_SHAPE = (
    256,
    384,
    1984,
)  # (rows, K, columns) of the product the timing at load runs
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
HORIZON = 112
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
MODEL_VERSION = "v9"  # the architecture of the released checkpoint

# The start-up check: (history length, number of covariates, gaps). 64-128 points take the three-call path of short histories,
# 2,100 is longer than the 2,048 points the model reads.
CHECK_REQUESTS = (
    (96, 0, False),
    (128, 2, True),
    (300, 0, True),
    (513, 3, False),
    (1100, 1, False),
    (2100, 5, True),
)


# ---------------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------------
def read_weights(path) -> tuple[dict, dict]:
    """(config, state dict) of a release folder (config.json + model.safetensors) or of the training checkpoint (.pt)."""
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file

        config = json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))
        version = config.pop("model_version", MODEL_VERSION)
        state = load_file(str(path / WEIGHTS_FILE))
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)  # nosec B614 - this project's own checkpoint
        version = ckpt.get("model_version")
        config = dict(ckpt["config"])
        state = ckpt.get("ema_state_dict") or ckpt["state_dict"]
    if version != MODEL_VERSION:
        raise ValueError(
            f"{path}: model version {version!r}, this code runs {MODEL_VERSION!r}"
        )
    return config, state


def make_config(config: dict) -> pt.BasinTinyConfig:
    """BasinTinyConfig from a configuration read from JSON (lists back to the tuples of the dataclass)."""
    fields = {f.name: f for f in dataclasses.fields(pt.BasinTinyConfig)}
    values = {}
    for name, value in config.items():
        if name not in fields:
            raise ValueError(f"unknown configuration field {name!r}")
        values[name] = tuple(value) if isinstance(value, list) else value
    return pt.BasinTinyConfig(**values)


def write_release(checkpoint, folder) -> Path:
    """Write the release folder of a training checkpoint: config.json, model.safetensors (the EMA weights)."""
    from safetensors.torch import save_file

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    config, state = read_weights(checkpoint)
    (folder / CONFIG_FILE).write_text(
        json.dumps({"model_version": MODEL_VERSION, **config}, indent=1) + "\n",
        encoding="utf-8",
    )
    save_file(
        {k: v.detach().contiguous().cpu() for k, v in state.items()},
        str(folder / WEIGHTS_FILE),
    )
    return folder


# ---------------------------------------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------------------------------------
def _module(backend: str):
    if backend == "full":
        import basin_tiny_full as module
    elif backend == "triton":
        import basin_tiny_triton as module
    elif backend in ("pytorch", "pytorch-split"):
        module = pt
    else:
        raise ValueError(
            f"backend {backend!r}: one of {BACKENDS + CPU_BACKENDS[:1]} or 'auto'"
        )
    return module


def _build(
    backend: str,
    cfg: pt.BasinTinyConfig,
    state: dict,
    device: torch.device,
):
    """(model, forecast function) of one implementation, loaded with the weights and prepared for `device`."""
    module = _module(backend)
    cls = {
        "full": getattr(module, "BasinTinyFull", None),
        "triton": getattr(module, "BasinTinyTriton", None),
        "pytorch": pt.BasinTiny,
        "pytorch-split": pt.BasinTiny,
    }[backend]
    if backend == "pytorch-split":
        if device.type != "cpu":
            raise RuntimeError("pytorch-split is an implementation for CPUs")
        split = cpu_split.install(pt, SPLIT_MIN_FLOPS)
        gain, same = split.calibrate(SPLIT_SHAPE)
        if not same or gain < cpu_split.MIN_SPEEDUP:
            raise RuntimeError(
                f"splitting the products over two thread teams does not pay on this CPU (x{gain:.2f}, same bits: {same})"
            )
    model = cls(cfg).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.prepare(device)
    if backend == "pytorch-split":
        model._cpu_split = split

        def forecast_split(model_, device_, ctx, cov, _split=split):
            if len(ctx) < SPLIT_MIN_LENGTH:
                return pt.forecast_one(model_, device_, ctx, cov)
            with _split.active():
                return pt.forecast_one(model_, device_, ctx, cov)

        return model, forecast_split
    if backend != "pytorch" and not getattr(model, "tri", False):
        raise RuntimeError(f"the {backend} implementation needs an NVIDIA GPU")
    if backend == "full":
        import atexit
        import weakref

        # the graphs are dropped together, before the interpreter tears the CUDA context down
        atexit.register(
            lambda ref=weakref.ref(model): ref() is not None and ref().clear_graphs()
        )
    return model, module.forecast_one


def _check_request(length: int, covariates: int, gaps: bool, seed: int):
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)
    level = rng.normal(0, 50)
    scale = 10.0 ** rng.uniform(-2, 3)
    series = level + scale * (
        np.sin(2 * np.pi * t / rng.uniform(12, 90))
        + 0.02 * t / max(length, 1) * rng.normal()
        + 0.3 * np.cumsum(rng.normal(size=length)) / np.sqrt(length)
    )
    ctx = series.astype(np.float32)
    cov = (
        None
        if covariates == 0
        else (
            rng.normal(size=(covariates, length)).cumsum(axis=1)
            + np.sin(t / rng.uniform(5, 40, size=(covariates, 1)))
        ).astype(np.float32)
    )
    if gaps:
        holes = rng.choice(length, size=max(1, length // 20), replace=False)
        ctx[holes] = np.nan
        if cov is not None:
            cov[0, holes[: len(holes) // 2]] = np.nan
    return ctx, cov


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32)
    return a.shape == b.shape and bool(
        np.array_equal(a.view(np.uint32), b.view(np.uint32))
    )


def self_check(forecast, model, reference, ref_model, device) -> dict:
    """Forecast the check requests with an implementation (twice: the second call of a shape replays its graph) and with the
    plain-PyTorch pipeline on the same device. Passed: every forecast has the very bits of plain PyTorch's, and the two calls of
    a request the same bits. A report {"passed", "requests", "differing": [(length, covariates), ...]}."""
    differing = []
    for i, (length, k, gaps) in enumerate(CHECK_REQUESTS):
        ctx, cov = _check_request(length, k, gaps, seed=20261219 + i)
        want = reference(
            ref_model, device, ctx.copy(), None if cov is None else cov.copy()
        )
        got, again = (
            forecast(model, device, ctx.copy(), None if cov is None else cov.copy())
            for _ in range(2)
        )
        # the replay of a graph has to repeat the eager run exactly, and both have to be plain PyTorch's bits, on any GPU
        if not (_same_bits(again, got) and _same_bits(got, want)):
            differing.append((length, k))
    return {
        "passed": not differing,
        "requests": len(CHECK_REQUESTS),
        "differing": differing,
    }


# ---------------------------------------------------------------------------------------------------------
# The model a user loads
# ---------------------------------------------------------------------------------------------------------
class BasinTinyForecaster:
    """A loaded Basin-Tiny: `forecast(context, covariates)` -> quantiles (9, 112). Not thread safe: one object per thread."""

    quantile_levels = QUANTILE_LEVELS
    horizon = HORIZON

    def __init__(self, backend, model, forecast_fn, device, check, tried):
        self.backend = backend
        self.model = model
        self.device = device
        self.check = check  # the start-up check of the chosen implementation (None if it was not run)
        self.tried = tried  # [(implementation, why it was not chosen), ...]
        self._forecast = forecast_fn

    def __repr__(self):
        return f"BasinTinyForecaster(backend={self.backend!r}, device={str(self.device)!r})"

    @property
    def shape_modes(self) -> dict:
        """How many request shapes (model calls of one shape) ran so far in each way, on this GPU: "kernels" (the Triton kernels,
        which gave plain PyTorch's bits for the shape), "hybrid" (plain PyTorch with Triton stages, for shapes the layer kernels do
        not cover) or "pure" (plain PyTorch only: the kernels did not give its bits on this GPU for the shape). Every forecast has
        the bits of plain PyTorch whichever way it ran."""
        return dict(getattr(self.model, "mode_counts", {}))

    @property
    def cpu_split(self) -> dict | None:
        """On the `pytorch-split` implementation: how many products ran split / whole so far, how many shapes were verified (and
        how many rejected: they run whole), and why the second team was given up, if it was. None on the other implementations."""
        split = getattr(self.model, "_cpu_split", None)
        return None if split is None else {**split.counts, "failure": split.failure}

    def forecast(self, context, covariates=None) -> np.ndarray:
        """Quantiles 0.1 ... 0.9 of the next 112 steps, (9, 112) float32, bounded by the range of the history.

        context: 1-D array of the history (NaN = missing; the last 2,048 points are read).
        covariates: (K, L) array of other series on the same time axis (history only), or None."""
        ctx = _as_float32(context)
        if ctx.ndim != 1:
            raise ValueError(f"context must be 1-D, not of shape {ctx.shape}")
        cov = None
        if covariates is not None:
            cov = _as_float32(covariates)
            if cov.ndim == 1:
                cov = cov[None]
            if cov.ndim != 2 or cov.shape[1] != ctx.shape[0]:
                raise ValueError(
                    f"covariates must be (K, {ctx.shape[0]}), not of shape {cov.shape}"
                )
            if cov.shape[0] == 0:
                cov = None
        return self._forecast(self.model, self.device, ctx, cov)

    def warmup(self, lengths, covariates=(0,)):
        """Record the graphs of these request shapes now instead of on their first request (the `full` implementation; the
        others compile their kernels). `lengths`: history lengths, `covariates`: numbers of covariates."""
        for length in lengths:
            for k in covariates:
                ctx, cov = _check_request(
                    int(length), int(k), False, seed=int(length) * 7 + int(k)
                )
                self.forecast(ctx, cov)


def _as_float32(a) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def load_model(
    path,
    device=None,
    backend: str = "auto",
    check: bool = True,
) -> BasinTinyForecaster:
    """Load Basin-Tiny from a release folder or a training checkpoint.

    device: "cuda", "cpu" or a torch.device; default the GPU when there is one.
    backend: "auto" (the fastest implementation that loads and passes the start-up check), or "full", "triton", "pytorch",
    "pytorch-split" (CPU only).
    check: run the start-up check (recommended; it takes about a second, and compiles the Triton kernels on a first start)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    config, state = read_weights(path)
    cfg = make_config(config)
    cfg.check_supported()
    if backend == "auto":
        if device.type == "cuda":
            order = BACKENDS
        else:
            order = (
                ("pytorch",) if cpu_split.disabled_by_environment() else CPU_BACKENDS
            )
    else:
        if backend not in BACKENDS + CPU_BACKENDS[:1]:
            raise ValueError(
                f"backend {backend!r}: one of {BACKENDS + CPU_BACKENDS[:1]} or 'auto'"
            )
        order = (backend,)
    tried = []
    ref = None
    for name in order:
        try:
            model, forecast_fn = _build(name, cfg, state, device)
        except Exception as exc:  # noqa: BLE001 - a missing package, no GPU, an old driver: try the next one
            tried.append((name, f"{type(exc).__name__}: {exc}"))
            continue
        report = None
        if check and name != "pytorch":
            if ref is None:
                ref = _build("pytorch", cfg, state, device)[0]
            try:
                report = self_check(forecast_fn, model, pt.forecast_one, ref, device)
                if (
                    report["passed"]
                    and name == "pytorch-split"
                    and not model._cpu_split.counts["split"]
                ):  # the check ran, but no product was split: nothing is gained, take plain PyTorch
                    report = {**report, "passed": False, "slow": "no product ran split"}
            except Exception as exc:  # noqa: BLE001
                report = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            if not report["passed"]:
                tried.append((name, f"start-up check failed: {report}"))
                _release(model)
                continue
        if tried and backend == "auto" and device.type == "cuda":
            warnings.warn(
                f"Basin-Tiny runs the {name!r} implementation; not used: {tried}",
                stacklevel=2,
            )
        del ref
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return BasinTinyForecaster(name, model, forecast_fn, device, report, tried)
    raise RuntimeError(f"no Basin-Tiny implementation could be used: {tried}")


def forecast_one(
    model: BasinTinyForecaster, device, ctx: np.ndarray, cov: np.ndarray | None
) -> np.ndarray:
    """The interface of the three implementation files (`load_model(path, device)`, `forecast_one(model, device, ctx, cov)`), so
    that their test tools (parity.py, full_eval.py, fuzz.py, edge_cases.py, bench_latency.py) run on this entry point too."""
    return model._forecast(model.model, model.device, ctx, cov)


def predict_batch(model: BasinTinyForecaster, *args, **kwargs):
    """`predict_batch` of the chosen implementation (batched calls, before the guard)."""
    split = getattr(model.model, "_cpu_split", None)
    if split is None:
        return _module(model.backend).predict_batch(model.model, *args, **kwargs)
    with split.active():
        return pt.predict_batch(model.model, *args, **kwargs)


def _release(model):
    clear = getattr(model, "clear_graphs", None)
    if clear is not None:
        try:
            clear()
        except Exception:  # noqa: BLE001  # nosec B110 - only freeing memory of a model that is not used
            pass
