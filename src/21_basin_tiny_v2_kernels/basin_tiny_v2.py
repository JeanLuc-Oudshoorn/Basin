"""Basin-Tiny (29.8M): one model, one entry point, the fastest implementation this machine can run.

    from basin_tiny_v2 import load_model

    model = load_model("path/to/basin-tiny")          # a release folder (config.json + model.safetensors) or the .pt checkpoint
    quantiles = model.forecast(context, covariates)   # (9, 112): quantiles 0.1 ... 0.9 of the next 112 steps
    model.backend                                     # "full", "graph", "triton" or "pytorch"

`context` is a 1-D float array (NaN = missing), `covariates` a (K, L) float array on the same time axis, or None.

The implementations hold the same weights and give the same forecasts, bit for bit, as plain PyTorch on the device they run on
(the float32 matrix products are the cuBLAS calls of plain PyTorch, and everything the kernels add is IEEE arithmetic):

* ``full``: generated Triton kernels for the element-wise work, replayed from CUDA graphs, one graph per request shape
  (`basin_tiny_v2_full.py`). NVIDIA GPU, Linux / WSL2.
* ``graph``: the operations of plain PyTorch, exactly as the model issues them, replayed from CUDA graphs, one graph per request shape
  (`basin_tiny_v2_graph.py`). No generated kernel: only PyTorch with CUDA (no Triton needed).
* ``triton``: the generated Triton kernels and the cuBLAS and attention calls of PyTorch, launched one by one
  (`basin_tiny_v2_triton.py`). Slower than ``graph``, so ``auto`` does not use it.
* ``pytorch``: plain PyTorch operations (`basin_tiny_v2_pytorch.py`). CPU or GPU, any operating system.

On a CPU only ``pytorch`` exists: on this model the matrix products of one forecast (60 to 70% of the time) are MKL calls that no
other arrangement of the same arithmetic beats (see `FULL_LOG.md`, section CPU). The last bits of a CPU forecast, plain PyTorch's and the
research code's included, depend on the number of threads PyTorch uses (`silu`, `sigmoid` and `softmax` are cut into one chunk per
thread, and a chunk's vectorised body and scalar tail round differently); the implementation gives the bits of plain PyTorch at the same
number of threads.

``backend="auto"`` (the default) takes the first of full, graph, pytorch that loads and passes the start-up check. The check forecasts
six synthetic requests (short and long histories, a history longer than the model reads, 0 to 5 covariates, gaps) with the chosen
implementation, four times each (the first call of a shape builds its caches, the second compiles the plan and records the graph, the
third and fourth replay them), and with plain PyTorch on the same device, and requires the same bits; the fast implementations must also
have used their fast path (fused kernels, a recorded graph). A failed import, an error or a failed check moves on to the next
implementation, with a warning. On top of that, every new request shape is checked on its own: the Triton implementation compares the
plan of a shape with the plain-PyTorch forward before it uses it (on two inputs, bit for bit; a shape whose fused plan differs is
replayed without fusion, and one whose replay differs runs plain PyTorch), and the graph implementations compare the first replay of
every graph with the eager run of the same request.

CUDA graphs cannot be shipped: a graph holds addresses in the memory of the process that recorded it. A shape is recorded on its second
request (about 0.4 s once its kernels are compiled; `warmup` does it ahead of time for the shapes you name) and kept in GPU memory.
The generated Triton kernels (``full``, ``triton``) are cached on disk (``~/.cache/basin_tiny_v2/kernels``, or the folder in the
environment variable ``BASIN_KERNEL_DIR``, and Triton's own cache in ``~/.triton/cache``), so only the first start on a machine compiles
them.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import warnings
from pathlib import Path

# generated kernels go to the user's cache (the folder of a downloaded model may be read-only or shared); set before the kernel modules load
os.environ.setdefault(
    "BASIN_KERNEL_DIR", str(Path.home() / ".cache" / "basin_tiny_v2" / "kernels")
)

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import basin_tiny_v2_pytorch as pt  # noqa: E402

BACKENDS = ("full", "graph", "triton", "pytorch")
AUTO_ORDER = (
    "full",
    "graph",
    "pytorch",
)  # what `auto` tries on a GPU (`triton`, the same kernels launched one by one, is slower than `graph`)
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
HORIZON = 112
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
MODEL_VERSION = "v9-tiny-v2"  # the architecture of the released checkpoint

# The start-up check: (history length, number of covariates, gaps). 2,100 is longer than the 2,048 points the model reads.
CHECK_REQUESTS = (
    (96, 0, False),
    (128, 2, True),
    (300, 0, True),
    (513, 3, False),
    (1100, 1, False),
    (2100, 5, True),
)
CHECK_CALLS = 4  # the first call builds the caches, the second compiles and records, the others replay


# ---------------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------------
def read_weights(path) -> tuple[dict, dict]:
    """(config, state dict) of a release folder (config.json + model.safetensors) or of the training checkpoint (.pt)."""
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file

        config = json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))
        version = config.pop("model_version", None)
        state = load_file(str(path / WEIGHTS_FILE))
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)  # nosec B614 - this project's own checkpoint
        version = MODEL_VERSION
        valid = {f.name for f in dataclasses.fields(pt.BasinTinyV2Config)}
        config = {k: v for k, v in ckpt["config"].items() if k in valid}
        state = ckpt.get("ema_state_dict") or ckpt["state_dict"]
    if version not in (None, MODEL_VERSION):
        raise ValueError(
            f"{path}: model version {version!r}, this code runs {MODEL_VERSION!r}"
        )
    return config, state


def make_config(config: dict) -> pt.BasinTinyV2Config:
    """BasinTinyV2Config from a configuration read from JSON (lists back to the tuples of the dataclass)."""
    names = {f.name for f in dataclasses.fields(pt.BasinTinyV2Config)}
    values = {}
    for name, value in config.items():
        if name not in names:
            raise ValueError(f"unknown configuration field {name!r}")
        values[name] = tuple(value) if isinstance(value, list) else value
    return pt.BasinTinyV2Config(**values)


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
        import basin_tiny_v2_full as module
    elif backend == "triton":
        import basin_tiny_v2_triton as module
    elif backend == "graph":
        import basin_tiny_v2_graph as module
    elif backend == "pytorch":
        module = pt
    else:
        raise ValueError(f"backend {backend!r}: one of {BACKENDS} or 'auto'")
    return module


def _build(backend: str, cfg: pt.BasinTinyV2Config, state: dict, device: torch.device):
    """(model, forecast function) of one implementation, loaded with the weights and prepared for `device`."""
    module = _module(backend)
    cls = {
        "full": getattr(module, "BasinTinyV2Full", None),
        "graph": getattr(module, "BasinTinyV2Graph", None),
        "triton": getattr(module, "BasinTinyV2Triton", None),
        "pytorch": pt.BasinTinyV2,
    }[backend]
    with pt._skip_weight_init():
        model = cls(cfg)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    model.prepare(device)
    if backend != "pytorch" and not getattr(model, "_triton", False):
        raise RuntimeError(f"the {backend} implementation needs an NVIDIA GPU")
    if backend in ("full", "graph"):
        import atexit
        import weakref

        # the graphs are dropped together, before the interpreter tears the CUDA context down
        atexit.register(
            lambda ref=weakref.ref(model): ref() is not None and ref().clear_graphs()
        )
    return model, module.forecast_one


def _reference(model, cfg: pt.BasinTinyV2Config, device: torch.device):
    """A plain-PyTorch model on the very weights of `model` (shared, not copied): what the start-up check compares with."""
    with pt._skip_weight_init():
        ref = pt.BasinTinyV2(cfg)
    ref.load_state_dict(model.state_dict(), assign=True)
    ref = ref.to(device).eval()
    ref.prepare(device)
    return ref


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


def self_check(
    forecast, model, reference, ref_model, device, requests=None, calls=None
) -> dict:
    """Forecast the check requests with an implementation (`CHECK_CALLS` times each) and with plain PyTorch on the same device and
    require the same bits. A report {"passed", "requests", "failed": [(length, covariates), ...]}."""
    failed = []
    requests = CHECK_REQUESTS if requests is None else requests
    calls = CHECK_CALLS if calls is None else calls
    for i, (length, k, gaps) in enumerate(requests):
        ctx, cov = _check_request(length, k, gaps, seed=20261227 + i)
        want = reference(
            ref_model, device, ctx.copy(), None if cov is None else cov.copy()
        )
        ok = True
        for _ in range(calls):
            got = forecast(
                model, device, ctx.copy(), None if cov is None else cov.copy()
            )
            ok = ok and _same_bits(got, want)
        if not ok:
            failed.append((length, k))
    return {"passed": not failed, "requests": len(requests), "failed": failed}


def _fast_path_used(backend: str, model) -> str | None:
    """None if the implementation ran its fast path in the check, else why it did not (then the next one is as fast)."""
    plans = list(getattr(model, "compile_log", []))
    if backend in ("full", "triton") and "fused" not in plans:
        return f"no request shape ran with fused kernels (plans: {sorted(set(plans)) or 'none'})"
    if backend in ("full", "graph"):
        stats = getattr(model, "graph_stats", {})
        if not stats.get("replays"):
            return f"no request shape ran from a CUDA graph ({getattr(model, 'graph_failures', {})})"
    return None


# ---------------------------------------------------------------------------------------------------------
# The model a user loads
# ---------------------------------------------------------------------------------------------------------
class BasinTinyV2Forecaster:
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
        return f"BasinTinyV2Forecaster(backend={self.backend!r}, device={str(self.device)!r})"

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
        """Compile the plans and record the graphs of these request shapes now instead of on their first requests (the `full` and
        `triton` implementations take three requests to get a shape ready). `lengths`: history lengths, `covariates`: numbers of
        covariates."""
        for length in lengths:
            for k in covariates:
                ctx, cov = _check_request(
                    int(length), int(k), False, seed=int(length) * 7 + int(k)
                )
                for _ in range(3):
                    self.forecast(ctx, cov)


def _as_float32(a) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def load_model(
    path, device=None, backend: str = "auto", check: bool = True
) -> BasinTinyV2Forecaster:
    """Load Basin-Tiny from a release folder or a training checkpoint.

    device: "cuda", "cpu" or a torch.device; default the GPU when there is one.
    backend: "auto" (the fastest implementation that loads and passes the start-up check), or "full", "graph", "triton", "pytorch".
    check: run the start-up check (recommended; the first start on a machine compiles the Triton kernels, 25 to 70 s)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    config, state = read_weights(path)
    cfg = make_config(config)
    cfg.check_supported()
    if backend == "auto":
        order = AUTO_ORDER if device.type == "cuda" else ("pytorch",)
    else:
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}: one of {BACKENDS} or 'auto'")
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
            try:
                if ref is None:
                    ref = _reference(model, cfg, device)
                report = self_check(forecast_fn, model, pt.forecast_one, ref, device)
                if report["passed"]:
                    slow = _fast_path_used(name, model)
                    if slow is not None:
                        report = {**report, "passed": False, "slow": slow}
            except Exception as exc:  # noqa: BLE001
                report = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            if not report["passed"] and (backend == "auto" or "slow" not in report):
                tried.append((name, f"start-up check failed: {report}"))
                _release(model)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
        if tried and backend == "auto" and device.type == "cuda":
            warnings.warn(
                f"Basin-Tiny runs the {name!r} implementation; not used: {tried}",
                stacklevel=2,
            )
        del ref
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return BasinTinyV2Forecaster(name, model, forecast_fn, device, report, tried)
    raise RuntimeError(f"no Basin-Tiny implementation could be used: {tried}")


def forecast_one(
    model: BasinTinyV2Forecaster, device, ctx: np.ndarray, cov: np.ndarray | None
) -> np.ndarray:
    """The interface of the implementation files (`load_model(path, device)`, `forecast_one(model, device, ctx, cov)`), so that
    their test tools (parity.py, full_eval.py, fuzz.py, edge_cases.py, bench_latency.py) run on this entry point too."""
    return model._forecast(model.model, model.device, ctx, cov)


def predict_batch(model: BasinTinyV2Forecaster, *args, **kwargs):
    """`predict_batch` of the chosen implementation (batched calls, before the guard)."""
    return _module(model.backend).predict_batch(model.model, *args, **kwargs)


def _release(model):
    clear = getattr(model, "clear_graphs", None)
    if clear is not None:
        try:
            clear()
        except Exception:  # noqa: BLE001  # nosec B110 - only freeing memory of a model that is not used
            pass
