"""Basin-Tiny: one model, one entry point, the fastest implementation this machine can run.

    from basin_tiny import load_model

    model = load_model("path/to/basin-tiny")          # a release folder (config.json + model.safetensors) or the .pt checkpoint
    quantiles = model.forecast(context, covariates)   # (9, 112): quantiles 0.1 ... 0.9 of the next 112 steps
    model.backend                                     # "full", "triton" or "pytorch"

`context` is a 1-D float array (NaN = missing), `covariates` a (K, L) float array on the same time axis, or None.

The three implementations hold the same weights and give the same forecasts, bit for bit, on the same device:

* ``full``: Triton kernels replayed from CUDA graphs, one graph per request shape (`basin_tiny_full.py`). NVIDIA GPU, Linux / WSL2.
* ``triton``: the same Triton kernels launched one by one (`basin_tiny_triton.py`). NVIDIA GPU, Linux / WSL2.
* ``pytorch``: plain PyTorch operations (`basin_tiny_pytorch.py`). CPU or GPU, any operating system.

``backend="auto"`` (the default) takes the first of these that loads and passes the start-up check. The check forecasts a fixed set of
synthetic requests (short histories that take three model calls, long ones, histories longer than the model reads, 0 to 5 covariates,
gaps) with the chosen implementation and with the plain-PyTorch pipeline on the same device, and requires the same bits. A failed
import, an error or a single differing bit moves on to the next implementation (with a warning when a GPU was available). On top of
that, the Triton implementation checks the first forward of every new shape against the plain-PyTorch forward, and the graph
implementation checks the first replay of every graph against the eager run of the same request; a shape that fails runs the
slower implementation.

The GPU runs in bf16 (the precision the model was trained and evaluated in), the CPU in float32, so a forecast made on the CPU
differs slightly from the same forecast made on the GPU.

The graphs cannot be shipped: a CUDA graph holds addresses in the memory of the process that recorded it. They are recorded on
the first request of every shape (about 70 ms; `warmup` records chosen shapes ahead of time) and kept in GPU memory (about 16 MiB
per shape; when 64 shapes are held, the next new shape drops all of them together). The compiled Triton kernels are cached on
disk by Triton (``TRITON_CACHE_DIR``, by default ``~/.triton/cache``), so only the first start on a machine compiles them (about
50 s on an RTX 5070). A release folder can carry those compiled kernels in ``kernel_cache/<key>`` (see `kernel_cache_key`: Triton
version, GPU architecture, CUDA version); `load_model` copies them into Triton's cache, and the first start takes about 5 s.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import basin_tiny_pytorch as pt  # noqa: E402

BACKENDS = ("full", "triton", "pytorch")
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
HORIZON = 112
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
KERNEL_CACHE = "kernel_cache"  # optional: compiled kernels per kernel_cache_key(), installed into Triton's cache at load time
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


def kernel_cache_key(device: torch.device) -> str | None:
    """The name of the compiled-kernel cache this machine can use: Triton version, GPU architecture, CUDA version (None without
    Triton). A cache built for another key is not used."""
    try:
        import triton
    except ImportError:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return f"triton-{triton.__version__}_sm{major}{minor}_cuda{torch.version.cuda}"


def triton_cache_dir() -> Path:
    """Where Triton keeps its compiled kernels (TRITON_CACHE_DIR, by default ~/.triton/cache)."""
    return Path(os.environ.get("TRITON_CACHE_DIR") or Path.home() / ".triton" / "cache")


def install_kernel_cache(folder: Path, device: torch.device) -> dict:
    """Copy the compiled kernels of `folder/kernel_cache/<key>` that are not there yet into Triton's cache, so that a first start
    does not compile them (about 50 s on an RTX 5070). Nothing happens when the folder has no cache for this machine's key."""
    key = kernel_cache_key(device)
    source = folder / KERNEL_CACHE / key if key else None
    if source is None or not source.is_dir():
        return {"key": key, "installed": 0, "found": False}
    target = triton_cache_dir()
    target.mkdir(parents=True, exist_ok=True)
    installed = 0
    for entry in source.iterdir():
        if entry.is_dir() and not (target / entry.name).exists():
            shutil.copytree(entry, target / entry.name)
            # Triton's group files list the files of a compiled kernel by absolute path: point them at the new place
            for group in (target / entry.name).glob("__grp__*.json"):
                data = json.loads(group.read_text(encoding="utf-8"))
                data["child_paths"] = {
                    name: str(target.joinpath(*Path(p).parts[-2:]))
                    for name, p in data.get("child_paths", {}).items()
                }
                group.write_text(json.dumps(data), encoding="utf-8")
            installed += 1
    return {"key": key, "installed": installed, "found": True}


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
    elif backend == "pytorch":
        module = pt
    else:
        raise ValueError(f"backend {backend!r}: one of {BACKENDS} or 'auto'")
    return module


def _build(backend: str, cfg: pt.BasinTinyConfig, state: dict, device: torch.device):
    """(model, forecast function) of one implementation, loaded with the weights and prepared for `device`."""
    module = _module(backend)
    cls = {
        "full": getattr(module, "BasinTinyFull", None),
        "triton": getattr(module, "BasinTinyTriton", None),
        "pytorch": pt.BasinTiny,
    }[backend]
    model = cls(cfg).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.prepare(device)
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
    plain-PyTorch pipeline; a report {"passed": bool, "requests": n, "differing": [(length, covariates), ...]}."""
    differing = []
    for i, (length, k, gaps) in enumerate(CHECK_REQUESTS):
        ctx, cov = _check_request(length, k, gaps, seed=20261219 + i)
        want = reference(
            ref_model, device, ctx.copy(), None if cov is None else cov.copy()
        )
        for _ in range(2):
            got = forecast(
                model, device, ctx.copy(), None if cov is None else cov.copy()
            )
            if not _same_bits(got, want):
                differing.append((length, k))
                break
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
        self.kernel_cache = (
            None  # what load_model installed from the release folder's kernel cache
        )
        self._forecast = forecast_fn

    def __repr__(self):
        return f"BasinTinyForecaster(backend={self.backend!r}, device={str(self.device)!r})"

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
    path, device=None, backend: str = "auto", check: bool = True
) -> BasinTinyForecaster:
    """Load Basin-Tiny from a release folder or a training checkpoint.

    device: "cuda", "cpu" or a torch.device; default the GPU when there is one.
    backend: "auto" (the fastest implementation that loads and passes the start-up check), or "full", "triton", "pytorch".
    check: run the start-up check (recommended; it takes about a second, and compiles the Triton kernels on a first start)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    config, state = read_weights(path)
    cfg = make_config(config)
    cfg.check_supported()
    cache_info = None
    if device.type == "cuda" and Path(path).is_dir():
        try:
            cache_info = install_kernel_cache(Path(path), device)
        except (
            OSError
        ) as exc:  # a read-only home, a full disk: the kernels are compiled instead
            cache_info = {"error": f"{type(exc).__name__}: {exc}"}
    if backend == "auto":
        order = BACKENDS if device.type == "cuda" else ("pytorch",)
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
            if ref is None:
                ref = _build("pytorch", cfg, state, device)[0]
            try:
                report = self_check(forecast_fn, model, pt.forecast_one, ref, device)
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
        out = BasinTinyForecaster(name, model, forecast_fn, device, report, tried)
        out.kernel_cache = cache_info
        return out
    raise RuntimeError(f"no Basin-Tiny implementation could be used: {tried}")


def forecast_one(
    model: BasinTinyForecaster, device, ctx: np.ndarray, cov: np.ndarray | None
) -> np.ndarray:
    """The interface of the three implementation files (`load_model(path, device)`, `forecast_one(model, device, ctx, cov)`), so
    that their test tools (parity.py, full_eval.py, fuzz.py, edge_cases.py, bench_latency.py) run on this entry point too."""
    return model._forecast(model.model, model.device, ctx, cov)


def predict_batch(model: BasinTinyForecaster, *args, **kwargs):
    """`predict_batch` of the chosen implementation (batched calls, before the guard)."""
    return _module(model.backend).predict_batch(model.model, *args, **kwargs)


def _release(model):
    clear = getattr(model, "clear_graphs", None)
    if clear is not None:
        try:
            clear()
        except Exception:  # noqa: BLE001  # nosec B110 - only freeing memory of a model that is not used
            pass
