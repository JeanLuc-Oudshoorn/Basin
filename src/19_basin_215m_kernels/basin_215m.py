"""Basin-215M: one model, one entry point, the fastest implementation this machine can run.

    from basin_215m import load_model

    model = load_model("path/to/basin-215m")          # a release folder (config.json + model.safetensors) or the .pt checkpoint
    quantiles = model.forecast(context, covariates)   # (9, 112): quantiles 0.1 ... 0.9 of the next 112 steps
    model.backend                                     # "full", "triton", "pytorch" or (on a CPU) "pytorch-split"

`context` is a 1-D float array (NaN = missing), `covariates` a (K, L) float array on the same time axis, or None.

The three implementations hold the same weights and give the same forecasts, bit for bit, as plain PyTorch on the device they run on
(the float32 matrix products are the cuBLAS calls of plain PyTorch, and everything the kernels add is IEEE arithmetic):

* ``full``: the Triton version replayed from CUDA graphs, one graph per request shape (`basin_215m_full.py`). NVIDIA GPU, Linux / WSL2.
* ``triton``: generated Triton kernels for the element-wise work, the cuBLAS and attention calls of PyTorch for the rest, launched one
  by one (`basin_215m_triton.py`). NVIDIA GPU, Linux / WSL2.
* ``pytorch``: plain PyTorch operations (`basin_215m_pytorch.py`). CPU or GPU, any operating system.
* ``pytorch-split``: the same plain PyTorch on a CPU, with every large matrix product cut in two and run by two thread teams
  (`cpu_split.py`). On a CPU whose cores run two threads each, MKL with one thread per core leaves about half of a core unused, and the
  second team uses it: a forecast takes about 20% less time (25% on long histories). The bits are the same: each product shape is
  compared once with the whole product, and a timing at load decides whether the split pays on this CPU. ``BASIN_CPU_SPLIT=0`` turns
  it off.

On a CPU the last bits of every forecast, plain PyTorch's and the research code's included, depend on the number of threads PyTorch uses
(`silu`, `sigmoid` and `softmax` are cut into one chunk per thread, and a chunk's vectorised body and scalar tail round
differently); the implementations give the bits of plain PyTorch at the same number of threads (checked at 1, 6 and 12).

``backend="auto"`` (the default) takes the first of these that loads and passes the start-up check. The check forecasts six synthetic
requests (short and long histories, a history longer than the model reads, 0 to 5 covariates, gaps) with the chosen implementation,
four times each (the first call of a shape builds its caches, the second compiles the plan and records the graph, the third and fourth
replay them), and with plain PyTorch on the same device, and requires the same bits; the fast implementations must also have used their
fast path (fused kernels, a recorded graph). A failed import, an error or a failed check moves on to the next implementation, with a
warning when a GPU was available. On top of that, every new request shape is checked on its own: the Triton implementation compares the
plan of a shape with the plain-PyTorch forward before it uses it (on two inputs, bit for bit; a shape whose fused plan differs is
replayed without fusion, and one whose replay differs runs plain PyTorch), and the graph implementation compares the first replay of
every graph with the eager run of the same request.

CUDA graphs cannot be shipped: a graph holds addresses in the memory of the process that recorded it. A shape is recorded on its second
request (about 0.4 s once its kernels are compiled; `warmup` does it ahead of time for the shapes you name) and kept in GPU memory.
The generated Triton kernels are cached on disk (``~/.cache/basin_215m/kernels``, or the folder in the environment variable
``BASIN_KERNEL_DIR``, and Triton's own cache in ``~/.triton/cache``), so only the first start on a machine compiles them (25 to 70 s).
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
    "BASIN_KERNEL_DIR", str(Path.home() / ".cache" / "basin_215m" / "kernels")
)

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import basin_215m_pytorch as pt  # noqa: E402
import cpu_split  # noqa: E402

BACKENDS = ("full", "triton", "pytorch")
CPU_BACKENDS = ("pytorch-split", "pytorch")  # the order `auto` tries on a CPU
SPLIT_MIN_FLOPS = 100e6  # the products the split takes over (smaller ones run whole)
SPLIT_SHAPE = (
    512,
    896,
    5120,
)  # (rows, K, columns) of the product the timing at load runs
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
HORIZON = 112
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
MODEL_VERSION = "v9-215m"  # the architecture of the released checkpoint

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
# On a CPU every forecast takes up to seconds, so the check of the split implementation is shorter: the first call of a shape verifies
# its products against the whole ones, the second one uses the split.
CPU_CHECK_REQUESTS = ((128, 2, True), (513, 3, False), (2100, 5, True))
CPU_CHECK_CALLS = 2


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
        valid = {f.name for f in dataclasses.fields(pt.Basin215MConfig)}
        config = {k: v for k, v in ckpt["config"].items() if k in valid}
        state = ckpt.get("ema_state_dict") or ckpt["state_dict"]
    if version not in (None, MODEL_VERSION):
        raise ValueError(
            f"{path}: model version {version!r}, this code runs {MODEL_VERSION!r}"
        )
    return config, state


def make_config(config: dict) -> pt.Basin215MConfig:
    """Basin215MConfig from a configuration read from JSON (lists back to the tuples of the dataclass)."""
    names = {f.name for f in dataclasses.fields(pt.Basin215MConfig)}
    values = {}
    for name, value in config.items():
        if name not in names:
            raise ValueError(f"unknown configuration field {name!r}")
        values[name] = tuple(value) if isinstance(value, list) else value
    return pt.Basin215MConfig(**values)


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
        import basin_215m_full as module
    elif backend == "triton":
        import basin_215m_triton as module
    elif backend in ("pytorch", "pytorch-split"):
        module = pt
    else:
        raise ValueError(
            f"backend {backend!r}: one of {BACKENDS + CPU_BACKENDS[:1]} or 'auto'"
        )
    return module


def _build(backend: str, cfg: pt.Basin215MConfig, state: dict, device: torch.device):
    """(model, forecast function) of one implementation, loaded with the weights and prepared for `device`."""
    module = _module(backend)
    cls = {
        "full": getattr(module, "Basin215MFull", None),
        "triton": getattr(module, "Basin215MTriton", None),
        "pytorch": pt.Basin215M,
        "pytorch-split": pt.Basin215M,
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
    with pt._skip_weight_init():
        model = cls(cfg)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    model.prepare(device)
    if backend == "pytorch-split":
        model._cpu_split = split

        def forecast_split(model_, device_, ctx, cov, _split=split):
            with _split.active():
                return pt.forecast_one(model_, device_, ctx, cov)

        return model, forecast_split
    if backend != "pytorch" and not getattr(model, "_triton", False):
        raise RuntimeError(f"the {backend} implementation needs an NVIDIA GPU")
    if backend == "full":
        import atexit
        import weakref

        # the graphs are dropped together, before the interpreter tears the CUDA context down
        atexit.register(
            lambda ref=weakref.ref(model): ref() is not None and ref().clear_graphs()
        )
    return model, module.forecast_one


def _reference(model, cfg: pt.Basin215MConfig, device: torch.device):
    """A plain-PyTorch model on the very weights of `model` (shared, not copied): what the start-up check compares with."""
    with pt._skip_weight_init():
        ref = pt.Basin215M(cfg)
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
    if backend == "pytorch-split":
        if not model._cpu_split.counts["split"]:
            return "no product ran split"
        return None
    plans = list(getattr(model, "compile_log", []))
    if backend in ("full", "triton") and "fused" not in plans:
        return f"no request shape ran with fused kernels (plans: {sorted(set(plans)) or 'none'})"
    if backend == "full":
        stats = getattr(model, "graph_stats", {})
        if not stats.get("replays"):
            return f"no request shape ran from a CUDA graph ({getattr(model, 'graph_failures', {})})"
    return None


# ---------------------------------------------------------------------------------------------------------
# The model a user loads
# ---------------------------------------------------------------------------------------------------------
class Basin215Forecaster:
    """A loaded Basin-215M: `forecast(context, covariates)` -> quantiles (9, 112). Not thread safe: one object per thread."""

    quantile_levels = QUANTILE_LEVELS
    horizon = HORIZON

    def __init__(self, backend, model, forecast_fn, device, check, tried):
        self.backend = backend
        self.model = model
        self.device = device
        self.check = check  # the start-up check of the chosen implementation (None if it was not run)
        self.tried = tried  # [(implementation, why it was not chosen), ...]
        self._forecast = forecast_fn

    @property
    def cpu_split(self) -> dict | None:
        """On the `pytorch-split` implementation: how many products ran split / whole so far, how many shapes were verified (and
        how many rejected: they run whole), and why the second team was given up, if it was. None on the other implementations."""
        split = getattr(self.model, "_cpu_split", None)
        return None if split is None else {**split.counts, "failure": split.failure}

    def __repr__(self):
        return (
            f"Basin215Forecaster(backend={self.backend!r}, device={str(self.device)!r})"
        )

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
) -> Basin215Forecaster:
    """Load Basin-215M from a release folder or a training checkpoint.

    device: "cuda", "cpu" or a torch.device; default the GPU when there is one.
    backend: "auto" (the fastest implementation that loads and passes the start-up check), or "full", "triton", "pytorch",
    "pytorch-split" (CPU only).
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
            try:
                if ref is None:
                    ref = _reference(model, cfg, device)
                on_cpu = name == "pytorch-split"
                report = self_check(
                    forecast_fn,
                    model,
                    pt.forecast_one,
                    ref,
                    device,
                    CPU_CHECK_REQUESTS if on_cpu else None,
                    CPU_CHECK_CALLS if on_cpu else None,
                )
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
                f"Basin-215M runs the {name!r} implementation; not used: {tried}",
                stacklevel=2,
            )
        del ref
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return Basin215Forecaster(name, model, forecast_fn, device, report, tried)
    raise RuntimeError(f"no Basin-215M implementation could be used: {tried}")


def forecast_one(
    model: Basin215Forecaster, device, ctx: np.ndarray, cov: np.ndarray | None
) -> np.ndarray:
    """The interface of the implementation files (`load_model(path, device)`, `forecast_one(model, device, ctx, cov)`), so that
    their test tools (parity.py, full_eval.py, fuzz.py, edge_cases.py, bench_latency.py) run on this entry point too."""
    return model._forecast(model.model, model.device, ctx, cov)


def predict_batch(model: Basin215Forecaster, *args, **kwargs):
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
