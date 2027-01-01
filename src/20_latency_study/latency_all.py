"""One latency study for every model of the README table: CPU, GPU plain PyTorch, GPU custom kernels.

Protocol (the one of `src/15_basin_tiny/nasa_latency.py` and stage 14): every case of the NASA benchmark is one call,
batch size 1; history (and, for the models that take them, the covariates as history only) in, the 9 x 112 quantiles out
as a numpy array; the GPU is synchronised before the timer starts and after the call; the first call of every input
shape (history length, number of covariates) is made once more beforehand and not counted. The forecasts of a run over
all 4,985 cases are scored as in `eval_nasa.summarize_nasa` (nMASE, nCRPS) so that a run shows it is still the model of
the README table.

One process times one configuration (a model, a device and a variant of its code):

    python src/20_latency_study/latency_all.py --model chronos3_tiny --device cuda --config plain
    python src/20_latency_study/latency_all.py --model basin_215m --device cpu --limit 250 --out /tmp/x.json
    python src/20_latency_study/latency_all.py --list [--device cuda|cpu] [--format table|tsv]
    python src/20_latency_study/latency_all.py --summary [--dir results/latency_study] [--format md|table]

`run_all.sh` runs every configuration, one process each, in the right virtual environment, and skips the ones whose
JSON exists. Read README.md of this folder for the configurations and what each one measures.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess  # nosec B404 - nvidia-smi, powershell.exe: machine state of the run
import sys
import time
from importlib import metadata
from pathlib import Path

sys.dont_write_bytecode = True  # importing the models' code must not leave .pyc files in other folders of the repository

# Never download anything: the weights are in the project's model cache (a missing one is an error, not a download).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / ".cache/huggingface"
OUT_DIR = ROOT / "results/latency_study"
NASA_DIR = ROOT / "data/05_benchmarks/NASA_processed"
GPU_MEMORY_FRACTION = 0.4  # of the 12 GB card: never spill into shared GPU memory
HORIZON = 112
LEVELS = 9
GPU_THREADS = 4  # torch threads of a GPU run (as nasa_latency.py)
CPU_THREADS = 6  # the 6 physical cores of the Ryzen 5 7600X3D
CLASSICAL_THREADS = 1  # Holt-Winters and AutoTheta: one process, one core
NMASE_TOLERANCE = (
    0.005  # a full run whose nMASE is further from the README's is flagged
)

VENV = {
    "default": "~/projects/basin-runtime/.venv-wsl",  # torch 2.12.0+cu130, triton 3.7.0
    "t214": "~/projects/basin-torch214/.venv",  # torch 2.14.1+cu130, triton 3.8.0 (Chronos-3 only)
}


# ---------------------------------------------------------------------------------------------------------
# The models and their configurations
# ---------------------------------------------------------------------------------------------------------
# key: (label, parameters in millions, README NASA nMASE, group, family, family arguments)
MODELS = {
    "basin_tiny_v2": (
        "Basin-Tiny",
        29.8,
        0.726,
        "Tiny",
        "basin",
        {
            "module": "basin_tiny_v2",
            "src": "src/21_basin_tiny_v2_kernels",
            "release": "results/basin_tiny_v2_release/basin-tiny",
        },
    ),
    "basin_tiny": (
        "Basin-Tiny (previous version)",
        29.6,
        0.745,
        "Tiny",
        "basin",
        {
            "module": "basin_tiny",
            "src": "src/16_basin_tiny_kernels",
            "release": "results/basin_tiny_release/basin-tiny",
        },
    ),
    "timestral_28m": (
        "Timestral-28M",
        28.0,
        0.760,
        "Tiny",
        "timestral",
        {"repo": "mistralai/Timestral-28M"},
    ),
    "chronos3_tiny": (
        "Chronos-3 tiny",
        25.0,
        0.764,
        "Tiny",
        "chronos3",
        {"repo": "amazon/chronos-3-tiny"},
    ),
    "tsfm1_28m": (
        "TSFM-1-28M",
        26.9,
        0.775,
        "Tiny",
        "tsfm1",
        {"alias": "tsfm-1-28m", "folder": "tsfm-1-28m-v1"},
    ),
    "simons_25m": (
        "Simons-25M",
        25.1,
        0.779,
        "Tiny",
        "simons",
        {"repo": "abel-lab/Simons-25M"},
    ),
    "basin_215m": (
        "Basin-215M",
        214.7,
        0.713,
        "Medium",
        "basin",
        {
            "module": "basin_215m",
            "src": "src/19_basin_215m_kernels",
            "release": "results/basin_215m_release/basin-215m",
        },
    ),
    "chronos3_small": (
        "Chronos-3-small",
        156.0,
        0.732,
        "Medium",
        "chronos3",
        {"repo": "amazon/chronos-3-small"},
    ),
    "timestral_209m": (
        "Timestral-209M",
        209.0,
        0.738,
        "Medium",
        "timestral",
        {"repo": "mistralai/Timestral-209M"},
    ),
    "simons_178m": (
        "Simons-178M",
        178.0,
        0.767,
        "Medium",
        "simons",
        {"repo": "abel-lab/Simons-178M"},
    ),
    "tsfm1_224m": (
        "TSFM-1-224M",
        224.0,
        0.770,
        "Medium",
        "tsfm1",
        {"alias": "tsfm-1-224m", "folder": "tsfm-1-224m-v1"},
    ),
    "timeh2o_v1": (
        "TimeH2O-v1",
        108.8,
        0.773,
        "Medium",
        "timeh2o",
        {"repo": "h2oai/timeh2o-v1"},
    ),
    "chronos3_base": (
        "Chronos-3-base",
        473.0,
        0.726,
        "Large",
        "chronos3",
        {"repo": "amazon/chronos-3-base"},
    ),
    "simons_297m": (
        "Simons-297M",
        297.0,
        0.771,
        "Large",
        "simons",
        {"repo": "abel-lab/Simons-297M"},
    ),
    "holtwinters": ("Holt-Winters", 0.0, 1.029, "Classical", "classical", {}),
    "autotheta": ("AutoTheta", 0.0, 1.052, "Classical", "classical", {}),
}

# README median milliseconds of one forecast by (model, device, role); only to flag a run that is far from what the
# README says.
README_MS = {
    ("basin_tiny_v2", "cuda", "plain"): 16.6,
    ("basin_tiny_v2", "cuda", "custom"): 4.0,
    ("basin_tiny_v2", "cpu", "plain"): 54.1,
    ("basin_tiny", "cuda", "plain"): 22.5,
    ("basin_tiny", "cuda", "custom"): 1.3,
    ("basin_tiny", "cpu", "plain"): 70.9,
    ("basin_215m", "cuda", "plain"): 22.5,
    ("basin_215m", "cuda", "custom"): 13.0,
    ("basin_215m", "cpu", "plain"): 254.0,
    ("timestral_28m", "cuda", "plain"): 35.6,
    ("chronos3_tiny", "cuda", "plain"): 36.4,
    ("chronos3_tiny", "cuda", "custom"): 25.2,
    ("tsfm1_28m", "cuda", "plain"): 59.3,
    ("simons_25m", "cuda", "plain"): 15.2,
    ("holtwinters", "cpu", "plain"): 20.1,
    ("autotheta", "cpu", "plain"): 16.4,
}

# Cases of a CPU run: an even subset, so that a run takes about 15 minutes or less on a quiet machine (never fewer than
# 250). Chosen from the smoke test of 2026-12-28 (per-call CPU time, scaled by the 1.65 that Basin-Tiny and Basin-215M
# showed against the README on the busy machine, with a safety factor of 1.25): check the first full run of the large
# models and change a number here, or pass --limit, if a run takes much longer. None = all 4,985.
CPU_CASES = {
    "basin_tiny_v2": None,
    "basin_tiny": None,
    "basin_215m": 2000,
    "timestral_28m": None,
    "chronos3_tiny": None,
    "tsfm1_28m": 3500,
    "simons_25m": None,
    "chronos3_small": 900,
    "timestral_209m": 1500,
    "simons_178m": 3000,
    "tsfm1_224m": 800,
    "timeh2o_v1": 900,
    "chronos3_base": 250,
    "simons_297m": 1000,
    "holtwinters": None,
    "autotheta": None,
}

# Estimated seconds of a full run of a configuration (start-up, model load, warm-ups, timed calls, scoring) on a quiet
# machine, from the smoke test (per-call time x 0.75 on the GPU, x 0.6 on the CPU, because the machine was busy with
# other jobs then). Only used to order run_all.sh (fastest first) and for the README; real runs may differ by a factor
# of 1.5 either way.
EST_SECONDS: dict[str, int] = {
    "basin_tiny_v2__gpu_custom": 90,
    "basin_tiny_v2__gpu_graph": 100,
    "basin_tiny_v2__gpu_triton": 150,
    "basin_tiny_v2__gpu_plain": 330,
    "basin_tiny_v2__cpu_plain": 600,
    "basin_tiny__gpu_custom": 60,
    "basin_tiny__gpu_triton": 90,
    "simons_25m__gpu_plain": 150,
    "basin_215m__gpu_custom": 180,
    "basin_tiny__gpu_plain": 210,
    "chronos3_tiny__gpu_plain": 210,
    "chronos3_tiny__gpu_custom": 210,
    "chronos3_tiny__gpu_plain_t214": 210,
    "chronos3_tiny__gpu_kernel_t212": 210,
    "chronos3_tiny__gpu_compile": 210,
    "basin_215m__gpu_triton": 210,
    "holtwinters__cpu_plain": 210,
    "timestral_28m__gpu_plain": 240,
    "simons_25m__gpu_fp32": 240,
    "basin_215m__gpu_plain": 240,
    "simons_178m__gpu_plain": 240,
    "simons_178m__gpu_fp32": 240,
    "simons_297m__gpu_plain": 270,
    "simons_297m__gpu_fp32": 270,
    "simons_25m__cpu_plain": 300,
    "autotheta__cpu_plain": 330,
    "tsfm1_28m__gpu_plain": 360,
    "timestral_28m__cpu_plain": 390,
    "chronos3_small__gpu_plain": 420,
    "chronos3_small__gpu_custom": 420,
    "chronos3_small__gpu_plain_t214": 420,
    "chronos3_small__gpu_kernel_t212": 420,
    "basin_tiny__cpu_plain": 450,
    "basin_tiny__cpu_split": 450,
    "timestral_209m__gpu_plain": 450,
    "chronos3_small__gpu_compile": 510,
    "chronos3_base__gpu_compile": 660,
    "chronos3_tiny__cpu_plain": 690,
    "tsfm1_224m__cpu_plain": 720,
    "tsfm1_28m__cpu_plain": 750,
    "basin_215m__cpu_plain": 750,
    "basin_215m__cpu_split": 650,
    "chronos3_small__cpu_plain": 750,
    "timestral_209m__cpu_plain": 750,
    "simons_178m__cpu_plain": 750,
    "timeh2o_v1__cpu_plain": 750,
    "simons_297m__cpu_plain": 750,
    "chronos3_base__cpu_plain": 810,
    "tsfm1_28m__gpu_bf16": 900,
    "timeh2o_v1__gpu_plain": 1050,
    "tsfm1_224m__gpu_bf16": 1170,
    "chronos3_base__gpu_plain": 1170,
    "chronos3_base__gpu_custom": 1170,
    "chronos3_base__gpu_plain_t214": 1170,
    "chronos3_base__gpu_kernel_t212": 1170,
    "timeh2o_v1__gpu_no_kernel": 1200,
    "tsfm1_224m__gpu_plain": 1350,
}


class Config:
    """One thing to time: a model on a device, in a variant of its code."""

    def __init__(
        self,
        model,
        device,
        name,
        role,
        *,
        venv="default",
        options=None,
        env=None,
        default=True,
        warmup_calls=1,
        note="",
    ):
        self.model, self.device, self.name, self.role = model, device, name, role
        self.venv, self.options, self.env = venv, options or {}, env or {}
        self.default, self.warmup_calls, self.note = default, warmup_calls, note

    @property
    def id(self):
        return f"{self.model}__{'gpu' if self.device == 'cuda' else 'cpu'}_{self.name}"

    @property
    def family(self):
        return MODELS[self.model][4]

    @property
    def threads(self):
        if MODELS[self.model][3] == "Classical":
            return CLASSICAL_THREADS
        return GPU_THREADS if self.device == "cuda" else CPU_THREADS

    @property
    def cases(self):
        """Number of cases (None = all)."""
        return CPU_CASES[self.model] if self.device == "cpu" else None

    @property
    def est_seconds(self):
        return EST_SECONDS.get(self.id)


def build_registry():
    """Every configuration, in the order of the README table."""
    out = []

    def add(*args, **kwargs):
        out.append(Config(*args, **kwargs))

    for key, (_, _, _, _, family, _) in MODELS.items():
        if family == "classical":
            add(
                key,
                "cpu",
                "plain",
                "plain",
                note="one process, target only (no covariates)",
            )
            continue
        add(
            key,
            "cpu",
            "plain",
            "plain",
            options={"backend": "pytorch"} if family == "basin" else None,
            note="float32, 6 threads (the number of cases is in the cases column: all of them, or an even subset)",
        )
        if family == "basin":
            if key != "basin_tiny_v2":
                add(
                    key,
                    "cpu",
                    "split",
                    "extra",
                    options={"backend": "pytorch-split"},
                    default=False,
                    note="backend pytorch-split: large products on two thread teams (what load_model picks on a CPU with SMT)",
                )
            ready = (
                3 if key in ("basin_215m", "basin_tiny_v2") else 1
            )  # basin_215m.py: a shape takes three requests to be ready
            add(
                key,
                "cuda",
                "plain",
                "plain",
                options={"backend": "pytorch"},
                note="backend pytorch",
            )
            add(
                key,
                "cuda",
                "triton",
                "extra",
                options={"backend": "triton"},
                default=False,
                warmup_calls=ready,
                note="backend triton: generated Triton kernels, launched one by one (no CUDA graphs)",
            )
            if key == "basin_tiny_v2":
                add(
                    key,
                    "cuda",
                    "graph",
                    "extra",
                    options={"backend": "graph"},
                    default=False,
                    warmup_calls=ready,
                    note="backend graph: the operations of plain PyTorch, replayed from CUDA graphs (no generated kernel)",
                )
            add(
                key,
                "cuda",
                "custom",
                "custom",
                options={"backend": "full"},
                warmup_calls=ready,
                note="backend full: Triton kernels replayed from CUDA graphs (what load_model picks)",
            )
        elif family == "chronos3":
            add(
                key,
                "cuda",
                "plain",
                "plain",
                note="package default under torch 2.12 (no fused path)",
            )
            add(
                key,
                "cuda",
                "custom",
                "custom",
                venv="t214",
                note="package default under torch 2.14: fused rms_norm + Triton qk_finish kernel",
            )
            add(
                key,
                "cuda",
                "plain_t214",
                "extra",
                venv="t214",
                env={"CHRONOS3_FUSED": "0"},
                options={"fused": False},
                default=False,
                note="torch 2.14 with CHRONOS3_FUSED=0: the kernel off, the torch version kept",
            )
            add(
                key,
                "cuda",
                "kernel_t212",
                "extra",
                options={"fused": True},
                default=False,
                note="torch 2.12 with layers._FUSED forced on: the kernel on, the torch version kept",
            )
            add(
                key,
                "cuda",
                "compile",
                "extra",
                options={"compile": True},
                default=False,
                warmup_calls=2,
                note="torch 2.12 + Chronos3Pipeline.compile() (torch.compile of the encoder; one-row batches run eager)",
            )
        elif family == "tsfm1":
            add(
                key,
                "cuda",
                "plain",
                "plain",
                note="package default: float32, mirror average",
            )
            add(
                key,
                "cuda",
                "bf16",
                "extra",
                options={"dtype": "bfloat16"},
                default=False,
                note="package option dtype='bfloat16' (the manifest lists it as supported)",
            )
        elif family == "simons":
            add(
                key,
                "cuda",
                "plain",
                "plain",
                note="package default: float32 weights, bf16 autocast trunk on a GPU",
            )
            add(
                key,
                "cuda",
                "fp32",
                "extra",
                options={"mixed": False},
                default=False,
                note="forecast(mixed=False): everything in float32",
            )
        elif family == "timeh2o":
            add(
                key,
                "cuda",
                "plain",
                "plain",
                note="package default: float32; its own Triton refinement kernel is on by default on a GPU",
            )
            add(
                key,
                "cuda",
                "no_kernel",
                "extra",
                options={"fused": False},
                default=False,
                note="the package's own Triton refinement kernel switched off (its fallback code runs)",
            )
        else:  # timestral
            add(
                key,
                "cuda",
                "plain",
                "plain",
                note="package default: float32, no custom kernels found",
            )
    return out


REGISTRY = build_registry()


def find_config(model, device, name):
    for cfg in REGISTRY:
        if cfg.model == model and cfg.device == device and cfg.name == name:
            return cfg
    names = [c.name for c in REGISTRY if c.model == model and c.device == device]
    raise SystemExit(
        f"no configuration {model} / {device} / {name}; this model and device have {names}"
    )


# ---------------------------------------------------------------------------------------------------------
# Loading the cached models (never a download)
# ---------------------------------------------------------------------------------------------------------
def cached_snapshot(repo):
    """(revision, folder) of the snapshot of `repo` in the project's model cache: refs/main when it is there, else the
    only snapshot. A missing model is an error."""
    base = CACHE / f"models--{repo.replace('/', '--')}"
    snapshots = base / "snapshots"
    ref = base / "refs" / "main"
    if ref.is_file():
        revision = ref.read_text().strip()
        if (snapshots / revision).is_dir():
            return revision, snapshots / revision
    found = (
        sorted(p.name for p in snapshots.iterdir() if p.is_dir())
        if snapshots.is_dir()
        else []
    )
    if len(found) == 1:
        return found[0], snapshots / found[0]
    raise FileNotFoundError(
        f"{repo}: no usable snapshot in {base} ({found}); this study does not download"
    )


def version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def capture_instances(cls, name="from_pretrained"):
    """Make the classmethod `cls.<name>` also keep the objects it builds; returns that list. Used to reach the model
    inside an adapter that does not hand it out (the adapters of `fakebench_ts.models`)."""
    seen = []
    original = getattr(cls, name).__func__

    def spy(klass, *args, **kwargs):
        obj = original(klass, *args, **kwargs)
        seen.append(obj)
        return obj

    setattr(cls, name, classmethod(spy))
    return seen


def parameter_dtypes(module):
    """{dtype: millions of parameters} of a torch module: what precision the weights are really held in."""
    counts = {}
    for p in module.parameters():
        counts[str(p.dtype)] = counts.get(str(p.dtype), 0) + p.numel()
    return {k: round(v / 1e6, 3) for k, v in sorted(counts.items())}


def _fakebench():
    sys.path.insert(
        0, str(ROOT / "benchmarks/fakebench-ts/src")
    )  # only its model adapters
    from fakebench_ts import models

    return models


def _nasa_latency():
    """The harness of the earlier numbers; its builders for the classical models are used as they are."""
    sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))
    import nasa_latency

    return nasa_latency


# Each builder returns (forecast(ctx, ahead, cov) -> (9, horizon) numpy, info). `forecast.finalize()` (optional) returns
# more information once the run is over.
def build_basin(cfg):
    import importlib

    args = MODELS[cfg.model][5]
    sys.path.insert(0, str(ROOT / args["src"]))
    module = importlib.import_module(args["module"])
    started = time.perf_counter()
    loaded = module.load_model(
        ROOT / args["release"], device=cfg.device, backend=cfg.options["backend"]
    )
    load_seconds = time.perf_counter() - started
    tiny = cfg.model == "basin_tiny"

    def forecast(ctx, ahead, cov):
        return loaded.forecast(ctx, cov)

    def finalize():
        stats = getattr(loaded.model, "graph_stats", None)
        return {
            "graph_stats": {k: int(v) for k, v in stats.items()} if stats else None,
            "shape_modes": getattr(
                loaded, "shape_modes", None
            ),  # Basin-Tiny: request shapes run by kernels / plain PyTorch
        }

    forecast.finalize = finalize
    check = loaded.check or {}
    info = {
        "code": f"{args['module']}.load_model(backend={cfg.options.get('backend')!r}), {args['release']}",
        "backend": loaded.backend,
        "dtype": (
            "bf16 linear layers on a GPU (the precision it was trained in), float32 on a CPU"
            if tiny
            else "float32"
        ),
        "startup_check": json.loads(json.dumps(check, default=str)) if check else None,
        "parameter_dtypes_m": parameter_dtypes(loaded.model)
        if hasattr(loaded.model, "parameters")
        else None,
        "load_call_seconds": round(load_seconds, 2),
    }
    return forecast, info


def build_chronos3(cfg):
    fused = cfg.options.get("fused")
    if fused is False:
        os.environ["CHRONOS3_FUSED"] = (
            "0"  # the package's own switch, read when chronos.chronos3.layers is imported
        )
    import chronos
    from chronos.chronos3 import layers

    if fused is True:
        layers._FUSED = True  # forced on below torch 2.14 (the package turns the fused path on from 2.14)
    repo = MODELS[cfg.model][5]["repo"]
    revision, _ = cached_snapshot(repo)
    seen = capture_instances(chronos.Chronos3Pipeline)
    started = time.perf_counter()
    batched = _fakebench().chronos3(
        model_id=repo,
        revision=revision,
        device=cfg.device,
        batch_size=1,
        cache_dir=str(CACHE),
    )
    pipeline = seen[0]
    load_seconds = time.perf_counter() - started
    info = {
        "code": f"chronos-forecasting {version('chronos-forecasting')}, fakebench_ts.models.chronos3 (as the holdout stage)",
        "dtype": "weights held as "
        + json.dumps(parameter_dtypes(pipeline.model))
        + " (millions of parameters)",
        "parameter_dtypes_m": parameter_dtypes(pipeline.model),
        "revision": revision,
        "chronos3_fused_flag": bool(layers._FUSED),
        "load_call_seconds": round(load_seconds, 2),
    }
    if cfg.options.get("compile"):
        pipeline.compile()
        info["compile"] = (
            "Chronos3Pipeline.compile() (torch.compile of the encoder, dynamic=True)"
        )

    def forecast(ctx, ahead, cov):
        if cov is None:
            return batched([ctx], ahead)[0]
        return batched([ctx], ahead, past_covariates=cov[None])[0]

    def finalize():
        built = {str(k): v is not None for k, v in layers._QK_FINISH.items()}
        return {
            "qk_finish_kernel_built": built,
            "chronos3_fused_flag_at_end": bool(layers._FUSED),
        }

    forecast.finalize = finalize
    return forecast, info


def build_timestral(cfg):
    repo = MODELS[cfg.model][5]["repo"]
    revision, _ = cached_snapshot(repo)
    from timestral import TimestralForecaster

    seen = capture_instances(TimestralForecaster)
    started = time.perf_counter()
    batched = _fakebench().timestral(
        model_id=repo,
        revision=revision,
        device=cfg.device,
        max_context=2048,  # the history bound of the benchmark (NASA histories are at most 2,048 points)
        cache_dir=str(CACHE),
    )
    info = {
        "code": f"timestral {version('timestral')}, fakebench_ts.models.timestral (as the holdout stage)",
        "dtype": "weights held as "
        + json.dumps(parameter_dtypes(seen[0].model))
        + " (package default float32; its docstring: inference validated in float32)",
        "parameter_dtypes_m": parameter_dtypes(seen[0].model),
        "revision": revision,
        "load_call_seconds": round(time.perf_counter() - started, 2),
    }

    def forecast(ctx, ahead, cov):
        if cov is None:
            return batched([ctx], ahead)[0]
        return batched([ctx], ahead, past_covariates=cov[None])[0]

    return forecast, info


def build_tsfm1(cfg):
    import predictai_tsfm as tsfm

    args = MODELS[cfg.model][5]
    revision, snapshot = cached_snapshot("CelMind/predict-ai-tsfm-1")
    started = time.perf_counter()
    loaded = tsfm.load_model(
        args["alias"],
        checkpoint=snapshot / args["folder"],
        device=cfg.device,
        dtype=cfg.options.get("dtype"),
    )
    info = {
        "code": f"predictai-tsfm {version('predictai-tsfm')}",
        "dtype": str(loaded.dtype),
        "parameter_dtypes_m": parameter_dtypes(loaded._module),
        "mirror_average": bool(loaded.mirror_average),
        "revision": str(loaded.revision),
        "snapshot": revision,
        "load_call_seconds": round(time.perf_counter() - started, 2),
    }

    def forecast(ctx, ahead, cov):
        if cov is None:
            result = loaded.forecast(ctx, horizon=ahead)
        else:
            result = loaded.forecast_panel(
                ctx[None], horizon=ahead, past_covariates=cov
            )
        return np.asarray(
            result.quantiles[0], dtype=np.float32
        ).T  # (horizon, 9) -> (9, horizon)

    return forecast, info


def build_simons(cfg):
    import torch
    from simons import Simons

    repo = MODELS[cfg.model][5]["repo"]
    revision, snapshot = cached_snapshot(repo)
    started = time.perf_counter()
    loaded = Simons.from_pretrained(str(snapshot), device=cfg.device)
    device = torch.device(cfg.device)
    options = {k: v for k, v in cfg.options.items() if k == "mixed"}
    bf16_trunk = cfg.device == "cuda" and options.get("mixed", True)
    info = {
        "code": f"simons-forecasting {version('simons-forecasting')}",
        "dtype": (
            "float32 weights, bf16 autocast trunk on a GPU (package default: mixed=None -> True on CUDA)"
            if bf16_trunk
            else "float32"
        ),
        "parameter_dtypes_m": parameter_dtypes(loaded),
        "covariates": "further variates of one jointly forecast multivariate series (the target is read off)",
        "revision": revision,
        "load_call_seconds": round(time.perf_counter() - started, 2),
    }

    def forecast(ctx, ahead, cov):
        series = ctx[None] if cov is None else np.vstack([ctx[None], cov])
        with torch.inference_mode():
            q = loaded.forecast(
                torch.from_numpy(series)[None].to(device), horizon=ahead, **options
            )
        return (
            q[0, 0].float().cpu().numpy().T
        )  # [variates, horizon, 9] -> the target's (9, horizon)

    return forecast, info


def build_timeh2o(cfg):
    import h2ofm
    from h2ofm.timeh2o._model import scaler

    repo = MODELS[cfg.model][5]["repo"]
    revision, _ = cached_snapshot(repo)
    if cfg.options.get("fused") is False:
        scaler._can_fuse_forecast = lambda device, patch_size: (
            False
        )  # the package's own predicate, switched off
    seen = capture_instances(h2ofm.TimeH2O)
    started = time.perf_counter()
    batched = _fakebench().timeh2o(
        model_id=repo,
        revision=revision,
        device=cfg.device,
        batch_size=256,  # the package's default: rows per forward; one series gives only a few rows
        cache_dir=str(CACHE),
    )
    loaded = seen[0]
    patch_size = loaded.config.patch_size
    info = {
        "code": f"h2ofm {version('h2ofm')}, fakebench_ts.models.timeh2o (as the holdout stage)",
        "dtype": "float32 (the package: all inference uses float32 weights)",
        "parameter_dtypes_m": parameter_dtypes(loaded._pipeline.model),
        "revision": revision,
        "triton_refinement_kernel_active": bool(
            scaler._can_fuse_forecast(loaded.device, patch_size)
        ),
        "covariates": "not used (the package ignores past covariates)",
        "parameters_m": round(
            sum(p.numel() for p in loaded._pipeline.model.parameters()) / 1e6, 2
        ),
        "load_call_seconds": round(time.perf_counter() - started, 2),
    }

    def forecast(ctx, ahead, cov):
        return batched([ctx], ahead)[0]

    return forecast, info


def build_classical(cfg):
    nl = _nasa_latency()
    forecast, info = {
        "holtwinters": nl.build_holtwinters,
        "autotheta": nl.build_autotheta,
    }[cfg.model]()
    info = {
        **{("execution" if k == "device" else k): v for k, v in info.items()},
        "versions": {
            "statsforecast": version("statsforecast"),
            "statsmodels": version("statsmodels"),
        },
    }
    return forecast, info


BUILDERS = {
    "basin": build_basin,
    "chronos3": build_chronos3,
    "timestral": build_timestral,
    "tsfm1": build_tsfm1,
    "simons": build_simons,
    "timeh2o": build_timeh2o,
    "classical": build_classical,
}


# ---------------------------------------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------------------------------------
def case_inputs(case):
    """(history, covariates (K, L) or None, horizon) of one case, as nasa_latency.case_inputs."""
    length = int(case.context_length)
    values = np.asarray(case["values"], dtype=np.float32)
    count = len(case.covariates)
    past = np.asarray(case.covariate_values, dtype=np.float32).reshape(count, length)
    return (
        values[:length].copy(),
        (past.copy() if count else None),
        len(values) - length,
    )


def time_cases(forecast, cases, picks, device, warmup_calls, log):
    """Time one call per picked case. Returns (seconds per call, quantiles, report of the warm-up calls)."""
    import torch

    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    seconds = np.full(len(picks), np.nan)
    quantiles = np.full((len(picks), LEVELS, HORIZON), np.nan, dtype=np.float32)
    warmed, warm_seconds, first_call = set(), 0.0, None
    started = time.perf_counter()
    for j, index in enumerate(picks):
        ctx, cov, ahead = case_inputs(cases.iloc[index])
        shape = (len(ctx), 0 if cov is None else len(cov))
        if shape not in warmed:
            begun = time.perf_counter()
            for _ in range(warmup_calls):
                forecast(ctx.copy(), ahead, None if cov is None else cov.copy())
            sync()
            spent = time.perf_counter() - begun
            warm_seconds += spent
            first_call = spent if first_call is None else first_call
            warmed.add(shape)
        sync()
        begun = time.perf_counter()
        result = forecast(ctx, ahead, cov)
        sync()
        seconds[j] = time.perf_counter() - begun
        result = np.asarray(result, dtype=np.float32)
        if result.shape != (LEVELS, ahead):
            raise ValueError(
                f"the model returned shape {result.shape}, not {(LEVELS, ahead)} (case {index})"
            )
        quantiles[j] = result
        if (j + 1) % 500 == 0:
            log(
                f"  {j + 1}/{len(picks)}, median so far {1000 * np.median(seconds[: j + 1]):.2f} ms"
            )
    wall = time.perf_counter() - started
    return (
        seconds,
        quantiles,
        {
            "shapes": len(warmed),
            "warmup_calls_per_shape": warmup_calls,
            "warmup_seconds_total": round(warm_seconds, 2),
            "first_shape_warmup_seconds": None
            if first_call is None
            else round(first_call, 3),
            "loop_wall_seconds": round(wall, 2),
        },
    )


def summarize_nasa(cases, q, naive_df):
    """nMASE and nCRPS as `eval_nasa.summarize_nasa` (the geometric mean over the datasets of the ratio to naive)."""
    sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
    from nasa_scoring import geometric_mean, score_model

    fr = score_model(cases, q, np.zeros(len(cases)))
    groups = cases["dataset"].to_numpy()
    per_m, per_c = {}, {}
    for g in sorted(set(groups)):
        idx = np.flatnonzero(groups == g)
        mase, base = fr["mase"].to_numpy()[idx], naive_df["mase"].to_numpy()[idx]
        crps, base_c = fr["crps"].to_numpy()[idx], naive_df["crps"].to_numpy()[idx]
        ok = np.isfinite(mase) & np.isfinite(base) & (base > 0)
        per_m[g] = float(mase[ok].mean() / base[ok].mean())
        per_c[g] = float(crps[ok].mean() / base_c[ok].mean())
    return {
        "nMASE": float(geometric_mean(per_m.values())),
        "nCRPS": float(geometric_mean(per_c.values())),
        "per_dataset_nMASE": per_m,
        "per_dataset_nCRPS": per_c,
    }


def naive_scores(cases):
    sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
    from nasa_scoring import score_model

    lengths, values = cases["context_length"].to_numpy(), cases["values"].to_numpy()
    last = np.array(
        [np.asarray(v, dtype=np.float32)[:n][-1] for v, n in zip(values, lengths)]
    )
    return score_model(
        cases,
        np.repeat(np.repeat(last[:, None, None], LEVELS, axis=1), HORIZON, axis=2),
        np.zeros(len(cases)),
    )


def machine_state():
    """What else was going on: load of the Linux side, the GPU, and (best effort) the Windows host."""
    state = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "loadavg_1_5_15": list(os.getloadavg()),
    }
    try:
        gpu = subprocess.run(  # nosec B603 B607 - fixed query
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        keys = (
            "gpu_util_percent",
            "gpu_memory_used_mib",
            "sm_clock_mhz",
            "sm_clock_max_mhz",
            "gpu_temp_c",
            "power_w",
        )
        state.update(dict(zip(keys, (x.strip() for x in gpu.split(",")))))
    except Exception as exc:  # noqa: BLE001 - best effort
        state["gpu_error"] = repr(exc)
    try:
        host = subprocess.run(  # nosec B603 B607 - fixed query of the Windows host's CPU load
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        state["windows_cpu_load_percent"] = host
    except Exception:  # noqa: BLE001, S110  # nosec B110 - best effort
        pass
    return state


def peak_rss_mb():
    try:
        import resource  # Linux only

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:
        return None


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment(cfg, threads):
    import torch

    names = (
        "numpy",
        "pandas",
        "pyarrow",
        "chronos-forecasting",
        "timestral",
        "predictai-tsfm",
        "simons-forecasting",
        "h2ofm",
        "statsforecast",
        "statsmodels",
        "transformers",
        "triton",
    )
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "packages": {name: version(name) for name in names if version(name)},
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "kernel": platform.release(),
        "torch_threads": torch.get_num_threads(),
        "threads_requested": threads,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "virtualenv": os.environ.get("VIRTUAL_ENV"),
    }
    if cfg.device == "cuda" and torch.cuda.is_available():
        # (a CPU run must not create a CUDA context)
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_memory_fraction"] = GPU_MEMORY_FRACTION
    return env


def run_config(cfg, limit, out, threads, cases_dir, save_arrays=True):
    import torch

    def log(text):
        print(text, flush=True)

    state_start = machine_state()  # before the first CUDA call: the device memory then does not hold this process yet
    if cfg.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA device")
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
        torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(threads)
    if os.environ.get("OMP_NUM_THREADS") not in (None, str(threads)):
        log(
            f"warning: OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']} but {threads} threads are asked for"
        )
    sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
    from nasa_cases import load_cases

    cases, _ = load_cases(cases_dir)
    lengths = cases["context_length"].to_numpy()
    counts = np.array([len(c) for c in cases["covariates"].to_numpy()])
    n = len(cases) if limit is None else min(limit, len(cases))
    # An even subset when limited, as nasa_latency.time_model and the stage do.
    picks = (
        np.linspace(0, len(cases) - 1, n).astype(int)
        if n < len(cases)
        else np.arange(len(cases))
    )
    log(
        f"== {cfg.id}: {n} of {len(cases)} cases, {cfg.device}, {threads} threads, torch {torch.__version__}"
    )
    started = time.perf_counter()
    forecast, info = BUILDERS[cfg.family](cfg)
    built = time.perf_counter() - started
    log(
        f"  built in {built:.1f} s: {json.dumps({k: v for k, v in info.items() if k != 'code'})[:300]}"
    )
    seconds, q, warm = time_cases(
        forecast, cases, picks, cfg.device, cfg.warmup_calls, log
    )
    state_end = machine_state()
    ms = 1000 * seconds
    extra = forecast.finalize() if hasattr(forecast, "finalize") else {}
    fallbacks = getattr(getattr(forecast, "model", None), "fallbacks", None)
    if fallbacks is not None:  # AutoTheta: fits that failed and were forecast naively
        extra["fallbacks_to_naive"] = int(fallbacks)
    reference = README_MS.get((cfg.model, cfg.device, cfg.role))
    median = float(np.median(ms))
    result = {
        "id": cfg.id,
        "model": cfg.model,
        "label": MODELS[cfg.model][0],
        "parameters_m": MODELS[cfg.model][1],
        "group": MODELS[cfg.model][3],
        "device": cfg.device,
        "config": cfg.name,
        "role": cfg.role,
        "is_package_default": cfg.default,
        "note": cfg.note,
        "venv": cfg.venv,
        "cases": int(len(picks)),
        "cases_total": int(len(cases)),
        "even_subset": bool(len(picks) < len(cases)),
        "median_ms": median,
        "mean_ms": float(ms.mean()),
        "p05_ms": float(np.percentile(ms, 5)),
        "p95_ms": float(np.percentile(ms, 95)),
        "min_ms": float(ms.min()),
        "max_ms": float(ms.max()),
        "calls_over_5x_median": int((ms > 5 * median).sum()),
        "by_length_median_ms": {
            str(int(length)): float(np.median(ms[lengths[picks] == length]))
            for length in sorted(set(lengths[picks]))
        },
        "by_covariates_median_ms": {
            str(int(k)): float(np.median(ms[counts[picks] == k]))
            for k in sorted(set(counts[picks]))
        },
        "wall_seconds": round(time.perf_counter() - started, 1),
        "build_seconds": round(built, 1),
        "timing": warm,
        "readme_median_ms": reference,
        "ratio_to_readme": None if reference is None else round(median / reference, 3),
        "non_finite_values": int((~np.isfinite(q)).sum()),
        "peak_rss_mb": peak_rss_mb(),
        **{
            k: v
            for k, v in info.items()
            if k not in ("device", "config", "model", "id", "role")
        },
        **extra,
        "environment": environment(cfg, threads),
        "machine_state_start": state_start,
        "machine_state_end": state_end,
    }
    if cfg.device == "cuda":
        result["peak_gpu_allocated_mb"] = round(
            torch.cuda.max_memory_allocated() / 2**20, 1
        )
        result["peak_gpu_reserved_mb"] = round(
            torch.cuda.max_memory_reserved() / 2**20, 1
        )
        try:  # the whole footprint of the process (CUDA context, graphs, kernels) if nothing else changed GPU memory
            used = [int(st["gpu_memory_used_mib"]) for st in (state_start, state_end)]
            result["gpu_device_memory_added_mib"] = used[1] - used[0]
        except (KeyError, ValueError):
            pass
    if len(picks) == len(cases):
        scores = summarize_nasa(cases, q, naive_scores(cases))
        expected = MODELS[cfg.model][2]
        result.update(
            {
                "nMASE": scores["nMASE"],
                "nCRPS": scores["nCRPS"],
                "readme_nMASE": expected,
                "nMASE_matches_readme": bool(
                    abs(scores["nMASE"] - expected) <= NMASE_TOLERANCE
                ),
                "per_dataset_nMASE": scores["per_dataset_nMASE"],
                "per_dataset_nCRPS": scores["per_dataset_nCRPS"],
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    if save_arrays:
        np.savez_compressed(
            out.with_suffix(".npz"), picks=picks, seconds=seconds, quantiles=q
        )
    temporary = out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=1), encoding="utf-8")
    temporary.replace(out)  # written last: the JSON marks a finished configuration
    log(
        f"  median {median:.2f} ms, mean {ms.mean():.2f}, p05 {np.percentile(ms, 5):.2f}, "
        f"p95 {np.percentile(ms, 95):.2f}, wall {result['wall_seconds']} s"
        + (
            f", nMASE {result['nMASE']:.4f} (README {result['readme_nMASE']})"
            if "nMASE" in result
            else ""
        )
    )
    return result


# ---------------------------------------------------------------------------------------------------------
# Listing and summary
# ---------------------------------------------------------------------------------------------------------
def list_configs(device, fmt, out_dir):
    rows = [c for c in REGISTRY if device in (None, "all", c.device)]
    # fastest first: by the estimate when there is one, else by model size
    rows.sort(
        key=lambda c: (
            c.est_seconds if c.est_seconds is not None else 1e9,
            MODELS[c.model][1],
            c.id,
        )
    )
    for c in rows:
        cases = "all" if c.cases is None else str(c.cases)
        est = "" if c.est_seconds is None else f"{c.est_seconds:.0f}"
        if fmt == "tsv":
            print(
                "\t".join(
                    [
                        c.id,
                        c.venv,
                        c.device,
                        cases,
                        est or "0",
                        str(c.threads),
                        c.role,
                        c.model,
                        c.name,
                    ]
                )
            )
        else:
            done = "done" if (out_dir / f"{c.id}.json").is_file() else ""
            print(
                f"{c.id:36s} {c.venv:8s} {c.device:5s} {cases:>5s} {(est + ' s') if est else '':>7s}  {c.role:7s} "
                f"{'default' if c.default else 'extra  '} {done:5s} {c.note}"
            )


def summary(out_dir, fmt):
    """Median ms per model: CPU, GPU plain, GPU custom, and every other configuration."""
    results = {}
    for path in sorted(out_dir.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if "median_ms" in r:
            results.setdefault(r["model"], {})[
                (r["device"], r["config"], r["role"])
            ] = r

    def cell(r):
        if r is None:
            return "-"
        flag = "" if r.get("nMASE_matches_readme", True) else " (nMASE off!)"
        return (
            f"{r['median_ms']:.1f}" if r["median_ms"] >= 10 else f"{r['median_ms']:.2f}"
        ) + flag

    lines = []
    head = ["Model", "CPU", "GPU plain", "GPU custom", "other GPU configurations (ms)"]
    for model, (label, *_rest) in MODELS.items():
        got = results.get(model, {})

        def pick(device, role, got=got):
            return next(
                (r for (d, _n, ro), r in got.items() if d == device and ro == role),
                None,
            )

        cpu, plain, custom = (
            pick("cpu", "plain"),
            pick("cuda", "plain"),
            pick("cuda", "custom"),
        )
        others = [
            f"{n}: {cell(r)}"
            for (d, n, ro), r in sorted(got.items())
            if ro == "extra" and d == "cuda"
        ]
        cpu_text = cell(cpu) + (
            f" (n={cpu['cases']})" if cpu and cpu["even_subset"] else ""
        )
        lines.append(
            [label, cpu_text, cell(plain), cell(custom), ", ".join(others) or "-"]
        )
    if fmt == "md":
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for line in lines:
            print("| " + " | ".join(line) + " |")
    else:
        width = [max(len(str(x[i])) for x in [head, *lines]) for i in range(len(head))]
        for line in [head, *lines]:
            print("  ".join(str(x).ljust(w) for x, w in zip(line, width)))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", choices=list(MODELS), help="the model to time")
    ap.add_argument("--device", default=None, help="cuda (or gpu) or cpu")
    ap.add_argument(
        "--config",
        default="plain",
        help="variant of the model's code (see --list); default plain",
    )
    ap.add_argument(
        "--limit",
        default=None,
        help="even subset of this many cases ('all' = every case); default: all on a GPU, the model's N on a CPU",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="JSON of the run; default results/latency_study/<id>.json",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=None,
        help="torch threads (default: 4 GPU, 6 CPU, 1 classical)",
    )
    ap.add_argument(
        "--cases",
        default=str(NASA_DIR),
        help="folder with cases.parquet and prepared.json",
    )
    ap.add_argument(
        "--no-arrays",
        action="store_true",
        help="do not save the per-call times and quantiles (.npz)",
    )
    ap.add_argument("--list", action="store_true", help="list the configurations")
    ap.add_argument(
        "--format", default=None, help="--list: table or tsv; --summary: table or md"
    )
    ap.add_argument(
        "--summary", action="store_true", help="print the table of the finished runs"
    )
    ap.add_argument(
        "--dir",
        default=str(OUT_DIR),
        help="folder of the JSON files (--list, --summary)",
    )
    args = ap.parse_args()
    device = {"gpu": "cuda"}.get(args.device, args.device)
    if args.list:
        list_configs(device, args.format or "table", Path(args.dir))
        return
    if args.summary:
        summary(Path(args.dir), args.format or "table")
        return
    if not args.model or device not in ("cuda", "cpu"):
        ap.error("--model and --device (cuda or cpu) are needed")
    cfg = find_config(args.model, device, args.config)
    limit = (
        cfg.cases
        if args.limit is None
        else (None if args.limit == "all" else int(args.limit))
    )
    threads = args.threads or cfg.threads
    for key, value in cfg.env.items():
        os.environ.setdefault(key, value)
    out = Path(args.out) if args.out else OUT_DIR / f"{cfg.id}.json"
    run_config(
        cfg, limit, out, threads, Path(args.cases), save_arrays=not args.no_arrays
    )


if __name__ == "__main__":
    main()
