"""Configurable, zero-shot foundation model adapters for identical holdout origins."""

import hashlib
import math
from time import perf_counter

import numpy as np
import torch
from checkpoint_upload import read_environment_file
from loguru import logger
from transform import ROOT

DEFAULT_MODELS = ["prophet", "naive", "chronos"]
MODEL_DEFAULTS = {
    "chronos": {
        "model_id": "amazon/chronos-2",
        "revision": "29ec3766d36d6f73f0696f85560a422f50e8498c",
        "batch_size": 32,
    },
    "chronos3": {
        "model_id": "amazon/chronos-3-small",
        "revision": "807c03969daac1d7048aa2af2b7dadcee11d4747",
        # Series (targets and covariates) the model runs at once.
        "batch_size": 32,
        # None: the package's choice, the published half precision on a GPU
        # and single precision on a processor. Or "float32", "float16".
        "dtype": None,
    },
    "timestral": {
        "model_id": "mistralai/Timestral-209M",
        "revision": "9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
        # Tables (all their targets and covariates) the model runs at once.
        "batch_size": 32,
    },
    "timeh2o": {
        "model_id": "h2oai/timeh2o-v1",
        "revision": "1310be782553943a4c520d2810a98ce8f56b2709",
        # Rows (targets) the model runs at once; changes memory, not forecasts.
        "batch_size": 32,
    },
}
# TimesFM 3.0 is not among them. It pads the histories of one call to the
# longest, and that padding changes its forecasts (up to 0.3 MASE units), so
# it cannot share calls the way the stage needs; one request at a time it
# alone took half the run.
# The stage runs in the WSL environment, which uv does not manage.
INSTALL = (
    "uv sync --inexact --extra benchmarks --extra validation; in the WSL "
    "environment (source scripts/activate_rwkv7.sh): "
    "python -m pip install timestral h2ofm==0.43.1 chronos-forecasting==3.0.0"
)
# Both Chronos pipelines take a request in the same form. Every table is
# forecast on its own: with cross-learning a forecast would depend on the
# other tables of its call. Chronos-3 keeps the other settings of its package
# (see the stage README).
CHRONOS_MODELS = ("chronos", "chronos3")
# Models fitted to each history on the CPU; the others are pretrained.
CLASSICAL_MODELS = ("prophet", "naive", "holtwinters")
BENCHMARK_MODELS = (*CLASSICAL_MODELS, *MODEL_DEFAULTS)


def benchmark_names(config):
    names = config.get("holdout", {}).get("benchmark_models", DEFAULT_MODELS)
    if (
        not isinstance(names, list)
        or any(not isinstance(n, str) or n not in BENCHMARK_MODELS for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(
            "holdout.benchmark_models must be a unique list of "
            f"{', '.join(BENCHMARK_MODELS)}; RWKV is always included"
        )
    return list(names)


def sample_holdout(records, config):
    """Seeded uniform hash ranking of whole test tables, independent of input order."""
    settings = config.get("holdout", {})
    percent = settings.get("sample_percent", 100.0)
    seed = settings.get("sample_seed", config["seed"])
    if (
        isinstance(percent, bool)
        or not isinstance(percent, (float, int))
        or not math.isfinite(percent)
        or not 0 < percent <= 100
    ):
        raise ValueError(
            "holdout.sample_percent must be greater than 0 and at most 100"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("holdout.sample_seed must be an integer")
    count = min(len(records), max(1, math.ceil(len(records) * percent / 100)))

    def key(record):
        return record.get("source_key", record["source"])

    ranked = sorted(
        records,
        key=lambda r: (hashlib.sha256(f"{seed}:{key(r)}".encode()).hexdigest(), key(r)),
    )
    selected = sorted(ranked[:count], key=key)
    audit = {
        "available_holdout_tables": len(records),
        "evaluated_tables": len(selected),
        "requested_sample_percent": percent,
        "sample_seed": seed,
        "selection": "seeded SHA-256 ranking; ceil percentage; at least one table",
        "selected_sources": [r["source"] for r in selected],
    }
    return selected, audit


def select_plot_tables(records, config):
    """Reproducible random examples from the tables evaluated in this run."""
    options = config.get("plot", {})
    count = options.get("max_plots", 10)
    seed = options.get("sample_seed", config["seed"])
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("plot.max_plots must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("plot.sample_seed must be an integer")
    ranked = sorted(
        range(len(records)),
        key=lambda i: (
            hashlib.sha256(
                f"plots:{seed}:{records[i].get('source_key', records[i]['source'])}".encode()
            ).hexdigest(),
            records[i]["source"],
        ),
    )
    selected = sorted(ranked[:count])
    return set(selected), {
        "format": "plotly_html",
        "requested_tables": count,
        "selected_tables": len(selected),
        "sample_seed": seed,
        "selection": "seeded SHA-256 ranking within evaluated tables; independent of holdout sampling",
        "tables": [
            {
                "table_index": i,
                "source": records[i]["source"],
                "plots": [
                    f"test_table_{i:03d}_target_{j}.html"
                    for j in range(len(records[i]["targets"]))
                ],
            }
            for i in selected
        ],
    }


def select_latency_tables(records, config):
    """The tables whose forecasts are requested one at a time and timed.

    Timing every table makes the stage several times slower, and a few thousand
    requests already separate the models. The other tables are forecast one
    table (all its origins) per call and are not timed.
    """
    options = config.get("holdout", {}).get("latency", {})
    count = options.get("tables", 500)
    seed = options.get("sample_seed", config["seed"])
    if count is not None and (
        isinstance(count, bool) or not isinstance(count, int) or count < 1
    ):
        raise ValueError(
            "holdout.latency.tables must be a positive integer, or null for every table"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("holdout.latency.sample_seed must be an integer")
    ranked = sorted(
        range(len(records)),
        key=lambda i: (
            hashlib.sha256(
                f"latency:{seed}:{records[i].get('source_key', records[i]['source'])}".encode()
            ).hexdigest(),
            records[i]["source"],
        ),
    )
    selected = sorted(ranked if count is None else ranked[:count])
    return set(selected), {
        "requested_tables": count,
        "measured_tables": len(selected),
        "sample_seed": seed,
        "selection": "seeded SHA-256 ranking within evaluated tables; measured before the other tables",
        "other_tables": "all origins of a table in one call per model; not timed",
        "sources": [records[i]["source"] for i in selected],
    }


def same_layout_batches(contexts, size):
    """Positions of contexts that can share a call: equal target and covariate counts."""
    groups = {}
    for position, context in enumerate(contexts):
        covariates = context.get("past_covariates")
        key = (
            context["context"].shape[1],
            0 if covariates is None else covariates.shape[1],
        )
        groups.setdefault(key, []).append(position)
    return [
        members[start : start + size]
        for members in groups.values()
        for start in range(0, len(members), size)
    ]


def left_padded(series, length):
    """Stack (1, rows, time) histories; NaN (missing) before the shorter ones."""
    return torch.cat(
        [
            torch.nn.functional.pad(
                s.float(), (length - s.shape[-1], 0), value=float("nan")
            )
            for s in series
        ]
    )


class FoundationBenchmarks:
    """Load each requested model once; never send future values or other table labels."""

    def __init__(self, config, context_limit):
        settings = config.get("holdout", {})
        self.names = benchmark_names(config)
        self.context_limit = context_limit
        self.models = {}
        self.metadata = {}
        self.options = {}
        cache = ROOT / settings.get("model_cache_dir", ".cache/huggingface")
        cache.mkdir(parents=True, exist_ok=True)
        device = settings.get(
            "foundation_device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        # A Hugging Face token for gated weights may be kept in .env (HF_TOKEN).
        read_environment_file(ROOT / ".env")
        for name in self.names:
            if name not in MODEL_DEFAULTS:
                self.metadata[name] = {
                    "inputs": "historical target only",
                    "point_forecast": {
                        "naive": "last finite value",
                        "holtwinters": "Holt-Winters fitted to the history of "
                        "each request (additive damped trend; additive season "
                        "of a length taken from the history, kept if its AICc "
                        "is lower)",
                    }.get(name, "yhat"),
                }
                if name == "prophet":
                    enabled = config["prophet"].get("use_covariates", True)
                    self.metadata[name]["use_covariates"] = enabled
                    self.metadata[name]["covariate_forecast"] = config["prophet"].get(
                        "covariate_forecast", "prophet"
                    )
                    if enabled:
                        self.metadata[name]["inputs"] = (
                            "historical target and past covariates; future regressor values forecast from history"
                        )
                continue
            options = dict(MODEL_DEFAULTS[name], **settings.get(name, {}))
            self.options[name] = options
            logger.info(
                "Loading benchmark {} model={} revision={} device={} cache={}",
                name,
                options["model_id"],
                options["revision"],
                device,
                cache,
            )
            started = perf_counter()
            if name == "chronos":
                from chronos import Chronos2Pipeline

                model = Chronos2Pipeline.from_pretrained(
                    options["model_id"],
                    revision=options["revision"],
                    device_map=device,
                    torch_dtype=torch.float32,
                    cache_dir=str(cache),
                    token=False,
                )
            elif name == "chronos3":
                try:
                    from chronos import Chronos3Pipeline
                except ImportError as error:
                    raise ImportError(f"Chronos-3 requires: {INSTALL}") from error
                dtype = options.get("dtype")
                model = Chronos3Pipeline.from_pretrained(
                    options["model_id"],
                    revision=options["revision"],
                    device_map=device,
                    cache_dir=str(cache),
                    token=False,
                    **({} if dtype is None else {"dtype": getattr(torch, dtype)}),
                )
            elif name == "timeh2o":
                try:
                    from h2ofm import TimeH2O
                except ImportError as error:
                    raise ImportError(f"TimeH2O requires: {INSTALL}") from error
                # The weights are gated: this needs a Hugging Face token
                # (HF_TOKEN or `hf auth login`) that has accepted the licence.
                model = TimeH2O.from_pretrained(
                    options["model_id"],
                    revision=options["revision"],
                    device=device,
                    cache_dir=str(cache),
                    batch_size=options["batch_size"],
                )
            else:
                try:
                    from timestral import TimestralForecaster
                except ImportError as error:
                    raise ImportError(f"Timestral requires: {INSTALL}") from error
                model = TimestralForecaster.from_pretrained(
                    options["model_id"],
                    revision=options["revision"],
                    device=device,
                    max_context=context_limit,
                    cache_dir=str(cache),
                    token=False,
                )
            self.models[name] = model
            gated = name == "timeh2o"
            # h2ofm has no public handle on the network.
            network = model._pipeline.model if gated else model.model
            parameters = sum(p.numel() for p in network.parameters())
            self.metadata[name] = {
                "model_id": options["model_id"],
                "revision": options["revision"],
                "parameters": parameters,
                "dtype": str(next(network.parameters()).dtype),
                "device": str(next(network.parameters()).device),
                "point_forecast": "median",
                "inputs": "historical targets only, each target on its own; "
                "this checkpoint does not use past covariates"
                if gated
                else "historical targets and time-matched past covariates",
                "authentication": "Hugging Face login (gated model)"
                if gated
                else "anonymous token=False",
                "load_seconds": perf_counter() - started,
            }
            logger.info("Loaded benchmark {} parameters={:,}", name, parameters)

    @torch.inference_mode()
    def predict(self, contexts, horizon, *, model_names=None):
        predictions = [{} for _ in contexts]
        for name, model in self.models.items():
            if model_names is not None and name not in model_names:
                continue
            if name in CHRONOS_MODELS:
                inputs = []
                for context in contexts:
                    item = {"target": context["context"][0].numpy()}
                    if context.get("past_covariates") is not None:
                        item["past_covariates"] = {
                            f"covariate_{i}": row.numpy()
                            for i, row in enumerate(context["past_covariates"][0])
                        }
                    inputs.append(item)
                _, points = model.predict_quantiles(
                    inputs,
                    prediction_length=horizon,
                    quantile_levels=[0.5],
                    batch_size=self.options[name]["batch_size"],
                    context_length=self.context_limit,
                    cross_learning=False,
                )
            elif name == "timeh2o":
                points = [
                    forecast.point
                    for forecast in model.forecast_many(
                        [c["context"][0] for c in contexts],
                        horizon,
                        context_length=min(
                            self.context_limit, model.config.context_length
                        ),
                    )
                ]
            else:
                points = [None] * len(contexts)
                size = self.options.get(name, MODEL_DEFAULTS[name])["batch_size"]
                for members in same_layout_batches(contexts, size):
                    chunk = [contexts[i] for i in members]
                    length = max(c["context"].shape[-1] for c in chunk)
                    medians = model.forecast(
                        left_padded([c["context"] for c in chunk], length),
                        prediction_length=horizon,
                        past_covariates=None
                        if chunk[0].get("past_covariates") is None
                        else left_padded([c["past_covariates"] for c in chunk], length),
                    ).median
                    for i, median in zip(members, medians, strict=True):
                        points[i] = median
            if len(points) != len(contexts):
                raise ValueError(
                    f"{name} returned a different number of forecast contexts"
                )
            for context, point, result in zip(contexts, points, predictions):
                point = torch.as_tensor(point).float().cpu().numpy()
                expected = (context["context"].shape[1], horizon)
                if point.shape != expected or not np.isfinite(point).all():
                    raise ValueError(
                        f"Invalid {name} forecast: shape={point.shape}, expected={expected}"
                    )
                result[name] = point
        return predictions
