"""The NASA benchmark of Basin-Tiny against the other small forecasting models, with the time of one forecast.

Every model forecasts every case of the benchmark (4,985) and is timed as stage 14 times it
(`nasa_benchmark.forecast_cases`): every case is one call with batch size 1, history (and covariates) in, the
9 x 112 quantiles out as a numpy array; the first call of every input shape (history length, number of covariates) is
made once more beforehand and not counted; the GPU is synchronised before the timer starts and after the call. The
forecasts are scored as in eval_nasa.py (nMASE, nCRPS, per dataset), so one run gives accuracy and latency together.

Models (covariates are history only, as for every model of the benchmark):
  basin_research  the research code (infer_v9.predict_v9_batch, up128 three-call recipe) plus the benchmark guard
  basin_pytorch   basin_tiny_pytorch.py: same forecasts bit for bit, plain PyTorch ops, no custom kernels
  basin_full      basin_tiny_full.py: same forecasts bit for bit, Triton kernels replayed from CUDA graphs
  basin_tiny      the shipped entry point basin_tiny.py (load_model's default: the fastest implementation that passes its check)
  chronos3_tiny   amazon/chronos-3-tiny through the `chronos` package, as the holdout stage loads it
  timestral_28m   mistralai/Timestral-28M through the `timestral` package, as the holdout stage loads it
  tsfm1_28m       CelMind TSFM-1, revision tsfm-1-28m-v1, through `predictai_tsfm` (package defaults: float32, mirror
                  average); the covariates as its past covariates (`forecast_panel`)
  simons_25m      abel-lab/Simons-25M through `simons-forecasting` (package defaults: float32, transformed views). The
                  model ignores past-only covariates, so the covariates are given as further variates of one jointly
                  forecast multivariate series and the target's forecast is read off (chosen before any NASA score)
  holtwinters     stage 14's Holt-Winters (damped trend, a season if the history shows one), CPU, target only
  autotheta       stage 14's AutoTheta (statsforecast), CPU, target only

Versions of the report: predictai-tsfm from GitHub at b5f1a7aa4befb1b8e7ad71a78fcda1de3fda2372, simons-forecasting
0.1.4, the Hugging Face snapshots in SNAPSHOTS (in the project's model cache).

    python src/15_basin_tiny/nasa_latency.py --tag full --models basin_pytorch basin_full chronos3_tiny \
        timestral_28m tsfm1_28m simons_25m holtwinters autotheta

Models of an earlier call with the same tag stay in `<tag>_summary.json`, so models can be run one call at a time.
`--cases data/05_benchmarks/val_add_v4` runs the validation set (14 held-out sources, same case format) instead:

    python src/15_basin_tiny/nasa_latency.py --tag val4 --cases data/05_benchmarks/val_add_v4         --models tsfm1_28m simons_25m holtwinters autotheta
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in (
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
    "src/16_basin_tiny_kernels",
):
    sys.path.insert(0, str(ROOT / sub))

sys.path.insert(0, str(ROOT / "benchmarks/fakebench-ts/src"))  # only its model loaders

CKPT = ROOT / "results/basin_next/bn_v13_v11a_safeq_head/champion_v13_v11a_safeq.pt"
OUT = ROOT / "results/basin_next/nasa_latency"
SMALL_REVS = Path(
    "/mnt/c/Users/Stardustnuke/AppData/Local/Temp/claude/db8258c23eb28c7c/"
    "adc6cc26-268a-40e1-8350-27ffa4fd0fdf/scratchpad/small_models.json"
)
DEVICE = torch.device("cuda")
CACHE = ROOT / ".cache/huggingface"
# Hugging Face snapshots of the report (downloaded 2026-12-18).
SNAPSHOTS = {
    "CelMind/predict-ai-tsfm-1": "4e5d9ccf3f428464a881068c9611537fbd21eec1",
    "abel-lab/Simons-25M": "fe2d94f7c609d98a42a599f72a4456c040e79eee",
}


def build_basin_research():
    from eval_v4 import load_basin_next_checkpoint
    from make_oracle import oracle_forecast_one

    model, _ = load_basin_next_checkpoint(str(CKPT), DEVICE)

    def forecast(ctx, ahead, cov):
        return oracle_forecast_one(model, DEVICE, ctx, cov)

    return forecast, {"code": "research (src/15_basin_tiny)", "dtype": "bf16 autocast"}


def build_basin_pytorch():
    import basin_tiny_pytorch as bp

    model = bp.load_model(CKPT, DEVICE)

    def forecast(ctx, ahead, cov):
        return bp.forecast_one(model, DEVICE, ctx, cov)

    return forecast, {"code": "basin_tiny_pytorch.py", "dtype": "bf16 autocast"}


def build_basin_full():
    import basin_tiny_full as bf

    model = bf.load_model(CKPT, DEVICE)

    def forecast(ctx, ahead, cov):
        return bf.forecast_one(model, DEVICE, ctx, cov)

    return forecast, {
        "code": "basin_tiny_full.py (Triton kernels, CUDA graphs)",
        "dtype": "bf16",
    }


def build_basin_tiny():
    """The shipped model: `basin_tiny.load_model` with its default (the fastest implementation that passes the start-up check),
    from the release folder when it exists."""
    import basin_tiny

    release = ROOT / "results/basin_tiny_release/basin-tiny"
    model = basin_tiny.load_model(release if release.is_dir() else CKPT, DEVICE)

    def forecast(ctx, ahead, cov):
        return model.forecast(ctx, cov)

    return forecast, {
        "code": f"basin_tiny.py (backend {model.backend})",
        "backend": model.backend,
        "check": model.check,
        "dtype": "bf16",
    }


def _snapshot(repo):
    """The pinned snapshot in the model cache (of TSFM-1 only the 28M folder is downloaded)."""
    path = CACHE / f"models--{repo.replace('/', '--')}" / "snapshots" / SNAPSHOTS[repo]
    if not path.is_dir():
        raise FileNotFoundError(f"{path}: download {repo} at {SNAPSHOTS[repo]} first")
    return path


def _version(package):
    from importlib.metadata import version

    return version(package)


def build_tsfm1_28m():
    import predictai_tsfm as tsfm

    path = _snapshot("CelMind/predict-ai-tsfm-1") / "tsfm-1-28m-v1"
    model = tsfm.load_model("tsfm-1-28m", checkpoint=path, device="cuda")

    def forecast(ctx, ahead, cov):
        if cov is None:
            result = model.forecast(ctx, horizon=ahead)
        else:
            result = model.forecast_panel(ctx[None], horizon=ahead, past_covariates=cov)
        return np.asarray(
            result.quantiles[0], dtype=np.float32
        ).T  # (horizon, 9) -> (9, horizon)

    info = {
        "code": f"predictai_tsfm {_version('predictai-tsfm')}",
        "dtype": str(model.dtype),
        "mirror_average": bool(model.mirror_average),
        "revision": str(model.revision),
    }
    return forecast, info


def build_simons_25m():
    from simons import Simons

    model = Simons.from_pretrained(str(_snapshot("abel-lab/Simons-25M")), device="cuda")

    def forecast(ctx, ahead, cov):
        series = ctx[None] if cov is None else np.vstack([ctx[None], cov])
        with torch.inference_mode():
            q = model.forecast(torch.from_numpy(series)[None].to(DEVICE), horizon=ahead)
        return (
            q[0, 0].float().cpu().numpy().T
        )  # [variates, horizon, 9] -> the target's (9, horizon)

    info = {
        "code": f"simons-forecasting {_version('simons-forecasting')}",
        "dtype": str(next(model.parameters()).dtype),
        "covariates": "further variates of one joint multivariate forecast",
    }
    return forecast, info


def _classical(name):
    from classical_models import StatsforecastForecaster, holt_winters

    model = holt_winters if name == "holtwinters" else StatsforecastForecaster(name)

    def forecast(ctx, ahead, cov):  # target only, as in stage 14
        return np.asarray(model(ctx, ahead), dtype=np.float32)

    forecast.model = model
    info = {
        "code": "src/14_nasa_benchmark/classical_models.py",
        "device": "cpu, one process",
        "covariates": "not used",
    }
    return forecast, info


def build_holtwinters():
    return _classical("holtwinters")


def build_autotheta():
    return _classical("autotheta")


def _published_config():
    config = json.loads(
        (ROOT / "results/221m_model_epoch3/config.json").read_text(encoding="utf-8")
    )
    revs = json.loads(SMALL_REVS.read_text()) if SMALL_REVS.exists() else {}
    return config, revs


def build_chronos3_tiny():
    import chronos
    from fakebench_ts import models

    config, revs = _published_config()
    repo = "amazon/chronos-3-tiny"
    seen = []
    original = chronos.Chronos3Pipeline.from_pretrained.__func__

    def spy(cls, *a, **k):
        pipe = original(cls, *a, **k)
        seen.append(pipe)
        return pipe

    chronos.Chronos3Pipeline.from_pretrained = classmethod(spy)
    batched = models.chronos3(
        model_id=repo,
        revision=revs.get(repo, {}).get("revision"),
        device="cuda",
        batch_size=1,
        cache_dir=str(
            ROOT / config["holdout"].get("model_cache_dir", ".cache/huggingface")
        ),
    )
    from chronos.chronos3 import layers

    info = {
        "code": "chronos package",
        "dtype": str(next(seen[0].model.parameters()).dtype),
        "triton_path_active": bool(layers._FUSED),
        "chronos": __import__("importlib.metadata").metadata.version(
            "chronos-forecasting"
        ),
    }

    def forecast(ctx, ahead, cov):
        if cov is None:
            return batched([ctx], ahead)[0]
        return batched([ctx], ahead, past_covariates=cov[None])[0]

    return forecast, info


def build_timestral_28m():
    from fakebench_ts import models

    config, revs = _published_config()
    repo = "mistralai/Timestral-28M"
    batched = models.timestral(
        model_id=repo,
        revision=revs.get(repo, {}).get("revision"),
        device="cuda",
        max_context=config["model"]["context_length"],
        cache_dir=str(
            ROOT / config["holdout"].get("model_cache_dir", ".cache/huggingface")
        ),
    )

    def forecast(ctx, ahead, cov):
        if cov is None:
            return batched([ctx], ahead)[0]
        return batched([ctx], ahead, past_covariates=cov[None])[0]

    return forecast, {"code": "timestral package", "dtype": "float32 (package default)"}


BUILDERS = {
    "basin_research": build_basin_research,
    "basin_pytorch": build_basin_pytorch,
    "basin_full": build_basin_full,
    "basin_tiny": build_basin_tiny,
    "chronos3_tiny": build_chronos3_tiny,
    "timestral_28m": build_timestral_28m,
    "tsfm1_28m": build_tsfm1_28m,
    "simons_25m": build_simons_25m,
    "holtwinters": build_holtwinters,
    "autotheta": build_autotheta,
}


def case_inputs(case):
    length = int(case.context_length)
    values = np.asarray(case["values"], dtype=np.float32)
    count = len(case.covariates)
    past = np.asarray(case.covariate_values, dtype=np.float32).reshape(count, length)
    return (
        values[:length].copy(),
        (past.copy() if count else None),
        len(values) - length,
    )


def time_model(name, cases, limit):
    forecast, info = BUILDERS[name]()
    n = len(cases) if limit is None else limit
    # An even subset when limited, as the stage does.
    picks = (
        np.linspace(0, len(cases) - 1, n).astype(int)
        if n < len(cases)
        else np.arange(len(cases))
    )
    q = np.full((len(picks), 9, 112), np.nan, dtype=np.float32)
    seconds = np.full(len(picks), np.nan)
    warmed = set()
    started = time.perf_counter()
    for j, index in enumerate(picks):
        ctx, cov, ahead = case_inputs(cases.iloc[index])
        shape = (len(ctx), 0 if cov is None else len(cov))
        if shape not in warmed:
            forecast(ctx.copy(), ahead, None if cov is None else cov.copy())
            warmed.add(shape)
        torch.cuda.synchronize()
        begun = time.perf_counter()
        result = forecast(ctx, ahead, cov)
        torch.cuda.synchronize()
        seconds[j] = time.perf_counter() - begun
        q[j] = np.asarray(result, dtype=np.float32)
        if (j + 1) % 500 == 0:
            print(
                f"  {name}: {j + 1}/{len(picks)}, median so far "
                f"{1000 * np.median(seconds[: j + 1]):.1f} ms",
                flush=True,
            )
    total = time.perf_counter() - started
    info["wall_seconds"] = round(total, 1)
    fallbacks = getattr(getattr(forecast, "model", None), "fallbacks", None)
    if fallbacks is not None:
        info["fallbacks_to_naive"] = int(fallbacks)
    return picks, q, seconds, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(BUILDERS))
    ap.add_argument(
        "--limit", type=int, default=None, help="even subset of this many cases"
    )
    ap.add_argument("--tag", default="run")
    ap.add_argument(
        "--cases",
        default=None,
        help="folder with cases.parquet (default: the NASA benchmark)",
    )
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(
        0.4
    )  # 12 GB limit of this machine's rules
    torch.set_num_threads(4)
    from eval_nasa import summarize_nasa
    from nasa_cases import load_cases
    from nasa_scoring import score_model

    if args.cases:
        import pandas as pd

        cases = pd.read_parquet(ROOT / args.cases / "cases.parquet")
    else:
        cases, _ = load_cases(ROOT / "data/05_benchmarks/NASA_processed")
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    last = np.array(
        [np.asarray(v, dtype=np.float32)[:n][-1] for v, n in zip(values, lengths)]
    )
    naive = score_model(
        cases,
        np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
        np.zeros(len(cases)),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    print(f"{len(cases)} cases, GPU {gpu}, torch {torch.__version__}", flush=True)
    summary_file = OUT / f"{args.tag}_summary.json"
    summary = (
        json.loads(summary_file.read_text())
        if summary_file.exists()
        else {"models": {}}
    )
    summary["cases_folder"] = args.cases or "data/05_benchmarks/NASA_processed"
    summary["machine"] = {
        "gpu": gpu,
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    for name in args.models:
        print(f"== {name}", flush=True)
        picks, q, seconds, info = time_model(name, cases, args.limit)
        ms = 1000 * seconds
        entry = {
            **info,
            "cases": int(len(picks)),
            "median_ms": float(np.median(ms)),
            "mean_ms": float(ms.mean()),
            "p05_ms": float(np.percentile(ms, 5)),
            "p95_ms": float(np.percentile(ms, 95)),
            "by_length_median_ms": {
                int(L): float(np.median(ms[lengths[picks] == L]))
                for L in sorted(set(lengths[picks]))
            },
        }
        if len(picks) == len(cases):
            sc = summarize_nasa(cases, q, naive)
            entry["nMASE"], entry["nCRPS"] = sc["nMASE"], sc["nCRPS"]
            entry["per_dataset_nMASE"] = sc["per_dataset_nMASE"]
            entry["per_dataset_nCRPS"] = sc["per_dataset_nCRPS"]
        entry["non_finite_values"] = int((~np.isfinite(q)).sum())
        summary["models"][name] = entry
        np.savez_compressed(
            OUT / f"{args.tag}_{name}.npz", picks=picks, seconds=seconds, quantiles=q
        )
        print(
            json.dumps(
                {k: v for k, v in entry.items() if not k.startswith("per_")}, indent=1
            ),
            flush=True,
        )
        summary_file.write_text(json.dumps(summary, indent=1))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
