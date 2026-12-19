"""Stage 14: forecasting on the NASA Prognostics Data Repository.

Runs Basin, Timestral, TimeH2O, Chronos-2 and Chronos-3 and four classical forecasts
(naive, Holt-Winters, AutoTheta, AutoARIMA) on the cases `nasa_cases.py` cut from
fourteen NASA datasets: batteries, bearings, a milling machine, turbofan engines,
power electronics, capacitors, composite coupons and riveted aluminium joints.
Every case is one call to the model, which is timed. Scores: nMASE for the
point forecast, nCRPS for the quantiles, per dataset and overall. Plain
forecasting only; nothing here touches training data or the holdout.

"""
# ruff: noqa: E402

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from classical_models import (
    CLASSICAL,
    LEVELS,
    StatsforecastForecaster,
    holt_winters,
    naive,
)
from nasa_cases import RECORD, load_cases, made_with
from nasa_plots import write_plots
from nasa_scoring import leaderboard, score_model, summarise
from nasa_tables import NASA, processed_directory, settings

COMPLETED = "results.json"  # written last, so it marks a scored run
CHECKPOINT_EVERY = 100  # cases between saves of an unfinished model


def results_root(options):
    return ROOT / options["results"]


def stage_modules():
    """The model code of the other stages; imported only when a run needs it."""
    sys.path.insert(0, str(ROOT / "src" / "09_fakebench"))
    import fakebench
    import torch
    from performance import configure_cuda_memory
    from transform import write_json

    return fakebench, torch, configure_cuda_memory, write_json


def build(name, config, options):
    """A function (context, horizon, past covariates) -> quantiles [9, horizon].

    `forecast.uses_covariates` says whether the model is given the covariates;
    `forecast.device` where it runs.
    """
    if name in CLASSICAL:
        single = {
            "naive": naive,
            "holtwinters": holt_winters,
        }.get(name) or StatsforecastForecaster(name)

        def forecast(context, horizon, past_covariates=None):
            return single(context, horizon)

        forecast.uses_covariates = False
        forecast.device = "cpu"
        forecast.model = single
        return forecast
    fakebench, torch, _, _ = stage_modules()
    batched = (
        fakebench.basin(config, batch_size=1, quantiles=True, covariates=True)
        if name == "basin"
        else fakebench.build(name, config)
    )
    takes = getattr(batched, "uses_covariates", False)

    def forecast(context, horizon, past_covariates=None):
        if takes and past_covariates is not None and len(past_covariates):
            return batched([context], horizon, past_covariates=past_covariates[None])[0]
        return batched([context], horizon)[0]

    forecast.uses_covariates = takes
    forecast.device = "cuda" if torch.cuda.is_available() else "cpu"
    forecast.details = getattr(batched, "details", {})
    return forecast


def case_inputs(case):
    """(context, covariates [count, context length], horizon) of one case."""
    length = int(case.context_length)
    values = np.asarray(case["values"], dtype=np.float32)
    count = len(case.covariates)
    past = np.asarray(case.covariate_values, dtype=np.float32).reshape(count, length)
    return values[:length].copy(), past.copy(), len(values) - length


def synchronise(device):
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def forecast_cases(forecaster, cases, path, log):
    """Forecast every case with one call each; returns (quantiles, seconds).

    The first call of every input shape (context length and number of
    covariates) is made once more beforehand and not counted: it can include
    one-off preparation. An unfinished model is saved to `path` every
    `CHECKPOINT_EVERY` cases and continued from there.
    """
    horizon = len(cases["values"].iloc[0]) - int(cases["context_length"].iloc[0])
    quantiles = np.full((len(cases), len(LEVELS), horizon), np.nan, dtype=np.float32)
    seconds = np.full(len(cases), np.nan)
    partial = path.with_name(path.stem + ".partial.npz")
    done = 0
    if partial.is_file():
        with np.load(partial) as saved:
            if np.array_equal(saved["case"], cases["case"].to_numpy()):
                done = int(saved["done"])
                quantiles[:done], seconds[:done] = (
                    saved["quantiles"][:done],
                    saved["seconds"][:done],
                )
                log(f"continuing after {done} cases")
    takes = forecaster.uses_covariates
    warmed = set()
    started = perf_counter()
    for index in range(done, len(cases)):
        context, past, ahead = case_inputs(cases.iloc[index])
        given = past if takes and len(past) else None
        shape = (len(context), 0 if given is None else len(given))
        if shape not in warmed:
            forecaster(context.copy(), ahead, given)
            warmed.add(shape)
        synchronise(forecaster.device)
        begun = perf_counter()
        result = forecaster(context, ahead, given)
        synchronise(forecaster.device)
        seconds[index] = perf_counter() - begun
        result = np.asarray(result, dtype=np.float32)
        if result.shape != (len(LEVELS), ahead):
            raise ValueError(
                f"The model returned shape {result.shape}, not {(len(LEVELS), ahead)}"
            )
        if not np.isfinite(result).all():
            raise FloatingPointError(f"A forecast of case {index} is not finite")
        quantiles[index] = result
        if (index + 1) % CHECKPOINT_EVERY == 0 and index + 1 < len(cases):
            np.savez(
                partial,
                case=cases["case"].to_numpy(),
                done=index + 1,
                quantiles=quantiles,
                seconds=seconds,
            )
            pace = (perf_counter() - started) / (index + 1 - done)
            log(
                f"{index + 1}/{len(cases)} cases, about "
                f"{pace * (len(cases) - index - 1) / 60:.1f} min left"
            )
    np.savez_compressed(
        path,
        case=cases["case"].to_numpy(),
        levels=LEVELS,
        quantiles=quantiles,
        seconds=seconds,
    )
    partial.unlink(missing_ok=True)
    return quantiles, seconds


def score_run(output, cases, record, benchmark=NASA):
    """Score the forecasts saved in `output`; write tables, plots and results."""
    scored = {}
    for model in record["models"]:
        path = output / "forecasts" / f"{model}.npz"
        if not path.is_file():
            continue
        with np.load(path) as saved:
            if not np.array_equal(saved["case"], cases["case"].to_numpy()):
                raise ValueError(f"{path} holds forecasts of other cases")
            scored[model] = score_model(cases, saved["quantiles"], saved["seconds"])
    results = summarise(cases, scored)
    details = cases.drop(columns=["values", "covariate_values"])
    for model, frame in scored.items():
        details = details.merge(
            frame.rename(columns=lambda c: c if c == "case" else f"{model}_{c}"),
            on="case",
        )
    details.to_parquet(output / "per_case.parquet")
    # The plots show the cases every model has a score for.
    defined = np.ones(len(cases), dtype=bool)
    for frame in scored.values():
        defined &= np.isfinite(frame.mase.to_numpy())
    shown = {m: f[defined].reset_index(drop=True) for m, f in scored.items()}
    plots = write_plots(
        output,
        cases[defined],
        shown,
        benchmark.titles,
        record.get("machine", ""),
        benchmark.name,
    )
    inputs = "; ".join(
        f"{model}: {entry['inputs']}" for model, entry in record["models"].items()
    )
    facts = {
        "Basin": record.get("basin") or "not run",
        "Cases": f"{len(cases):,} ({record.get('prepared', '')})",
    }
    if record.get("reused"):
        facts["Reused"] = (
            f"forecasts and times of {', '.join(record['reused']['models'])} "
            f"copied from run {record['reused']['run']} (same cases)"
        )
    facts |= {
        "Inputs": inputs,
        "Machine": record.get("machine", ""),
        "Plots": ", ".join(plots),
    }
    (output / "leaderboard.md").write_text(
        leaderboard(results, benchmark.titles, facts, benchmark.name, benchmark.about),
        encoding="utf-8",
    )
    (output / COMPLETED).write_text(
        json.dumps({"run": record, **results}, indent=2), encoding="utf-8"
    )
    return results


def prepared_cases(options, benchmark=NASA):
    directory = processed_directory(options)
    prepare = benchmark.command(benchmark.cases_script)
    if not (directory / RECORD).is_file():
        raise FileNotFoundError(
            f"No prepared cases in {directory}. Make them with: {prepare}"
        )
    cases, prepared = load_cases(directory)
    if not made_with(prepared, options):
        raise ValueError(
            f"The cases in {directory} were prepared with other settings than "
            f"{benchmark.section} in the configuration now has. Prepare again: "
            f"{prepare}"
        )
    return cases, prepared


def limited(cases, limit):
    if not limit or limit >= len(cases):
        return cases
    keep = np.unique(np.linspace(0, len(cases) - 1, limit).round().astype(int))
    return cases.iloc[keep].reset_index(drop=True)


def machine_description():
    text = f"CPU: {platform.processor() or platform.machine()}, {platform.system()}"
    try:
        import torch

        if torch.cuda.is_available():
            text = f"GPU: {torch.cuda.get_device_name()}. " + text
    except ImportError:
        pass
    return text


def earlier_run(options, name, prepared):
    """(folder, record) of a complete run whose cases the prepared ones extend.

    The prepared cases must have been made from that run's cases by
    `nasa_cases.py --add`, which keeps those rows as they were: then its
    forecasts are forecasts of the first cases prepared now.
    """
    folder = results_root(options) / name
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if record.get("limit"):
        raise ValueError(f"{folder} is a trial on a subset; only a full run extends")
    stamp = record["prepared"].split(",")[0]
    history = prepared.get("added")
    while history:
        if history["to_cases_created_utc"] == stamp:
            return folder, record
        history = history.get("earlier")
    raise ValueError(
        f"The prepared cases were not made from those of {folder} by adding "
        "datasets (nasa_cases.py --add); run all cases instead"
    )


def prepared_stamp(prepared):
    return f"{prepared['created_utc']}, sha256 {prepared['cases_sha256'][:12]}"


def reusable_run(options, name, prepared):
    """(folder, record) of a scored full run on exactly the prepared cases.

    `name` is a run folder, or "latest": the most recently scored such run.
    """
    root = results_root(options)
    stamp = prepared_stamp(prepared)

    def record_of(folder):
        path = folder / "run.json"
        if not (path.is_file() and (folder / COMPLETED).is_file()):
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    if name != "latest":
        folder = root / name
        record = record_of(folder)
        if record is None:
            raise ValueError(f"{folder} is not a scored run")
        if record.get("limit"):
            raise ValueError(
                f"{folder} is a trial on a subset; only a full run is reused"
            )
        if record["prepared"] != stamp:
            raise ValueError(f"{folder} was run on other cases than are prepared now")
        return folder, record
    found = []
    for folder in root.iterdir() if root.is_dir() else []:
        record = record_of(folder) if folder.is_dir() else None
        if record and not record.get("limit") and record["prepared"] == stamp:
            found.append(((folder / COMPLETED).stat().st_mtime_ns, folder, record))
    if not found:
        raise ValueError(f"No scored full run in {root} on the cases prepared now")
    _, folder, record = max(found, key=lambda item: item[0])
    return folder, record


def fresh_folder(root, name):
    """A new folder `root/name` (or `name_2`, ...); an existing one is never used."""
    for attempt in range(1, 1000):
        folder = root / (name if attempt == 1 else f"{name}_{attempt}")
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            continue
    raise FileExistsError(f"No free folder name for {root / name}")


def extended_forecasts(forecaster, cases, path, earlier, log):
    """Forecasts of every case: those of `earlier` (an .npz), then the rest.

    `earlier` holds forecasts of the first cases; only the cases after them
    are forecast, and both are saved together to `path`.
    """
    # Read and closed at once: an open .npz cannot be deleted on Windows.
    with np.load(earlier) as file:
        saved = {key: file[key] for key in ("case", "quantiles", "seconds")}
    count = len(saved["case"])
    if not np.array_equal(saved["case"], cases["case"].to_numpy()[:count]):
        raise ValueError(f"{earlier} holds forecasts of other cases")
    new = cases.iloc[count:].reset_index(drop=True)
    log(
        f"{count} forecasts taken from {earlier.parent.parent.name}; {len(new)} to make"
    )
    piece = path.with_name(path.stem + ".added.npz")
    quantiles, seconds = forecast_cases(forecaster, new, piece, log)
    np.savez_compressed(
        path,
        case=cases["case"].to_numpy(),
        levels=LEVELS,
        quantiles=np.concatenate([saved["quantiles"], quantiles]),
        seconds=np.concatenate([saved["seconds"], seconds]),
    )
    piece.unlink(missing_ok=True)
    return seconds


def run(config, args, log=print, benchmark=NASA):
    options = settings(config, benchmark)
    cases, prepared = prepared_cases(options, benchmark)
    title = benchmark.name.upper()
    # Basin first: its checkpoint names the run folder.
    names = sorted(args.models or options["models"], key=lambda name: name != "basin")
    learned = [name for name in names if name not in CLASSICAL]
    loaded = {}
    earlier = None
    source, reused = None, []
    if getattr(args, "reuse", None):
        if args.resume or getattr(args, "extend", None) or args.limit:
            raise ValueError(
                "--reuse makes a new full run: not with --resume, --extend or --limit"
            )
        source, before = reusable_run(options, args.reuse, prepared)
        reused = [
            m for m in before["models"] if m not in names and m in options["models"]
        ]
        missing = [m for m in options["models"] if m not in names and m not in reused]
        log(f"taking the forecasts of {reused} from {source.name}")
        if missing:
            log(f"not in {source.name}, so left out: {missing}")
    if getattr(args, "extend", None):
        earlier, before = earlier_run(options, args.extend, prepared)
        output = results_root(options) / f"{args.extend}_extended"
        stamp = f"{prepared['created_utc']}, sha256 {prepared['cases_sha256'][:12]}"
        if (output / "run.json").is_file():
            # Continue an extension that was stopped.
            record = json.loads((output / "run.json").read_text(encoding="utf-8"))
            if record["prepared"] != stamp:
                raise ValueError(
                    f"{output} was run on other cases than are prepared now"
                )
        else:
            output.mkdir(parents=True, exist_ok=True)
            record = {
                "prepared": stamp,
                "cases": len(cases),
                "limit": None,
                "models": {},
                "extends": {
                    "run": args.extend,
                    "cases": before["cases"],
                    "prepared": before["prepared"],
                },
            }
            if before.get("basin"):
                record["basin"] = before["basin"]
    elif args.resume:
        output = results_root(options) / args.resume
        record = json.loads((output / "run.json").read_text(encoding="utf-8"))
        cases = limited(cases, record.get("limit"))
        if record["prepared"].split()[-1] != prepared["cases_sha256"][:12]:
            raise ValueError(f"{output} was run on other cases than are prepared now")
    else:
        cases = limited(cases, args.limit)
        record = {
            "prepared": prepared_stamp(prepared),
            "cases": len(cases),
            "limit": args.limit,
            "models": {},
        }
        if "basin" in reused and before.get("basin"):
            record["basin"] = before["basin"]
    if learned:
        fakebench, torch, configure_cuda_memory, _ = stage_modules()
        torch.set_num_threads(config["training"].get("cpu_threads", 4))
        if torch.cuda.is_available():
            configure_cuda_memory(config["training"])
    if earlier is not None and "basin" in names:
        loaded["basin"] = build("basin", config, options)
        if loaded["basin"].details != record.get("basin"):
            raise ValueError(
                f"Basin's weights are not those of {earlier.name}: "
                f"{loaded['basin'].details} against {record.get('basin')}"
            )
    if not args.resume and earlier is None:
        if "basin" in names:
            loaded["basin"] = build("basin", config, options)
            record["basin"] = loaded["basin"].details
            if source is not None and before.get("basin") == record["basin"]:
                log(
                    f"WARNING: Basin's weights are those of {source.name} "
                    f"({record['basin'].get('checkpoint')}); this run will repeat "
                    "its forecasts. Give the configuration whose paths.training "
                    "holds the new weights with --config."
                )
        root = results_root(options) / "trials" if args.limit else results_root(options)
        if learned:
            output = fakebench.new_run(
                config,
                epoch=record.get("basin", {}).get("epoch"),
                step=record.get("basin", {}).get("step"),
                root=root,
            )
        else:
            from datetime import datetime, timezone

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            output = fresh_folder(root, f"{stamp}_classical")
    record["machine"] = machine_description()
    (output / "forecasts").mkdir(exist_ok=True)
    if reused:
        # Same cases, so the same forecasts: copied, not made again. Their
        # times are those measured in the earlier run.
        for name in reused:
            shutil.copy2(source / "forecasts" / f"{name}.npz", output / "forecasts")
            record["models"][name] = {
                **before["models"][name],
                "reused_from": source.name,
            }
        record["reused"] = {"run": source.name, "models": reused}
        if before.get("machine") != record["machine"]:
            log(
                f"{source.name} ran on another machine ({before.get('machine')}): "
                "the times of the reused models are not comparable"
            )
        (output / "run.json").write_text(json.dumps(record, indent=2), "utf-8")
    log(f"{title} {len(cases)} cases, models {names}; output={output}")
    for name in names:
        path = output / "forecasts" / f"{name}.npz"
        if path.is_file():
            log(f"{name}: already forecast")
            continue
        forecaster = loaded.pop(name, None) or build(name, config, options)
        started = perf_counter()
        named = lambda text, name=name: log(f"{name}: {text}")  # noqa: E731
        before_path = None if earlier is None else earlier / "forecasts" / path.name
        if before_path is not None and before_path.is_file():
            seconds = extended_forecasts(forecaster, cases, path, before_path, named)
        else:
            _, seconds = forecast_cases(forecaster, cases, path, named)
        record["models"][name] = {
            "inputs": "target history and the case's past covariates"
            if forecaster.uses_covariates
            else "target history only",
            "device": forecaster.device,
            "run_seconds": round(perf_counter() - started, 1),
        }
        fallbacks = getattr(getattr(forecaster, "model", None), "fallbacks", None)
        if before_path is not None and before_path.is_file():
            before = json.loads((earlier / "run.json").read_text(encoding="utf-8"))
            earlier_entry = before["models"].get(name, {})
            record["models"][name]["extends"] = {
                "cases_taken": int(record["extends"]["cases"]),
                "cases_forecast": len(seconds),
                "earlier_run_seconds": earlier_entry.get("run_seconds"),
            }
            if fallbacks is not None:
                fallbacks += earlier_entry.get("naive_fallbacks", 0)
        if fallbacks is not None:
            record["models"][name]["naive_fallbacks"] = int(fallbacks)
        log(
            f"{name}: {len(cases)} forecasts in {record['models'][name]['run_seconds']:.0f} s, "
            f"median {1000 * np.median(seconds):.1f} ms"
        )
        (output / "run.json").write_text(json.dumps(record, indent=2), "utf-8")
        del forecaster
        if learned and torch.cuda.is_available():
            torch.cuda.empty_cache()
    (output / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    results = score_run(output, cases, record, benchmark)
    for model, row in results["overall"].items():
        log(f"{title} {model}: nMASE {row['nmase']:.3f}, nCRPS {row['ncrps']:.3f}")
    log(f"{benchmark.name} complete: {output / 'leaderboard.md'}")
    return output


def rescore(config, name, benchmark=NASA):
    """Score the saved forecasts of a run again (no model is run)."""
    options = settings(config, benchmark)
    output = results_root(options) / name
    record = json.loads((output / "run.json").read_text(encoding="utf-8"))
    cases, _ = prepared_cases(options, benchmark)
    score_run(output, limited(cases, record.get("limit")), record, benchmark)
    print(f"Scored again: {output / 'leaderboard.md'}")


def main(benchmark=NASA, script=__file__, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(ROOT / "configs/config.json"))
    parser.add_argument(
        "--models", nargs="+", help=f"default: {benchmark.section}.models"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="run an even subset of this many cases, written under trials/",
    )
    parser.add_argument(
        "--resume",
        metavar="RUN",
        help="continue this run folder: finish its models, or add models to it",
    )
    parser.add_argument(
        "--rescore",
        metavar="RUN",
        help="score the saved forecasts of this run folder again; runs no model",
    )
    parser.add_argument(
        "--reuse",
        metavar="RUN",
        nargs="?",
        const="latest",
        help="run only --models in a new folder and copy the forecasts of the "
        "other models from RUN, a scored full run on the same cases (default: "
        "the latest such run)",
    )
    parser.add_argument(
        "--extend",
        metavar="RUN",
        help="the cases of this run plus datasets added since (nasa_cases.py "
        "--add): forecast only the added cases, into RUN_extended",
    )
    args = parser.parse_args()
    if args.reuse and (args.resume or args.extend or args.limit):
        parser.error(
            "--reuse makes a new full run: not with --resume, --extend or --limit"
        )
    if args.reuse and not args.models:
        parser.error("--reuse needs --models: the models to run again")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.rescore:
        rescore(config, args.rescore, benchmark)
        return
    names = args.models or settings(config, benchmark)["models"]
    if set(names) <= set(CLASSICAL):
        # These need no GPU: run where the command was given.
        run(config, args, benchmark=benchmark)
        return
    sys.path.insert(0, str(ROOT / "src" / "09_fakebench"))
    import fakebench  # noqa: F401 - sets the paths of the other stages
    import torch
    from loguru import logger
    from train import launch_wsl
    from transform import load_config, run_context, timed

    config = load_config(args.config)
    extra = ["--models", *args.models] if args.models else []
    extra += ["--limit", str(args.limit)] if args.limit else []
    extra += ["--resume", args.resume] if args.resume else []
    extra += ["--extend", args.extend] if args.extend else []
    extra += ["--reuse", args.reuse] if args.reuse else []
    with run_context(config, benchmark.section):
        if launch_wsl(script, args.config, extra_args=extra):
            return
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use the configured WSL CUDA bf16 runtime")
        with timed(f"{benchmark.name.upper()} stage", cuda=True):
            run(config, args, log=logger.info, benchmark=benchmark)


if __name__ == "__main__":
    main()
