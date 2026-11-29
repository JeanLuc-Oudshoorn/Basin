"""Cut the converted NASA tables into the cases the models are run on.

A case is one request to a model: the last `context_length` points of one
sensor, at most five other sensors of the same table over those same points
(past covariates; nothing of the future), and the 112 points that follow,
which the forecast is scored against.

A table gives several cases if it is long enough, each from its own stretch
of the table: no two windows of a table overlap. The contexts take the
configured lengths in turn, in an order drawn per table, so that every length
is used about equally often wherever the tables allow it. Which sensor is
forecast and which sensors are its covariates is drawn at random per window.

Usage, from the project root (a few minutes, CPU only):

    python src/14_nasa_benchmark/nasa_cases.py

It writes `cases.parquet` and `prepared.json` to the processed folder.
`nasa_benchmark.py` needs nothing but these two files.
"""
# ruff: noqa: E402

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nasa_tables import (
    NASA,
    ROOT,
    processed_directory,
    read_catalog,
    read_tables,
    settings,
    tables_path,
)

CASES = "cases.parquet"
RECORD = "prepared.json"
# Settings the prepared cases depend on; the others only change a run.
CASE_SETTINGS = (
    "datasets",
    "horizon",
    "context_lengths",
    "short_context_length",
    "max_windows_per_table",
    "max_cases_per_dataset",
    "min_changing_share",
    "min_distinct_values",
    "covariates",
)


def case_settings(options):
    return json.loads(json.dumps({key: options[key] for key in CASE_SETTINGS}))


def table_generator(seed, dataset, table):
    """A random generator of this table's own: other tables do not change it."""
    digest = hashlib.sha256(f"{seed}:{dataset}:{table}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def plan_windows(rows, options, rng):
    """[(first row, context length)] of windows that do not overlap.

    The context lengths that fit are taken in turn, in a drawn order, until
    the table is full or holds `max_windows_per_table` windows. What is left
    of the table is spread evenly between the windows; a single window lies
    at a drawn place.
    """
    horizon = options["horizon"]
    lengths = [n for n in options["context_lengths"] if n + horizon <= rows]
    if not lengths and options["short_context_length"] + horizon <= rows:
        lengths = [options["short_context_length"]]
    if not lengths:
        return []
    order = [int(n) for n in rng.permutation(lengths)]
    chosen, used = [], 0
    while len(chosen) < options["max_windows_per_table"]:
        length = order[len(chosen) % len(order)]
        if used + length + horizon > rows:
            fitting = [n for n in lengths if used + n + horizon <= rows]
            if not fitting:
                break
            length = max(fitting)
        chosen.append(length)
        used += length + horizon
    spare = rows - used
    if len(chosen) == 1:
        return [(int(rng.integers(0, spare + 1)), chosen[0])]
    windows, start = [], 0
    for number, length in enumerate(chosen):
        shift = round(number * spare / (len(chosen) - 1))
        windows.append((start + shift, length))
        start += length + horizon
    return windows


def changing_share(values):
    """Share of the steps at which each column [rows, columns] changes."""
    return (np.diff(values, axis=0) != 0).mean(axis=0)


def table_cases(table, options):
    """The cases of one table, and how many windows gave none."""
    rng = table_generator(options["covariates"]["seed"], table.dataset, table.name)
    horizon, count = options["horizon"], options["covariates"]["count"]
    cases, without_target = [], 0
    for start, length in plan_windows(len(table.values), options, rng):
        origin = start + length
        context = table.values[start:origin]
        share = changing_share(context)
        candidates = [
            c
            for c in np.flatnonzero(share >= options["min_changing_share"])
            if len(np.unique(context[:, c])) >= options["min_distinct_values"]
        ]
        if not len(candidates):
            without_target += 1
            continue
        target = int(rng.choice(candidates))
        # A covariate has to move at all; one that sits still says nothing.
        others = [c for c in np.flatnonzero(share > 0) if c != target]
        picked = (
            [int(c) for c in rng.choice(others, min(count, len(others)), False)]
            if others and count
            else []
        )
        cases.append(
            {
                "dataset": table.dataset,
                "table": table.name,
                "kind": table.kind,
                "unit": table.unit,
                "step": table.step,
                "target": table.columns[target],
                "context_length": length,
                "origin": origin,
                "covariates": [table.columns[c] for c in picked],
                "values": table.values[start : origin + horizon, target].copy(),
                # One covariate after the other, each as long as the context.
                "covariate_values": (
                    context[:, picked].T.ravel().copy()
                    if picked
                    else np.empty(0, dtype=np.float32)
                ),
            }
        )
    return cases, without_target


def thin(cases, limit):
    """At most `limit` cases, shared fairly between the units and kinds.

    Every physical unit (a battery, a bearing) and kind of table gets the
    same number of cases; a group with fewer keeps them all and the others
    share what it leaves. Within a group the cases are taken evenly.
    """
    if limit is None or len(cases) <= limit:
        return cases
    groups = {}
    for index, case in enumerate(cases):
        groups.setdefault((case["unit"], case["kind"]), []).append(index)
    keep, left = [], limit
    # Smallest groups first: what they do not use goes to the larger ones.
    ordered = sorted(groups.values(), key=len)
    for position, members in enumerate(ordered):
        share = min(len(members), left // (len(ordered) - position))
        picks = np.unique(np.linspace(0, len(members) - 1, share).round().astype(int))
        keep += [members[i] for i in picks] if share else []
        left -= len(picks) if share else 0
    return [cases[i] for i in sorted(keep)]


def write_cases(cases, path):
    lists = {
        "covariates": pa.list_(pa.string()),
        "values": pa.list_(pa.float32()),
        "covariate_values": pa.list_(pa.float32()),
    }
    table = pa.table(
        {
            name: pa.array([case[name] for case in cases], type=lists.get(name))
            for name in cases[0]
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(directory):
    """(cases as a pandas table, the preparation record); checks they belong together."""
    record = json.loads((directory / RECORD).read_text(encoding="utf-8"))
    path = directory / CASES
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["cases_sha256"]:
        raise ValueError(f"{path} is not the file {RECORD} describes; prepare again")
    return pq.read_table(path).to_pandas(), record


def prepare(config, log=print, benchmark=NASA):
    options = settings(config, benchmark)
    catalog = read_catalog(options)
    cases, audit = [], {}
    for dataset in options["datasets"]:
        if dataset not in catalog["datasets"]:
            raise FileNotFoundError(
                f"{dataset} is not converted yet: "
                f"{benchmark.command(benchmark.convert_script)} --datasets {dataset}"
            )
        found, tables, unused, still = [], 0, 0, 0
        for table in read_tables(tables_path(options, dataset)):
            tables += 1
            made, without_target = table_cases(table, options)
            found += made
            unused += not made
            still += without_target
        kept = thin(found, options["max_cases_per_dataset"])
        audit[dataset] = {
            "tables": tables,
            "tables_without_a_case": unused,
            "windows_without_a_moving_sensor": still,
            "windows": len(found),
            "cases": len(kept),
            "cases_by_kind": dict(Counter(c["kind"] for c in kept)),
            "cases_by_context_length": {
                str(k): v
                for k, v in sorted(Counter(c["context_length"] for c in kept).items())
            },
            "cases_by_covariates": {
                str(k): v
                for k, v in sorted(Counter(len(c["covariates"]) for c in kept).items())
            },
            "tables_with_a_case": len({c["table"] for c in kept}),
        }
        log(
            f"{dataset}: {len(kept)} cases from {audit[dataset]['tables_with_a_case']} tables"
        )
        cases += kept
    for number, case in enumerate(cases):
        case["case"] = number
    directory = processed_directory(options)
    digest = write_cases(cases, directory / CASES)
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": case_settings(options),
        "cases": len(cases),
        "cases_sha256": digest,
        "datasets": audit,
    }
    (directory / RECORD).write_text(json.dumps(record, indent=2), encoding="utf-8")
    log(f"{len(cases)} cases written to {directory}")
    return record


def main(benchmark=NASA, description=__doc__):
    parser = argparse.ArgumentParser(description=description.split("\n\n")[0])
    parser.add_argument("--config", default=str(ROOT / "configs/config.json"))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    record = prepare(config, benchmark=benchmark)
    for dataset, entry in record["datasets"].items():
        print(
            f"  {dataset:22s} {entry['cases']:4d} cases  {entry['cases_by_kind']}  "
            f"contexts {entry['cases_by_context_length']}"
        )


if __name__ == "__main__":
    main()
