"""Convert the NASA Prognostics Data Repository downloads to one format.

The downloads in `data/05_benchmarks/NASA` come as MATLAB structures, HDF5
files and text files in nested archives, each dataset in its own layout. This
script reads them with `nasa_sources.py` and writes every dataset as tables of
one standard layout (see `nasa_tables.py`) to `<processed>/tables/`, with a
`catalog.json` that says what each dataset holds and what was left out.

Usage, from the project root (CPU only; about an hour for everything, most of
it the MOSFET and bearing data):

    python src/14_nasa_benchmark/convert_nasa.py
    python src/14_nasa_benchmark/convert_nasa.py --datasets milling turbofan

A dataset that is already converted is skipped unless `--again` is given. The
raw downloads are only read. The IMS bearing archive is unpacked to
`<processed>/_work` first (7 GB); that folder is removed afterwards unless
`--keep-work` is given.
"""
# ruff: noqa: E402

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nasa_tables import (
    CATALOG,
    NASA,
    ROOT,
    SCHEMA,
    as_row,
    clean,
    min_rows,
    processed_directory,
    settings,
    tables_path,
)


def convert_dataset(dataset, options, log=print, benchmark=NASA):
    """Write one dataset's tables; returns its catalog entry."""
    number, reader = benchmark.readers[dataset]
    target = tables_path(options, dataset)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    reader_options = {
        **options["conversion"],
        "work": str(processed_directory(options) / "_work"),
        "shortest_table": min_rows(options),
    }
    started = perf_counter()
    names, kinds, rows_by_kind = set(), Counter(), Counter()
    units, columns, steps, sources = set(), {}, Counter(), set()
    dropped = 0
    with pq.ParquetWriter(partial, SCHEMA, compression="zstd") as writer:
        for raw in reader(ROOT / options["raw"], reader_options):
            kept = list(clean(raw, min_rows(options)))
            dropped += not kept
            for table in kept:
                if table.name in names:
                    raise ValueError(f"{dataset}: two tables are named {table.name}")
                names.add(table.name)
                writer.write_table(as_row(table))
                kinds[table.kind] += 1
                rows_by_kind[table.kind] += len(table.values)
                units.add(table.unit)
                steps[f"{table.kind}: {table.step}"] += 1
                sources.add(table.source.split("/")[0])
                for column in table.columns:
                    columns[column] = None
                if len(names) % 100 == 0:
                    log(f"  {dataset}: {len(names)} tables")
    partial.replace(target)
    entry = {
        "title": benchmark.titles[dataset],
        **({"nasa_number": number} if benchmark is NASA else {}),
        "about": " ".join(reader.__doc__.split()),
        "tables": len(names),
        "tables_by_kind": dict(kinds),
        "rows_by_kind": dict(rows_by_kind),
        "units": len(units),
        "columns": list(columns),
        "steps": dict(steps),
        "raw_files": sorted(sources),
        "tables_too_short_or_incomplete": int(dropped),
        "seconds": round(perf_counter() - started, 1),
        "converted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "conversion": options["conversion"],
        "shortest_table": min_rows(options),
    }
    target.with_suffix(".json").write_text(json.dumps(entry, indent=2), "utf-8")
    log(
        f"{dataset}: {len(names)} tables ({dict(kinds)}), "
        f"{sum(rows_by_kind.values()):,} rows, {entry['seconds']:.0f} s"
    )
    return entry


def write_catalog(options, benchmark=NASA):
    """`catalog.json`: every converted dataset's entry, in the readers' order."""
    directory = processed_directory(options)
    datasets = {}
    for dataset in benchmark.readers:
        path = tables_path(options, dataset).with_suffix(".json")
        if path.is_file() and tables_path(options, dataset).is_file():
            datasets[dataset] = json.loads(path.read_text(encoding="utf-8"))
    catalog = {
        "source": benchmark.source,
        "format": "one Parquet file per dataset in tables/, one table per row "
        "group; see src/14_nasa_benchmark/nasa_tables.py",
        "datasets": datasets,
    }
    (directory / CATALOG).write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def main(benchmark=NASA, description=__doc__):
    parser = argparse.ArgumentParser(description=description.split("\n\n")[0])
    parser.add_argument("--config", default=str(ROOT / "configs/config.json"))
    parser.add_argument("--datasets", nargs="+", choices=list(benchmark.readers))
    parser.add_argument(
        "--again", action="store_true", help="convert datasets that are already done"
    )
    parser.add_argument(
        "--keep-work", action="store_true", help="keep the unpacked IMS archive"
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    options = settings(config, benchmark)
    for dataset in args.datasets or options["datasets"]:
        if tables_path(options, dataset).is_file() and not args.again:
            print(f"{dataset}: already converted")
            continue
        convert_dataset(dataset, options, benchmark=benchmark)
    catalog = write_catalog(options, benchmark)
    if not args.keep_work:
        shutil.rmtree(processed_directory(options) / "_work", ignore_errors=True)
    for dataset, entry in catalog["datasets"].items():
        print(f"{dataset:22s} {entry['tables']:5d} tables  {entry['tables_by_kind']}")


if __name__ == "__main__":
    main()
