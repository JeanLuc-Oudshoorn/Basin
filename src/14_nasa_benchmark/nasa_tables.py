"""The standard format of the NASA benchmark data, and the stage's settings.

`convert_nasa.py` writes one Parquet file per dataset to
`<processed>/tables/`. Every row of such a file is one table of measurements
(see `nasa_sources.Table`), in the same layout whatever the dataset:

    table     name, unique within the dataset
    dataset   name of the dataset
    kind      continuous, trend or waveform
    unit      the physical unit the rows were measured on
    step      what lies between two rows ("0.004 s", "1 flight", ...)
    source    the raw file the rows come from
    rows      number of rows
    columns   names of the sensors
    values    the measurements as 32-bit floats, one column after the other,
              each `rows` long; no value is missing

Each table is its own row group, so one table can be read without the rest.

The same format, cases, models and scores can serve other benchmarks too: a
`Benchmark` says what differs between them.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from nasa_sources import READERS, TITLES, Table

ROOT = Path(__file__).resolve().parents[2]
SECTION = "nasa_benchmark"
DEFAULTS = {
    "raw": "data/05_benchmarks/NASA",
    "processed": "data/05_benchmarks/NASA_processed",
    "results": "results/model/nasa_benchmark",
    "datasets": list(READERS),
    # The names of FakeBench-TS (stage 9), whose model adapters this stage uses.
    "models": [
        "basin",
        "naive",
        "holtwinters",
        "autotheta",
        "autoarima",
        "chronos2",
        "chronos3",
        "timestral",
        "timeh2o",
    ],
    "horizon": 112,
    # A table is cut into windows that do not overlap, their contexts taking
    # these lengths in turn. A table too short for the shortest of them is
    # still used with `short_context_length`, if it is long enough for that.
    "context_lengths": [128, 256, 512, 1024, 2048],
    "short_context_length": 64,
    "max_windows_per_table": 12,
    # More cases than this in a dataset are thinned out evenly.
    "max_cases_per_dataset": 400,
    # A sensor is forecast only if it moves: at least this share of the steps
    # in the context must change its value. Sensors that sit still (a setting,
    # a saturated gauge) have no error scale to compare forecasts on.
    "min_changing_share": 0.05,
    # ... and take at least this many different values there. A gauge that
    # only flips between two or three levels of its converter measures nothing.
    "min_distinct_values": 8,
    # Every case gets at most this many other sensors of its table as past
    # covariates, drawn at random.
    "covariates": {"count": 5, "seed": 14},
    "conversion": {
        "seed": 14,
        "workers": 6,
        "battery_aging_seconds": 10,
        "battery_random_walk_seconds": 10,
        "hirf_points_per_second": 10,
        "transients_per_file": 4,
        "transient_points": 2500,
        "ims_waveforms_per_test": 16,
        "femto_waveforms_per_bearing": 12,
        "capacitor_waveforms": 12,
        "composites_files_per_coupon": 6,
        "composites_paths_per_file": 6,
        "ncmapss_flights_per_engine": 4,
        "satellite_hours_per_table": 2,
    },
}
SCHEMA = pa.schema(
    [
        ("table", pa.string()),
        ("dataset", pa.string()),
        ("kind", pa.string()),
        ("unit", pa.string()),
        ("step", pa.string()),
        ("source", pa.string()),
        ("rows", pa.int32()),
        ("columns", pa.list_(pa.string())),
        ("values", pa.list_(pa.float32())),
    ]
)
CATALOG = "catalog.json"


@dataclass(frozen=True)
class Benchmark:
    """What tells one benchmark run with this stage's code from another."""

    section: str  # its section of the configuration
    name: str  # for headings: "NASA prognostics benchmark"
    about: str  # "datasets of ...", after the number of datasets
    stage: str  # its folder under src/
    defaults: dict
    readers: dict  # dataset -> (number in the source's list or None, reader)
    titles: dict  # dataset -> name for tables and figures
    source: str  # where the raw data comes from
    convert_script: str = "convert_nasa.py"
    cases_script: str = "nasa_cases.py"

    def command(self, script):
        return f"python src/{self.stage}/{script}"


NASA = Benchmark(
    section=SECTION,
    name="NASA prognostics benchmark",
    about="datasets of the NASA Prognostics Data Repository",
    stage="14_nasa_benchmark",
    defaults=DEFAULTS,
    readers=READERS,
    titles=TITLES,
    source="NASA Prognostics Center of Excellence Data Set Repository, "
    "https://www.nasa.gov/intelligent-systems-division/"
    "discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
)


def settings(config, benchmark=NASA):
    """The benchmark's section of the configuration over its defaults."""
    section, defaults = benchmark.section, benchmark.defaults
    given = config.get(section, {})
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown settings in {section}: {', '.join(unknown)}")
    merged = {}
    for key, default in defaults.items():
        value = given.get(key, default)
        if isinstance(default, dict):
            extra = sorted(set(value) - set(default))
            if extra:
                raise ValueError(
                    f"Unknown settings in {section}.{key}: {', '.join(extra)}"
                )
            value = {**default, **value}
        merged[key] = value
    lengths = [*merged["context_lengths"], merged["short_context_length"]]
    horizon = merged["horizon"]
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in lengths):
        raise ValueError(f"{section}: context lengths must be whole numbers above 1")
    if max(lengths) > 2048:
        raise ValueError(f"{section}: a context holds 2,048 points at most")
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or not 1 <= horizon <= 112
    ):
        raise ValueError(f"{section}.horizon must be a whole number from 1 to 112")
    count = merged["covariates"]["count"]
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 5:
        raise ValueError(f"{section}.covariates.count must be a whole number, 0 to 5")
    unknown = sorted(set(merged["datasets"]) - set(benchmark.readers))
    if unknown:
        raise ValueError(f"Unknown datasets in {section}: {', '.join(unknown)}")
    return merged


def processed_directory(options):
    return ROOT / options["processed"]


def tables_path(options, dataset):
    return processed_directory(options) / "tables" / f"{dataset}.parquet"


def min_rows(options):
    """The shortest table a case can be cut from."""
    return options["short_context_length"] + options["horizon"]


def clean(table, shortest):
    """The table as stored: 32-bit, complete, without repeated columns.

    Yields the table, or its stretches without missing values when rows have
    some; stretches shorter than `shortest` rows are dropped. A column that
    repeats an earlier one value for value is dropped.
    """
    values = np.asarray(table.values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(table.columns):
        raise ValueError(f"{table.dataset}/{table.name}: values do not fit the columns")
    keep = []
    for column in range(values.shape[1]):
        if not any(np.array_equal(values[:, column], values[:, k]) for k in keep):
            keep.append(column)
    values = values[:, keep]
    columns = [table.columns[k] for k in keep]
    complete = np.isfinite(values).all(axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], complete, [False]])))
    stretches = [
        (start, end)
        for start, end in zip(edges[::2], edges[1::2])
        if end - start >= shortest
    ]
    for number, (start, end) in enumerate(stretches):
        suffix = f"_{chr(ord('a') + number % 26)}{number // 26 or ''}"
        yield Table(
            table.dataset,
            table.name + (suffix if len(stretches) > 1 else ""),
            table.kind,
            table.unit,
            columns,
            np.ascontiguousarray(values[start:end]),
            table.step,
            table.source,
        )


def as_row(table):
    """One table as a one-row Arrow table of the standard schema."""
    return pa.table(
        {
            "table": [table.name],
            "dataset": [table.dataset],
            "kind": [table.kind],
            "unit": [table.unit],
            "step": [table.step],
            "source": [table.source],
            "rows": [len(table.values)],
            "columns": [list(table.columns)],
            # One column after the other.
            "values": pa.array(
                [np.ascontiguousarray(table.values.T).ravel()],
                type=pa.list_(pa.float32()),
            ),
        },
        schema=SCHEMA,
    )


def read_tables(path):
    """The tables of one dataset's file, one at a time."""
    file = pq.ParquetFile(path)
    for group in range(file.num_row_groups):
        batch = file.read_row_group(group)
        values = batch.column("values").combine_chunks()
        flat = values.values.to_numpy(zero_copy_only=False)
        offsets = values.offsets.to_numpy()
        plain = batch.drop_columns(["values"]).to_pylist()
        for index, row in enumerate(plain):
            block = flat[offsets[index] : offsets[index + 1]]
            yield Table(
                row["dataset"],
                row["table"],
                row["kind"],
                row["unit"],
                row["columns"],
                block.reshape(len(row["columns"]), row["rows"]).T,
                row["step"],
                row["source"],
            )


def read_catalog(options):
    path = processed_directory(options) / CATALOG
    if not path.is_file():
        raise FileNotFoundError(
            f"No converted data in {path.parent}. Make it with the stage's "
            "convert script (stage 14: python src/14_nasa_benchmark/convert_nasa.py)"
        )
    return json.loads(path.read_text(encoding="utf-8"))
