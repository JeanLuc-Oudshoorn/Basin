"""Draw an annealing set: fresh tables from the training generator, in a chosen mix.

The generator and its settings are the ones the training corpus came from
(`generate_operational_data.generator_settings`). Tables are drawn one after
another with independent seeds and then either kept or dropped:

1. The `standard` share keeps every table, so it has the natural distribution.
2. For the other categories the generator keeps running, and only tables that
   belong to a category with room left are kept (rejection sampling). A kept
   table is therefore an ordinary draw of the generator, of the wanted kind.

No table is ever copied or repeated, and none comes from the training corpus,
its validation tables or the holdout.

A recipe can add real recorded series to the set (`set.real_data`, a
collection made by src/01_data_generation/real_data_tables.py). Its tables
have the shape of generated ones and are placed next to them, so the later
stages process both together. They are all taken, outside the mix.

A recipe can also add tables of the simplest shapes (`set.basic_shapes`:
level lines, sloped lines and single steps in equal numbers, from
src/01_data_generation/basic_shapes.py), again outside the mix.
"""

import copy
import hashlib
import json
import math
import shutil
import subprocess  # nosec B404
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from annealing_experiment import (
    ROOT,
    SET_FILE,
    basic_shapes_module,
    existing_set,
    process_curves_module,
    quotas,
    real_tables,
    set_definition,
    set_directory,
)
from table_categories import STANDARD, matching_categories, table_statistics

sys.path.insert(0, str(ROOT / "src/01_data_generation"))

# Extra copies of a table (coarser, aggregated, sign-inverted) form a family
# with it. A set holds independent tables only, so each one can be validated on.
INDEPENDENT_TABLES = {
    "coarse_copy_probability": 0.0,
    "aggregate_copy_probability": 0.0,
    "sign_inversion_probability": 0.0,
    "save_scm": False,
    "save_plot": False,
    "save_dag": False,
}
_worker = None


def make_generator(output, seed, source="training", acceptance=None):
    if source == "real_data_imitation":
        from annealing_generator import AnnealingSCMGenerator, settings_digest

        # A recipe decides how tables are tested; without a word from it the
        # environment (BASIN_ANNEALING_ACCEPTANCE) or the generator's default does.
        generator = AnnealingSCMGenerator(output, seed=seed, acceptance=acceptance)
        if generator.filter is not None:
            generator.filter.check_ready()
        return generator, settings_digest()
    from generate_operational_data import generator_settings
    from scm_generator import OperationalSCMGenerator

    settings = dict(generator_settings(), **INDEPENDENT_TABLES, seed=seed)
    digest = hashlib.sha256(
        json.dumps(settings, sort_keys=True, default=str).encode()
    ).hexdigest()
    return OperationalSCMGenerator(output, **settings), digest


def initialize_worker(generator, target, thresholds):
    import pyarrow

    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    global _worker
    _worker = (generator, target, thresholds)


def draw_tables(jobs, worker=None):
    """Draw one table per job; write it if it is wanted. Returns small records.

    A job is (index, seed, trend_free, directory, wanted): `wanted` is None to
    keep the table whatever it is, or the categories that still have room.
    """
    generator, target, thresholds = worker or _worker
    generator = copy.copy(generator)
    records = []
    for index, seed, trend_free, directory, wanted in jobs:
        generator.rng = np.random.default_rng(seed)
        model, frame = generator._sample_accepted_model(trend_free)
        statistics = table_statistics(frame[target])
        matched = matching_categories(statistics, thresholds)
        written = wanted is None or any(category in wanted for category in matched)
        digest = None
        if written:
            generator._write_table(model, frame, directory)
            with (directory / "data.parquet").open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        records.append(
            {
                "candidate": index,
                "seed": seed,
                "trend_free": trend_free,
                "directory": str(directory) if written else None,
                "sha256": digest,
                "matched": matched,
                **statistics,
            }
        )
    return records


def holdout_hashes(base):
    """Checksums of the main run's holdout tables, or None if there is no split yet."""
    split = ROOT / base["paths"]["training"] / "dataset_split.json"
    if not split.is_file():
        return None
    sys.path.insert(0, str(ROOT / "src/06_holdout_test"))
    from startup_cache import load_split

    return set(load_split(split)["source_sha256"].values())


REAL_DATA = "real_data"  # the category of a real table in the table list
PROCESS_CURVE = "process_curve"  # and of a table of process_curves.py
CYCLE = "process_cycle"  # and of a repeating programme of process_curves.py
LEVEL_SHIFT = "process_shift"  # and of levels that shift and stay


def add_real_tables(name, tables_directory, target, thresholds, progress=print):
    """Copy a collection's tables next to the generated ones; returns their records."""
    module = real_tables()
    module.load_collection(name)  # fails with advice if there is no such collection
    collection = module.collection_directory(name)
    listed = pd.read_parquet(collection / "tables.parquet")
    records = []
    for number, row in enumerate(listed.itertuples()):
        path = tables_directory / row.table / "data.parquet"
        path.parent.mkdir()
        shutil.copyfile(collection / "tables" / row.table / "data.parquet", path)
        statistics = table_statistics(pd.read_parquet(path, columns=[target])[target])
        records.append(
            {
                "candidate": -1 - number,
                "seed": -1,
                "trend_free": False,
                "sha256": row.sha256,
                "matched": ",".join(matching_categories(statistics, thresholds)),
                **statistics,
                "category": REAL_DATA,
                "source": path.relative_to(ROOT).as_posix(),
            }
        )
        if (number + 1) % 5000 == 0:
            progress(f"[{number + 1:,}/{len(listed):,} real tables copied]")
    progress(f"{len(records):,} real tables from collection {name!r}")
    return records


def add_basic_shapes(count, seed, tables_directory, run_id, target, thresholds):
    """Write `count` tables of the simplest shapes; returns their records."""
    shapes = basic_shapes_module()
    wanted = quotas(count, {kind: 1 / len(shapes.SHAPES) for kind in shapes.SHAPES})
    kinds = [kind for kind in shapes.SHAPES for _ in range(wanted[kind])]
    records = []
    for number, kind in enumerate(kinds):
        # A stream of its own per table, apart from the generator's streams.
        table_seed = [seed, number, 0xBA51C]
        frame, _ = shapes.shape_table(kind, np.random.default_rng(table_seed))
        path = tables_directory / f"table_{run_id}_basic_{number:08d}" / "data.parquet"
        path.parent.mkdir()
        frame.to_parquet(path, engine="pyarrow", index=False, compression="zstd")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        statistics = table_statistics(frame[target])
        records.append(
            {
                "candidate": -1 - number,
                "seed": -1,
                "trend_free": kind != "slope",
                "sha256": digest,
                "matched": ",".join(matching_categories(statistics, thresholds)),
                **statistics,
                "category": f"basic_{kind}",
                "source": path.relative_to(ROOT).as_posix(),
            }
        )
    return records


def add_shape_tables(
    draw,
    label,
    category,
    count,
    seed,
    salt,
    tables_directory,
    run_id,
    target,
    thresholds,
):
    """Write `count` tables that `draw(rng)` makes; returns their records."""
    records = []
    for number in range(count):
        # A stream of its own per table, apart from the generator's streams.
        frame, _ = draw(np.random.default_rng([seed, number, salt]))
        path = (
            tables_directory / f"table_{run_id}_{label}_{number:08d}" / "data.parquet"
        )
        path.parent.mkdir()
        frame.to_parquet(path, engine="pyarrow", index=False, compression="zstd")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        statistics = table_statistics(frame[target])
        records.append(
            {
                "candidate": -1 - number,
                "seed": -1,
                "trend_free": False,
                "sha256": digest,
                "matched": ",".join(matching_categories(statistics, thresholds)),
                **statistics,
                "category": category,
                "source": path.relative_to(ROOT).as_posix(),
            }
        )
    return records


def add_process_curves(count, seed, *where):
    """Write `count` tables of one-way processes; returns their records."""
    draw = process_curves_module().curve_table
    return add_shape_tables(draw, "curve", PROCESS_CURVE, count, seed, 0xC0A5E, *where)


def add_cycles(count, seed, *where):
    """Write `count` tables of a shape that repeats exactly; returns their records."""
    draw = process_curves_module().cycle_table
    return add_shape_tables(draw, "cycle", CYCLE, count, seed, 0xC1C1E, *where)


def add_level_shifts(count, seed, *where):
    """Write `count` tables of levels that shift and stay; returns their records."""
    draw = process_curves_module().shift_table
    return add_shape_tables(draw, "shift", LEVEL_SHIFT, count, seed, 0x5F1F7, *where)


def build_set(
    recipe,
    base,
    *,
    workers=6,
    batch_size=16,
    max_candidates_per_table=400,
    check_holdout=True,
    progress=print,
):
    """Create the set of a recipe, or return the finished one of the same definition."""
    saved = existing_set(recipe, base)
    if saved is not None:
        progress(f"Annealing set {recipe['set']['name']!r} exists and matches: reused")
        return saved
    chosen = recipe["set"]
    # Before anything is drawn: fails if the recipe names real tables that
    # have not been made.
    definition = set_definition(recipe, base)
    targets = base["data"]["targets"]
    if len(targets) != 1:
        raise ValueError("Annealing categories are defined for a single target column")
    directory = set_directory(chosen["name"])
    date = datetime.now(timezone.utc).date().isoformat()
    tables_directory = directory / "generated" / date
    tables_directory.mkdir(parents=True)  # fails if the set folder already exists
    generator, settings_digest = None, None
    if chosen["tables"]:
        generator, settings_digest = make_generator(
            directory / "generated",
            chosen["seed"],
            chosen.get("generator", "training"),
            chosen.get("acceptance"),
        )
    run_id = hashlib.sha256(f"{chosen['name']}:{chosen['seed']}".encode()).hexdigest()[
        :12
    ]
    wanted_counts = quotas(chosen["tables"], chosen["mix"])
    standard = wanted_counts.get(STANDARD, 0)
    order = [category for category in chosen["mix"] if category != STANDARD]
    filled = {category: 0 for category in order}
    limit = standard + max_candidates_per_table * (chosen["tables"] - standard)
    sealed = None
    started = reported = perf_counter()

    def open_categories():
        return [c for c in order if filled[c] < wanted_counts[c]]

    def job(number, wanted):
        # Each candidate has its own random stream, fixed by the set seed and
        # its number: neither batch size nor worker count changes a table.
        rng = np.random.default_rng([chosen["seed"], number])
        return (
            number,
            int(rng.integers(0, 2**63)),
            bool(rng.random() < generator.trend_free_fraction),
            tables_directory / f"table_{run_id}_{number:08d}",
            wanted,
        )

    def jobs():
        index = 0
        while index < limit and (index < standard or open_categories()):
            stop = min(limit, index + batch_size)
            if index < standard:
                stop = min(stop, standard)
            wanted = None if index < standard else tuple(open_categories())
            yield [job(number, wanted) for number in range(index, stop)]
            index = stop

    accepted, seen, matches = [], 0, {category: 0 for category in order}

    def take(records):
        """Apply results in candidate order, so the set depends on the seed alone."""
        nonlocal seen
        for record in records:
            seen += 1
            for category in record["matched"]:
                if category in matches:
                    matches[category] += 1
            if record["candidate"] < standard:
                category = STANDARD
            else:
                category = next(
                    (c for c in open_categories() if c in record["matched"]), None
                )
            if category is None:
                if record["directory"]:
                    # Written while its category still had room, filled since.
                    shutil.rmtree(record["directory"])
                continue
            if category != STANDARD:
                filled[category] += 1
            path = Path(record["directory"]) / "data.parquet"
            accepted.append(
                dict(
                    record,
                    category=category,
                    matched=",".join(record["matched"]),
                    source=path.relative_to(ROOT).as_posix(),
                )
            )

    def report(force=False):
        nonlocal reported
        now = perf_counter()
        if force or now - reported >= 10:
            reported = now
            progress(
                f"[{len(accepted):,}/{chosen['tables']:,} tables kept] drawn {seen:,} | "
                + " | ".join(f"{c} {filled[c]:,}/{wanted_counts[c]:,}" for c in order)
                + f" | {seen / max(now - started, 1e-9):.1f} tables/s"
            )

    source = jobs()
    worker = (generator, targets[0], chosen["categories"])
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if not chosen["tables"]:
        pass  # A set of real tables only: nothing to draw.
    elif workers == 1 or not main_file or not Path(main_file).is_file():
        for batch in source:
            take(draw_tables(batch, worker))
            report()
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=initialize_worker,
            initargs=worker,
        ) as executor:
            pending = []
            while True:
                # A batch is planned only when the results before it leave room,
                # so at most 2 x workers batches are ever drawn in vain.
                while len(pending) < 2 * workers:
                    batch = next(source, None)
                    if batch is None:
                        break
                    pending.append(executor.submit(draw_tables, batch))
                if not pending:
                    break
                take(pending.pop(0).result())
                report()
    report(force=True)
    missing = {c: wanted_counts[c] - filled[c] for c in open_categories()}
    if missing:
        raise RuntimeError(
            f"Stopped after {seen:,} drawn tables with categories still short: {missing}. "
            f"Share of drawn tables per category: "
            f"{ {c: round(matches[c] / seen, 5) for c in order} }. Lower the share, "
            f"relax the thresholds, or raise max_candidates_per_table. The unfinished "
            f"set is in {directory}."
        )
    accepted = [
        {key: value for key, value in record.items() if key != "directory"}
        for record in accepted
    ]
    if "real_data" in chosen:
        accepted += add_real_tables(
            chosen["real_data"],
            tables_directory,
            targets[0],
            chosen["categories"],
            progress,
        )
    if "basic_shapes" in chosen:
        accepted += add_basic_shapes(
            chosen["basic_shapes"],
            chosen["seed"],
            tables_directory,
            run_id,
            targets[0],
            chosen["categories"],
        )
        progress(f"{chosen['basic_shapes']:,} tables of basic shapes")
    if "process_curves" in chosen:
        accepted += add_process_curves(
            chosen["process_curves"],
            chosen["seed"],
            tables_directory,
            run_id,
            targets[0],
            chosen["categories"],
        )
        progress(f"{chosen['process_curves']:,} tables of one-way processes")
    if "cycles" in chosen:
        accepted += add_cycles(
            chosen["cycles"],
            chosen["seed"],
            tables_directory,
            run_id,
            targets[0],
            chosen["categories"],
        )
        progress(f"{chosen['cycles']:,} tables of exact cycles")
    if "level_shifts" in chosen:
        accepted += add_level_shifts(
            chosen["level_shifts"],
            chosen["seed"],
            tables_directory,
            run_id,
            targets[0],
            chosen["categories"],
        )
        progress(f"{chosen['level_shifts']:,} tables of level shifts")
    frame = pd.DataFrame(accepted)
    if not chosen["tables"]:
        check_holdout = False  # Real tables cannot be holdout tables.
    if check_holdout and chosen.get("generator", "training") != "training":
        # The holdout tables come from the training generator. Another
        # generator cannot draw the same table, and the comparison would
        # read the main run's whole split file (gigabytes) for nothing.
        check_holdout = False
        progress(
            "Holdout overlap not checked: the tables are not from the training generator"
        )
    if check_holdout:
        sealed = holdout_hashes(base)
        if sealed is None:
            progress("No main-run split found: holdout overlap not checked")
        elif sealed & set(frame.sha256):
            raise RuntimeError(
                f"{len(sealed & set(frame.sha256))} tables of this set are identical to "
                "holdout tables of the main run. Use another set.seed. The unfinished "
                f"set is in {directory}."
            )
    frame.to_parquet(directory / "tables.parquet", index=False)
    natural = {category: matches[category] / seen for category in order}
    standard_share = wanted_counts.get(STANDARD, 0) / max(chosen["tables"], 1)
    summary = {
        "schema": 1,
        "definition": definition,
        "date": date,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": perf_counter() - started,
        "tables": len(frame),
        "tables_by_category": frame.category.value_counts().to_dict(),
        "generated_tables": chosen["tables"],
        "basic_shape_tables": chosen.get("basic_shapes", 0),
        "process_curve_tables": chosen.get("process_curves", 0),
        "cycle_tables": chosen.get("cycles", 0),
        "level_shift_tables": chosen.get("level_shifts", 0),
        "real_tables": int((frame.category == REAL_DATA).sum()),
        "drawn_tables": seen,
        # Among all drawn tables, before any selection: how common each kind is.
        "natural_share": natural,
        # Share of the finished set that belongs to each kind, counting the
        # tables of that kind that the standard part contains anyway.
        "effective_share": {
            category: float(
                frame.matched.str.split(",").map(lambda m: category in m).mean()
            )
            for category in order
        },
        "expected_share": {
            category: chosen["mix"][category] + standard_share * natural[category]
            for category in order
        },
        "generator_settings_sha256": settings_digest,
        "generator_commit": _commit(),
        "holdout_overlap_checked": bool(check_holdout and sealed is not None),
        "table_list": "tables.parquet",
    }
    (directory / SET_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _commit():
    try:
        return subprocess.run(  # nosec B603 B607
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def expected_draws(recipe, natural):
    """Rough number of tables to draw, given each category's natural share."""
    wanted = quotas(recipe["set"]["tables"], recipe["set"]["mix"])
    extra = max(
        (
            wanted[category] / natural[category]
            for category in wanted
            if category != STANDARD and natural.get(category)
        ),
        default=0,
    )
    return math.ceil(wanted.get(STANDARD, 0) + extra)
