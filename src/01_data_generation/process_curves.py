"""Tables of processes that move in one direction for a long time.

The training generator builds series that come back: cycles, jumps to and
fro, noise around a level. A model trained on them alone expects a rising
series to turn round, and it does so on the series of real equipment that
only charge, heat up, wear, fill or settle (the development set showed it:
Basin followed a straight or bending line for some thirty points and then
fell back to an earlier level, where the other models went on).

A table here is one such process. Its outcome is a chain of stretches, each
of which continues from where the one before ended, or starts with a jump:

    hold      stays at its level
    line      a straight line
    approach  settles towards a level, fast at first and ever more slowly
              (charging, warming up, a tank filling)
    power     a line that bends: growth that speeds up or levels off
    sigmoid   an S between two levels

A table has one stretch (the whole table is one curve), a few, or many. In a
quarter of the tables the stretches are levels from a short list that the
process returns to (operating points), reached at once or by settling.
Measurement noise is absent, small, or a grid the values are rounded to.
Up to three covariates can go with the outcome: what was asked of the process
(it changes where the stretches change), a second reading of the same process
and a reading that has nothing to do with it.

A table has the form of a generated one: `time_index` (0, 1, 2, ...),
`outcome` and `covariate_NN` columns, between 112 and 2,056 rows. An
annealing recipe adds such tables with `set.process_curves` (see
src/10_annealing/README.md), and a run of the training generator writes a
fixed number of them next to its own tables (`write_run_tables`, called by
generate_operational_data.py).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from basic_shapes import (
    CYCLE,
    CYCLE_FORMS,
    FULL_LENGTH_PROBABILITY,
    MAX_ROWS,
    MIN_ROWS,
    _level,
    _size,
    cycle_form,
    cycle_values,
    shape_table,
)

# Changing how a table is drawn changes the tables of a seed: count up, so
# that sets made before are not taken for sets made after.
VERSION = 1
STRETCHES = ("hold", "line", "approach", "power", "sigmoid")
# How likely each kind of stretch is. Lines and settling curves are what the
# real series show most.
STRETCH_SHARES = (0.12, 0.30, 0.30, 0.18, 0.10)
# The shortest stretch, in rows. A forecast is 112 rows long: many stretches
# should last longer than that.
SHORTEST_STRETCH = 24
# The share of tables whose stretches are levels from a short list.
OPERATING_POINTS_SHARE = 0.25
# The share of tables that are a single stretch, and that are two.
ONE_STRETCH_SHARE = 0.30
TWO_STRETCHES_SHARE = 0.25
MOST_STRETCHES = 10
# A stretch starts with a jump this often; the others continue.
JUMP_SHARE = 0.25
MOST_COVARIATES = 3
COVARIATE_SHARE = 0.55


def _cuts(rows, count, rng, shortest=None):
    """Where `count` stretches of at least `shortest` rows begin and end."""
    shortest = SHORTEST_STRETCH if shortest is None else shortest
    count = max(1, min(count, rows // shortest))
    spare = rows - count * shortest
    shares = rng.dirichlet(np.full(count, 0.8))
    lengths = shortest + np.floor(shares * spare).astype(int)
    lengths[int(rng.integers(count))] += rows - lengths.sum()
    return np.r_[0, np.cumsum(lengths)]


def stretch(kind, length, start, size, rng):
    """`length` values of one stretch that begins at `start`."""
    position = np.arange(length) / max(length - 1, 1)
    change = size * float(rng.uniform(0.1, 1.0)) * (1.0 if rng.random() < 0.5 else -1.0)
    if kind == "hold":
        return np.full(length, float(start))
    if kind == "line":
        return start + change * position
    if kind == "approach":
        # The time the process needs to close 63% of the distance, from a
        # twentieth of the stretch (it has settled long before the end) to
        # three times the stretch (it has only begun).
        time = length * float(10 ** rng.uniform(-1.3, 0.5))
        return start + change * (1 - np.exp(-np.arange(length) / time))
    if kind == "power":
        bend = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        return start + change * position**bend
    if kind == "sigmoid":
        middle = float(rng.uniform(0.25, 0.75))
        width = float(rng.uniform(0.03, 0.2))
        curve = 1 / (1 + np.exp(-(position - middle) / width))
        curve = (curve - curve[0]) / max(curve[-1] - curve[0], 1e-12)
        return start + change * curve
    raise ValueError(f"Unknown stretch {kind!r}; known: {STRETCHES}")


def chain(rows, level, size, rng):
    """A chain of stretches; returns the values, the cuts and the kinds."""
    draw = rng.random()
    if draw < ONE_STRETCH_SHARE:
        count = 1
    elif draw < ONE_STRETCH_SHARE + TWO_STRETCHES_SHARE:
        count = 2
    else:
        count = int(rng.integers(3, MOST_STRETCHES + 1))
    cuts = _cuts(rows, count, rng)
    count = len(cuts) - 1
    values, kinds, start, visited = np.empty(rows), [], level, [level]
    for begin, end in zip(cuts[:-1], cuts[1:]):
        kind = str(rng.choice(STRETCHES, p=STRETCH_SHARES))
        if count == 1 and kind == "hold":
            kind = "line"  # a level line is a basic shape, not a process
        if begin and rng.random() < JUMP_SHARE:
            # A jump to a new level, or back to one the process was at before.
            if rng.random() < 0.4:
                start = float(rng.choice(visited))
            else:
                start = start + size * float(rng.uniform(0.1, 1.0)) * (
                    1.0 if rng.random() < 0.5 else -1.0
                )
        values[begin:end] = stretch(kind, end - begin, start, size, rng)
        start = float(values[end - 1])
        visited.append(start)
        kinds.append(kind)
    return values, cuts, kinds


def operating_points(rows, level, size, rng):
    """Levels from a short list, held for a while each.

    The process moves to the next level at once, or settles towards it with
    one settling time for the whole table. Returns the values, the cuts and
    the level that was asked for at every row.
    """
    levels = level + size * rng.uniform(-1, 1, int(rng.integers(2, 6)))
    cuts = _cuts(rows, int(rng.integers(2, MOST_STRETCHES + 1)), rng)
    count = len(cuts) - 1
    if rng.random() < 0.4 and count >= 4:
        # A programme of a few levels that is run again and again.
        programme = rng.integers(len(levels), size=int(rng.integers(2, 5)))
        chosen = np.resize(programme, count)
    else:
        chosen = rng.integers(len(levels), size=count)
    for index in range(1, count):  # never the same level twice in a row
        if chosen[index] == chosen[index - 1]:
            chosen[index] = (chosen[index] + 1) % len(levels)
    asked = np.repeat(levels[chosen], np.diff(cuts))
    if rng.random() < 0.5:
        return asked.copy(), cuts, asked
    time = float(10 ** rng.uniform(0.3, 1.8))  # 2 to 63 rows
    keep = float(np.exp(-1 / time))
    values, current = np.empty(rows), float(asked[0])
    for row in range(rows):
        current = asked[row] + (current - asked[row]) * keep
        values[row] = current
    return values, cuts, asked


def measured(values, size, rng):
    """The values as a sensor reads them: exact, with noise, or on a grid."""
    draw = rng.random()
    if draw < 0.45:
        spread = size * 10 ** rng.uniform(-3.5, -1.3)
        values = values + rng.normal(0, spread, len(values))
    elif draw < 0.55:
        # Noise that wanders: a slow drift on top of the process.
        wander = np.cumsum(rng.normal(0, 1, len(values)))
        wander -= np.linspace(0, wander[-1], len(values))
        largest = max(float(np.abs(wander).max()), 1e-12)
        values = values + wander / largest * size * 10 ** rng.uniform(-2.5, -1.3)
    if rng.random() < 0.25:
        grid = size * 10 ** rng.uniform(-3.0, -1.5)
        values = np.round(values / grid) * grid
    return values


def covariates(rows, cuts, asked, rng):
    """Up to MOST_COVARIATES columns that go with the outcome."""
    columns = []
    if rng.random() >= COVARIATE_SHARE:
        return columns
    for _ in range(int(rng.integers(1, MOST_COVARIATES + 1))):
        kind = str(rng.choice(("asked", "second", "unrelated"), p=(0.4, 0.35, 0.25)))
        level, size = _level(rng), _size(rng, -1, 2.5)
        if kind == "asked":
            # What was asked of the process: a level per stretch.
            if asked is not None and rng.random() < 0.7:
                spread = max(float(np.ptp(asked)), 1e-12)
                column = level + size * (asked - asked.min()) / spread
            else:
                column = np.repeat(
                    level + size * rng.uniform(-1, 1, len(cuts) - 1), np.diff(cuts)
                )
        elif kind == "second":
            # Another reading of the same process: curves of its own between
            # the same moments of change.
            column, start = np.empty(rows), level
            for begin, end in zip(cuts[:-1], cuts[1:]):
                form = str(rng.choice(STRETCHES, p=STRETCH_SHARES))
                column[begin:end] = stretch(form, end - begin, start, size, rng)
                start = float(column[end - 1])
            column = measured(column, size, rng)
        elif rng.random() < 0.5:
            column = level + size * 0.1 * rng.normal(0, 1, rows)
        else:
            column = level + size * 0.02 * np.cumsum(rng.normal(0, 1, rows))
        columns.append(column)
    return columns


def curve_table(rng):
    """One table (a frame as the generators write it) and its description."""
    if rng.random() < FULL_LENGTH_PROBABILITY:
        rows = MAX_ROWS
    else:
        rows = int(rng.integers(MIN_ROWS, MAX_ROWS + 1))
    while True:
        level, size = _level(rng), _size(rng, -1, 2.5)
        if rng.random() < OPERATING_POINTS_SHARE:
            values, cuts, asked = operating_points(rows, level, size, rng)
            description = {"process": "operating_points"}
        else:
            values, cuts, kinds = chain(rows, level, size, rng)
            asked = None
            description = {"process": "chain", "kinds": ",".join(kinds)}
        values = measured(values, size, rng)
        if np.ptp(values) > 0:  # a level line is a basic shape, not a process
            break
    columns = {"time_index": np.arange(rows, dtype=np.int64), "outcome": values}
    for number, column in enumerate(covariates(rows, cuts, asked, rng), 1):
        columns[f"covariate_{number:02d}"] = column
    description.update(
        rows=rows,
        level=level,
        size=size,
        stretches=len(cuts) - 1,
        covariates=len(columns) - 2,
    )
    return pd.DataFrame(columns), description


def cycle_table(rng):
    """A machine that runs the same programme again and again.

    The outcome is one shape repeated without change, 8 to 1,000 rows long,
    in three tables of ten on a line that rises, falls or bends (a cycle of
    basic_shapes.py), as a sensor reads it. Up to three
    covariates go with it: other readings of the same machine, which repeat
    after the same number of rows with a shape of their own, and readings
    that have nothing to do with it.
    """
    frame, description = shape_table(CYCLE, rng)
    outcome = measured(frame["outcome"].to_numpy(), description["size"], rng)
    return _cycle_frame(outcome, description, rng)


def _cycle_frame(outcome, description, rng):
    """The table of a cycle: the outcome and the readings that go with it."""
    rows, period = len(outcome), description["period"]
    columns = {
        "time_index": np.arange(rows, dtype=np.int64),
        "outcome": outcome,
    }
    count = int(rng.integers(1, MOST_COVARIATES + 1))
    if rng.random() >= COVARIATE_SHARE:
        count = 0
    for number in range(1, count + 1):
        level, size = _level(rng), _size(rng, -1, 2.5)
        if rng.random() < 0.7:
            shape = cycle_form(str(rng.choice(CYCLE_FORMS)), rng)
            position = (np.arange(rows) / period + rng.uniform(0, 1)) % 1.0
            column = measured(level + size * shape(position), size, rng)
        elif rng.random() < 0.5:
            column = level + size * 0.1 * rng.normal(0, 1, rows)
        else:
            column = level + size * 0.02 * np.cumsum(rng.normal(0, 1, rows))
        columns[f"covariate_{number:02d}"] = column
    description.update(process="cycle", covariates=count)
    return pd.DataFrame(columns), description


# Level shifts: the share of tables in which every level lasts longer than a
# forecast is long (so that after a shift the level is sure to stay), that
# length, the most levels of a table, and how a shift happens.
LONG_LEVELS_SHARE = 0.6
LONG_LEVEL = 128
MOST_LEVELS = 16
SETTLING_SHIFT_SHARE = 0.25
OVERSHOOT_SHARE = 0.15


def level_shifts(rows, level, size, rng):
    """Levels that are new every time, held for a while each.

    A shift is between 3% and 100% of the size of the process, up or down
    from the level before, so no level comes back. The process moves at once,
    settles towards the new level, or overshoots it and falls back within a
    few rows. Returns the values, the cuts and the level asked for at every
    row.
    """
    shortest = SHORTEST_STRETCH
    if rows >= 2 * LONG_LEVEL and rng.random() < LONG_LEVELS_SHARE:
        shortest = LONG_LEVEL
    most = max(2, min(MOST_LEVELS, rows // shortest))
    cuts = _cuts(rows, int(rng.integers(2, most + 1)), rng, shortest)
    count = len(cuts) - 1
    shifts = size * 10 ** rng.uniform(-1.5, 0, count) * rng.choice([-1.0, 1.0], count)
    shifts[0] = 0.0
    levels = level + np.cumsum(shifts)
    asked = np.repeat(levels, np.diff(cuts))
    draw = rng.random()
    if draw < SETTLING_SHIFT_SHARE:
        time = float(10 ** rng.uniform(0.3, 1.3))  # 2 to 20 rows
        keep = float(np.exp(-1 / time))
        values, current = np.empty(rows), float(asked[0])
        for row in range(rows):
            current = asked[row] + (current - asked[row]) * keep
            values[row] = current
        return values, cuts, asked
    values = asked.copy()
    if draw < SETTLING_SHIFT_SHARE + OVERSHOOT_SHARE:
        time = float(rng.uniform(1, 8))
        beyond = float(rng.uniform(0.2, 1.5)) * (1.0 if rng.random() < 0.7 else -1.0)
        for index in range(1, count):
            length = cuts[index + 1] - cuts[index]
            decay = np.exp(-np.arange(length) / time)
            values[cuts[index] : cuts[index + 1]] += beyond * shifts[index] * decay
    return values, cuts, asked


def shift_table(rng):
    """A process that moves to a new level now and then, and stays there.

    After a shift the best forecast is the new level: the level before does
    not come back. Noise and covariates are those of the one-way processes.
    """
    if rng.random() < FULL_LENGTH_PROBABILITY:
        rows = MAX_ROWS
    else:
        rows = int(rng.integers(MIN_ROWS, MAX_ROWS + 1))
    level, size = _level(rng), _size(rng, -1, 2.5)
    values, cuts, asked = level_shifts(rows, level, size, rng)
    columns = {
        "time_index": np.arange(rows, dtype=np.int64),
        "outcome": measured(values, size, rng),
    }
    for number, column in enumerate(covariates(rows, cuts, asked, rng), 1):
        columns[f"covariate_{number:02d}"] = column
    description = {
        "process": "level_shifts",
        "rows": rows,
        "level": level,
        "size": size,
        "shifts": len(cuts) - 2,
        "covariates": len(columns) - 2,
    }
    return pd.DataFrame(columns), description


# Long cycles: the longest period (rows), so that a full table still holds
# the 112 rows after one whole cycle twice over, and the share of tables read
# with heavy noise.
LONGEST_LONG_CYCLE = MAX_ROWS - 2 * 112
NOISY_LONG_CYCLE_SHARE = 0.3


def long_cycle_table(rng):
    """A programme so long that the table holds it only a few times, or once.

    The table has the full length. Its cycle is one of basic_shapes.py with
    the limit on the period lifted: half of the periods lie between a quarter
    of LONGEST_LONG_CYCLE and all of it (458 to 1,832 rows), the others
    anywhere from 8 rows up. What comes next can then be read off the table
    one period back, up to 1,832 rows, and with a period over half the table
    it has been seen once only. Three tables of ten are read with heavy noise
    (5% to 30% of the size of the cycle), the others as a sensor reads a
    cycle. Covariates are those of the repeating programmes.
    """
    values, description = cycle_values(MAX_ROWS, rng, longest=LONGEST_LONG_CYCLE)
    size = description["size"]
    if rng.random() < NOISY_LONG_CYCLE_SHARE:
        spread = size * 10 ** rng.uniform(-1.3, -0.5)
        outcome = values + rng.normal(0, spread, len(values))
        description["noise"] = float(spread)
    else:
        outcome = measured(values, size, rng)
    frame, description = _cycle_frame(outcome, description, rng)
    description.update(process="long_cycle", rows=len(frame))
    return frame, description


# Fast cycles: the rows one turn takes (more than two, or the readings could
# not show it), the share of tables in which that is a whole number, in which
# a second oscillation runs along, in which the swing changes slowly, in
# which the level drifts, and which are read with heavy noise.
FASTEST_CYCLE = 2.1
SLOWEST_FAST_CYCLE = 12.0
SLOWEST_SECOND_CYCLE = 64.0
WHOLE_FAST_CYCLE_SHARE = 0.25
SECOND_CYCLE_SHARE = 0.4
SWELL_SHARE = 0.3
FAST_CYCLE_DRIFT_SHARE = 0.2
NOISY_FAST_CYCLE_SHARE = 0.3


def _fast_wave(row, period, rng):
    """A turn of `period` rows, with the harmonics the readings can show."""
    most = max(1, min(4, int(period / 2.2)))
    orders = np.arange(1, int(rng.integers(1, most + 1)) + 1)
    sizes = rng.uniform(0.2, 1.0, len(orders)) / orders ** rng.uniform(0.5, 2.0)
    sizes[0] = 1.0
    phases = rng.uniform(0, 2 * np.pi, len(orders))
    angle = 2 * np.pi * np.outer(row / period, orders) + phases
    return (np.sin(angle) * sizes).sum(axis=1)


def fast_cycle_table(rng):
    """An oscillation of a few rows per turn that goes on unchanged.

    A shaft, a cutting edge or a mains current read not much faster than it
    turns: one turn takes 2.1 to 12 rows, and in three tables of four not a
    whole number of rows, so that no stretch of the table repeats an earlier
    one row for row although the oscillation never changes. The cycles of
    basic_shapes.py start at 8 rows, and a model trained on them alone lets
    such an oscillation die out within some twenty rows of its forecast.
    In some tables a second oscillation of another period runs along (the
    two beat), the swing grows and shrinks slowly, or the level drifts.
    Three tables of ten are read with heavy noise (5% to 30% of the swing),
    the others as a sensor reads a cycle. Covariates are those of the
    repeating programmes.
    """
    if rng.random() < FULL_LENGTH_PROBABILITY:
        rows = MAX_ROWS
    else:
        rows = int(rng.integers(MIN_ROWS, MAX_ROWS + 1))
    level, size = _level(rng), _size(rng, -1, 2.5)
    period = float(
        np.exp(rng.uniform(np.log(FASTEST_CYCLE), np.log(SLOWEST_FAST_CYCLE)))
    )
    if rng.random() < WHOLE_FAST_CYCLE_SHARE:
        period = float(max(3, round(period)))
    row = np.arange(rows)
    values = _fast_wave(row, period, rng)
    description = {"level": level, "size": size, "period": period}
    if rng.random() < SECOND_CYCLE_SHARE:
        second = float(
            np.exp(rng.uniform(np.log(FASTEST_CYCLE), np.log(SLOWEST_SECOND_CYCLE)))
        )
        share = float(rng.uniform(0.2, 1.0))
        values = values + share * _fast_wave(row, second, rng)
        description.update(second_period=second, second_share=share)
    if rng.random() < SWELL_SHARE:
        knots = int(rng.integers(2, 7))
        swell = np.interp(
            row, np.linspace(0, rows - 1, knots), rng.uniform(0.3, 1.0, knots)
        )
        values = values * swell
        description["swell"] = knots
    values = level + size * values
    if rng.random() < FAST_CYCLE_DRIFT_SHARE:
        change = size * float(rng.uniform(0.5, 3)) * (1 if rng.random() < 0.5 else -1)
        values = values + change * row / (rows - 1)
        description["change"] = change
    if rng.random() < NOISY_FAST_CYCLE_SHARE:
        spread = size * 10 ** rng.uniform(-1.3, -0.5)
        outcome = values + rng.normal(0, spread, rows)
        description["noise"] = float(spread)
    else:
        outcome = measured(values, size, rng)
    frame, description = _cycle_frame(outcome, description, rng)
    description.update(process="fast_cycle", rows=rows)
    return frame, description


# What a run of the training generator can add, by the name in the table's
# folder. The order numbers the random streams: add new ones at the end.
RUN_TABLES = {
    "curve": curve_table,
    "shift": shift_table,
    "long_cycle": long_cycle_table,
    "fast_cycle": fast_cycle_table,
}


def write_run_tables(directory, counts, seed, run_id):
    """Write tables of these processes next to a generation run's other tables.

    `counts` maps "curve" (one-way processes), "shift" (level shifts),
    "long_cycle" and "fast_cycle" to how many tables of it to write. Every table has a random
    stream of its own, so the same seed gives the same tables whatever the
    other counts are. Returns the table folders.
    """
    unknown = sorted(set(counts) - set(RUN_TABLES))
    if unknown:
        raise ValueError(f"Unknown processes {unknown}; known: {sorted(RUN_TABLES)}")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 2**63)
    directory, paths = Path(directory), []
    for code, (kind, draw) in enumerate(RUN_TABLES.items()):
        for number in range(int(counts.get(kind, 0))):
            frame, _ = draw(np.random.default_rng([seed, code, number, 0x9A0CE55]))
            folder = directory / f"table_{run_id}_process_{kind}_{number:06d}"
            folder.mkdir(exist_ok=False)
            frame.to_parquet(
                folder / "data.parquet",
                engine="pyarrow",
                index=False,
                compression="zstd",
            )
            paths.append(folder)
    return paths
