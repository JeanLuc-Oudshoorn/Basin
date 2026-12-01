"""Tables of the simplest shapes: a level line, a sloped line, a single step.

The model Basin was trained on never saw these shapes on their own: the
training generator built every series from covariates, history and noise and
refused a constant one, and its tables with jumps usually jumped back and
forth, which taught the model to expect a jump back after any jump. A table
here holds one exact shape and nothing else:

    flat    one value, from the first row to the last
    slope   a straight line from one value to another
    step    a level line, one instantaneous jump, then a level line at the
            new value; it never returns

    cycle   one shape repeated without any change, 8 to 1,000 rows long and
            at least twice in the table: waves, ramps, pulses, narrow spikes,
            rest followed by activity, and short cycles nested in long ones

There is no noise and there are no covariates. A table has the form of a
generated one: `time_index` (0, 1, 2, ...) and `outcome`, between 112 and
2,056 rows. An annealing recipe adds flat, slope and step tables with
`set.basic_shapes` (see src/10_annealing/README.md). The training generator
can write a fixed number of each per run (`BASIC_*_TABLES` in
generate_operational_data.py), but these counts are now 0: its causal model
makes the same shapes itself, with covariates, through the patterns
`setpoint_schedule` (level lines, single steps, ramps) and `program_cycle`
(cycles that repeat exactly) of operational_patterns.py.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SHAPES = ("flat", "slope", "step")
# Changing how a shape is drawn changes the tables of a seed: count up, so
# that sets made before are not taken for sets made after.
VERSION = 1
# The limits of the training generator (generate_operational_data.py), and
# its share of tables that are exactly as long as the model's context allows.
MIN_ROWS = 112
MAX_ROWS = 2056
FULL_LENGTH_PROBABILITY = 0.5
# A step is at least this share of the rows away from either end, so that
# both levels are seen for a while.
STEP_MARGIN = 0.1
# Exact cycles. The annealing recipes do not use them, so SHAPES stays as it is.
CYCLE = "cycle"
LONGEST_CYCLE = 1000
SHORTEST_CYCLE = 8
CYCLE_FORMS = (
    "harmonic",
    "sawtooth",
    "triangle",
    "pulse",
    "piecewise",
    "levels",
    "spike",
    "rest_activity",
)
# Nested cycles: a short cycle inside a long one that holds it a whole number
# of times (a day in a week). The share of cycle tables that are nested, the
# most short cycles in a long one, how the two combine, and the forms the
# long cycle takes where it has a shape of its own.
NESTED_SHARE = 0.4
MOST_NESTED = 14
NESTINGS = ("sizes", "sum", "envelope")
SLOW_FORMS = ("harmonic", "triangle", "piecewise", "levels")
ALL_SHAPES = (*SHAPES, CYCLE)


def _size(rng, low, high):
    """A size between 10**low and 10**high, any order of magnitude equally likely."""
    return float(10 ** rng.uniform(low, high))


def _level(rng):
    """Where a line lies: mostly positive, as measurements are, sometimes zero."""
    draw = rng.random()
    if draw < 0.05:
        return 0.0
    return _size(rng, -1, 3) * (-1.0 if draw < 0.25 else 1.0)


def cycle_form(form, rng):
    """One cycle as a function of the position in it (0 to 1), from 0 up to 1."""
    if form == "harmonic":
        orders = np.arange(1, int(rng.integers(1, 9)) + 1)
        sizes = rng.uniform(0.2, 1.0, len(orders)) / orders ** rng.uniform(0.5, 2.0)
        phases = rng.uniform(0, 2 * np.pi, len(orders))

        def values(position):
            angle = 2 * np.pi * np.outer(position, orders) + phases
            return (np.sin(angle) * sizes).sum(axis=1)

    elif form == "sawtooth":
        rising = rng.random() < 0.5

        def values(position):
            return position if rising else 1 - position

    elif form == "triangle":
        peak = float(rng.uniform(0.1, 0.9))

        def values(position):
            return np.where(
                position < peak, position / peak, (1 - position) / (1 - peak)
            )

    elif form == "pulse":
        duty = float(rng.uniform(0.05, 0.6))

        def values(position):
            return (position < duty).astype(float)

    elif form == "spike":
        # One narrow peak per cycle and nothing between: a bell, or a jump
        # that dies away.
        width = float(rng.uniform(0.01, 0.12))
        if rng.random() < 0.5:

            def values(position):
                distance = np.minimum(position, 1 - position)
                return np.exp(-0.5 * (distance / width) ** 2)

        else:

            def values(position):
                return np.exp(-position / width)

    elif form == "rest_activity":
        # Idle for a part of the cycle, then a stretch of activity that
        # starts and ends at the idle level: a batch, a working day.
        rest = float(rng.uniform(0.2, 0.7))
        count = int(rng.integers(2, 7))
        knots = np.r_[0.0, np.sort(rng.uniform(0.05, 0.95, count)), 1.0]
        heights = np.r_[0.0, rng.uniform(0.3, 1.0, count), 0.0]
        held = rng.random() < 0.3  # Operating levels instead of a curve.

        def values(position):
            active = np.clip((position - rest) / (1 - rest), 0, 1)
            if held:
                level = heights[np.searchsorted(knots, active, side="right") - 1]
                return np.where(position < rest, 0.0, level)
            return np.interp(active, knots, heights)

    elif form in ("piecewise", "levels"):
        # Some points of the cycle, joined by lines or held as levels.
        count = int(rng.integers(3, 9))
        knots = np.sort(rng.uniform(0, 1, count))
        heights = rng.uniform(0, 1, count)
        if form == "piecewise":

            def values(position):
                return np.interp(position, knots, heights, period=1.0)

        else:

            def values(position):
                return heights[np.searchsorted(knots, position, side="right") - 1]

    else:
        raise ValueError(f"Unknown cycle form {form!r}")
    grid = values(np.linspace(0, 1, 4096, endpoint=False))
    lowest, span = float(grid.min()), max(float(np.ptp(grid)), 1e-12)
    return lambda position: (values(position) - lowest) / span


def _nesting(rng, inner, count):
    """How a short cycle sits in a long one of `count` short cycles."""
    kind = str(rng.choice(NESTINGS))
    if kind == "sizes":
        # Every short cycle of the long one has a size of its own, some of
        # them much reduced: working days and rest days, a strong and a weak
        # shift.
        sizes = rng.uniform(0.3, 1.0, count)
        if count > 2 and rng.random() < 0.6:
            low = rng.choice(count, int(rng.integers(1, max(2, count // 2))), False)
            sizes[low] = rng.uniform(0.0, 0.25)
        return kind, lambda short, long, index: short * sizes[index]
    slow = cycle_form(str(rng.choice(SLOW_FORMS)), rng)
    if kind == "sum":
        # The short cycle rides on the long one.
        weight = float(rng.uniform(0.25, 0.75))
        return (
            kind,
            lambda short, long, index: weight * short + (1 - weight) * slow(long),
        )
    # "envelope": the size of the short cycle follows the long one.
    floor = float(rng.uniform(0.1, 0.5))
    return kind, lambda short, long, index: short * (floor + (1 - floor) * slow(long))


def cycle_values(rows, rng):
    """A shape that repeats exactly, at least twice, and what describes it.

    `period` in the description is the number of rows after which the values
    repeat. In a nested table that is the long cycle, which holds a whole
    number of short ones (`inner_period`).
    """
    level = _level(rng)
    size = _size(rng, -1, 2.5)
    longest = min(LONGEST_CYCLE, rows // 2)
    # Half of the cycles are long ones, which a model sees only a few times
    # in its context; the others have any length.
    if rng.random() < 0.5:
        period = float(rng.uniform(longest / 4, longest))
    else:
        period = float(np.exp(rng.uniform(np.log(SHORTEST_CYCLE), np.log(longest))))
    # A whole number of rows per cycle, as with a clock or a calendar: every
    # repetition then holds the very same values.
    whole = rng.random() < 0.7
    if whole:
        period = float(max(SHORTEST_CYCLE, round(period)))
    form = str(rng.choice(CYCLE_FORMS))
    shape = cycle_form(form, rng)
    start = float(rng.uniform(0, 1))
    description = {"level": level, "size": size, "form": form}
    most = int(min(MOST_NESTED, period // SHORTEST_CYCLE))
    if most >= 2 and rng.random() < NESTED_SHARE:
        count = int(rng.integers(2, most + 1))
        inner = period / count
        if whole:
            inner = float(max(SHORTEST_CYCLE, int(inner)))
            period = inner * count
        kind, combine = _nesting(rng, inner, count)
        turns = np.arange(rows) / inner + start * count
        index = np.floor(turns).astype(int) % count
        values = combine(shape(turns % 1.0), (turns / count) % 1.0, index)
        description.update(nesting=kind, inner_period=inner, inner_cycles=count)
    else:
        values = shape((np.arange(rows) / period + start) % 1.0)
    values = level + size * values
    description["period"] = period
    draw = rng.random()
    if draw < 0.2:
        # The cycle rides on a straight line.
        change = size * float(rng.uniform(0.5, 3)) * (1 if rng.random() < 0.5 else -1)
        values = values + change * np.arange(rows) / (rows - 1)
        description["change"] = change
    elif draw < 0.3:
        # The cycle rides on a line that bends: growth that speeds up or
        # levels off. `curve` is the exponent of the share of the table passed.
        change = size * float(rng.uniform(0.5, 3)) * (1 if rng.random() < 0.5 else -1)
        curve = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        values = values + change * (np.arange(rows) / (rows - 1)) ** curve
        description.update(change=change, curve=curve)
    return values, description


def shape_values(kind, rows, rng, direction=None):
    """The outcome of one table and what describes it.

    `direction` (+1 or -1) fixes whether a slope or a step goes up or down;
    without it either is equally likely.
    """
    if kind == CYCLE:
        return cycle_values(rows, rng)
    level = _level(rng)
    if kind == "flat":
        return np.full(rows, level), {"level": level}
    change = _size(rng, -1, 2.5) * (1.0 if rng.random() < 0.5 else -1.0)
    if direction is not None:
        change = abs(change) * direction
    if kind == "slope":
        # `change` is what the line gains from its first row to its last.
        return level + change * np.arange(rows) / (rows - 1), {
            "level": level,
            "change": change,
        }
    if kind == "step":
        margin = max(1, round(STEP_MARGIN * rows))
        at = int(rng.integers(margin, rows - margin + 1))
        values = np.full(rows, level)
        values[at:] = level + change
        return values, {"level": level, "change": change, "step_row": at}
    raise ValueError(f"Unknown shape {kind!r}; known: {', '.join(ALL_SHAPES)}")


def shape_table(kind, rng, direction=None):
    """One table (a frame as the generators write it) and its description."""
    if rng.random() < FULL_LENGTH_PROBABILITY:
        rows = MAX_ROWS
    else:
        rows = int(rng.integers(MIN_ROWS, MAX_ROWS + 1))
    values, description = shape_values(kind, rows, rng, direction)
    frame = pd.DataFrame(
        {"time_index": np.arange(rows, dtype=np.int64), "outcome": values}
    )
    return frame, {"shape": kind, "rows": rows, **description}


def write_run_tables(directory, counts, seed, run_id):
    """Write the basic tables of a generation run next to its other tables.

    `counts` maps a shape to how many tables of it to write. Steps go up and
    down in turn, and so do slopes. Every table has a random stream of its
    own, so the same seed gives the same tables whatever the counts of the
    other shapes are. Returns the table folders.
    """
    unknown = sorted(set(counts) - set(ALL_SHAPES))
    if unknown:
        raise ValueError(f"Unknown shapes {unknown}; known: {ALL_SHAPES}")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 2**63)
    directory, paths, seen = Path(directory), [], set()
    for code, kind in enumerate(ALL_SHAPES):
        for number in range(int(counts.get(kind, 0))):
            direction = None if kind in ("flat", CYCLE) else (1 if number % 2 else -1)
            for attempt in range(100):
                rng = np.random.default_rng([seed, code, number, attempt, 0xBA51C])
                frame, _ = shape_table(kind, rng, direction)
                mark = hashlib.sha256(frame["outcome"].to_numpy().tobytes()).digest()
                if mark not in seen:  # two level lines at 0, for example
                    break
            seen.add(mark)
            folder = directory / f"table_{run_id}_basic_{kind}_{number:06d}"
            folder.mkdir(exist_ok=False)
            frame.to_parquet(
                folder / "data.parquet",
                engine="pyarrow",
                index=False,
                compression="zstd",
            )
            paths.append(folder)
    return paths
