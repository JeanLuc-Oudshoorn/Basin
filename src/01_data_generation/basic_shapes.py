"""Tables of the simplest shapes: a level line, a sloped line, a single step.

The training generator builds every series from covariates, history and
noise, and refuses a constant one, so the model never saw these shapes on
their own. Its tables with jumps usually jump back and forth, which taught it
to expect a jump back after any jump. A table here holds one exact shape and
nothing else:

    flat    one value, from the first row to the last
    slope   a straight line from one value to another
    step    a level line, one instantaneous jump, then a level line at the
            new value; it never returns

There is no noise and there are no covariates. A table has the form of a
generated one: `time_index` (0, 1, 2, ...) and `outcome`, between 112 and
2,056 rows. An annealing recipe adds such tables with `set.basic_shapes`
(see src/10_annealing/README.md).
"""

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


def _size(rng, low, high):
    """A size between 10**low and 10**high, any order of magnitude equally likely."""
    return float(10 ** rng.uniform(low, high))


def _level(rng):
    """Where a line lies: mostly positive, as measurements are, sometimes zero."""
    draw = rng.random()
    if draw < 0.05:
        return 0.0
    return _size(rng, -1, 3) * (-1.0 if draw < 0.25 else 1.0)


def shape_values(kind, rows, rng):
    """The outcome of one table and what describes it."""
    level = _level(rng)
    if kind == "flat":
        return np.full(rows, level), {"level": level}
    change = _size(rng, -1, 2.5) * (1.0 if rng.random() < 0.5 else -1.0)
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
    raise ValueError(f"Unknown shape {kind!r}; known: {', '.join(SHAPES)}")


def shape_table(kind, rng):
    """One table (a frame as the generators write it) and its description."""
    if rng.random() < FULL_LENGTH_PROBABILITY:
        rows = MAX_ROWS
    else:
        rows = int(rng.integers(MIN_ROWS, MAX_ROWS + 1))
    values, description = shape_values(kind, rows, rng)
    frame = pd.DataFrame(
        {"time_index": np.arange(rows, dtype=np.int64), "outcome": values}
    )
    return frame, {"shape": kind, "rows": rows, **description}
