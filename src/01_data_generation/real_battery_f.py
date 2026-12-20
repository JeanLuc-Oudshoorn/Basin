"""Battery readers, group f (collection real_add_v4_batteries; see real_battery_sources.py)."""

import numpy as np
import pandas as pd
from real_data_tables import Stretch, _held_grid, _spread, pieces

# fairdata_random_current: the cycler logs every 1 s (and 10 ms apart at the
# start of a step); 24 workbooks (8 cells x 3 rounds) of 1.7 to 3.9 million rows.
RANDOM_CURRENT_SECONDS = 1  # per row of the fast view (as logged)
RANDOM_CURRENT_HOLD = 5  # longest silence held on the fast grid; longer is a gap
RANDOM_CURRENT_PIECES = 18  # per workbook, on the fast grid, spread over it
RANDOM_CURRENT_SLOW_SECONDS = 60  # per row of the slow view (the whole round)
RANDOM_CURRENT_SLOW_PIECES = 3  # per workbook, on the slow grid
# degC: a thermocouple outside is a sensor fault (the logs hold -26843, 9999, 21811)
RANDOM_CURRENT_TEMPERATURES = (-20.0, 100.0)


def _random_current_clock(frame, hold):
    """The test clock (s) of a converted workbook and where a stretch begins.

    The tester's running time (`DWell Time`) leaves out pauses and starts
    over after a stop; the wall clock (`TEST TIME`, whole seconds) shows the
    pauses. A stretch ends where the running time goes back or the wall
    clock moves on more than `hold` seconds beyond it.
    """
    running = frame["dwell_ms"].to_numpy() / 1000.0
    wall = frame["epoch"].to_numpy().astype(np.float64)
    step, wall_step = np.diff(running), np.diff(wall)
    breaks = np.flatnonzero((step < 0) | (wall_step - step > hold)) + 1
    return running, [0, *breaks.tolist(), len(frame)]


def fairdata_random_current(public):
    """NMC, NCA and LFP cylindrical cells aged under randomized discharge currents (Turku University of Applied Sciences, 2024).

    Fairdata/Etsin record doi:10.23729/b07462e8-9e31-428c-bdd5-deb1890c608b.
    Only the archive `Raw Data.7z` could be fetched, by hand (the record's
    documentation files were not available): 24 tester workbooks, 8 cells
    (LFP 1-2, NCA 1-4, NMC 1-2; the tester's recipes name 26650 LFP,
    18650 "26J" and 21700 "40T" cells) in 3 rounds (`cycle1..3`), each
    three to six weeks of testing at room temperature. A cell is charged
    CC-CV and discharged by a random current set anew every minute; every
    20 cycles HPPC pulses and a constant-current discharge are run as
    reference tests. The workbooks
    were converted once to parquet (`converted/cycleK/CELL.parquet`, the
    sheets of a workbook one after another), which is what is read here.
    Channels: voltage, current, the step's charge and energy counters, the
    net charge counter and the cell temperature, logged every second; the
    rows are put on a grid of `RANDOM_CURRENT_SECONDS` s by the tester's
    running time (means; a step of the grid without a row holds the one
    before for at most `RANDOM_CURRENT_HOLD` s), and a pause or a restart
    of the tester ends a stretch. Two views per workbook:
    `RANDOM_CURRENT_PIECES` pieces as logged and `RANDOM_CURRENT_SLOW_PIECES`
    pieces by `RANDOM_CURRENT_SLOW_SECONDS` s, spread over the round. The
    current is set by the test (the random profile) and is a covariate
    only. A temperature outside `RANDOM_CURRENT_TEMPERATURES` (a sensor
    fault, in three workbooks) is left empty. Left out: the clocks, step,
    cycle and loop numbers, step mode, status, the mode flag, and the cabin
    temperature that only the NCA4 workbooks have.
    """
    columns = {
        "voltage": "voltage",
        "current": "current",
        "capacity": "step charge",
        "wh": "step energy",
        "total_capacity": "net charge",
        "temperature": "temperature",
    }
    channels = list(columns.values())
    options = {"covariate_only": frozenset(("current",))}
    folder = public / "fairdata_random_current" / "converted"
    for file in sorted(folder.glob("cycle*/*.parquet")):
        frame = pd.read_parquet(file, columns=["dwell_ms", "epoch", *columns])
        frame = frame.dropna(subset=["dwell_ms"])
        frame = frame[frame["epoch"] >= 0]
        clock, parts = _random_current_clock(frame, RANDOM_CURRENT_HOLD)
        values = frame[list(columns)].to_numpy(dtype=np.float64, copy=True)
        del frame
        low, high = RANDOM_CURRENT_TEMPERATURES
        heat = values[:, channels.index("temperature")]
        heat[(heat < low) | (heat > high)] = np.nan
        label = f"{file.parent.name}/{file.stem}"
        for seconds, hold, most, view in (
            (
                RANDOM_CURRENT_SECONDS,
                RANDOM_CURRENT_HOLD,
                RANDOM_CURRENT_PIECES,
                "seconds",
            ),
            (
                RANDOM_CURRENT_SLOW_SECONDS,
                RANDOM_CURRENT_SLOW_SECONDS * 3,
                RANDOM_CURRENT_SLOW_PIECES,
                "minutes",
            ),
        ):
            stretches = []  # (part, grid, start, stop): every piece of the round
            for part, (a, b) in enumerate(zip(parts[:-1], parts[1:])):
                if b - a < 2:
                    continue
                grid, edges = _held_grid(clock[a:b], values[a:b], seconds, hold)
                stretches += [
                    (part, grid, c + start, c + stop)
                    for c, d in zip(edges[:-1], edges[1:])
                    for start, stop in pieces(d - c)
                ]
            for part, grid, start, stop in _spread(stretches, most):
                yield Stretch(
                    "fairdata_random_current",
                    f"{label}/part_{part}/{view}@{start}",
                    channels,
                    grid[start:stop],
                    **options,
                )
        del values, clock


READERS = {"fairdata_random_current": fairdata_random_current}
