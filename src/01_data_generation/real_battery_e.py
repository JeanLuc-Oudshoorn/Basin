"""Battery readers, group e (collection real_add_v4_batteries; see real_battery_sources.py)."""

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from real_data_tables import (
    Stretch,
    _grid_means,
    _held_grid,
    _numeric,
    _spread,
    _spread_over,
    pieces,
)

# grid_bess_racks: every channel is logged when it changes (current about
# every second, cell voltages about every minute, temperatures and SoC every
# few minutes), with at least one reading every 600 s.
BESS_SECONDS = 10  # per row
BESS_HOLD = 660  # longest silence a reading is held over; longer is a gap
BESS_CELLS = 3  # cell voltages per rack and operation
BESS_TEMPERATURES = 2  # temperature points per rack and operation
BESS_STRETCHES = 370  # (operation, rack) pairs, spread over the months read
BESS_CELL_COUNT = 396  # cell voltages per rack
BESS_TEMPERATURE_COUNT = 216  # temperature points per rack

# evtol_cells: the cycler logs every 1 s (flight), 10 s or 30 s (charge, rest).
EVTOL_SECONDS = 10  # per row of the fast view
EVTOL_HOLD = 30  # longest silence held on the fast grid; longer is a gap
EVTOL_PIECES = 16  # per cell, on the fast grid, spread over its life
EVTOL_SLOW_SECONDS = 120  # per row of the slow view (the whole life)
EVTOL_SLOW_PIECES = 5  # per cell, on the slow grid

# storage_station_cells: rows as published (no clock is given).
STATION_PIECES = 5  # per battery and period, spread over it
STATION_CELLS = 3  # cell voltages per piece (of 8)
STATION_TEMPERATURES = 2  # cell temperatures per piece (of 8)

# myanmar_pv_bess: about every 5 minutes (inverter detail), exactly every 5
# minutes (system history).
MYANMAR_SECONDS = 300  # per row
MYANMAR_HOLD = 900  # longest silence held; longer is a gap

# opencem_microgrid: a snapshot of each inverter about every 12.5 s.
OPENCEM_SECONDS = 30  # per row of the fast view
OPENCEM_HOLD = 60  # longest silence held on the fast grid; longer is a gap
OPENCEM_PIECES = 160  # per inverter, on the fast grid, spread over the year
OPENCEM_SLOW_SECONDS = 600  # per row of the slow view (the whole year)
OPENCEM_SLOW_PIECES = 30  # per inverter, on the slow grid
OPENCEM_CHUNK = 200_000  # rows read from the database at a time

# nextgen_home_batteries: one row every 5 minutes through 2018.
NEXTGEN_SECONDS = 300  # per row (as published)
NEXTGEN_PIECES = 7  # per household, spread over the year

# sit_lfp_prismatic: the testers log every 1 s (and on changes of 100 mV or
# 100 mA; every 0.1 s in early 2022 and in micro-cycling), the thermocouple
# logger every 1 s on test days.
SIT_SECONDS = 10  # per row of the fast view
SIT_HOLD = 60  # longest silence held on the fast grid; longer is a gap
SIT_PIECES = 64  # per cell, on the fast grid, spread over its life
SIT_SLOW_SECONDS = 120  # per row of the slow view (the whole life)
SIT_SLOW_PIECES = 16  # per cell, on the slow grid
SIT_CHUNK = 1_000_000  # rows read at a time

# upc_pack_wltp: the BMS values arrive about every 0.4 s over CAN.
UPC_SECONDS = 2  # per row
UPC_HOLD = 4  # longest silence held; longer is a gap
UPC_FILES = 90  # cycle files read, spread over the campaign (of 412)
UPC_PIECES = 3  # per file, spread over it
UPC_CELLS = 3  # cell voltages per piece (of 36)
UPC_TEMPERATURES = 2  # cell surface temperatures per piece (of 72)
UPC_BROKEN = 200  # degC: a cell sensor whose median reads above is broken
UPC_RESISTANCE_MAX = 10  # ohm: the meter writes 2e8 when out of range

# tub_drive_cycles: the cycler logs at 10 Hz in charges and drive cycles, 1 Hz
# in rests.
TUB_SECONDS = 1  # per row
TUB_HOLD = 2  # longest silence held; longer is a gap
TUB_PIECES = 40  # per cell and temperature, spread over the test
TUB_INTERNAL_PIECES = 26  # tub_internal_temperature: per cell and temperature

# tub_lfp_doe: the cycler logs once a second.
LFP_DOE_SECONDS = 1  # per row of the fast view (as logged)
LFP_DOE_HOLD = 5  # longest silence held on the fast grid; longer is a gap
LFP_DOE_PIECES = 2  # per partition (about 16 days), on the fast grid
LFP_DOE_SLOW_SECONDS = 60  # per row of the slow view (the whole life)
LFP_DOE_SLOW_PIECES = 12  # per cell, on the slow grid


def _mat_datetimes(data):
    """The clocks (seconds) of the MATLAB datetime objects of a v7.3 .mat file, by object id.

    A datetime is an opaque object: the variable holds its object id, and
    the object's one property ("data", milliseconds since 1970) is a cell
    of the file's MCOS subsystem. The subsystem's first cell describes
    each object's properties; a property with flag 1 names a cell (the
    first two cells are the description itself and an empty one).
    """
    cells = data["#subsystem#/MCOS"][0]
    blob = np.asarray(data[cells[0]]).ravel().astype(np.uint8).tobytes()
    offsets = np.frombuffer(blob[8:40], dtype="<u4")
    words = np.frombuffer(blob[offsets[3] : offsets[4]], dtype="<u4")
    where = {}
    i, number = 2, 1  # past the empty block of object 0
    while i < len(words):
        count = int(words[i])
        for _name, flag, value in words[i + 1 : i + 1 + 3 * count].reshape(-1, 3):
            if flag == 1:
                where[number] = int(value) + 2
        i += 1 + 3 * count
        i += (1 + 3 * count) % 2  # blocks are padded to 8 bytes
        number += 1

    def clock(variable):
        number = int(np.asarray(variable).ravel()[4])
        return np.asarray(data[cells[where[number]]], dtype=np.float64).ravel() / 1e3

    return clock


def _held_channel(clock, values, start, rows, seconds, hold):
    """A channel logged on change, on a grid of `rows` steps of `seconds` from `start`.

    A step with readings gets their mean; a step without holds the last
    reading for at most `hold` seconds, then is missing.
    """
    step = np.floor((np.asarray(clock) - start) / seconds).astype(np.int64)
    inside = (step >= 0) & (step < rows) & np.isfinite(values)
    means = pd.Series(values[inside]).groupby(step[inside]).mean()
    grid = means.reindex(np.arange(rows))
    return grid.ffill(limit=max(1, hold // seconds)).to_numpy(dtype=np.float64)


def grid_bess_racks(public):
    """A containerized grid battery energy storage system in service: one cluster of nine racks of 396 cells, October 2024 to May 2025 (Qu et al., 2026).

    Zenodo record 20094787: two of its eight monthly MATLAB v7.3 files
    were fetched, the first (October 2024) and the last (May 2025). A file
    holds the month's charge and discharge operations; per operation and
    rack the BMS logged the rack current, total voltage, SoC and power, 396
    cell voltages and 216 temperature points, each on its own clock when
    it changed (current about every second, cell voltages about every
    minute, temperatures and SoC every few minutes; at least every 600 s).
    The clocks are MATLAB datetime objects, decoded from the file's object
    subsystem. One stretch per (operation, rack), on a grid of
    `BESS_SECONDS` s: means of the readings in a step, and a step without
    one holds the last reading for at most `BESS_HOLD` s. Channels: rack
    current, total voltage, SoC, `BESS_CELLS` cell voltages and
    `BESS_TEMPERATURES` temperature points, evenly spaced over the rack
    and shifted from one operation to the next so that other cells come
    in turn. `BESS_STRETCHES` (operation, rack) pairs, spread over the
    files. The rack power is left out (voltage times current). The current
    follows the dispatch and is a covariate only.
    """
    import h5py

    files = sorted((public / "grid_bess_racks").glob("OperationCondition_*_All.mat"))
    whole = []
    for file in files:
        with h5py.File(file, "r") as data:
            top = data[file.stem]
            operations = sorted(top, key=lambda n: int(n.removeprefix("Operation")))
        whole += [(file, op, rack) for op in operations for rack in range(1, 10)]
    chosen = _spread(whole, BESS_STRETCHES)
    for file in files:
        todo = [(op, rack) for f, op, rack in chosen if f == file]
        if not todo:
            continue
        with h5py.File(file, "r") as data:
            clock = _mat_datetimes(data)
            top = data[file.stem]
            for op, rack in todo:
                group = top[op]
                start = clock(group["StartTime"])[0]
                rows = int((clock(group["EndTime"])[0] - start) // BESS_SECONDS) + 1
                number = int(op.removeprefix("Operation"))
                turn = number * 9 + rack
                cells = [
                    1 + (turn * 7 + k * BESS_CELL_COUNT // BESS_CELLS) % BESS_CELL_COUNT
                    for k in range(BESS_CELLS)
                ]
                points = [
                    1
                    + (turn * 5 + k * BESS_TEMPERATURE_COUNT // BESS_TEMPERATURES)
                    % BESS_TEMPERATURE_COUNT
                    for k in range(BESS_TEMPERATURES)
                ]
                readings = [
                    (f"Rack{rack}{name}Time", f"Rack{rack}{name}Value")
                    for name in ("Current", "Voltage", "SOC")
                ]
                readings += [
                    (f"Rack{rack}/Voltage{c}/t", f"Rack{rack}/Voltage{c}/value")
                    for c in cells
                ]
                readings += [
                    (f"Rack{rack}/Temperature{p}/t", f"Rack{rack}/Temperature{p}/value")
                    for p in points
                ]
                columns = []
                for times, values in readings:
                    values = np.asarray(group[values], dtype=np.float64).ravel()
                    times = clock(group[times])
                    if len(times) != len(values):
                        values = np.full(rows, np.nan)
                        columns.append(values)
                        continue
                    columns.append(
                        _held_channel(
                            times, values, start, rows, BESS_SECONDS, BESS_HOLD
                        )
                    )
                yield Stretch(
                    "grid_bess_racks",
                    f"{file.stem[19:25]}/{op}/rack{rack}",
                    [
                        "rack current",
                        "rack voltage",
                        "state of charge",
                        *[f"cell {c} voltage" for c in cells],
                        *[f"temperature point {p}" for p in points],
                    ],
                    np.column_stack(columns),
                    covariate_only=frozenset(("rack current",)),
                )


def _two_views(source, label, clock, values, channels, fast, slow, **options):
    """Stretches of a long log on two even grids: `fast` and `slow` are (seconds, hold, pieces).

    Means per step; a step without a reading holds the one before for at
    most `hold` seconds (0: it is a gap). The pieces are spread over the
    log.
    """
    for view, (seconds, hold, most) in (("fast", fast), ("slow", slow)):
        if hold:
            grid, edges = _held_grid(clock, values, seconds, hold)
        else:
            grid, edges = _grid_means(clock, values, seconds)
        for start, stop in _spread_over(edges, most):
            yield Stretch(
                source, f"{label}/{view}@{start}", channels, grid[start:stop], **options
            )


def evtol_cells(public):
    """Twenty-two Sony-Murata VTC6 18650 cells flown through eVTOL missions until worn out (Carnegie Mellon University, 2021).

    KiltHub (figshare) article 14226830, version 3: all 22 cell files. A
    mission is take-off, cruise and landing at high, low and high power,
    then a rest, a CC-CV charge and a rest; the cells differ in cruise
    length, power, charge current, charge voltage and chamber temperature,
    with a capacity test now and then. The BioLogic cycler logged every 1
    s in flight and every 10 or 30 s otherwise: voltage, current, the
    charge and discharge counters of the cycle (Ah) and the surface
    temperature. Two views per cell (means on even grids): `EVTOL_PIECES`
    pieces by `EVTOL_SECONDS` s (a step without a row holds the one before
    for at most `EVTOL_HOLD` s), and `EVTOL_SLOW_PIECES` pieces by
    `EVTOL_SLOW_SECONDS` s, both spread over the cell's life. The energy
    counters (computed), the time, cycle number and step label are left
    out, as are the impedance files. The current follows the mission
    profile and is a covariate only.
    """
    channels = [
        "voltage",
        "current",
        "charge counter",
        "discharge counter",
        "temperature",
    ]
    columns = ["Ecell_V", "I_mA", "QCharge_mA_h", "QDischarge_mA_h", "Temperature__C"]
    for file in sorted((public / "evtol_cells").glob("VAH*.csv")):
        if "impedance" in file.stem:
            continue
        frame = _numeric(pd.read_csv(file, usecols=["time_s", *columns]))
        frame = frame.dropna(subset=["time_s"]).sort_values("time_s", kind="stable")
        clock = frame["time_s"].to_numpy()
        values = frame[columns].to_numpy(dtype=np.float64, copy=True)
        del frame
        values[:, 1:4] /= 1000.0  # mA and mAh to A and Ah
        yield from _two_views(
            "evtol_cells",
            file.stem,
            clock,
            values,
            channels,
            (EVTOL_SECONDS, EVTOL_HOLD, EVTOL_PIECES),
            (EVTOL_SLOW_SECONDS, 0, EVTOL_SLOW_PIECES),
            covariate_only=frozenset(("current",)),
        )


def storage_station_cells(public):
    """Lithium-ion batteries of an energy storage power station in operation, cell by cell (Zenodo record 18471156, 2026).

    The whole record (BatteryData.zip) was fetched: three periods
    (`real_world_02-03`, `real_world_03_04`, `real_world_05_06`), each with
    30 batteries of 8 cells; per battery the voltage and temperature of
    each cell and the battery current, cut by the publisher into files of
    4,000 rows, which are put back together in order (9,780 to 32,561
    rows per battery and period). The record gives no clock or sampling
    interval, so the rows are kept as they are. `STATION_PIECES` pieces
    per battery and period, spread over it; each piece carries the
    current, `STATION_CELLS` of the 8 cell voltages and
    `STATION_TEMPERATURES` of the 8 temperatures, taken in turn so that
    every cell comes up. The temperatures are whole degrees. The current
    follows the station's dispatch and is a covariate only.
    """
    pattern = re.compile(r"battery_(\d+)_cells_\d+-\d+_t_(\d+)-\d+\.csv$")
    with zipfile.ZipFile(
        public / "storage_station_cells" / "BatteryData.zip"
    ) as archive:
        parts = {}
        for name in archive.namelist():
            found = pattern.search(name)
            if found:
                key = (name.split("/")[-2], int(found.group(1)))
                parts.setdefault(key, []).append((int(found.group(2)), name))
        for (period, battery), files in sorted(parts.items()):
            frame = pd.concat(
                [pd.read_csv(io.BytesIO(archive.read(n))) for _, n in sorted(files)],
                ignore_index=True,
            )
            values = _numeric(frame).to_numpy(dtype=np.float64)
            columns = list(frame.columns)
            del frame
            for turn, (start, stop) in enumerate(
                _spread(pieces(len(values)), STATION_PIECES)
            ):
                first = (battery + turn * STATION_CELLS) % 8
                cells = [1 + (first + k) % 8 for k in range(STATION_CELLS)]
                points = [1 + (first + 4 + k) % 8 for k in range(STATION_TEMPERATURES)]
                chosen = [
                    "cur",
                    *[f"vol_{c}" for c in cells],
                    *[f"temp_{c}" for c in points],
                ]
                yield Stretch(
                    "storage_station_cells",
                    f"{period}/battery_{battery:02d}@{start}",
                    [
                        "current",
                        *[f"cell {c} voltage" for c in cells],
                        *[f"cell {c} temperature" for c in points],
                    ],
                    values[start:stop][:, [columns.index(c) for c in chosen]],
                    covariate_only=frozenset(("current",)),
                )


def myanmar_pv_bess(public):
    """Two photovoltaic and battery systems in service in Myanmar, 5-minute telemetry, September 2024 to August 2026 (Lin et al., VSB - Technical University of Ostrava, 2026).

    Zenodo record 24679133 (V1), all files. Two views per site, both on a
    grid of `MYANMAR_SECONDS` s (means; a step without a reading holds the
    one before for at most `MYANMAR_HOLD` s, a longer silence ends a
    stretch). (1) The inverter detail of March to August 2026: the
    inverter's battery voltage, current and SoC, and per battery string
    the BMS voltage, current, temperature and SoC, with the PV, load and
    grid power, the grid voltage and frequency and the inverter's DC and
    AC temperatures; the many counters, limits, versions and flags are
    left out. (2) The system history before that (from September 2024 at
    site 1, September 2025 at site 2): battery power and SoC with PV,
    load and grid power; its rows from March 2026 on are left out (the
    same readings as the detail). All stretches are used. The PV, load
    and grid quantities and the inverter temperatures are covariates
    only: the battery channels are the outcomes.
    """
    detail = {
        "Battery Voltage(V)": "battery voltage",
        "Battery Current(A)": "battery current",
        "SoC(%)": "state of charge",
        "BMS Voltage(V)": "string 1 voltage",
        "BMS Current(A)": "string 1 current",
        "BMS Temperature(℃)": "string 1 temperature",
        "BMS_SOC(%)": "string 1 state of charge",
        "BMS2 Voltage (V)": "string 2 voltage",
        "BMS2 Current (A)": "string 2 current",
        "BMS2 Temperature(℃)": "string 2 temperature",
        "BMS2_SOC(%)": "string 2 state of charge",
        "Total Solar Power(W)": "pv power",
        "Total Consumption Power(W)": "load power",
        "Total Grid Power(W)": "grid power",
        "Grid Voltage L1(V)": "grid voltage",
        "Grid Frequency(Hz)": "grid frequency",
        "DC Temperature(℃)": "inverter dc temperature",
        "AC Temperature(℃)": "inverter ac temperature",
    }
    history = {
        "Battery Power(W)": "battery power",
        "SoC(%)": "state of charge",
        "Production Power(W)": "pv power",
        "Consumption Power(W)": "load power",
        "Grid Power(W)": "grid power",
    }
    outside = frozenset(
        (
            "pv power",
            "load power",
            "grid power",
            "grid voltage",
            "grid frequency",
            "inverter dc temperature",
            "inverter ac temperature",
        )
    )
    folder = public / "myanmar_pv_bess"
    for site in ("Site1", "Site2"):
        start = None
        for kind, columns in (("InverterDetail", detail), ("System", history)):
            file = next(folder.glob(f"{site}-{kind}_*.csv"))
            frame = pd.read_csv(
                file, usecols=["Updated Time", *columns], low_memory=False
            )
            # Site 2 writes its last days (1 to 5 September 2026) as
            # "9/1/2026 0:10" or "2026/09/01 00:00": month first.
            clock = pd.to_datetime(frame["Updated Time"], format="mixed").to_numpy()
            seconds = (clock - np.datetime64("2024-01-01")) / np.timedelta64(1, "s")
            if start is None:
                start = seconds.min()
            else:
                frame = frame[seconds < start]
                seconds = seconds[seconds < start]
            values = _numeric(frame[list(columns)]).to_numpy(dtype=np.float64)
            del frame
            order = np.argsort(seconds, kind="stable")
            grid, edges = _held_grid(
                seconds[order], values[order], MYANMAR_SECONDS, MYANMAR_HOLD
            )
            for a, b in zip(edges[:-1], edges[1:]):
                yield Stretch(
                    "myanmar_pv_bess",
                    f"{site}/{kind}@{a}",
                    list(columns.values()),
                    grid[a:b],
                    covariate_only=outside,
                )


def opencem_microgrid(public):
    """A photovoltaic and battery microgrid on a campus in Shenzhen: two hybrid inverters, July 2025 to July 2026 (OpenCEM, Bartels et al., 2026).

    Zenodo record 21436223 (version 1.0.0): the SQLite database
    (`opencem-v1.0.0.sqlite.zst`, decompressed once into `converted/`), the
    support archive (documentation) and the licence; the sky-image
    archives were not fetched. From the table `analog_measurements`, per
    inverter about every 12.5 s: battery voltage, current and SoC, the
    charge currents from PV and from the line, PV voltage and power,
    output (load) power, line (grid input) power and voltage, output
    frequency, DC bus voltage and three inverter temperatures. Two views
    per inverter (means on even grids): `OPENCEM_PIECES` pieces by
    `OPENCEM_SECONDS` s (a step without a snapshot holds the one before
    for at most `OPENCEM_HOLD` s, a longer silence ends a stretch) and
    `OPENCEM_SLOW_PIECES` pieces by `OPENCEM_SLOW_SECONDS` s, both spread
    over the year. Columns that never change (the negative bus voltage,
    `temper4`, fan duty and others), apparent and per-phase duplicates,
    the JSON payloads and the settings, statistics, status and fault
    tables are left out. Only the battery voltage, current and SoC are
    outcomes; the rest are covariates only.
    """
    import sqlite3

    columns = {
        "battvolt": "battery voltage",
        "battcurr": "battery current",
        "battsoc": "state of charge",
        "pvchgcurr": "charge current from pv",
        "linechgcurr": "charge current from line",
        "pv1volt": "pv voltage",
        "pv1power": "pv power",
        "outw_a": "output power",
        "linepowerw_a": "line power",
        "linevolta": "line voltage",
        "outfreq": "output frequency",
        "busvoltp": "bus voltage",
        "temper1": "inverter temperature 1",
        "temper2": "inverter temperature 2",
        "temper3": "inverter temperature 3",
    }
    file = public / "opencem_microgrid" / "converted" / "opencem-v1.0.0.sqlite"
    with sqlite3.connect(f"file:{file.as_posix()}?mode=ro", uri=True) as data:
        for inverter in (1, 2):
            parts = [
                _numeric(part).to_numpy(dtype=np.float64)
                for part in pd.read_sql_query(
                    f"SELECT read_ts, {', '.join(columns)} "  # nosec B608
                    "FROM analog_measurements WHERE inverter = ? ORDER BY read_ts",
                    data,
                    params=(inverter,),
                    chunksize=OPENCEM_CHUNK,
                )
            ]
            values = np.concatenate(parts)
            del parts
            clock, values = values[:, 0], values[:, 1:]
            yield from _two_views(
                "opencem_microgrid",
                f"inverter_{inverter}",
                clock,
                values,
                list(columns.values()),
                (OPENCEM_SECONDS, OPENCEM_HOLD, OPENCEM_PIECES),
                (OPENCEM_SLOW_SECONDS, 0, OPENCEM_SLOW_PIECES),
                covariate_only=frozenset(list(columns.values())[3:]),
            )


def nextgen_home_batteries(public):
    """One hundred homes with rooftop PV and a battery in the Australian Capital Territory, 5-minute data through 2018 (NextGen energy storage trial; Sturmberg and Shaw, 2025).

    Zenodo record 14885589, all 100 household files: load power, solar
    power, battery power (kW) and the battery's state of charge (kWh),
    one row every `NEXTGEN_SECONDS` s (clock in Unix seconds). The rows
    are put in order and cut where a step is missing or empty. `NEXTGEN_PIECES`
    pieces per household, spread over the year. The system's solar
    capacity, battery capacity and peak power (constants) are left out.
    Load and solar power are covariates only: the battery power and state
    of charge are the outcomes.
    """
    channels = ["load power", "solar power", "battery power", "state of charge"]
    columns = [
        "load power (kW)",
        "solar power (kW)",
        "battery power (kW)",
        "battery SoC (kWh)",
    ]
    files = sorted(
        (public / "nextgen_home_batteries").glob("*-id_*.csv"),
        key=lambda f: int(f.stem.split("-")[0]),
    )
    for file in files:
        frame = _numeric(pd.read_csv(file, usecols=["original index", *columns]))
        # Rows without readings (about ten days per home) are gaps.
        frame = frame.dropna(subset=["original index", *columns], how="any")
        frame = frame.sort_values("original index")
        grid, edges = _grid_means(
            frame["original index"].to_numpy(),
            frame[columns].to_numpy(dtype=np.float64),
            NEXTGEN_SECONDS,
        )
        del frame
        for start, stop in _spread_over(edges, NEXTGEN_PIECES):
            yield Stretch(
                "nextgen_home_batteries",
                f"{file.stem}@{start}",
                channels,
                grid[start:stop],
                covariate_only=frozenset(("load power", "solar power")),
            )


def _chunked_means(chunks, clock, columns, seconds):
    """Means per step of `seconds` of CSV chunks with a time-stamp column: a frame indexed by step."""
    sums = []
    for chunk in chunks:
        step = (
            pd.to_datetime(chunk[clock], format="%Y-%m-%d %H:%M:%S").to_numpy()
            - np.datetime64("2022-01-01")
        ) // np.timedelta64(seconds, "s")
        values = _numeric(chunk[columns])
        values["count"] = 1.0
        sums.append(values.groupby(step.astype(np.int64)).sum(min_count=1))
    if not sums:
        return pd.DataFrame(columns=columns)
    total = pd.concat(sums).groupby(level=0).sum(min_count=1)
    return total[columns].div(total["count"], axis=0)


def sit_lfp_prismatic(public):
    """Narada 50 Ah LFP prismatic cells aged at 1C and 2C, at room temperature and 40 °C, and micro-cycled, March 2022 to August 2023 (Singapore Institute of Technology, 2026).

    figshare article 32101523, version 4: the time series of six of the
    22 cells, read as single members of `TimeSeries.zip` (one per test
    group, two for the 2C group, chosen to include two cells that faded
    fast: 001-3 and 101-1 at 1C and room temperature, 002-1 at 1C and 40
    °C, 002-7 and 003-5 at 2C and 40 °C, 101-5 micro-cycled near 50 %
    SoC), and their surface-temperature files from `Data.zip`; the
    per-cycle Excel files were not fetched. Every tester record has a time
    stamp (Singapore time) with voltage, current and the step's charge
    counter (Ah); the thermocouples were logged every 1 s by a separate
    logger, joined by the time stamp (the two clocks were not documented
    as synchronised: offsets of up to about 20 s are possible; a cell with
    two thermocouples gets their mean, and the few readings of exactly 0
    °C, dropouts, are missing). Two views
    per cell, means on even grids of the absolute clock: `SIT_PIECES`
    pieces by `SIT_SECONDS` s (a step without a record holds the one
    before for at most `SIT_HOLD` s; a longer silence, such as between
    sessions, ends a stretch) and `SIT_SLOW_PIECES` pieces by
    `SIT_SLOW_SECONDS` s, both spread over the cell's life. All sessions
    are kept, flagged ones too. Energy and power counters (computed),
    cycle and step labels are left out. The current is set by the test
    and is a covariate only.
    """
    folder = public / "sit_lfp_prismatic"
    electrical = ["voltage_V", "current_A", "capacity_Ah"]
    channels = ["voltage", "current", "step charge", "surface temperature"]
    for file in sorted(folder.glob("*_timeseries.csv.gz")):
        cell = file.name.split("_")[0]
        with pd.read_csv(
            file,
            usecols=["timestamp_sgt", *electrical],
            chunksize=SIT_CHUNK,
        ) as chunks:
            fast = _chunked_means(chunks, "timestamp_sgt", electrical, SIT_SECONDS)
        temperature = folder / f"{cell}_temperature.csv"
        if temperature.is_file():
            sensors = [
                c for c in pd.read_csv(temperature, nrows=0).columns if c != "datetime"
            ]
            with pd.read_csv(temperature, chunksize=SIT_CHUNK) as chunks:
                # A few readings of exactly 0 °C are dropouts of the logger.
                heat = _chunked_means(
                    (
                        c.assign(**{s: c[s].where(c[s] > 0) for s in sensors})
                        for c in chunks
                    ),
                    "datetime",
                    sensors,
                    SIT_SECONDS,
                )
            fast["temperature"] = heat.mean(axis=1).reindex(fast.index)
            del heat
        else:
            fast["temperature"] = np.nan
        # Hold the last step with records for at most SIT_HOLD seconds.
        every = pd.RangeIndex(fast.index.min(), fast.index.max() + 1)
        full = fast.reindex(every).ffill(limit=SIT_HOLD // SIT_SECONDS)
        kept = full["voltage_V"].notna().to_numpy()
        grid = full.to_numpy(dtype=np.float64)[kept]
        steps = every.to_numpy()[kept]
        del fast, full
        breaks = np.flatnonzero(np.diff(steps) > 1) + 1
        edges = [0, *breaks.tolist(), len(grid)]
        options = {"covariate_only": frozenset(("current",))}
        for start, stop in _spread_over(edges, SIT_PIECES):
            yield Stretch(
                "sit_lfp_prismatic",
                f"{cell}/fast@{start}",
                channels,
                grid[start:stop],
                **options,
            )
        slow, slow_edges = _grid_means(steps * SIT_SECONDS, grid, SIT_SLOW_SECONDS)
        for start, stop in _spread_over(slow_edges, SIT_SLOW_PIECES):
            yield Stretch(
                "sit_lfp_prismatic",
                f"{cell}/slow@{start}",
                channels,
                slow[start:stop],
                **options,
            )


def upc_pack_wltp(public):
    """A 36-cell lithium-ion pack (three parallel strings of 12) cycled with CC-CV charges and WLTP drive cycles through a commercial BMS over CAN (Universitat Politècnica de Catalunya, 2025).

    CORA (Dataverse) dataset doi:10.34810/data2395, version 3: all 412
    parquet files (one per cycle: capacity checks and WLTP cycles, each
    with its charges and rests). Every file holds the pack current,
    voltage and BMS SoC, the current and voltage of each string, the 36
    cell voltages, a top and a bottom surface temperature per cell, the
    chamber temperatures and humidity and the pack resistance from a
    separate meter, about every 0.4 s; put on a grid of `UPC_SECONDS` s
    (means; a step without a reading holds the one before for at most
    `UPC_HOLD` s, a longer silence ends a stretch). `UPC_FILES` files,
    spread over the campaign, `UPC_PIECES` pieces each. A piece carries
    the pack current, voltage, SoC and resistance, the three string
    currents, the chamber temperature inside, `UPC_CELLS` cell voltages
    and `UPC_TEMPERATURES` cell temperatures, taken in turn so that all
    cells come up. A cell sensor whose median reads above `UPC_BROKEN` °C
    is broken and skipped; a pack resistance above `UPC_RESISTANCE_MAX`
    ohm (the meter's out-of-range value) is missing. Min, max and average
    cell voltages (computed),
    limits, humidity, the string voltages (the pack voltage) and labels
    are left out. The pack current follows the test profile and the
    chamber temperature is set: both are covariates only.
    """
    pack = {
        "Current_Actual_Battery [A]": "pack current",
        "Voltage_Actual_Battery [V]": "pack voltage",
        "SoC_Actual_Battery [percent]": "state of charge",
        "Resistance_Actual_Battery_IT5101 [Ohm]": "pack resistance",
        "Current_Actual_P1 [A]": "string 1 current",
        "Current_Actual_P2 [A]": "string 2 current",
        "Current_Actual_P3 [A]": "string 3 current",
        "Temperature_IN_Chamber [degC]": "chamber temperature",
    }
    cells = [f"P{p}S{s}" for p in (1, 2, 3) for s in range(1, 13)]
    sensors = [(c, side) for c in cells for side in ("Top", "Bottom")]
    files = sorted((public / "upc_pack_wltp").glob("Qtzl_Cycle_*.parquet"))
    for number, file in enumerate(_spread(files, UPC_FILES)):
        frame = pd.read_parquet(file)
        frame = frame.dropna(subset=["Timestamp"]).sort_values("Timestamp")
        clock = (
            frame["Timestamp"].to_numpy() - np.datetime64("2025-01-01")
        ) / np.timedelta64(1, "s")
        names = [
            *pack,
            *[f"Voltage_Cell_{c} [V]" for c in cells],
            *[f"Temperature_Cell_{side}_{c} [degC]" for c, side in sensors],
        ]
        values = _numeric(frame[names]).to_numpy(dtype=np.float64, copy=True)
        del frame
        resistance = values[:, 3]  # a view
        resistance[resistance > UPC_RESISTANCE_MAX] = np.nan
        grid, edges = _held_grid(clock, values, UPC_SECONDS, UPC_HOLD)
        del values
        working = [
            k
            for k in range(len(sensors))
            if np.nanmedian(grid[:, len(pack) + len(cells) + k]) <= UPC_BROKEN
        ]
        for turn, (start, stop) in enumerate(_spread_over(edges, UPC_PIECES)):
            first = number * UPC_PIECES + turn
            chosen_cells = [
                (first * UPC_CELLS + k) % len(cells) for k in range(UPC_CELLS)
            ]
            chosen_sensors = [
                working[(first * UPC_TEMPERATURES + k) % len(working)]
                for k in range(UPC_TEMPERATURES)
            ]
            columns = [
                *range(len(pack)),
                *[len(pack) + c for c in chosen_cells],
                *[len(pack) + len(cells) + k for k in chosen_sensors],
            ]
            yield Stretch(
                "upc_pack_wltp",
                f"{file.stem}@{start}",
                [
                    *pack.values(),
                    *[f"cell {cells[c]} voltage" for c in chosen_cells],
                    *[
                        f"cell {sensors[k][0]} {sensors[k][1].lower()} temperature"
                        for k in chosen_sensors
                    ],
                ],
                grid[start:stop][:, columns],
                covariate_only=frozenset(("pack current", "chamber temperature")),
            )


def _basytec_text(stream):
    """Time (s), voltage, current, Ah counter and temperature of a BaSyTec text export."""
    header = None
    for raw in stream:
        line = raw.decode("latin-1")
        if line.startswith("~Time["):
            header = line[1:].split()
            break
    if header is None:
        return None
    # "DateTime" is written as two fields (date and time).
    tokens = []
    for name in header:
        tokens += [name, f"{name}_time"] if name == "DateTime" else [name]
    wanted = ["Time[h]", "U[V]", "I[A]", "Ah[Ah]"]
    wanted += [n for n in tokens if n.startswith("T1[")]
    frame = pd.read_csv(
        stream,
        sep=" ",
        header=None,
        names=tokens,
        usecols=wanted,
        comment="~",
        encoding="latin-1",
    )
    frame = _numeric(frame).dropna(subset=["Time[h]"])
    clock = frame["Time[h]"].to_numpy(dtype=np.float64) * 3600.0
    return clock, frame[wanted[1:]].to_numpy(dtype=np.float64)


def tub_drive_cycles(public):
    """LG INR21700-M50LT cells driven through 12 vehicle drive cycles at five ambient temperatures, 5 to 45 °C (Yao, Technische Universität Berlin, 2024).

    DepositOnce doi:10.14279/depositonce-21133: the whole archive was
    fetched and the raw cycler exports (`0_raw/JY_SOC_*deg/`) are read
    from it: three cells, each with its four drive cycles per temperature
    (a 1C CC-CV charge, a two-hour rest, the cycle repeated down to 2.5
    V, four times), as the BaSyTec cycler logged them (10 Hz in charges
    and cycles, 1 Hz in rests): voltage, current, the Ah counter and the
    surface temperature. On a grid of `TUB_SECONDS` s (means; a step
    without a row holds the one before for at most `TUB_HOLD` s, a longer
    silence ends a stretch), `TUB_PIECES` pieces per cell and
    temperature, spread over the test. The split and resampled copies of
    the same records (`1_split`, `2_preprocessed`) and the capacity tests
    are not read. The current follows the drive cycle and is a covariate
    only.
    """
    channels = ["voltage", "current", "charge counter", "surface temperature"]
    with zipfile.ZipFile(
        public / "tub_drive_cycles" / "Lithium-Ion Battery Drive Cycle Dataset.zip"
    ) as archive:
        names = sorted(
            n
            for n in archive.namelist()
            if "/0_raw/JY_SOC_" in n and n.endswith(".txt")
        )
        for name in names:
            with archive.open(name) as stream:
                read = _basytec_text(stream)
            if read is None:
                continue
            clock, values = read
            grid, edges = _held_grid(clock, values, TUB_SECONDS, TUB_HOLD)
            del clock, values
            for start, stop in _spread_over(edges, TUB_PIECES):
                yield Stretch(
                    "tub_drive_cycles",
                    f"{Path(name).stem}@{start}",
                    channels,
                    grid[start:stop],
                    covariate_only=frozenset(("current",)),
                )


def tub_internal_temperature(public):
    """LG INR21700-M50LT cells with a thermocouple inside, driven through 12 vehicle drive cycles at five ambient temperatures (Yao, Droese and Kowal, Technische Universität Berlin, 2026).

    DepositOnce doi:10.14279/depositonce-25110: the whole archive was
    fetched and the raw cycler exports (`0_raw/`, one parquet file per
    cell and ambient temperature, three cells) are read from it. A type K
    sensor was put in the centre of each cell; the test plan is that of
    `tub_drive_cycles` (charge, rest, drive cycles down to 2.5 V, four
    cycles per temperature). Voltage, current and four temperatures
    (column 2 is the surface, column 3 the inside of the cell; 1 and 4
    are not described, and 1 reads about 25 °C at every chamber
    temperature, likely the room), logged at 10 Hz in charges and cycles and 1 Hz in
    rests, on a grid of `TUB_SECONDS` s (means; a step without a row holds
    the one before for at most `TUB_HOLD` s). `TUB_INTERNAL_PIECES` pieces
    per cell and temperature, spread over the test. The impedance and
    auxiliary columns (empty), step labels and the split and resampled
    copies are left out. The current follows the drive cycle; it and
    temperature 1 are covariates only.
    """
    columns = {
        "Voltage[V]": "voltage",
        "Current[A]": "current",
        "Temperature1[°C]": "temperature 1",
        "Temperature2[°C]": "surface temperature",
        "Temperature3[°C]": "internal temperature",
        "Temperature4[°C]": "temperature 4",
    }
    with zipfile.ZipFile(
        public
        / "tub_internal_temperature"
        / "Lithium-Ion Battery Internal Temperature Dataset.zip"
    ) as archive:
        names = sorted(
            n
            for n in archive.namelist()
            if n.startswith("0_raw/") and n.endswith(".parquet")
        )
        for name in names:
            frame = pd.read_parquet(
                io.BytesIO(archive.read(name)), columns=["Testtime[s]", *columns]
            )
            frame = _numeric(frame).dropna(subset=["Testtime[s]"])
            frame = frame.sort_values("Testtime[s]", kind="stable")
            grid, edges = _held_grid(
                frame["Testtime[s]"].to_numpy(),
                frame[list(columns)].to_numpy(dtype=np.float64),
                TUB_SECONDS,
                TUB_HOLD,
            )
            del frame
            for start, stop in _spread_over(edges, TUB_INTERNAL_PIECES):
                yield Stretch(
                    "tub_internal_temperature",
                    f"{Path(name).stem}@{start}",
                    list(columns.values()),
                    grid[start:stop],
                    covariate_only=frozenset(("current", "temperature 1")),
                )


def tub_lfp_doe(public):
    """LFP 18650 cells (1.8 Ah) aged at 25 °C under a design of experiments in charge rate, discharge rate and depth of discharge, 2023 (Rzepka, Technische Universität Berlin, 2025).

    DepositOnce doi:10.14279/depositonce-24800: the whole archive of
    parquet files was fetched: 15 cells, each in partitions of about 16
    days (6 to 15 per cell) logged once a second: voltage, current and
    the surface temperature. Two views per cell: `LFP_DOE_PIECES` pieces
    per partition as logged (on a grid of `LFP_DOE_SECONDS` s; a step
    without a row holds the one before for at most `LFP_DOE_HOLD` s), and
    the whole life on a grid of `LFP_DOE_SLOW_SECONDS` s (means, the
    partitions put one after the other on the absolute clock),
    `LFP_DOE_SLOW_PIECES` pieces spread over it. The auxiliary and
    impedance columns (almost all empty), step labels and clocks are left
    out. The current is set by the test schedule and is a covariate only.
    """
    channels = ["voltage", "current", "temperature"]
    columns = ["Voltage[V]", "Current[A]", "Temperature[°C]"]
    options = {"covariate_only": frozenset(("current",))}
    with zipfile.ZipFile(
        public / "tub_lfp_doe" / "MGFarm_18650_parquet.zip"
    ) as archive:
        partitions = {}
        for name in sorted(archive.namelist()):
            if name.endswith(".parquet"):
                partitions.setdefault(name.split("/")[-2], []).append(name)
        for cell, names in sorted(partitions.items()):
            slow = []
            for name in names:
                frame = pd.read_parquet(
                    io.BytesIO(archive.read(name)),
                    columns=[
                        "Absolute_Time[yyyy-mm-dd hh:mm:ss]",
                        "Testtime[s]",
                        *columns,
                    ],
                )
                start = pd.Timestamp(frame.iloc[0, 0])
                frame = _numeric(frame.iloc[:, 1:]).dropna(subset=["Testtime[s]"])
                frame = frame.sort_values("Testtime[s]", kind="stable")
                clock = frame["Testtime[s]"].to_numpy()
                values = frame[columns].to_numpy(dtype=np.float64)
                del frame
                grid, edges = _held_grid(clock, values, LFP_DOE_SECONDS, LFP_DOE_HOLD)
                for a, b in _spread_over(edges, LFP_DOE_PIECES):
                    yield Stretch(
                        "tub_lfp_doe",
                        f"{Path(name).stem}@{a}",
                        channels,
                        grid[a:b],
                        **options,
                    )
                del grid
                offset = (start - pd.Timestamp("2023-01-01")).total_seconds()
                step = (clock + offset) // LFP_DOE_SLOW_SECONDS
                slow.append(pd.DataFrame(values).groupby(step.astype(np.int64)).mean())
                del clock, values
            minutes = pd.concat(slow).groupby(level=0).mean()
            del slow
            grid = minutes.to_numpy(dtype=np.float64)
            breaks = np.flatnonzero(np.diff(minutes.index.to_numpy()) > 1) + 1
            edges = [0, *breaks.tolist(), len(grid)]
            for a, b in _spread_over(edges, LFP_DOE_SLOW_PIECES):
                yield Stretch(
                    "tub_lfp_doe",
                    f"{cell}/minute@{a}",
                    channels,
                    grid[a:b],
                    **options,
                )


READERS = {
    "grid_bess_racks": grid_bess_racks,
    "evtol_cells": evtol_cells,
    "storage_station_cells": storage_station_cells,
    "myanmar_pv_bess": myanmar_pv_bess,
    "opencem_microgrid": opencem_microgrid,
    "nextgen_home_batteries": nextgen_home_batteries,
    "sit_lfp_prismatic": sit_lfp_prismatic,
    "upc_pack_wltp": upc_pack_wltp,
    "tub_drive_cycles": tub_drive_cycles,
    "tub_internal_temperature": tub_internal_temperature,
    "tub_lfp_doe": tub_lfp_doe,
}
