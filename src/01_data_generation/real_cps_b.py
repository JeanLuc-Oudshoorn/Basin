"""Cyber-physical readers, group b: engines (collection real_add_v5_cps; see real_cps_sources.py)."""

import io
import zipfile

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

# arc_gloria_ship: three machines logged once a second for three months.
SHIP_HOLD = 5  # seconds: a longer silence (or the engine off) ends a stretch
SHIP_PIECES = {  # per machine, of its readings by the second, spread over the voyages
    "main_engine": 110,
    "generator_port": 90,
    "generator_starboard": 90,
}
SHIP_MINUTES = 60  # seconds per row of the slow view
SHIP_MINUTE_PIECES = 25  # per machine, of the slow view
SHIP_CHUNK_ROWS = 500_000  # rows of a CSV read at a time
SHIP_RUNNING_RPM = {  # a slower engine is stopped
    "main_engine": 100.0,
    "generator_port": 1000.0,
    "generator_starboard": 1000.0,
}
SHIP_SLOW = (
    "oil temperature",
    "fresh water temperature",
    "sea water outlet temperature",
)


def arc_gloria_ship(public):
    """Main propulsion engine and two diesel generator sets of the sail training ship ARC Gloria, September to December 2025 (Universidad Tecnológica de Bolívar, 2026).

    Zenodo record 18330661, the whole archive (three CSV files read from
    the zip as they are). Readings once a second (a step is sometimes two
    seconds) over 102 days of voyages: the main engine's speed, oil
    pressure and temperature, fresh-water and sea-water outlet
    temperatures and the six cylinder (exhaust) temperatures; the
    generators' speed, oil and fuel pressure and oil, fresh-water and
    sea-water temperatures (the starboard set logs fewer). The ship sails
    under wind much of the time, so the generators are often stopped: rows
    with the engine stopped (speed under `SHIP_RUNNING_RPM`) are left out.
    The running rows are put on a grid of one second (a second without a
    reading holds the one before, for at most `SHIP_HOLD` seconds; a longer
    silence or a stop ends a stretch). Two views per machine:
    `SHIP_PIECES` pieces by the second, spread over the three months, and
    `SHIP_MINUTE_PIECES` pieces of minute means (`SHIP_MINUTES`), cut at
    every missing minute. By the second, the oil and water temperatures
    (0.1 °C steps) hardly move within a piece; there they are covariates
    only (`SHIP_SLOW`). The navigation leg label is not read.
    """
    names = {
        "engine_rpm": "engine speed",
        "generator_speed_rpm": "generator speed",
        "oil_pressure_bar": "oil pressure",
        "fuel_pressure_bar": "fuel pressure",
        "oil_temp_c": "oil temperature",
        "oil_temperature_c": "oil temperature",
        "freshwater_temp_c": "fresh water temperature",
        "freshwater_temperature_c": "fresh water temperature",
        "seawater_outlet_temp_c": "sea water outlet temperature",
        "seawater_outlet_temperature_c": "sea water outlet temperature",
        **{f"cyl_{n}_temp_c": f"cylinder {n} temperature" for n in range(1, 7)},
    }
    archive_file = public / "arc_gloria_ship" / "main_machinery_sensored.zip"
    with zipfile.ZipFile(archive_file) as archive:
        for machine, most in SHIP_PIECES.items():
            with archive.open(f"{machine}.csv") as stream:
                header = pd.read_csv(stream, nrows=0).columns
            columns = [c for c in header if c in names]
            speed = next(c for c in columns if c.endswith("rpm"))
            clocks, parts = [], []
            with archive.open(f"{machine}.csv") as stream:
                for chunk in pd.read_csv(
                    stream, usecols=["timestamp", *columns], chunksize=SHIP_CHUNK_ROWS
                ):
                    when = pd.to_datetime(chunk["timestamp"], format="ISO8601")
                    values = _numeric(chunk[columns])
                    running = (values[speed] > SHIP_RUNNING_RPM[machine]).to_numpy()
                    clocks.append(
                        when.to_numpy("datetime64[s]").astype(np.int64)[running]
                    )
                    parts.append(values.to_numpy(dtype=np.float64)[running])
            clock = np.concatenate(clocks)
            values = np.concatenate(parts)
            del clocks, parts
            channels = [names[c] for c in columns]
            fast = {"covariate_only": frozenset(SHIP_SLOW) & set(channels)}
            # Runs of readings without a longer silence; the grid is made
            # only for the runs that give a chosen piece (memory).
            starts = np.r_[0, np.flatnonzero(np.diff(clock) > SHIP_HOLD) + 1]
            stops = np.r_[starts[1:], len(clock)]
            whole = [
                (run, a, b)
                for run, (s, e) in enumerate(zip(starts, stops))
                for a, b in pieces(int(clock[e - 1] - clock[s]) + 1)
            ]
            chosen = _spread(whole, most)
            for run in sorted({c[0] for c in chosen}):
                s, e = starts[run], stops[run]
                grid, _ = _held_grid(clock[s:e], values[s:e], 1, SHIP_HOLD)
                for _, a, b in (c for c in chosen if c[0] == run):
                    yield Stretch(
                        "arc_gloria_ship",
                        f"{machine}/seconds@{clock[s] + a}",
                        channels,
                        grid[a:b],
                        **fast,
                    )
            slow, slow_edges = _grid_means(clock, values, SHIP_MINUTES)
            for start, stop in _spread_over(slow_edges, SHIP_MINUTE_PIECES):
                yield Stretch(
                    "arc_gloria_ship",
                    f"{machine}/minutes@{start}",
                    channels,
                    slow[start:stop],
                )
            del clock, values, slow


# magne_egt_margin: one row per take-off of an airline engine.
MAGNE_GAP_DAYS = 30  # a longer pause between take-offs ends a stretch
MAGNE_STATOR_LIMIT = 100.0  # degrees: a stator vane position beyond is a bad reading


def magne_egt_margin(public):
    """Take-off snapshots of 46 airline turbofan engines (16 aircraft, 48 installations) over four to five years, with 412 engine washes (Beihang University and Tsinghua University, 2026).

    Zenodo record 25364071 (MAGNE data, version 1.0), all ten archives;
    only `data/observations.csv` is read (in part 3), from the zip as it
    is. The readme describes processed records from the airline's
    operational monitoring database (pseudonymised, dates shifted); it is
    not built on NASA data. One row per take-off, in order (the take-offs
    are about a day apart but irregular in time; the rows are not put on a
    clock grid): high-pressure turbine discharge temperature (ZT49, the
    exhaust gas temperature), fan and core speeds (% N1, N2), variable
    stator vane and bleed valve positions, and the N1 front and rear and
    N2 front vibration amplitudes. One stretch per installation of an
    engine, ended by a pause of more than `MAGNE_GAP_DAYS` days. The N1
    phase angles are left out (angles that wrap around at 360°), as are
    the expert-assessed EGT margin (a label), the wash flags and counters,
    and the model estimates; a stator vane position beyond
    `MAGNE_STATOR_LIMIT` (one reading of 14,400) is set missing.
    """
    names = {
        "ZT49": "turbine discharge temperature",
        "ZPCN12": "fan speed",
        "ZPCN25": "core speed",
        "ZVSV": "stator vane position",
        "ZVBV": "bleed valve position",
        "ZVB1F": "fan vibration front",
        "ZVB1R": "fan vibration rear",
        "ZVB2F": "core vibration front",
    }
    folder = public / "magne_egt_margin"
    frame = None
    for archive_file in sorted(folder.glob("MAGNE-data-v1.0-part*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            if "data/observations.csv" in archive.namelist():
                frame = pd.read_csv(
                    io.BytesIO(archive.read("data/observations.csv")),
                    usecols=["installation_id", "observation_datetime", *names],
                )
                break
    if frame is None:
        return
    frame["when"] = pd.to_datetime(frame["observation_datetime"])
    frame = frame.sort_values(["installation_id", "when"], kind="stable")
    stator = frame["ZVSV"].abs() > MAGNE_STATOR_LIMIT
    frame.loc[stator, "ZVSV"] = np.nan
    for installation, rows in frame.groupby("installation_id", sort=True):
        days = rows["when"].diff().dt.total_seconds().to_numpy() / 86400
        starts = np.r_[0, np.flatnonzero(days > MAGNE_GAP_DAYS), len(rows)]
        values = _numeric(rows[list(names)]).to_numpy(dtype=np.float64)
        for number, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
            yield Stretch(
                "magne_egt_margin",
                f"{installation}/{number}",
                list(names.values()),
                values[start:stop],
            )


# si_engine_emissions: 23 runs of a spark-ignition engine, sensors at 2 kHz, gases about 1 Hz.
SI_RATE = 2000  # values a second of the engine sensors
SI_FAST_PIECES = 6  # per run, of the engine sensors as recorded (a piece is about 1 s)
SI_DECIMATE = 20  # values averaged per row of the middle view (100 rows a second)
SI_MID_PIECES = 10  # per run, of the middle view (a piece is about 20 s)
SI_DEAD_VOLTS = (
    0.01  # a sensor whose 1-99 % range is narrower does not work in that run
)


def si_engine_emissions(public):
    """A spark-ignition engine on a test bench, 23 runs from a cold or a warmed-up start: engine sensors and an exhaust gas analyser (Universidad Autónoma de Querétaro, 2026).

    Zenodo record 25134796 (version 1.0.0), the 23 MATLAB v7.3 files (read
    with h5py; the loaders that come with the record are not used). Each
    run is 14 to 30 minutes: manifold absolute pressure, throttle position,
    intake air and coolant temperature, the two voltages of the wideband
    air-fuel ratio sensor and the mass air flow (all as sensor voltages)
    and the engine speed (derived by the publisher from the crankshaft
    signal), 2,000 values a second; and six channels of the exhaust gas
    analyser (hydrocarbons, CO, CO2, O2, NO, lambda) about once a second on
    an irregular clock. Three views per run: `SI_FAST_PIECES` pieces of the
    engine sensors as recorded, spread over the run; `SI_MID_PIECES` pieces
    of means over `SI_DECIMATE` values (100 rows a second); and the whole
    run by the second (means of the engine sensors, the gas readings of
    that second; the publisher notes that the gas clock is aligned with
    the sensors only approximately, most in runs 1 to 14), which follows
    the warm-up of the 12 cold starts. The
    crankshaft position signal (20 kHz pulse train) is not read. A sensor
    that does not work in a run (range under `SI_DEAD_VOLTS`; the
    air-fuel ratio voltages in many runs) is left out of that run, and a
    gas reading of all zeros (the analyser before its first reading) is
    set missing, as is lambda 0. The temperatures hardly move within a
    piece of the fast views and are covariates only there, as are the
    throttle position and engine speed in the view as recorded.
    """
    import warnings

    import h5py

    sensors = [
        "manifold pressure",
        "throttle position",
        "intake air temperature",
        "coolant temperature",
        "air-fuel ratio voltage 1",
        "air-fuel ratio voltage 2",
        "mass air flow",
    ]
    gases = [
        "hydrocarbons",
        "carbon monoxide",
        "carbon dioxide",
        "oxygen",
        "nitric oxide",
        "lambda",
    ]
    channels = [*sensors, "engine speed"]
    slow_moving = {"intake air temperature", "coolant temperature"}
    fast = {
        "covariate_only": frozenset(slow_moving | {"throttle position", "engine speed"})
    }
    middling = {"covariate_only": frozenset(slow_moving)}
    for file in sorted((public / "si_engine_emissions").glob("EXP_*.mat")):
        with h5py.File(file, "r") as content:
            values = np.vstack([content["Sensors"][:], content["RPM"][:]]).T.astype(
                np.float64
            )
            clock = content["tGases"][0].astype(np.float64)
            readings = content["Gases"][:].T.astype(np.float64)
        spread = np.nanpercentile(values[:, : len(sensors)], [1, 99], axis=0)
        alive = [
            i
            for i in range(len(sensors))
            if spread[1, i] - spread[0, i] >= SI_DEAD_VOLTS
        ]
        keep = [*alive, len(sensors)]
        names = [channels[i] for i in keep]
        values = values[:, keep]
        run = file.stem
        for start, stop in _spread(pieces(len(values)), SI_FAST_PIECES):
            yield Stretch(
                "si_engine_emissions",
                f"{run}/as_recorded@{start}",
                names,
                values[start:stop],
                **fast,
            )
        rows = len(values) // SI_DECIMATE
        seconds = len(values) // SI_RATE
        with warnings.catch_warnings():
            # The engine speed is missing until the crankshaft signal starts.
            warnings.simplefilter("ignore", RuntimeWarning)
            middle = np.nanmean(
                values[: rows * SI_DECIMATE].reshape(rows, SI_DECIMATE, -1), axis=1
            )
            slow = np.nanmean(
                values[: seconds * SI_RATE].reshape(seconds, SI_RATE, -1), axis=1
            )
        for start, stop in _spread(pieces(rows), SI_MID_PIECES):
            yield Stretch(
                "si_engine_emissions",
                f"{run}/hundredths@{start}",
                names,
                middle[start:stop],
                **middling,
            )
        del values, middle
        readings[(readings == 0).all(axis=1)] = np.nan
        readings[readings[:, gases.index("lambda")] == 0, gases.index("lambda")] = (
            np.nan
        )
        second = np.floor(clock).astype(np.int64)
        inside = (second >= 0) & (second < seconds)
        grid = (
            pd.DataFrame(readings[inside])
            .groupby(second[inside])
            .mean()
            .reindex(range(seconds))
            .to_numpy(dtype=np.float64)
        )
        yield Stretch(
            "si_engine_emissions",
            f"{run}/seconds",
            [*names, *gases],
            np.hstack([slow, grid]),
        )


# dual_fuel_engine: 36 recordings of 510 cycles, sampled once per crank angle degree.
DF_CYCLE_ROWS = 720  # crank angle degrees per engine cycle (two turns)
DF_BAR_PER_VOLT = 15.0  # charge amplifier of the cylinder pressure sensor
DF_PIECES = 5  # per recording, as recorded (a piece is about three cycles)
DF_COARSE = 4  # crank angle degrees per row of the coarse view
DF_COARSE_PIECES = (
    6  # per recording, of the coarse view (a piece is about eleven cycles)
)


def dual_fuel_engine(public):
    """A 2.5-litre turbocharged diesel engine (Toyota 2KD-FTV) run on diesel and on diesel with 10, 20 or 30 % natural gas, at nine speeds (Universiti Tun Hussein Onn Malaysia, 2021).

    Mendeley Data 2yvx7f9yfm (version 1): the 36 TDMS files of the
    combustion analyser (one per speed from 1,400 to 3,000 rpm and fuel
    ratio, at an equivalence ratio of 0.7), converted once to parquet
    (folder `converted`, with npTDMS). Each holds 510 consecutive engine
    cycles sampled once per crank angle degree (720 rows a cycle):
    cylinder 1 pressure (turned from volts into bar with the charge
    amplifier's 15 bar/V, as in the record's workbooks), the diesel
    injector signal, the knock sensor and the mass air flow sensor
    (volts); and the engine speed per cycle. Three views per recording:
    `DF_PIECES` pieces as recorded, spread over it; `DF_COARSE_PIECES`
    pieces of rows of `DF_COARSE` degrees (means; the knock sensor as its
    root mean square); and the whole recording with one row per cycle
    (peak pressure and its crank angle, knock root mean square, mean air
    flow, engine speed). The injector signal is the engine control's
    command and is a covariate only; so is the air flow within a cycle
    (it hardly moves at a steady speed). The workbooks (the same cycles
    arranged per sheet), the engine performance and emission summary and
    the set-up picture are not read. The record's block accelerometer
    channel is empty in the TDMS files.
    """
    folder = public / "dual_fuel_engine" / "converted"
    names = ["cylinder pressure", "injector signal", "knock sensor", "mass air flow"]
    command = {"covariate_only": frozenset(("injector signal", "mass air flow"))}
    for file in sorted(folder.glob("*.parquet")):
        if file.stem.endswith("_cycles"):
            continue
        frame = pd.read_parquet(file)
        values = frame[["pressure_v", "injector_v", "knock_v", "maf_v"]].to_numpy(
            dtype=np.float64, copy=True
        )
        values[:, 0] *= DF_BAR_PER_VOLT
        del frame
        run = file.stem
        for start, stop in _spread(pieces(len(values)), DF_PIECES):
            yield Stretch(
                "dual_fuel_engine",
                f"{run}/degrees@{start}",
                names,
                values[start:stop],
                **command,
            )
        rows = len(values) // DF_COARSE
        blocks = values[: rows * DF_COARSE].reshape(rows, DF_COARSE, -1)
        coarse = blocks.mean(axis=1)
        knock = blocks[:, :, 2]
        coarse[:, 2] = np.sqrt(
            ((knock - knock.mean(axis=1, keepdims=True)) ** 2).mean(axis=1)
        )
        coarse_names = [*names[:2], "knock sensor rms", names[3]]
        for start, stop in _spread(pieces(rows), DF_COARSE_PIECES):
            yield Stretch(
                "dual_fuel_engine",
                f"{run}/four_degrees@{start}",
                coarse_names,
                coarse[start:stop],
                **command,
            )
        count = len(values) // DF_CYCLE_ROWS
        cycles = values[: count * DF_CYCLE_ROWS].reshape(count, DF_CYCLE_ROWS, -1)
        pressure = cycles[:, :, 0]
        knock = cycles[:, :, 2]
        speed = pd.read_parquet(folder / f"{run}_cycles.parquet")["speed_rpm"].to_numpy(
            dtype=np.float64
        )
        speed = np.r_[speed, np.full(max(0, count - len(speed)), np.nan)][:count]
        per_cycle = np.column_stack(
            [
                pressure.max(axis=1),
                pressure.argmax(axis=1) - DF_CYCLE_ROWS / 2,
                np.sqrt(
                    ((knock - knock.mean(axis=1, keepdims=True)) ** 2).mean(axis=1)
                ),
                cycles[:, :, 3].mean(axis=1),
                speed,
            ]
        )
        yield Stretch(
            "dual_fuel_engine",
            f"{run}/cycles",
            [
                "peak cylinder pressure",
                "crank angle of peak pressure",
                "knock sensor rms",
                "mass air flow",
                "engine speed",
            ],
            per_cycle,
        )


# tractor_mission_profiles: five tractors' CAN bus logs, five rows a second, over a year.
TRACTOR_PIECES = (
    45  # per tractor, of its readings as recorded (a piece is about 7 minutes)
)
TRACTOR_GAP = 2.0  # seconds: a longer pause in the log ends a stretch
TRACTOR_SLOW_SECONDS = 5  # per row of the slow view (means)
TRACTOR_SLOW_PIECES = 25  # per tractor, of the slow view (a piece is about 3 hours)
TRACTOR_CHUNK_ROWS = 1_000_000  # rows of a CSV read at a time
TRACTOR_FUEL_LIMIT = 500.0  # litres an hour: a larger fuel rate is a CAN error value
TRACTOR_RUNNING_RPM = 400.0  # a slower engine is off (the log goes on)


def tractor_mission_profiles(public):
    """Five Fendt tractors (77 to 240 kW) on a farm in southern Germany, a year of field work and transport: engine and drivetrain readings from the J1939 and ISOBUS CAN buses (Technical University of Munich, 2025).

    Zenodo record 14619787, all five archives (one per tractor, 1,245
    hours together). Read: the whole-year CSV of each tractor (from the
    zip as it is; the per-field extracts beside it are cut from the same
    log, and the pickle files are not touched), five rows a second:
    accelerator pedal, engine torque and load (% of the maximum), fuel
    rate, requested and actual engine speed, front and rear hitch
    position, rear draft force, wheel-based ground speed and rear PTO
    speed. A pause of more than `TRACTOR_GAP` seconds ends a stretch, and
    rows with the engine off (under `TRACTOR_RUNNING_RPM`; a fifth of the
    log of one tractor) are left out. The log is read twice in parts (the
    clock and engine speed first, to choose the pieces),
    so that a tractor is never held whole. Two views per tractor:
    `TRACTOR_PIECES` pieces as recorded (the steps are mostly 0.2 s, a
    few 0.1 or 0.4 s), spread over the year, and `TRACTOR_SLOW_PIECES`
    pieces of means over `TRACTOR_SLOW_SECONDS` seconds. The pedal and
    the requested engine speed are the driver's and controller's
    commands and are covariates only. GNSS position and altitude, the
    distance counter, the wheel speed in a second unit, the hitch
    in-work flags and the work-type and status labels are not read; a
    fuel rate above `TRACTOR_FUEL_LIMIT` (CAN error values) is set
    missing.
    """
    columns = {
        "AccelPedalPos1_(%)": "accelerator pedal",
        "ActualEngPercentTorque_(%)": "engine torque",
        "EngPercentLoadAtCurrentSpeed_(%)": "engine load",
        "EngFuelRate_(L/h)": "fuel rate",
        "EngRequestedSpeed_SpeedLimit_(RPM)": "requested engine speed",
        "EngSpeed_(RPM)": "engine speed",
        "FrontHitchPos_(%)": "front hitch position",
        "RearHitchPosition_[-]": "rear hitch position",
        "RearDraft_(N)": "rear draft force",
        "WheelBasedMachineSpeed_(m/s)": "ground speed",
        "RearPTOOutputShaftSpeed_(RPM)": "rear PTO speed",
    }
    channels = list(columns.values())
    fuel = channels.index("fuel rate")
    options = {
        "covariate_only": frozenset(("accelerator pedal", "requested engine speed"))
    }
    for archive_file in sorted((public / "tractor_mission_profiles").glob("*.zip")):
        tractor = archive_file.stem
        with zipfile.ZipFile(archive_file) as archive:
            name = next(
                n
                for n in archive.namelist()
                if n.count("/") == 1 and n.lower().endswith(".csv")
            )
            # First pass: the clock and engine speed, to find the pauses and
            # the engine off, and to choose the pieces.
            parts, speeds = [], []
            with archive.open(name) as stream:
                for chunk in pd.read_csv(
                    stream,
                    usecols=["Time_(s)", "EngSpeed_(RPM)"],
                    chunksize=TRACTOR_CHUNK_ROWS,
                ):
                    parts.append(
                        pd.to_timedelta(chunk["Time_(s)"]).dt.total_seconds().to_numpy()
                    )
                    speeds.append(
                        pd.to_numeric(chunk["EngSpeed_(RPM)"], errors="coerce")
                    )
            clock = np.concatenate(parts)
            off = ~(np.concatenate(speeds) >= TRACTOR_RUNNING_RPM)
            del parts, speeds
            step = np.diff(clock)
            new = np.r_[True, (step > TRACTOR_GAP) | (step < 0) | (off[1:] != off[:-1])]
            starts = np.flatnonzero(new)
            stops = np.r_[starts[1:], len(clock)]
            whole = [
                (start + a, start + b)
                for start, stop in zip(starts, stops)
                if not off[start]
                for a, b in pieces(stop - start)
            ]
            chosen = _spread(whole, TRACTOR_PIECES)
            fast = [np.empty((stop - start, len(channels))) for start, stop in chosen]
            # Second pass: the readings, kept only where they are used.
            sums, counts = [], []
            offset = 0
            with archive.open(name) as stream:
                for chunk in pd.read_csv(
                    stream, usecols=list(columns), chunksize=TRACTOR_CHUNK_ROWS
                ):
                    values = _numeric(chunk[list(columns)]).to_numpy(
                        dtype=np.float64, copy=True
                    )
                    values[values[:, fuel] > TRACTOR_FUEL_LIMIT, fuel] = np.nan
                    end = offset + len(values)
                    for piece, (start, stop) in zip(fast, chosen):
                        a, b = max(start, offset), min(stop, end)
                        if a < b:
                            piece[a - start : b - start] = values[
                                a - offset : b - offset
                            ]
                    running = ~off[offset:end]
                    window = (clock[offset:end] // TRACTOR_SLOW_SECONDS).astype(
                        np.int64
                    )
                    grouped = pd.DataFrame(values[running]).groupby(
                        window[running], sort=True
                    )
                    sums.append(grouped.sum(min_count=1))
                    counts.append(grouped.count())
                    offset = end
            for piece, (start, stop) in zip(fast, chosen):
                yield Stretch(
                    "tractor_mission_profiles",
                    f"{tractor}/as_recorded@{start}",
                    channels,
                    piece,
                    **options,
                )
            del fast, clock, off
            total = pd.concat(sums).groupby(level=0).sum(min_count=1)
            number = pd.concat(counts).groupby(level=0).sum()
            slow = (total / number.where(number > 0)).to_numpy(dtype=np.float64)
            slow_breaks = np.flatnonzero(np.diff(total.index.to_numpy()) > 1) + 1
            slow_edges = [0, *slow_breaks.tolist(), len(slow)]
            for start, stop in _spread_over(slow_edges, TRACTOR_SLOW_PIECES):
                yield Stretch(
                    "tractor_mission_profiles",
                    f"{tractor}/five_seconds@{start}",
                    channels,
                    slow[start:stop],
                    **options,
                )


READERS = {
    "arc_gloria_ship": arc_gloria_ship,
    "magne_egt_margin": magne_egt_margin,
    "si_engine_emissions": si_engine_emissions,
    "dual_fuel_engine": dual_fuel_engine,
    "tractor_mission_profiles": tractor_mission_profiles,
}
