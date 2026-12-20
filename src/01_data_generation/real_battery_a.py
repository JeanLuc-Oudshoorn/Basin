"""Battery readers, group a (collection real_add_v4_batteries; see real_battery_sources.py)."""

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from real_data_tables import (
    MAX_ROWS,
    Stretch,
    _grid_means,
    _held_grid,
    _numeric,
    _spread,
    _spread_over,
    spread_pieces,
)

# morrow_lfp_prismatic: the cycler logs every 1 to 30 s.
MORROW_SECONDS = 30  # per row of the fast view of a Morrow session
MORROW_HOLD = 120  # longest silence held on the fast grid; longer is a pause
MORROW_PIECES = 2  # per session, on the fast grid, spread over it
MORROW_SLOW_SECONDS = 600  # per row of the slow view (the whole session)
MORROW_SLOW_PIECES = 2  # per session, on the slow grid


def morrow_lfp_prismatic(public):
    """A 100 Ah LFP-graphite prismatic cell in development: 110 cells in cycle-life, storage, rate, HPPC and SOC-OCV tests from -20 to 60 °C (Morrow Batteries, 2026).

    Zenodo record 24261116 (version 1.0.1), the whole archive of 400
    parquet files in the Battery Data Format. Only the 140 session exports
    are read (one file per test session; the other 260 files are per-step
    extracts of the rate and HPPC sessions, cut from the same logs). A
    session holds voltage, current, the net charge counter and the ambient
    and cell-surface temperatures, logged every 1 to 30 s; the rows are put
    in order by the wall clock and on a grid (means), and a step without a
    reading holds the one before for at most `MORROW_HOLD` seconds (a
    longer silence is a pause and ends a stretch). Two views per session:
    `MORROW_PIECES` pieces by `MORROW_SECONDS` seconds, spread over it, and
    `MORROW_SLOW_PIECES` pieces of the whole session by `MORROW_SLOW_SECONDS`
    seconds. Power and energy counters are left out (computed from voltage
    and current), as are the clocks, cycle and step numbers. The current is
    set by the test schedule and is a covariate only.
    """
    columns = {
        "voltage_volt": "voltage",
        "current_ampere": "current",
        "net_capacity_ah": "net charge",
        "ambient_temperature_celsius": "ambient temperature",
        "surface_temperature_celsius": "surface temperature",
    }
    options = {"covariate_only": frozenset(("current",))}
    archive_file = (
        public / "morrow_lfp_prismatic" / "MORROW__TRFFCXXXXX__bdf-parquet.zip"
    )
    with zipfile.ZipFile(archive_file) as archive:
        # A rate or HPPC file is a session only if it is the full schedule.
        sessions = sorted(
            n
            for n in archive.namelist()
            if n.endswith(".bdf.parquet")
            and (
                not re.search(r"__(?:IRATE01|IHPPC01)__", n)
                or re.search(r"__full_s\d+\.bdf\.parquet$", n)
            )
        )
        for name in sessions:
            with archive.open(name) as stream:
                frame = pd.read_parquet(
                    io.BytesIO(stream.read()),
                    columns=["unix_time_second", *columns],
                )
            frame = _numeric(frame).dropna(subset=["unix_time_second"])
            frame = frame.sort_values("unix_time_second", kind="stable")
            clock = frame["unix_time_second"].to_numpy()
            values = frame[list(columns)].to_numpy(dtype=np.float64)
            del frame
            label = name.removeprefix("MORROW__").removesuffix(".bdf.parquet")
            grid, edges = _held_grid(clock, values, MORROW_SECONDS, MORROW_HOLD)
            for start, stop in _spread_over(edges, MORROW_PIECES):
                yield Stretch(
                    "morrow_lfp_prismatic",
                    f"{label}/seconds@{start}",
                    list(columns.values()),
                    grid[start:stop],
                    **options,
                )
            slow, slow_edges = _held_grid(
                clock, values, MORROW_SLOW_SECONDS, MORROW_SLOW_SECONDS * 3
            )
            for start, stop in _spread_over(slow_edges, MORROW_SLOW_PIECES):
                yield Stretch(
                    "morrow_lfp_prismatic",
                    f"{label}/ten_minutes@{start}",
                    list(columns.values()),
                    slow[start:stop],
                    **options,
                )


# lg_m50t_rpt: one CSV per reference test, logged about once a second.
LG_RPT_TESTS = 3  # reference tests per cell and kind of test, spread over its life
LG_RPT_PIECES = 2  # per reference test, spread over it
LG_RPT_GRID_SECONDS = 1  # per row of a test logged unevenly (GITT)
LG_RPT_HOLD = 15  # longest silence held on that grid


def lg_m50t_rpt(public):
    """LG M50T 21700 cells (NMC811|SiC) cycle-aged at 10, 25 and 40 °C in the 0-30 % and 0-100 % windows: reference tests (Imperial College London, 2022).

    Zenodo record 7235858, the whole archive. Read: the time series of the
    reference performance tests (0.1C and 0.5C discharges, GITT, hybrid
    pulse tests) of the 17 cells of experiments 1 and 5: voltage, current,
    charge and temperature (current and charge turned from mA and mAh into
    A and Ah), every 0.1 s (pulse tests) or 1 s (discharges). The GITT
    tests, logged every 0.1 s in the pulses and up to 10 s in the rests,
    are put on a grid of `LG_RPT_GRID_SECONDS` s (means; a step without a
    reading holds the one before for at most `LG_RPT_HOLD` s). Per cell and
    kind of test, `LG_RPT_TESTS` reference tests spread over the cell's
    life, and `LG_RPT_PIECES` pieces of each, spread over it. The
    degradation-mode fits (derived) and the example notebook are left out.
    The current is set by the test and is a covariate only.
    """
    columns = {
        "Voltage (V)": "voltage",
        "Current (mA)": "current",
        "Charge (mA.h)": "charge",
        "Temperature (degC)": "temperature",
    }
    with zipfile.ZipFile(
        public / "lg_m50t_rpt" / "Battery Degradation Data.zip"
    ) as archive:
        groups = {}
        for name in archive.namelist():
            match = re.search(r" - RPT(\d+) - ", name)
            if "Timeseries Data from RPTs/" not in name or match is None:
                continue
            # One group per cell and kind of test; the RPT number orders it.
            key = name.replace(match[0], " - RPT - ")
            groups.setdefault(key, []).append((int(match[1]), name))
        for key in sorted(groups):
            tests = [name for _, name in sorted(groups[key])]
            for name in _spread(tests, LG_RPT_TESTS):
                with archive.open(name) as stream:
                    frame = _numeric(pd.read_csv(stream))
                frame = frame.dropna(subset=["Time (s)"]).sort_values("Time (s)")
                label = name.split("Timeseries Data from RPTs/")[1].removesuffix(".csv")
                clock = frame["Time (s)"].to_numpy()
                # mA and mAh to A and Ah.
                values = frame[list(columns)].to_numpy(dtype=np.float64, copy=True)
                values[:, 1:3] /= 1000.0
                del frame
                steps = np.diff(clock)
                if len(steps) and np.quantile(steps, 0.9) > 2 * np.quantile(steps, 0.1):
                    # GITT: 0.1 s in the pulses, up to 10 s in the rests.
                    values, edges = _held_grid(
                        clock, values, LG_RPT_GRID_SECONDS, LG_RPT_HOLD
                    )
                else:
                    edges = [0, len(values)]
                for start, stop in _spread_over(edges, LG_RPT_PIECES):
                    yield Stretch(
                        "lg_m50t_rpt",
                        f"{label}@{start}",
                        list(columns.values()),
                        values[start:stop],
                        covariate_only=frozenset(("current",)),
                    )


# lg_m50t_drive_cycles: the cycler logs once a second.
LG_DRIVE_PIECES = 30  # per ageing-set file, as logged, spread over it
LG_DRIVE_SLOW_SECONDS = 60  # per row of the slow view of an ageing-set file
LG_DRIVE_SLOW_PIECES = 6  # per ageing-set file, on the slow grid


def lg_m50t_drive_cycles(public):
    """LG M50T 21700 cells aged with WLTP drive-cycle discharges over the full charge window at 10, 25 and 40 °C (Imperial College London, 2024).

    Zenodo record 10637534, experiment 4 ("Drive Cycle Aging (Control)"):
    of its 49 GB, only the raw degradation-cycling logs of the BioLogic
    cycler were fetched for one cell per temperature (A at 10 °C, D at
    25 °C, E in set 3 where D's file is oversized, F at 40 °C), ageing sets
    1, 3, 5, 7 and 9 (the main file of each set; the second part for D in
    set 1), read with single-member range requests (1.25 GB; one small
    probe file of cell B is also on disk and not read). The .mpr files were
    converted once to parquet in `converted/` (time, voltage, current,
    charge counter, temperature; about once a second; current and charge
    are turned from mA and mAh into A and Ah). Two views per file:
    `LG_DRIVE_PIECES` pieces as logged, spread over it, and
    `LG_DRIVE_SLOW_PIECES` pieces of the whole file by
    `LG_DRIVE_SLOW_SECONDS` seconds (means; a missing step ends a stretch).
    The current follows the drive cycle and is a covariate only.
    """
    channels = ["voltage", "current", "charge", "temperature"]
    names = ["voltage", "current_ma", "charge_mah", "temperature"]
    options = {"covariate_only": frozenset(("current",))}
    folder = public / "lg_m50t_drive_cycles" / "converted"
    for file in sorted(folder.rglob("*.parquet")):
        frame = pd.read_parquet(file, columns=["time", *names])
        frame = _numeric(frame).dropna(subset=["time", "voltage"])
        clock = frame["time"].to_numpy()
        values = frame[names].to_numpy(dtype=np.float64, copy=True)
        values[:, 1:3] /= 1000.0  # mA and mAh to A and Ah
        del frame
        label = file.stem.removeprefix("NDK - LG M50 deg - exp 4 - ")
        # Readings closer than a second apart (steps' first rows) are kept;
        # a gap of more than a minute splits the file.
        edges = [0, *(np.flatnonzero(np.diff(clock) > 60) + 1).tolist(), len(clock)]
        for start, stop in _spread_over(edges, LG_DRIVE_PIECES):
            yield Stretch(
                "lg_m50t_drive_cycles",
                f"{label}@{start}",
                channels,
                values[start:stop],
                **options,
            )
        slow, slow_edges = _grid_means(clock, values, LG_DRIVE_SLOW_SECONDS)
        for start, stop in _spread_over(slow_edges, LG_DRIVE_SLOW_PIECES):
            yield Stretch(
                "lg_m50t_drive_cycles",
                f"{label}/minute@{start}",
                channels,
                slow[start:stop],
                **options,
            )


# parallel_packs_thermal: the Basytec tester logs once a second.
PACK_PIECES = 10  # per block of 125 cycles of a pack, as logged, spread over it
PACK_SLOW_SECONDS = 60  # per row of the slow view of a block
PACK_SLOW_PIECES = 2  # per block, on the slow grid


def parallel_packs_thermal(public):
    """Six packs of two parallel-connected 5 Ah pouch cells (NMC) cycled 2,000 times with and without a thermal gradient between the cells (Imperial College London, 2023).

    Zenodo record 10207731: of its 17 GB, the Basytec logs of the pack
    cycling were fetched (single members of Raw_Data.zip by range
    requests, unpacked to `Raw_Data/Data/Pack/Pack_*/Cycling_Data/`), every
    other block of 125 cycles of each pack (8 of 16; 0.69 GB compressed).
    A log holds the pack
    voltage, current and charge counter and one or two temperatures, once
    a second. Two views per block: `PACK_PIECES` pieces as logged, spread
    over it, and `PACK_SLOW_PIECES` pieces of the whole block by
    `PACK_SLOW_SECONDS` seconds (means; a missing minute ends a stretch).
    The per-cell current loggers (Pico files, on their own clock, with no
    mapping of channels to cells in the record), the reference tests and
    the processed MATLAB files were not fetched. The current is set by the test plan and is a covariate only.
    """
    names = {"U[V]": "voltage", "I[A]": "current", "Ah[Ah]": "charge"}
    options = {"covariate_only": frozenset(("current",))}
    folder = public / "parallel_packs_thermal" / "Raw_Data" / "Data" / "Pack"
    for file in sorted(folder.glob("Pack_*/Cycling_Data/*.txt")):
        with file.open(encoding="latin-1") as stream:
            header = None
            for line in stream:
                if line.startswith("~Time[s]"):
                    header = line[1:].strip().split(",")
                    break
            if header is None:
                continue
            # Every log has T1; some also have a second sensor, T_2.
            wanted = ["Time[s]", *names]
            wanted += [h for h in header if h.startswith(("T1[", "T_2["))]
            channels = [
                names.get(
                    h, "temperature 1" if h.startswith("T1[") else "temperature 2"
                )
                for h in wanted[1:]
            ]
            frame = pd.read_csv(stream, header=None, names=header, usecols=wanted)
        frame = _numeric(frame).dropna(subset=["Time[s]"])
        clock = frame["Time[s]"].to_numpy()
        values = frame[wanted[1:]].to_numpy(dtype=np.float64)
        del frame
        label = f"{file.parent.parent.name}/{file.stem.split('_')[0]}"
        edges = [0, *(np.flatnonzero(np.diff(clock) > 60) + 1).tolist(), len(clock)]
        for start, stop in _spread_over(edges, PACK_PIECES):
            yield Stretch(
                "parallel_packs_thermal",
                f"{label}@{start}",
                channels,
                values[start:stop],
                **options,
            )
        slow, slow_edges = _grid_means(clock, values, PACK_SLOW_SECONDS)
        for start, stop in _spread_over(slow_edges, PACK_SLOW_PIECES):
            yield Stretch(
                "parallel_packs_thermal",
                f"{label}/minute@{start}",
                channels,
                slow[start:stop],
                **options,
            )


# The pulse tests of TBSI workbooks (lijing_pulses, retired_lfp_pulses).
PULSE_SLOW_SECONDS = 1  # per row of the slow view of a cell's pulse test
PULSE_GAP = 1.0  # seconds without a reading that end a stretch
PULSE_CURRENT = 0.05  # amperes above which the current is a pulse
PULSE_LEAD = 100  # rows (1 s) kept before the start of a pulse
MIN_PIECE = 112  # rows; shorter pieces are dropped by the build anyway


def _pulse_tests(source, public, most, slow_most):
    """Stretches of the pulse tests of TBSI workbooks converted to parquet (see lijing_pulses)."""
    channels = ["voltage", "current", "temperature", "charge"]
    options = {"covariate_only": frozenset(("current",))}
    cells = {}
    for file in sorted((public / source / "converted").rglob("*.parquet")):
        cell = re.sub(r"_Part_\d+-\d+", "", file.stem)
        cells.setdefault(cell, []).append(file)
    for cell, files in sorted(cells.items()):
        frame = pd.concat(
            [
                pd.read_parquet(
                    f, columns=["time", "voltage", "current", "temperature", "capacity"]
                )
                for f in files
            ]
        )
        frame = _numeric(frame).dropna(subset=["time", "voltage"])
        frame = frame.sort_values("time", kind="stable")
        clock = frame["time"].to_numpy()
        values = frame[["voltage", "current", "temperature", "capacity"]].to_numpy(
            dtype=np.float64
        )
        del frame
        label = cell.split("_ID_")[0]
        # A piece starts PULSE_LEAD rows before a pulse (the current leaves
        # zero) and runs on into the rest after it, within one stretch.
        gaps = np.flatnonzero(np.diff(clock) > PULSE_GAP) + 1
        ends = np.r_[gaps, len(clock)]
        active = np.abs(np.nan_to_num(values[:, 1])) > PULSE_CURRENT
        onsets = np.flatnonzero(active[1:] & ~active[:-1]) + 1
        taken = -1
        for onset in _spread(onsets.tolist(), most):
            start = max(onset - PULSE_LEAD, taken, 0)
            if gaps.size and np.any((gaps > start) & (gaps <= onset)):
                start = int(gaps[(gaps > start) & (gaps <= onset)][-1])
            stop = min(
                start + MAX_ROWS, int(ends[np.searchsorted(ends, onset, "right")])
            )
            if stop - start < MIN_PIECE:
                continue
            taken = stop
            yield Stretch(
                source, f"{label}@{start}", channels, values[start:stop], **options
            )
        slow, slow_edges = _grid_means(clock - clock[0], values, PULSE_SLOW_SECONDS)
        for start, stop in _spread_over(slow_edges, slow_most):
            yield Stretch(
                source,
                f"{label}/second@{start}",
                channels,
                slow[start:stop],
                **options,
            )


# lijing_pulses: the tester logs every 10 ms.
LIJING_PIECES = 14  # pulses per cell (about 20 s each), spread over the test
LIJING_SLOW_PIECES = 3  # per cell, on the slow grid (PULSE_SLOW_SECONDS)


def lijing_pulses(public):
    """Retired lithium-ion cells (LMO 10, 25 and 26 Ah; NMC 21 Ah) under bipolar current pulses at SOC steps from 5 to 90 % (TBSI and Xiamen Lijing, 2024).

    Zenodo record 13360631 ("Pulse Voltage Response Generation"): of its
    14 GB, the raw workbooks of 9 cells of each of the four cell types,
    spread over the cells of both batches, were fetched by single-member
    range requests (1.3 GB). The workbooks were converted once to parquet in `converted/`
    (wall clock, voltage, current, cell temperature, the step's charge
    counter). A cell's test (one or two workbooks) is logged every 10 ms:
    pulses of 30 ms to 5 s, each followed by a rest 15 times as long, at
    one SOC after another. Two views per cell: `LIJING_PIECES` pieces as
    logged, each from just before a pulse (`PULSE_LEAD` rows) into the
    rest after it, the pulses spread over the test, and
    `LIJING_SLOW_PIECES` pieces of the whole test by `PULSE_SLOW_SECONDS` s
    (means). A silence of more than
    `PULSE_GAP` s ends a stretch. The processed feature tables of the
    record are not read, and nothing generated by the publisher's models
    is used. The current is set by the test and is a covariate only.
    """
    yield from _pulse_tests("lijing_pulses", public, LIJING_PIECES, LIJING_SLOW_PIECES)


# retired_lfp_pulses: the tester logs every 10 ms.
RETIRED_PIECES = 8  # pulses per test (about 20 s each), spread over it
RETIRED_SLOW_PIECES = 3  # per test, on the slow grid (PULSE_SLOW_SECONDS)


def retired_lfp_pulses(public):
    """Retired LFP cells (20, 35 and 68 Ah) under bipolar current pulses of 0.5 to 2.5C at SOC steps (TBSI, 2026).

    Zenodo record 25284388 ("The informativeness of pulse excitation ...",
    version 1.0.0). The record is one 7z archive in 18 volumes (8.7 GB, five
    solid blocks); only the first workbooks of three blocks were fetched
    (one block per cell size), by range requests that stop after the last
    wanted workbook. The workbooks were converted once to parquet in
    `converted/` (wall clock, voltage, current, cell temperature, the
    step's charge counter). A test is logged every 10 ms: a sweep of pulses
    over the SOC steps, or one SOC chosen at random. Two views per test:
    `RETIRED_PIECES` pieces as logged, each from just before a pulse into
    the rest after it, the pulses spread over the test, and
    `RETIRED_SLOW_PIECES` pieces of the whole test by `PULSE_SLOW_SECONDS`
    s (means). The current is set by the test and is a covariate only.
    """
    yield from _pulse_tests(
        "retired_lfp_pulses", public, RETIRED_PIECES, RETIRED_SLOW_PIECES
    )


# calb_nmc_prismatic: converted to a grid of 10 s (see the docstring).
CALB_AGEING_PIECES = 16  # per ageing cell, spread over its test
CALB_TEST_PIECES = 4  # per characterisation test of a fresh cell
CALB_SLOW_STEPS = 60  # grid steps (10 s) per row of the slow view (10 minutes)
CALB_SLOW_PIECES = 2  # per ageing cell, on the slow grid


def calb_nmc_prismatic(public):
    """CALB 58 Ah prismatic NMC532|graphite cells: characterisation, calendar and cyclic ageing (NEXTBMS project, Medina et al., 2026).

    Zenodo record 25019208: the archives of the characterisation (3 fresh
    cells: formation, GITT, CC cycles at -5 to 45 °C, dynamic load
    profiles, HPPC) and of the ageing (5 calendar and 36 cyclic cells,
    up to 15 months each) were fetched whole (4.2 GB, 52 GB of CSV), as
    were the small half-cell and documentation archives; the teardown
    archive (post-mortem analysis) was not. A log holds voltage, current,
    cell temperature and chamber temperature, from ten times to once a
    second. Each log was streamed once out of the 7z archive into parquet
    in `converted/` on a grid of 10 s (means; a step without a reading is
    left out, which ends a stretch). Per ageing cell `CALB_AGEING_PIECES`
    pieces spread over its test, and `CALB_SLOW_PIECES` pieces of the whole
    test by `CALB_SLOW_STEPS` steps (10 minutes); per characterisation test
    `CALB_TEST_PIECES` pieces. EIS sweeps, the half-cell OCP data and the
    publisher's overview tables are not read. The current is set by the
    test plan and the chamber temperature follows its set point; both are
    covariates only.
    """
    channels = ["voltage", "current", "cell temperature", "chamber temperature"]
    names = ["voltage", "current", "cell_temperature", "chamber_temperature"]
    options = {
        "covariate_only": frozenset(("current", "chamber temperature")),
    }
    folder = public / "calb_nmc_prismatic" / "converted"
    tests = sorted(folder.glob("3_Characterization/Cell_*/Cell_*.csv.parquet"))
    cells = sorted(folder.glob("4_Ageing/*_ageing_data/Cell_*/Cell_*.csv.parquet"))
    for file, most, slow_most in [(f, CALB_TEST_PIECES, 0) for f in tests] + [
        (f, CALB_AGEING_PIECES, CALB_SLOW_PIECES) for f in cells
    ]:
        frame = pd.read_parquet(file, columns=["step", *names])
        steps = frame["step"].to_numpy()
        values = frame[names].to_numpy(dtype=np.float64)
        del frame
        label = f"{file.parent.parent.name}/{file.name.removesuffix('.csv.parquet')}"
        edges = [0, *(np.flatnonzero(np.diff(steps) > 1) + 1).tolist(), len(steps)]
        for start, stop in _spread_over(edges, most):
            yield Stretch(
                "calb_nmc_prismatic",
                f"{label}@{start}",
                channels,
                values[start:stop],
                **options,
            )
        if slow_most:
            slow, slow_edges = _grid_means(steps, values, CALB_SLOW_STEPS)
            for start, stop in _spread_over(slow_edges, slow_most):
                yield Stretch(
                    "calb_nmc_prismatic",
                    f"{label}/ten_minutes@{start}",
                    channels,
                    slow[start:stop],
                    **options,
                )


# lfp_dod_cycling: the cycler logs once a second.
LFP_DOD_PARTS = 12  # export files per cell (of about 37), spread over its life
LFP_DOD_PIECES = 5  # per export file, as logged, spread over it
LFP_DOD_SLOW_SECONDS = 60  # per row of the slow view of an export file
LFP_DOD_SLOW_PIECES = 1  # per export file, on the slow grid


def lfp_dod_cycling(public):
    """LFP cells (Lishen 40 Ah; CATL and EVE 280 Ah) cycled at 0.3 to 2C over 20, 60 and 100 % depth of discharge (Li, 2024).

    Zenodo record 14576042 ("Smart Health Evaluation for Lithium-ion
    Battery with Super-short-segment Charging"): of its 10.5 GB, one cell
    per condition was fetched for eight of the fifteen conditions (Lishen
    0.3C at 20 and 100 %, 1C at 60 %, 2C at 20 and 100 %; CATL 0.5C at 20
    and 100 %; EVE 0.5C at 20 %), each the cell's zip of tester exports
    (about 37 files over its life, read in place). An export logs current,
    voltage, the step's charge counter and the cell temperature (not in
    the EVE exports; a reading of exactly 0 °C, an unconnected sensor, is
    left out) once a second (the wall clock orders the rows; a silence of more than a minute
    ends a stretch). Per cell `LFP_DOD_PARTS` exports spread over its
    life; per export `LFP_DOD_PIECES` pieces as logged and
    `LFP_DOD_SLOW_PIECES` piece by `LFP_DOD_SLOW_SECONDS` s (means). Energy,
    power, specific capacities, dQ/dV and contact resistance (computed by
    the tester) are left out. The current is set by the test and is a
    covariate only.
    """
    options = {"covariate_only": frozenset(("current",))}
    for archive_file in sorted((public / "lfp_dod_cycling").rglob("*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            parts = sorted(
                (n for n in archive.namelist() if n.lower().endswith(".csv")),
                key=lambda n: int(re.findall(r"\d+", n)[-1]),
            )
            for name in _spread(parts, LFP_DOD_PARTS):
                with archive.open(name) as stream:
                    header = stream.readline().decode("gbk", errors="replace")
                    header = [h.strip() for h in header.strip().split(",")]
                    wanted = {
                        "绝对时间": "time",
                        "电流(A)": "current",
                        "电压(V)": "voltage",
                        "容量(Ah)": "charge",
                    }
                    wanted.update(
                        {
                            h: "temperature"
                            for h in header
                            if h.lower().startswith("temp") or "温度" in h
                        }
                    )
                    if not all(h in header for h in wanted):
                        continue
                    frame = pd.read_csv(
                        stream,
                        header=None,
                        names=header,
                        usecols=list(wanted),
                        encoding="gbk",
                        encoding_errors="replace",
                    )
                frame = frame.rename(columns=wanted)
                frame = frame.loc[:, ~frame.columns.duplicated()]
                # The EVE exports have no temperature column.
                channels = [
                    c
                    for c in ("current", "voltage", "charge", "temperature")
                    if c in frame
                ]
                frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
                frame = frame.dropna(subset=["time"]).sort_values("time", kind="stable")
                clock = (
                    (frame["time"] - frame["time"].iloc[0])
                    .dt.total_seconds()
                    .to_numpy()
                )
                values = _numeric(frame[channels]).to_numpy(dtype=np.float64, copy=True)
                del frame
                if "temperature" in channels:
                    # A sensor that is not connected reads exactly 0 °C.
                    column = values[:, channels.index("temperature")]
                    column[column == 0] = np.nan
                label = f"{archive_file.parent.name}/{archive_file.stem}/{Path(name).stem.split('-')[-1]}"
                edges = [
                    0,
                    *(np.flatnonzero(np.diff(clock) > 60) + 1).tolist(),
                    len(clock),
                ]
                for start, stop in _spread_over(edges, LFP_DOD_PIECES):
                    yield Stretch(
                        "lfp_dod_cycling",
                        f"{label}@{start}",
                        channels,
                        values[start:stop],
                        **options,
                    )
                slow, slow_edges = _grid_means(clock, values, LFP_DOD_SLOW_SECONDS)
                for start, stop in _spread_over(slow_edges, LFP_DOD_SLOW_PIECES):
                    yield Stretch(
                        "lfp_dod_cycling",
                        f"{label}/minute@{start}",
                        channels,
                        slow[start:stop],
                        **options,
                    )


# nmc_cylindrical_9: the cycler logs once a second.
NMC9_CYCLES = 20  # per cell, spread over its life
NMC9_PIECES = 3  # per cycle (charge, rest, discharge), spread over it


def nmc_cylindrical_9(public):
    """Nine NMC|graphite cylindrical cells aged with fast CCCV or multi-step charging and WLTC or WLTC+CC discharges at 0 to 35 °C (Guo, 2025).

    Zenodo record 16538328: of "Raw data.zip" only the measured data were
    fetched (single members by range requests): per cell the publisher's
    MATLAB file of the ageing cycles (`mat/data.mat`, the cycler logs of
    the `Aging/Cycling` workbooks gathered per cycle) and the reference-test
    workbooks. The folder of data generated by the digital-twin model is
    left out entirely. A cycle holds the charge, the rest after it and the
    discharge, each with current, voltage, charge counter and temperature
    once a second; they are joined in that order (current and charge turned
    from mA and mAh into A and Ah). `NMC9_CYCLES` cycles per cell spread
    over its life, `NMC9_PIECES` pieces of each, spread over it. The
    reference-test workbooks (.xls) are not read. The current is set by the
    protocol and is a covariate only.
    """
    import h5py

    channels = ["voltage", "current", "charge", "temperature"]
    for file in sorted((public / "nmc_cylindrical_9").glob("Raw data/*/mat/data.mat")):
        with h5py.File(file, "r") as data:
            for cell in data:
                if cell.startswith("#"):
                    continue
                cycles = sorted(k for k in data[cell] if k.startswith("cycle"))
                for cycle in _spread(cycles, NMC9_CYCLES):
                    parts = []
                    for step in ("CCCV_Chg", "OCV", "DChg"):
                        group = data[cell][cycle].get(step)
                        if group is None or not all(k in group for k in "VIQT"):
                            continue
                        parts.append(
                            np.column_stack(
                                [
                                    np.asarray(group[k], dtype=np.float64).ravel()
                                    for k in "VIQT"
                                ]
                            )
                        )
                    if not parts:
                        continue
                    values = np.concatenate(parts)
                    values[:, 1:3] /= 1000.0  # mA and mAh to A and Ah
                    yield from spread_pieces(
                        "nmc_cylindrical_9",
                        f"{file.parent.parent.name}/{cycle}",
                        channels,
                        values,
                        NMC9_PIECES,
                        covariate_only=frozenset(("current",)),
                    )


# sunwoda_cells: the cycle tables are logged every 10 s.
SUNWODA_PIECES = 50  # per cell, as logged, spread over its life


def sunwoda_cells(public):
    """Prototype lithium-ion cells of new material designs cycled 1,300 times with a nine-step fast charge at 25 and 35 °C (TBSI and Sunwoda, 2024).

    Zenodo record 10715209, the raw archive (15 cells). The publisher's
    MATLAB files hold per cycle a table per step (nine charge steps, the
    rest after charging, the discharge, the rest after discharging); they
    were converted once to parquet in `converted/`, the steps of each
    cycle in that order: current, voltage and the step's charge counter,
    every 10 s. Two views per cell: `SUNWODA_PIECES` pieces as logged,
    spread over its life, and the discharge capacity cycle by cycle. The
    processed feature files of the record are not read. The current is set
    by the protocol and is a covariate only.
    """
    channels = ["current", "voltage", "charge"]
    for file in sorted((public / "sunwoda_cells" / "converted").glob("*.parquet")):
        frame = _numeric(pd.read_parquet(file))
        yield from spread_pieces(
            "sunwoda_cells",
            file.stem,
            channels,
            frame[channels].to_numpy(dtype=np.float64),
            SUNWODA_PIECES,
            covariate_only=frozenset(("current",)),
        )
        discharge = frame["current"] < 0
        fade = (
            frame[discharge]
            .groupby("cycle")["charge"]
            .apply(lambda q: q.abs().max())
            .to_numpy(dtype=np.float64)
        )
        yield Stretch(
            "sunwoda_cells",
            f"{file.stem}/by_cycle",
            ["discharge capacity"],
            fade.reshape(-1, 1),
        )


# wmg_calendar_lgm50: the reference tests are logged about once a second.
WMG_SECONDS = 10  # per row of a reference test (logged about once a second)
WMG_PIECES = 3  # per reference test, spread over it


def wmg_calendar_lgm50(public):
    """LG M50 21700 cells stored for two years at 0, 25 and 45 °C and 13 states of charge, with reference tests every few months (WMG, University of Warwick, 2024).

    Zenodo record 14577286: of its 9.6 GB, the reference-test files of one
    cell per storage condition (39 conditions), seven tests spread over the
    storage time, were fetched by single-member range requests (0.6 GB).
    The cell is the lowest-numbered one of the condition; where that cell
    has a single test (six conditions) the cell with the most tests was
    fetched as well. A test holds voltage, current, the
    charge counter and the cell temperature, about once a second (capacity
    checks and pulses), put on a grid of `WMG_SECONDS` s (means; a missing
    step ends a stretch). `WMG_PIECES` pieces per test, spread over it. The
    publisher's analysed summary files are not read. The current is set by
    the test and is a covariate only.
    """
    import scipy.io

    names = {
        "Voltage": "voltage",
        "Current": "current",
        "AhAccu": "charge",
        "LogTemp001": "temperature",
    }
    for file in sorted((public / "wmg_calendar_lgm50").rglob("*.mat")):
        if "Analysed" in file.parts[-2]:
            continue
        data = scipy.io.loadmat(file, squeeze_me=True).get("data")
        if data is None or data.dtype.names is None:
            continue
        present = [n for n in names if n in data.dtype.names]
        clock = np.asarray(data["ProgTime"].item(), dtype=np.float64).ravel()
        values = np.column_stack(
            [np.asarray(data[n].item(), dtype=np.float64).ravel() for n in present]
        )
        del data
        if len(clock) < 2 or np.any(np.diff(clock) < 0):
            continue
        grid, edges = _grid_means(clock, values, WMG_SECONDS)
        label = "/".join(file.relative_to(public / "wmg_calendar_lgm50").parts[1:])
        for start, stop in _spread_over(edges, WMG_PIECES):
            yield Stretch(
                "wmg_calendar_lgm50",
                f"{label.removesuffix('.mat')}@{start}",
                [names[n] for n in present],
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


READERS = {
    "lfp_dod_cycling": lfp_dod_cycling,
    "calb_nmc_prismatic": calb_nmc_prismatic,
    "nmc_cylindrical_9": nmc_cylindrical_9,
    "retired_lfp_pulses": retired_lfp_pulses,
    "wmg_calendar_lgm50": wmg_calendar_lgm50,
    "sunwoda_cells": sunwoda_cells,
    "lijing_pulses": lijing_pulses,
    "morrow_lfp_prismatic": morrow_lfp_prismatic,
    "lg_m50t_rpt": lg_m50t_rpt,
    "lg_m50t_drive_cycles": lg_m50t_drive_cycles,
    "parallel_packs_thermal": parallel_packs_thermal,
}
