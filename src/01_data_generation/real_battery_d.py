"""Battery readers, group d (collection real_add_v4_batteries; see real_battery_sources.py)."""

import io
import zipfile

import numpy as np
import pandas as pd
from real_data_tables import (
    Stretch,
    _grid_means,
    _held_grid,
    _numeric,
    _runs,
    _spread_over,
    spread_pieces,
)

COOLING_SECONDS = 30  # one row per 30 s
COOLING_HOLD = 300  # a silence of up to 5 min holds the last reading
COOLING_PIECES = 100  # per cell, spread over its life
P45B_PIECES = 4  # per measurement (the longest has two)
PACK18S_SECONDS = 1  # one row per second
PACK18S_LOW_VOLTS = 40.0  # a pack voltage below this: the contactor is open
KELVIN = 273.15
PARALLEL_SECONDS = 30  # one row per 30 s: a whole test in one or two pieces
PARALLEL_HOLD = 600  # the cell tests log rests every 10 min at most
STANFORD_SECONDS = 5  # module tests: one row per 5 s
STANFORD_PIECES = 4  # per module test (of about 5), spread over it
STANFORD_CELL_SECONDS = 1  # single-cell pulse tests: one row per second
STANFORD_CELL_PIECES = 2  # per cell
MJ1_SECONDS = 10  # one row per 10 s
MJ1_PIECES = 6  # per workbook (ten ageing cycles, or a characterisation test)
PULSE_SECONDS = 1  # pulse trains (20 readings a second): one row per second
PULSE_PIECES = 2  # per pulse-train file, spread over it
KNEE_GAP = 60  # seconds without a row (rests are not logged) end a stretch
KNEE_CYCLE_PIECES = 2  # per first-life file (a block of 50 to 100 cycles)
KNEE_SECOND_LIFE_PIECES = 2  # per cell, cycling from 80 % to 60 % health
KNEE_SLOW_PIECES = 1  # per cell, the C/30 check at the end of the first life
FASTCAR_SECONDS = 10  # one row per 10 s (logged every second)
FASTCAR_AGEING_PIECES = 3  # per ageing file (50 cycles)
FASTCAR_TEST_PIECES = 1  # per characterisation block and initial test
MINING_SECONDS = {
    "hppc": 2,
    "static_ocv": 10,
    "soc_adjustment": 10,
}  # row step per test
MINING_PIECES = {"hppc": 3, "static_ocv": 3, "soc_adjustment": 1}  # per test file
SODIUM_SECONDS = 10  # one row per 10 s (logged every 0.01 to 1 s)
SODIUM_PULSE_SECONDS = 1  # pulse tests: one row per second
SODIUM_PIECES = 16  # per test file, spread over it
SODIUM_CHUNK = 1_000_000  # rows read at a time


def cooling_ageing_cells(public):
    """Five 13 Ah pouch cells cycled at about 2C under two cooling methods, "pouch" and "tab" (NTNU, 2021).

    The publisher's Arbin logs are MATLAB table objects, which scipy cannot
    read; they were converted once (mat-io) into `converted/*.parquet`. A
    cell's file holds its whole ageing test (some 800 cycles over 50-80
    days), logged every 10 to 90 s: voltage, current, charge and discharge
    capacity and one or two cell temperatures, put on a grid of
    `COOLING_SECONDS` s (means; a silence of up to `COOLING_HOLD` s holds
    the reading before, a longer one ends a stretch). `COOLING_PIECES`
    pieces per cell, spread over its life. Left out: the tester's energy,
    power and derivative columns (computed from voltage and current) and the
    step and cycle counters. The current is set by the test plan and is a
    covariate only.
    """
    for file in sorted(
        (public / "cooling_ageing_cells" / "converted").glob("*.parquet")
    ):
        frame = pd.read_parquet(file)
        temperatures = sorted(
            c for c in frame.columns if c.startswith("Aux_Temperature")
        )
        columns = [
            "VoltageV",
            "CurrentA",
            "Charge_CapacityAh",
            "Discharge_CapacityAh",
            *temperatures,
        ]
        channels = ["voltage", "current", "charge capacity", "discharge capacity"] + [
            f"temperature {i}" for i in range(1, len(temperatures) + 1)
        ]
        grid, edges = _held_grid(
            frame["Date_Time_seconds"].to_numpy(),
            frame[columns].to_numpy(dtype=np.float64),
            COOLING_SECONDS,
            COOLING_HOLD,
        )
        del frame
        for start, stop in _spread_over(edges, COOLING_PIECES):
            yield Stretch(
                "cooling_ageing_cells",
                f"{file.stem}@{start}",
                channels,
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


def molicel_p45b_module(public):
    """A module of four Molicel INR21700-P45B cells in parallel on a liquid-cooled plate (Slovak University of Technology, FreeTwinEV, 2026).

    Fourteen measurements (the CSV files in the publisher's zip, read from
    it; the identical xlsx copies are not read), each a charge and constant
    current discharges at 20 to 120 A with a coolant flow, logged about
    every 5 s for 1 to 4 hours: module current and voltage, coolant flow,
    ambient, coolant inlet and outlet temperatures, ten cooling-plate
    temperatures and three temperatures on each cell (kelvin turned into
    degrees Celsius). As recorded, `P45B_PIECES` pieces per measurement at
    most. The tester's state of charge (counted from the current) is left
    out. The current is set by the test plan and is a covariate only.
    """
    archive_file = (
        public / "molicel_p45b_module" / "1s4p Battery Module Measurement.zip"
    )
    with zipfile.ZipFile(archive_file) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
            frame = pd.read_csv(io.BytesIO(archive.read(name)), skiprows=[1])
            temperatures = [c for c in frame.columns if c.startswith("temp_")]
            values = np.column_stack(
                [
                    frame[["current", "voltage", "liquid_flow"]].to_numpy(
                        dtype=np.float64
                    ),
                    frame[temperatures].to_numpy(dtype=np.float64) - KELVIN,
                ]
            )
            channels = ["current", "voltage", "coolant flow"] + [
                "temperature " + c.removeprefix("temp_").replace("_", " ")
                for c in temperatures
            ]
            yield from spread_pieces(
                "molicel_p45b_module",
                name.rsplit("/", 1)[-1].removesuffix(".csv"),
                channels,
                values,
                P45B_PIECES,
                covariate_only=frozenset(("current",)),
            )


def lfp_storage_pack_18s(public):
    """A stationary storage pack of 18 prismatic 280 Ah LFP cells in series, with two cooling set-ups (University of Bath, TEMPEST, 2026).

    Four tests (one CSV each in the publisher's zip, read from it): a CCCV
    cycle at 0.8C and a grid-buffer drive cycle for an EV fast-charging
    station, each with side cooling only and with side and top cooling,
    2 to 3 hours. Pack current and voltage were logged ten times a second,
    the coolant inlet and outlet temperatures and 30 temperatures on the
    cells, terminals and cooling plates five times a second (the time
    columns count milliseconds, although named in seconds: a 0.8C discharge
    is 43,500 rows). Both are put on one grid of `PACK18S_SECONDS` s
    (means). Readings while the pack voltage is below `PACK18S_LOW_VOLTS` V
    (the contactor open, at the start or end of a test) are left out and end
    a stretch. The current is set by the test and is a covariate only.
    """
    archive_file = public / "lfp_storage_pack_18s" / "Battery_pack_data.zip"
    with zipfile.ZipFile(archive_file) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
            frame = pd.read_csv(io.BytesIO(archive.read(name)))
            temperatures = list(frame.columns[4:])
            electric = frame[["Time_electric_s", "Current_A", "Voltage_V"]].dropna()
            electric = electric[electric["Voltage_V"] >= PACK18S_LOW_VOLTS]
            thermal = frame[["Time_temperature_s", *temperatures]].dropna(
                subset=["Time_temperature_s"]
            )
            step = PACK18S_SECONDS * 1000.0
            grid = pd.concat(
                [
                    electric.groupby(
                        (electric["Time_electric_s"] // step).astype(np.int64)
                    )[["Current_A", "Voltage_V"]].mean(),
                    thermal.groupby(
                        (thermal["Time_temperature_s"] // step).astype(np.int64)
                    )[temperatures].mean(),
                ],
                axis=1,
            ).sort_index()
            grid = grid.reindex(np.arange(grid.index.min(), grid.index.max() + 1))
            values = grid.to_numpy(dtype=np.float64)
            channels = ["current", "voltage"] + [
                c.removesuffix("_temperature_C").replace("_", " ").lower()
                + " temperature"
                for c in temperatures
            ]
            channels = [
                c.replace("inlet ", "coolant inlet ").replace(
                    "outlet ", "coolant outlet "
                )
                for c in channels
            ]
            for start, stop in _runs(np.isnan(values[:, :2]).any(axis=1)):
                yield from spread_pieces(
                    "lfp_storage_pack_18s",
                    f"{name.rsplit('/', 1)[-1].removesuffix('.csv')}@{start}",
                    channels,
                    values[start:stop],
                    len(values),
                    covariate_only=frozenset(("current",)),
                )


def parallel_module_soh(public):
    """Seventy-eight modules of three parallel cells of different health, and their cells (Zhou, Stephens and Sun, 2026).

    Per module (folder `Module_NN_and_its_Cells/Raw`): the module test at
    25 degC (charges and discharges at 0.5C and 0.25C, about 20 hours) and
    the 1C test of each of its three cells before assembly (about 13
    hours), as the tester logged them (every 1 to 60 s): current, voltage,
    charged and discharged capacity. Put on a grid of `PARALLEL_SECONDS` s
    (means; a silence of up to `PARALLEL_HOLD` s holds the reading before,
    a longer one ends a stretch); every piece is kept. The cycle index and
    the publisher's summaries are not read. The current is set by the test
    plan and is a covariate only.
    """
    columns = [
        "Current_A",
        "Voltage_V",
        "Charged_Capacity_Ah",
        "Discharged_Capacity_Ah",
    ]
    channels = ["current", "voltage", "charged capacity", "discharged capacity"]
    folder = public / "parallel_module_soh" / "Dataset" / "Characterization"
    for file in sorted(folder.glob("Module_*_and_its_Cells/Raw/*.csv")):
        frame = pd.read_csv(file, usecols=["Time_s", *columns])
        grid, edges = _held_grid(
            frame["Time_s"].to_numpy(dtype=np.float64),
            frame[columns].to_numpy(dtype=np.float64),
            PARALLEL_SECONDS,
            PARALLEL_HOLD,
        )
        module = file.parent.parent.name.removesuffix("_and_its_Cells")
        for start, stop in _spread_over(edges, len(grid)):
            yield Stretch(
                "parallel_module_soh",
                f"{module}/{file.stem}@{start}",
                channels,
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


def stanford_parallel_modules(public):
    """Modules of four 21700 cells in parallel (NCA, NMC or mixed; new or aged), 54 test conditions (Stanford, Warwick, Pavia, 2024).

    Module tests (CCCV charge, CC discharge at 10, 25 or 40 degC and two
    interconnection resistances): the publisher's processed files, whose
    cell currents are the Hall sensors with their calibration applied. They
    are MATLAB table objects, converted once (mat-io) into
    `converted/*.parquet`. Logged every second for about 12 hours: module
    voltage and current, the current and temperature of each of the four
    cells and the ambient temperature, put on a grid of `STANFORD_SECONDS`
    s (means); `STANFORD_PIECES` pieces per test, spread over it. Second
    view: the HPPC and multisine test of each single cell (current, voltage,
    temperature, at about 1 s and 10 Hz during pulses), on a grid of
    `STANFORD_CELL_SECONDS` s, `STANFORD_CELL_PIECES` pieces per cell. The
    raw Arbin workbooks (the uncalibrated Hall sensor voltages) are not
    read. The module current and a cell test's current are set by the test
    plan and are covariates only.
    """
    from scipy.io import loadmat

    folder = public / "stanford_parallel_modules"
    module = ["VoltageV", "CurrentA"]
    for file in sorted((folder / "converted").glob("*.parquet")):
        frame = pd.read_parquet(file)
        cells = sorted(
            c
            for c in frame.columns
            if c.startswith(("CurrentA_Cell", "TemperatureC_Cell"))
        )
        columns = [*module, *cells, "Ambient_TemperatureC"]
        channels = (
            ["module voltage", "module current"]
            + [
                c.replace("CurrentA_Cell_", "current cell ").replace(
                    "TemperatureC_Cell_", "temperature cell "
                )
                for c in cells
            ]
            + ["ambient temperature"]
        )
        grid, edges = _grid_means(
            frame["Test_Times"].to_numpy(dtype=np.float64),
            frame[columns].to_numpy(dtype=np.float64),
            STANFORD_SECONDS,
        )
        del frame
        for start, stop in _spread_over(edges, STANFORD_PIECES):
            yield Stretch(
                "stanford_parallel_modules",
                f"{file.stem}@{start}",
                channels,
                grid[start:stop],
                covariate_only=frozenset(("module current",)),
            )
    campaign = folder / "Parallel-connected module experimental campaign"
    for file in sorted(
        (campaign / "1_Single_cell_characterisation").glob("*/HPPC_MS/*.mat")
    ):
        content = loadmat(file)
        values = np.column_stack(
            [
                content[k].ravel().astype(np.float64)
                for k in ("CurrentData", "VoltageData", "TempData")
            ]
        )
        grid, edges = _grid_means(
            content["TimeData"].ravel(), values, STANFORD_CELL_SECONDS
        )
        for start, stop in _spread_over(edges, STANFORD_CELL_PIECES):
            yield Stretch(
                "stanford_parallel_modules",
                f"{file.parent.parent.name}/{file.stem}@{start}",
                ["current", "voltage", "temperature"],
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


def mj1_two_stage_fast_charge(public):
    """Eight LG INR18650 MJ1 cells aged by a two-stage fast charge, 2C to 4.1 V then 1C to 4.2 V (KAIST, 2026).

    Per cell the Neware workbooks of its initial characterisation, ageing
    blocks of ten cycles (60 or 80 cycles in all) and final C/20 open
    circuit voltage test, logged every second; their sheets `record` and
    `auxTemp` (matched by data point) were converted once into
    `converted/*.parquet`: current, voltage, step capacity and cell surface
    temperature. Put on a grid of `MJ1_SECONDS` s (means); `MJ1_PIECES`
    pieces per workbook, spread over it. Energy and power (computed from
    voltage and current) and the step labels are left out; the rests
    between workbooks were not recorded. The current is set by the test
    plan and is a covariate only.
    """
    columns = ["current", "voltage", "capacity", "temperature"]
    for file in sorted(
        (public / "mj1_two_stage_fast_charge" / "converted").glob("*.parquet")
    ):
        frame = pd.read_parquet(file)
        grid, edges = _grid_means(
            frame["seconds"].to_numpy(dtype=np.float64),
            frame[columns].to_numpy(dtype=np.float64),
            MJ1_SECONDS,
        )
        del frame
        for start, stop in _spread_over(edges, MJ1_PIECES):
            yield Stretch(
                "mj1_two_stage_fast_charge",
                f"{file.stem}@{start}",
                columns,
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


def lfp_series_pack_pulses(public):
    """Two LFP 26650 cells (2.3 Ah) in series without balancing, pulse trains at 0 to 50 degC (University of Reggio Calabria, 2026).

    The publisher's zip per chamber temperature (0, 12, 25, 38, 50 degC;
    read from it): trains of 2C discharge and 0.5C charge pulses of 10 % of
    the capacity, each followed by 30 min of rest, logged 20 times a second,
    repeated over 7 to 10 weeks with reference charges and discharges at
    25 degC and the constant voltage end of each charge (logged every 2 s).
    Channels: pack voltage, the voltage of each cell, current, the charge
    counted by the power analyser and the surface temperature of cell 2.
    Pulse trains are put on a grid of `PULSE_SECONDS` s (means),
    `PULSE_PIECES` pieces per file, spread over it; the slow files are kept
    as recorded, every piece. Power and energy (computed from voltage and
    current) are left out. The current is set by the test and is a
    covariate only.
    """
    columns = [
        "Battery voltage [V]",
        "Cell 1 voltage [V]",
        "Cell 2 voltage [V]",
        "Current [A]",
        "Charge [Ah]",
    ]
    channels = [
        "pack voltage",
        "cell 1 voltage",
        "cell 2 voltage",
        "current",
        "charge",
        "temperature",
    ]
    for archive_file in sorted(
        (public / "lfp_series_pack_pulses").glob("temperature_*C.zip")
    ):
        with zipfile.ZipFile(archive_file) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
                with archive.open(name) as stream:
                    frame = pd.read_csv(stream)
                temperature = next(
                    c for c in frame.columns if c.startswith("Cell temperature")
                )
                values = frame[[*columns, temperature]].to_numpy(dtype=np.float64)
                clock = frame["Time [s]"].to_numpy(dtype=np.float64)
                del frame
                label = name.removesuffix(".csv")
                options = {"covariate_only": frozenset(("current",))}
                if (
                    "/piecewise_cc/charge/" in name
                    or "/piecewise_cc/discharge/" in name
                ):
                    grid, edges = _grid_means(clock, values, PULSE_SECONDS)
                    for start, stop in _spread_over(edges, PULSE_PIECES):
                        yield Stretch(
                            "lfp_series_pack_pulses",
                            f"{label}@{start}",
                            channels,
                            grid[start:stop],
                            **options,
                        )
                else:
                    yield from spread_pieces(
                        "lfp_series_pack_pulses",
                        label,
                        channels,
                        values,
                        len(values),
                        **options,
                    )


def _pne_seconds(text):
    """Seconds of PNE clock strings like '5d 19:27:49.94' or '06:30:07.05'."""
    text = text.astype(str).str.strip()
    parts = text.str.extract(r"^(?:(\d+)d\s*)?(\d+):(\d+):([\d.]+)$").astype(np.float64)
    return (
        parts[0].fillna(0.0) * 86400.0 + parts[1] * 3600.0 + parts[2] * 60.0 + parts[3]
    ).to_numpy()


def samsung_30q_knee(public):
    """Sixty Samsung INR18650-30Q cells (NCA|graphite-Si) aged to 80 % under nine conditions, then to 60 % (Seoul National University, 2025).

    The publisher's zip, read member by member: the PNE cycler logs (every
    10 s, rests every 5 min; a clock that steps back or a pause of more
    than `KNEE_GAP` s ends a stretch) of voltage, current and step capacity. Per cell:
    `KNEE_CYCLE_PIECES` pieces per file of its first life (cycling at 10 to
    60 degC, 0.5C to 3C charge, three voltage windows; a file is a block of
    cycles), `KNEE_SECOND_LIFE_PIECES` pieces of its second life (0.5C at
    25 degC to 60 % health) and `KNEE_SLOW_PIECES` of its C/30 check at the
    end of the first life, spread over each. The reference performance tests
    in between, the energy, power and impedance columns and the processed
    features are not read. The current is set by the test plan and is a
    covariate only.
    """
    channels = ["voltage", "current", "capacity"]
    columns = ["TotTime(H:M:S)", "Voltage(V)", "Current(A)", "Capacity(Ah)"]
    archive_file = public / "samsung_30q_knee" / "Battery raw data.zip"
    with zipfile.ZipFile(archive_file) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".csv"))
        chosen = [
            *((n, KNEE_CYCLE_PIECES) for n in names if n.startswith("Cycle Data/")),
            *(
                (n, KNEE_SECOND_LIFE_PIECES)
                for n in names
                if n.startswith("After SOH80 Data/")
            ),
            *((n, KNEE_SLOW_PIECES) for n in names if n.startswith("0.033C RPT Data/")),
        ]
        for name, most in chosen:
            with archive.open(name) as stream:
                frame = pd.read_csv(stream, usecols=columns, encoding="latin-1")
            clock = _pne_seconds(frame["TotTime(H:M:S)"])
            values = _numeric(frame[columns[1:]]).to_numpy(dtype=np.float64)
            del frame
            step = np.diff(clock)
            breaks = np.flatnonzero(~((step >= 0) & (step <= KNEE_GAP))) + 1
            edges = [0, *breaks.tolist(), len(values)]
            for start, stop in _spread_over(edges, most):
                yield Stretch(
                    "samsung_30q_knee",
                    f"{name.removesuffix('.csv')}@{start}",
                    channels,
                    values[start:stop],
                    covariate_only=frozenset(("current",)),
                )


def samsung_20r_fast_charge(public):
    """Twelve Samsung INR18650-20R cells (NMC532) aged for up to 500 cycles in the 20-80 % window under four fast-charge protocols at 20 degC (University of Pisa, FASTCAR, 2026).

    The cycler logs (CSV, one per test, logged every second): voltage,
    current (logged without a sign; discharge steps are made negative),
    step capacity, cell surface temperature and the ambient
    temperature next to it, put on a grid of `FASTCAR_SECONDS` s (means; a
    second without a row ends a stretch). Per cell: `FASTCAR_AGEING_PIECES`
    pieces per ageing file (50 cycles each), and `FASTCAR_TEST_PIECES` per
    characterisation block (every 50 cycles) and of the initial state test,
    spread over each. Left out: the short link charges between blocks, the
    impedance spectra after ageing, power, energy and the step and cycle
    labels. The current is set by the protocol and is a covariate only.
    """
    folder = (
        public
        / "samsung_20r_fast_charge"
        / "FASTCAR_18650_fast_charge_ageing_dataset"
        / "01_raw_data"
    )
    chosen = [
        *(
            (f, FASTCAR_AGEING_PIECES)
            for f in sorted(folder.glob("*/cell_*/AGEING/*.csv"))
        ),
        *(
            (f, FASTCAR_TEST_PIECES)
            for f in sorted(folder.glob("*/cell_*/CHARACTERISATION_BLOCK/*.csv"))
        ),
        *(
            (f, FASTCAR_TEST_PIECES)
            for f in sorted(folder.glob("*/cell_*/INITIAL_STATE_BLOCK/*.csv"))
        ),
    ]
    channels = ["voltage", "current", "capacity", "temperature", "ambient temperature"]
    for file, most in chosen:
        with file.open(encoding="utf-8-sig", errors="replace") as stream:
            skip = next(
                i for i, line in enumerate(stream) if line.startswith("Power(W)")
            )
        header = list(
            pd.read_csv(file, skiprows=skip, nrows=0, encoding="utf-8-sig").columns
        )
        temperatures = [c for c in header if c.startswith("T") and c[1:].isdigit()]
        ambient = [c for c in header if c.startswith("Tamb")]
        if len(temperatures) != 1 or len(ambient) != 1:
            continue
        columns = [
            "Voltage(V)",
            "Current(A)",
            "Capacity(Ah)",
            temperatures[0],
            ambient[0],
        ]
        frame = pd.read_csv(
            file,
            skiprows=skip,
            usecols=["Test Time", "Step Mode", *columns],
            encoding="utf-8-sig",
        )
        clock = (
            pd.to_datetime(frame["Test Time"]) - pd.Timestamp("1970-01-01")
        ).dt.total_seconds()
        values = _numeric(frame[columns]).to_numpy(dtype=np.float64, copy=True)
        # The log gives the current without a sign; a discharge step is negative.
        values[:, 1] *= np.where(
            frame["Step Mode"].astype(str).str.contains("Discharge"), -1.0, 1.0
        )
        grid, edges = _grid_means(clock.to_numpy(), values, FASTCAR_SECONDS)
        del frame
        for start, stop in _spread_over(edges, most):
            yield Stretch(
                "samsung_20r_fast_charge",
                f"{file.parent.parent.name}/{file.stem}@{start}",
                channels,
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


def mining_lfp_calendar(public):
    """Seven 228 Ah prismatic LFP mining cells stored at 25 to 60 degC and 30 to 100 % charge, with tests every 7 days (2026).

    The publisher's zips (V2 of the six cells B1-B6, and the seventh cell
    stored at 60 degC; the first upload is the same data under older folder
    names and was not fetched): the record sheet of every NEBULA workbook of
    the check-ups at 25 degC, logged every second, converted once into
    `converted/*.parquet`: voltage, current, three temperatures on the cell
    and step capacity. Per check-up: the HPPC test (30 s pulses up to 3C)
    on a grid of 2 s, the stepwise static discharge for the open circuit
    voltage and the adjustment of the state of charge on a grid of 10 s
    (`MINING_SECONDS`, means); `MINING_PIECES` pieces per test file, spread
    over it. Impedance spectra, thickness and mass, and the publisher's
    extracts are not read. The current is set by the test plan and is a
    covariate only.
    """
    channels = [
        "voltage",
        "current",
        "temperature 1",
        "temperature 2",
        "temperature 3",
        "capacity",
    ]
    for file in sorted(
        (public / "mining_lfp_calendar" / "converted").glob("*.parquet")
    ):
        test = file.stem.split("__")[2]
        if test not in MINING_SECONDS:
            continue
        frame = pd.read_parquet(file).dropna(subset=["seconds"])
        grid, edges = _grid_means(
            frame["seconds"].to_numpy(dtype=np.float64),
            frame[channels].to_numpy(dtype=np.float64),
            MINING_SECONDS[test],
        )
        del frame
        for start, stop in _spread_over(edges, MINING_PIECES[test]):
            yield Stretch(
                "mining_lfp_calendar",
                f"{file.stem}@{start}",
                channels,
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


def _basytec_grid(stream, seconds):
    """(grid, edges) of a Basytec CSV export read a part at a time: means over steps of `seconds`."""
    columns = ["Spannung", "Strom", "AhStep", "Temperature"]
    other_names = {
        "T_Bat_1": "Temperature",
        "Temperatur": "Temperature",
    }  # in some exports
    wanted = {"Zeit", *columns, *other_names}
    sums = []
    for part in pd.read_csv(
        stream,
        skiprows=[1],
        usecols=lambda c: c in wanted,
        chunksize=SODIUM_CHUNK,
        low_memory=False,
    ):
        part = part.rename(columns=other_names)
        clock = (
            pd.to_datetime(part["Zeit"], errors="coerce") - pd.Timestamp("1970-01-01")
        ).dt.total_seconds()
        part = part[clock.notna().to_numpy()]
        clock = clock.dropna()
        values = _numeric(part[columns])
        # A few readings during pauses give a negative voltage: not a reading.
        values.loc[values["Spannung"] < 0, "Spannung"] = np.nan
        step = (clock // seconds).astype(np.int64).to_numpy()
        grouped = values.groupby(step)
        sums.append(
            pd.concat([grouped.sum(), grouped.count().add_suffix(" n")], axis=1)
        )
    if not sums:
        return np.empty((0, len(columns))), [0, 0]
    total = pd.concat(sums).groupby(level=0).sum().sort_index()
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = total[columns].to_numpy() / total[[f"{c} n" for c in columns]].to_numpy()
    breaks = np.flatnonzero(np.diff(total.index.to_numpy()) > 1) + 1
    return grid, [0, *breaks.tolist(), len(grid)]


def sodium_ion_low_temp(public):
    """Six commercial sodium-ion cells (layered oxide | hard carbon, 1.2 to 210 Ah) at low temperature (RWTH Aachen, 2026).

    The publisher's Basytec exports (CSV; the discharge tests read from
    their zip): capacity tests (discharges and charges) from 25 degC down to
    sub-zero temperatures (one cell to -35 and -40 degC; the logs reach -42
    degC), plating tests at 5 and 15 degC and pulse resistance tests,
    logged every 0.01 to 1 s: voltage, current, step charge and cell
    temperature. Put on a grid of `SODIUM_SECONDS` s (pulse tests
    `SODIUM_PULSE_SECONDS` s; means), read `SODIUM_CHUNK` rows at a time;
    `SODIUM_PIECES` pieces per test file, spread over it. The few negative
    voltages logged in pauses are left out. Energy, the tester's set points
    and states are not read. The current is set by the test and is a
    covariate only.
    """
    folder = public / "sodium_ion_low_temp" / "Data"
    channels = ["voltage", "current", "step charge", "temperature"]

    def stretches(label, grid, edges):
        for start, stop in _spread_over(edges, SODIUM_PIECES):
            yield Stretch(
                "sodium_ion_low_temp",
                f"{label}@{start}",
                channels,
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )

    for file in sorted(folder.glob("*/*.csv")):
        seconds = SODIUM_PULSE_SECONDS if "_Puls" in file.name else SODIUM_SECONDS
        grid, edges = _basytec_grid(file, seconds)
        yield from stretches(f"{file.parent.name}/{file.stem}", grid, edges)
    for archive_file in sorted(folder.glob("*/*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
                with archive.open(name) as stream:
                    grid, edges = _basytec_grid(stream, SODIUM_SECONDS)
                yield from stretches(name.removesuffix(".csv"), grid, edges)


READERS = {
    "cooling_ageing_cells": cooling_ageing_cells,
    "molicel_p45b_module": molicel_p45b_module,
    "lfp_storage_pack_18s": lfp_storage_pack_18s,
    "parallel_module_soh": parallel_module_soh,
    "stanford_parallel_modules": stanford_parallel_modules,
    "mj1_two_stage_fast_charge": mj1_two_stage_fast_charge,
    "lfp_series_pack_pulses": lfp_series_pack_pulses,
    "samsung_30q_knee": samsung_30q_knee,
    "samsung_20r_fast_charge": samsung_20r_fast_charge,
    "mining_lfp_calendar": mining_lfp_calendar,
    "sodium_ion_low_temp": sodium_ion_low_temp,
}
