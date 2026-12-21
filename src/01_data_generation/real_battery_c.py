"""Battery readers, group c (collection real_add_v4_batteries; see real_battery_sources.py).

Drive-cycle and pack data: McMaster University (Kollmeyer and colleagues) on
Borealis and Mendeley Data, and other drive-cycle sets on Mendeley Data. All
MATLAB files are read with scipy (MATLAB v5); MATLAB `table` objects, which
scipy leaves opaque, are decoded by `_mcos_table_columns`.
"""

import numpy as np
import pandas as pd
from real_data_tables import (
    Stretch,
    _held_grid,
    _numeric,
    _spread,
    _spread_over,
    pieces,
    spread_pieces,
)

TESLA_FILES = 300  # of the 744 open test files (4 cells x 6 temperatures)
TESLA_PIECES = 2  # per test file, spread over it
TAYCAN_DRIVE_PIECES = 20  # per drive-cycle log (one per temperature, ~12 days)
TAYCAN_CHARACTERIZATION_PIECES = 2  # per characterization file
TAYCAN_MODULE_PIECES = 5  # per module test file (12 files)
TAYCAN_HOLD = 5  # grid steps without a reading that hold the one before
KOLLMEYER_PIECES = 5  # per test file of the Turnigy and Samsung cells
KOLLMEYER_HOLD = 5  # grid steps without a reading that hold the one before
PHEV_GROUPS = 4  # cell groups per piece of a pack log
PHEV_GROUP_CELLS = 6  # cells per group (voltage and temperature)
SECOND_LIFE_EV_PIECES = 45  # per pack (about 55 hours a pack)
SECOND_LIFE_EV_HOLD = 5  # seconds without a reading that hold the one before
CALB_PIECES = 3  # per test file (11 cells x 3 temperatures x 7 tests)
A123_PIECES = 8  # per script (log) of an A123 test file
LIFEYPO4_PIECES = (
    45  # per log (eight ageing logs of ~17 days and the calendar check-up)
)
LIFEYPO4_HOLD = 5  # seconds without a reading that hold the one before
DST_FUDS_PIECES = 20  # per file (ten logs of 2 to 5 hours)
MALAYA_PIECES = 8  # per converted sheet (about 90)
TAYCAN_SURFACES = ("A1", "A2", "A3", "B1", "C1", "D1", "E1", "E2", "E3")


def _kollmeyer_mat(file, fields):
    """(channels, rows, edges) of a Kollmeyer test file (`meas` structure of MATLAB v5).

    The tester logs ten values a second while something happens and every 10
    or 60 seconds in pauses and slow charges. A file is put on the grid (1,
    10 or 60 s, means) that covers 90% of its time at its own pace; a step
    without a reading holds the one before, `KOLLMEYER_HOLD` steps or more
    without one is a pause that ends a stretch. None when the file is not of
    this layout.
    """
    from scipy.io import loadmat

    try:
        content = loadmat(file, squeeze_me=True, struct_as_record=False)
    except (ValueError, NotImplementedError, OSError):
        return None
    meas = content.get("meas")
    if meas is None or not hasattr(meas, "Time"):
        return None
    seconds = np.atleast_1d(np.asarray(meas.Time, dtype=np.float64))
    names, columns = [], []
    for field, name in fields.items():
        if not hasattr(meas, field):
            continue
        column = np.atleast_1d(np.asarray(getattr(meas, field), dtype=np.float64))
        if len(column) == len(seconds):
            names.append(name)
            columns.append(column)
    fine = np.isfinite(seconds)
    if fine.sum() < 2 or len(names) < 2:
        return None
    seconds = seconds[fine]
    step = _grid_step(seconds)
    rows, edges = _held_grid(
        seconds, np.column_stack(columns)[fine], step, KOLLMEYER_HOLD * step
    )
    return names, rows, edges


def mcmaster_tesla_2170(public):
    """Tesla Model 3 2170 cells (NCA, 4.5 Ah) under characterization tests and EV drive cycles (McMaster University, 2021).

    The open part of the SOC-estimation dataset (`1-Open Data_...zip`, read
    in place): four cells, each driven with the power profile of a Model 3
    with another payload and HVAC setting, at six chamber temperatures
    (-20 to 40 °C). Per cell and temperature the characterization tests
    (C/20, C/3, C/2, 1C discharges, HPPC, CC-CV charges) and the drive cycles
    (UDDS, HWFET, LA92, US06, eight random mixes, highway and grade cycles,
    with the CC-CV charges between them), resampled by the authors to one row
    a second. Voltage, current, the Ah counter and the case temperature; the
    SOC column (computed by the authors), power and Wh (products of the
    measured values) are not read; the chamber temperature is set and a
    covariate only. `TESLA_FILES` test files spread over cells,
    temperatures and test order, `TESLA_PIECES` pieces spread over each. The
    blind part of the dataset is not public.
    """
    import io
    import zipfile

    from scipy.io import loadmat

    fields = {
        "Voltage": "voltage",
        "Current": "current",
        "Ah": "charge",
        "Battery_Temp_degC": "cell temperature",
        "Ambient_Temp_degC": "chamber temperature",
    }
    folder = public / "mcmaster_tesla_2170"
    archives = sorted(folder.glob("1-Open Data*.zip"))
    if not archives:
        return
    with zipfile.ZipFile(archives[-1]) as archive:

        def order(name):
            # m80/-10C/Drive Cycles/10_REORDERED1_... : cell, temperature, kind, step
            parts = name.split("/")
            step = parts[-1].split("_", 1)[0]
            return (
                parts[0],
                int(parts[1].removesuffix("C")),
                parts[2],
                int(step) if step.isdigit() else 0,
            )

        names = sorted(
            (n for n in archive.namelist() if n.endswith(".mat") and n.count("/") == 3),
            key=order,
        )
        for name in _spread(names, TESLA_FILES):
            try:
                content = loadmat(
                    io.BytesIO(archive.read(name)),
                    squeeze_me=True,
                    struct_as_record=False,
                )
            except (ValueError, NotImplementedError):
                continue
            meas = content.get("meas")
            if meas is None or any(not hasattr(meas, f) for f in fields):
                continue
            columns = [
                np.atleast_1d(np.asarray(getattr(meas, f), dtype=np.float64))
                for f in fields
            ]
            if any(len(c) != len(columns[0]) for c in columns):
                continue
            cell, temperature, _, test = name.split("/")
            yield from spread_pieces(
                "mcmaster_tesla_2170",
                f"{cell}/{temperature}/{test.split(' ', 1)[0]}",
                list(fields.values()),
                np.column_stack(columns),
                TESLA_PIECES,
                covariate_only=frozenset(("chamber temperature",)),
            )


def _grid_step(seconds):
    """The grid (1, 10 or 60 s) on which at least 90% of a log's time is covered by its own pace."""
    gaps = np.diff(seconds)
    gaps = gaps[gaps > 0]
    for step in (1, 10, 60):
        if gaps[gaps <= step * 1.05].sum() >= 0.9 * gaps.sum():
            return step
    return 60


def _mcos_table_columns(raw):
    """{name: column} of a MATLAB v5 file whose variable is a struct of MATLAB `table` objects.

    scipy reads such objects only as opaque references; their contents sit in
    the file's hidden subsystem (`__function_workspace__`), itself a small
    MAT stream. Read with scipy's own MAT reader, each one-column table
    appears there as [column, 2, rows, row names, 1, {name}, properties].
    """
    import io

    from scipy.io import loadmat
    from scipy.io.matlab._mio5 import MatFile5Reader

    content = loadmat(io.BytesIO(raw), squeeze_me=False, struct_as_record=False)
    workspace = content.get("__function_workspace__")
    if workspace is None:
        return {}
    header = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + b"\x00" * 8 + b"\x00\x01IM"
    reader = MatFile5Reader(
        io.BytesIO(header + workspace.tobytes()[8:]),
        struct_as_record=False,
        squeeze_me=False,
    )
    reader.initialize_read()
    reader.mat_stream.seek(128)
    variable, _ = reader.read_var_header()
    wrapper = reader.read_var_array(variable, process=True)
    cells = wrapper[0, 0].MCOS[0]["_ObjectMetadata"].ravel()
    columns = {}
    for i in range(5, len(cells)):
        name, data = cells[i], cells[i - 5]
        if not (
            isinstance(name, np.ndarray) and name.dtype == object and name.size == 1
        ):
            continue
        name = name.ravel()[0]
        if not (isinstance(name, np.ndarray) and name.dtype.kind == "U"):
            continue
        if isinstance(data, np.ndarray) and data.dtype == object and data.size == 1:
            column = data.ravel()[0]
            if isinstance(column, np.ndarray) and column.dtype.kind in "fiu":
                columns[str(name.ravel()[0])] = column.astype(np.float64).ravel()
    return columns


def mcmaster_taycan_e66(public):
    """Porsche Taycan LG E66 pouch cell (NMC, 65 Ah) and a 12-cell Taycan module (McMaster University, 2023-2024).

    Both zips are read in place. The cell: characterization tests at six
    chamber temperatures (C/20, C/3, C/2, 1C discharges, HPPC, GITT, the
    charges) and one long drive-cycle log per temperature (UDDS, HWFET,
    LA92, US06, mixes and reorderings, with the charges and pauses between
    them). Voltage, current, the Ah counter and the case temperature; the
    tester's message rows (status MSG/STO/PARALLEL, with voltages of 0 or
    8 V) are dropped, Wh and power are not read. The logs are put on a grid
    of 1, 10 or 60 seconds (whichever pace covers 90% of the log; the HPPC
    pulses are logged at 0.1 s but the test mostly every 10 s, the C/20 tests
    every 60 s). A step without a reading holds the one before (the
    tester's clock runs a little slow, so a 1 s grid misses a step now and
    then); `TAYCAN_HOLD` steps or more without one is a pause that ends a
    stretch. `TAYCAN_DRIVE_PIECES` pieces per drive-cycle log,
    `TAYCAN_CHARACTERIZATION_PIECES` per characterization file, spread over
    them.

    The module (6p2s, on a cooling plate at 30 °C): multistage constant
    current charges, the Taycan fast-charge profile and constant power-loss
    pulse tests, one row a second, `TAYCAN_MODULE_PIECES` pieces per file
    (of about eight; with 26 channels a piece gives several tables). Tester
    and BMS current and voltage, the tester's charge counters and 20
    thermocouples (cell
    surfaces, stock sensors, under the module, cooling plate, coolant in and
    out, chamber). The files store MATLAB table objects, decoded by
    `_mcos_table_columns`. The BMS cell voltage is not read: it is one cell
    after the other (with the cell's id), not a channel.
    """
    import io
    import zipfile

    from scipy.io import loadmat

    folder = public / "mcmaster_taycan_e66"
    fields = {
        "Voltage": "voltage",
        "Current": "current",
        "Ah": "charge",
        "Battery_Temp_degC": "cell temperature",
    }
    cell_zip = folder / "1-Cell Data.zip"
    if cell_zip.is_file():
        with zipfile.ZipFile(cell_zip) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith(".mat")):
                meas = loadmat(
                    io.BytesIO(archive.read(name)),
                    squeeze_me=True,
                    struct_as_record=False,
                ).get("meas")
                if meas is None or any(
                    not hasattr(meas, f) for f in (*fields, "Time", "Status")
                ):
                    continue
                status = np.asarray(meas.Status, dtype=str)
                keep = ~np.isin(status, ("MSG", "STO", "PARALLEL"))
                seconds = np.asarray(meas.Time, dtype=np.float64)[keep]
                values = np.column_stack(
                    [
                        np.asarray(getattr(meas, f), dtype=np.float64)[keep]
                        for f in fields
                    ]
                )
                del meas, status
                fine = np.isfinite(seconds)
                seconds, values = seconds[fine], values[fine]
                if len(seconds) < 2:
                    continue
                step = _grid_step(seconds)
                rows, edges = _held_grid(seconds, values, step, TAYCAN_HOLD * step)
                drive = "/Drive Cycles/" in name
                most = TAYCAN_DRIVE_PIECES if drive else TAYCAN_CHARACTERIZATION_PIECES
                label = name.removeprefix("Cell Data/").removesuffix(".mat")
                for start, stop in _spread_over(edges, most):
                    yield Stretch(
                        "mcmaster_taycan_e66",
                        f"cell/{label}@{start}",
                        list(fields.values()),
                        rows[start:stop],
                    )
    module = {
        "ACT_I": "tester current",
        "ACT_U": "tester voltage",
        "Pack_Current": "BMS current",
        "Pack_Summed_Voltage": "BMS voltage",
        "ACT_Q_CH": "charge in",
        "ACT_Q_DCH": "charge out",
        **{t: f"cell surface temperature {t}" for t in TAYCAN_SURFACES},
        "T1": "stock sensor temperature 1",
        "T2": "stock sensor temperature 2",
        "AMB": "chamber temperature",
        "out1": "under-module temperature 1",
        "out5": "under-module temperature 5",
        "out7": "under-module temperature 7",
        "CoolantIN": "coolant inlet temperature",
        "CoolantOUT": "coolant outlet temperature",
        "CP1": "cooling plate temperature 1",
        "CP5": "cooling plate temperature 5",
        "CP7": "cooling plate temperature 7",
    }
    module_zip = folder / "4-Module Data.zip"
    if not module_zip.is_file():
        return
    with zipfile.ZipFile(module_zip) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".mat")):
            columns = _mcos_table_columns(archive.read(name))
            seconds = columns.get("RecordingTime")
            present = [c for c in module if c in columns]
            if seconds is None or len(present) < 2:
                continue
            if any(len(columns[c]) != len(seconds) for c in present):
                continue
            fine = np.isfinite(seconds)
            rows, edges = _held_grid(
                seconds[fine],
                np.column_stack([columns[c][fine] for c in present]),
                1,
                TAYCAN_HOLD,
            )
            label = name.removeprefix("Module Data/").removesuffix(".mat")
            for start, stop in _spread_over(edges, TAYCAN_MODULE_PIECES):
                yield Stretch(
                    "mcmaster_taycan_e66",
                    f"module/{label}@{start}",
                    [module[c] for c in present],
                    rows[start:stop],
                )


def mcmaster_phev_pack_faults(public):
    """Air-cooled PHEV battery pack (72 SB LiMotive 5.2 Ah cells in series) driven with introduced thermal faults (McMaster University, 2021-2022).

    `Drive Cycle Data.zip` is read in place: 14 logs of the pack under
    drive cycles (UDDS, HWFET, LA92, US06, custom highway) at 15 and 25 °C,
    some with a fault made on purpose (cooling fan off and on, a module's air
    flow blocked, fan on high). One row a second from the pack's BMS: the
    pack current and every cell's voltage and temperature. The smoothed
    copies, the SOC, the power and the model's temperature estimate
    (`Temp_Est`) are derived and not read. The 72 cells are nearly alike, so
    a piece of a log is given as `PHEV_GROUPS` stretches of
    `PHEV_GROUP_CELLS` cells each (voltage and temperature), the groups
    spread over the pack and shifted from piece to piece; the first group
    also has the pack current. The Models zip and the MATLAB script are not
    fetched.
    """
    import io
    import zipfile

    from scipy.io import loadmat

    file = public / "mcmaster_phev_pack_faults" / "Drive Cycle Data.zip"
    if not file.is_file():
        return
    with zipfile.ZipFile(file) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".mat")):
            content = loadmat(io.BytesIO(archive.read(name)), squeeze_me=True)
            if any(
                k not in content for k in ("Current_R2", "Voltages_R2", "CellTemp_R")
            ):
                continue
            current = np.asarray(content["Current_R2"], dtype=np.float64).ravel()
            volts = np.asarray(content["Voltages_R2"], dtype=np.float64)
            temps = np.asarray(content["CellTemp_R"], dtype=np.float64)
            del content
            cells = volts.shape[1]
            if volts.shape != (len(current), cells) or temps.shape != volts.shape:
                continue
            label = name.removeprefix("Drive Cycle Data/").removesuffix(".mat")
            step = cells // (PHEV_GROUPS * PHEV_GROUP_CELLS)
            for number, (start, stop) in enumerate(pieces(len(current))):
                first = (number * PHEV_GROUP_CELLS) % cells
                for group in range(PHEV_GROUPS):
                    chosen = [
                        (first + (group * PHEV_GROUP_CELLS + k) * step) % cells
                        for k in range(PHEV_GROUP_CELLS)
                    ]
                    channels = [f"cell {c + 1} voltage" for c in chosen] + [
                        f"cell {c + 1} temperature" for c in chosen
                    ]
                    columns = [volts[start:stop, chosen], temps[start:stop, chosen]]
                    if group == 0:
                        channels.insert(0, "pack current")
                        columns.insert(0, current[start:stop, None])
                    yield Stretch(
                        "mcmaster_phev_pack_faults",
                        f"{label}@{start}/group{group}",
                        channels,
                        np.hstack(columns),
                    )


def _kollmeyer_cell(public, source, most):
    """The test files of a Kollmeyer cell (one folder per chamber temperature), `most` pieces per file."""
    fields = {
        "Voltage": "voltage",
        "Current": "current",
        "Ah": "charge",
        "Battery_Temp_degC": "cell temperature",
        "Chamber_Temp_degC": "chamber temperature",
    }
    for file in sorted((public / source).rglob("*.mat")):
        read = _kollmeyer_mat(file, fields)
        if read is None:
            continue
        channels, rows, edges = read
        label = f"{file.parent.name.replace(' ', '')}/{file.stem}"
        for start, stop in _spread_over(edges, most):
            yield Stretch(
                source,
                f"{label}@{start}",
                channels,
                rows[start:stop],
                covariate_only=frozenset(("chamber temperature",)),
            )


def kollmeyer_turnigy_graphene(public):
    """Turnigy Graphene 5 Ah 65C LiPo cell under HPPC, discharges, charges and EV drive cycles (McMaster University, Kollmeyer, 2019).

    The MATLAB files of the record (the CSV copies of the same tests, the
    plots and the PDF are not fetched): at chamber temperatures of 40, 25, 10,
    0, -10 and -20 °C an HPPC test, C/20, C/2, 1C and 2C discharges, UDDS,
    HWFET, LA92, US06 and eight mixed drive cycles (power profile of a compact
    EV scaled to the cell), a pause-cycle test and the charges between tests.
    The tester logs ten values a second during the tests and slower in pauses
    and charges; see `_kollmeyer_mat` for the grid (mostly one row a second
    for the drive cycles, 10 s for HPPC, 60 s for the charges). Voltage,
    current, the Ah counter and the cell temperature; the chamber temperature
    is set and a covariate only; power and Wh are products of these and not
    read. `KOLLMEYER_PIECES` pieces per file, spread over it.
    """
    yield from _kollmeyer_cell(public, "kollmeyer_turnigy_graphene", KOLLMEYER_PIECES)


def kollmeyer_samsung_30t(public):
    """Samsung INR21700-30T 3 Ah cell under HPPC, discharges, charges and EV drive cycles (McMaster University, Kollmeyer, 2019-2020).

    The MATLAB files of the record (the CSV copies of the same tests, the
    plots and the PDF are not fetched), the same test plan as the Turnigy
    cell: at chamber temperatures of 40, 25, 10, 0, -10 and -20 °C an HPPC
    test, C/20, C/2, 1C and 2C discharges, UDDS, HWFET, LA92, US06 and eight
    mixed drive cycles, and the charges between tests, on the grid of
    `_kollmeyer_mat`. Voltage, current, the Ah counter and the cell temperature; the chamber
    temperature is a covariate only. `KOLLMEYER_PIECES` pieces per file
    (most files give fewer).
    """
    yield from _kollmeyer_cell(public, "kollmeyer_samsung_30t", KOLLMEYER_PIECES)


def second_life_ev_packs_fr(public):
    """Six second-life EV battery packs (Nissan Leaf, Chevrolet Volt, two Tesla Model S 85, Lishen LFP, EnerDel) under grid frequency regulation (Dalhousie University, 2018).

    Each pack ran two 24-hour frequency-regulation duty cycles (Sandia
    National Laboratories profile, peak power four times the pack's 4-hour
    rate) between charges, partial discharges and rests, logged once a
    second (`MeasureLogger` files; converted once from xlsx to
    `converted/*.parquet`). Pack current and voltage, the BMS's highest,
    mean and lowest cell voltage, the net Ah counter of the step, the
    pack's temperature sensors (the Leaf's are read only every 130 s and
    drop out of its tables) and the laboratory temperature. Left out:
    clocks, cycle and step numbers, the energy counters and power (products
    of the measured values), the cell voltage spread (max minus min) and the
    per-step summary files. On a grid of one second (a missing second holds
    the one before; `SECOND_LIFE_EV_HOLD` seconds or more is a pause that
    ends a stretch); `SECOND_LIFE_EV_PIECES` pieces per pack, spread over
    the test.
    """
    names = {
        "Current": "pack current",
        "Voltage": "pack voltage",
        "BMS_Volt_Max": "highest cell voltage",
        "BMS_Volt_Mean": "mean cell voltage",
        "BMS_Volt_Min": "lowest cell voltage",
        "Step_Cap_Depletion": "net charge of the step",
        "Temp_Lab": "laboratory temperature",
    }
    folder = public / "second_life_ev_packs_fr" / "converted"
    for file in sorted(folder.glob("*_MeasureLogger_*.parquet")):
        frame = pd.read_parquet(file)
        sensors = sorted(c for c in frame.columns if c.startswith("Temp_Battery_"))
        columns = [c for c in names if c in frame.columns] + sensors
        frame = frame.dropna(subset=["Test_Time"])
        rows, edges = _held_grid(
            frame["Test_Time"].to_numpy(dtype=np.float64) * 3600,
            _numeric(frame[columns]).to_numpy(dtype=np.float64),
            1,
            SECOND_LIFE_EV_HOLD,
        )
        del frame
        channels = [names[c] for c in columns if c in names] + [
            f"pack temperature {c.removeprefix('Temp_Battery_')}" for c in sensors
        ]
        pack = file.stem.split("_FR-")[0]
        for start, stop in _spread_over(edges, SECOND_LIFE_EV_PIECES):
            yield Stretch(
                "second_life_ev_packs_fr", f"{pack}@{start}", channels, rows[start:stop]
            )


def calb_l148n58a_drive_cycles(public):
    """Eleven large prismatic CALB L148N58A cells (NMC, 58 Ah) under drive cycles and characterization (University of Trieste, ELISA laboratory, 2024).

    The record's processed MATLAB files (`Processed Data/Temperature_*/<test>/
    <cell>.mat`; the raw xlsx exports of the same tests, 6.7 GB, are not
    fetched): per cell and chamber temperature (10, 25, 40 °C) the WLTP,
    UDDS and US06 drive cycles, the HPPC tests at 1C and C/3, and the C/20
    charge and discharge. Voltage, current and the cell's temperature, about
    ten values a second, put on the grid of `_kollmeyer_mat` (1, 10 or 60 s,
    whichever covers 90% of the log's time; short silences hold, longer ones
    end a stretch); the drive cycles also have the chamber's measured
    temperature, a covariate only. The step index is not read; the EIS
    spectra are not time series and are left out. `CALB_PIECES` pieces per
    file, spread over it.
    """
    from scipy.io import loadmat

    fields = {
        "VoltageV": "voltage",
        "CurrentA": "current",
        "TempC": "cell temperature",
        "Temp_Amb": "chamber temperature",
    }
    folder = public / "calb_l148n58a_drive_cycles"
    for file in sorted(folder.rglob("Processed Data/*/*/*.mat")):
        if file.parent.name.startswith("EIS"):
            continue
        data = loadmat(file, squeeze_me=True, struct_as_record=False).get("Data")
        if data is None or not hasattr(data, "Times"):
            continue
        seconds = np.atleast_1d(np.asarray(data.Times, dtype=np.float64))
        present = [f for f in fields if hasattr(data, f)]
        columns = [
            np.atleast_1d(np.asarray(getattr(data, f), dtype=np.float64))
            for f in present
        ]
        del data
        if len(present) < 2 or any(len(c) != len(seconds) for c in columns):
            continue
        fine = np.isfinite(seconds)
        if fine.sum() < 2:
            continue
        step = _grid_step(seconds[fine])
        rows, edges = _held_grid(
            seconds[fine], np.column_stack(columns)[fine], step, KOLLMEYER_HOLD * step
        )
        temperature = file.parent.parent.name.removeprefix("Temperature_")
        label = f"{file.stem}/{temperature}/{file.parent.name}"
        for start, stop in _spread_over(edges, CALB_PIECES):
            yield Stretch(
                "calb_l148n58a_drive_cycles",
                f"{label}@{start}",
                [fields[f] for f in present],
                rows[start:stop],
                covariate_only=frozenset(("chamber temperature",)),
            )


def a123_lfp_dynamic(public):
    """A123 26650 m1b LiFePO4 cell (2.5 Ah): OCV tests, dynamic tests, CC-CV charges and UDDS cycles (University of Colorado Colorado Springs, 2020).

    The record's MATLAB files (the xlsx exports of the cycler, the same logs,
    are not fetched): the OCV tests (slow C/30 discharge and charge, and the
    calibration scripts) and the dynamic tests (UDDS-like current profiles
    between charges) at chamber temperatures of -25 to 45 °C, set in the
    file name, the CC-CV charges at 1C to 4C, two UDDS discharges and a
    periodic-pulse test. Each file holds up to four scripts, each a log of
    its own: voltage, current, the charge and discharge Ah counters, and
    where measured the cell surface temperature and the chamber (fluid)
    temperature, a covariate only. The step number is not read. Put on the
    grid of `_kollmeyer_mat` (1, 10 or 60 s; short silences hold, longer
    ones end a stretch); `A123_PIECES` pieces per script, spread over it.
    """
    from scipy.io import loadmat

    fields = {
        "voltage": "voltage",
        "current": "current",
        "chgAh": "charge put in",
        "disAh": "charge taken out",
        "Ts": "surface temperature",
        "Tf": "chamber temperature",
    }
    folder = public / "a123_lfp_dynamic"
    for file in sorted(folder.rglob("*.mat")):
        content = loadmat(file, squeeze_me=True, struct_as_record=False)
        top = [v for k, v in content.items() if not k.startswith("__")]
        if len(top) != 1 or not hasattr(top[0], "_fieldnames"):
            continue
        scripts = (
            [(name, getattr(top[0], name)) for name in top[0]._fieldnames]
            if all(n.startswith("script") for n in top[0]._fieldnames)
            else [("log", top[0])]
        )
        for script, log in scripts:
            if not hasattr(log, "time"):
                continue
            seconds = np.atleast_1d(np.asarray(log.time, dtype=np.float64))
            present = [f for f in fields if hasattr(log, f)]
            columns = [
                np.atleast_1d(np.asarray(getattr(log, f), dtype=np.float64))
                for f in present
            ]
            fine = np.isfinite(seconds)
            if fine.sum() < 2 or any(len(c) != len(seconds) for c in columns):
                continue
            step = _grid_step(seconds[fine])
            rows, edges = _held_grid(
                seconds[fine],
                np.column_stack(columns)[fine],
                step,
                KOLLMEYER_HOLD * step,
            )
            for start, stop in _spread_over(edges, A123_PIECES):
                yield Stretch(
                    "a123_lfp_dynamic",
                    f"{file.stem}/{script}@{start}",
                    [fields[f] for f in present],
                    rows[start:stop],
                    covariate_only=frozenset(("chamber temperature",)),
                )


def lifeypo4_wltc_ageing(public):
    """Commercial LiFeYPO4 cells for xEVs aged with constant-current or WLTC drive-cycle discharges (Sadil and Kekula, 2022).

    The measured data of the record (`Measured data/*.txt`; the aging models
    and the pre-evaluated results are not fetched): one log per cell, cycled
    with constant-current (C..) or WLTC (D..) discharges at 5, 25 and 45 °C
    (`C25s2` is a second cell), about 17 days each, and the calendar-ageing
    check-up (`CalAge`). One row a second: cell voltage, current, case
    temperature and the two terminal temperatures; the measured ambient
    temperature and the thermostat temperature are covariates only. The
    measurement uncertainties and the state label are not read. A missing
    second holds the one before, `LIFEYPO4_HOLD` seconds or more is a pause
    that ends a stretch; `LIFEYPO4_PIECES` pieces per log, spread over it.
    """
    names = {
        "VBat": "voltage",
        "IBat": "current",
        "TCase": "case temperature",
        "TTerN": "negative terminal temperature",
        "TTerP": "positive terminal temperature",
        "TAmb": "ambient temperature",
        "TTemper": "thermostat temperature",
    }
    clock = "Cas znacka"
    folder = public / "lifeypo4_wltc_ageing" / "Measured data"
    for file in sorted(folder.glob("*.txt")):
        frame = pd.read_csv(
            file,
            sep="\t",
            skiprows=[1],
            encoding="latin-1",
            usecols=lambda c: c == clock or c in names,
        )
        frame = _numeric(frame).dropna(subset=[clock])
        columns = [c for c in names if c in frame.columns]
        rows, edges = _held_grid(
            frame[clock].to_numpy(dtype=np.float64),
            frame[columns].to_numpy(dtype=np.float64),
            1,
            LIFEYPO4_HOLD,
        )
        del frame
        for start, stop in _spread_over(edges, LIFEYPO4_PIECES):
            yield Stretch(
                "lifeypo4_wltc_ageing",
                f"{file.stem}@{start}",
                [names[c] for c in columns],
                rows[start:stop],
                covariate_only=frozenset(
                    ("ambient temperature", "thermostat temperature")
                ),
            )


def dst_fuds_drive_cycles(public):
    """NMC 18650 (INR 2.2 Ah, NCR) and LiFePO4 cells under DST, BJDST, FUDS, UDDS, US06 and mixed drive cycles, fresh and aged (Chang'an University, 2022).

    All MATLAB files of the record: one INR cell through each single drive
    cycle and a mixed sequence, and an LFP and an NCR cell through drive
    cycles when fresh and at 88% capacity. The `Pre-trained model training`
    folder holds two extra copies of each single-cycle file (same bytes,
    with a random suffix in the name); only the plain one is read. Voltage
    and current, logged five times a second, averaged to one row a second
    (`_kollmeyer_mat`'s grid); the SOC column is computed by the authors and
    not read. `DST_FUDS_PIECES` pieces per file. No temperature was logged.
    """
    import re

    from scipy.io import loadmat

    copy = re.compile(r"-[A-Za-z0-9]{6}$")
    folder = public / "dst_fuds_drive_cycles"
    for file in sorted(folder.rglob("*.mat")):
        if copy.search(file.stem):
            continue
        content = loadmat(file, squeeze_me=True)
        if any(k not in content for k in ("t", "volt", "current")):
            continue
        seconds = np.atleast_1d(np.asarray(content["t"], dtype=np.float64))
        values = np.column_stack(
            [
                np.asarray(content[k], dtype=np.float64).ravel()
                for k in ("volt", "current")
            ]
        )
        fine = np.isfinite(seconds)
        if fine.sum() < 2 or len(values) != len(seconds):
            continue
        step = _grid_step(seconds[fine])
        rows, edges = _held_grid(
            seconds[fine], values[fine], step, KOLLMEYER_HOLD * step
        )
        for start, stop in _spread_over(edges, DST_FUDS_PIECES):
            yield Stretch(
                "dst_fuds_drive_cycles",
                f"{file.stem}@{start}",
                ["voltage", "current"],
                rows[start:stop],
            )


def malaya_18650_cells(public):
    """Three 18650 cells (LFP 1.1 Ah, Panasonic NCR18650B NCA, Murata VTC6 NMC) under drive cycles, HPPC, pulse and constant-current tests (University of Malaya, 2020-2022).

    The record's rar archive, unpacked, and its Excel workbooks converted
    once to `converted/<cell>/<temperature>/<workbook>__<sheet>.parquet`
    (seconds, current in mA, voltage, the capacity counter in mAh): the
    authors' sheets per test (DST, FUDS, UDDS, US06, WLTP, HPPC, 0.5C to 1.5C
    discharges) and the Neware tester's exports (pulse charge and discharge,
    capacity tests, and for the VTC6 the drive cycles; the `Detail` sheets
    joined, time from the absolute time stamps). At -5, 5, 25 and 45 °C
    (chamber, not logged). One row a second; a missing second holds the one
    before, `KOLLMEYER_HOLD` seconds or more end a stretch. The SOC, SOE,
    OCV and resistance tables of the authors are not time series and not
    read; the -5 °C NCA pulse test is in the archive twice
    (`0.5C_1.0C_1.5C_PD.xls`, same rows as `PCPD.xls`) and read once.
    `MALAYA_PIECES` pieces per sheet. No temperature was logged.
    """
    names = {"voltage": "voltage", "current": "current", "capacity": "charge"}
    folder = public / "malaya_18650_cells" / "converted"
    for file in sorted(folder.rglob("*.parquet")):
        if file.stem.startswith("0.5C_1.0C_1.5C_PD"):
            continue
        frame = pd.read_parquet(file).dropna(subset=["seconds"])
        rows, edges = _held_grid(
            frame["seconds"].to_numpy(dtype=np.float64),
            frame[list(names)].to_numpy(dtype=np.float64),
            1,
            KOLLMEYER_HOLD,
        )
        cell = file.parent.parent.name.split(" ")[0]
        label = f"{cell}/{file.parent.name.replace(' ', '')}/{file.stem}"
        for start, stop in _spread_over(edges, MALAYA_PIECES):
            yield Stretch(
                "malaya_18650_cells",
                f"{label}@{start}",
                list(names.values()),
                rows[start:stop],
            )


READERS = {
    "mcmaster_tesla_2170": mcmaster_tesla_2170,
    "mcmaster_taycan_e66": mcmaster_taycan_e66,
    "mcmaster_phev_pack_faults": mcmaster_phev_pack_faults,
    "kollmeyer_turnigy_graphene": kollmeyer_turnigy_graphene,
    "kollmeyer_samsung_30t": kollmeyer_samsung_30t,
    "second_life_ev_packs_fr": second_life_ev_packs_fr,
    "calb_l148n58a_drive_cycles": calb_l148n58a_drive_cycles,
    "a123_lfp_dynamic": a123_lfp_dynamic,
    "lifeypo4_wltc_ageing": lifeypo4_wltc_ageing,
    "dst_fuds_drive_cycles": dst_fuds_drive_cycles,
    "malaya_18650_cells": malaya_18650_cells,
}
