"""Battery readers, group b (collection real_add_v4_batteries; see real_battery_sources.py)."""

import io
import json
import re
import tarfile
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
    spread_pieces,
)

# opzs_lead_acid: the cycler logs once a minute.
OPZS_SECONDS = 60
# naion_starter_pack: grid step (s); the tester logs 1 Hz, 10 Hz during pulses.
STARTER_SECONDS = 1
# che_random_discharge: pieces as logged (about 1 s) per cycling file, and the
# step (s) of the slow view over the whole file.
CHE_PIECES = 70
CHE_SLOW_SECONDS = 60
# cambridge_capacity_cells: grid step (s) and half-cycle segments per cell.
CAMBRIDGE_SECONDS = 5
CAMBRIDGE_SEGMENTS = 80
# melasta_lco_pouch: grid step (s), hold (s) over the 60 s logging of rests,
# pieces per ageing file, and the step (s) of the slow view.
MELASTA_SECONDS = 1
MELASTA_HOLD = 61
MELASTA_PIECES = 60
MELASTA_SLOW_SECONDS = 60
# sodium_ion_dynamic: grid step (s) and pieces per file of each test kind.
SODIUM_SECONDS = 1
SODIUM_DRIVING_PIECES = 18
SODIUM_PULSE_PIECES = 9
# active_cooling_cells: grid step (s); pieces per file of each test; step (s)
# of the slow view of the 320 h entropy tests.
ACTIVE_SECONDS = 1
ACTIVE_PIECES = {"HPPC": 40, "Entropy": 30, "Fast-Charge": 20}
ACTIVE_SLOW_SECONDS = 60
# zinc_iodine_flow: grid step (s), pieces per cycling file, and the longest
# pause (s) inside a stretch.
ZINC_SECONDS = 2
ZINC_PIECES = 60
ZINC_GAP = 60
# naion_cold_18650: grid step (s) and pieces per test file.
COLD_SECONDS = 1
COLD_PIECES = 2
# zebra_modules: pieces per module test file (logged every 10 s); for the
# five-cell module, pieces per million rows of its 1 s log and the grid step
# (s) of its cell-voltage log.
ZEBRA_MODULE_PIECES = 9
ZEBRA_FIVE_PIECES = 3
ZEBRA_FIVE_SECONDS = 60
# zebra_cells: grid step (s) and the longest silence (s) held over (the
# potentiostat logs every 10 s, every 120 s when little changes); pieces per
# cycling file; step (s) of the slow view.
ZEBRA_CELL_SECONDS = 10
ZEBRA_CELL_HOLD = 120
ZEBRA_CELL_PIECES = 25
ZEBRA_CELL_SLOW_SECONDS = 60
# fbg_pouch_cells: grid step (s; the logger writes every 1 to 2 s) and pieces
# per cell of each file (validation and abuse files; calibration files get the
# default).
FBG_SECONDS = 2
FBG_PIECES = {
    "validation_constant_current_cycling": 25,
    "validation_WLTP_cycling": 30,
    "Thermal_abuse_A1": 15,
    "Thermal_abuse_P1": 15,
}
FBG_DEFAULT_PIECES = 6
# duracell_alkaline: pieces as logged (1 s) per test, and the step (s) of the
# slow view over the whole test.
DURACELL_PIECES = 20
DURACELL_SLOW_SECONDS = 60
# naion_formation_coin: grid step (s; the tester logs 1 Hz) and pieces per test.
FORMATION_SECONDS = 10
FORMATION_PIECES = 6
# cambridge_uneven_coin: cycle files per cell (spread over its life), grid
# step (s) and hold (s; the potentiostat logs every second under current,
# every 10 s at rest), and pieces per cell.
UNEVEN_CYCLES = 5
UNEVEN_SECONDS = 2
UNEVEN_HOLD = 10
UNEVEN_PIECES = 6
# birmingham_lfp_crate: grid step (s) of the whole-cycle view, and pieces at
# the logged 1 s per workbook.
BIRMINGHAM_SECONDS = 10
BIRMINGHAM_FAST_PIECES = 1
# empa_aurora_coin: grid step (s; the cycler logs every 30 s), the longest
# silence (s) held over, and pieces per cell.
EMPA_SECONDS = 30
EMPA_HOLD = 90
EMPA_PIECES = 4


def _hms_seconds(text):
    """Seconds of clock strings like 'hh:mm:ss.fff' (hours may pass 24); NaN where unreadable."""
    parts = pd.Series(text, dtype="string").str.split(":", expand=True)
    if parts.shape[1] != 3:
        return np.full(len(parts), np.nan)
    parts = parts.apply(pd.to_numeric, errors="coerce")
    return (parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]).to_numpy(dtype=np.float64)


def _clock_cuts(seconds, gap):
    """Where a log's clock steps back, stands still or pauses for more than `gap` seconds: [0, ..., len]."""
    step = np.diff(seconds)
    return [0, *(np.flatnonzero((step <= 0) | (step > gap)) + 1).tolist(), len(seconds)]


def _neware_grid(frame, columns, seconds, clock="Total Time"):
    """(grid, edges) of a Neware record sheet: the `columns` as means over steps of `seconds`."""
    time = _hms_seconds(frame[clock])
    values = _numeric(frame[columns]).to_numpy(dtype=np.float64)
    keep = np.isfinite(time)
    order = np.argsort(time[keep], kind="stable")
    return _grid_means(time[keep][order], values[keep][order], seconds)


def opzs_lead_acid(public):
    """A 1200 Ah OPzS lead-acid bank of six 2 V cells, charged and discharged in 14 patterns over 1,648 hours (Rocha-Henríquez, Aguasca Colomo and Méndez, 2025).

    Zenodo record 17252822: per cell a zip of 15 to 19 test files (C20 and
    C10 charges and discharges, photovoltaic and wind load profiles,
    discharge pulses), each a log once a minute of the cell's voltage,
    temperature, the bank current and the ampere-hour counter. All files
    are read whole; rows are put on a grid of `OPZS_SECONDS` (means) and a
    missing minute ends a stretch. The state of charge column is left out
    (it is computed from the ampere-hour counter), as is the voltage in
    millivolts (the same reading). The current follows the test's load
    pattern and is a covariate only.
    """
    columns = ["voltage", "temperature", "current", "charge"]
    for archive_file in sorted((public / "opzs_lead_acid").glob("Cell *.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
                with archive.open(name) as stream:
                    frame = pd.read_csv(
                        io.TextIOWrapper(stream, encoding="latin-1"),
                        sep=";",
                        decimal=",",
                    )
                # Columns: Timestamp; Vn (mV); Vn (V); Tn (ºC); I (A); (Ah); %SOC
                clock = pd.to_datetime(
                    frame.iloc[:, 0], format="%d/%m/%Y %H:%M", errors="coerce"
                )
                values = _numeric(frame.iloc[:, [2, 3, 4, 5]])
                keep = clock.notna().to_numpy()
                seconds = (
                    (clock[keep] - pd.Timestamp("2025-01-01"))
                    .dt.total_seconds()
                    .to_numpy()
                )
                grid, edges = _grid_means(
                    seconds, values[keep].to_numpy(dtype=np.float64), OPZS_SECONDS
                )
                label = f"{archive_file.stem}/{Path(name).stem.split(' - ', 1)[-1]}"
                for start, stop in zip(edges[:-1], edges[1:]):
                    if stop - start < 112:
                        continue
                    yield Stretch(
                        "opzs_lead_acid",
                        f"{label}@{start}",
                        columns,
                        grid[start:stop],
                        covariate_only=frozenset(("current",)),
                    )


def naion_starter_pack(public):
    """A sodium-ion 12 V pack (4s11p Hakadi 18650) and a lead-acid starter battery under 200 A cold-start pulses (Czech Technical University in Prague, 2025).

    Zenodo record 17459188: 15 Neware exports (10 of the sodium-ion pack,
    charged to 14.4 or 16.0 V, at -15 to 25 °C; 5 of the lead-acid battery
    at the same temperatures), each a test of 3 s pulses of 200 A every
    5 minutes followed by a recharge. The xlsx files were converted once to
    parquet (`converted/`, the `record` sheet only). Read: pack voltage,
    current, step capacity and energy, and for the sodium-ion pack six
    thermocouples between its cells, on a grid of `STARTER_SECONDS` (means;
    the tester logs 1 Hz, 10 Hz during a pulse). Left out: power and dQ/dV
    (computed), the auxiliary voltage inputs (not connected, about 0 V) and
    the auxiliary differences. The current is set by the test and is a
    covariate only.
    """
    names = {
        "Voltage(V)(V)": "voltage",
        "Current(A)(A)": "current",
        "Capacity(Ah)(Ah)": "capacity",
        "Energy(Wh)(Wh)": "energy",
        **{f"T{i}(℃)": f"temperature {i}" for i in range(1, 7)},
    }
    folder = public / "naion_starter_pack" / "converted"
    for file in sorted(folder.glob("*__record.parquet")):
        frame = pd.read_parquet(file)
        present = [c for c in names if c in frame.columns]
        grid, edges = _neware_grid(frame, present, STARTER_SECONDS)
        for start, stop in _spread_over(edges, 10**6):
            yield Stretch(
                "naion_starter_pack",
                f"{file.stem.split('__')[0]}@{start}",
                [names[c] for c in present],
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


def _basytec_frame(stream, columns):
    """The `columns` of a Basytec export (a header block, then a line of names and a line of units)."""
    text = io.TextIOWrapper(stream, encoding="latin-1")
    for line in text:
        if line.startswith("Step,Status,"):
            header = line.strip().rstrip(",").split(",")
            break
    else:
        return None
    next(text)  # the units
    return pd.read_csv(
        text,
        header=None,
        names=header,
        usecols=columns,
        index_col=False,
        low_memory=False,
    )


def che_random_discharge(public):
    """Two second-life NMC cells cycled with discharges at random currents (Yunhong Che, 2025).

    Zenodo record 14622369 (C1.tar, C2.tar; the SEM pictures and the
    impedance spectra after each charge were not used): per cell three or
    four cycling files from the Basytec tester, about one row a second over one
    to six days: voltage, current, the accumulated charge and energy, and
    the cell's thermocouple (the tester's own temperature input reads
    -284 °C, no sensor, and is left out). Two views per file:
    `CHE_PIECES` pieces as logged, spread over the file, and the whole file
    on a grid of `CHE_SLOW_SECONDS` (means). The current is set by the test
    and is a covariate only.
    """
    columns = {
        "Prog Time": None,
        "Voltage": "voltage",
        "Current": "current",
        "AhAccu": "charge",
        "Energy": "energy",
        "TypK": "temperature",
    }
    channels = [c for c in columns.values() if c]
    options = {"covariate_only": frozenset(("current",))}
    for tar_file in sorted((public / "che_random_discharge").glob("C*.tar")):
        with tarfile.open(tar_file) as archive:
            members = sorted(
                (m for m in archive.getmembers() if m.isfile() and "-cycle" in m.name),
                key=lambda m: m.name,
            )
            for member in members:
                frame = _basytec_frame(archive.extractfile(member), list(columns))
                if frame is None:
                    continue
                clock = _hms_seconds(frame["Prog Time"])
                values = _numeric(frame[[c for c in columns if columns[c]]])
                keep = np.isfinite(clock) & values["Voltage"].notna().to_numpy()
                keep &= values["TypK"].notna().to_numpy()
                clock, values = clock[keep], values[keep].to_numpy(dtype=np.float64)
                del frame
                label = Path(member.name).parent.name
                yield from spread_pieces(
                    "che_random_discharge",
                    label,
                    channels,
                    values,
                    CHE_PIECES,
                    **options,
                )
                slow, edges = _grid_means(clock, values, CHE_SLOW_SECONDS)
                for start, stop in _spread_over(edges, 10**6):
                    yield Stretch(
                        "che_random_discharge",
                        f"{label}/slow@{start}",
                        channels,
                        slow[start:stop],
                        **options,
                    )


def cambridge_capacity_cells(public):
    """Eunicell LR2032 coin cells (45 mAh) cycled at 25, 35 and 45 °C with impedance spectra between half cycles (University of Cambridge, 2020).

    Zenodo record 3633835, `Capacity data.zip` (the impedance spectra in
    `EIS data.zip` are not time series and are not read): a BioLogic log
    per cell. Six of the twelve files hold voltage, current and the
    half-cycle charge (cells 25C02-04 and 25C06-08); the other six hold only
    the charge counter and are left out. Logging stops while a spectrum is
    taken, so the log is cut wherever more than one step of the grid is
    missing: about one segment per charge or discharge (some 40 minutes).
    Rows on a grid of `CAMBRIDGE_SECONDS` (means); `CAMBRIDGE_SEGMENTS`
    segments per cell, spread over its life. The current is set by the
    test and is a covariate only.
    """
    channels = ["voltage", "current", "charge"]
    with zipfile.ZipFile(
        public / "cambridge_capacity_cells" / "Capacity data.zip"
    ) as archive:
        names = sorted(
            n
            for n in archive.namelist()
            if n.endswith(".txt") and not n.startswith("__MACOSX")
        )
        for name in names:
            with archive.open(name) as stream:
                header = stream.readline().decode("latin-1")
                if "Ewe/V" not in header:
                    continue
                frame = _numeric(
                    pd.read_csv(stream, sep="\t", header=None, usecols=[0, 3, 4, 5])
                ).dropna()
            grid, edges = _grid_means(
                frame[0].to_numpy(),
                frame[[3, 4, 5]].to_numpy(dtype=np.float64),
                CAMBRIDGE_SECONDS,
            )
            segments = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if pieces(b - a)]
            cell = Path(name).stem.removeprefix("Data_Capacity_")
            for start, stop in _spread(segments, CAMBRIDGE_SEGMENTS):
                yield Stretch(
                    "cambridge_capacity_cells",
                    f"{cell}@{start}",
                    channels,
                    grid[start:stop],
                    covariate_only=frozenset(("current",)),
                )


def melasta_lco_pouch(public):
    """A Melasta 6.8 Ah LCO pouch cell under a dynamic load profile ending in a 10C pulse (Schommer and Sciortino, 2025).

    Zenodo record 17334615. Experiment I: two Arbin exports (xlsx,
    converted once to parquet in `converted/`), both of cell ID09, the
    profile repeated 110 times at 15 °C and at 50 °C: voltage, current, charge and
    discharge capacity and energy, three surface temperatures, every 0.1 s
    under load and every 60 s at rest. Two views per file:
    `MELASTA_PIECES` pieces on a grid of `MELASTA_SECONDS` (means; a step
    without a row holds the one before for at most `MELASTA_HOLD` seconds,
    a longer silence ends a stretch), and the whole file on a grid of
    `MELASTA_SLOW_SECONDS`. Experiment II: 32 runs of a full factorial
    design (temperature, clamp pressure, state of charge, cell), each the
    post-processed profile as MATLAB v5 at 10 Hz (voltage, current, three
    temperatures), read whole. Left out: power, dQ/dV, internal resistance
    and the state of charge (computed), the averaged temperature, and the
    clamp load-cell logs of Experiment II (units not given; several
    sessions appended in one file, some rows broken). The current is set by
    the profile and is a covariate only.
    """
    import scipy.io

    folder = public / "melasta_lco_pouch"
    options = {"covariate_only": frozenset(("current",))}
    names = {
        "Voltage (V)": "voltage",
        "Current (A)": "current",
        "Charge Capacity (Ah)": "charge capacity",
        "Discharge Capacity (Ah)": "discharge capacity",
        "Charge Energy (Wh)": "charge energy",
        "Discharge Energy (Wh)": "discharge energy",
        "Aux_Temperature_1 (C)": "temperature 1",
        "Aux_Temperature_2 (C)": "temperature 2",
        "Aux_Temperature_3 (C)": "temperature 3",
    }
    channels = list(names.values())
    for file in sorted((folder / "converted").glob("*__Channel-*.parquet")):
        frame = pd.read_parquet(file, columns=["Test Time (s)", *names])
        frame = _numeric(frame).dropna(subset=["Test Time (s)", "Voltage (V)"])
        frame = frame.sort_values("Test Time (s)", kind="stable")
        clock = frame["Test Time (s)"].to_numpy()
        values = frame[list(names)].to_numpy(dtype=np.float64)
        del frame
        label = file.stem.split("__")[0]
        grid, edges = _held_grid(clock, values, MELASTA_SECONDS, MELASTA_HOLD)
        for start, stop in _spread_over(edges, MELASTA_PIECES):
            yield Stretch(
                "melasta_lco_pouch",
                f"{label}@{start}",
                channels,
                grid[start:stop],
                **options,
            )
        del grid
        slow, edges = _grid_means(clock, values, MELASTA_SLOW_SECONDS)
        for start, stop in _spread_over(edges, 10**6):
            yield Stretch(
                "melasta_lco_pouch",
                f"{label}/minute@{start}",
                channels,
                slow[start:stop],
                **options,
            )
    fields = {
        "voltage": "voltage",
        "current": "current",
        "temperature_1": "temperature 1",
        "temperature_2": "temperature 2",
        "temperature_3": "temperature 3",
    }
    with zipfile.ZipFile(folder / "Experiment-II.zip") as archive:
        for name in sorted(
            n
            for n in archive.namelist()
            if n.endswith(".mat") and not n.startswith("__MACOSX")
        ):
            data = scipy.io.loadmat(io.BytesIO(archive.read(name)))["data"][0, 0]
            values = np.column_stack(
                [np.asarray(data[f], dtype=np.float64).ravel() for f in fields]
            )
            if pieces(len(values)):
                yield from spread_pieces(
                    "melasta_lco_pouch",
                    Path(name).stem,
                    list(fields.values()),
                    values,
                    10**6,
                    **options,
                )


def sodium_ion_dynamic(public):
    """Sodium-ion cells (HiNa 10 Ah, Transimage 3.2 Ah) under pulse tests and driving cycles from -5 to 45 °C (Wang et al., 2024).

    Zenodo record 13836819: two zips (one per cell type), Arbin exports as
    CSV; per cell type 12 pulse tests (two cells, six temperatures; pulses
    of 0.25C to 3C at each tenth of charge) and 6 driving-cycle tests (one
    cell; FUDS, UDDS and DST, seven times each). Read: voltage, current,
    charge and discharge capacity and the cell temperature, on a grid of
    `SODIUM_SECONDS` (means); `SODIUM_DRIVING_PIECES` pieces per
    driving-cycle file and `SODIUM_PULSE_PIECES` per pulse file, spread over
    the file. Left out: power, the energy counters (they follow the
    capacity counters), resistance and derivative columns. The current is
    set by the test and is a covariate only.
    """
    names = {
        "Voltage (V)": "voltage",
        "Current (A)": "current",
        "Charge Capacity (Ah)": "charge capacity",
        "Discharge Capacity (Ah)": "discharge capacity",
        "Aux_Temperature_1 (C)": "temperature",
    }
    for archive_file in sorted((public / "sodium_ion_dynamic").glob("*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith(".CSV")):
                with archive.open(name) as stream:
                    frame = pd.read_csv(
                        stream, encoding="utf-8-sig", usecols=["Test Time (s)", *names]
                    )
                frame = _numeric(frame).dropna(subset=["Test Time (s)", "Voltage (V)"])
                grid, edges = _grid_means(
                    frame["Test Time (s)"].to_numpy(),
                    frame[list(names)].to_numpy(dtype=np.float64),
                    SODIUM_SECONDS,
                )
                del frame
                most = (
                    SODIUM_DRIVING_PIECES if "Driving" in name else SODIUM_PULSE_PIECES
                )
                for start, stop in _spread_over(edges, most):
                    yield Stretch(
                        "sodium_ion_dynamic",
                        f"{Path(name).stem}@{start}",
                        list(names.values()),
                        grid[start:stop],
                        covariate_only=frozenset(("current",)),
                    )


def active_cooling_cells(public):
    """Large-format LFP cells (by their 2.5-3.65 V range) under HPPC, entropy and fast-charge tests with liquid cooling of the cell surface (Röder et al., University of Bayreuth, 2024).

    Zenodo record 13808866: twelve MDF files (4 cells x 3 tests), converted
    once to parquet (`converted/`, a column per channel on the master
    clock). `Fast-Charge_Test_Cell1` holds the same samples as
    `HPPC-Test_Cell1` (a publishing slip) and is skipped. Read: voltage,
    current, the charge counter, the chamber temperature and (cell 1
    only) eight thermocouples on the cell, on a grid of `ACTIVE_SECONDS`
    (means; the logger writes 1 Hz, 1 kHz during HPPC pulses; the charge
    counter is in ampere-seconds). `ACTIVE_PIECES` pieces per file
    of each test, spread over it; the 320-hour entropy tests also whole on
    a grid of `ACTIVE_SLOW_SECONDS`. Left out: power (computed), the
    separate positive and negative charge counters (their sum is the
    counter read) and two constant calibration channels. The current and
    the chamber temperature are set by the test and are covariates only.
    """
    names = {
        "U": "voltage",
        "I": "current",
        "Q": "charge",
        **{f"Zelle_Temperatur_{i}": f"cell temperature {i - 8}" for i in range(9, 17)},
        "ClimaTemp": "chamber temperature",
    }
    options = {"covariate_only": frozenset(("current", "chamber temperature"))}
    folder = public / "active_cooling_cells" / "converted"
    for file in sorted(folder.glob("*.parquet")):
        if file.stem == "Fast-Charge_Test_Cell1":
            continue
        frame = pd.read_parquet(file)
        present = [c for c in names if c in frame.columns]
        clock = frame["time_s"].to_numpy()
        values = frame[present].to_numpy(dtype=np.float64)
        del frame
        channels = [names[c] for c in present]
        test = re.split("[-_]Test", file.stem)[0]
        grid, edges = _grid_means(clock, values, ACTIVE_SECONDS)
        for start, stop in _spread_over(edges, ACTIVE_PIECES[test]):
            yield Stretch(
                "active_cooling_cells",
                f"{file.stem}@{start}",
                channels,
                grid[start:stop],
                **options,
            )
        if test == "Entropy":
            slow, edges = _grid_means(clock, values, ACTIVE_SLOW_SECONDS)
            for start, stop in _spread_over(edges, 10**6):
                yield Stretch(
                    "active_cooling_cells",
                    f"{file.stem}/minute@{start}",
                    channels,
                    slow[start:stop],
                    **options,
                )


def zinc_iodine_flow(public):
    """A zinc-iodine hybrid flow battery single cell cycled until its charging voltage bulges (University of Chemistry and Technology Prague, 2025).

    Zenodo record 18961879: the nine galvanostatic cycling experiments
    (`_D_0001` to `_D_0009`: the standard run, runs with impedance spectra
    at open circuit, electrolyte remix and exchange, membrane exchange,
    non-conductive felts, a hydraulic shunt off and on), BioLogic logs
    about once a second of the cell voltage (three significant digits) and
    current; and the electrode potential log (`_S_0001`: cell voltage and
    the positive and negative electrode potentials against a reference).
    In the cycling files many time stamps were cut to the minute (or to
    another format) when the files were merged; only rows with a full time
    stamp are read, and a log is cut wherever its clock jumps back or
    pauses for more than `ZINC_GAP` seconds. Rows on a grid of
    `ZINC_SECONDS` (means, which also smooths the coarse voltage steps);
    `ZINC_PIECES` pieces per file, spread over it. Left out: the impedance
    spectra, the pressure tightness tests (minutes of a pressure decay), CT
    scans and photographs. The current is set by the test and is a
    covariate only.
    """
    folder = public / "zinc_iodine_flow"
    options = {"covariate_only": frozenset(("current",))}
    for file in sorted(folder.glob("VZ5_013_021_VSCHT_D_000[1-9]_v1.csv")):
        frame = pd.read_csv(
            file, sep=";", encoding="utf-8-sig", usecols=[0, 1, 2], dtype=str
        )
        clock = pd.to_datetime(
            frame.iloc[:, 0], format="%m/%d/%Y %H:%M:%S.%f", errors="coerce"
        )
        values = _numeric(frame.iloc[:, [1, 2]])
        keep = (clock.notna() & values.iloc[:, 0].notna()).to_numpy()
        seconds = (clock[keep] - pd.Timestamp("2020-01-01")).dt.total_seconds()
        seconds = seconds.to_numpy()
        values = values[keep].to_numpy(dtype=np.float64)
        del frame, clock
        cuts = _clock_cuts(seconds, ZINC_GAP)
        whole = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            grid, edges = _grid_means(seconds[a:b], values[a:b], ZINC_SECONDS)
            whole += [
                (a, grid, x + start, x + stop)
                for x, y in zip(edges[:-1], edges[1:])
                for start, stop in pieces(y - x)
            ]
        label = file.stem.removesuffix("_v1").removeprefix("VZ5_013_021_VSCHT_")
        for a, grid, start, stop in _spread(whole, ZINC_PIECES):
            yield Stretch(
                "zinc_iodine_flow",
                f"{label}@{a}+{start}",
                ["voltage", "current"],
                grid[start:stop],
                **options,
            )
    frame = pd.read_csv(
        folder / "VZ5_013_021_VSCHT_S_0001_v1.csv",
        sep=";",
        decimal=",",
        encoding="latin-1",
    )
    clock = _hms_seconds(frame.iloc[:, 0])
    # The clock has no date: a step back is midnight.
    clock = clock + 86400.0 * np.cumsum(np.r_[0, np.diff(clock) < -43200])
    values = _numeric(frame.iloc[:, 1:4]).to_numpy(dtype=np.float64)
    keep = np.isfinite(clock)
    grid, edges = _grid_means(clock[keep], values[keep], ZINC_SECONDS)
    for start, stop in _spread_over(edges, 10**6):
        yield Stretch(
            "zinc_iodine_flow",
            f"S_0001@{start}",
            ["voltage", "positive potential", "negative potential"],
            grid[start:stop],
        )


def _cold_cell(number):
    """The cell type of file number `number` of Zenodo record 17349276 (from its readme)."""
    for last, cell in ((78, "lfp"), (156, "lto"), (234, "nmc"), (312, "sib_he")):
        if number <= last:
            return cell
    return "sib_hp"


def naion_cold_18650(public):
    """Sodium-ion and lithium-ion 18650 cells discharged at 25 °C down to -40 °C at 0.3C to 3C (Czech Technical University in Prague, 2025).

    Zenodo record 17349276: 412 Neware exports (xlsx, the `record` sheet
    converted once to parquet in `converted/`) of five cell types (LFP,
    NMC 811 with silicon, LTO, and two Hakadi sodium-ion cells), two cells
    each: a calibrated charge at 25 °C, then a constant-current discharge
    at the target temperature and rate until the cut-off voltage or
    surface-temperature limit. Read: voltage, current, step capacity and
    energy and the surface temperature, on a grid of `COLD_SECONDS` (means;
    the tester logs 1 Hz, some files 10 Hz); `COLD_PIECES` pieces per file,
    spread over it. Left out: power and dQ/dV (computed), the auxiliary
    voltage input (not connected) and the auxiliary differences. The
    current is set by the test and is a covariate only.
    """
    names = {
        "Voltage(V)(V)": "voltage",
        "Current(A)(A)": "current",
        "Capacity(Ah)(Ah)": "capacity",
        "Energy(Wh)(Wh)": "energy",
        "T1(℃)": "temperature",
    }
    folder = public / "naion_cold_18650" / "converted"
    for file in sorted(folder.glob("*__record.parquet")):
        frame = pd.read_parquet(file, columns=["Total Time", *names])
        grid, edges = _neware_grid(frame, list(names), COLD_SECONDS)
        del frame
        number = int(file.stem.split("_")[5])
        for start, stop in _spread_over(edges, COLD_PIECES):
            yield Stretch(
                "naion_cold_18650",
                f"{_cold_cell(number)}/{file.stem.split('__')[0]}@{start}",
                list(names.values()),
                grid[start:stop],
                covariate_only=frozenset(("current",)),
            )


def _zebra_module_file(stream):
    """(channels, values) of a module log of Zenodo record 18743065 (10 s rows, `;`, no header).

    Two layouts (`column_headers.txt` of the record): 25 fields with one
    temperature after the power, or 28 fields with four temperatures after
    the cell voltages.
    """
    frame = pd.read_csv(stream, sep=";", header=None, encoding="utf-8-sig")
    cells = [f"cell {i} voltage" for i in range(1, 13)]
    if frame.shape[1] == 25:
        columns = {1: "time", 5: "current", 6: "stack voltage", 8: "temperature 1"}
        columns.update({9: "charge", 10: "energy"})
        columns.update({11 + i: c for i, c in enumerate(cells)})
    else:
        columns = {1: "time", 5: "current", 6: "stack voltage", 8: "charge"}
        columns.update({9: "energy"})
        columns.update({10 + i: c for i, c in enumerate(cells)})
        columns.update({22 + i: f"temperature {i + 1}" for i in range(4)})
    frame = _numeric(frame[list(columns)]).rename(columns=columns)
    # Some files open with a row of zeros (no reading yet).
    return frame[frame["stack voltage"] > 0].dropna(subset=["time"])


def zebra_modules(public):
    """Sodium-metal chloride (ZEBRA) battery modules at about 300 °C, cycled with charges, discharges, solar profiles and power pulses (Empa and partners, 2026).

    Two records, in the folder `zebra_cells` (shared with `zebra_cells`).
    Zenodo record 18743065: the cycling logs of three twelve-cell modules
    (Figure 1: Fe,Zn module #1; Figure 2: Ni,Fe module #0; Figure 3: Fe,Zn
    module #2, 86 cycles), one file per test, a row every 10 s: current,
    stack voltage, the twelve cell voltages, charge and energy counters and
    up to four thermocouples (two read a constant 500, apparently not
    connected; a channel that does not vary is dropped by the build);
    `ZEBRA_MODULE_PIECES` pieces per file, spread over it. Zenodo record
    18258593: a five-cell Fe,Zn module over some 150 days, its stack log
    every second (voltage, current, charge; `Figure4`, 13 million rows,
    `ZEBRA_FIVE_PIECES` pieces per million rows) and its five cell
    voltages and current every 12 s (`SI_FigureS12`, logged with the sign
    reversed and turned back here) on a grid of `ZEBRA_FIVE_SECONDS`
    (means), whole. Left out: power (computed), step and mode columns, the
    per-cycle summaries and run-in table, impedance spectra, CT scans and
    photographs (Figures 4 to 6 of record 18743065 were fetched with it
    and are not read). The current is set by the test and is a covariate
    only.
    """
    folder = public / "zebra_cells"
    for figure in ("Figure1", "Figure2", "Figure3"):
        with zipfile.ZipFile(folder / f"{figure}.zip") as archive:
            for name in sorted(
                n
                for n in archive.namelist()
                if "/cycling_data/" in n and n.endswith(".csv")
            ):
                with archive.open(name) as stream:
                    frame = _zebra_module_file(stream)
                channels = [c for c in frame.columns if c != "time"]
                # Rows every 10 s; a longer step is a pause and ends a stretch.
                breaks = np.r_[False, np.diff(frame["time"].to_numpy()) != 10]
                values = frame[channels].to_numpy(dtype=np.float64)
                edges = [0, *np.flatnonzero(breaks).tolist(), len(values)]
                for start, stop in _spread_over(edges, ZEBRA_MODULE_PIECES):
                    yield Stretch(
                        "zebra_modules",
                        f"{figure}/{Path(name).stem.strip()}@{start}",
                        channels,
                        values[start:stop],
                        covariate_only=frozenset(("current",)),
                    )
    # Record 18258593: the five-cell module, its stack log every second
    # (13 million rows, read a million at a time) ...
    options = {"covariate_only": frozenset(("current",))}
    with zipfile.ZipFile(folder / "Figure4_5cell_module_cycling.zip") as archive:
        with archive.open("Figure4_5cell_module_cycling/GCPL.dat") as stream:
            chunks = pd.read_csv(
                stream,
                sep="	",
                comment="#",
                header=None,
                usecols=[0, 1, 2, 3],
                dtype=np.float64,
                chunksize=10**6,
            )
            for number, chunk in enumerate(chunks):
                seconds = chunk[0].to_numpy()
                values = chunk[[1, 2, 3]].to_numpy()
                cuts = _clock_cuts(seconds, 1.5)
                whole = [
                    (a + start, a + stop)
                    for a, b in zip(cuts[:-1], cuts[1:])
                    for start, stop in pieces(b - a)
                ]
                for start, stop in _spread(whole, ZEBRA_FIVE_PIECES):
                    yield Stretch(
                        "zebra_modules",
                        f"five_cell/stack@{number}+{start}",
                        ["stack voltage", "current", "charge"],
                        values[start:stop],
                        **options,
                    )
    # ... and its cell voltages every 12 s (logged with the sign reversed).
    with zipfile.ZipFile(folder / "SI_FigureS12_module_cell_voltages.zip") as archive:
        with archive.open(
            "SI_FigureS12_module_cell_voltages/Module_CyclingData_cell_voltages.csv"
        ) as stream:
            frame = pd.read_csv(stream)
    clock = pd.to_datetime(
        frame["date"] + " " + frame["time"], format="%d-%b-%Y %H:%M:%S", errors="coerce"
    )
    cells = [f"Voltage_#{i} (V)" for i in range(1, 6)]
    values = _numeric(frame[[*cells, "Current (A)"]]).to_numpy(dtype=np.float64)
    values = values * np.r_[-np.ones(5), 1.0]
    keep = clock.notna().to_numpy()
    seconds = (clock[keep] - pd.Timestamp("2020-01-01")).dt.total_seconds().to_numpy()
    del frame, clock
    order = np.argsort(seconds, kind="stable")
    grid, edges = _grid_means(seconds[order], values[keep][order], ZEBRA_FIVE_SECONDS)
    for start, stop in _spread_over(edges, 10**6):
        yield Stretch(
            "zebra_modules",
            f"five_cell/cells@{start}",
            [*(f"cell {i} voltage" for i in range(1, 6)), "current"],
            grid[start:stop],
            **options,
        )


def zebra_cells(public):
    """Single sodium-metal chloride (ZEBRA, Fe,Zn) cells at about 300 °C, cycled at rising discharge currents and probed by GITT (Empa and partners, 2026).

    Zenodo record 18258593 (only the cycling data were fetched; the CT
    scans, which are most of its 6.5 GB, were not): `Figure1` holds the
    BioLogic logs of cell 6, nine galvanostatic files over some 2,000 hours
    (the impedance spectra between them are not read); `SI_FigureS2` the
    GITT charge and discharge of cell 5. Read: voltage, current and the
    charge counter. The potentiostat logs every 10 s, every 120 s when
    little changes: rows on a grid of `ZEBRA_CELL_SECONDS` (means), a step
    without a row holding the one before for at most `ZEBRA_CELL_HOLD`
    seconds; a log is cut where its clock steps back (the GITT files join
    several runs) or pauses for longer. Two views of each cycling file:
    `ZEBRA_CELL_PIECES` pieces spread over it, and the whole file on a grid
    of `ZEBRA_CELL_SLOW_SECONDS`; the GITT files whole. The current is set
    by the test and is a covariate only.
    """
    folder = public / "zebra_cells"
    channels = ["voltage", "current", "charge"]
    options = {"covariate_only": frozenset(("current",))}
    logs = []
    with zipfile.ZipFile(folder / "Figure1_single_cell_cycling.zip") as archive:
        for name in sorted(n for n in archive.namelist() if "_GCPL_" in n):
            with archive.open(name) as stream:
                frame = pd.read_csv(
                    stream,
                    sep="\t",
                    encoding="latin-1",
                    usecols=(columns := ["time/s", "Ewe/V", "<I>/mA", "(Q-Qo)/mA.h"]),
                )[columns]
            logs.append((Path(name).stem, frame, ZEBRA_CELL_PIECES))
    with zipfile.ZipFile(folder / "SI_FigureS2_single_cell_GITT.zip") as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
            with archive.open(name) as stream:
                frame = pd.read_csv(
                    stream,
                    encoding="latin-1",
                    usecols=(columns := ["time/s", "U/V", "I/mA", "Q/mA.h"]),
                )[columns]
            logs.append((Path(name).stem, frame, 10**6))
    for label, frame, most in logs:
        frame = _numeric(frame).dropna()
        seconds = frame.iloc[:, 0].to_numpy()
        values = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
        cuts = _clock_cuts(seconds, ZEBRA_CELL_HOLD)
        for step, kept, view in (
            (ZEBRA_CELL_SECONDS, most, ""),
            (ZEBRA_CELL_SLOW_SECONDS, 10**6 if most < 10**6 else 0, "/minute"),
        ):
            whole = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a < 2:
                    continue
                grid, edges = _held_grid(
                    seconds[a:b], values[a:b], step, max(step, ZEBRA_CELL_HOLD)
                )
                whole += [
                    (a, grid, x + start, x + stop)
                    for x, y in zip(edges[:-1], edges[1:])
                    for start, stop in pieces(y - x)
                ]
            for a, grid, start, stop in _spread(whole, kept) if kept else []:
                yield Stretch(
                    "zebra_cells",
                    f"{label}{view}@{a}+{start}",
                    channels,
                    grid[start:stop],
                    **options,
                )


def fbg_pouch_cells(public):
    """Four pouch cells with fibre Bragg grating strain and temperature sensors on their surface, under calibration, constant-current and WLTP cycling (TU Clausthal and Fraunhofer HHI, 2025).

    Zenodo record 15388590: nine wide CSV logs (two temperature
    calibrations, three state-of-charge strain calibrations,
    constant-current cycling at 1C, 0.5C and 0.2C, repeated WLTP cycling up
    to 3C, and thermal abuse of cells A1 and P1), a row every 1 to 2 s,
    each read whole (in parts) one at a time. Per cell (A1, A2 with aged
    adhesive; P1, P2 pristine) a stretch with its voltage and current
    (where the file has them; in the abuse files also charge and energy),
    its surface temperature, the Bragg wavelengths of its sensors (up to
    nine; nm) and the chamber temperature and humidity; rows on a grid of
    `FBG_SECONDS` (means), `FBG_PIECES` pieces per cell of the validation
    and abuse files and `FBG_DEFAULT_PIECES` of each calibration file,
    spread over it. Left out: power in the abuse files (computed). The current, chamber temperature and humidity are set by the test
    and are covariates only.
    """
    folder = public / "fbg_pouch_cells"
    options = {
        "covariate_only": frozenset(("current", "chamber temperature", "humidity"))
    }
    for archive_name in (
        "Temperature_calibrations.zip",
        "Referenceless_Strain_calibrations.zip",
        "validation.zip",
        "Thermal_abuse_experiments.zip",
    ):
        with zipfile.ZipFile(folder / archive_name) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
                # Read in parts: the largest file has 49 columns of 0.8 million rows.
                times, parts = [], []
                with archive.open(name) as stream:
                    for part in pd.read_csv(
                        stream, encoding="latin-1", chunksize=100_000
                    ):
                        clock = pd.to_datetime(
                            part.iloc[:, 0],
                            format="%Y-%m-%dT%H:%M:%S.%f",
                            errors="coerce",
                        )
                        keep = clock.notna().to_numpy()
                        times.append(
                            (clock[keep] - pd.Timestamp("2020-01-01"))
                            .dt.total_seconds()
                            .to_numpy()
                        )
                        parts.append(_numeric(part.iloc[keep, 1:]))
                frame = pd.concat(parts, ignore_index=True)
                del parts
                frame.columns = [c.split(" /")[0].strip() for c in frame.columns]
                seconds = np.concatenate(times)
                label = Path(name).stem
                for cell in ("A1", "A2", "P1", "P2"):
                    names = {
                        f"U_{cell}": "voltage",
                        f"I_{cell}": "current",
                        f"T_Pt100,{cell}": "surface temperature",
                        **{
                            f"{cell}S{i}": f"bragg wavelength {i}" for i in range(1, 10)
                        },
                        "T_amb": "chamber temperature",
                        "RH": "humidity",
                    }
                    if label.startswith("Thermal_abuse"):
                        if not label.endswith(cell):
                            continue
                        # One cell per file, its columns without the cell's name.
                        names.update(
                            {
                                "U": "voltage",
                                "I": "current",
                                "Q": "charge",
                                "E": "energy",
                                "Cell_Temperature": "surface temperature",
                            }
                        )
                    present = [c for c in names if c in frame.columns]
                    own = [c for c in present if cell in c or label.endswith(cell)]
                    if not own:
                        continue
                    values = frame[present].to_numpy(dtype=np.float64)
                    keep = np.isfinite(values[:, [present.index(c) for c in own]]).any(
                        axis=1
                    )
                    if keep.sum() < 2:
                        continue
                    grid, edges = _grid_means(seconds[keep], values[keep], FBG_SECONDS)
                    most = FBG_PIECES.get(label, FBG_DEFAULT_PIECES)
                    for start, stop in _spread_over(edges, most):
                        yield Stretch(
                            "fbg_pouch_cells",
                            f"{label}/{cell}@{start}",
                            [names[c] for c in present],
                            grid[start:stop],
                            **options,
                        )
                del frame


def duracell_alkaline(public):
    """Duracell MN2400 AAA alkaline (Zn-MnO2) primary cells discharged at constant current (SINTEF, 2026).

    Zenodo record 20802274: three tests on a Neware BTS82 cycler, each in
    Battery Data Format CSV (the raw `.ndax` files hold the same tests and
    were not fetched): voltage, current and the discharge capacity and
    energy counters, a row a second (some rows at 0.1 s) over weeks. Two
    views per test: `DURACELL_PIECES` pieces as logged, spread over it, and
    the whole test on a grid of `DURACELL_SLOW_SECONDS` (means). Left out:
    the charge counters (no charging) and the step and cycle counters. The
    current is set by the test and is a covariate only.
    """
    names = {
        "voltage_volt": "voltage",
        "current_ampere": "current",
        "discharging_capacity_ah": "discharge capacity",
        "discharging_energy_wh": "discharge energy",
    }
    options = {"covariate_only": frozenset(("current",))}
    for file in sorted((public / "duracell_alkaline").glob("*.bdf.csv")):
        frame = pd.read_csv(file, usecols=["test_time_second", *names])
        frame = _numeric(frame).dropna(subset=["test_time_second", "voltage_volt"])
        seconds = frame["test_time_second"].to_numpy()
        values = frame[list(names)].to_numpy(dtype=np.float64)
        del frame
        label = file.name.removesuffix(".bdf.csv").split("-")[-1]
        yield from spread_pieces(
            "duracell_alkaline",
            label,
            list(names.values()),
            values,
            DURACELL_PIECES,
            **options,
        )
        slow, edges = _grid_means(seconds, values, DURACELL_SLOW_SECONDS)
        for start, stop in _spread_over(edges, 10**6):
            yield Stretch(
                "duracell_alkaline",
                f"{label}/minute@{start}",
                list(names.values()),
                slow[start:stop],
                **options,
            )


def naion_formation_coin(public):
    """Sodium-ion coin cells (Na0.9[Cu0.22Fe0.30Mn0.48]O2 | hard carbon) built by a high-throughput line, formed and cycled (Nuss, Merker, Zhang and Stein, 2023).

    Zenodo record 7981011, `Na-upscaling.zip`: 72 Arbin exports (CSV) in
    five test groups (C/20 formation, C/20 formation with three cycles,
    formation and C/2 cycling, C-rate tests, pulsed formation), a row a
    second over days. Read from the zip member by member: voltage, current
    and the charge and discharge capacity, on a grid of `FORMATION_SECONDS`
    (means); `FORMATION_PIECES` pieces per test, spread over it. Left out:
    the HDF5 copies of the tests (pandas HDF stores), power, the energy
    counters (they follow the capacity counters), resistance and derivative
    columns. The current is set by the test and is a covariate only.
    """
    names = {
        "Voltage(V)": "voltage",
        "Current(A)": "current",
        "Charge_Capacity(Ah)": "charge capacity",
        "Discharge_Capacity(Ah)": "discharge capacity",
    }
    with zipfile.ZipFile(
        public / "naion_formation_coin" / "Na-upscaling.zip"
    ) as archive:
        for name in sorted(n for n in archive.namelist() if n.lower().endswith(".csv")):
            with archive.open(name) as stream:
                frame = pd.read_csv(
                    stream, encoding="utf-8-sig", usecols=["Test_Time(s)", *names]
                )
            frame = _numeric(frame).dropna(subset=["Test_Time(s)", "Voltage(V)"])
            grid, edges = _grid_means(
                frame["Test_Time(s)"].to_numpy(),
                frame[list(names)].to_numpy(dtype=np.float64),
                FORMATION_SECONDS,
            )
            del frame
            group = Path(name).parts[1].replace(" ", "_")
            for start, stop in _spread_over(edges, FORMATION_PIECES):
                yield Stretch(
                    "naion_formation_coin",
                    f"{group}/{Path(name).stem}@{start}",
                    list(names.values()),
                    grid[start:stop],
                    covariate_only=frozenset(("current",)),
                )


def cambridge_uneven_coin(public):
    """Lithium-ion coin cells (LiR2032 of two makers) cycled with charge and discharge currents drawn at random, at 25 and 35 °C (University of Cambridge, 2021).

    Zenodo record 6645536: three zips (`raw-data`: 24 Powerstream cells with
    random discharge currents and 16 with a fixed 1.5C discharge;
    `chemistry2-25C` and `chemistry2-35C`: 48 RS-Pro cells with random
    currents), a BioLogic text file per cycle and step: the galvanostatic
    charge and discharge (`_GCPL_`) and the impedance spectra (`_GEIS_`,
    not time series, not read). Per cell `UNEVEN_CYCLES` galvanostatic
    files, spread over its life (some 110 cycles), and of their pieces
    `UNEVEN_PIECES`, spread: voltage, current and the capacity counter, on
    a grid of `UNEVEN_SECONDS` (means; a step without
    a row holds the one before for at most `UNEVEN_HOLD` seconds, a longer
    silence ends a stretch). Left out:
    power (computed) and the charge/discharge flag. The current is set by
    the test and is a covariate only.
    """
    names = {"Ecell/V": "voltage", "<I>/mA": "current", "Capacity/mA.h": "capacity"}
    folder = public / "cambridge_uneven_coin"
    for archive_name in ("raw-data.zip", "chemistry2-25C.zip", "chemistry2-35C.zip"):
        with zipfile.ZipFile(folder / archive_name) as archive:
            cells = {}
            for name in archive.namelist():
                if "_GCPL_" in name and not name.startswith("__MACOSX"):
                    cells.setdefault(str(Path(name).parent), []).append(name)
            for cell in sorted(cells):
                chosen = []
                for name in _spread(sorted(cells[cell]), UNEVEN_CYCLES):
                    with archive.open(name) as stream:
                        frame = pd.read_csv(
                            stream,
                            sep="	",
                            encoding="latin-1",
                            usecols=["time/s", *names],
                        )
                    frame = _numeric(frame).dropna()
                    if len(frame) < 2:
                        continue
                    grid, edges = _held_grid(
                        frame["time/s"].to_numpy(),
                        frame[list(names)].to_numpy(dtype=np.float64),
                        UNEVEN_SECONDS,
                        UNEVEN_HOLD,
                    )
                    chosen += [
                        (name, grid, start, stop)
                        for start, stop in _spread_over(edges, 10**6)
                    ]
                for name, grid, start, stop in _spread(chosen, UNEVEN_PIECES):
                    yield Stretch(
                        "cambridge_uneven_coin",
                        f"{Path(cell).as_posix()}/{Path(name).stem}@{start}",
                        list(names.values()),
                        grid[start:stop],
                        covariate_only=frozenset(("current",)),
                    )


def birmingham_lfp_crate(public):
    """LFP 18650 cells (1.25 Ah) aged at 25 °C under six combinations of charge and discharge C-rate (University of Birmingham, 2026).

    Zenodo record 22286450: one cell per condition (discharge 0.5C, 1C, 2C,
    3C at 0.5C charge; charge 1C and 2C at 0.5C discharge), a Solartron
    MultiStat workbook (xlsx) per checkpoint of 50 or 100 cycles, each with
    a sheet per cycle: time, voltage and current every second. Five cycle
    sheets per workbook, spread over its 50 cycles, were converted once to
    parquet (`converted/`). Two views per sheet: the whole cycle on a grid
    of `BIRMINGHAM_SECONDS` (means), and (`BIRMINGHAM_FAST_PIECES` per
    workbook, from its middle sheet) a piece as logged. Left out: the
    open-circuit and rest sheets and the header blocks. The current is set
    by the test and is a covariate only.
    """
    options = {"covariate_only": frozenset(("current",))}
    folder = public / "birmingham_lfp_crate" / "converted"
    files = sorted(folder.glob("*.parquet"))
    books = {}
    for file in files:
        books.setdefault(file.stem.split("__")[0], []).append(file)
    for book, sheets in sorted(books.items()):
        middle = sheets[len(sheets) // 2]
        for file in sheets:
            frame = pd.read_parquet(file)
            seconds = frame["time_s"].to_numpy(dtype=np.float64)
            values = frame[["voltage", "current"]].to_numpy(dtype=np.float64)
            label = file.stem.replace("~", "/").replace("__", "/")
            grid, edges = _grid_means(seconds, values, BIRMINGHAM_SECONDS)
            for start, stop in _spread_over(edges, 10**6):
                yield Stretch(
                    "birmingham_lfp_crate",
                    f"{label}@{start}",
                    ["voltage", "current"],
                    grid[start:stop],
                    **options,
                )
            if file == middle:
                yield from spread_pieces(
                    "birmingham_lfp_crate",
                    f"{label}/seconds",
                    ["voltage", "current"],
                    values,
                    BIRMINGHAM_FAST_PIECES,
                    **options,
                )


def _positive_material(node):
    """The positive electrode's active material formula in an Aurora cell's JSON-LD metadata, or None."""
    if isinstance(node, dict):
        if "hasPositiveElectrode" in node:
            text = json.dumps(node["hasPositiveElectrode"])
            found = re.search(r'"molecularFormula": \{"rdfs:comment": "([^"]+)"', text)
            return found.group(1).strip() if found else None
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            found = _positive_material(item)
            if found:
                return found
    return None


def empa_aurora_coin(public):
    """Coin cells (NMC622, NMC811 or LFP against graphite) built and cycled for up to 1,000 cycles by the Aurora robotic platform (Empa, 2025).

    Zenodo record 15481956, an RO-Crate zip: per cell (199) the cycling log
    in Battery Data Format, as CSV and as parquet (the same data; the
    parquet is read, from the zip member by member), and the cell's
    JSON-LD metadata, from which the positive electrode's material is put
    in the stretch name. The log is current, voltage and the ambient
    temperature (constant 25 °C, dropped by the build) every 30 s over
    some 80 days; rows on a grid of `EMPA_SECONDS` (means; a step without a
    row holds the one before for at most `EMPA_HOLD` seconds, a longer
    silence ends a stretch); `EMPA_PIECES` pieces per cell, spread over its
    life. Left out: the cycle counter and clocks. The current is set by the
    protocol and is a covariate only.
    """
    names = {
        "voltage_volt": "voltage",
        "current_ampere": "current",
        "ambient_temperature_celsius": "ambient temperature",
    }
    options = {"covariate_only": frozenset(("current", "ambient temperature"))}
    with zipfile.ZipFile(
        public / "empa_aurora_coin" / "Dataset-rocrate.zip"
    ) as archive:
        members = set(archive.namelist())
        for name in sorted(n for n in members if n.endswith(".bdf.parquet")):
            cell = Path(name).name.removesuffix(".bdf.parquet")
            meta = name.replace(".bdf.parquet", ".metadata.json")
            material = None
            if meta in members:
                material = _positive_material(json.loads(archive.read(meta)))
            frame = pd.read_parquet(io.BytesIO(archive.read(name)))
            present = [c for c in names if c in frame.columns]
            frame = _numeric(frame[["test_time_millisecond", *present]]).dropna(
                subset=["test_time_millisecond", "voltage_volt"]
            )
            grid, edges = _held_grid(
                frame["test_time_millisecond"].to_numpy() / 1000.0,
                frame[present].to_numpy(dtype=np.float64),
                EMPA_SECONDS,
                EMPA_HOLD,
            )
            del frame
            for start, stop in _spread_over(edges, EMPA_PIECES):
                yield Stretch(
                    "empa_aurora_coin",
                    f"{material or 'unknown'}/{cell}@{start}",
                    [names[c] for c in present],
                    grid[start:stop],
                    **options,
                )


READERS = {
    "opzs_lead_acid": opzs_lead_acid,
    "naion_starter_pack": naion_starter_pack,
    "che_random_discharge": che_random_discharge,
    "cambridge_capacity_cells": cambridge_capacity_cells,
    "melasta_lco_pouch": melasta_lco_pouch,
    "sodium_ion_dynamic": sodium_ion_dynamic,
    "active_cooling_cells": active_cooling_cells,
    "zinc_iodine_flow": zinc_iodine_flow,
    "naion_cold_18650": naion_cold_18650,
    "zebra_modules": zebra_modules,
    "zebra_cells": zebra_cells,
    "fbg_pouch_cells": fbg_pouch_cells,
    "duracell_alkaline": duracell_alkaline,
    "naion_formation_coin": naion_formation_coin,
    "cambridge_uneven_coin": cambridge_uneven_coin,
    "birmingham_lfp_crate": birmingham_lfp_crate,
    "empa_aurora_coin": empa_aurora_coin,
}
