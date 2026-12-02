"""Real recorded series as tables of the shape the generators write.

CPU only.

    python src/01_data_generation/real_data_tables.py --name real_v1

Reads real datasets and writes them as tables that the later stages cannot
tell from generated ones: a folder per table with a `data.parquet` that holds
`time_index` (0, 1, 2, ...), `outcome` and up to six `covariate_NN` columns, of
at most 2,056 rows. An annealing recipe adds such a collection to its set with
`"real_data": "<name>"` (see src/10_annealing/README.md).

    data/01_real_tables/<name>/tables/table_real_<source>_<number>/data.parquet
    data/01_real_tables/<name>/tables.parquet     what every table was cut from
    data/01_real_tables/<name>/real_tables.json   summary; written last

How a recording becomes tables:

1. A recording is read as one or more unbroken stretches of rows with named
   channels (a turbine's half year, a stretch between two gaps).
2. A stretch is cut into consecutive pieces of at most 2,056 rows, all about
   equally long. Pieces do not overlap, so no value is used twice.
3. The channels of a piece are dealt into tables at random: one becomes the
   `outcome`, up to six others its covariates. A channel is in one table only.
   Where the source names what is to be predicted (ETT), that channel is the
   outcome and the rest are covariates. Channels that are settings or on/off
   signals are covariates only.

IND-Eval comes as evaluation windows (a history and the values that follow),
many of which overlap. The windows of a series are put back together into the
stretch they were cut from, so every value appears once; of the files for
different forecast lengths, the one that gives the longest stretch is used.

Which datasets may be used, and the credit they ask for, is in
docs/data_licenses/README.md. A collection is never overwritten: a changed
selection gets a new name.
"""

import argparse
import hashlib
import json
import pickle  # nosec B403
import re
import subprocess  # nosec B404
import sys
import zlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = "data/01_real_tables"
SUMMARY = "real_tables.json"
PUBLIC = "data/00_public"
IND_EVAL = "benchmarks/IND-Eval/data"
CASTER = "benchmarks/micromill-caster"
# The limits of the training generator (generate_operational_data.py).
MIN_ROWS = 112
MAX_ROWS = 2056
MAX_COVARIATES = 6
# An outcome needs this share of its values present, a covariate this share.
MIN_OUTCOME_PRESENT = 0.5
MIN_COVARIATE_PRESENT = 0.1
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
TERMS = ("long", "medium", "short")  # ties go to the longest forecast length

# Kelmarsh: columns that are no sensor readings but statistics of one (the
# mean is kept) or figures the monitoring software computes.
KELMARSH_EXCLUDED = re.compile(
    r"(?i), (min|max|std\w*|standard deviation|minimum|maximum)\b"
    r"|lost production|energy|time-based|potential power|avail|capacity|production|"
    r"performance index|long term wind|density adjusted|metal particle|"
    r"equivalent full load|cable windings"
)
# MetroPT-3: on/off signals.
METROPT3_DIGITAL = (
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)
# Long recordings of one machine doing the same thing throughout: the most
# pieces taken of one recording (a bearing file, a battery cell), spread
# evenly over it, so that a single test rig does not fill the collection.
CWRU_PIECES = 60
BATTERY_CYCLING_PIECES = 60
BATTERY_CYCLING_SECONDS = 30  # One row; a charge and discharge is ~500 rows.
# Sources whose licence could stand in the way of publishing a model under a
# permissive licence, if a trained model counts as "made from" its training
# data (which is not settled). Share-alike (CC BY-SA): what is made from the
# data has to carry the same licence. No-derivatives (CC BY-ND): what is made
# from the data may not be published at all. They are left out of a
# collection unless they are asked for (--restricted-licences).
RESTRICTED_LICENCES = {
    "cwru_bearing": "CC BY-SA 4.0",
    "production_plant": "CC BY-SA 3.0",
    "motor_temperature": "CC BY-SA 4.0",
    "ett": "CC BY-ND 4.0",
}
# Datasets found on 2026-12-02 (docs/data_licenses/README.md). The most pieces
# taken of one recording, session or file, spread evenly over it.
MOTOR_PIECES = 4  # per measurement session of the motor test bench
OBD_PIECES = 250  # of all drives of the car together
POLITO_PIECES = 4  # per recording of the bearing endurance test
DRIVE_CYCLE_PIECES = 6  # per battery test file
FLOTATION_PIECES = 120  # of the half year of the flotation plant
HEATING_PIECES = 3  # per district heating substation
SAW_PIECES = 20  # per sensor of the splitting saw
WIND_SCADA_PIECES = 60  # per wind turbine
# BatteryLife (standardised cycling records of several laboratories): the
# folders used, the seconds one row stands for (so that a charge and
# discharge is a few hundred rows), and the pieces taken per cell.
BATTERYLIFE_SETS = {"CALB": 30, "NA-ion": 5, "XJTU": 10, "ZN-coin": 2}
BATTERYLIFE_PIECES = 3
# Hydraulic test rig: sensors recorded once a second, and faster ones.
HYDRAULIC_SLOW = ("TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE")
HYDRAULIC_FAST = ("FS1", "FS2", "PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1")
# Tennessee Eastman: runs taken per fault number from each file (a file of
# normal operation has one fault number, 0; a file of faults has twenty).
TEP_RUNS = {
    "TEP_FaultFree_Training": 25,
    "TEP_FaultFree_Testing": 25,
    "TEP_Faulty_Training": 2,
    "TEP_Faulty_Testing": 2,
}
# IND-Eval: the files of a source that are used. Electricity, solar and Mesa
# del Sol also come resampled to coarser steps; those are the same recording.
IND_EVAL_TASKS = {
    "3w": None,
    "electricity": "electricity-15T",
    "mds": "mds-10s",
    "neats": None,
    "pronto": None,
    "solar": "solar-10T",
    "tablet_compression": None,
}


@dataclass
class Stretch:
    """Unbroken rows of one recording: `values` is rows x channels."""

    source: str
    name: str
    channels: list
    values: np.ndarray
    # The channels that may be the outcome; None: every one that is not
    # covariate-only.
    outcomes: tuple | None = None
    covariate_only: frozenset = field(default_factory=frozenset)


def _numeric(frame):
    frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame.replace([np.inf, -np.inf], np.nan)


def _runs(breaks):
    """(start, stop) of the stretches between rows marked as breaks."""
    edges = np.flatnonzero(np.diff(np.r_[True, breaks, True].astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def kelmarsh(public):
    """Kelmarsh wind farm: every turbine file of every downloaded year."""
    for file in sorted(public.glob("Kelmarsh_SCADA_*/Turbine_Data_*.csv")):
        with file.open(encoding="utf-8", errors="replace") as stream:
            skip = next(
                i for i, line in enumerate(stream) if line.startswith("# Date and time")
            )
        frame = pd.read_csv(file, skiprows=skip, low_memory=False)
        frame = _numeric(frame.iloc[:, 1:])
        keep = [c for c in frame.columns if not KELMARSH_EXCLUDED.search(c)]
        yield Stretch(
            "kelmarsh", file.stem, keep, frame[keep].to_numpy(dtype=np.float64)
        )


def metropt3(public):
    """MetroPT-3: the whole recording, cut where the logger paused."""
    file = public / "Metro_PT3_(AirCompressor).csv"
    if not file.is_file():
        return
    frame = pd.read_csv(file, index_col=0, parse_dates=["timestamp"])
    frame = frame.sort_values("timestamp", kind="stable")
    gap = frame["timestamp"].diff().dt.total_seconds().to_numpy() > 15
    starts = np.r_[0, np.flatnonzero(gap), len(frame)]
    values = _numeric(frame.drop(columns="timestamp"))
    channels = list(values.columns)
    values = values.to_numpy(dtype=np.float64)
    for number, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
        yield Stretch(
            "metropt3",
            f"run-{number:03d}",
            channels,
            values[start:stop],
            covariate_only=frozenset(METROPT3_DIGITAL),
        )


def ett(public):
    """ETT, quarter-hourly. The hourly files are the same recordings."""
    for name in ("ETTm1", "ETTm2"):
        file = public / f"{name}.csv"
        if file.is_file():
            frame = _numeric(pd.read_csv(file).drop(columns="date"))
            yield Stretch(
                "ett",
                name,
                list(frame.columns),
                frame.to_numpy(dtype=np.float64),
                outcomes=("OT",),
            )


def batadal(public):
    """BATADAL: the labels are dropped, and so are the hours marked as attacks."""
    for name in ("BATADAL_dataset03", "BATADAL_dataset04"):
        file = public / f"{name}.csv"
        if not file.is_file():
            continue
        frame = pd.read_csv(file, skipinitialspace=True)
        attack = (frame["ATT_FLAG"] == 1).to_numpy()
        frame = _numeric(frame.drop(columns=["DATETIME", "ATT_FLAG"]))
        channels = list(frame.columns)
        states = frozenset(c for c in channels if c.startswith("S_"))
        values = frame.to_numpy(dtype=np.float64)
        for number, (start, stop) in enumerate(_runs(attack)):
            yield Stretch(
                "batadal",
                f"{name}-{number:02d}",
                channels,
                values[start:stop],
                covariate_only=states,
            )


def caster(folder):
    """Micromill continuous caster: the four recordings, start-ups included."""
    for file in sorted(folder.glob("*CCOP-*.csv")):
        frame = _numeric(pd.read_csv(file, encoding="utf-8-sig"))
        frame = frame.drop(columns=[c for c in frame if c.startswith("Time")])
        yield Stretch(
            "caster",
            re.search(r"CCOP-\d+", file.name)[0],
            list(frame.columns),
            frame.to_numpy(dtype=np.float64),
        )


def boiler(public):
    """Coal-fired industrial boiler: five days of thirty sensors, every 5 seconds."""
    file = public / "industrial_boiler_dataset.csv"
    if not file.is_file():
        return
    frame = pd.read_csv(file, parse_dates=["date"]).sort_values("date", kind="stable")
    gap = frame["date"].diff().dt.total_seconds().to_numpy() > 5
    starts = np.r_[0, np.flatnonzero(gap), len(frame)]
    values = _numeric(frame.drop(columns="date"))
    # "PT_8313A.AV_0#" is the sensor PT_8313A.
    channels = [c.split(".")[0] for c in values.columns]
    values = values.to_numpy(dtype=np.float64)
    for number, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
        yield Stretch("boiler", f"run-{number:02d}", channels, values[start:stop])


def battery(public):
    """Lithium-ion cells cycled to the end of their life: one row per cycle.

    The file's two shorter versions (the first 50 and 100 cycles) are the
    same cells and are not read. What is fixed per cell (its charging policy
    and its cycle life) is no series and is left out.
    """
    file = public / "Lithium-Ion Battery Cycle Life.csv"
    if not file.is_file():
        return
    frame = pd.read_csv(file)
    channels = ["IR", "QC", "QD", "Tavg", "Tmin", "Tmax", "chargetime"]
    for cell, part in frame.groupby("battery_id", sort=True):
        values = (
            _numeric(part.sort_values("cycle")[channels]).to_numpy(np.float64).copy()
        )
        # A cycle without a measurement is written as zeros throughout.
        values[(values == 0).all(axis=1)] = np.nan
        yield Stretch("battery", str(cell), channels, values)


def spread_pieces(source, name, channels, values, most, **options):
    """At most `most` pieces of a recording, evenly spread over it, as stretches."""
    cut = pieces(len(values))
    if len(cut) > most:
        chosen = np.linspace(0, len(cut) - 1, most).round().astype(int)
        cut = [cut[i] for i in chosen]
    for start, stop in cut:
        yield Stretch(
            source, f"{name}@{start}", channels, values[start:stop], **options
        )


def cwru_bearing(public):
    """Case Western Reserve bearing rig: two accelerometers at 48,000 values a second.

    A table of 2,056 rows is 43 milliseconds, a little over one turn of the
    shaft, with the impacts of a damaged bearing several times in it.
    """
    from scipy.io import loadmat

    for file in sorted((public / "CWRU Bearing Dataset").glob("*.mat")):
        content = loadmat(file)
        number = file.stem.rsplit("_", 1)[1]  # "IR014_1_175" is recording 175
        names = [f"X{number}_{end}_time" for end in ("DE", "FE")]
        if any(name not in content for name in names):
            continue
        values = np.column_stack([content[n].ravel() for n in names])
        yield from spread_pieces(
            "cwru_bearing",
            file.stem,
            ["drive end acceleration", "fan end acceleration"],
            values.astype(np.float64),
            CWRU_PIECES,
        )


def triaxial_bearing(public):
    """Induction motor with a healthy bearing: vibration along three axes."""
    for file in sorted(public.glob("triaxal_bearing_*.csv")):
        frame = pd.read_csv(file, skipinitialspace=True)
        values = _numeric(frame.drop(columns="Time Stamp"))
        yield Stretch(
            "triaxial_bearing",
            file.stem.removeprefix("triaxal_bearing_"),
            [c.strip() for c in values.columns],
            values.to_numpy(dtype=np.float64),
        )


def battery_cycling(public):
    """Lithium-ion cells (NCM+NCA) charged and discharged until worn out.

    The files record every 5 to 30 seconds. They are put on a grid of 30
    seconds (voltage and current as means, the charge counters and the
    controller's setpoints as the last value), so that a table holds about
    four charge-discharge cycles. A cell runs for some 200 days;
    `BATTERY_CYCLING_PIECES` pieces are taken, spread over its life. The
    setpoints are covariates only.
    """
    means = {"Ecell/V": "cell voltage", "<I>/mA": "current"}
    lasts = {
        "Q discharge/mA.h": "charge taken out",
        "Q charge/mA.h": "charge put in",
        "control/V": "voltage setpoint",
        "control/mA": "current setpoint",
    }
    for file in sorted((public / "Dataset_3_NCM_NCA_battery").glob("*.csv")):
        frame = pd.read_csv(file, usecols=["time/s", *means, *lasts])
        frame = _numeric(frame).dropna(subset=["time/s"])
        row = (frame["time/s"] // BATTERY_CYCLING_SECONDS).astype(np.int64)
        grouped = frame.groupby(row, sort=True)
        grid = pd.concat(
            [grouped[list(means)].mean(), grouped[list(lasts)].last()], axis=1
        )
        del frame, grouped
        channels = [*means.values(), *lasts.values()]
        values = grid.to_numpy(dtype=np.float64)
        # A pause in the recording ends a stretch.
        breaks = np.flatnonzero(np.diff(grid.index.to_numpy()) > 1) + 1
        edges = [0, *breaks.tolist(), len(values)]
        whole = [
            (start + a, start + b)
            for start, stop in zip(edges[:-1], edges[1:])
            for a, b in pieces(stop - start)
        ]
        if len(whole) > BATTERY_CYCLING_PIECES:
            chosen = np.linspace(0, len(whole) - 1, BATTERY_CYCLING_PIECES)
            whole = [whole[i] for i in chosen.round().astype(int)]
        for start, stop in whole:
            yield Stretch(
                "battery_cycling",
                f"{file.stem}@{start}",
                channels,
                values[start:stop],
                covariate_only=frozenset(("voltage setpoint", "current setpoint")),
            )


def marine_engine(public):
    """Marine diesel engine on a test bench: a reference run and induced faults.

    About seventy readings every two seconds (pressures, temperatures, flows,
    speeds). The fault label is not read.
    """
    folder = public / "marine_engine_fault" / "Marine_Engine_Fault_Data"
    files = [*sorted(folder.glob("*/*_Load.csv")), folder / "Reference_Data.csv"]
    for file in files:
        if not file.is_file():
            continue
        # Three header rows: names, then two rows that describe them.
        frame = _numeric(pd.read_csv(file, skiprows=[1, 2], low_memory=False))
        skipped = ("time_abs", "time_rel", "time", "t", "anomaly state")
        frame = frame[[c for c in frame.columns if c.strip().lower() not in skipped]]
        yield Stretch(
            "marine_engine",
            file.stem,
            [c.strip() for c in frame.columns],
            frame.to_numpy(dtype=np.float64),
        )


def refinery_compressor(public):
    """Centrifugal compressor of a refinery: 25 sensors every 15 minutes for a year.

    The source is an Excel workbook. Reading it needs the package openpyxl,
    which the project does not have; a CSV copy next to it is read instead
    (made once with: uv run --with openpyxl python -c "import pandas as pd;
    pd.read_excel('<workbook>').to_csv('centrifugal_compressor_2022.csv',
    index=False)").
    """
    file = public / "refinery_compressor" / "centrifugal_compressor_2022.csv"
    if not file.is_file():
        return
    frame = pd.read_csv(file, parse_dates=["Timestamp"]).sort_values("Timestamp")
    gap = frame["Timestamp"].diff().dt.total_seconds().to_numpy() > 900
    starts = np.r_[0, np.flatnonzero(gap), len(frame)]
    values = _numeric(frame.drop(columns="Timestamp"))
    channels = [c.removesuffix(".pv") for c in values.columns]
    values = values.to_numpy(dtype=np.float64)
    for number, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
        yield Stretch(
            "refinery_compressor", f"run-{number:02d}", channels, values[start:stop]
        )


def gas_turbine(public):
    """Gas turbine of a power plant (UCI): eleven hourly readings over five years."""
    for file in sorted((public / "uci_gas_turbine_emissions").glob("gt_*.csv")):
        frame = _numeric(pd.read_csv(file))
        yield Stretch(
            "gas_turbine", file.stem, list(frame.columns), frame.to_numpy(np.float64)
        )


def filter_clogging(public):
    """Filter test bench (HSE): filters loaded with dust until they are clogged.

    One stretch per test, ten readings a second: the pressure drop over the
    filter and the flow through it. The dust feed is one number per test and
    the remaining life is the label; neither is read.
    """
    folder = public / "hse_filter_clogging"
    for part in ("Train", "Test"):
        file = folder / f"{part}_Data_CSV.csv"
        if not file.is_file():
            continue
        frame = pd.read_csv(file)
        for test, rows in frame.groupby("Data_No", sort=True):
            values = _numeric(
                rows.sort_values("Time")[["Differential_pressure", "Flow_rate"]]
            )
            yield Stretch(
                "filter_clogging",
                f"{part.lower()}-{int(test):03d}",
                ["differential pressure", "flow rate"],
                values.to_numpy(dtype=np.float64),
            )


def rolling_mill(public):
    """Roll stand of a steel bar mill while a shaft bearing wears out.

    Three wireless sensors report about every two seconds: the largest and
    the RMS vibration, and the temperature. Battery voltage and signal
    strength of the sensor are not read. A pause of more than a minute ends
    a stretch.
    """
    names = ["vibration max", "vibration rms", "temperature"]
    for file in sorted((public / "rolling_mill_vibration").glob("C*.csv")):
        frame = pd.read_csv(file, sep="\t", header=None, usecols=[1, 4, 5, 6])
        when = pd.to_datetime(frame[1], errors="coerce", utc=True, format="mixed")
        frame = frame[when.notna()].assign(when=when.dropna()).sort_values("when")
        gap = frame["when"].diff().dt.total_seconds().to_numpy() > 60
        starts = np.r_[0, np.flatnonzero(gap), len(frame)]
        values = _numeric(frame[[4, 5, 6]]).to_numpy(dtype=np.float64)
        for number, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
            yield Stretch(
                "rolling_mill", f"{file.stem}-{number:03d}", names, values[start:stop]
            )


def production_plant(public):
    """Component of a production line (inIT-OWL): run-to-failure recordings.

    Twenty-five anonymised signals per recording, scaled by the publisher.
    """
    for file in sorted((public / "init_owl_production_plant").glob("C*.csv")):
        frame = _numeric(pd.read_csv(file)).drop(columns="Timestamp", errors="ignore")
        yield Stretch(
            "production_plant",
            file.stem,
            list(frame.columns),
            frame.to_numpy(dtype=np.float64),
        )


def motor_temperature(public):
    """Permanent-magnet synchronous motor on a test bench: 185 hours, twice a second.

    Voltages, currents, speed, torque and the temperatures of coolant,
    stator and rotor, in 69 measurement sessions. Ambient and coolant
    temperature are set by the bench, so they are covariates only.
    """
    file = public / "electric_motor_temperature" / "measures_v2.csv"
    if not file.is_file():
        return
    frame = pd.read_csv(file)
    channels = [c for c in frame.columns if c != "profile_id"]
    for session, rows in frame.groupby("profile_id", sort=True):
        yield from spread_pieces(
            "motor_temperature",
            f"session-{int(session):02d}",
            channels,
            _numeric(rows[channels]).to_numpy(dtype=np.float64),
            MOTOR_PIECES,
            covariate_only=frozenset(("ambient", "coolant")),
        )


def obd_driving(public):
    """A 2012 Opel Corsa in daily use: engine readings from its diagnostic port.

    About one reading every 1.2 seconds, one stretch per drive. What the
    logger computed from the readings (torque, power, fuel estimates) is not
    read; the pedal and throttle positions are covariates only.
    """
    file = public / "opel_corsa_obd2" / "dataset.csv"
    if not file.is_file():
        return
    sensors = [
        "RPM",
        "SPEED",
        "THROTTLE_POS",
        "MAF",
        "ACCELERATOR_POS_D",
        "SHORT_FUEL_TRIM_1",
        "COOLANT_TEMP",
        "INTAKE_TEMP",
        "LONG_FUEL_TRIM_1",
        "O2_B1S1",
        "ENGINE_LOAD",
        "FUEL_LEVEL",
        "ELM_VOLTAGE",
        "O2_B1S2",
        "RELATIVE_THROTTLE_POS",
        "ABSOLUTE_LOAD",
        "INTAKE_PRESSURE",
    ]
    frame = pd.read_csv(file, usecols=["segment_file", *sensors], low_memory=False)
    driver = frozenset(("THROTTLE_POS", "ACCELERATOR_POS_D", "RELATIVE_THROTTLE_POS"))
    drives = [
        (drive, _numeric(rows[sensors]).to_numpy(dtype=np.float64))
        for drive, rows in frame.groupby("segment_file", sort=True)
    ]
    whole = [(d, a, b) for d, (_, v) in enumerate(drives) for a, b in pieces(len(v))]
    if len(whole) > OBD_PIECES:
        chosen = np.linspace(0, len(whole) - 1, OBD_PIECES).round().astype(int)
        whole = [whole[i] for i in chosen]
    for d, start, stop in whole:
        yield Stretch(
            "obd_driving",
            f"drive-{drives[d][0]}@{start}",
            sensors,
            drives[d][1][start:stop],
            covariate_only=driver,
        )


def cnc_turning(public):
    """CNC lathe (CETIM): 62 parts, a roughing and a finishing cut each.

    Cutting forces, a spindle signal and four accelerometers. Every signal
    is a file of its own with its own time column; they are put on the time
    grid of the first. The RMS files are computed from the vibration files
    and are not read.
    """
    signals = ("FX", "FY", "FZ", "AI1", "VIB_1", "VIB_2", "VIB_9", "VIB_11")
    for folder in sorted((public / "cetim_cnc_turning" / "data").glob("part_*/OP*")):
        series = {}
        for signal in signals:
            file = folder / f"{signal}_decimate.crv"
            if file.is_file():
                read = pd.read_csv(file, sep=";", skiprows=1, header=None)
                series[signal] = _numeric(read).dropna().to_numpy(dtype=np.float64)
        if len(series) < 2:
            continue
        grid = next(iter(series.values()))[:, 0]
        values = np.column_stack(
            [np.interp(grid, s[:, 0], s[:, 1]) for s in series.values()]
        )
        yield Stretch(
            "cnc_turning", f"{folder.parent.name}-{folder.name}", list(series), values
        )


def polito_bearing(public):
    """Bearing test rig of the Politecnico di Torino: the endurance test.

    A damaged bearing run for 223 hours; 66 recordings of 16 seconds from two
    accelerometers with three axes each, 51,200 values a second.
    """
    from scipy.io import loadmat

    folder = public / "polito_bearing_endurance" / "EnduranceTest"
    axes = [f"accelerometer {a} {x}" for a in (1, 2) for x in "xyz"]
    for file in sorted(folder.glob("E4A*.mat")):
        content = loadmat(file)
        values = next(v for k, v in content.items() if not k.startswith("__"))
        if values.ndim != 2 or values.shape[1] != len(axes):
            continue
        yield from spread_pieces(
            "polito_bearing",
            file.stem,
            axes,
            values.astype(np.float64),
            POLITO_PIECES,
        )


def battery_drive_cycles(public):
    """Li-ion cells driven through car driving cycles (Kollmeyer): two cell types.

    The tester records ten values a second; they are averaged to one a
    second, which is the pace of a driving cycle. Voltage, current, charge
    and cell temperature; energy and power follow from these and are not
    read. The chamber temperature is set, so it is a covariate only.
    """
    from scipy.io import loadmat

    fields = {
        "Voltage": "voltage",
        "Current": "current",
        "Ah": "charge",
        "Battery_Temp_degC": "cell temperature",
        "Chamber_Temp_degC": "chamber temperature",
    }
    for cell in ("kollmeyer_panasonic_18650pf", "kollmeyer_lg_hg2"):
        for file in sorted((public / cell).glob("*.mat")):
            try:
                content = loadmat(file, squeeze_me=True, struct_as_record=False)
            except (ValueError, NotImplementedError):
                continue
            meas = content.get("meas")
            if meas is None or any(not hasattr(meas, f) for f in (*fields, "Time")):
                continue
            seconds = np.atleast_1d(np.asarray(meas.Time, dtype=np.float64))
            columns = [
                np.atleast_1d(np.asarray(getattr(meas, f), dtype=np.float64))
                for f in fields
            ]
            if len(seconds) < 2 or any(len(c) != len(seconds) for c in columns):
                continue
            frame = pd.DataFrame(dict(zip(fields.values(), columns)))
            # One row a second; a second without a reading stays empty.
            second = np.floor(seconds - seconds[0]).astype(np.int64)
            grid = frame.groupby(second).mean()
            grid = grid.reindex(range(int(second.max()) + 1))
            yield from spread_pieces(
                "battery_drive_cycles",
                f"{cell.split('_', 1)[1]}/{file.stem}",
                list(fields.values()),
                grid.to_numpy(dtype=np.float64),
                DRIVE_CYCLE_PIECES,
                covariate_only=frozenset(("chamber temperature",)),
            )


class _PlainUnpickler(pickle.Unpickler):
    """Reads a pickle of lists, dictionaries and numbers; refuses anything else.

    A pickle can run code when it is loaded. The BatteryLife files need only
    two harmless numpy names, so every other name is refused.
    """

    ALLOWED = {
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Refused to load {module}.{name}")


def batterylife(public, folder, seconds):
    """One set of the BatteryLife collection: cells cycled until worn out.

    A file is one cell: for every cycle the time, current, voltage and the
    two charge counters. The cycles are joined and put on a grid of
    `seconds` (current and voltage as means, the counters as last values);
    a pause in the record ends a stretch. `BATTERYLIFE_PIECES` pieces are
    taken per cell, spread over its life.
    """
    means = {"current_in_A": "current", "voltage_in_V": "voltage"}
    lasts = {
        "charge_capacity_in_Ah": "charge put in",
        "discharge_capacity_in_Ah": "charge taken out",
    }
    channels = [*means.values(), *lasts.values()]
    source = "battery_" + folder.lower().replace("-", "_")
    for file in sorted((public / "batterylife_processed" / folder).glob("*.pkl")):
        with file.open("rb") as stream:
            cell = _PlainUnpickler(stream).load()
        columns = {name: [] for name in ("time_in_s", *means, *lasts)}
        for cycle in cell["cycle_data"]:
            rows = len(cycle["time_in_s"])
            if any(cycle.get(n) is None or len(cycle[n]) != rows for n in columns):
                continue
            for name in columns:
                columns[name].append(np.asarray(cycle[name], dtype=np.float64))
        del cell
        if not columns["time_in_s"]:
            continue
        frame = pd.DataFrame({n: np.concatenate(v) for n, v in columns.items()})
        frame = frame[np.isfinite(frame["time_in_s"])]
        row = (frame["time_in_s"] // seconds).astype(np.int64)
        grouped = frame.groupby(row, sort=True)
        grid = pd.concat(
            [grouped[list(means)].mean(), grouped[list(lasts)].last()], axis=1
        )
        values = grid.to_numpy(dtype=np.float64)
        breaks = np.flatnonzero(np.diff(grid.index.to_numpy()) > 1) + 1
        edges = [0, *breaks.tolist(), len(values)]
        whole = [
            (start + a, start + b)
            for start, stop in zip(edges[:-1], edges[1:])
            for a, b in pieces(stop - start)
        ]
        if len(whole) > BATTERYLIFE_PIECES:
            chosen = np.linspace(0, len(whole) - 1, BATTERYLIFE_PIECES)
            whole = [whole[i] for i in chosen.round().astype(int)]
        for start, stop in whole:
            yield Stretch(source, f"{file.stem}@{start}", channels, values[start:stop])


def _spread(whole, most):
    """At most `most` of the items, evenly spread."""
    if len(whole) <= most:
        return whole
    return [whole[i] for i in np.linspace(0, len(whole) - 1, most).round().astype(int)]


def _stretch_pieces(values, breaks):
    """(start, stop) of the pieces of the stretches that end before each break."""
    edges = [0, *np.flatnonzero(breaks).tolist(), len(values)]
    return [
        (start + a, start + b)
        for start, stop in zip(edges[:-1], edges[1:])
        for a, b in pieces(stop - start)
    ]


def mining_flotation(public):
    """Iron ore flotation plant: half a year of 23 readings every 20 seconds.

    Feeds, flows, the air flow and level of seven flotation columns, and the
    laboratory's hourly iron and silica contents (which stay the same for an
    hour). The file gives the hour only; rows within an hour are in order.
    """
    folder = public / "mining_flotation_plant"
    file = folder / "MiningProcess_Flotation_Plant_Database.csv"
    if not file.is_file():
        return
    frame = pd.read_csv(file, decimal=",", parse_dates=["date"])
    gap = frame["date"].diff().dt.total_seconds().to_numpy() > 3600
    values = _numeric(frame.drop(columns="date"))
    channels = list(values.columns)
    values = values.to_numpy(dtype=np.float64)
    for start, stop in _spread(_stretch_pieces(values, gap), FLOTATION_PIECES):
        yield Stretch(
            "mining_flotation", f"plant@{start}", channels, values[start:stop]
        )


def steel_energy(public):
    """Steel works (UCI): electricity use every 15 minutes for a year.

    The source's target is the energy used; reactive power, power factors and
    CO2 describe it. The time of day and the day's labels are not read.
    """
    file = public / "uci_steel_industry_energy" / "Steel_industry_data.csv"
    if not file.is_file():
        return
    frame = pd.read_csv(file)
    channels = [
        "Usage_kWh",
        "Lagging_Current_Reactive.Power_kVarh",
        "Leading_Current_Reactive_Power_kVarh",
        "CO2(tCO2)",
        "Lagging_Current_Power_Factor",
        "Leading_Current_Power_Factor",
    ]
    yield Stretch(
        "steel_energy",
        "year-2018",
        channels,
        _numeric(frame[channels]).to_numpy(dtype=np.float64),
        outcomes=("Usage_kWh",),
    )


def splitting_saw(public):
    """Industrial splitting saw: three wireless sensors over ten months.

    Blade temperature, motor current, and vibration with its own
    temperature, each every two to four minutes on its own clock, so every
    sensor is a recording of its own. A reading of -1 is "no reading"; a
    pause of more than half an hour ends a stretch.
    """
    sensors = {
        "Updated_Sensor A_IR Temperature_rawdata.csv": {"°C IR": "blade temperature"},
        "Updated_Sensor B_Power usage_rawdata.csv": {"A": "motor current"},
        "Updated_Sensor C_Vibration_rawdata.csv": {
            "g": "vibration",
            "°C": "sensor temperature",
        },
    }
    for name, columns in sensors.items():
        file = public / "splitting_saw_machine" / name
        if not file.is_file():
            continue
        frame = pd.read_csv(file)
        when = pd.to_datetime(frame["time"], errors="coerce", format="mixed")
        frame = frame[when.notna()].assign(when=when.dropna()).sort_values("when")
        gap = frame["when"].diff().dt.total_seconds().to_numpy() > 1800
        values = _numeric(frame[list(columns)]).to_numpy(dtype=np.float64).copy()
        values[values == -1] = np.nan
        for start, stop in _spread(_stretch_pieces(values, gap), SAW_PIECES):
            yield Stretch(
                "splitting_saw",
                f"{list(columns.values())[0]}@{start}",
                list(columns.values()),
                values[start:stop],
            )


def district_heating(public):
    """District heating substations (PreDist): 93 buildings, every 10 minutes.

    Supply and return temperatures, flow, heat power and the heat meter on
    the network side and the building side. Setpoints are covariates only;
    modes and states that are words are not read.
    """
    folder = public / "predist_district_heating"
    for file in sorted(folder.glob("**/operational_data/substation_*.csv")):
        with file.open(encoding="utf-8", errors="replace") as stream:
            separator = ";" if ";" in stream.readline() else ","
        frame = pd.read_csv(file, sep=separator, low_memory=False)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
        gap = frame["timestamp"].diff().dt.total_seconds().to_numpy() > 600
        values = _numeric(frame.drop(columns="timestamp"))
        channels = list(values.columns)
        commanded = frozenset(c for c in channels if "setpoint" in c or "mode" in c)
        values = values.to_numpy(dtype=np.float64)
        maker = file.parent.parent.name.replace(" ", "")
        for start, stop in _spread(_stretch_pieces(values, gap), HEATING_PIECES):
            yield Stretch(
                "district_heating",
                f"{maker}-{file.stem}@{start}",
                channels,
                values[start:stop],
                covariate_only=commanded,
            )


def wind_turbine_scada(public):
    """Two wind turbines (CAICT competition): 26 readings every 7 to 10 seconds.

    Wind, power, pitch and yaw, temperatures and tower acceleration, scaled
    by the publisher. The file's clock shows minutes only, so a new stretch
    starts where it jumps by more than two minutes.
    """
    for file in sorted((public / "caict_wind_turbine_scada").glob("*_data*.csv")):
        frame = pd.read_csv(file)
        when = pd.to_datetime(frame["time"], errors="coerce")
        gap = when.diff().dt.total_seconds().to_numpy() > 120
        values = _numeric(frame.drop(columns=["time", "group"], errors="ignore"))
        channels = list(values.columns)
        values = values.to_numpy(dtype=np.float64)
        turbine = file.name.split("_")[0]
        for start, stop in _spread(_stretch_pieces(values, gap), WIND_SCADA_PIECES):
            yield Stretch(
                "wind_turbine_scada",
                f"turbine-{turbine}@{start}",
                channels,
                values[start:stop],
            )


def gas_sensor_array(public):
    """Sixteen chemical gas sensors in changing gas mixtures (UCI), 12 hours each.

    Recorded a hundred times a second; the sensors answer over seconds, so
    the readings are averaged to one a second. The two gas concentrations
    are what the experimenters set: covariates only.
    """
    folder = public / "uci_gas_sensor_dynamic_mixtures"
    for file in sorted(folder.glob("ethylene_*.txt")):
        frame = pd.read_csv(file, sep=r"\s+", skiprows=1, header=None, dtype=np.float64)
        other = "CO" if "CO" in file.stem else "methane"
        channels = [
            f"{other} set",
            "ethylene set",
            *(f"sensor {n}" for n in range(1, 17)),
        ]
        grid = frame.iloc[:, 1:19].groupby(np.floor(frame[0]).astype(np.int64)).mean()
        yield Stretch(
            "gas_sensor_array",
            file.stem,
            channels,
            grid.to_numpy(dtype=np.float64),
            covariate_only=frozenset(channels[:2]),
        )


def milling(public):
    """CNC mill cutting wax blocks (University of Michigan): 18 short experiments.

    Ten readings a second from the drives of the three axes and the spindle.
    What the controller commands (the `Command` columns, the feed rate and
    the program's step) are covariates only; the label of the machining step
    is not read.
    """
    folder = public / "university_of_michigan_milling"
    for file in sorted(folder.glob("experiment_*.csv")):
        frame = pd.read_csv(file).drop(columns="Machining_Process", errors="ignore")
        frame = _numeric(frame)
        channels = list(frame.columns)
        commanded = frozenset(
            c for c in channels if "Command" in c or c.startswith("M1_")
        )
        yield Stretch(
            "milling",
            file.stem,
            channels,
            frame.to_numpy(dtype=np.float64),
            covariate_only=commanded,
        )


def hydraulic(public):
    """Hydraulic test rig (UCI): 2,205 load cycles of 60 seconds, end to end.

    A file holds one sensor, a row per cycle; the cycles followed each other,
    so a sensor is one long recording. Every sensor is used once: the eight
    recorded once a second as they are, the nine faster ones (two at 10 Hz,
    seven at 100 Hz) at ten values a second, the 100 Hz ones as means of ten.
    A load cycle is then 600 rows, so a table holds more than three of them;
    at 100 Hz it would hold a third of one. The condition labels
    (`profile.txt`) are not read.
    """
    folder = public / "UCI_condition_monitoring_of_hydraulic_systems"
    if not folder.is_dir():
        return

    def sensor(name, per_cycle):
        values = np.loadtxt(folder / f"{name}.txt", dtype=np.float64)
        factor = values.shape[1] // per_cycle
        return values.reshape(len(values), per_cycle, factor).mean(axis=2).ravel()

    for rate, per_cycle, names in (
        ("1hz", 60, HYDRAULIC_SLOW),
        ("10hz", 600, HYDRAULIC_FAST),
    ):
        yield Stretch(
            "hydraulic",
            rate,
            list(names),
            np.column_stack([sensor(name, per_cycle) for name in names]),
        )


def tennessee_eastman(public):
    """Tennessee Eastman process simulations (Rieth et al.): a selection of runs.

    The four files hold 21,000 simulated runs of one plant, which would be
    most of a collection. `TEP_RUNS` runs are taken of normal operation and
    of each of the twenty faults, from each file. The eleven `xmv` columns
    are what the controllers set, so they are covariates only.
    """
    import pyreadr

    for name, runs in TEP_RUNS.items():
        file = public / f"{name}.RData"
        if not file.is_file():
            continue
        (frame,) = pyreadr.read_r(str(file)).values()
        frame = frame[frame["simulationRun"] <= runs]
        channels = [c for c in frame.columns if c.startswith(("xmeas_", "xmv_"))]
        settings = frozenset(c for c in channels if c.startswith("xmv_"))
        for (fault, run), part in frame.groupby(["faultNumber", "simulationRun"]):
            part = _numeric(part.sort_values("sample")[channels])
            yield Stretch(
                "tennessee_eastman",
                f"{name}-fault{int(fault):02d}-run{int(run):03d}",
                channels,
                part.to_numpy(dtype=np.float64),
                covariate_only=settings,
            )
        del frame


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def window_shift(before, after, hints=()):
    """How many rows `after` starts later than `before`, or None.

    Both map channel -> values. The shift has to hold for every channel, as
    one channel may be constant where another is not. `hints` are tried
    first; after them the smallest shift that fits is taken.
    """
    channels = [c for c in before if c in after]
    if not channels:
        return None
    length = len(before[channels[0]])

    def fits(shift):
        overlap = length - shift
        if not 0 < shift < length or overlap >= len(after[channels[0]]):
            return False
        return all(_same(before[c][shift:], after[c][:overlap]) for c in channels)

    for shift in hints:
        if shift and fits(shift):
            return shift
    # Candidates from the channel that varies most at the start of `after`.
    lead = max(
        channels, key=lambda c: np.nanstd(after[c][:256]) if len(after[c]) else 0
    )
    first = after[lead][0]
    row = before[lead]
    candidates = np.flatnonzero(np.isnan(row) if np.isnan(first) else row == first)
    for shift in candidates:
        if fits(int(shift)):
            return int(shift)
    return None


def joined_windows(windows, hints=()):
    """Stretches put back together from the windows of one series, in order.

    `windows` yields channel -> values (a window's history followed by its
    target). Returns a list of channel -> values, one per unbroken stretch.
    """
    stretches, pieces, last, shift = [], None, None, None

    def close():
        if pieces:
            stretches.append({c: np.concatenate(p) for c, p in pieces.items()})

    for window in windows:
        found = None
        if last is not None and set(window) == set(last):
            found = window_shift(last, window, (shift, *hints))
        if found is None:
            close()
            pieces = {c: [v] for c, v in window.items()}
        else:
            shift = found
            for c, v in window.items():
                pieces[c].append(v[len(last[c]) - found :])
        last = window
    close()
    return stretches


def _read_windows(file):
    """Yield (instance, covariate channels, windows) of an IND-Eval task file."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(file)
    names = parquet.schema_arrow.names
    identity = next(n for n in ("instance_id", "source_instance") if n in names)
    columns = [identity, "channel", "window", "context", "target"]
    columns += ["role"] if "role" in names else []
    current, windows, window, number, covariates = None, [], {}, None, set()
    for batch in parquet.iter_batches(batch_size=64, columns=columns):
        plain = {n: batch.column(n).to_pylist() for n in columns[:3] + columns[5:]}
        lists = {}
        for name in ("context", "target"):
            column = batch.column(name)
            values = column.values.to_numpy(zero_copy_only=False)
            offsets = column.offsets.to_numpy()
            lists[name] = [
                values[offsets[i] : offsets[i + 1]] for i in range(len(column))
            ]
        for i in range(batch.num_rows):
            instance = plain[identity][i]
            if instance != current or plain["window"][i] != number:
                if window:
                    windows.append(window)
                window, number = {}, plain["window"][i]
            if instance != current:
                if windows:
                    yield current, frozenset(covariates), windows
                current, windows, covariates = instance, [], set()
            channel = plain["channel"][i]
            window[channel] = np.concatenate(
                [lists["context"][i], lists["target"][i]]
            ).astype(np.float64)
            if plain.get("role", ["target"] * batch.num_rows)[i] == "covariate":
                covariates.add(channel)
    if window:
        windows.append(window)
    if windows:
        yield current, frozenset(covariates), windows


def _forecast_length(file):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(file)
    if "prediction_length" not in parquet.schema_arrow.names:
        return None
    first = next(parquet.iter_batches(batch_size=1, columns=["prediction_length"]))
    return int(first.column(0)[0].as_py())


def ind_eval(folder, source, prefix=None):
    """One IND-Eval source: every series once, from its longest reconstruction."""
    tasks = {}
    for file in sorted((folder / source).glob("*.parquet")):
        task, _, term = file.stem.rpartition("_")
        if term in TERMS and (prefix is None or task == prefix):
            tasks.setdefault(task, {})[term] = file
    for task, files in tasks.items():
        best = {}  # instance -> (rows, covariate channels, stretches)
        for term in TERMS:
            if term not in files:
                continue
            # Consecutive windows usually start one forecast length apart.
            hints = (_forecast_length(files[term]), 512, 1024, 2048)
            for instance, covariates, windows in _read_windows(files[term]):
                stretches = joined_windows(windows, hints)
                rows = sum(len(next(iter(s.values()))) for s in stretches)
                if instance not in best or rows > best[instance][0]:
                    best[instance] = (rows, covariates, stretches)
        for instance, (_, covariates, stretches) in best.items():
            for number, stretch in enumerate(stretches):
                channels = list(stretch)
                yield Stretch(
                    source,
                    f"{instance}#{number}" if len(stretches) > 1 else str(instance),
                    channels,
                    np.column_stack([stretch[c] for c in channels]),
                    covariate_only=covariates,
                )


def sources(public=None, ind_eval_folder=None, caster_folder=None):
    """Name -> function that yields the stretches of a source."""
    public = Path(public or ROOT / PUBLIC)
    ind = Path(ind_eval_folder or ROOT / IND_EVAL)
    available = {
        "kelmarsh": lambda: kelmarsh(public),
        "metropt3": lambda: metropt3(public),
        "ett": lambda: ett(public),
        "batadal": lambda: batadal(public),
        "caster": lambda: caster(Path(caster_folder or ROOT / CASTER)),
        "tennessee_eastman": lambda: tennessee_eastman(public),
        "boiler": lambda: boiler(public),
        "battery": lambda: battery(public),
        "hydraulic": lambda: hydraulic(public),
        "cwru_bearing": lambda: cwru_bearing(public),
        "triaxial_bearing": lambda: triaxial_bearing(public),
        "battery_cycling": lambda: battery_cycling(public),
        "milling": lambda: milling(public),
        "marine_engine": lambda: marine_engine(public),
        "mining_flotation": lambda: mining_flotation(public),
        "steel_energy": lambda: steel_energy(public),
        "splitting_saw": lambda: splitting_saw(public),
        "district_heating": lambda: district_heating(public),
        "wind_turbine_scada": lambda: wind_turbine_scada(public),
        "gas_sensor_array": lambda: gas_sensor_array(public),
        "refinery_compressor": lambda: refinery_compressor(public),
        "gas_turbine": lambda: gas_turbine(public),
        "filter_clogging": lambda: filter_clogging(public),
        "rolling_mill": lambda: rolling_mill(public),
        "production_plant": lambda: production_plant(public),
        "motor_temperature": lambda: motor_temperature(public),
        "obd_driving": lambda: obd_driving(public),
        "cnc_turning": lambda: cnc_turning(public),
        "polito_bearing": lambda: polito_bearing(public),
        "battery_drive_cycles": lambda: battery_drive_cycles(public),
        **{
            "battery_" + folder.lower().replace("-", "_"): (
                lambda f=folder, s=seconds: batterylife(public, f, s)
            )
            for folder, seconds in BATTERYLIFE_SETS.items()
        },
    }
    for source, prefix in IND_EVAL_TASKS.items():
        available[source] = lambda s=source, p=prefix: ind_eval(ind, s, p)
    return available


def pieces(rows):
    """(start, stop) of consecutive, about equally long pieces of at most MAX_ROWS."""
    if rows < MIN_ROWS:
        return []
    count = -(-rows // MAX_ROWS)
    edges = np.linspace(0, rows, count + 1).round().astype(int)
    return list(zip(edges[:-1], edges[1:]))


def _varies(values):
    present = values[np.isfinite(values)]
    if not len(present):
        return False
    # The generator's own rule for an outcome that is not a flat line.
    return np.ptp(present) > 1e-5 * max(1.0, abs(float(np.median(present))))


def deal(stretch, values, rng):
    """Deal the channels of a piece into tables: [(outcome, [covariates])]."""
    present = np.isfinite(values).mean(axis=0)
    usable = [
        i
        for i in range(values.shape[1])
        if present[i] >= MIN_COVARIATE_PRESENT and _varies(values[:, i])
    ]
    allowed = (
        set(stretch.outcomes)
        if stretch.outcomes is not None
        else set(stretch.channels) - stretch.covariate_only
    )
    outcomes = [
        i
        for i in usable
        if stretch.channels[i] in allowed and present[i] >= MIN_OUTCOME_PRESENT
    ]
    others = [i for i in usable if i not in outcomes]
    if not outcomes:
        return []
    if stretch.outcomes is not None:
        # The source names the outcome: everything else describes it.
        rest = [i for i in usable if i not in outcomes]
        rng.shuffle(rest)
        return [(i, sorted(rest[:MAX_COVARIATES])) for i in outcomes[:1]]
    order = list(rng.permutation(outcomes))
    tables = []
    while order:
        size = int(rng.integers(1, MAX_COVARIATES + 1)) if len(order) > 1 else 0
        tables.append(
            (order.pop(), [order.pop() for _ in range(min(size, len(order)))])
        )
    # Channels that are never an outcome go where there is room.
    rng.shuffle(others)
    for channel in others:
        room = [t for t in tables if len(t[1]) < MAX_COVARIATES]
        if not room:
            break
        room[int(rng.integers(len(room)))][1].append(channel)
    return [(outcome, sorted(covariates)) for outcome, covariates in tables]


def table_frame(values, outcome, covariates):
    frame = {"time_index": np.arange(len(values), dtype=np.int64)}
    frame["outcome"] = values[:, outcome]
    for number, channel in enumerate(covariates, 1):
        frame[f"covariate_{number:02d}"] = values[:, channel]
    return pd.DataFrame(frame)


def _commit():
    try:
        return subprocess.run(  # nosec B603 B607
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collection_directory(name):
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(f"Not a usable collection name: {name!r}")
    return ROOT / OUTPUT / name


def load_collection(name):
    """The summary of a finished collection."""
    directory = collection_directory(name)
    path = directory / SUMMARY
    if not path.is_file():
        raise FileNotFoundError(
            f"No finished collection of real tables named {name!r} in {directory}. "
            f"Make it with: python src/01_data_generation/real_data_tables.py "
            f"--name {name}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def build(name, chosen=None, *, seed=0, readers=None, progress=print):
    """Write the collection `name` from the chosen sources (all by default)."""
    directory = collection_directory(name)
    readers = readers or sources()
    chosen = list(chosen or readers)
    unknown = sorted(set(chosen) - set(readers))
    if unknown:
        raise ValueError(f"Unknown sources {unknown}; known: {sorted(readers)}")
    directory.mkdir(parents=True)  # fails if the collection already exists
    tables_directory = directory / "tables"
    tables_directory.mkdir()
    started = perf_counter()
    records, seen, repeated = [], set(), 0
    for source in chosen:
        count = stretches = 0
        for stretch in readers[source]():
            stretches += 1
            key = zlib.crc32(f"{source}/{stretch.name}".encode())
            for piece, (start, stop) in enumerate(pieces(len(stretch.values))):
                values = stretch.values[start:stop]
                rng = np.random.default_rng([seed, key, piece])
                for outcome, covariates in deal(stretch, values, rng):
                    frame = table_frame(values, outcome, covariates)
                    mark = hashlib.sha256(
                        np.ascontiguousarray(frame.iloc[:, 1:].to_numpy()).tobytes()
                    ).hexdigest()
                    if mark in seen:
                        repeated += 1
                        continue
                    seen.add(mark)
                    table = f"table_real_{source}_{count:06d}"
                    folder = tables_directory / table
                    folder.mkdir()
                    frame.to_parquet(
                        folder / "data.parquet",
                        engine="pyarrow",
                        index=False,
                        compression="zstd",
                    )
                    with (folder / "data.parquet").open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    records.append(
                        {
                            "table": table,
                            "source": source,
                            "stretch": stretch.name,
                            "first_row": int(start),
                            "rows": int(stop - start),
                            "outcome": stretch.channels[outcome],
                            "covariates": json.dumps(
                                [stretch.channels[c] for c in covariates]
                            ),
                            "sha256": digest,
                        }
                    )
                    count += 1
        progress(f"{source}: {stretches:,} stretches, {count:,} tables")
    if not records:
        raise RuntimeError(f"No tables were made; the empty collection is {directory}")
    frame = pd.DataFrame(records)
    frame.to_parquet(directory / "tables.parquet", index=False)
    summary = {
        "schema": 1,
        "name": name,
        "seed": seed,
        "sources": chosen,
        "tables": len(frame),
        "tables_by_source": frame.source.value_counts().to_dict(),
        "rows": int(frame.rows.sum()),
        "identical_tables_left_out": repeated,
        "covariates_per_table": dict(
            sorted(Counter(str(len(json.loads(c))) for c in frame.covariates).items())
        ),
        # What a set that uses the collection is tied to.
        "sha256": hashlib.sha256("".join(sorted(frame.sha256)).encode()).hexdigest(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": perf_counter() - started,
        "commit": _commit(),
        "table_list": "tables.parquet",
    }
    (directory / SUMMARY).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True, help="name of the new collection")
    parser.add_argument(
        "--sources",
        nargs="+",
        help=f"sources to use (default: all): {', '.join(sources())}",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--restricted-licences",
        action="store_true",
        help="also use the sources under a share-alike or no-derivatives "
        "licence: " + ", ".join(RESTRICTED_LICENCES),
    )
    args = parser.parse_args()
    chosen = args.sources
    if chosen is None and not args.restricted_licences:
        chosen = [name for name in sources() if name not in RESTRICTED_LICENCES]
    summary = build(args.name, chosen, seed=args.seed)
    print(json.dumps(summary, indent=2))
    print(f"Collection: {collection_directory(args.name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
