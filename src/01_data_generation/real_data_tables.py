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
import io
import itertools
import json
import pickle  # nosec B403
import re
import subprocess  # nosec B404
import sys
import warnings
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from pandas.compat import pickle_compat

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
# Larger datasets (up to 10 GB to download), added later on 2026-12-02. The
# numbers are chosen so that one dataset gives a few thousand tables at most.
VESSEL_PIECES = 200  # per fatigue test of a composite pressure vessel
VESSEL_CYCLE_ROWS = 120  # 600 values a second, five pressure cycles a second
VESSEL_CYCLING_BAR = 100.0  # the pressure swings by more while a test runs
VESSEL_NO_READING = 1e6
END_MILL_BLOCKS = 100  # of 8,192 values, per tool and accelerometer
WELDING_PIECES = 24  # per weld seam
METROPT2_PIECES = 50  # per million rows (11.5 days) of the recording
AVENTA_PIECES = 25  # per million rows of the wind turbine's recording
BESS_WINDOWS = 25  # read of the recording of one battery storage system
BESS_PIECES = 200  # per battery storage system
PACK_PIECES = 30  # per battery cell or pack
KAIST_PIECES = 16  # per hourly recording of the bearing
KAIST_WINDOW_ROWS = 2560  # a tenth of a second
FERROSILICON_PIECES = 120  # of the vibration of one day
FERROSILICON_RUNNING = 5.0  # the vibration is stronger while the machine runs
FUEL_CELL_PIECES = 5  # per cycle (14 hours) of the endurance run
FUEL_CELL_NOT_SENSORS = ("Zeit", "NotAus", "seq_sts")
CRYOGENICS_PIECES = 15  # per period and part of the plant
NMC_SECONDS = 10  # one row of a pouch cell's recording
NMC_PIECES = 40  # per two million rows of a pouch cell's recording
PENMANSHIEL_PIECES = 2  # per file (a turbine in a year) of the wind farm
TURBINE_CHUNK_ROWS = 20_000  # rows of a wind farm file read at a time
# Datasets added on 2026-12-07.
TELEMETRY_VALUES = 10  # fewer different values in a piece: a state, not a reading
BUILDING_PIECES = 2  # per building, of its two years of hourly meter readings
BUILDING_WEATHER = ("airTemperature", "dewTemperature", "windSpeed")
ESA_STEPS = (30, 600, 10800)  # seconds: the grids an ESA satellite is put on
ESA_PIECES = 12  # per grid, spread over the years of the mission
MEX_PIECES = 120  # of the seven and a half years of Mars Express
MEX_STEP_MS = 300_000  # a row every five minutes
ROBOT_MILLING_FIGURES = ("7", "9", "11")  # the files that are recordings over time
IGBT_THERMAL_PIECES = 30  # per transistor, of its temperatures (two values a second)
IGBT_ELECTRIC_PIECES = 12  # per transistor, of voltage and current (50 values a second)
IGBT_CYCLE_SECONDS = 8.0  # six seconds on, two off
IGBT_ON_AMPERES = 17.5  # half of the 35 A a transistor carries while it is on
# The control's readings of a drive of the milling machine, and what the
# programme asks of an axis (covariates only).
CNC_READINGS = re.compile(
    r"smoothed|temperature|_feed$|-axis_position_error$|^Spindle_speed$", re.I
)
CNC_SETTINGS = re.compile(r"-axis_position_MCS$")
PADERBORN_PAUSE = 60.0  # seconds; the rig takes a snapshot every 12 to 23
HANNOVER_FILE = re.compile(r"M(\d+)T(\d+)R(\d+)C(\d+)VB(\d+)\.h5")
HANNOVER_RUNS = 40  # per tool, of its runs as the machine control recorded them
HANNOVER_FORCE_RUNS = 20  # per tool, of its runs as the dynamometer recorded them
HANNOVER_FORCE_PIECES = 3  # per such run, from the part in which the tool cuts
MEX_READ = ("@influx", "@ftl")  # sunlight on the sides, pointing flags
# Datasets added on 2026-12-11.
TEMPEST_SECONDS = (
    60  # one row of the 280 Ah cell's recording (at rest it is read once a minute)
)
TEMPEST_PIECES = 80  # of its 114 days
LI_PLATING_SECONDS = 30  # one row of a coin cell's recording
LI_PLATING_PIECES = 10  # per coin cell, of its month on the rig
UPM_PIECES = 6  # per run of the bearing test bench (1.2 million values)
REBELION_SESSIONS = 6  # per cell, of its sessions on the rig
REBELION_PIECES = 2  # per session
UCONN_SECONDS = 10  # one row of a cell's recording
UCONN_PARTS = 2  # files per cell
UCONN_PIECES = 6  # per file
FMOC_TICK = 1e-7  # seconds per unit of the acoustic emission clock
FMOC_PIECES = 8  # per specimen, of its test by the second
FMOC_FAST_PIECES = 3  # per specimen, of the rig signals as recorded
# Sources added on 2026-12-13 (collection real_add_v2). Small numbers on
# purpose: many sources with a few hundred tables each, not a few large ones.
RZESZOW_VIBRATION_PIECES = 2  # per milling cycle, of the accelerometers (25 kHz)
RZESZOW_CURRENT_EVERY = (
    100  # of the 2 ms current readings; the clamps update about every 0.2 s
)
FORCE_CUTS = 20  # per tool, of its cuts read as recorded
FORCE_PIECES = 2  # per such cut
DFOS_POINTS = 12  # of the 1,649 places along the optical fibre
SUPERCAP_ROWS = 2000  # a discharge curve is put on a grid of about this many rows
FUEL_CELL_STACK_PIECES = 40  # per campaign, of the readings by the second
FUEL_CELL_STACK_SECONDS = 2  # per row of the fast view (the log is not quite regular)
FUEL_CELL_STACK_MINUTES = 60  # seconds per row of the slow view
DLR_PIECES = 6  # per recording of an axial bearing (30 s at 25.6 kHz)
ORC_SPEED_PIECES = 6  # of the speed log of the turbogenerator
ENGINE_BEARING_FILES = 150  # of the engine bearing logs (134 CSV files)
DGEN_PIECES = 12  # per recording of the turbofan and kind of sensor (40 s at 40.96 kHz)
SCREW_RUNS = 60  # per scenario of the screw driving data, of its 2,000 to 12,500 runs
HEATING_PIECES = 12  # of the machine tool's drive readings by the second (25 hours)
HEATING_SECONDS = 30  # per row of the slow view of the machine tool warming up
HUST_BEARING_PIECES = 3  # per recording of a HUST bearing (10 s at 51.2 kHz)
OTTAWA_PIECES = 4  # per recording of an Ottawa bearing (10 s at 200 kHz)
XJTU_SNAPSHOTS = 8  # per XJTU-SY bearing, of its minute-by-minute vibration snapshots
XJTU_PIECES = 2  # per such snapshot (1.28 s at 25.6 kHz)
ICNC_BURSTS = 60  # per i-CNC test, of its bursts of 4,096 values (10 kHz)
TROCHOIDAL_PIECES = (
    10  # per force log of the trochoidal milling tests (115 s at 25 kHz)
)
GENERATOR_FILES = 30  # per generator set-up, of its 600 to 3,300 recordings
FORKLIFT_PIECES = 12  # per ageing round of a forklift cell, on the fast grid
FORKLIFT_SECONDS = 5  # per row of the fast view of the forklift cells
FORKLIFT_HOLD = (
    1000  # seconds a reading of the forklift log is held when no row follows
)
REDOX_SECONDS = 20  # per row of a redox flow cell (logged every 2 s for 40 hours)
BAYREUTH_SECONDS = 60  # per row of the ageing log of a Bayreuth cell (17 days)
BAYREUTH_PIECES = 4  # per Bayreuth cell, spread over its ageing test
BLADE_PIECES = 30  # of the blade fatigue test as recorded (12 million readings)
BLADE_CYCLES = 1000  # load cycles per row of the slow view of the blade
HUST_LFP_STRETCHES = 4  # per HUST cell, spread over its life
HUST_LFP_CYCLES = 3  # consecutive cycles per such stretch (about 1,900 rows)
AUTOBASS_PIECES = 6  # per AutoBASS coin cell, spread over its test (a row every 10 s)
# Sources added later on 2026-12-13 (collection real_add_v3); batteries at about 150 tables each.
SIC_FAST_PIECES = 12  # of the 50 us log of the SiC traction converter (5 s)
KAIST_PIECES = 10  # per KAIST run and kind of sensor, as recorded
KAIST_WINDOW = 0.1  # seconds per row of the slow view of a KAIST run
ISU_SECONDS = 10  # per row of an ISU-ILCC reference discharge (C/5, about 5 hours)
CFRP_TUBE_PIECES = 6  # per peak-valley log of a CFRP tube, as recorded
CFRP_TUBE_CYCLES = 100  # load cycles per row of the slow view of a CFRP tube
LAMB_WAVEFORMS = 30  # per archive of the CFRP Lamb wave recordings
LAMB_CHAMBER_PIECES = 6  # of the climate chamber log of the Lamb wave tests
BLADE_WAVE_FREQUENCIES = (
    "60kHz",
    "100kHz",
)  # of the averaged guided waves through the blade
BLADE_WAVEFORMS = 30  # per frequency, spread over the fatigue test
SECOND_LIFE_CELLS = 30  # of the 86 second-life cells
SECOND_LIFE_PIECES = 3  # per second-life cell, as logged
OFFENBURG_PIECES = 2  # per check-up test of an Offenburg cell
WATER_TANK_MEASUREMENTS = 60  # of the 120 measurements of the water tank
WATER_TANK_PIECES = 2  # per such measurement (45,333 values at 5 MHz)
ZEMA_CYCLES = 30  # of the 4,766 working cycles of the ZeMA cylinder, as recorded
PANASONIC_TESTS = 10  # per Panasonic cell, spread over its life
PANASONIC_PIECES = 2  # per such test, as logged
GRIPPER_PIECES = 3  # per one-hour session of a gripper, as recorded
GRIPPER_SECONDS = 60  # per row of the life view of a gripper
# Partial discharge of paper insulation: the features read per window. Left
# out: the life labels, and features that are another one in different units
# (energy and rms next to the variance, statistics of a Fourier transform).
INSULATION_FEATURES = (
    ("DischargeCount", "PhaseModAmplitude")
    + tuple(
        f"{quantity}_{statistic}"
        for quantity in ("PD_amp", "phase", "freq_MHz", "eq_time_ns")
        for statistic in ("mean", "median", "var", "kurtosis", "crest", "entropy")
    )
    + (
        "PD_amp_max",
        "PRPD_Entropy",
        "PRPD_Density",
        "PRPD_Max_Count",
        "PRPD_Phase_Skew",
        "PRPD_Phase_Kurt",
        "Wav_Total_Energy",
        "Wav_Energy_Entropy",
        "EqFreqSlope",
        "EqFreqCorr",
    )
)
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


def _turbine_file(file):
    """(channels, values) of a turbine file of the Kelmarsh and Penmanshiel wind farms."""
    with file.open(encoding="utf-8", errors="replace") as stream:
        skip = next(
            i for i, line in enumerate(stream) if line.startswith("# Date and time")
        )
    header = list(pd.read_csv(file, skiprows=skip, nrows=0).columns)
    keep = [c for c in header[1:] if not KELMARSH_EXCLUDED.search(c)]
    # Read a part at a time, and only the columns that are used. The
    # Penmanshiel files of 2023 and 2024 are 3.6 GB each: the publisher's
    # export starts over from 1 January about every four days, and all but
    # one of the up to 90 rows of a moment are empty. An empty row of a
    # moment that was there before is dropped while reading.
    stamps, parts, latest = [], [], np.datetime64("NaT", "ns")
    for part in pd.read_csv(
        file,
        skiprows=skip,
        usecols=[header[0], *keep],
        chunksize=TURBINE_CHUNK_ROWS,
        low_memory=False,
    ):
        when = pd.to_datetime(part[header[0]], errors="coerce").to_numpy()
        values = _numeric(part[keep]).to_numpy(dtype=np.float64)
        # NaT compares as false, so the first row and unreadable times stay.
        before = np.fmax.accumulate(np.r_[latest, when])
        again = when <= before[:-1]
        latest = before[-1]
        wanted = ~again | np.isfinite(values).any(axis=1)
        stamps.append(when[wanted])
        parts.append(values[wanted])
    when, values = np.concatenate(stamps), np.concatenate(parts)
    if len(when) > 1 and (np.diff(when) <= np.timedelta64(0, "ns")).any():
        # Of the rows of one moment, the one with the most readings; in time order.
        order = np.lexsort((-np.isfinite(values).sum(axis=1), when))
        first = np.r_[True, when[order][1:] != when[order][:-1]]
        values = values[order[first]]
    return keep, values


def kelmarsh(public):
    """Kelmarsh wind farm: every turbine file of every downloaded year."""
    for file in sorted(public.glob("Kelmarsh_SCADA_*/Turbine_Data_*.csv")):
        channels, values = _turbine_file(file)
        yield Stretch("kelmarsh", file.stem, channels, values)


def penmanshiel(public):
    """Penmanshiel wind farm: 14 turbines, 2016 to 2024, every 10 minutes.

    The sister farm of Kelmarsh (same owner, other turbines), in the same
    file format. A few pieces of every turbine and year, evenly spread.
    """
    folder = public / "penmanshiel_wind_farm"
    for file in sorted(folder.glob("**/Turbine_Data_Penmanshiel_*.csv")):
        channels, values = _turbine_file(file)
        yield from spread_pieces(
            "penmanshiel", file.stem, channels, values, PENMANSHIEL_PIECES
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


def _spans(values):
    """Highest minus lowest of the values that are there (0 if none is)."""
    present = values[np.isfinite(values)]
    return float(np.ptp(present)) if len(present) else 0.0


def insulation_discharge(public):
    """Paper insulation under high voltage until it breaks down (TU Delft).

    32 specimens; partial discharge pulses were recorded about every 16
    seconds and each recording was split into five windows. A row is one
    window, described by statistics of its pulses.
    """
    folder = public / "insulation_partial_discharge"
    for file in sorted(folder.glob("**/train_cond*/AD_PD*.csv")):
        frame = pd.read_csv(file, usecols=list(INSULATION_FEATURES))
        yield Stretch(
            "insulation_discharge",
            file.stem,
            list(INSULATION_FEATURES),
            _numeric(frame[list(INSULATION_FEATURES)]).to_numpy(dtype=np.float64),
        )


def composite_vessel(public):
    """Carbon-fibre pressure vessels in fatigue tests: 600 values a second.

    The pressure goes up and down five times a second until the vessel
    fails; strain along and around the vessel and its temperature follow.
    The pressure is what the test stand applies: a covariate only. Pieces
    in which the stand is not cycling are left out. A second, slow view of
    each test has one row per pressure cycle (120 values): the highest and
    lowest strain of the cycle and its highest temperature, over the
    vessel's life.
    """
    channels = ["axial strain", "hoop strain", "pressure", "temperature"]
    cycle = VESSEL_CYCLE_ROWS
    for file in sorted((public / "cfrp_vessel_fatigue").glob("test_*.csv")):
        frame = pd.read_csv(file, skiprows=[1], dtype=np.float64)
        values = frame[["StrainGauge0", "StrainGauge90", "Pressure", "Temp"]]
        values = values.to_numpy(dtype=np.float64)
        # A gauge that has come off reads ten million.
        values[np.abs(values) > VESSEL_NO_READING] = np.nan
        running = [
            (start, stop)
            for start, stop in pieces(len(values))
            if _spans(values[start:stop, 2]) > VESSEL_CYCLING_BAR
        ]
        for start, stop in _spread(running, VESSEL_PIECES):
            yield Stretch(
                "composite_vessel",
                f"{file.stem}@{start}",
                channels,
                values[start:stop],
                covariate_only=frozenset({"pressure"}),
            )
        if not running:
            continue
        first, last = running[0][0], running[-1][1]
        cycles = values[first : first + (last - first) // cycle * cycle]
        cycles = cycles.reshape(-1, cycle, 4)
        yield Stretch(
            "composite_vessel",
            f"{file.stem}-per-cycle",
            [
                "highest axial strain",
                "lowest axial strain",
                "highest hoop strain",
                "lowest hoop strain",
                "temperature",
            ],
            np.column_stack(
                [
                    np.fmax.reduce(cycles[:, :, 0], axis=1),
                    np.fmin.reduce(cycles[:, :, 0], axis=1),
                    np.fmax.reduce(cycles[:, :, 1], axis=1),
                    np.fmin.reduce(cycles[:, :, 1], axis=1),
                    np.fmax.reduce(cycles[:, :, 3], axis=1),
                ]
            ),
        )


def end_mill_wear(public):
    """Three end mills wearing on a desktop CNC router: vibration at 64 kHz.

    Each file is a MATLAB table of some 12,000 blocks of 8,192 values (an
    eighth of a second, about one a second) from two accelerometers that
    were read in turn. Some blocks, evenly spread over the tool's life, are
    read as they are; a slow view has one row per block: how strong the
    vibration of each accelerometer was, over the four hours of cutting.
    """
    import h5py
    from scipy.stats import kurtosis

    for file in sorted(
        (public / "end_mill_wear_vibration").glob("raw_tool*/dataTable_t*.mat")
    ):
        tool = file.stem.rsplit("_", 1)[1]
        with h5py.File(file, "r") as content:
            # The table's cells are timetables in MATLAB's object store, in
            # the order of the table: all blocks of one accelerometer, then
            # all of the other.
            blocks = {"data1": [], "data2": []}
            for reference in content["#subsystem#/MCOS"][()].ravel():
                item = content[reference]
                if not isinstance(item, h5py.Group) or "varNames" not in item:
                    continue
                name = content[item["varNames"][0, 0]][()].ravel()
                name = "".join(map(chr, name))
                if name in blocks:
                    blocks[name].append(item["data"][0, 0])
            count = min(len(found) for found in blocks.values())
            if not count:
                continue
            taken = set(_spread(list(range(count)), END_MILL_BLOCKS))
            life = np.empty((count, 6))
            for number, accelerometer in enumerate(("data1", "data2")):
                for block in range(count):
                    signal = content[blocks[accelerometer][block]][()].ravel()
                    signal = signal.astype(np.float64)
                    life[block, number * 3 : number * 3 + 3] = (
                        signal.std(),
                        np.ptp(signal),
                        kurtosis(signal),
                    )
                    if block in taken:
                        yield Stretch(
                            "end_mill_wear",
                            f"{tool}-accelerometer{number + 1}-block{block}",
                            ["vibration"],
                            signal[:, None],
                        )
        yield Stretch(
            "end_mill_wear",
            f"{tool}-per-block",
            [
                f"accelerometer {number} {what}"
                for number in (1, 2)
                for what in ("strength", "range", "peakedness")
            ],
            life,
        )


def _consecutive(file, keys, chunk_rows, **options):
    """(key, rows) of a large CSV file: the rows that follow each other with the same key.

    Read a part at a time, so that the file never has to fit in memory.
    """
    held, current = [], None
    for chunk in pd.read_csv(file, chunksize=chunk_rows, **options):
        marks = chunk[keys].to_numpy()
        change = np.flatnonzero((marks[1:] != marks[:-1]).any(axis=1)) + 1
        for start, stop in zip([0, *change], [*change, len(chunk)]):
            key = tuple(marks[start])
            if key != current and held:
                yield current, pd.concat(held)
                held = []
            current = key
            held.append(chunk.iloc[start:stop])
    if held:
        yield current, pd.concat(held)


def _clocked_pieces(file, clock, pause, chunk_rows, most, keep=None, **options):
    """(first row, times, frame) of pieces of a large CSV file with a clock column.

    The file is read `chunk_rows` rows at a time, so that it never has to
    fit in memory. Each part is cut where the clock jumps by more than
    `pause` seconds and then into pieces; at most `most` of the pieces of a
    part that `keep` accepts are given, evenly spread over it.
    """
    first = 0
    for chunk in pd.read_csv(file, chunksize=chunk_rows, **options):
        when = pd.to_datetime(chunk[clock], errors="coerce")
        jump = when.diff().dt.total_seconds().to_numpy() > pause
        frame = chunk.drop(columns=clock)
        cut = [
            (start, stop)
            for start, stop in _stretch_pieces(frame, jump)
            if keep is None or keep(frame.iloc[start:stop])
        ]
        for start, stop in _spread(cut, most):
            yield first + start, when.iloc[start:stop], frame.iloc[start:stop]
        first += len(chunk)


def metropt2(public):
    """MetroPT2: the air compressor of a metro train in 2022, once a second.

    Two files that overlap in time; the second is used from where the first
    ends. Of the position only the speed is read, as a covariate.
    """
    folder = public / "metropt2_compressor"
    last = None
    for name in ("dataset_train.csv", "MetroPT2.csv"):
        file = folder / name
        if not file.is_file():
            continue
        newest = last
        for first, when, frame in _clocked_pieces(
            file,
            "timestamp",
            15,
            1_000_000,
            METROPT2_PIECES,
            usecols=lambda column: column not in ("gpsLat", "gpsLong", "gpsQuality"),
        ):
            if last is not None and when.iloc[0] <= last:
                continue
            newest = when.iloc[-1] if newest is None else max(newest, when.iloc[-1])
            values = _numeric(frame)
            yield Stretch(
                "metropt2",
                f"{file.stem}@{first}",
                list(values.columns),
                values.to_numpy(dtype=np.float64),
                covariate_only=frozenset((*METROPT3_DIGITAL, "gpsSpeed")),
            )
        last = newest


def aventa_turbine(public):
    """Aventa AV-7 research wind turbine (6 kW): a year and a half, once a second.

    Rotor and generator speed, generator temperature, wind, power, blade
    pitch and supply voltage. Only pieces in which the rotor turns are
    read; the turbine's status number is a covariate only, and the day's
    highest wind so far (a figure the logger computes) is not read.
    """
    file = public / "aventa_wind_turbine_scada" / "Aventa_AV7_IET_OST_SCADA.csv"
    if not file.is_file():
        return
    for first, _, frame in _clocked_pieces(
        file,
        "Datetime",
        5,
        1_000_000,
        AVENTA_PIECES,
        usecols=lambda column: column != "MaxWindHeute",
        keep=lambda piece: (piece["RotorSpeed"] > 0).mean() > 0.2,
    ):
        values = _numeric(frame)
        yield Stretch(
            "aventa_turbine",
            f"turbine@{first}",
            list(values.columns),
            values.to_numpy(dtype=np.float64),
            covariate_only=frozenset({"StatusAnlage"}),
        )


def grid_battery(public):
    """Twelve battery storage systems on the power grid, in daily use (PNNL).

    A file holds, per moment, a row for every meter of a system (the AC
    side, each battery string, the auxiliaries): power, the power asked
    for, voltage, current, state of charge and temperatures, scaled by the
    publisher. A file can have 65 million rows, so windows of it are read,
    evenly spread; within a window each meter is a recording. What was
    asked for is a covariate only.
    """
    import pyarrow as pa

    left_out = {
        "HoursElapsed",
        "DayNumber",
        "Meter",
        "QualityFlag",
        "CycleIndex",
        "Use",
    }
    asked = frozenset({"RequestedPower", "RequestedReactivePower"})
    for file in sorted((public / "grid_bess_field_data").glob("*.feather")):
        with pa.memory_map(str(file)) as source:
            reader = pa.ipc.open_file(source)
            batches = reader.num_record_batches
            first = reader.get_batch(0).to_pandas()
            meters = max(first["Meter"].nunique(), 1)
            # Enough batches for a few pieces per meter.
            width = -(-4 * MAX_ROWS * meters // max(len(first), 1)) + 1
            width = min(width, batches)
            starts = _spread(list(range(0, batches - width + 1, width)), BESS_WINDOWS)
            for start in starts:
                window = pd.concat(
                    reader.get_batch(number).to_pandas()
                    for number in range(start, start + width)
                )
                found = []
                for meter, rows in window.groupby("Meter", sort=True):
                    hours = rows["HoursElapsed"].to_numpy()
                    step = np.diff(hours)
                    if not len(step):
                        continue
                    gap = np.r_[False, step > 1.5 * np.median(step)]
                    values = rows.drop(columns=list(left_out))
                    values = _numeric(values).to_numpy(dtype=np.float64)
                    found += [
                        (meter, a, b, values[a:b])
                        for a, b in _stretch_pieces(values, gap)
                    ]
                channels = [c for c in window.columns if c not in left_out]
                most = -(-BESS_PIECES // len(starts))
                for meter, a, _, values in _spread(found, most):
                    yield Stretch(
                        "grid_battery",
                        f"{file.stem}-{meter}@{start}.{a}",
                        channels,
                        values,
                        covariate_only=asked,
                    )


class _FrameUnpickler(pickle_compat.Unpickler):
    """Reads a pickle of lists and dictionaries of pandas tables; refuses anything else.

    A pickle can run code when it is loaded, so only the names that a plain
    table of numbers is built from are let through. Built on pandas' own
    reader, which knows how tables of older pandas versions were stored.
    """

    ALLOWED = {
        ("pandas.core.frame", "DataFrame"),
        ("pandas.core.internals.managers", "BlockManager"),
        ("pandas.core.internals.blocks", "new_block"),
        ("pandas.core.indexes.base", "_new_Index"),
        ("pandas.core.indexes.base", "Index"),
        ("pandas.core.indexes.range", "RangeIndex"),
        ("pandas.core.indexes.numeric", "Int64Index"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        # Tables of newer pandas versions, and tables with a clock as index.
        ("pandas._libs.internals", "_unpickle_block"),
        ("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked"),
        ("pandas.core.arrays.datetimes", "DatetimeArray"),
        ("pandas.core.indexes.datetimes", "_new_DatetimeIndex"),
        ("pandas.core.indexes.datetimes", "DatetimeIndex"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.numeric", "_frombuffer"),
        ("functools", "partial"),
        ("builtins", "slice"),
        # Single numbers in dictionaries beside the tables (HUST cells).
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Refused to load {module}.{name}")
        return super().find_class(module, name)


def battery_packs(public):
    """Battery cells and the packs built from them, aged side by side.

    Laboratory tests and cells of a pack in the field (He et al.). A file
    is a cell or a pack; it holds the charging part of every cycle, a
    reading every 10 to 36 seconds: voltage, current, temperature and
    charge, and for a pack the voltage of each of its 16 cells and 16
    temperatures. The cycles are joined in their order.
    """
    folder = public / "battery_cells_and_packs"
    for file in sorted(folder.glob("*/*/*.pkl")):
        with file.open("rb") as stream:
            cycles = _FrameUnpickler(stream).load()  # nosec B301
        frame = pd.concat(
            [cycle["timeseries_data"] for cycle in cycles], ignore_index=True
        )
        # The state of charge is the charge on another scale.
        frame = _numeric(frame.drop(columns=["time(s)", "SOC"], errors="ignore"))
        name = f"{file.parent.parent.name}-{file.stem}".replace("#", "")
        yield from spread_pieces(
            "battery_packs",
            name,
            list(frame.columns),
            frame.to_numpy(dtype=np.float64),
            PACK_PIECES,
        )


def kaist_bearing(public):
    """A ball bearing run until it failed (KAIST): 128 hours, a recording every hour.

    Each recording is 78 seconds of vibration in two directions at 25,600
    values a second, with the temperature of the bearing and of the room.
    Three views: pieces of the vibration as recorded; every recording in
    tenths of a second (how strong the vibration is, and the temperatures);
    and one row per recording over the bearing's whole life.
    """
    from pyarrow import csv

    window = KAIST_WINDOW_ROWS
    life = []
    for file in sorted(
        (public / "kaist_bearing_run_to_failure").glob("**/LogFile_*.csv")
    ):
        # Two million rows a file: pyarrow reads them several times faster.
        table = csv.read_csv(
            file,
            read_options=csv.ReadOptions(autogenerate_column_names=True),
            convert_options=csv.ConvertOptions(
                column_types={f"f{number}": "float64" for number in range(4)}
            ),
        )
        values = np.column_stack(
            [table.column(number).to_numpy() for number in range(4)]
        )
        hour = file.stem.removeprefix("LogFile_")
        yield from spread_pieces(
            "kaist_bearing",
            hour,
            ["vibration x", "vibration y"],
            values[:, :2],
            KAIST_PIECES,
        )
        windows = values[: len(values) // window * window].reshape(-1, window, 4)
        slow = np.column_stack(
            [
                np.nanstd(windows[:, :, 0], axis=1),
                np.nanstd(windows[:, :, 1], axis=1),
                np.nanmean(windows[:, :, 2], axis=1),
                np.nanmean(windows[:, :, 3], axis=1),
            ]
        )
        channels = [
            "vibration x strength",
            "vibration y strength",
            "bearing temperature",
            "room temperature",
        ]
        yield Stretch("kaist_bearing", f"{hour}-tenths", channels, slow)
        life.append(np.nanmean(slow, axis=0))  # a few values are missing
    if life:
        yield Stretch("kaist_bearing", "whole-life", channels, np.array(life))


def ferrosilicon(public):
    """Ferrosilicon production (Elkem): vibration of a sieving machine and the process.

    Six vibration channels at 1,000 values a second, a file per day of 54
    million rows; a column is read at a time so that a day fits in memory.
    Three views: pieces of the vibration as recorded, evenly spread over
    the day, where the machine runs; how strong the vibration was in each second; and the process
    readings every five seconds (weight in the silo, sieving speed). Whether
    the machine is on is a covariate only.
    """
    import pyarrow.parquet as pq

    folder = public / "ferrosilicon_production" / "vibration_data_sample"
    names = [f"ADC{number}" for number in (1, 2, 3, 5, 6, 7)]
    channels = [f"vibration {number}" for number in range(1, 7)]
    for file in sorted(folder.glob("vibr_data_*.parquet")):
        day = file.stem.removeprefix("vibr_data_")[:10]
        source = pq.ParquetFile(file)
        if any(name not in source.schema_arrow.names for name in names):
            continue
        rows = source.metadata.num_rows
        cut = _spread(pieces(rows), FERROSILICON_PIECES)
        fast = [np.empty((stop - start, len(names))) for start, stop in cut]
        seconds = rows // 1000
        slow = np.empty((seconds, len(names)))
        for number, name in enumerate(names):
            column = source.read(columns=[name]).column(name).to_numpy()
            for piece, (start, stop) in zip(fast, cut):
                piece[:, number] = column[start:stop]
            slow[:, number] = column[: seconds * 1000].reshape(-1, 1000).std(axis=1)
            del column
        for piece, (start, _) in zip(fast, cut):
            # While the machine stands still there is only sensor noise.
            if piece.std(axis=0).max() > FERROSILICON_RUNNING:
                yield Stretch("ferrosilicon", f"{day}@{start}", channels, piece)
        yield Stretch(
            "ferrosilicon",
            f"{day}-per-second",
            [f"{channel} strength" for channel in channels],
            slow,
        )
    for file in sorted(folder.glob("MES_*.csv")):
        day = file.stem.removeprefix("MES_")[:10]
        frame = pd.read_csv(file, sep=";", na_values=["(null)", ""])
        when = pd.to_datetime(
            frame["DateTime"], format="%d.%m.%Y %H:%M:%S", errors="coerce"
        )
        gap = when.diff().dt.total_seconds().to_numpy() > 15
        values = _numeric(frame[["silo_scale", "sieving_speed", "mogensen_on_off"]])
        values = values.to_numpy(dtype=np.float64)
        for start, stop in _stretch_pieces(values, gap):
            yield Stretch(
                "ferrosilicon",
                f"{day}-process@{start}",
                ["weight in silo", "sieving speed", "machine on"],
                values[start:stop],
                covariate_only=frozenset({"machine on"}),
            )


def fuel_cell_air_system(public):
    """Air compressor and humidifier of a fuel cell system in a 500-hour endurance run.

    About 85 readings once a second on a test bench (Giantleap project):
    temperatures, pressures, flows, humidity, speed, torque, currents and
    vibration. The source is 38 Excel workbooks of 60 to 120 MB, which the
    project cannot read; a copy of each as a parquet file is read instead
    (folder `converted`, made once with the package python-calamine: the
    first row holds the names, the second the units, the clock column is
    dropped). Two workbooks are damaged at the publisher. Valve settings
    are covariates only; counters of the test programme are not read.
    """
    folder = public / "fuel_cell_bop_endurance" / "converted"
    for file in sorted(folder.glob("*.parquet")):
        frame = pd.read_parquet(file)
        gap = frame["Zeit"].diff().to_numpy() > 5
        values = _numeric(
            frame[
                [
                    column
                    for column in frame.columns
                    if column not in FUEL_CELL_NOT_SENSORS
                    and not column.startswith("cycle_")
                    and not column.endswith("_counter")
                    and not column.endswith("_2s")  # a reading, smoothed
                ]
            ]
        )
        channels = [column.removesuffix("_mv") for column in values.columns]
        settings = frozenset(c for c in channels if c.startswith("CV_"))
        values = values.to_numpy(dtype=np.float64)
        cycle = file.stem.split("_")[2]
        for start, stop in _spread(_stretch_pieces(values, gap), FUEL_CELL_PIECES):
            yield Stretch(
                "fuel_cell_air_system",
                f"cycle{cycle}@{start}",
                channels,
                values[start:stop],
                covariate_only=settings,
            )


def cryogenics_plant(public):
    """Cryogenics plant of a particle accelerator (European Spallation Source).

    233 sensors in three periods of steady operation of 62 hours each:
    pressures, temperatures, flows, valve positions, speeds and heater
    powers. Every sensor has a file of its own with about five readings a
    second on its own clock (28 GB together); a copy with the average of
    each second, one table per period, is read instead (folder `converted`).
    The sensors of one part of the plant (a compressor, a heat exchanger)
    form a recording.
    """
    import pyarrow.parquet as pq

    folder = public / "ess_cryogenics_plant" / "accp_dataset" / "converted"
    for file in sorted(folder.glob("Period_*.parquet")):
        parts = {}
        for column in pq.ParquetFile(file).schema_arrow.names:
            if "/" in column:
                parts.setdefault(column.split("/")[0], []).append(column)
        for part, columns in sorted(parts.items()):
            values = pd.read_parquet(file, columns=columns).to_numpy(dtype=np.float64)
            yield from spread_pieces(
                "cryogenics_plant",
                f"{file.stem}-{part}",
                [column.split("/")[1] for column in columns],
                values,
                CRYOGENICS_PIECES,
            )


def nmc_pouch_cells(public):
    """Five ageing tests of large NMC pouch cells (LG E71A), cycled for months.

    Current, voltage, charge and discharge capacity and temperature. The
    cycler wrote a row a second while cycling and one every ten seconds at
    rest; one row per ten seconds is read, so that a table shows a whole
    charge and discharge. The files have up to 27 million rows and are
    read a part at a time.
    """
    channels = {
        "Current (A)": "current",
        "Voltage (V)": "voltage",
        "Charge Capacity (Ah)": "charge capacity",
        "Discharge Capacity (Ah)": "discharge capacity",
        "Temperature (ºC)": "temperature",
    }
    for file in sorted((public / "nmc_pouch_cell_ageing").glob("rc*_reduced.csv")):
        first = 0
        for chunk in pd.read_csv(
            file, chunksize=2_000_000, usecols=["Time (h)", *channels]
        ):
            hours = chunk["Time (h)"].to_numpy()
            step = np.floor(hours * 3600 / NMC_SECONDS)
            kept = np.r_[True, step[1:] != step[:-1]]
            hours = hours[kept]
            jump = np.diff(hours, prepend=hours[:1])
            values = _numeric(chunk.loc[kept, list(channels)])
            values = values.to_numpy(dtype=np.float64)
            cut = _stretch_pieces(values, (jump < 0) | (jump > 1))
            for start, stop in _spread(cut, NMC_PIECES):
                yield Stretch(
                    "nmc_pouch_cells",
                    f"{file.stem.split('_')[0]}@{first}.{start}",
                    list(channels.values()),
                    values[start:stop],
                )
            first += len(chunk)


def arc_welding(public):
    """Pulsed arc welding: current and voltage of every pulse of a weld seam.

    Measured 100,000 times a second; the publisher cut the recording into
    its pulses (one row of the file each) and brought every pulse to 200
    values. The pulses of a seam are joined in their order.
    """
    file = public / "arc_welding_quality" / "welding_data.csv"
    if not file.is_file():
        return
    seen = Counter()
    for (experiment, run), pulses in _consecutive(
        file, ["exp_id", "welding_run_id"], 4000
    ):
        name = f"experiment{int(experiment)}-run{int(run)}"
        seen[name] += 1
        if seen[name] > 1:
            name += f"-part{seen[name]}"
        values = np.column_stack(
            [
                pulses.filter(regex=f"^{letter}_").to_numpy(dtype=np.float64).ravel()
                for letter in "IV"
            ]
        )
        yield from spread_pieces(
            "arc_welding", name, ["current", "voltage"], values, WELDING_PIECES
        )


def spacecraft_telemetry(public):
    """SMAP satellite and Curiosity rover (MSL): 82 telemetry channels.

    A file is one channel: its telemetry value in the first column, scaled by
    the publisher, and in the others whether a command was sent to or
    received by a module in that row (0 or 1; 24 columns for the satellite,
    54 for the rover). The publisher split every channel into two periods
    (`train` and `test`), which are stretches of their own. The commands are
    covariates only. A piece whose telemetry takes fewer than
    TELEMETRY_VALUES different values is a state, not a reading, and is left
    out; so is a file whose telemetry repeats that of an earlier file.
    """
    folder = public / "smap_msl_telemetry"
    seen = set()
    for split in ("train", "test"):
        for file in sorted(folder.glob(f"**/{split}/*.npy")):
            values = np.load(file, allow_pickle=False).astype(np.float64)
            if values.ndim != 2 or values.shape[1] < 2:
                continue
            mark = hashlib.sha256(np.ascontiguousarray(values[:, 0])).hexdigest()
            if mark in seen:
                continue
            seen.add(mark)
            craft = "smap" if values.shape[1] == 25 else "msl"
            channels = ["telemetry"] + [
                f"command_{number:02d}" for number in range(1, values.shape[1])
            ]
            for start, stop in pieces(len(values)):
                piece = values[start:stop]
                if len(np.unique(piece[:, 0])) < TELEMETRY_VALUES:
                    continue
                yield Stretch(
                    "spacecraft_telemetry",
                    f"{craft}-{file.stem}-{split}@{start}",
                    channels,
                    piece,
                    outcomes=("telemetry",),
                )


def ops_sat(public):
    """OPS-SAT, a small ESA satellite: magnetometer and six photodiodes.

    Nine channels over five months, a reading every second or every five
    seconds, in passes with pauses between them. The publisher's file has a
    row per reading; readings of the same moment are put side by side, and a
    stretch ends where the next reading is not one step later. The
    publisher's anomaly labels and its own cut into segments are not read.
    """
    file = public / "opssat_ad" / "segments.csv"
    if not file.is_file():
        return
    frame = pd.read_csv(
        file, usecols=["channel", "timestamp", "value", "sampling"]
    ).drop_duplicates(["channel", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    for step, readings in frame.dropna(subset=["timestamp"]).groupby("sampling"):
        wide = readings.pivot(index="timestamp", columns="channel", values="value")
        wide = _numeric(wide.sort_index())
        pause = wide.index.to_series().diff().dt.total_seconds().to_numpy() != step
        values = wide.to_numpy(dtype=np.float64)
        for start, stop in _stretch_pieces(values, pause):
            yield Stretch(
                "ops_sat",
                f"every-{int(step)}s@{start}",
                list(wide.columns),
                values[start:stop],
            )


def mars_express(public):
    """Mars Express, an ESA spacecraft: the current of 33 heater power lines.

    Seven and a half years, a row every five minutes. The power lines are the
    measurements. Read with them: the sunlight that falls on the solar panels
    and on each of the six sides of the spacecraft, and the flags of where it
    points (to Earth, to the planet, slewing ...); these only describe. The
    publisher's several hundred derived columns (running sums of the
    sunlight, minutes since each command) are not read.
    """
    file = public / "mars_express_power" / "data5.csv"
    if not file.is_file():
        return
    frame = pd.read_csv(
        file,
        usecols=lambda column: (
            column == "ut_ms" or column.startswith("NPWD") or column.endswith(MEX_READ)
        ),
        na_values="?",
    ).sort_values("ut_ms")
    pause = np.diff(frame["ut_ms"].to_numpy(dtype=np.float64), prepend=np.nan)
    pause = pause != MEX_STEP_MS
    frame = _numeric(frame.drop(columns="ut_ms"))
    channels = [column.split(" [")[0] for column in frame.columns]
    describing = frozenset(c for c in channels if not c.startswith("NPWD"))
    values = frame.to_numpy(dtype=np.float64)
    for start, stop in _spread(_stretch_pieces(values, pause), MEX_PIECES):
        yield Stretch(
            "mars_express",
            f"mex@{start}",
            channels,
            values[start:stop],
            covariate_only=describing,
        )


def robot_milling(public):
    """A milling robot: vibration of the tool tip, a thousand values a second.

    Short runs with and without a controller that damps the vibration:
    with a spinning offset mass (one direction) and while milling (X and Z
    side by side). The files put the runs next to each other in columns;
    they were not recorded at the same time, so each run is a stretch of its
    own. The files of the publisher's other figures are not recordings over
    time (surface profile, stiffness per position, controller gains) and
    are not read.
    """
    folder = public / "robotic_milling_vibration"
    for file in sorted(folder.glob("Figure *.csv")):
        words = file.stem.split()
        figure = words[1]
        if figure.rstrip("abc") not in ROBOT_MILLING_FIGURES:
            continue
        if words[-1].isdigit():  # the position of the robot: a file each
            figure += "-position-" + words[-1]
        frame = pd.read_csv(file)
        runs = {}
        for column in frame.columns:
            if column.startswith(("Time", "Point")):
                continue
            axis, run = "vibration", column
            if column[:2] in ("X ", "Z "):
                axis, _, run = column.partition(" ")
            runs.setdefault(run, []).append((axis, column))
        for run, columns in runs.items():
            values = _numeric(frame[[column for _, column in columns]]).dropna()
            values = values.to_numpy(dtype=np.float64)
            for start, stop in pieces(len(values)):
                yield Stretch(
                    "robot_milling",
                    f"figure-{figure}-{run.lower().replace(' ', '-')}@{start}",
                    [axis for axis, _ in columns],
                    values[start:stop],
                )


def igbt_power_cycling(public):
    """Power transistors switched on and off until they fail (UPC, Terrassa).

    Three silicon IGBT modules carry 35 A for six seconds of every eight
    until they fail, after 15,700 to 22,600 such cycles. A transistor is read
    three ways: its temperatures as recorded, two values a second (a cycle is
    16 rows); voltage, current and conduction loss as recorded, 50 values a
    second; and one row per cycle of eight seconds, in which the wear shows
    over the whole life: the highest and lowest junction temperature, the
    highest case temperature, the thermal resistance, and the voltage,
    current and loss while the transistor conducts (medians, which the
    isolated spikes in voltage and current do not move).
    """
    from scipy.io import loadmat

    folder = public / "upc_igbt_power_cycling"
    for file in sorted(folder.glob("DUT*.mat")):
        device = loadmat(file, squeeze_me=True, struct_as_record=False)[file.stem]
        electric, thermal = device.Electric, device.Thermal
        yield from spread_pieces(
            "igbt_power_cycling",
            f"{file.stem}/thermal",
            [
                "junction temperature",
                "case temperature",
                "ambient temperature",
                "thermal resistance",
            ],
            np.column_stack(
                [thermal.Tj, thermal.Tc, thermal.Tamb, thermal.Rth_jc]
            ).astype(np.float64),
            IGBT_THERMAL_PIECES,
            covariate_only=frozenset({"ambient temperature"}),
        )
        yield from spread_pieces(
            "igbt_power_cycling",
            f"{file.stem}/electric",
            ["collector-emitter voltage", "collector current", "conduction loss"],
            np.column_stack([electric.Vce, electric.Ic, electric.Pce]).astype(
                np.float64
            ),
            IGBT_ELECTRIC_PIECES,
        )
        heat = pd.DataFrame(
            {
                "cycle": (thermal.T_time // IGBT_CYCLE_SECONDS).astype(np.int64),
                "junction": thermal.Tj,
                "case": thermal.Tc,
                "resistance": thermal.Rth_jc,
            }
        ).groupby("cycle")
        on = electric.Ic > IGBT_ON_AMPERES
        conducting = (
            pd.DataFrame(
                {
                    "cycle": (electric.E_time[on] // IGBT_CYCLE_SECONDS).astype(
                        np.int64
                    ),
                    "voltage": electric.Vce[on],
                    "current": electric.Ic[on],
                    "loss": electric.Pce[on],
                }
            )
            .groupby("cycle")
            .median()
        )
        cycles = pd.DataFrame(
            {
                "highest junction temperature": heat["junction"].max(),
                "lowest junction temperature": heat["junction"].min(),
                "highest case temperature": heat["case"].max(),
                "thermal resistance": heat["resistance"].median(),
                "voltage while conducting": conducting["voltage"],
                "current while conducting": conducting["current"],
                "loss while conducting": conducting["loss"],
            }
        )
        # The first and the last cycle of a recording are not whole.
        cycles = cycles.reindex(range(cycles.index.min() + 1, cycles.index.max()))
        yield Stretch(
            "igbt_power_cycling",
            f"{file.stem}/cycles",
            list(cycles.columns),
            cycles.to_numpy(dtype=np.float64),
        )


def paderborn_bearing(public):
    """Ball bearings run until they fail under changing load and speed (Paderborn University).

    Seventeen bearings without a seeded defect. The rig takes a snapshot of
    the vibration every 12 to 23 seconds until the vibration or a housing at
    110 degrees ends the test, after 377 to 22,567 snapshots. Read here is
    what the publisher gives per snapshot, without the vibration itself: the
    two bearing temperatures, and as covariates only the room temperature
    and the load and speed, as asked for and as measured (both are set anew
    at random for every snapshot, so there is nothing in them to forecast).
    A pause of more than a minute ends a stretch.
    """
    folder = public / "paderborn_bearing_run_to_failure"
    channels = [
        "bearing temperature 1",
        "bearing temperature 2",
        "room temperature",
        "dynamic load asked for",
        "dynamic load",
        "static load asked for",
        "static load",
        "speed asked for",
        "speed",
    ]
    for file in sorted(folder.glob("B*_meanTemperatures.csv")):
        bearing = file.name.split("_")[0]
        heat = pd.read_csv(file, encoding="utf-8", encoding_errors="replace")
        asked = pd.read_csv(
            folder / f"{bearing}_operatingConditions.csv",
            encoding="utf-8",
            encoding_errors="replace",
        )
        if len(heat) != len(asked) or not (heat.iloc[:, 0] == asked.iloc[:, 0]).all():
            continue  # the two files of a bearing are one snapshot per row
        values = np.column_stack(
            [_numeric(heat.iloc[:, 1:4]), _numeric(asked.iloc[:, 1:7])]
        ).astype(np.float64)
        clock = pd.to_datetime(heat.iloc[:, 0], format="%d-%b-%Y %H:%M:%S")
        step = clock.diff().dt.total_seconds().to_numpy()
        edges = [0, *np.flatnonzero(step > PADERBORN_PAUSE).tolist(), len(heat)]
        for start, stop in zip(edges[:-1], edges[1:]):
            if stop - start >= MIN_ROWS:
                yield Stretch(
                    "paderborn_bearing",
                    f"{bearing}@{start}",
                    channels,
                    values[start:stop],
                    covariate_only=frozenset(channels[2:]),
                )


def hannover_milling(public):
    """Nine end mills worn to the end of their life on three milling centres (Hannover).

    A file is one run: a cut of four and a half seconds along a block of cast
    iron, named after the machine, the tool, the run, the tool's contact time
    so far and the flank wear measured under a microscope. A tool makes 560
    to 928 runs. A tool is read three ways: some runs, evenly spread over its
    life, as the machine control recorded them, 500 values a second (torque
    or force of the spindle and the feed drives, position error of two axes;
    the tool's position goes with them as a covariate only); from fewer runs,
    pieces of the cutting forces as a dynamometer recorded them, 25,000
    values a second (the spindle turns once in 188 rows, a cutting edge
    passes every 47); and one row per run, in which the wear shows over the
    life: the flank wear, the mean of each drive's torque or force, the
    spread of each position error, and the mean and spread of each cutting
    force, all over the middle half of the run, where the tool is in the cut.
    The contact time goes with them as a covariate only. A run whose file is
    missing is a row without values.
    """
    import h5py

    def signals(group, clock):
        found = {
            key.replace("_", " "): item[()].ravel().astype(np.float64)
            for key, item in group.items()
            if key != clock
        }
        rows = min(len(v) for v in found.values())
        return {key: v[:rows] for key, v in found.items()}

    def middle(signal):
        return signal[len(signal) // 4 : 3 * len(signal) // 4]

    tools = {}
    for file in sorted((public / "hannover_milling_tool_wear").glob("M*T*R*.h5")):
        match = HANNOVER_FILE.fullmatch(file.name)
        if match:
            machine, tool, run, minutes, wear = map(int, match.groups())
            tools.setdefault((machine, tool), {})[run] = (file, minutes, wear)
    for (machine, tool), runs in sorted(tools.items()):
        name = f"M{machine}T{tool}"
        as_recorded = set(_spread(sorted(runs), HANNOVER_RUNS))
        with_forces = set(_spread(sorted(runs), HANNOVER_FORCE_RUNS))
        life = {}
        for run in sorted(runs):
            file, minutes, wear = runs[run]
            with h5py.File(file, "r") as content:
                drives = signals(content["signals_machine"], "time_machine")
                forces = signals(content["signals_sensor"], "time_sensor")
            positions = [key for key in drives if key.startswith("tool position")]
            row = {"flank wear": float(wear)}
            for key, signal in drives.items():
                if key.startswith("position control deviation"):
                    row[f"{key} spread"] = middle(signal).std()
                elif key not in positions:
                    row[f"{key} mean"] = middle(signal).mean()
            for key, signal in forces.items():
                row[f"{key} mean"] = middle(signal).mean()
                row[f"{key} spread"] = middle(signal).std()
            row["tool contact time"] = float(minutes)
            life[run] = row
            if run in as_recorded:
                yield Stretch(
                    "hannover_milling",
                    f"{name}/R{run}/drives",
                    list(drives),
                    np.column_stack(list(drives.values())),
                    covariate_only=frozenset(positions),
                )
            if run in with_forces:
                whole = np.column_stack(list(forces.values()))
                # The tool enters the block in the first fifth of a run and
                # leaves it in the last.
                yield from spread_pieces(
                    "hannover_milling",
                    f"{name}/R{run}/forces",
                    list(forces),
                    whole[len(whole) // 5 : 4 * len(whole) // 5],
                    HANNOVER_FORCE_PIECES,
                )
        life = pd.DataFrame.from_dict(life, orient="index")
        life = life.reindex(range(1, int(life.index.max()) + 1))
        yield Stretch(
            "hannover_milling",
            f"{name}/runs",
            list(life.columns),
            life.to_numpy(dtype=np.float64),
            covariate_only=frozenset({"tool contact time"}),
        )


def cnc_changeovers(public):
    """A five-axis milling machine through production and changeovers (THWS).

    The machine control's readings once a second on three days: for the
    spindle, the five axes and the tool changer the current, torque, power,
    modulation depth, DC-link voltage, speed and motor temperature of the
    drive, and the feed and position error of an axis. The positions the
    programme drives the axes to go with them as covariates only. Where the
    clock jumps a stretch ends. Not read: counters and clocks of the
    programme, the tool magazine's bookkeeping, on/off signals and the
    publisher's labels.
    """
    frame = pd.read_csv(
        public / "thws_cnc_changeovers" / "data_v1_0_1.csv", low_memory=False
    )
    settings = [c for c in frame.columns if CNC_SETTINGS.search(c)]
    channels = [c for c in frame.columns if CNC_READINGS.search(c)] + settings
    values = _numeric(frame[channels]).to_numpy(dtype=np.float64)
    step = pd.to_datetime(frame["time"]).diff().dt.total_seconds().to_numpy()
    edges = [0, *np.flatnonzero(step > 1.5).tolist(), len(frame)]
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop - start >= MIN_ROWS:
            yield Stretch(
                "cnc_changeovers",
                f"rows@{start}",
                channels,
                values[start:stop],
                covariate_only=frozenset(settings),
            )


def _on_a_grid(clock, values, times, step, hold):
    """The readings on an even grid: one value per `step` ending at each of `times`.

    The mean of the readings of the step; where it has none, the last
    reading if that is at most two steps old, else empty. `hold` takes the
    last reading throughout (for a state, whose mean means nothing).
    """
    last = np.searchsorted(clock, times, side="right")
    first = np.searchsorted(clock, times - step, side="right")
    held = np.where(last > 0, values[np.maximum(last, 1) - 1], np.nan)
    held[(last == 0) | (times - clock[np.maximum(last, 1) - 1] > 2 * step)] = np.nan
    if hold:
        return held
    total = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    count = last - first
    mean = (total[last] - total[first]) / np.maximum(count, 1)
    return np.where(count > 0, mean, held)


def esa_missions(public):
    """ESA Anomaly Dataset: years of telemetry of three ESA satellites.

    A file per channel, each a pickle of a pandas table with the channel's
    own clock, on which the readings do not come evenly. The channels of a
    mission are therefore put side by side on even grids of ESA_STEPS
    (half a minute, ten minutes, three hours), so that a piece shows hours,
    two weeks or most of a year; of every grid ESA_PIECES pieces are taken,
    spread over the mission. A channel is on a grid if it is read at least
    that often. A channel that takes fewer than TELEMETRY_VALUES different
    values is a state: its last reading is taken instead of the mean, and it
    is a covariate only. A channel of words is not read; neither are the
    telecommands and anomaly labels. The archives are read as downloaded (a
    channel is an archive inside the mission's archive). The values are
    scaled and the dates shifted by the publisher.
    """
    for archive in sorted((public / "esa_anomaly_dataset").glob("ESA-Mission*.zip")):
        mission = archive.stem.removeprefix("ESA-").lower()
        windows, channels, states = {}, {}, set()
        with zipfile.ZipFile(archive) as outer:
            names = [
                name
                for name in outer.namelist()
                if re.fullmatch(r"[^/]+/channels/channel_\d+\.zip", name)
            ]
            names.sort(key=lambda name: int(re.findall(r"\d+", name)[-1]))
            for name in names:
                with outer.open(name) as stream, zipfile.ZipFile(stream) as inner:
                    with inner.open(inner.namelist()[0]) as pickled:
                        frame = _FrameUnpickler(pickled).load()  # nosec B301
                values = frame.iloc[:, 0].to_numpy()
                # A channel of words is a state (a mode, a status).
                if len(values) < MIN_ROWS or values.dtype.kind not in "fiu":
                    continue
                clock = frame.index.to_numpy().astype("datetime64[ms]").astype(np.int64)
                channel = str(frame.columns[0])
                del frame
                if not windows:
                    # The pieces of every grid, from the first channel's years.
                    for step in ESA_STEPS:
                        rows = int((clock[-1] - clock[0]) // (step * 1000))
                        windows[step] = _spread(pieces(rows), ESA_PIECES)
                gaps = np.diff(clock[:: max(1, len(clock) // 1_000_000)])
                usual = np.median(gaps) / max(1, len(clock) // 1_000_000) / 1000
                state = len(np.unique(values)) < TELEMETRY_VALUES
                if state:
                    states.add(channel)
                for step in ESA_STEPS:
                    if usual > step:
                        continue
                    columns = [
                        _on_a_grid(
                            clock,
                            values,
                            clock[0] + step * 1000 * np.arange(start + 1, stop + 1),
                            step * 1000,
                            state,
                        )
                        for start, stop in windows[step]
                    ]
                    channels.setdefault(step, []).append((channel, columns))
                del clock, values
        for step, found in channels.items():
            for number, (start, _) in enumerate(windows[step]):
                yield Stretch(
                    "esa_missions",
                    f"{mission}-every-{step}s@{start}",
                    [channel for channel, _ in found],
                    np.column_stack([columns[number] for _, columns in found]),
                    covariate_only=frozenset(states),
                )


def building_meters(public):
    """Building Data Genome Project 2: hourly meters of 1,636 buildings.

    Two years (2016 and 2017) of up to eight meters per building:
    electricity, chilled water, steam, hot water, gas, water, irrigation and
    solar. The publisher's cleaned files are read, in which implausible
    readings are empty. The meters of a building are one recording, together
    with the air temperature, dew point and wind speed of its site, which are
    covariates only (and so are in the tables of several buildings). Of a
    building BUILDING_PIECES pieces are taken, half a recording apart and
    starting at another place for every building, so that all seasons occur.
    """
    folder = public / "building_data_genome_2"
    meters = {}
    for file in sorted(folder.glob("*_cleaned.csv")):
        frame = pd.read_csv(file, index_col="timestamp", parse_dates=["timestamp"])
        meters[file.stem.removesuffix("_cleaned")] = _numeric(frame)
    weather_file = folder / "weather.csv"
    if not meters or not weather_file.is_file():
        return
    clock = next(iter(meters.values())).index
    weather = pd.read_csv(weather_file, parse_dates=["timestamp"])
    weather = {
        site: _numeric(
            rows.drop_duplicates("timestamp")
            .set_index("timestamp")
            .reindex(clock)[list(BUILDING_WEATHER)]
        ).to_numpy(dtype=np.float64)
        for site, rows in weather.groupby("site_id")
    }
    buildings = sorted({name for frame in meters.values() for name in frame.columns})
    nothing = np.full((len(clock), len(BUILDING_WEATHER)), np.nan)
    for building in buildings:
        own = [meter for meter, frame in meters.items() if building in frame.columns]
        values = np.column_stack(
            [
                meters[meter][building].reindex(clock).to_numpy(dtype=np.float64)
                for meter in own
            ]
            + [weather.get(building.split("_")[0], nothing)]
        )
        cut = pieces(len(values))
        if not cut:
            continue
        first = zlib.crc32(building.encode()) % len(cut)
        step = max(1, len(cut) // BUILDING_PIECES)
        chosen = sorted({(first + i * step) % len(cut) for i in range(BUILDING_PIECES)})
        for start, stop in (cut[i] for i in chosen):
            yield Stretch(
                "building_meters",
                f"{building}@{start}",
                own + list(BUILDING_WEATHER),
                values[start:stop],
                covariate_only=frozenset(BUILDING_WEATHER),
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


def _grid_means(clock, values, seconds, lasts=()):
    """Readings on an uneven clock as rows of `seconds`: the mean of a column, or its last value.

    Returns the rows and where a stretch begins (a row that does not follow
    on the one before it).
    """
    frame = pd.DataFrame(values)
    grouped = frame.groupby((np.asarray(clock) // seconds).astype(np.int64), sort=True)
    means = [c for c in frame.columns if c not in lasts]
    grid = pd.concat([grouped[means].mean(), grouped[list(lasts)].last()], axis=1)[
        list(frame.columns)
    ]
    breaks = np.flatnonzero(np.diff(grid.index.to_numpy()) > 1) + 1
    return grid.to_numpy(dtype=np.float64), [0, *breaks.tolist(), len(grid)]


def _spread_over(edges, most):
    """(start, stop) of at most `most` pieces of the stretches between `edges`, spread evenly."""
    whole = [
        (start + a, start + b)
        for start, stop in zip(edges[:-1], edges[1:])
        for a, b in pieces(stop - start)
    ]
    if len(whole) > most:
        chosen = np.linspace(0, len(whole) - 1, most).round().astype(int)
        whole = [whole[i] for i in chosen]
    return whole


def tempest_lfp(public):
    """One 280 Ah lithium iron phosphate cell cycled 700 times (project TEMPEST).

    Voltage, current and two surface temperatures, recorded every second
    while something changes and every 10 or 60 seconds at rest. Put on a grid
    of one minute, so that a table holds a day and a half: a dozen of the
    two-hour cycles, or a rest with a reference test. `TEMPEST_PIECES` pieces
    are taken, spread over the 114 days.
    """
    channels = ["cell voltage", "current", "temperature, middle", "temperature, edge"]
    parts = []
    with zipfile.ZipFile(public / "tempest_lfp" / "aging.zip") as archive:
        with archive.open("LIC_aging/LIC_aging_data.csv") as stream:
            for chunk in pd.read_csv(stream, chunksize=2_000_000):
                chunk = _numeric(chunk).dropna(subset=["time"])
                row = (chunk["time"] // TEMPEST_SECONDS).astype(np.int64)
                grouped = chunk.groupby(row, sort=True)[
                    ["voltage", "current", "midT", "edgeT"]
                ]
                parts.append(
                    pd.concat([grouped.sum(), grouped.count().add_suffix("_n")], axis=1)
                )
    whole = pd.concat(parts).groupby(level=0).sum()
    names = ["voltage", "current", "midT", "edgeT"]
    counts = whole[[f"{name}_n" for name in names]].to_numpy(dtype=np.float64)
    values = whole[names].to_numpy(dtype=np.float64) / np.where(
        counts > 0, counts, np.nan
    )
    breaks = np.flatnonzero(np.diff(whole.index.to_numpy()) > 1) + 1
    for start, stop in _spread_over([0, *breaks.tolist(), len(values)], TEMPEST_PIECES):
        yield Stretch("tempest_lfp", f"LIC@{start}", channels, values[start:stop])


def li_plating(public):
    """Forty-five NMC coin cells charged at different rates and discharged, about a hundred times each.

    A file is one cycle of a cell (rest, charge, discharge), recorded every
    second. The cycles of a cell are put end to end on the clock of the test
    system and on a grid of 30 seconds, so that a table holds about two
    cycles. `LI_PLATING_PIECES` pieces are taken per cell, spread over its
    month on the rig. The counters of charge and energy start again at every
    step of a cycle.
    """
    channels = ["cell voltage", "current", "charge counter", "energy counter"]
    columns = ["Voltage(V)", "Current(mA)", "Capacity(mAh)", "Energy(mWh)"]
    with zipfile.ZipFile(public / "li_plating" / "Battery Data.zip") as archive:
        files = {}
        for name in archive.namelist():
            found = re.fullmatch(r"Original Bat Data/bat(\d+)/(\d+)\.csv", name)
            if found:
                files.setdefault(int(found.group(1)), []).append(
                    (int(found.group(2)), name)
                )
        for cell in sorted(files):
            frames = []
            for _, name in sorted(files[cell]):
                with archive.open(name) as stream:
                    frames.append(pd.read_csv(stream, usecols=[*columns, "Realtime"]))
            frame = pd.concat(frames, ignore_index=True)
            del frames
            moment = pd.to_datetime(
                frame["Realtime"], format="%m/%d/%Y %H:%M:%S", errors="coerce"
            )
            keep = moment.notna().to_numpy()
            clock = (moment[keep] - moment[keep].iloc[0]).dt.total_seconds().to_numpy()
            values, edges = _grid_means(
                clock,
                _numeric(frame.loc[keep, columns]).to_numpy(dtype=np.float64),
                LI_PLATING_SECONDS,
                lasts=(2, 3),
            )
            del frame
            for start, stop in _spread_over(edges, LI_PLATING_PIECES):
                yield Stretch(
                    "li_plating", f"bat{cell}@{start}", channels, values[start:stop]
                )


def _snapshot_features(raw):
    """Per vibration snapshot: root mean square, largest value, mean size, kurtosis, crest factor."""
    rows = []
    for snapshot in raw:
        x = np.asarray(snapshot, dtype=np.float64).ravel()
        x = x - x.mean()
        rms = float(np.sqrt((x**2).mean()))
        peak = float(np.abs(x).max())
        if rms > 0:
            rows.append(
                [
                    rms,
                    peak,
                    float(np.abs(x).mean()),
                    float(((x / rms) ** 4).mean()),
                    peak / rms,
                ]
            )
        else:
            rows.append([np.nan] * 5)
    return np.array(rows)


def sca_bearing(public):
    """Bearings of a pulp mill, each watched for some months before and after it was changed.

    The mill takes a vibration snapshot (8,192 or 16,384 values) once or a few
    times a day, at one or two places on the machine. Here a row is a
    snapshot, in the order they were taken: per place how strong the
    vibration was (root mean square, largest value, mean size) and how peaked
    (kurtosis, crest factor), and how fast the shaft turned. A case is one
    stretch: the months in which the fault grows and, after the change of
    the bearing, the months of normal running. The waveforms themselves are
    not taken.
    """
    from scipy.io import loadmat

    features = (
        "root mean square",
        "largest value",
        "mean size",
        "kurtosis",
        "crest factor",
    )
    # The repository keeps train.mat and test.mat in a folder per case; here they
    # lie side by side as <folder>_train.mat and <folder>_test.mat.
    cases = {}
    for file in sorted((public / "sca_bearing").glob("*_t*.mat")):
        cases.setdefault(file.name.split("_")[0], []).append(file)
    for case, files in sorted(cases.items()):
        parts, places = [], None
        for file in files:
            data = loadmat(file, squeeze_me=True, struct_as_record=False)
            blocks = {
                key: value
                for key, value in data.items()
                if hasattr(value, "_fieldnames") and "rawData" in value._fieldnames
            }
            first = next(iter(blocks.values()))
            count = len(np.atleast_1d(first.time))
            blocks = {
                key: value
                for key, value in blocks.items()
                if len(np.atleast_1d(value.time)) == count
            }
            parts.append((data.get("id", case), blocks, count))
            places = set(blocks) if places is None else places & set(blocks)
        if not places:
            continue
        places = sorted(places)
        rows, moments = [], []
        for _, blocks, count in parts:
            columns = [
                _snapshot_features(
                    np.atleast_1d(blocks[place].rawData)
                    if np.asarray(blocks[place].rawData).dtype == object
                    else np.atleast_2d(blocks[place].rawData)
                )
                for place in places
            ]
            speed = np.broadcast_to(
                np.atleast_1d(np.asarray(blocks[places[0]].RPM, dtype=np.float64)),
                (count,),
            )
            rows.append(np.column_stack([*columns, speed]))
            moments.append(
                pd.to_datetime(
                    pd.Series(np.atleast_1d(blocks[places[0]].time).astype(str)),
                    errors="coerce",
                ).to_numpy()
            )
        values, moments = np.concatenate(rows), np.concatenate(moments)
        order = np.argsort(moments, kind="stable")
        channels = [
            f"vibration {place}, {feature}" for place in places for feature in features
        ] + ["shaft speed"]
        yield Stretch("sca_bearing", f"case_{parts[0][0]}", channels, values[order])


def upm_bearing(public):
    """A spherical roller bearing on a test bench, sound and with defects cut into its rollers.

    Three accelerometers, 1.2 million values each per run, at one of three
    shaft speeds. `UPM_PIECES` pieces of a run are taken, spread over it.
    """
    from scipy.io import loadmat

    channels = ["acceleration 1", "acceleration 2", "acceleration 3"]
    for file in sorted((public / "upm_bearing").glob("*.mat")):
        data = loadmat(file, squeeze_me=True)
        values = np.column_stack(
            [np.asarray(data[f"Rod_{n}"], dtype=np.float64) for n in (1, 2, 3)]
        )
        yield from spread_pieces("upm_bearing", file.stem, channels, values, UPM_PIECES)


def rebelion(public):
    """Samsung 21700 cells aged by charging and discharging in different ways (project REBELION).

    The test system writes a row every 30 seconds: current, voltage, power
    and counters of charge and energy that start again at every step. A file
    is one session on the rig, some hours to a day of cycles. Of a cell's
    sessions `REBELION_SESSIONS` are taken, spread over its ageing, and its
    longest slow discharge or charge (a twentieth of an ampere, two days).
    """
    channels = ["current", "cell voltage", "charge counter", "energy counter", "power"]
    columns = ["Current(A)", "Voltage(V)", "Capacity(Ah)", "Energy(Wh)", "Power(W)"]
    with zipfile.ZipFile(public / "rebelion" / "dataset_REBELION.zip") as archive:
        sessions = {}
        for info in archive.infolist():
            found = re.fullmatch(
                r"dataset_REBELION/dataset/Aging/([^/]+)/(Cycles|LowRateChgDchg)/([^/]+)_record\.csv",
                info.filename,
            )
            if found:
                sessions.setdefault((found.group(1), found.group(2)), []).append(
                    (found.group(3), info)
                )
        for (cell, kind), files in sorted(sessions.items()):
            files = sorted(files, key=lambda item: item[0])
            if kind == "Cycles":
                if len(files) > REBELION_SESSIONS:
                    chosen = (
                        np.linspace(0, len(files) - 1, REBELION_SESSIONS)
                        .round()
                        .astype(int)
                    )
                    files = [files[i] for i in chosen]
            else:
                files = [max(files, key=lambda item: item[1].file_size)]
            for name, info in files:
                with archive.open(info) as stream:
                    frame = pd.read_csv(stream, usecols=columns)
                values = _numeric(frame[columns]).to_numpy(dtype=np.float64)
                label = name.split(".xlsx")[0].rsplit("_", 1)[-1]
                for start, stop in pieces(len(values))[:REBELION_PIECES]:
                    yield Stretch(
                        "rebelion",
                        f"{cell}/{kind}/{label}@{start}",
                        channels,
                        values[start:stop],
                    )


def uconn_nmc(public):
    """Forty-four NMC cells (Panasonic 18650) cycled at different rates and depths until worn out.

    The cycler writes voltage, current and a charge counter every second,
    in several files per cell. Of a cell `UCONN_PARTS` files are read, the
    first and later ones spread over its life, and put on a grid of 10
    seconds on the clock of the cycler, so that a table holds some six hours:
    a handful of cycles. `UCONN_PIECES` pieces are taken per file.
    """
    channels = ["cell voltage", "current", "charge counter"]
    columns = ["Voltage (V)", "Current (A)", "Capacity (Ah)"]
    when = "Date (yyyy.mm.dd hh.mm.ss)"
    with zipfile.ZipFile(public / "uconn_nmc" / "cycling_data.zip") as archive:
        parts = {}
        for name in archive.namelist():
            found = re.fullmatch(
                r"cycling_data/cycling_cell_(\d+)_part(\d+)\.csv", name
            )
            if found:
                parts.setdefault(int(found.group(1)), []).append(
                    (int(found.group(2)), name)
                )
        for cell in sorted(parts):
            files = sorted(parts[cell])
            if len(files) > UCONN_PARTS:
                chosen = np.linspace(0, len(files) - 1, UCONN_PARTS).round().astype(int)
                files = [files[i] for i in chosen]
            for number, name in files:
                grids, start = [], None
                with archive.open(name) as stream:
                    for chunk in pd.read_csv(
                        stream, usecols=[when, *columns], chunksize=2_000_000
                    ):
                        moment = pd.to_datetime(
                            chunk[when], format="%Y-%m-%d %H:%M:%S", errors="coerce"
                        )
                        chunk = chunk[moment.notna().to_numpy()]
                        moment = moment.dropna()
                        if start is None:
                            start = moment.iloc[0]
                        row = (
                            ((moment - start).dt.total_seconds() // UCONN_SECONDS)
                            .astype(np.int64)
                            .to_numpy()
                        )
                        grouped = _numeric(chunk[columns]).groupby(row, sort=True)
                        grids.append(
                            pd.concat(
                                [
                                    grouped[columns[:2]].mean(),
                                    grouped[columns[2:]].last(),
                                ],
                                axis=1,
                            )
                        )
                grid = pd.concat(grids)
                grid = grid[~grid.index.duplicated(keep="last")].sort_index()
                values = grid.to_numpy(dtype=np.float64)
                breaks = np.flatnonzero(np.diff(grid.index.to_numpy()) > 1) + 1
                for a, b in _spread_over(
                    [0, *breaks.tolist(), len(values)], UCONN_PIECES
                ):
                    yield Stretch(
                        "uconn_nmc",
                        f"cell{cell:02d}_part{number}@{a}",
                        channels,
                        values[a:b],
                    )


def fmoc_composites(public):
    """Seven composite laminates fatigued until they break, listened to for acoustic emission (F-MOC).

    The acoustic emission system keeps two things in a database per
    specimen: the two signals of the test rig, a hundred times a second, and
    every burst of sound the sensor heard (some hundred thousand of them),
    with its size. Two kinds of stretch are made of it. By the second: the
    highest and the lowest of each rig signal, the number of bursts, their
    energy (as a logarithm), the largest amplitude and the mean duration.
    And the rig signals as they are, `FMOC_FAST_PIECES` pieces per specimen.
    The second rig signal is a flag (0 or 1) and a covariate only. The
    camera images are not read.
    """
    import sqlite3

    folder = public / "fmoc_composites"
    extracted = folder / "extracted"
    with zipfile.ZipFile(folder / "dataset.zip") as archive:
        names = sorted(
            name
            for name in archive.namelist()
            if re.fullmatch(r"ACOUSTIC/spec\d+\.pridb", name)
        )
        for name in names:  # a database has to be a file of its own to be opened
            target = extracted / Path(name).name
            if not target.is_file():
                extracted.mkdir(exist_ok=True)
                temporary = target.with_suffix(".part")
                with archive.open(name) as source, open(temporary, "wb") as stream:
                    while block := source.read(1 << 24):
                        stream.write(block)
                temporary.replace(target)
    slow = [
        "rig signal 1, highest",
        "rig signal 1, lowest",
        "rig signal 2, highest",
        "rig signal 2, lowest",
        "bursts",
        "burst energy (log)",
        "largest amplitude",
        "mean duration",
    ]
    for name in names:
        specimen = Path(name).stem
        database = sqlite3.connect(
            f"file:{(extracted / Path(name).name).as_posix()}?mode=ro", uri=True
        )
        try:
            rig = pd.read_sql_query(
                "select Time, PA0, PA1 from ae_data where SetType = 1 order by Time",
                database,
            )
            hits = pd.read_sql_query(
                "select Time, Amp, Dur, Eny from ae_data where SetType = 2 order by Time",
                database,
            )
        finally:
            database.close()
        rig = _numeric(rig).dropna()
        second = (rig["Time"] * FMOC_TICK).astype(np.int64)
        grouped = rig.groupby(second, sort=True)
        by_second = pd.concat(
            [
                grouped["PA0"].max(),
                grouped["PA0"].min(),
                grouped["PA1"].max(),
                grouped["PA1"].min(),
            ],
            axis=1,
        )
        by_second.columns = slow[:4]
        heard = (
            _numeric(hits)
            .dropna()
            .groupby((hits["Time"] * FMOC_TICK).astype(np.int64), sort=True)
        )
        bursts = pd.concat(
            [
                heard["Amp"].size(),
                np.log10(heard["Eny"].sum().clip(lower=1.0)),
                heard["Amp"].max(),
                heard["Dur"].mean(),
            ],
            axis=1,
        )
        bursts.columns = slow[4:]
        table = by_second.join(bursts, how="left")
        table[slow[4:]] = table[slow[4:]].fillna(0.0)  # a second without a burst
        values = table.to_numpy(dtype=np.float64)
        breaks = np.flatnonzero(np.diff(table.index.to_numpy()) > 1) + 1
        for start, stop in _spread_over(
            [0, *breaks.tolist(), len(values)], FMOC_PIECES
        ):
            yield Stretch(
                "fmoc_composites",
                f"{specimen}@{start}",
                slow,
                values[start:stop],
                covariate_only=frozenset(slow[2:4]),
            )
        fast = rig[["PA0", "PA1"]].to_numpy(dtype=np.float64)
        yield from spread_pieces(
            "fmoc_composites",
            f"{specimen}/rig",
            ["rig signal 1", "rig signal 2"],
            fast,
            FMOC_FAST_PIECES,
            covariate_only=frozenset(("rig signal 2",)),
        )


# Sources added on 2026-12-13 ------------------------------------------------


def rzeszow_milling(public):
    """Fourteen milling cutters used until they failed (Rzeszów University of Technology).

    A cycle is one milling pass of 1 to 2 minutes, recorded by eight
    accelerometers at 25 kHz and twelve current clamps at 500 Hz. Only a few
    cycles per cutter were fetched, spread over its life, out of the 25 GB
    archive (folder `cycles`: one parquet file per cycle, the publisher's
    numbers unchanged). Of a cycle, `RZESZOW_VIBRATION_PIECES` pieces of the
    vibration are taken, and the currents of phase L1 of the four motors
    (spindle, X, Y, Z axes) over the whole cycle. The file puts the current
    readings beside the vibration row by row on their own clock (2 ms), and
    the clamps report a new value only about every 0.2 s, so every
    `RZESZOW_CURRENT_EVERY`-th current reading is kept: a cycle's currents
    are then one stretch of some 600 rows.
    """
    folder = public / "rzeszow_milling" / "cycles"
    vibration = [
        "Accelerometer - Spindle +Y",
        "Accelerometer - Spindle -Z",
        "Accelerometer - Spindle -X",
        "Accelerometer - X Driving axle +Z",
        "Accelerometer - X Driving axle -X",
        "Accelerometer - Y Driving axle +Z",
        "Accelerometer - Y Driving axle +Y",
        "Accelerometer - Y Driving axle -X",
    ]
    currents = [
        "Current - Spindle L1",
        "Current - Driving axle X L1",
        "Current - Driving axle Y L1",
        "Current - Driving axle Z L1",
    ]
    for file in sorted(folder.glob("*.parquet")):
        frame = pd.read_parquet(
            file, columns=[*vibration, "Timestamps - Current", *currents]
        )
        yield from spread_pieces(
            "rzeszow_milling",
            f"{file.stem}/vibration",
            vibration,
            frame[vibration].to_numpy(dtype=np.float64),
            RZESZOW_VIBRATION_PIECES,
        )
        readings = frame.loc[
            np.isfinite(frame["Timestamps - Current"].to_numpy()), currents
        ]
        yield Stretch(
            "rzeszow_milling",
            f"{file.stem}/current",
            currents,
            readings.to_numpy(dtype=np.float64)[::RZESZOW_CURRENT_EVERY],
        )


def milling_force_wear(public):
    """Three end mills worn down over a thousand cuts each, cutting forces measured (tools T01-T03).

    Every cut of 4.4 s was recorded by a Kistler dynamometer at 25 kHz in
    three directions. Two views: `FORCE_CUTS` cuts per tool, spread over its
    life, as recorded (`FORCE_PIECES` pieces each); and the whole life of the
    tool with one row per cut: the mean and the root mean square of each
    force over the cut.
    """
    import h5py

    forces = ["force x", "force y", "force z"]
    per_cut = [f"{f}, mean" for f in forces] + [f"{f}, rms" for f in forces]
    for file in sorted((public / "milling_force_wear" / "raw").glob("T*.h5")):
        tool = file.stem
        with h5py.File(file, "r") as data:
            force = data["force_N"]
            cuts = force.shape[0]
            chosen = set(
                np.linspace(0, cuts - 1, FORCE_CUTS).round().astype(int).tolist()
            )
            rows = []
            for start in range(0, cuts, 16):  # a few cuts at a time: 21 MB
                block = np.asarray(force[start : start + 16], dtype=np.float64)
                for offset, cut in enumerate(block):
                    rows.append(np.r_[cut.mean(axis=0), np.sqrt((cut**2).mean(axis=0))])
                    if start + offset in chosen:
                        yield from spread_pieces(
                            "milling_force_wear",
                            f"{tool}/cut_{start + offset}",
                            forces,
                            cut,
                            FORCE_PIECES,
                        )
        yield Stretch("milling_force_wear", f"{tool}/by_cut", per_cut, np.asarray(rows))


def steel_fatigue_dfos(public):
    """Four steel beams with cut-outs in their web, bent in fatigue until cracks grew: strain along an optical fibre.

    Every 10,000 load cycles the test stopped at the top load for about 15 s
    while the fibre was read twice a second at 1,649 places. Those readings,
    one hold after the other, make a stretch of about 1,400 rows per beam:
    blocks of some 29 rows, a block for every 10,000 cycles, in which the
    strain near the cut-out corners changes as the cracks grow. Read are the
    `DFOS_POINTS` places whose strain changed most from the first hold to the
    last (no two closer than four places along the fibre).
    """
    import h5py

    for file in sorted(
        (public / "steel_fatigue_dfos").glob("Specimen*_dfos_fatigue.h5")
    ):
        with h5py.File(file, "r") as data:
            holds = sorted(key for key in data if key.startswith("measurement_cycle_"))
            blocks = [
                np.asarray(data[key]["strain_upper_load"], dtype=np.float64)
                for key in holds
            ]
        values = np.concatenate(blocks)
        present = np.isfinite(values).mean(axis=0)
        with warnings.catch_warnings():  # places never read give an empty mean
            warnings.simplefilter("ignore", RuntimeWarning)
            change = np.abs(
                np.nanmean(blocks[-1], axis=0) - np.nanmean(blocks[0], axis=0)
            )
        chosen = []
        for place in np.argsort(-np.nan_to_num(change, nan=-1.0)):
            if present[place] >= 0.9 and all(
                abs(place - other) > 3 for other in chosen
            ):
                chosen.append(int(place))
            if len(chosen) == DFOS_POINTS:
                break
        chosen.sort()
        yield Stretch(
            "steel_fatigue_dfos",
            file.stem.split("_")[0],
            [f"strain at place {place}" for place in chosen],
            values[:, chosen],
        )


def supercap_discharge(public):
    """Supercapacitors of six makers (25 F and 50 F) discharged from 3 V (University of Innsbruck).

    Each file holds one curve of the voltage, recorded every 10 ms for 40 s
    to an hour. The curve is put on a grid of about `SUPERCAP_ROWS` rows (the
    mean of each step), so that a table holds one whole curve. The file's
    column of differences is computed and not read.
    """
    for archive_file in sorted((public / "supercap_discharge").rglob("*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
                lines = archive.read(name).decode("utf-8", "replace").splitlines()
                if "time,value,derivative" not in lines:
                    continue
                first = lines.index("time,value,derivative") + 1
                curve = np.array(
                    [
                        line.split(",")[:2]
                        for line in lines[first:]
                        if line.count(",") >= 2
                    ],
                    dtype=np.float64,
                )
                clock = curve[:, 0] - curve[0, 0]
                step = max(0.01, clock[-1] / SUPERCAP_ROWS)
                values, _ = _grid_means(clock, curve[:, 1:2], step)
                yield Stretch(
                    "supercap_discharge", Path(name).stem, ["voltage"], values
                )


def tampere_supercapacitor(public):
    """Flexible supercapacitors charged and discharged 10,000 times (Tampere University).

    Cycler logs (MACCOR) of six devices: the long-term cycling at two current
    densities, and the tests before and after it. A log has a row whenever
    the cycler recorded one (about 2,000 rows for 10,000 cycles), so rows
    are not evenly spaced in time. The current is set by the test programme
    and is a covariate only.
    """
    channels = ["voltage", "current", "capacity"]
    columns = ["Voltage [V]", "Current [A]", "Cap. [Ah]"]
    for archive_file in sorted(
        (public / "tampere_supercapacitor_cycling").glob("*.zip")
    ):
        with zipfile.ZipFile(archive_file) as archive:
            for name in sorted(
                n for n in archive.namelist() if n.upper().endswith(".TXT")
            ):
                lines = archive.read(name).decode("latin-1").splitlines()
                header = next(
                    (i for i, line in enumerate(lines) if line.startswith("Rec\t")),
                    None,
                )
                if header is None:
                    continue
                frame = pd.read_csv(
                    io.StringIO("\n".join(lines[header:])), sep="\t", index_col=False
                )
                values = _numeric(frame[columns]).to_numpy(dtype=np.float64)
                yield Stretch(
                    "tampere_supercapacitor",
                    f"{archive_file.stem}/{Path(name).stem}",
                    channels,
                    values,
                    covariate_only=frozenset(("current",)),
                )


def fuel_cell_stack(public):
    """A 22-cell fuel cell stack (200 W) in three accelerated stress tests of 24 to 104 hours (FCLAB).

    The load is switched between levels in a square wave while the stack
    ages; voltages, temperatures, pressures and flows are logged once or
    twice a second. A log is the sessions of a campaign one after the other,
    each with its own clock from zero; a session is put on a grid of
    `FUEL_CELL_STACK_SECONDS` seconds (the mean of each step) and cut where
    the log pauses. Two views: `FUEL_CELL_STACK_PIECES` pieces per campaign
    on that grid, and every session by the minute, in which the slow loss of
    voltage shows. The current is set by the test and is a covariate only.
    """
    columns = {
        "current_A": "current",
        "stack_voltage_V": "stack voltage",
        "cell_01_V": "cell 1 voltage",
        "cell_11_V": "cell 11 voltage",
        "cell_22_V": "cell 22 voltage",
        "coolant_outlet_T_C": "coolant outlet temperature",
        "cathode_pressure_mbar": "cathode pressure",
        "air_flow_NL_min": "air flow",
        "h2_flow_NL_min": "hydrogen flow",
        "resistance_mohm": "resistance",
    }
    options = {"covariate_only": frozenset(("current",))}
    folder = public / "fuel_cell_stack" / "AST dataset" / "continuous"
    for file in sorted(folder.glob("*.csv")):
        frame = _numeric(pd.read_csv(file, usecols=["time_s", *columns])).dropna(
            subset=["time_s"]
        )
        clock = frame["time_s"].to_numpy()
        values = frame[list(columns)].to_numpy(dtype=np.float64)
        campaign = file.stem.split(". ", 1)[-1]
        sessions = [0, *(np.flatnonzero(np.diff(clock) < 0) + 1).tolist(), len(clock)]
        fast = []
        for number, (first, last) in enumerate(zip(sessions[:-1], sessions[1:])):
            grid, edges = _grid_means(
                clock[first:last], values[first:last], FUEL_CELL_STACK_SECONDS
            )
            fast += [(number, grid, a, b) for a, b in zip(edges[:-1], edges[1:])]
            slow, slow_edges = _grid_means(
                clock[first:last], values[first:last], FUEL_CELL_STACK_MINUTES
            )
            for a, b in zip(slow_edges[:-1], slow_edges[1:]):
                yield Stretch(
                    "fuel_cell_stack",
                    f"{campaign}/session_{number}/minute@{a}",
                    list(columns.values()),
                    slow[a:b],
                    **options,
                )
        whole = [
            (n, grid, a + start, a + stop)
            for n, grid, a, b in fast
            for start, stop in pieces(b - a)
        ]
        for number, grid, start, stop in _spread(whole, FUEL_CELL_STACK_PIECES):
            yield Stretch(
                "fuel_cell_stack",
                f"{campaign}/session_{number}/seconds@{start}",
                list(columns.values()),
                grid[start:stop],
                **options,
            )


def dlr_axial_bearing(public):
    """Axial ball bearings with spalls of six sizes under four loads (DLR and Tekniker).

    One accelerometer, 30 s at 25.6 kHz per recording; `DLR_PIECES` pieces
    of each, spread over it.
    """
    from scipy.io import loadmat

    for file in sorted((public / "dlr_axial_bearing").glob("*.mat")):
        signal = np.asarray(
            loadmat(file, squeeze_me=True)["y_ini"], dtype=np.float64
        ).reshape(-1, 1)
        yield from spread_pieces(
            "dlr_axial_bearing", file.stem, ["acceleration"], signal, DLR_PIECES
        )


def orc_turbogenerator(public):
    """A 300 kW turbogenerator of an organic Rankine cycle plant, run up and down (IMP PAN, 2023).

    Three kinds of record. Shaft vibration next to the two journal bearings,
    as the publisher reduced it per window of whole revolutions (at most 1 s
    and 25 rpm): amplitude of the once-per-turn and four-per-turn motion and
    the shaft position, with the speed as a covariate only; the windows of a
    run-up are not evenly spaced. The run-down file "for calibration" holds
    other windows of test 1's recording and is not read. The plant's process readings every 20 s
    during the main test. And the speed log (`ORC_SPEED_PIECES` pieces).
    """
    archive = zipfile.ZipFile(public / "orc_turbogenerator" / "zenodo_dane.zip")
    with archive:
        for name in sorted(
            n for n in archive.namelist() if n.startswith("measurements/vibration_1X_")
        ):
            if (
                "rundown_calibration" in name
            ):  # windows of the same run-down as test 1's whole recording
                continue
            frame = _numeric(pd.read_csv(io.BytesIO(archive.read(name))))
            channels, columns = ["speed"], [frame["speed_rpm"]]
            for bearing in ("front", "rear"):
                for direction in ("H", "V"):
                    stem = f"{bearing}_{direction}"
                    channels.append(f"{bearing} {direction} 1X amplitude")
                    columns.append(
                        np.hypot(
                            frame[f"{stem}_1X_real_um"], frame[f"{stem}_1X_imag_um"]
                        )
                    )
                    for column, label in (
                        (f"{stem}_dc_um", "position"),
                        (f"{stem}_4X_amp_um", "4X amplitude"),
                    ):
                        if column in frame.columns:
                            channels.append(f"{bearing} {direction} {label}")
                            columns.append(frame[column])
                if f"{bearing}_casing_1X_real_um" in frame.columns:
                    channels.append(f"{bearing} casing 1X amplitude")
                    columns.append(
                        np.hypot(
                            frame[f"{bearing}_casing_1X_real_um"],
                            frame[f"{bearing}_casing_1X_imag_um"],
                        )
                    )
            yield Stretch(
                "orc_turbogenerator",
                Path(name).stem,
                channels,
                np.column_stack(columns).astype(np.float64),
                covariate_only=frozenset(("speed",)),
            )
        for name in sorted(
            n for n in archive.namelist() if n.startswith("measurements/process_data_")
        ):
            frame = _numeric(
                pd.read_csv(io.BytesIO(archive.read(name))).drop(
                    columns=["plant_time", "time_min"]
                )
            )
            yield Stretch(
                "orc_turbogenerator",
                Path(name).stem,
                list(frame.columns),
                frame.to_numpy(dtype=np.float64),
                covariate_only=frozenset(("speed_rpm",)),
            )
        for name in sorted(
            n
            for n in archive.namelist()
            if n.startswith("measurements/rotational_speed_")
        ):
            frame = _numeric(pd.read_csv(io.BytesIO(archive.read(name))))
            yield from spread_pieces(
                "orc_turbogenerator",
                Path(name).stem,
                ["speed"],
                frame[["speed_rpm"]].to_numpy(dtype=np.float64),
                ORC_SPEED_PIECES,
            )


def engine_journal_bearing(public):
    """Main journal bearings of a combustion engine on a shaker in a climatic chamber (NUST, Air University).

    Healthy and faulty bearings at two speeds, five temperatures and three
    humidities. Each file is a log of the vibration controller, a row every
    3.4 ms: the level it was asked for (demand) and reached (control), its
    drive output, three accelerometers and the kurtosis it computed for
    them. Demand, drive and kurtosis are covariates only. `ENGINE_BEARING_FILES`
    of the CSV logs are read, spread over them; the record's larger archive
    holds its logs as Word and RTF reports only, and those are not read.
    """
    keep = {
        "Demand 1": "demand",
        "Control 1": "control",
        "Output Drive 1": "drive output",
        "Channel 1": "acceleration 1",
        "Channel 2": "acceleration 2",
        "Channel 3": "acceleration 3",
        "Channel 1 Kurtosis": "kurtosis 1",
        "Channel 2 Kurtosis": "kurtosis 2",
        "Channel 3 Kurtosis": "kurtosis 3",
    }
    settings = frozenset(
        ("demand", "drive output", "kurtosis 1", "kurtosis 2", "kurtosis 3")
    )
    files = []
    for archive_file in sorted((public / "engine_journal_bearing").glob("*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            files += [
                (archive_file, n)
                for n in sorted(archive.namelist())
                if n.lower().endswith(".csv")
            ]
    for archive_file, name in _spread(files, ENGINE_BEARING_FILES):
        with zipfile.ZipFile(archive_file) as archive:
            frame = pd.read_csv(io.BytesIO(archive.read(name)))
        frame = _numeric(frame[[c for c in keep if c in frame.columns]]).rename(
            columns=keep
        )
        label = re.sub(r"[^A-Za-z0-9%.-]+", "_", "/".join(Path(name).parts[-5:]))
        yield Stretch(
            "engine_journal_bearing",
            label,
            list(frame.columns),
            frame.to_numpy(dtype=np.float64),
            covariate_only=settings & set(frame.columns),
        )


def dgen_turbofan(public):
    """A DGEN 380 turbofan engine on a test bench, with and without four outlet guide vanes (Safran Tech).

    Four recordings of 40 s at 40.96 kHz, at a steady speed: nine
    accelerometer channels (three sensors, three axes) and eleven
    microphones. The two kinds of sensor are dealt into tables apart;
    `DGEN_PIECES` pieces of each recording and kind. The engine readings
    once a second (40 rows) are too short for a table and are not read.
    """
    from scipy.io import loadmat

    kinds = {
        "vibration": [f"acc{n}_{axis}" for n in (1, 2, 3) for axis in "XYZ"],
        "sound": [f"mic{n}" for n in range(1, 12)],
    }
    for file in sorted((public / "dgen_turbofan").glob("Desir_II_configuration_*.mat")):
        for kind, names in kinds.items():
            data = loadmat(file, variable_names=names, squeeze_me=True)
            values = np.column_stack(
                [np.asarray(data[n], dtype=np.float64) for n in names]
            )
            del data
            yield from spread_pieces(
                "dgen_turbofan", f"{file.stem}/{kind}", names, values, DGEN_PIECES
            )


def screw_driving(public):
    """Screws driven into plastic parts by an automated screwdriver, six scenarios (TU Dortmund).

    Every run is the screwdriver's own record of its four steps (finding the
    hole, forming the thread, pre-tightening, tightening): torque and angle
    every 1.2 ms, about 600 rows. The steps are joined into one stretch per
    run. The gradient the controller computes and the empty channels of the
    second sensor are not read. `SCREW_RUNS` runs per scenario, spread over
    them (in one scenario the same parts are screwed again and again, so the
    thread wears).
    """
    import json as json_module

    for archive_file in sorted((public / "screw_driving").glob("s*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            names = sorted(n for n in archive.namelist() if n.endswith(".json"))
            for name in _spread(names, SCREW_RUNS):
                run = json_module.loads(archive.read(name))
                parts = [
                    np.column_stack(
                        [step["graph"]["torque values"], step["graph"]["angle values"]]
                    )
                    for step in run.get("tightening steps", [])
                    if step.get("graph", {}).get("torque values")
                ]
                if parts:
                    yield Stretch(
                        "screw_driving",
                        f"{archive_file.stem}/{Path(name).stem}",
                        ["torque", "angle"],
                        np.concatenate(parts).astype(np.float64),
                    )


def machine_tool_heating(public):
    """A large five-axis machining centre run to warm up its axes, 25 hours (UPV/EHU, November 2024).

    Two logs, both once a second: the machine control (load, temperature and
    speed of the X, Y, Z axes and the spindle) and sensors on the structure
    (49 thermocouples and 14 bars that measure deformation). The workbooks
    were converted once to CSV (folder `converted`). Two views:
    `HEATING_PIECES` pieces of the drive readings by the second, and both
    logs together on a grid of `HEATING_SECONDS` seconds (a selection of
    bars and thermocouples spread over the machine). Speeds are set by the
    programme and are covariates only.
    """
    folder = public / "machine_tool_heating" / "converted"
    control = _numeric(
        pd.read_csv(folder / "CNCVariables6to8November2024__Data.csv").drop(
            columns=["Date"]
        )
    )
    sensors = _numeric(
        pd.read_csv(folder / "SensorData6To8November2024__Data.csv").drop(
            columns=["Date"]
        )
    )
    drives = {
        **{f"{axis}AxisLoad": f"{axis} axis load" for axis in "XYZ"},
        "SPAxisLoad": "spindle load",
        **{f"{axis}AxisTemperature": f"{axis} axis temperature" for axis in "XYZ"},
        "SPAxisTemperature": "spindle temperature",
        **{f"{axis}AxisSpeed": f"{axis} axis speed" for axis in "XYZ"},
        "SPActualSpeed": "spindle speed",
    }
    speeds = frozenset(
        ("X axis speed", "Y axis speed", "Z axis speed", "spindle speed")
    )
    start = min(control["Timestamp"].min(), sensors["Timestamp"].min())
    grid, edges = _grid_means(
        control["Timestamp"] - start,
        control[list(drives)].to_numpy(dtype=np.float64),
        1,
    )
    for first, last in _spread_over(edges, HEATING_PIECES):
        yield Stretch(
            "machine_tool_heating",
            f"drives@{first}",
            list(drives.values()),
            grid[first:last],
            covariate_only=speeds,
        )
    structure = {
        **{f"Bar_{n:02d}": f"deformation bar {n}" for n in (1, 4, 7, 10, 13)},
        **{
            f"Thermocouple_{n:02d}": f"thermocouple {n}"
            for n in (1, 8, 15, 22, 29, 36, 43, 49)
        },
    }
    slow_drives = {
        "SPAxisTemperature": "spindle temperature",
        "SPAxisLoad": "spindle load",
        "SPActualSpeed": "spindle speed",
    }

    def by_steps(
        log, columns
    ):  # means per step of HEATING_SECONDS, indexed by the step
        step = ((log["Timestamp"] - start) // HEATING_SECONDS).astype(np.int64)
        return log[list(columns)].rename(columns=columns).groupby(step).mean()

    both = by_steps(sensors, structure).join(
        by_steps(control, slow_drives), how="inner"
    )
    breaks = np.flatnonzero(np.diff(both.index.to_numpy()) > 1) + 1
    values = both.to_numpy(dtype=np.float64)
    for first, last in zip([0, *breaks.tolist()], [*breaks.tolist(), len(values)]):
        yield Stretch(
            "machine_tool_heating",
            f"structure@{first}",
            list(both.columns),
            values[first:last],
            covariate_only=frozenset(("spindle speed",)),
        )


def hust_bearing(public):
    """Ball bearings of five types with faults of six kinds, three loads (Hanoi University of Science and Technology).

    One accelerometer at 51.2 kHz, 10 s per recording; `HUST_BEARING_PIECES`
    pieces of each. The speed channels in some files are not read.
    """
    from scipy.io import loadmat

    for file in sorted((public / "hust_bearing").rglob("*.mat")):
        signal = np.asarray(
            loadmat(file, variable_names=["data"], squeeze_me=True)["data"],
            dtype=np.float64,
        )
        yield from spread_pieces(
            "hust_bearing",
            file.stem,
            ["acceleration"],
            signal.reshape(-1, 1),
            HUST_BEARING_PIECES,
        )


def ottawa_bearing(public):
    """Bearings, healthy and with faults, while the shaft speeds up or slows down (University of Ottawa).

    Sixty recordings of 10 s at 200 kHz: an accelerometer and the signal of
    the shaft encoder, which is a covariate only. `OTTAWA_PIECES` pieces of
    each recording, spread over it.
    """
    from scipy.io import loadmat

    for file in sorted((public / "ottawa_bearing").rglob("*.mat")):
        data = loadmat(file, variable_names=["Channel_1", "Channel_2"], squeeze_me=True)
        values = np.column_stack(
            [
                np.asarray(data["Channel_1"], dtype=np.float64),
                np.asarray(data["Channel_2"], dtype=np.float64),
            ]
        )
        yield from spread_pieces(
            "ottawa_bearing",
            file.stem,
            ["acceleration", "encoder"],
            values,
            OTTAWA_PIECES,
            covariate_only=frozenset(("encoder",)),
        )


def _snapshot_figures(signal):
    """Root mean square, peak and kurtosis of each column of a vibration snapshot."""
    centred = signal - signal.mean(axis=0)
    rms = np.sqrt((centred**2).mean(axis=0))
    with np.errstate(all="ignore"):
        kurtosis = (centred**4).mean(axis=0) / rms**4
    return np.r_[rms, np.abs(centred).max(axis=0), kurtosis]


def xjtu_sy_bearing(public):
    """Rolling bearings run until they failed, XJTU-SY (Xi'an Jiaotong University and Changxing Sumyoung).

    Two accelerometers (horizontal, vertical) at 25.6 kHz, a snapshot of
    1.28 s every minute until the bearing failed; ten bearings at two of the
    three operating conditions (the Zenodo upload holds two). The archives
    were unpacked once (folder `extracted`). Two views: the whole life with
    one row per minute (root mean square, peak and kurtosis of each axis),
    and `XJTU_SNAPSHOTS` snapshots spread over the life as recorded
    (`XJTU_PIECES` pieces each).
    """
    axes = ["horizontal", "vertical"]
    figures = [
        f"{axis} {figure}" for figure in ("rms", "peak", "kurtosis") for axis in axes
    ]
    root = public / "xjtu_sy_bearing" / "extracted"
    for bearing in sorted(path.parent for path in root.rglob("1.csv")):
        files = sorted(
            bearing.glob("*.csv"),
            key=lambda path: int(path.stem) if path.stem.isdigit() else -1,
        )
        files = [path for path in files if path.stem.isdigit()]
        chosen = {path.stem for path in _spread(files, XJTU_SNAPSHOTS)}
        label = f"{bearing.parent.name}/{bearing.name}"
        rows = []
        for path in files:
            signal = _numeric(pd.read_csv(path)).to_numpy(dtype=np.float64)[:, :2]
            rows.append(_snapshot_figures(signal))
            if path.stem in chosen:
                yield from spread_pieces(
                    "xjtu_sy_bearing", f"{label}/{path.stem}", axes, signal, XJTU_PIECES
                )
        yield Stretch(
            "xjtu_sy_bearing", f"{label}/by_minute", figures, np.asarray(rows)
        )


def icnc_milling(public):
    """Vibration of two CNC milling machines while they cut, with and without chatter (i-CNC, TrialsNet).

    A row of the publisher's files is one burst of 4,096 values at 10 kHz
    from a two-axis accelerometer (x and y), about every half second, with
    the spindle speed. `ICNC_BURSTS` bursts per test are read, spread over
    the file (the 3 GB archive is read as a stream and only the chosen rows
    are parsed). The chatter labels are not read.
    """
    folder = public / "icnc_milling"
    for archive_file in sorted(folder.glob("*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            for info in sorted(archive.infolist(), key=lambda i: i.filename):
                if not info.filename.endswith(".csv"):
                    continue
                with archive.open(info) as stream:
                    header = stream.readline().decode("utf-8").strip().split(",")
                    x = [
                        i
                        for i, name in enumerate(header)
                        if name.startswith("x_channel_")
                    ]
                    y = [
                        i
                        for i, name in enumerate(header)
                        if name.startswith("y_channel_")
                    ]
                    first = stream.readline()
                    every = max(1, info.file_size // max(1, len(first)) // ICNC_BURSTS)
                    for number, line in enumerate(itertools.chain([first], stream)):
                        if number % every:
                            continue
                        fields = line.decode("utf-8").rstrip().split(",")
                        if len(fields) != len(header):
                            continue
                        burst = np.column_stack(
                            [
                                np.asarray([fields[i] for i in x], dtype=np.float64),
                                np.asarray([fields[i] for i in y], dtype=np.float64),
                            ]
                        )
                        for start, stop in pieces(len(burst)):
                            yield Stretch(
                                "icnc_milling",
                                f"{Path(info.filename).stem}/{number}@{start}",
                                ["vibration x", "vibration y"],
                                burst[start:stop],
                            )


def trochoidal_milling(public):
    """Trochoidal milling with end mills of 8, 10 and 12 mm, 72 tests (UPV/EHU and Tecnológico de Monterrey).

    Cutting forces in three directions from a Kistler dynamometer at 25 kHz,
    a log of three tests (115 s) per file; `TROCHOIDAL_PIECES` pieces of each.
    And the spindle power, about 15 times a second, a log per three tests.
    The folder of files marked as an error copy is not read.
    """
    with zipfile.ZipFile(
        public / "trochoidal_milling" / "Trochoidal_Milling_Dataset.zip"
    ) as archive:
        names = sorted(
            n for n in archive.namelist() if re.search(r"/D\d+/\d+txt/[^/]+\.txt$", n)
        )
        for name in names:
            label = Path(name).stem
            if label.startswith("Power "):
                frame = pd.read_csv(
                    io.BytesIO(archive.read(name)),
                    sep=";",
                    usecols=[1],
                    skipinitialspace=True,
                )
                values = _numeric(frame).to_numpy(dtype=np.float64)
                yield Stretch("trochoidal_milling", label, ["spindle power"], values)
                continue
            with archive.open(name) as stream:
                text = io.TextIOWrapper(stream, encoding="latin-1")
                for line in text:
                    if line.startswith("s\t"):  # the units below the channel names
                        break
                frame = pd.read_csv(
                    text, sep="\t", header=None, usecols=[1, 2, 3], dtype=np.float32
                )
            yield from spread_pieces(
                "trochoidal_milling",
                label,
                ["force x", "force y", "force z"],
                frame.to_numpy(dtype=np.float64),
                TROCHOIDAL_PIECES,
            )


def synchronous_generators(public):
    """Synchronous generators of 2 and 3 kVA on a laboratory bench, healthy and with internal faults (University of São Paulo).

    The machines at fixed speed: a quarter second at 960 Hz per recording,
    the three phase voltages and currents, the field current and (where
    recorded) the shaft speed. The machine at variable speed runs on a
    converter and is logged by its controller, a second at 4 kHz: the three
    phase currents and a phase voltage of the generator, two grid voltages,
    the field current, the DC-link voltage and the electrical speed. Speeds
    are covariates only. `GENERATOR_FILES` recordings per set-up, spread
    over them. Fault labels, fault currents and voltages, set-points and the
    powers the acquisition computed are not read.
    """
    fixed = {
        "2-VGERA": "voltage A",
        "3-VGERB": "voltage B",
        "4-VGERC": "voltage C",
        "6-IGERAN": "current A",
        "7-IGERBN": "current B",
        "8-IGERCN": "current C",
        "13-IFD": "field current",
        "16-Speed (rad/s)": "speed",
    }
    variable = {
        "19-Ia_gen": "current A",
        "21-Ib_gen": "current B",
        "23-Ic_gen": "current C",
        "43-Va_conv_gen": "voltage A",
        "45-Va_grid": "grid voltage A",
        "48-Vb_grid": "grid voltage B",
        "17-If_gend": "field current",
        "10-G_V_LinkDC": "DC link voltage",
        "29-Electric_Omega": "speed",
    }
    with zipfile.ZipFile(
        next((public / "synchronous_generators").rglob("*.zip"))
    ) as archive:
        groups = {}
        for name in sorted(archive.namelist()):
            if name.endswith(".csv") and "/Generators-Dataset/" in name:
                groups.setdefault(Path(name).parent.name, []).append(name)
        for setup, names in sorted(groups.items()):
            for name in _spread(names, GENERATOR_FILES):
                frame = pd.read_csv(io.BytesIO(archive.read(name)))
                frame.columns = [c.strip() for c in frame.columns]
                keep = variable if "19-Ia_gen" in frame.columns else fixed
                frame = _numeric(frame[[c for c in keep if c in frame.columns]]).rename(
                    columns=keep
                )
                yield Stretch(
                    "synchronous_generators",
                    f"{setup}/{Path(name).stem}",
                    list(frame.columns),
                    frame.to_numpy(dtype=np.float64),
                    covariate_only=frozenset(("speed",)),
                )


def _held_grid(clock, values, seconds, hold):
    """Like `_grid_means`, but steps without readings hold the step before, if the silence is at most `hold` seconds.

    For logs that write a row only when a reading changes. A longer silence
    is a pause: it is not filled and ends a stretch. Returns the rows and
    where a stretch begins.
    """
    grid, _ = _grid_means(clock, values, seconds)
    steps = np.unique((np.asarray(clock) // seconds).astype(np.int64))
    every = np.arange(steps[0], steps[-1] + 1)
    last = (
        np.searchsorted(steps, every, side="right") - 1
    )  # the step whose reading holds
    pause = np.r_[np.diff(steps) - 1 > hold // seconds, False]
    kept = (every == steps[last]) | ~pause[last]
    breaks = np.flatnonzero(np.diff(every[kept]) > 1) + 1
    return grid[last[kept]], [0, *breaks.tolist(), int(kept.sum())]


def forklift_battery(public):
    """Three prismatic lithium-ion cells aged under the load of a real forklift (Aalborg University).

    The load profile was taken from four months of a forklift in use (idle
    times removed) and run over and over at 35 to 45 °C, two weeks a round,
    with a reference test between rounds. The ageing logs of six rounds per
    cell were fetched (1, 10, 20, 30, 40, 50 where they exist): current,
    voltage, energy and temperature about once a second, in two parts per
    round, each with its own clock. The cycler writes a row when something
    changes, so a step of the grid without a row holds the reading before
    it, for at most `FORKLIFT_HOLD` seconds; a longer silence ends a
    stretch. Two views on even grids (means): `FORKLIFT_PIECES` pieces by
    `FORKLIFT_SECONDS` seconds per round, and the whole round by the minute.
    The current is the load profile and is a covariate only.
    """
    channels = ["current", "voltage", "energy", "temperature"]
    options = {"covariate_only": frozenset(("current",))}
    for file in sorted((public / "forklift_battery").rglob("Ageing.csv")):
        frame = _numeric(
            pd.read_csv(
                file,
                usecols=["Part", "Time", "Current", "Voltage", "Energy", "Temperature"],
            )
        )
        label = f"{file.parent.parent.name}/{file.parent.name}"
        fast = []
        for part, rows in frame.dropna(subset=["Time"]).groupby("Part", sort=True):
            rows = rows.sort_values("Time")
            clock = rows["Time"].to_numpy()
            values = rows[["Current", "Voltage", "Energy", "Temperature"]].to_numpy(
                dtype=np.float64
            )
            grid, edges = _held_grid(clock, values, FORKLIFT_SECONDS, FORKLIFT_HOLD)
            fast += [
                (part, grid, a + start, a + stop)
                for a, b in zip(edges[:-1], edges[1:])
                for start, stop in pieces(b - a)
            ]
            slow, slow_edges = _held_grid(clock, values, 60, FORKLIFT_HOLD)
            for a, b in zip(slow_edges[:-1], slow_edges[1:]):
                yield Stretch(
                    "forklift_battery",
                    f"{label}/part_{part}/minute@{a}",
                    channels,
                    slow[a:b],
                    **options,
                )
        for part, grid, start, stop in _spread(fast, FORKLIFT_PIECES):
            yield Stretch(
                "forklift_battery",
                f"{label}/part_{part}/seconds@{start}",
                channels,
                grid[start:stop],
                **options,
            )


def redox_flow(public):
    """Fifty-nine zero-gap redox flow battery cells (KCrPDTA | K4Fe(CN)6) cycled 50 times each (Virk, Celik, Reber).

    The galvanostatic cycling of each cell from the publisher's Battery Data
    Format files (`*/results/gcpl.bdf.parquet`): voltage, current and the
    ambient temperature, about every 2 s for some 40 hours, put on a grid of
    `REDOX_SECONDS` seconds (means). The current is set by the test and is
    a covariate only. The other tests (CV, EIS, LSV) and the instrument
    files are not read.
    """
    channels = ["voltage", "current", "ambient temperature"]
    columns = ["Voltage / V", "Current / A", "Ambient Temperature / degC"]
    with zipfile.ZipFile(public / "redox_flow" / "BatteryData.zip") as archive:
        for name in sorted(
            n for n in archive.namelist() if n.endswith("/results/gcpl.bdf.parquet")
        ):
            frame = pd.read_parquet(
                io.BytesIO(archive.read(name)), columns=["Test Time / s", *columns]
            )
            frame = (
                _numeric(frame)
                .dropna(subset=["Test Time / s"])
                .sort_values("Test Time / s")
            )
            grid, edges = _grid_means(
                frame["Test Time / s"].to_numpy(),
                frame[columns].to_numpy(dtype=np.float64),
                REDOX_SECONDS,
            )
            cell = Path(name).parent.parent.name
            for start, stop in zip(edges[:-1], edges[1:]):
                yield Stretch(
                    "redox_flow",
                    f"{cell}@{start}",
                    channels,
                    grid[start:stop],
                    covariate_only=frozenset(("current",)),
                )


def bayreuth_cells(public):
    """Forty-eight commercial lithium-ion cells aged in short cycling tests (University of Bayreuth).

    The ageing log of each cell from the Basytec tester (a cell's archive
    also holds check-ups and impedance spectra, which are not read):
    voltage, current, charge and energy, put on a grid of
    `BAYREUTH_SECONDS` seconds (means); `BAYREUTH_PIECES` pieces per cell,
    spread over the test. The current is set by the test plan and is a
    covariate only.
    """
    channels = ["voltage", "current", "charge", "energy"]
    for archive_file in sorted((public / "bayreuth_cells").glob("F*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            for name in sorted(
                n for n in archive.namelist() if n.endswith("_aging.txt")
            ):
                with archive.open(name) as stream:
                    text = io.TextIOWrapper(stream, encoding="latin-1")
                    header = None
                    for line in text:
                        if line.startswith("~Time[h]"):
                            # Some logs are separated by commas, others by spaces.
                            separator = "," if "," in line else r"\s+"
                            header = re.split(separator, line[1:].strip())
                            break
                    if header is None:
                        continue
                    frame = pd.read_csv(
                        text,
                        sep=separator,
                        header=None,
                        names=header,
                        usecols=["Time[h]", "U[V]", "I[A]", "Ah[Ah]", "Wh[Wh]"],
                    )
                frame = _numeric(frame).dropna(subset=["Time[h]"])
                grid, edges = _grid_means(
                    frame["Time[h]"].to_numpy() * 3600.0,
                    frame[["U[V]", "I[A]", "Ah[Ah]", "Wh[Wh]"]].to_numpy(
                        dtype=np.float64
                    ),
                    BAYREUTH_SECONDS,
                )
                for start, stop in _spread_over(edges, BAYREUTH_PIECES):
                    yield Stretch(
                        "bayreuth_cells",
                        f"{archive_file.stem}/{Path(name).stem}@{start}",
                        channels,
                        grid[start:stop],
                        covariate_only=frozenset(("current",)),
                    )


def blade_fatigue(public):
    """A 3.5 kW wind turbine blade shaken in fatigue for 1.8 million cycles while cracks were cut into it (ETH Zurich).

    The publisher's curated file (fetched out of the archive on its own;
    the guided-wave recordings are not read): 17 strain gauges and a
    thermocouple, 12 million readings, about seven per load cycle. During
    the test a crack was lengthened twice and the blade overloaded three
    times. Two views: `BLADE_PIECES` pieces as recorded, spread over the
    test, and the whole test with one row per `BLADE_CYCLES` load cycles
    (the strain swing of each gauge as its standard deviation, and the mean
    temperature). Read a million readings at a time.
    """
    import h5py

    file = next((public / "blade_fatigue").rglob("strains_temperature_curated.mat"))
    with h5py.File(file, "r") as data:
        gauges = [
            "strain "
            + "".join(chr(int(c)) for c in np.asarray(data[reference]).ravel())
            for reference in np.asarray(data["dmsNames"]).ravel()
        ]
        strain, temperature, cycles = data["dms"], data["tc"], data["cyclingVectInterp"]
        channels = [*gauges, "temperature"]
        total = temperature.shape[1]
        for start, stop in _spread(pieces(total), BLADE_PIECES):
            values = np.column_stack(
                [
                    np.asarray(strain[:, start:stop]).T,
                    np.asarray(temperature[0, start:stop]),
                ]
            )
            yield Stretch("blade_fatigue", f"recorded@{start}", channels, values)
        sums = {}
        for first in range(0, total, 1_000_000):
            last = min(total, first + 1_000_000)
            block = (np.asarray(cycles[first:last, 0]) // BLADE_CYCLES).astype(np.int64)
            part = pd.DataFrame(np.asarray(strain[:, first:last]).T, columns=gauges)
            part["temperature"] = np.asarray(temperature[0, first:last])
            grouped = part.groupby(block)
            for name, frame in (
                ("sum", grouped.sum()),
                ("squares", (part[gauges] ** 2).groupby(block).sum()),
                ("count", grouped.count()),
            ):
                sums[name] = (
                    frame if name not in sums else sums[name].add(frame, fill_value=0.0)
                )
        mean = sums["sum"] / sums["count"]
        swing = np.sqrt(
            (sums["squares"] / sums["count"][gauges] - mean[gauges] ** 2).clip(
                lower=0.0
            )
        )
        by_cycles = pd.concat(
            [swing.add_suffix(", swing"), mean[["temperature"]]], axis=1
        ).sort_index()
        breaks = np.flatnonzero(np.diff(by_cycles.index.to_numpy()) > 1) + 1
        values = by_cycles.to_numpy(dtype=np.float64)
        for start, stop in zip([0, *breaks.tolist()], [*breaks.tolist(), len(values)]):
            yield Stretch(
                "blade_fatigue",
                f"by_cycles@{start}",
                list(by_cycles.columns),
                values[start:stop],
            )


def hust_lfp(public):
    """Seventy-seven LFP cells (1.1 Ah) cycled to the end of their life with different discharge protocols (HUST).

    The publisher's files are Python pickles of a table per cycle; they are
    read with the loader that lets through only the names a table of numbers
    is built from. A cycle is current, voltage and capacity about every 5 s
    (some 600 rows). Two views per cell: `HUST_LFP_STRETCHES` runs of
    `HUST_LFP_CYCLES` consecutive cycles, spread over the cell's life, and
    the discharge capacity cycle by cycle over the whole life. The current
    is set by the protocol and is a covariate only.
    """
    with zipfile.ZipFile(public / "hust_lfp" / "our_data.zip") as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".pkl")):
            with archive.open(name) as stream:
                cells = _FrameUnpickler(stream).load()  # nosec B301
            for cell, record in cells.items():
                cycles = record["data"]
                numbers = sorted(cycles)
                starts = numbers[: max(1, len(numbers) - HUST_LFP_CYCLES + 1)]
                for first in _spread(starts, HUST_LFP_STRETCHES):
                    run = [
                        cycles[n]
                        for n in numbers
                        if first <= n < first + HUST_LFP_CYCLES
                    ]
                    frame = _numeric(
                        pd.concat(run)[
                            ["Current (mA)", "Voltage (V)", "Capacity (mAh)"]
                        ]
                    )
                    yield Stretch(
                        "hust_lfp",
                        f"{cell}/cycle_{first}",
                        ["current", "voltage", "capacity"],
                        frame.to_numpy(dtype=np.float64),
                        covariate_only=frozenset(("current",)),
                    )
                capacity = np.array(
                    [record["dq"][n] for n in sorted(record["dq"])], dtype=np.float64
                )
                yield Stretch(
                    "hust_lfp",
                    f"{cell}/by_cycle",
                    ["discharge capacity"],
                    capacity.reshape(-1, 1),
                )


def autobass_coin(public):
    """Coin cells (NMC|graphite) built by the AutoBASS robot, formed and cycled up to 500 times (Helmholtz Institute Ulm).

    The publisher's file of the cells that finished (47): per cell the raw
    log every 10 s, of which voltage, current and the charge and discharge
    energy are read; `AUTOBASS_PIECES` pieces per cell, spread over its
    test. The current is set by the schedule and is a covariate only.
    """
    import h5py

    names = {
        "Voltage(V)": "voltage",
        "Current(A)": "current",
        "charge_Energy(Wh)": "charge energy",
        "discharge_Energy(Wh)": "discharge energy",
    }
    with h5py.File(public / "autobass_coin" / "AutoBassPapercells.hdf5", "r") as data:
        for cell in sorted(data, key=lambda key: (len(key), key)):
            raw = data[cell].get("raw")
            if raw is None:
                continue
            present = [name for name in names if name in raw]
            values = np.column_stack(
                [np.asarray(raw[name], dtype=np.float64).ravel() for name in present]
            )
            yield from spread_pieces(
                "autobass_coin",
                cell,
                [names[name] for name in present],
                values,
                AUTOBASS_PIECES,
                covariate_only=frozenset(("current",)),
            )


# Sources added later on 2026-12-13 (collection real_add_v3) ----------------


def sic_traction_converter(public):
    """A 1 MW traction converter with 3.3 kV SiC MOSFET modules on a test rig (Czech Technical University, Mitsubishi modules).

    Three logs of the mission profile test, from the archive unpacked once
    (folder `extracted`, workbooks converted to CSV): the converter's own
    log once a second (DC-link voltage, currents, phase voltages, torque,
    motor speed as a covariate only); 31 thermocouples on the power chips
    and in the coolant about three times a second (eight of them read); and
    the laboratory's fast log every 50 µs (phase currents, a DC current and
    voltage), `SIC_FAST_PIECES` pieces of it. The scope captures of the
    parallel modules are not read.
    """
    folder = public / "sic_traction_converter" / "extracted" / "Mission profile"
    log = _numeric(pd.read_csv(folder / "fr06final.csv", sep=";"))
    electric = {
        "0x301:u_dc": "DC-link voltage",
        "0x301:i_chopper": "chopper current",
        "0x301:i_abs": "current",
        "0x301:torque": "torque",
        "0x301:Ia_ef": "phase current A",
        "0x301:Ua_ef": "phase voltage A",
        "0x301:Usw": "switching voltage",
        "0x301:rpm_mech": "motor speed",
    }
    yield Stretch(
        "sic_traction_converter",
        "mission_log",
        list(electric.values()),
        log[list(electric)].to_numpy(dtype=np.float64),
        covariate_only=frozenset(("motor speed",)),
    )
    temperatures = pd.read_csv(
        folder / "converted" / "fr06final_temperature__List1.csv"
    )
    chosen = [
        "0.10 - U1T1",
        "0.14 - U2T1",
        "0.20 - V1T1",
        "0.24 - V2T1",
        "0.32 - W1T3",
        "0.34 - W2T1",
        "0.40 - Tw_A-In",
        "0.41 - Tw_A-Out",
    ]
    names = [c.split(" - ", 1)[1] for c in chosen]
    yield Stretch(
        "sic_traction_converter",
        "chip_temperatures",
        [f"temperature {n}" for n in names],
        _numeric(temperatures[chosen]).to_numpy(dtype=np.float64),
    )
    fast = pd.read_csv(
        folder / "converted" / "lvtemporary_796899__lvtemporary_796899.csv",
        low_memory=False,
    )
    columns = [c for c in fast.columns if not c.startswith("Time")]
    values = _numeric(fast[columns]).to_numpy(dtype=np.float64)
    labels = [c.split(" - ", 1)[1] for c in columns]
    yield from spread_pieces(
        "sic_traction_converter", "fast_log", labels, values, SIC_FAST_PIECES
    )


def kaist_varying_speed(public):
    """A motor-driven bearing rig whose speed wanders between 680 and 2,460 rpm, four bearing states (KAIST, subset 3).

    Run 5 of the healthy, inner-race, outer-race and ball-fault bearing,
    300 s each, read out of the publisher's archive and kept as parquet
    files (folder of the source): two bearing housings, two axes each, at
    25.6 kHz; the three motor phase currents at 100 kHz; the speed about
    nine times a second. Three views per run: `KAIST_PIECES` pieces of the
    vibration and of the currents as recorded, and the whole run on a grid
    of `KAIST_WINDOW` s (root mean square of each vibration axis and phase
    current, and the speed, a covariate only).
    """
    folder = public / "kaist_varying_speed"
    for state in ("normal", "inner", "outer", "ball"):
        speed = pd.read_parquet(folder / f"rpm_{state}_5.parquet")
        windows, names = [], []
        for kind, rate in (("vibration", 25_600), ("current", 100_000)):
            frame = pd.read_parquet(
                folder / f"{kind}_{state}_5.parquet"
            )  # float32, kept so
            names.append(list(frame.columns))
            values = frame.to_numpy()
            del frame
            for start, stop in _spread(pieces(len(values)), KAIST_PIECES):
                yield Stretch(
                    "kaist_varying_speed",
                    f"{state}_5/{kind}@{start}",
                    names[-1],
                    values[start:stop].astype(np.float64),
                )
            size = int(rate * KAIST_WINDOW)
            rms = []
            for first in range(
                0, len(values) // size * size, 100 * size
            ):  # a hundred windows at a time
                block = values[first : first + 100 * size].astype(np.float64)
                block = block[: len(block) // size * size].reshape(
                    -1, size, values.shape[1]
                )
                rms.append(
                    np.sqrt(
                        ((block - block.mean(axis=1, keepdims=True)) ** 2).mean(axis=1)
                    )
                )
            windows.append(np.concatenate(rms))
            del values
        vibration, current = names
        rows = min(len(w) for w in windows)
        clock = (np.arange(rows) + 0.5) * KAIST_WINDOW
        rpm = np.interp(
            clock,
            speed["time"].to_numpy(dtype=np.float64),
            speed["rpm"].to_numpy(dtype=np.float64),
        )
        values = np.column_stack([windows[0][:rows], windows[1][:rows], rpm])
        channels = (
            [f"{c} rms" for c in vibration] + [f"{c} rms" for c in current] + ["speed"]
        )
        yield Stretch(
            "kaist_varying_speed",
            f"{state}_5/windows",
            channels,
            values,
            covariate_only=frozenset(("speed",)),
        )


def isu_ilcc_cells(public):
    """Lithium-polymer pouch cells aged under 63 combinations of charge rate, discharge rate and depth (ISU-ILCC).

    The reference tests of every sixth cell of release 1.0 (40 cells), from
    the publisher's files of the reference tests (JSON, encoded twice): the
    slow discharge (C/5) at the first, a middle and the last of the cell's
    17 or so reference tests, voltage with the current as a covariate only,
    put on a grid of `ISU_SECONDS` seconds (means). The cycling files
    themselves (10 GB) were not fetched.
    """
    folder = public / "isu_ilcc_cells" / "RPT_json"
    for file in sorted(folder.rglob("*.json")):
        record = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(record, str):  # most files hold their JSON as a JSON string
            record = json.loads(record)
        curves = record["QV_discharge_C_5"]
        tests = len(curves["V"])
        for test in sorted({0, tests // 2, tests - 1}):
            stamps = pd.to_datetime(
                pd.Series(curves["t"][test]), errors="coerce"
            )  # ISO dates as text
            clock = (stamps - stamps.min()).dt.total_seconds().to_numpy()
            values = np.column_stack(
                [
                    np.asarray(curves["V"][test], dtype=np.float64),
                    np.asarray(curves["I"][test], dtype=np.float64),
                ]
            )
            if len(clock) < 2:
                continue
            grid, edges = _grid_means(clock - clock[0], values, ISU_SECONDS)
            for start, stop in zip(edges[:-1], edges[1:]):
                yield Stretch(
                    "isu_ilcc_cells",
                    f"{file.stem}/test_{test}@{start}",
                    ["voltage", "current"],
                    grid[start:stop],
                    covariate_only=frozenset(("current",)),
                )
        del record, curves


def _mts_log(file):
    """The numbers of an MTS 793 export: header lines first, then a tab-separated table (blocks may repeat)."""
    # The header lines of a later block do not fit the table and are skipped, or come out as empty rows.
    try:
        frame = pd.read_csv(
            file,
            sep="\t",
            skiprows=3,
            header=0,
            low_memory=False,
            encoding="latin-1",
            on_bad_lines="skip",
        )
    except pd.errors.EmptyDataError:  # an export without a table
        return pd.DataFrame()
    frame = frame.loc[:, [c for c in frame.columns if not str(c).startswith("Unnamed")]]
    return _numeric(frame).dropna(how="any")


def cfrp_tube_fatigue(public):
    """Thin-walled CFRP tubes in multiaxial fatigue (tension and torsion, in phase and 90° out of phase), Polish National Science Centre project.

    The test machine's exports (MTS 793), per tube: the peak and valley of
    every load cycle, axial and torsional, over hours ("pp" files), and
    short snapshots of the cycles recorded from time to time. The tests
    are load-controlled, so force and torque are covariates only and the
    displacement and rotation they cause are the outcomes. A peak and the
    valley after it become one row; two views of those rows:
    `CFRP_TUBE_PIECES` pieces as recorded, and the whole test with one row
    per `CFRP_TUBE_CYCLES` cycles (means). The snapshots are joined in the
    order recorded. The acoustic emission databases are not read.
    """
    axes = {
        "Axial Force": ("Axial Displacement", "axial force", "axial displacement"),
        "Torsional Torque": ("Torsional Rotation", "torque", "torsional rotation"),
    }
    for file in sorted((public / "cfrp_tube_fatigue").glob("*.dat")):
        frame = _mts_log(file)
        load = next((name for name in axes if name in frame.columns), None)
        if load is None or len(frame) < MIN_ROWS:
            continue
        response, load_name, response_name = axes[load]
        settings = frozenset((f"{load_name}, peak", f"{load_name}, valley", load_name))
        with open(file, encoding="latin-1") as stream:
            kind = [next(stream, "") for _ in range(3)][2]
        if kind.startswith("Data Acquisition"):  # a peak and a valley of every cycle
            values = frame[load].to_numpy()
            start = 0 if values[0] > values[1] else 1
            count = (len(frame) - start) // 2
            peaks, valleys = (
                frame.iloc[start : start + 2 * count : 2],
                frame.iloc[start + 1 : start + 2 * count : 2],
            )
            pairs = np.column_stack(
                [peaks[response], valleys[response], peaks[load], valleys[load]]
            ).astype(np.float64)
            if (
                pairs[:, 2] > pairs[:, 3]
            ).mean() < 0.95:  # not a clean peak-valley sequence
                continue
            names = [
                f"{response_name}, peak",
                f"{response_name}, valley",
                f"{load_name}, peak",
                f"{load_name}, valley",
            ]
            yield from spread_pieces(
                "cfrp_tube_fatigue",
                f"{file.stem}/cycles",
                names,
                pairs,
                CFRP_TUBE_PIECES,
                covariate_only=settings,
            )
            blocks = len(pairs) // CFRP_TUBE_CYCLES
            slow = (
                pairs[: blocks * CFRP_TUBE_CYCLES]
                .reshape(blocks, CFRP_TUBE_CYCLES, -1)
                .mean(axis=1)
            )
            yield Stretch(
                "cfrp_tube_fatigue",
                f"{file.stem}/by_cycles",
                names,
                slow,
                covariate_only=settings,
            )
        else:
            yield Stretch(
                "cfrp_tube_fatigue",
                file.stem,
                [response_name, load_name],
                frame[[response, load]].to_numpy(dtype=np.float64),
                covariate_only=frozenset((load_name,)),
            )


def cfrp_lamb_waves(public):
    """Lamb waves in a unidirectional CFRP plate from -50 to 50 °C (Institute of Fluid Flow Machinery, Polish Academy of Sciences).

    An actuator on each side of the plate (dominant A0 and S0 mode, one
    archive each) sent Hann-windowed bursts of 20 to 250 kHz; seven sensors
    at 0° to 90° recorded 8,192 values at 10 MHz (50 averages). Of a
    recording the first `MAX_ROWS` values are read (the burst and its first
    reflections, about 90% of the energy); `LAMB_WAVEFORMS` recordings per
    archive, spread over temperatures and frequencies. Also the climate
    chamber's log every 5 s (temperature, humidity, the refrigeration
    pressures, heater power; set-points are covariates only),
    `LAMB_CHAMBER_PIECES` pieces of it.
    """
    from scipy.io import loadmat

    sensors = [
        f"sensor {n} ({angle}°)" for n, angle in zip(range(1, 8), range(0, 91, 15))
    ]
    chamber = {
        "CalcTemp": "temperature",
        "CalcRH": "humidity",
        "Pt100_0": "temperature probe 1",
        "Pt100_1": "temperature probe 2",
        "PrsManBS": "pressure 1",
        "PrsManAS": "pressure 2",
        "Pwr_Reg1": "heater power",
        "CurrentSetpoint0": "temperature set-point",
        "CurrentSetpoint1": "humidity set-point",
    }
    for archive_file in sorted((public / "cfrp_lamb_waves").glob("*.zip")):
        with zipfile.ZipFile(archive_file) as archive:
            names = sorted(
                n for n in archive.namelist() if n.endswith("niscope_avg_waveform.mat")
            )
            for name in _spread(names, LAMB_WAVEFORMS):
                wave = np.asarray(
                    loadmat(io.BytesIO(archive.read(name)), squeeze_me=True)[
                        "niscope_avg_waveform"
                    ],
                    dtype=np.float64,
                )
                label = "/".join(Path(name).parts[-4:-1]).replace(
                    "pzt_circ_array_CFRP_uni_Cedrat_", ""
                )
                yield Stretch(
                    "cfrp_lamb_waves", label, sensors[: wave.shape[1]], wave[:MAX_ROWS]
                )
            for name in (n for n in archive.namelist() if n.endswith(".csv")):
                log = pd.read_csv(io.BytesIO(archive.read(name)), usecols=list(chamber))
                values = _numeric(log[list(chamber)]).rename(columns=chamber)
                yield from spread_pieces(
                    "cfrp_lamb_waves",
                    f"{archive_file.stem}/chamber",
                    list(values.columns),
                    values.to_numpy(dtype=np.float64),
                    LAMB_CHAMBER_PIECES,
                    covariate_only=frozenset(
                        ("temperature set-point", "humidity set-point")
                    ),
                )


def blade_guided_waves(public):
    """Guided waves sent through a wind turbine blade every 1,000 load cycles of its fatigue test (ETH Zurich).

    The other half of the blade record whose strains are the source
    `blade_fatigue`: at every 1,000th cycle the shaker stopped and a
    piezoelectric actuator sent a 5-cycle burst at 20 to 120 kHz, recorded
    by the other transducers (averaged over repeats). Read are the bursts at
    `BLADE_WAVE_FREQUENCIES`: `BLADE_WAVEFORMS` recordings per frequency,
    spread over the test (the first `MAX_ROWS` values of each), and the
    whole test with one row per check (the root mean square of each
    sensor's recording), in which the crack extensions show.
    """
    from scipy.io import loadmat

    archive_file = next((public / "blade_guided_waves").rglob("*.zip"))
    with zipfile.ZipFile(archive_file) as archive:
        for frequency in BLADE_WAVE_FREQUENCIES:
            names = [
                n
                for n in archive.namelist()
                if "/averaged/" in n
                and n.endswith(".mat")
                and f"/5_cycles_{frequency}/" in n
            ]
            cycle = {
                n: int(re.search(r"Loading_cycle_(\d+)", n).group(1)) for n in names
            }
            names.sort(key=lambda n: (cycle[n], n))
            chosen = set(_spread(names, BLADE_WAVEFORMS))
            rows, width = [], None
            for name in names:
                data = loadmat(
                    io.BytesIO(archive.read(name)),
                    variable_names=["niscopeAvgWaveform"],
                    squeeze_me=True,
                )
                if "niscopeAvgWaveform" not in data:
                    continue
                wave = np.asarray(
                    data["niscopeAvgWaveform"], dtype=np.float64
                )  # 10,000 values at 5 MHz x 4 sensors
                wave = wave.reshape(len(wave), -1) if wave.ndim == 1 else wave
                width = width or wave.shape[1]
                if wave.shape[1] != width:
                    continue
                centred = wave - wave.mean(axis=0)
                rows.append(np.sqrt((centred**2).mean(axis=0)))
                if name in chosen:
                    yield Stretch(
                        "blade_guided_waves",
                        f"{frequency}/cycle_{cycle[name]}",
                        [f"sensor {k + 1}" for k in range(width)],
                        wave[:MAX_ROWS],
                    )
            if rows:
                yield Stretch(
                    "blade_guided_waves",
                    f"{frequency}/by_check",
                    [f"sensor {k + 1} rms" for k in range(width)],
                    np.asarray(rows),
                )


def second_life_cells(public):
    """Retired lithium-ion cells (NMC, 2.4 Ah) in a second life of cycling after their first one (Shandong University).

    The second-life phase of the ageing campaign: a log per cell every 10 s
    (current, voltage, temperature, charge and energy counters).
    `SECOND_LIFE_CELLS` cells, spread over the 86; per cell
    `SECOND_LIFE_PIECES` pieces as logged, and the cell's discharge capacity
    cycle by cycle. The current is set by the test and is a covariate only.
    The first-life phase was not fetched.
    """
    columns = {
        "Current(A)": "current",
        "Voltage(V)": "voltage",
        "Aux_Temperature_1(C)": "temperature",
        "Charge_Capacity(Ah)": "charge",
        "Discharge_Capacity(Ah)": "discharge",
    }
    with zipfile.ZipFile(
        public / "second_life_cells" / "Second_life_phase.zip"
    ) as archive:
        names = sorted(
            (n for n in archive.namelist() if n.endswith(".csv")),
            key=lambda n: int(Path(n).stem) if Path(n).stem.isdigit() else 0,
        )
        for name in _spread(names, SECOND_LIFE_CELLS):
            with archive.open(name) as stream:
                frame = _numeric(pd.read_csv(stream, usecols=["Cycle_Index", *columns]))
            frame = frame.dropna(subset=["Voltage(V)"])
            cell = Path(name).stem
            yield from spread_pieces(
                "second_life_cells",
                f"cell_{cell}",
                list(columns.values()),
                frame[list(columns)].to_numpy(dtype=np.float64),
                SECOND_LIFE_PIECES,
                covariate_only=frozenset(("current",)),
            )
            fade = (
                frame.groupby("Cycle_Index")["Discharge_Capacity(Ah)"]
                .max()
                .to_numpy(dtype=np.float64)
            )
            yield Stretch(
                "second_life_cells",
                f"cell_{cell}/by_cycle",
                ["discharge capacity"],
                fade.reshape(-1, 1),
            )


def offenburg_lfp(public):
    """Large-format LFP cells for stationary storage, aged by storage and by cycling (Offenburg University of Applied Sciences).

    The check-ups of the cells, every few hundred cycles or months: the
    capacity tests and the resistance tests as the potentiostat (BioLogic)
    exported them, voltage, current, charge and the temperature probe,
    a log per test. The complete cycling logs (2.4 GB per cell unpacked)
    are not read. The current is set by the test and is a covariate only.
    """
    columns = {
        "Ewe/V": "voltage",
        "I/mA": "current",
        "(Q-Qo)/mA.h": "charge",
        "Analog IN 1/V": "temperature probe",
    }
    with zipfile.ZipFile(public / "offenburg_lfp" / "Data.zip") as archive:
        for name in sorted(
            n for n in archive.namelist() if "/Checkups/" in n and n.endswith(".txt")
        ):
            frame = pd.read_csv(
                io.BytesIO(archive.read(name)),
                sep="\t",
                encoding="latin-1",
                usecols=lambda c: c in columns,
            )
            if frame.shape[1] < 2:
                continue
            frame = (
                _numeric(frame)
                .dropna(subset=[c for c in ("Ewe/V",) if c in frame.columns])
                .rename(columns=columns)
            )
            yield from spread_pieces(
                "offenburg_lfp",
                "/".join(Path(name).parts[-3:]),
                list(frame.columns),
                frame.to_numpy(dtype=np.float64),
                OFFENBURG_PIECES,
                covariate_only=frozenset(("current",)),
            )


def water_tank_waves(public):
    """Guided waves through an empty steel water tank, measured 120 times from 2012 to 2020 (structural health monitoring).

    Nine transducers in pitch-catch: each measurement is a chirp from every
    transducer recorded by every other (72 pairs, 45,333 values at 5 MHz,
    raw; the publisher's deconvolved signals are computed and not read).
    Two views: `WATER_TANK_MEASUREMENTS` measurements spread over the years,
    the raw signals of transmitter 1 to five receivers, `WATER_TANK_PIECES`
    pieces each; and all measurements with one row each (the root mean
    square of eight pairs' signals), the slow change of the tank over eight
    years. Rows of the second view are measurements, not evenly spaced in
    time.
    """
    from scipy.io import loadmat

    with zipfile.ZipFile(next((public / "water_tank_waves").glob("*.zip"))) as archive:
        names = [n for n in archive.namelist() if n.endswith(".mat")]
        stamp = {
            n: tuple(int(x) for x in re.findall(r"\d+", Path(n).stem)) for n in names
        }
        names.sort(key=lambda n: stamp[n])
        chosen = set(_spread(names, WATER_TANK_MEASUREMENTS))
        rows, pairs = [], None
        for name in names:
            record = loadmat(
                io.BytesIO(archive.read(name)), squeeze_me=True, struct_as_record=False
            )["data"].data1
            tx, rx = np.asarray(record.tx), np.asarray(record.rx)
            signals = np.asarray(record.raw_time_data, dtype=np.float64)
            if pairs is None:
                pairs = [
                    int(np.flatnonzero((tx == 1) & (rx == r))[0])
                    for r in (2, 3, 4, 5, 6)
                ]
                trend = [
                    int(np.flatnonzero((tx == t) & (rx == r))[0])
                    for t, r in (
                        (1, 2),
                        (1, 5),
                        (2, 6),
                        (3, 7),
                        (4, 8),
                        (5, 9),
                        (6, 1),
                        (7, 3),
                    )
                ]
                trend_names = [
                    f"pair {t}-{r} rms"
                    for t, r in (
                        (1, 2),
                        (1, 5),
                        (2, 6),
                        (3, 7),
                        (4, 8),
                        (5, 9),
                        (6, 1),
                        (7, 3),
                    )
                ]
            centred = signals[:, trend] - signals[:, trend].mean(axis=0)
            rows.append(np.sqrt((centred**2).mean(axis=0)))
            if name in chosen:
                yield from spread_pieces(
                    "water_tank_waves",
                    Path(name).stem,
                    [f"transmitter 1, receiver {r}" for r in (2, 3, 4, 5, 6)],
                    signals[:, pairs],
                    WATER_TANK_PIECES,
                )
        yield Stretch(
            "water_tank_waves", "by_measurement", trend_names, np.asarray(rows)
        )


def zema_cylinder(public):
    """An electromechanical cylinder (Festo ESBF) worked for 17 days on the ZeMA test bed, 4,766 working cycles (ZeMA, PTB).

    Every working cycle (1 s) was recorded at 2 kHz: three motor phase
    currents, the active current, force, pressure, velocity, three
    acceleration axes and sound pressure (the stated uncertainties are not
    read), and by a second sensor unit at 1 kHz, of which the temperature
    is read. Two views: `ZEMA_CYCLES` cycles spread over the 17 days as
    recorded, and the whole test with one row per cycle (root mean square
    of each 2 kHz channel, mean temperature).
    """
    import h5py

    daq = {
        "Motor_Current": ["motor current 1", "motor current 2", "motor current 3"],
        "Active_Current": ["active current"],
        "Force": ["force"],
        "Pressure": ["pressure"],
        "Velocity": ["velocity"],
        "Acceleration": ["acceleration x", "acceleration y", "acceleration z"],
        "Sound_Pressure": ["sound pressure"],
    }
    with h5py.File(
        public / "zema_cylinder" / "axis11_2kHz_ZeMA_PTB_SI.h5", "r"
    ) as data:
        cycles = data["ZeMA_DAQ/Force/qudt:value"].shape[-1]
        chosen = _spread(list(range(cycles)), ZEMA_CYCLES)
        names = [name for group in daq.values() for name in group]
        recorded = {k: [] for k in chosen}
        per_cycle = []
        for group in daq:
            values = np.asarray(
                data[f"ZeMA_DAQ/{group}/qudt:value"]
            )  # (axes,) samples x cycles
            values = values.reshape(-1, values.shape[-2], values.shape[-1])
            centred = values - values.mean(axis=1, keepdims=True)
            per_cycle.append(np.sqrt((centred**2).mean(axis=1)).T)  # cycles x axes
            for k in chosen:
                recorded[k].append(values[:, :, k].T)
            del values, centred
        temperature = np.asarray(data["PTB_SUU/MPU_9250/Temperature/qudt:value"]).mean(
            axis=0
        )
    for k in chosen:
        yield Stretch(
            "zema_cylinder",
            f"cycle_{k}",
            names,
            np.concatenate(recorded[k], axis=1).astype(np.float64),
        )
    by_cycle = np.column_stack([*per_cycle, temperature[:cycles]])
    yield Stretch(
        "zema_cylinder",
        "by_cycle",
        [f"{n} rms" for n in names] + ["temperature"],
        by_cycle.astype(np.float64),
    )


def panasonic_ev_cells(public):
    """Panasonic NCR18650B cells aged under 37 load profiles of electric and hybrid cars until end of life (VIRTUAL VEHICLE).

    Six of the 116 cells were fetched, spread over the profiles (file per
    cell, HDF5): each holds the cell's tests one after the other, reference
    tests and blocks of its ageing profile, as the Arbin tester logged them
    (voltage, current, temperature). `PANASONIC_TESTS` tests per cell,
    spread over its life, `PANASONIC_PIECES` pieces each, as logged. The
    current follows the load profile and is a covariate only.
    """
    import h5py

    for file in sorted((public / "panasonic_ev_cells").glob("*.h5")):
        with h5py.File(file, "r") as data:
            tests = sorted(data["tests"])
            for test in _spread(tests, PANASONIC_TESTS):
                group = data["tests"][test]
                values = np.column_stack(
                    [
                        np.asarray(group[k], dtype=np.float64)
                        for k in ("voltage", "current", "temperature")
                    ]
                )
                yield from spread_pieces(
                    "panasonic_ev_cells",
                    f"{file.stem}/{test}",
                    ["voltage", "current", "temperature"],
                    values,
                    PANASONIC_PIECES,
                    covariate_only=frozenset(("current",)),
                )


def gripper_wear(public):
    """3D-printed robotic grippers worked until they failed, 22 one-hour sessions (University of Porto, 2026).

    Arm 1 carries a three-axis accelerometer (ADXL345, 3,200 Hz), arm 2 a
    piezoelectric vibration sensor (about 2,800 Hz, as the values arrived);
    from session 17 on, faults were made worse at the start of each session
    until the grippers no longer worked in session 22. The piezoelectric
    sensor was replaced after session 14; its values are multiplied by the
    publisher's calibration factor of the session (metadata), so that all
    sessions share one scale. Two views per arm: `GRIPPER_PIECES` pieces
    per session as recorded, and all sessions one after the other with one
    row per `GRIPPER_SECONDS` seconds (root mean square), the whole life.
    Arm 3 was not fetched.
    """
    folder = public / "gripper_wear"
    factors = (
        pd.read_csv(folder / "sessions.csv")
        .set_index("session")["piezo_calibration_factor"]
        .to_dict()
    )
    arms = {
        "ARM1_adxl345": (
            ["x", "y", "z"],
            ["acceleration x", "acceleration y", "acceleration z"],
            "time",
        ),
        "ARM2_piezo": (["Vibration_Val"], ["vibration"], "Time_Sec"),
    }
    for arm, (columns, names, clock_name) in arms.items():
        archive_file = folder / f"{arm}.zip"
        if not archive_file.is_file():
            continue
        with zipfile.ZipFile(archive_file) as archive:
            trials = [n for n in archive.namelist() if n.endswith(".parquet")]
            trials.sort(key=lambda n: int(re.search(r"trial_(\d+)", n).group(1)))
            trend = []
            for name in trials:
                session = int(re.search(r"trial_(\d+)", name).group(1))
                frame = pd.read_parquet(
                    io.BytesIO(archive.read(name)), columns=[clock_name, *columns]
                )
                values = frame[columns].to_numpy(dtype=np.float64)
                if arm == "ARM2_piezo":
                    values = values * float(factors.get(session, 1.0))
                yield from spread_pieces(
                    "gripper_wear",
                    f"{arm}/session_{session}",
                    names,
                    values,
                    GRIPPER_PIECES,
                )
                clock = frame[clock_name].to_numpy(dtype=np.float64)
                window = (clock // GRIPPER_SECONDS).astype(np.int64)
                centred = pd.DataFrame(values).groupby(window).transform("mean")
                squares = (
                    pd.DataFrame((values - centred.to_numpy()) ** 2)
                    .groupby(window)
                    .mean()
                )
                trend.append(np.sqrt(squares.to_numpy()))
                del frame, values, centred
            if trend:
                yield Stretch(
                    "gripper_wear",
                    f"{arm}/life",
                    [f"{n} rms" for n in names],
                    np.concatenate(trend),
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
        "insulation_discharge": lambda: insulation_discharge(public),
        "composite_vessel": lambda: composite_vessel(public),
        "end_mill_wear": lambda: end_mill_wear(public),
        "arc_welding": lambda: arc_welding(public),
        "grid_battery": lambda: grid_battery(public),
        "battery_packs": lambda: battery_packs(public),
        "kaist_bearing": lambda: kaist_bearing(public),
        "ferrosilicon": lambda: ferrosilicon(public),
        "fuel_cell_air_system": lambda: fuel_cell_air_system(public),
        "cryogenics_plant": lambda: cryogenics_plant(public),
        "nmc_pouch_cells": lambda: nmc_pouch_cells(public),
        "penmanshiel": lambda: penmanshiel(public),
        "spacecraft_telemetry": lambda: spacecraft_telemetry(public),
        "building_meters": lambda: building_meters(public),
        "ops_sat": lambda: ops_sat(public),
        "esa_missions": lambda: esa_missions(public),
        "mars_express": lambda: mars_express(public),
        "robot_milling": lambda: robot_milling(public),
        "igbt_power_cycling": lambda: igbt_power_cycling(public),
        "cnc_changeovers": lambda: cnc_changeovers(public),
        "paderborn_bearing": lambda: paderborn_bearing(public),
        "hannover_milling": lambda: hannover_milling(public),
        "tempest_lfp": lambda: tempest_lfp(public),
        "li_plating": lambda: li_plating(public),
        "sca_bearing": lambda: sca_bearing(public),
        "upm_bearing": lambda: upm_bearing(public),
        "rebelion": lambda: rebelion(public),
        "uconn_nmc": lambda: uconn_nmc(public),
        "fmoc_composites": lambda: fmoc_composites(public),
        "rzeszow_milling": lambda: rzeszow_milling(public),
        "milling_force_wear": lambda: milling_force_wear(public),
        "steel_fatigue_dfos": lambda: steel_fatigue_dfos(public),
        "supercap_discharge": lambda: supercap_discharge(public),
        "tampere_supercapacitor": lambda: tampere_supercapacitor(public),
        "fuel_cell_stack": lambda: fuel_cell_stack(public),
        "dlr_axial_bearing": lambda: dlr_axial_bearing(public),
        "orc_turbogenerator": lambda: orc_turbogenerator(public),
        "engine_journal_bearing": lambda: engine_journal_bearing(public),
        "dgen_turbofan": lambda: dgen_turbofan(public),
        "screw_driving": lambda: screw_driving(public),
        "machine_tool_heating": lambda: machine_tool_heating(public),
        "hust_bearing": lambda: hust_bearing(public),
        "ottawa_bearing": lambda: ottawa_bearing(public),
        "xjtu_sy_bearing": lambda: xjtu_sy_bearing(public),
        "icnc_milling": lambda: icnc_milling(public),
        "trochoidal_milling": lambda: trochoidal_milling(public),
        "synchronous_generators": lambda: synchronous_generators(public),
        "forklift_battery": lambda: forklift_battery(public),
        "redox_flow": lambda: redox_flow(public),
        "bayreuth_cells": lambda: bayreuth_cells(public),
        "blade_fatigue": lambda: blade_fatigue(public),
        "hust_lfp": lambda: hust_lfp(public),
        "autobass_coin": lambda: autobass_coin(public),
        "sic_traction_converter": lambda: sic_traction_converter(public),
        "kaist_varying_speed": lambda: kaist_varying_speed(public),
        "isu_ilcc_cells": lambda: isu_ilcc_cells(public),
        "cfrp_tube_fatigue": lambda: cfrp_tube_fatigue(public),
        "cfrp_lamb_waves": lambda: cfrp_lamb_waves(public),
        "blade_guided_waves": lambda: blade_guided_waves(public),
        "second_life_cells": lambda: second_life_cells(public),
        "offenburg_lfp": lambda: offenburg_lfp(public),
        "water_tank_waves": lambda: water_tank_waves(public),
        "zema_cylinder": lambda: zema_cylinder(public),
        "panasonic_ev_cells": lambda: panasonic_ev_cells(public),
        "gripper_wear": lambda: gripper_wear(public),
        "metropt2": lambda: metropt2(public),
        "aventa_turbine": lambda: aventa_turbine(public),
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
    for source, reader in _added_readers().items():
        if source in available:
            raise ValueError(f"Source {source!r} is named twice")
        available[source] = lambda r=reader: r(public)
    return available


def _added_readers():
    """The sources added from 2026-12-20 on, kept in modules next to this file.

    `real_battery_sources.py`: the batteries of collection real_add_v4_batteries.
    `real_cps_sources.py`: capacitors and power electronics, engines, composite
    fatigue, machining, bearings and gears (collection real_add_v5_cps).
    `real_drone_welding_sources.py`: delivery-drone flights and two-wire arc
    welding (collection real_add_v6_drone_welding).
    """
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from real_battery_sources import READERS as BATTERIES
    from real_cps_sources import READERS as CPS
    from real_drone_welding_sources import READERS as DRONE_WELDING

    readers = {}
    for group in (BATTERIES, CPS, DRONE_WELDING):
        twice = sorted(set(readers) & set(group))
        if twice:
            raise ValueError(f"Sources named twice: {twice}")
        readers.update(group)
    return readers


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


def deal(stretch, values, rng, most=MAX_COVARIATES):
    """Deal the channels of a piece into tables: [(outcome, [covariates])].

    A table gets at most `most` covariates.
    """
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
        return [(i, sorted(rest[:most])) for i in outcomes[:1]]
    order = list(rng.permutation(outcomes))
    tables = []
    while order:
        size = int(rng.integers(1, most + 1)) if len(order) > 1 else 0
        tables.append(
            (order.pop(), [order.pop() for _ in range(min(size, len(order)))])
        )
    # Channels that are never an outcome go where there is room.
    rng.shuffle(others)
    for channel in others:
        room = [t for t in tables if len(t[1]) < most]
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


def build(
    name,
    chosen=None,
    *,
    seed=0,
    readers=None,
    progress=print,
    max_covariates=MAX_COVARIATES,
    max_tables_per_source=None,
):
    """Write the collection `name` from the chosen sources (all by default).

    A table gets at most `max_covariates` covariates; collections built before
    2026-12-13 used `MAX_COVARIATES`. With `max_tables_per_source`, a source
    stops after that many tables (a safety limit: the readers spread their
    pieces so that they stay below it; collections before 2026-12-20 had none).
    """
    if not 0 <= max_covariates <= MAX_COVARIATES:
        raise ValueError(f"max_covariates must be 0 to {MAX_COVARIATES}")
    if max_tables_per_source is not None and max_tables_per_source < 1:
        raise ValueError("max_tables_per_source must be at least 1")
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
    records, seen, repeated, capped = [], set(), 0, []
    for source in chosen:
        count = stretches = 0
        for stretch in readers[source]():
            if source in capped:
                break
            stretches += 1
            key = zlib.crc32(f"{source}/{stretch.name}".encode())
            for piece, (start, stop) in enumerate(pieces(len(stretch.values))):
                if source in capped:
                    break
                values = stretch.values[start:stop]
                rng = np.random.default_rng([seed, key, piece])
                for outcome, covariates in deal(stretch, values, rng, max_covariates):
                    if (
                        max_tables_per_source is not None
                        and count >= max_tables_per_source
                    ):
                        if source not in capped:
                            capped.append(source)
                        break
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
        "max_covariates": max_covariates,
        "max_tables_per_source": max_tables_per_source,
        "sources_stopped_at_the_limit": capped,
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
        "--max-covariates",
        type=int,
        default=MAX_COVARIATES,
        help=f"most covariates in a table (default {MAX_COVARIATES})",
    )
    parser.add_argument(
        "--max-tables-per-source",
        type=int,
        default=None,
        help="stop a source after this many tables (default: no limit)",
    )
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
    summary = build(
        args.name,
        chosen,
        seed=args.seed,
        max_covariates=args.max_covariates,
        max_tables_per_source=args.max_tables_per_source,
    )
    print(json.dumps(summary, indent=2))
    print(f"Collection: {collection_directory(args.name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
