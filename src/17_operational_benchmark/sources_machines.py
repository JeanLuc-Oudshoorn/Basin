"""Readers of the operational sensor benchmark: machines (motors, pumps, turbines, gearboxes, actuators).

Every reader is `reader(root, options)` and yields stage 14's `Table`s (see `nasa_sources.py`). `root` is the
raw folder (`data/05_benchmarks/OPS`); each dataset's download lies untouched in `root/<dataset>/`, and
archives that cannot be read in place are unpacked (only the members needed) to `root/<dataset>/unpacked/`.
The settings of these readers are the constants below: the stage passes the readers only a seed.
"""

# ruff: noqa: E402

import io
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "14_nasa_benchmark"))
from nasa_sources import (
    CONTINUOUS,
    TREND,
    WAVEFORM,
    Table,
    burst_statistics,
    evenly,
    median_step,
    regrid,
    seconds,
)

# A long log is cut into tables of this many hours (CIRA pumps), so that it gives windows like the others do.
CIRA_HOURS_PER_TABLE = 1
# The hourly Kaplan turbine logs (1.5 and 2 years) are cut into tables of this many days.
KAPLAN_DAYS_PER_TABLE = 30
# Planetary gearbox: the operating point followed over the test, and the whole recordings kept per point.
GEARBOX_TREND_POINT = "Operating_Point_2"
GEARBOX_WAVEFORMS_PER_POINT = 10
# The accelerometers are specified up to 10 kHz: waveforms are averaged over this many samples (100 -> 25 kHz)
# and cut to this many points (2 s).
GEARBOX_AVERAGE = 4
GEARBOX_WAVEFORM_POINTS = 50_000
# Rotor bar fatigue test: whole start-up currents kept, spread over the test.
ROTOR_WAVEFORMS = 40
# REPRISE actuator: test conditions kept per test day (11 days), and the phase-current waveforms.
REPRISE_TABLES_PER_DAY = 4
REPRISE_WAVEFORMS_PER_DAY = 2
REPRISE_WAVEFORM_POINTS = 48_000  # 10 s at 4.8 kHz


# ------------------------------------------------------------------ micro gas turbine (KIT)


def kit_gas_turbine(root, options):
    """A commercial micro gas turbine for homes (about 3 kW electrical) in eight experiments (KIT).

    continuous: per experiment the input control voltage, varied over time, and the electrical power the turbine
    delivers, logged about once a second (the interval varies a little between experiments: 1.0 to 1.06 s); each
    experiment is put on an even grid of its usual interval and is one table. All experiments ran on the same
    turbine. Left out: the authors' model predictions and tolerance curves (folder plots). The download is
    RADAR's tar of the record, read in place.
    """
    import pandas as pd

    path = Path(root) / "kit_gas_turbine" / "sLJiahifxvfDKMEc.tar"
    with tarfile.open(path) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(".zip"))
        raw = tar.extractfile(member).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = sorted(
            (n for n in archive.namelist() if "/data/ex_" in n and n.endswith(".csv")),
            key=lambda n: int(PurePosixPath(n).stem.split("_")[1]),
        )
        for name in names:
            frame = pd.read_csv(io.BytesIO(archive.read(name)))
            time = frame["time"].to_numpy(dtype=float)
            period = round(median_step(time), 2)
            values = frame[["input_voltage", "el_power"]].to_numpy(dtype=float)
            stem = PurePosixPath(name).stem
            for part, rows in enumerate(regrid(time, values, period, 5 * period)):
                yield Table(
                    "kit_gas_turbine",
                    f"{stem}_{part + 1:02d}",
                    CONTINUOUS,
                    "micro_gas_turbine",
                    ["control_voltage", "electrical_power"],
                    rows,
                    seconds(period),
                    f"{path.name}/{member.name}/{name}",
                )


# ------------------------------------------------------------------ centrifugal pumps (CIRA)

CIRA_COLUMNS = {
    "ACR_Mot.PV": "motor_vibration_velocity",
    "ACR_Mot.SV": "motor_vibration_peak",
    "ACR_Mot.TV": "motor_accelerometer_temperature",
    "ACR_Pmp.PV": "pump_vibration_velocity",
    "ACR_Pmp.SV": "pump_vibration_peak",
    "ACR_Pmp.TV": "pump_accelerometer_temperature",
    "Pres.PV": "outlet_pressure",
    "Temp.PV": "motor_casing_temperature",
}


def cira_pumps(root, options):
    """Three 110 kW centrifugal pumps feeding demineralised water to the boilers of a heating plant (CIRA, Italy).

    continuous: per pump and day (three days in 2024; pump C was off on the third) the vibration velocity and
    peak acceleration and the contact temperature of the accelerometers on motor and pump, the motor casing
    temperature and the outlet pressure, logged every second. The log repeats a sensor's last value until it
    reports again (most every 6 to 8 seconds, pressure and some others every minute; on some days most of them
    every minute); the 1-second log is kept as it is. A day (2 to 10 hours) is cut into tables of
    `CIRA_HOURS_PER_TABLE` hour, and where the log pauses or has empty rows. Left out: the plant's barometric
    pressure and ambient temperature, which are not measured on the pump and repeat value for value in the three
    pumps' files of a day.
    """
    import pandas as pd

    folder = Path(root) / "cira_pumps"
    length = int(CIRA_HOURS_PER_TABLE * 3600)
    for path in sorted(folder.glob("*.csv")):
        pump, day = path.stem.split("_", 1)
        with open(path, encoding="utf-8") as file:
            header = file.readline()
        if ";" in header:
            frame = pd.read_csv(path, sep=";", decimal=",")
        else:
            frame = pd.read_csv(path)
        stamp = pd.to_datetime(frame.iloc[:, 0], errors="coerce", utc=True)
        frame = frame.iloc[:, 1:]
        frame.columns = [c.removeprefix(f"{pump}_") for c in frame.columns]
        frame = frame[list(CIRA_COLUMNS)].rename(columns=CIRA_COLUMNS)
        time = (stamp - stamp.dropna().iloc[0]).dt.total_seconds().to_numpy()
        values = frame.to_numpy(dtype=float)
        # Rows with an empty value cut the log: regrid drops them, and a pause of more than 5 s cuts it.
        number = 0
        for rows in regrid(time, values, 1.0, 5.0):
            for start in range(0, len(rows), length):
                number += 1
                yield Table(
                    "cira_pumps",
                    f"{pump}_{day}_{number:02d}",
                    CONTINUOUS,
                    f"pump {pump}",
                    list(frame.columns),
                    rows[start : start + length],
                    seconds(1.0),
                    path.name,
                )


# ------------------------------------------------------------------ Kaplan turbines (Luleå / Fortum)


def kaplan_hydro(root, options):
    """The hydraulic systems that turn the runner blades of two Kaplan turbines in Swedish hydropower plants.

    continuous: per turbine the pressure on the closing and on the opening side of the blade cylinder and the oil
    temperature (turbine 1) or the system pressure (turbine 2), each as average, minimum and maximum, over 1.5
    and 2 years. The files have a row per minute, but every value is held for a whole hour (all changes fall on
    the full hour): the statistics are hourly, so one row per hour is kept. A turbine's log is cut into tables
    of `KAPLAN_DAYS_PER_TABLE` days, and where it pauses. Left out: the label saying whether glycerol was in the
    oil. Units of measurement were not published.
    """
    import pandas as pd

    folder = Path(root) / "kaplan_hydro"
    length = KAPLAN_DAYS_PER_TABLE * 24
    for path in sorted(folder.glob("Turbine_*.csv")):
        frame = pd.read_csv(path)
        minute = np.round(frame["Time"].to_numpy(dtype=float) * 1440).astype(np.int64)
        columns = [c for c in frame.columns if c not in ("Time", "Glycerol")]
        hourly = frame[columns].groupby(minute // 60).first()
        number = 0
        for rows in regrid(
            hourly.index.to_numpy(dtype=float), hourly.to_numpy(dtype=float), 1.0, 3.0
        ):
            for start in range(0, len(rows), length):
                number += 1
                yield Table(
                    "kaplan_hydro",
                    f"{path.stem.lower()}_{number:03d}",
                    CONTINUOUS,
                    path.stem.lower(),
                    columns,
                    rows[start : start + length],
                    "1 h",
                    path.name,
                )


# ------------------------------------------------------------------ motor test bench (Kassel)

# Signal groups of the test bench that are measurements; the rest are commands, set points, status words,
# counters and watchdogs. `p_*` are powers the bench computes from the measured voltages, currents, speed and
# torque, and the rotor position is an angle (0 to 2 pi) sampled far below the rotation frequency.
KASSEL_MEASURED = (
    "DCP_ActVal1.",
    "DCP_ActVal2.DCDC_Temp",
    "DCP_ActVal2.OutPow",
    "HPMM_ActVal1.",
    "PLC_Dyno_ActVal",
    "PLC_Testbed_ActVal",
    "PLC_ALM_ActVal",
    "PMX_",
    "Vorlauf ",
    "Rücklauf ",
)
KASSEL_NAMES = {
    "Vorlauf PST": "coolant_supply_temperature_test_bench",
    "Vorlauf Dyno": "coolant_supply_temperature_load_machine",
    "Rücklauf PST": "coolant_return_temperature_test_bench",
    "Rücklauf Dyno": "coolant_return_temperature_load_machine",
}


def kassel_motor_bench(root, options):
    """An electric traction motor on a test bench with its load machine, in 35 experiments (Universität Kassel).

    continuous: per experiment the bench's measured signals at 100 Hz: speed and torque (two sensors each),
    voltages, currents and output power of the DC power supply and its temperature, the line voltage, current
    and DC-link voltage of the infeed, the load machine's winding, rotor and bearing temperatures and the
    vibration of its bearings, brake resistor temperatures and the coolant supply and return temperatures.
    The experiments are runs over speed and torque ranges, some with a fault made on purpose (cooling of the
    load machine shut off, a rotor temperature or vibration sensor disconnected, active short circuits); every
    experiment is one table. Left out: commands, set points, status and error words, life counters and
    watchdogs (91 of the 131 signals), the powers the bench computes from other signals, the rotor angle, and
    the fault labels. The dataset's training, evaluation and test files share some experiments, and experiments
    28 and 29 hold the same recording: each recording is used once. The HDF5 files were unpacked from the zip
    (bsdtar) to `unpacked/`.
    """
    import h5py

    folder = Path(root) / "kassel_motor_bench" / "unpacked" / "5_classes_dataset"
    experiments_seen, recordings_seen = set(), set()
    for split in ("X_TRAIN.h5", "X_EVAL.h5", "X_TEST.h5"):
        with h5py.File(folder / split, "r") as file:
            frame = file["df"]
            names = [n.decode("utf-8") for n in frame["axis0"][()]]
            keep = [i for i, n in enumerate(names) if n.startswith(KASSEL_MEASURED)]
            columns = [KASSEL_NAMES.get(names[i], names[i]) for i in keep]
            experiments = frame["axis1_level0"][()]
            codes = frame["axis1_label0"][()]
            for code, experiment in enumerate(experiments):
                rows = np.flatnonzero(codes == code)
                if not len(rows) or int(experiment) in experiments_seen:
                    continue
                # An experiment's rows lie together, in time order.
                values = frame["block0_values"][rows[0] : rows[-1] + 1][:, keep]
                fingerprint = (
                    len(values),
                    values[:: max(1, len(values) // 1000)].tobytes(),
                )
                experiments_seen.add(int(experiment))
                if fingerprint in recordings_seen:
                    continue
                recordings_seen.add(fingerprint)
                yield Table(
                    "kassel_motor_bench",
                    f"experiment_{int(experiment):02d}",
                    CONTINUOUS,
                    "motor test bench",
                    columns,
                    values,
                    seconds(0.01),
                    f"5_classes_dataset.zip/5_classes_dataset/{split}",
                )


# ------------------------------------------------------------------ rotor bar breakage (UPV)

# First cycle of each state of the rotor cage (the record's description); the rotor was taken out and worked on
# between them (and the current sensors were changed at 80188), so the trend is cut there.
ROTOR_STATES = (79000, 79008, 79113, 80188, 80405, 80858, 81216, 81654, 81883)
ROTOR_HEADER = [
    "ambient_temperature",
    "motor_temperature_start",
    "motor_temperature_end",
    "speed",
]


def _rotor_cycle(raw):
    """(cycle, [ambient, motor start, motor end, speed], current) of one cycle's text file."""
    values = np.array(raw.split(), dtype=float)
    return int(values[0]), values[1:5], values[5:]


def rotor_bar_fatigue(root, options):
    """An induction motor (1.5 kW, one pole pair) started and stopped over and over until a rotor bar broke (UPV).

    Each start-up cycle of the fatigue test (cycles 79000 to 82265) is one file: the phase C current at 5 kHz
    over about 20 s (the direct-on-line start with a heavy inertia, then at least 10 s of steady running), the
    ambient and motor temperature at the start, the motor temperature at the end, and the steady speed. trend:
    per cycle these four values with the root mean square and kurtosis of the current, cut where the rotor cage
    was changed (one bar drilled, the holes widened, the broken bar's rests removed, the bar cut at its other
    end; the current sensors were changed at cycle 80188). waveform: the current of `ROTOR_WAVEFORMS` cycles
    spread evenly over the test, whole. Left out: nothing measured; the plug stopping was not in the record.
    """
    folder = Path(root) / "rotor_bar_fatigue"
    archive_path = next(folder.glob("*.zip"))
    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(
            (
                n
                for n in archive.namelist()
                if PurePosixPath(n).stem.isdigit() and n.endswith(".txt")
            ),
            key=lambda n: int(PurePosixPath(n).stem),
        )
        whole = set(evenly(members, ROTOR_WAVEFORMS))
        cycles, rows = [], []
        for member in members:
            cycle, header, current = _rotor_cycle(archive.read(member))
            if cycle != int(PurePosixPath(member).stem) or len(current) < 1000:
                continue
            rms, kurtosis = burst_statistics(current[:, None])
            cycles.append(cycle)
            rows.append(np.concatenate([header, rms, kurtosis]))
            if member in whole:
                yield Table(
                    "rotor_bar_fatigue",
                    f"cycle_{cycle}",
                    WAVEFORM,
                    "motor",
                    ["current_phase_c"],
                    current[:, None],
                    seconds(1 / 5000),
                    f"{archive_path.name}/{member}",
                )
    cycles, rows = np.array(cycles), np.array(rows)
    columns = ROTOR_HEADER + ["rms_current", "kurtosis_current"]
    state = np.searchsorted(ROTOR_STATES, cycles, side="right")
    for number in np.unique(state):
        mine = state == number
        for part, values in enumerate(regrid(cycles[mine], rows[mine], 1.0, 5.0)):
            first = int(cycles[mine][0])
            yield Table(
                "rotor_bar_fatigue",
                f"trend_from_{first}_{part + 1:02d}",
                TREND,
                "motor",
                columns,
                values,
                "1 start-up cycle",
                f"{archive_path.name}",
            )


# ------------------------------------------------------------------ REPRISE actuator (Bergamo / Umbra)

# Signals of the actuator test bench, by their logger: the cRIO at 100 Hz, the cDAQ at 500 Hz and the phase
# current logger at 4.8 kHz. Left out: the position and load references (commands), the bit-failure flag, the
# relative encoder (the absolute encoder minus a constant) and the Siko encoder (not recorded).
REPRISE_SLOW = [
    "EMA_LVDT_position",
    "absolute_encoder_biss",
    "load_cell_measure",
    "linear_motor_supplied_current",
    "temperature",
]
REPRISE_MEDIUM = ["linear_Motor_Drive_Current"]
REPRISE_FAST = ["phase_A", "phase_B", "phase_C", "torquemeter"]


class _MatlabObjects:
    """The MATLAB objects (classes, timeseries, containers.Map) of a version 7.3 MAT file, numbers and text only.

    MATLAB keeps an object's properties in `#subsystem#/MCOS`: a byte block that lists the class and property
    names and, per object, which property holds which cell of the subsystem. Large numeric arrays are returned
    as their HDF5 datasets, read only when needed.
    """

    MAGIC = 0xDD000000

    def __init__(self, file):
        import h5py

        self.h5py, self.file = h5py, file
        self.cells = file["#subsystem#/MCOS"][()].ravel()
        blob = file[self.cells[0]][()].ravel().astype(np.uint8).tobytes()
        head = np.frombuffer(blob[:40], "<u4")
        count, offsets = int(head[1]), [int(x) for x in head[2:10]]
        position, self.names = 40, []
        while len(self.names) < count:
            end = blob.index(b"\0", position)
            self.names.append(blob[position:end].decode("latin-1"))
            position = end + 1

        def words(start, end):
            return np.frombuffer(blob[start:end], "<u4")

        self.objects = words(offsets[2], offsets[3]).reshape(-1, 6)
        properties = words(offsets[3], offsets[4])
        self.properties, i = [None], 2  # the first block (object 0) is empty
        while i < len(properties):
            n = int(properties[i])
            self.properties.append(properties[i + 1 : i + 1 + 3 * n].reshape(-1, 3))
            i += 1 + 3 * n + (1 + 3 * n) % 2  # blocks are padded to 8 bytes

    def value(self, item):
        if isinstance(item, self.h5py.Reference):
            item = self.file[item]
        if isinstance(item, self.h5py.Group):
            return {k: self.value(item[k]) for k in item}
        kind = item.attrs.get("MATLAB_class")
        if item.attrs.get("MATLAB_empty"):
            return None
        if kind == b"char":
            return "".join(map(chr, item[()].ravel()))
        if kind == b"cell":
            return [self.value(r) for r in item[()].ravel(order="F")]
        if item.dtype == np.uint32 and 6 <= item.size < 1000:
            words = item[()].ravel()
            if int(words[0]) == self.MAGIC:
                dims = int(words[1])
                count = int(np.prod(words[2 : 2 + dims]))
                found = [
                    self.object(int(o)) for o in words[2 + dims : 2 + dims + count]
                ]
                return found[0] if count == 1 else found
        return item if item.size > 50 else item[()]

    def object(self, number):
        properties = {}
        block = int(self.objects[number][4])
        if block:
            for name, flag, value in self.properties[block]:
                key = self.names[name - 1]
                if flag == 0:  # a name
                    properties[key] = self.names[value - 1] if value else ""
                elif flag == 1:  # a cell of the subsystem
                    properties[key] = self.value(self.cells[value + 2])
                else:
                    properties[key] = int(value)
        return properties


def _map(value):
    """A containers.Map as a dict."""
    serial = value["serialization"]
    return dict(zip(serial["keys"], serial["values"]))


def _series(timeseries):
    """(time, data) of a MATLAB timeseries, or None when it holds no recording."""
    if not isinstance(timeseries, dict) or "Data_" not in timeseries:
        return None
    time, data = timeseries["TimeInfo"]["Time_"], timeseries["Data_"]
    return np.asarray(time[()], dtype=float).ravel(), np.asarray(
        data[()], dtype=float
    ).ravel()


def _grid(signals, period):
    """Signals [(time, data)] logged from time 0 on, as one grid of `period` [rows, signals]; cut at gaps.

    Rows within a step are averaged, empty steps take the value on the line between their neighbours; where the
    first signal's log pauses for more than five steps the grid is cut.
    """
    steps = int(min(t[-1] for t, _ in signals) / period) + 1
    columns, occupied_first = [], None
    for time, data in signals:
        bins = np.floor(time / period).astype(np.int64)
        keep = (bins >= 0) & (bins < steps) & np.isfinite(data)
        occupied, position = np.unique(bins[keep], return_inverse=True)
        means = np.bincount(position, data[keep]) / np.bincount(position)
        columns.append(np.interp(np.arange(steps), occupied, means))
        occupied_first = occupied if occupied_first is None else occupied_first
    values = np.stack(columns, axis=1)
    breaks = np.flatnonzero(np.diff(occupied_first) > 5)
    starts = [0, *occupied_first[breaks + 1]]
    ends = [*(occupied_first[breaks] + 1), steps]
    for start, end in zip(starts, ends):
        yield values[start:end]


def reprise_actuator(root, options):
    """A brushless DC electro-mechanical actuator for small aircraft in a month-long endurance test (REPRISE).

    A linear motor loads the actuator through a load cell while it follows sinusoidal position references of
    several offsets, amplitudes and frequencies; the record holds 11 test days (September to October 2017), each
    a MATLAB file with one recording per test condition (load, offset, amplitude, frequency). continuous: per
    condition the actuator's position (LVDT and absolute encoder), the load cell force, the load motor's
    supplied current and the temperature at 100 Hz, with the load motor's drive current (500 Hz) averaged onto
    the same grid; `REPRISE_TABLES_PER_DAY` conditions per day, spread over the day's list. waveform: the three
    phase currents of the actuator's motor (and the torque meter where it moves) at 4.8 kHz, first
    `REPRISE_WAVEFORM_POINTS` points of `REPRISE_WAVEFORMS_PER_DAY` conditions per day (on the September days
    without phase A, which carries a 50 Hz mains pickup far stronger than the current). Left out: the position
    and load references (commands), the bit-failure flag, the relative encoder (the absolute one minus a
    constant), the Siko encoder (empty), and the frequency-response tests (Bode). The day files were unpacked
    from the 7z archive (bsdtar) to `unpacked/`.
    """
    import h5py

    folder = Path(root) / "reprise_actuator" / "unpacked"
    for path in sorted(folder.glob("*/data.mat")):
        day = path.parent.name
        with h5py.File(path, "r") as file:
            objects = _MatlabObjects(file)
            signals = _map(objects.value(file["data_table"])["data"])

            def leaves(tree, keys=()):
                if isinstance(tree, dict) and "serialization" in tree:
                    for key, branch in _map(tree).items():
                        yield from leaves(branch, keys + (key,))
                else:
                    yield keys, tree

            conditions = {}
            for name in REPRISE_SLOW + REPRISE_MEDIUM + REPRISE_FAST:
                for keys, leaf in leaves(signals[name]) if name in signals else ():
                    conditions.setdefault(keys, {})[name] = leaf
            order = sorted(conditions)
            source = f"REPRISE_phase1_data.7z/{day}/data.mat"
            for keys in evenly(order, REPRISE_TABLES_PER_DAY):
                parts = [
                    (n, _series(conditions[keys].get(n)))
                    for n in REPRISE_SLOW + REPRISE_MEDIUM
                ]
                parts = [(n, s) for n, s in parts if s is not None and len(s[0]) > 1]
                if not parts or parts[0][0] != REPRISE_SLOW[0]:
                    continue
                for number, rows in enumerate(_grid([s for _, s in parts], 0.01)):
                    yield Table(
                        "reprise_actuator",
                        f"{day}_{'_'.join(keys)}_{number + 1:02d}",
                        CONTINUOUS,
                        "actuator",
                        [n for n, _ in parts],
                        rows,
                        seconds(0.01),
                        source,
                    )
            for keys in evenly(order, REPRISE_WAVEFORMS_PER_DAY):
                parts = [(n, _series(conditions[keys].get(n))) for n in REPRISE_FAST]
                parts = [
                    (n, s[1][:REPRISE_WAVEFORM_POINTS])
                    for n, s in parts
                    if s is not None
                ]
                parts = [
                    (n, d)
                    for n, d in parts
                    if len(d) == REPRISE_WAVEFORM_POINTS and np.ptp(d) > 0
                ]
                # In September phase A carries a 50 Hz mains pickup ten times stronger than the other phases.
                spread = np.median(
                    [d.std() for n, d in parts if n.startswith("phase")] or [0]
                )
                parts = [
                    (n, d)
                    for n, d in parts
                    if not (n.startswith("phase") and d.std() > 5 * spread)
                ]
                if not parts:
                    continue
                yield Table(
                    "reprise_actuator",
                    f"{day}_{'_'.join(keys)}_phases",
                    WAVEFORM,
                    "actuator",
                    [n for n, _ in parts],
                    np.stack([d for _, d in parts], axis=1),
                    seconds(round(1 / 4800, 9)),
                    source,
                )


# ------------------------------------------------------------------ planetary gearbox (UT Dallas)


def _matlab_table_columns(path, wanted):
    """{name: 1-D array} of the named variables of a MATLAB table saved as version 7.3 (HDF5).

    A MATLAB table keeps its variable names and its columns in two cell arrays under `#refs#`; the i-th name
    belongs to the i-th column. Only numbers and characters are read (no MATLAB objects are decoded).
    """
    import h5py

    with h5py.File(path, "r") as file:
        refs = file["#refs#"]

        def text(dataset):
            if (
                dataset.dtype != np.uint16
                or dataset.attrs.get("MATLAB_class") != b"char"
            ):
                return None
            return "".join(map(chr, dataset[()].ravel()))

        cells = [
            d
            for d in refs.values()
            if isinstance(d, h5py.Dataset) and d.dtype.kind == "O"
        ]
        names = columns = None
        for cell in cells:
            targets = [file[r] for r in cell[()].ravel()]
            labels = [text(t) if isinstance(t, h5py.Dataset) else None for t in targets]
            if all(labels) and set(wanted) <= set(labels):
                names = labels
            elif (
                isinstance(targets[0], h5py.Dataset)
                and targets[0].dtype == np.float64
                and targets[0].size > 1000
            ):
                columns = targets
        if names is None or columns is None or len(names) != len(columns):
            raise ValueError(f"{path}: no MATLAB table with the columns {wanted}")
        return {
            n: np.asarray(columns[names.index(n)][()], dtype=float).ravel()
            for n in wanted
        }


def planetary_gearbox(root, options):
    """A two-stage planetary gearbox run to tooth damage on a wind-turbine drivetrain rig (UT Dallas).

    Fine steel debris in the first stage's oil wore the gears over 174 hours of running (11 test days). The rig
    repeated a 10-minute cycle through three operating points (speed and torque) and recorded 20 s of
    horizontal and vertical housing vibration at 100 kHz at each of them. The record is a 35 GB zip; only a
    subset of its members was downloaded (with HTTP range reads, saved under their paths in the zip): operating
    point 2 (1,305 rpm, 25 N m) of every third cycle, and ten recordings each of operating points 1 and 3
    spread evenly over the test. trend: per recording of operating point 2 the root mean square and kurtosis of
    both directions, over the whole test in running order (the rig's pauses between test days are not in the
    rows). waveform: `GEARBOX_WAVEFORMS_PER_POINT` recordings per operating point spread evenly over the test,
    averaged over `GEARBOX_AVERAGE` samples (25 kHz: the accelerometers are specified up to 10 kHz only, and the
    oscilloscope resolves only about 100 to 250 levels) and cut to their first `GEARBOX_WAVEFORM_POINTS` points.
    Both channels carry the same short spikes now and then. Left out: the raw voltages, which repeat the scaled
    signals, and the time stamps.
    """
    folder = Path(root) / "planetary_gearbox"
    wanted = ["CH1_sensor1", "CH2_sensor2"]
    names = ["acceleration_horizontal", "acceleration_vertical"]
    by_point = {}
    for path in folder.rglob("*_AllCH.mat"):
        point = path.parent.parent.name  # Operating_Point_<n>
        by_point.setdefault(point, []).append(path)
    for point, paths in sorted(by_point.items()):
        # The file names hold the moment of recording (yyyymmdd_hhmmss): their order is the running order.
        paths.sort(key=lambda p: p.name)
        whole = set(evenly(range(len(paths)), GEARBOX_WAVEFORMS_PER_POINT))
        label = point.lower().replace("operating_point_", "op")
        rows = []
        for index, path in enumerate(paths):
            data = _matlab_table_columns(path, wanted)
            burst = np.stack([data[n] for n in wanted], axis=1)
            source = path.relative_to(folder).as_posix()
            if point == GEARBOX_TREND_POINT:
                rows.append(np.concatenate(burst_statistics(burst)))
            if index in whole:
                rows_kept = GEARBOX_WAVEFORM_POINTS * GEARBOX_AVERAGE
                wave = (
                    burst[:rows_kept]
                    .reshape(-1, GEARBOX_AVERAGE, burst.shape[1])
                    .mean(axis=1)
                )
                yield Table(
                    "planetary_gearbox",
                    f"{label}_{path.stem.removesuffix('_AllCH').removeprefix('ScopeB_TrigEXT_')}",
                    WAVEFORM,
                    "gearbox",
                    names,
                    wave,
                    seconds(1e-5 * GEARBOX_AVERAGE),
                    f"Gearbox_degradation_Dataset.zip/{source}",
                )
        if rows:
            yield Table(
                "planetary_gearbox",
                f"{label}_trend",
                TREND,
                "gearbox",
                [f"rms_{n}" for n in names] + [f"kurtosis_{n}" for n in names],
                np.stack(rows),
                "3 cycles (30 min of running; one recording)",
                f"Gearbox_degradation_Dataset.zip/{label}",
            )


READERS = {
    "kit_gas_turbine": ("doi:10.35097/sljiahifxvfdkmec", kit_gas_turbine),
    "cira_pumps": ("zenodo:18479728", cira_pumps),
    "kaplan_hydro": ("doi:10.5878/4q73-hp36", kaplan_hydro),
    "kassel_motor_bench": ("doi:10.48662/daks-13", kassel_motor_bench),
    "planetary_gearbox": ("zenodo:24981437", planetary_gearbox),
    "rotor_bar_fatigue": ("doi:10.17863/CAM.45157", rotor_bar_fatigue),
    "reprise_actuator": ("doi:10.17632/m58bdhy2df.2", reprise_actuator),
}
TITLES = {
    "kit_gas_turbine": "Micro gas turbine, 3 kW (KIT)",
    "cira_pumps": "Centrifugal pumps, 110 kW (CIRA)",
    "kaplan_hydro": "Kaplan turbines, blade hydraulics (Luleå / Fortum)",
    "kassel_motor_bench": "Electric motor test bench (Kassel)",
    "planetary_gearbox": "Planetary gearbox degradation (UT Dallas)",
    "rotor_bar_fatigue": "Induction motor rotor bar breakage (UPV)",
    "reprise_actuator": "Aircraft actuator endurance test (REPRISE)",
}
