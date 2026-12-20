"""Readers of the operational sensor benchmark: machining (milling, turning, reaming,
grinding).

Every reader is `reader(root, options)` and yields stage 14's `Table`s; `root /
<dataset>` holds that dataset's download, untouched. The numbers each reader keeps
(tables per unit, waveforms per unit) are the constants next to it.
"""

# ruff: noqa: E402

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "14_nasa_benchmark"))
from nasa_sources import (
    CONTINUOUS,
    TREND,
    WAVEFORM,
    Table,
    evenly,
    median_step,
    regrid,
    seconds,
)


def mean_and_spread(burst):
    """Mean and standard deviation of each column of one burst [rows, columns]."""
    burst = np.asarray(burst, dtype=float)
    return burst.mean(axis=0), burst.std(axis=0)


# ------------------------------------------------------------ SANJI spindle

SANJI_SENSORS = [
    ("Current_A", "spindle_current"),
    ("AccX_g", "acceleration_x"),
    ("AccY_g", "acceleration_y"),
    ("AccZ_g", "acceleration_z"),
    ("GyroX_dps", "angular_rate_x"),
    ("GyroY_dps", "angular_rate_y"),
    ("GyroZ_dps", "angular_rate_z"),
    ("TempC", "temperature"),
]
SANJI_MAX_PAUSE = 300.0  # seconds without a burst that end a table


def sanji_spindle(root, options):
    """24 tool lives of a vertical machining centre (SANJI VMC 650) milling chromium
    steel in production.

    A low-cost logger on the spindle head recorded the spindle motor current, a six-axis
    inertial sensor (acceleration and angular rate in three axes) and its temperature in
    bursts of ten readings about every 19 seconds, from fresh inserts until the operator
    declared the tool worn (one file per tool life). trend: one row per burst, the mean
    of each sensor and the standard deviation of the current and the six inertial
    channels, on a 19-second grid. Missing bursts (one interval in twenty lasts 40 to
    100 s) are filled in by straight lines; a tool life is cut where the log pauses for
    more than 5 minutes (nights, breaks). There are no waveform tables: ten readings are
    too few. Left out: the logger's six "relative" inertial channels (derived from the
    same signals), the cutting settings, which never change, and the wear labels (a
    linear decay in time).
    """
    import pandas as pd

    folder = Path(root) / "sanji_spindle"
    names = [name for _, name in SANJI_SENSORS]
    columns = [f"mean_{n}" for n in names] + [f"std_{n}" for n in names[:-1]]
    for path in sorted(folder.glob("*.csv")):
        frame = pd.read_csv(path)
        stamp = pd.to_datetime(frame["Date"] + " " + frame["Time"])
        time = (stamp - stamp.iloc[0]).dt.total_seconds().to_numpy()
        values = frame[[raw for raw, _ in SANJI_SENSORS]].to_numpy(dtype=float)
        tool = int(frame["Tool_No"].iloc[0])
        # A burst: readings less than two seconds after the one before.
        starts = np.flatnonzero(np.concatenate([[True], np.diff(time) > 2.0]))
        ends = np.concatenate([starts[1:], [len(time)]])
        rows = []
        for start, end in zip(starts, ends):
            mean, spread = mean_and_spread(values[start:end])
            rows.append(np.concatenate([mean, spread[:-1]]))
        burst_time = time[starts]
        period = round(median_step(burst_time))
        parts = regrid(burst_time, np.stack(rows), period, SANJI_MAX_PAUSE)
        for part, block in enumerate(parts):
            yield Table(
                "sanji_spindle",
                f"tool{tool:02d}_trend_{part + 1:02d}",
                TREND,
                f"tool {tool:02d}",
                columns,
                block,
                f"{seconds(period)} (one burst of ten readings)",
                path.name,
            )


# ----------------------------------------------------------- EMCO turning

EMCO_SIGNALS = [
    ("aaPower_c11", "power_main_spindle"),
    ("aaTorque_c11", "torque_main_spindle"),
    ("aaPower_c12", "power_counter_spindle"),
    ("aaTorque_c12", "torque_counter_spindle"),
    ("aaPower_x10", "power_x_axis"),
    ("aaTorque_x10", "torque_x_axis"),
    ("aaPower_y10", "power_y_axis"),
    ("aaTorque_y10", "torque_y_axis"),
    ("aaPower_z10", "power_z1_axis"),
    ("aaTorque_z10", "torque_z1_axis"),
    ("aaPower_z12", "power_z2_axis"),
    ("aaTorque_z12", "torque_z2_axis"),
    ("actSpeed_sp", "spindle_speed"),
]


def emco_turning(root, options):
    """190 chess rooks turned from aluminium on a CNC turning centre (EMCO Maxxturn 45),
    in three series.

    The controller logged, about once a second, the electrical power and drive torque of
    the main and counter spindle and the X, Y, Z1 and Z2 axes, and the spindle speed,
    during each part's cycle of about 171 seconds. The three series used one cutting
    edge each: new, worn and damaged; each edge is a unit. continuous: the parts
    machined with one edge on one day, one after the other, on a 1-second grid (logging
    steps of 2 seconds are filled by interpolation). A part alone (about 160 rows) is
    too short for a case, so the parts are joined: the pauses of about 3 minutes between
    parts were not logged, and the table steps from the end of one part to the start of
    the next. Left out: the microphone recordings (the record's three large zip files
    hold only those), and the diameters and roundness measured on each finished part
    (one value per part).
    """
    import pandas as pd

    folder = Path(root) / "emco_turning"
    keys = ["date", "time", "test number", "part number"]
    merged = None
    for raw, name in EMCO_SIGNALS:
        frame = pd.read_csv(folder / f"parts_data_{raw}.csv", sep=";")
        frame = frame.rename(columns={raw: name})[keys + [name]]
        merged = frame if merged is None else merged.merge(frame, on=keys, how="inner")
    merged["stamp"] = pd.to_datetime(
        merged["date"] + " " + merged["time"], format="%Y.%m.%d %H:%M:%S"
    )
    merged = merged.sort_values("stamp")
    names = [name for _, name in EMCO_SIGNALS]
    edges = {
        "new tool": "new edge",
        "used tool": "worn edge",
        "damaged tool": "damaged edge",
    }
    for (test, day), block in merged.groupby(["test number", "date"], sort=False):
        parts = []
        for _, rows in block.groupby("part number", sort=False):
            time = (rows["stamp"] - rows["stamp"].iloc[0]).dt.total_seconds()
            parts += list(
                regrid(time.to_numpy(), rows[names].to_numpy(dtype=float), 1.0)
            )
        if not parts:
            continue
        unit = edges.get(test, test)
        yield Table(
            "emco_turning",
            f"{unit.replace(' ', '_')}_{day.replace('.', '-')}",
            CONTINUOUS,
            unit,
            names,
            np.concatenate(parts),
            "1 s (pauses between parts not logged)",
            "parts_data_*.csv",
        )


# ---------------------------------------------------------- reamed bores

REAMING_SIGNALS = [
    ("Bending_Moment_[Nm]", "bending_moment"),
    ("Bm_X_[Nm]", "bending_moment_x"),
    ("Bm_Y_[Nm]", "bending_moment_y"),
    ("Axial_Force_[N]", "axial_force"),
    ("Torsion_[Nm]", "torsion"),
]
REAMING_WAVEFORMS = 130
REAMING_PERIOD = 0.0004  # 2.5 kHz


def reamed_bores(root, options):
    """1,980 bores reamed in C45 steel with one reamer over its life (Kempten University
    of Applied Sciences).

    A sensory tool holder measured the bending moment (its two components and their
    magnitude), the axial force and the torsion at 2.5 kHz while each bore (35 mm deep,
    about 0.6 s) was reamed; the holder recorded only during reaming. The reamer is the
    one unit. trend: one row per bore, in bore order, the mean and standard deviation of
    each signal. waveform: 130 whole bores spread evenly over the reamer's life, at full
    rate; short dropouts in the recording (up to 25 missing readings, 10 ms) are bridged
    by straight lines, and a bore is cut at longer ones. Left out: the diameters, roundness and
    roughness measured on the finished bores (one value per bore, quality data).
    """
    import pyarrow.feather as feather

    path = Path(root) / "reamed_bores" / "process_data_reaming.ftr"
    frame = feather.read_table(path).to_pandas()
    frame = frame.sort_values(["bore_number", "time"], kind="stable")
    # Nanoseconds since 1970.
    stamp = frame["time"].astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    values = frame[[raw for raw, _ in REAMING_SIGNALS]].to_numpy(dtype=float)
    bores = frame["bore_number"].to_numpy()
    edges = np.flatnonzero(np.diff(bores)) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(bores)]])
    names = [name for _, name in REAMING_SIGNALS]
    whole = set(evenly(range(len(starts)), REAMING_WAVEFORMS))
    numbers, rows = [], []
    for index, (start, end) in enumerate(zip(starts, ends)):
        bore = int(bores[start])
        mean, spread = mean_and_spread(values[start:end])
        numbers.append(bore)
        rows.append(np.concatenate([mean, spread]))
        if index not in whole:
            continue
        # Time in readings since the bore's first: the grid matches them exactly.
        time = np.round((stamp[start:end] - stamp[start]) / (REAMING_PERIOD * 1e9))
        parts = regrid(time, values[start:end], 1.0, 25.0)
        for part, block in enumerate(parts):
            yield Table(
                "reamed_bores",
                f"bore{bore:04d}_{part + 1:02d}",
                WAVEFORM,
                "reamer",
                names,
                block,
                seconds(REAMING_PERIOD),
                path.name,
            )
    columns = [f"mean_{n}" for n in names] + [f"std_{n}" for n in names]
    for part, block in enumerate(regrid(numbers, np.stack(rows), 1.0, 1.0)):
        yield Table(
            "reamed_bores",
            f"trend_{part + 1:02d}",
            TREND,
            "reamer",
            columns,
            block,
            "1 bore",
            path.name,
        )


# ------------------------------------------------------- SKF ring grinder

# National Instruments TDMS: the fixed-size data types (code -> numpy type).
TDMS_TYPES = {
    1: "<i1",
    2: "<i2",
    3: "<i4",
    4: "<i8",
    5: "<u1",
    6: "<u2",
    7: "<u4",
    8: "<u8",
    9: "<f4",
    10: "<f8",
    0x19: "<f4",
    0x1A: "<f8",
    0x21: "<u1",
}


def read_tdms(path):
    """{channel path: values} of a TDMS file, without the npTDMS package.

    Reads the common layout only: little-endian segments whose raw data is
    stored channel after channel (not interleaved, not DAQmx), in fixed-size
    types; anything else raises an error instead of being read wrongly.
    Channels renamed by a later segment (`NI_UpdateChannelName`) get their
    new name.
    """
    import struct

    raw = Path(path).read_bytes()

    def unpack(fmt, at):
        return struct.unpack_from("<" + fmt, raw, at), at + struct.calcsize("<" + fmt)

    def text(at):
        (length,), at = unpack("I", at)
        return raw[at : at + length].decode("utf-8", "replace"), at + length

    data, layout, renamed, active, position = {}, {}, {}, [], 0
    while position + 28 <= len(raw):
        if raw[position : position + 4] != b"TDSm":
            raise ValueError(f"{path}: no TDMS segment at byte {position}")
        (toc, _, following, offset), at = unpack("IIQQ", position + 4)
        if toc & 0x60:  # interleaved or big-endian data
            raise ValueError(f"{path}: interleaved or big-endian TDMS data")
        start = position + 28
        if toc & 0x4:  # a new list of objects
            active = []
        if toc & 0x2:  # meta data
            (count,), at = unpack("I", at)
            for _ in range(count):
                name, at = text(at)
                (index,), at = unpack("I", at)
                if index not in (0, 0xFFFFFFFF):
                    if index in (0x69120000, 0x69130000):
                        raise ValueError(f"{path}: DAQmx raw data")
                    (kind, _, values), at = unpack("IIQ", at)
                    if kind not in TDMS_TYPES:
                        raise ValueError(f"{path}: TDMS data type {kind:#x}")
                    layout[name] = (TDMS_TYPES[kind], values)
                if index != 0xFFFFFFFF and name not in active:
                    active.append(name)
                (properties,), at = unpack("I", at)
                for _ in range(properties):
                    key, at = text(at)
                    (kind,), at = unpack("I", at)
                    if kind == 0x20:
                        value, at = text(at)
                        if key == "NI_UpdateChannelName":
                            renamed[name] = value
                    elif kind == 0x44:  # time stamp
                        at += 16
                    elif kind in TDMS_TYPES:
                        at += np.dtype(TDMS_TYPES[kind]).itemsize
                    else:
                        raise ValueError(f"{path}: TDMS property type {kind:#x}")
        if toc & 0x8:  # raw data, channel after channel, in chunks
            end = start + following if following != 0xFFFFFFFFFFFFFFFF else len(raw)
            at = start + offset
            chunk = sum(np.dtype(layout[n][0]).itemsize * layout[n][1] for n in active)
            while chunk and at + chunk <= end:
                for name in active:
                    kind, values = layout[name]
                    data.setdefault(name, []).append(
                        np.frombuffer(raw, dtype=kind, count=values, offset=at)
                    )
                    at += np.dtype(kind).itemsize * values
        position = start + following
    channels = {}
    for name, parts in data.items():
        if name in renamed:
            group = name.rsplit("/", 1)[0]
            name = f"{group}/'{renamed[name]}'"
        channels[name] = np.concatenate(parts)
    return channels


SKF_TESTS = {
    1: "baseline",
    2: "workhead drive belt damage",
    3: "workhead spindle unbalance",
    4: "workhead drive plate runout",
    5: "workhead tooling setup error",
    6: "ring support worn out",
    7: "baseline again",
}
# Rings fetched from each dressing cycle (of 15), and the one kept at full rate as well.
SKF_RINGS = (1, 8, 15)
SKF_FULL_RATE_RING = 8
SKF_RATE = 100_000  # readings per second of the analogue channels
SKF_AVERAGE = 100  # readings averaged into one row of the continuous tables (1 kHz)
SKF_WAVEFORM_POINTS = 20_000  # full-rate readings kept per waveform table (0.2 s)


def skf_grinder(root, options):
    """An external grinding machine for bearing rings (SKF SGB55, Lidköping), seven
    tests of 105 rings.

    Test 1 and 7 ran the machine in its reference condition; tests 2 to 6 each with one
    fault made on purpose (workhead drive belt damage, spindle unbalance, drive plate
    runout, tooling set-up error, worn ring support). Each test is a unit. In every test
    the grinding wheel was dressed seven times, and 15 rings were ground after each
    dressing; for every ring a data logger recorded 13 analogue channels at 100 kHz for
    about 9.3 s (23.6 s in test 5): vibration of the grinding motor, the workhead motor,
    the grinding spindle and the workhead (two directions), three temperatures, acoustic
    emission at the workhead and at the grinding spindle, the workhead force and strain,
    and the grinding motor's power, all as the sensors' voltages. Only rings 1, 8 and 15
    of each dressing cycle were downloaded, read out of the record's zip files by HTTP
    range requests (147 TDMS files, 4.0 GB of the record's 18.7 GB). continuous: one
    ring, averaged to 1 kHz (100 readings per row). waveform: 0.2 s from the middle of
    ring 8 of each dressing cycle at the full 100 kHz. Left out: the two digital
    channels (a contact flag and a trigger), the per-ring process values (feed, grinding
    time, slide travel) and the quality measurements of the finished rings (one value
    per ring).
    """
    import re

    folder = Path(root) / "skf_grinder"
    pattern = re.compile(r"test_(\d+)/dresscyc_(\d+)/ring_(\d+)\.tdms$")
    files = []
    for path in folder.glob("test_*/dresscyc_*/ring_*.tdms"):
        match = pattern.search(path.as_posix())
        if match:
            files.append((tuple(int(g) for g in match.groups()), path))
    for (test, dressing, ring), path in sorted(files):
        analogue = {
            name.split("/")[-1].strip("'"): values
            for name, values in read_tdms(path).items()
            if name.startswith("/'Analogue'/")
        }
        if not analogue or len({len(v) for v in analogue.values()}) != 1:
            continue
        names = list(analogue)
        values = np.stack([analogue[n] for n in names], axis=1)
        del analogue
        columns = [n.lower() for n in names]
        unit = f"test {test} ({SKF_TESTS.get(test, 'unknown')})"
        name = f"test{test}_dress{dressing}_ring{ring:02d}"
        source = f"test_{test}.zip/{path.relative_to(folder).as_posix()}"
        rows = len(values) // SKF_AVERAGE * SKF_AVERAGE
        yield Table(
            "skf_grinder",
            name,
            CONTINUOUS,
            unit,
            columns,
            values[:rows].reshape(-1, SKF_AVERAGE, len(names)).mean(axis=1),
            f"{seconds(SKF_AVERAGE / SKF_RATE)} (mean of {SKF_AVERAGE} readings)",
            source,
        )
        if ring == SKF_FULL_RATE_RING:
            first = max(0, (len(values) - SKF_WAVEFORM_POINTS) // 2)
            yield Table(
                "skf_grinder",
                f"{name}_full_rate",
                WAVEFORM,
                unit,
                columns,
                np.array(values[first : first + SKF_WAVEFORM_POINTS]),
                seconds(1 / SKF_RATE),
                source,
            )


# -------------------------------------------------- QIT titanium milling

QIT_RAR = "Milling dataset from QIT.rar"
QIT_RATE = 10_000  # readings per second
QIT_BLOCK = 1_000  # readings summarised in one row of the continuous tables (0.1 s)
QIT_WAVEFORM_POINTS = 20_000  # full-rate readings kept per waveform table (2 s)
# folder in the archive, file pattern, separator, column names, keep the block mean
QIT_GROUPS = [
    (
        "Force and torque data",
        "*.txt",
        "\t",
        ["force_x", "force_y", "force_z", "torque_z"],
        True,
    ),
    (
        "Vibration and sound data",
        "*.csv",
        ",",
        ["vibration_x", "vibration_y", "vibration_z", "sound_pressure"],
        False,
    ),
]


def _qit_read(path, separator):
    """The file's rows up to the first damaged one, as an Arrow table (None if
    unreadable).

    A line with a character that cannot be part of a number, a time stamp or a separator
    ends the readable part, and so does an incomplete last line.
    """
    import io

    import pyarrow as pa
    import pyarrow.csv as pc

    raw = path.read_bytes()
    start = raw.find(b"\n") + 1
    allowed = np.zeros(256, dtype=bool)
    allowed[np.frombuffer(b"0123456789.:,+-eE \t\r\n", dtype=np.uint8)] = True
    damaged = np.flatnonzero(~allowed[np.frombuffer(raw, dtype=np.uint8, offset=start)])
    end = start + (int(damaged[0]) if len(damaged) else len(raw) - start)
    end = raw.rfind(b"\n", 0, end) + 1
    try:
        return pc.read_csv(
            io.BytesIO(memoryview(raw)[:end]),
            parse_options=pc.ParseOptions(delimiter=separator),
        )
    except pa.ArrowInvalid:
        return None


def qit_ti_milling(root, options):
    """One coated four-flute end mill milling Ti6Al4V from new to severely worn (Qilu
    Institute of Technology).

    The tool ran 68 machining cycles of about 9 minutes along a circumferential milling
    path. In every cycle a wireless rotating dynamometer recorded the cutting forces in
    x, y and z and the torque, and a second logger the vibration in three directions and
    the sound, both at 10 kHz and with their own clocks, so the two are kept in separate
    tables. The download is one RAR archive (11.7 GB); 24 of the 68 cycles, spread
    evenly over the tool's life, were unpacked with tar into `unpacked/`. Of one of them
    (02-01-01) the vibration was stored as an Excel workbook and is not used; its forces
    are. The vibration files of 03-02-01 and 03-04-02 hold eight undocumented channels
    in mV instead of the documented four and are not used either. A file is read up to
    its first damaged line: the vibration of 02-16-01 turns into garbled characters
    after 76 s, and that of 02-17-03 ends after 178 s in the middle of a line. The end
    mill is the one unit. continuous: one cycle, a row per 0.1 s (1,000 readings): the
    mean and standard deviation of the forces and torque, and the standard deviation of
    the vibration and sound (their means are the sensors' offsets). The dynamometer's z
    force drifts during a cycle; it is kept as recorded. waveform: 2 s from the middle
    of each chosen cycle at the full 10 kHz. Left out: the time columns, the wear
    measurements and the photographs of the cutting edges.
    """
    import re

    folder = Path(root) / "qit_ti_milling" / "unpacked"
    pattern = re.compile(r"^(\d+)-(\d+)-(\d+)$")
    for directory, glob, separator, names, with_mean in QIT_GROUPS:
        group = "force" if with_mean else "vibration"
        files = []
        for path in (folder / directory).glob(glob):
            match = pattern.match(path.stem)
            if match:
                files.append((tuple(int(g) for g in match.groups()), path))
        for (month, day, number), path in sorted(files):
            frame = _qit_read(path, separator)
            if frame is None or frame.num_columns != len(names) + 1:
                continue
            values = np.stack(
                [
                    frame.column(i).to_numpy().astype(float)
                    for i in range(1, frame.num_columns)
                ],
                axis=1,
            )
            del frame
            cycle = f"cycle_{month:02d}-{day:02d}-{number}"
            source = f"{QIT_RAR}/{directory}/{path.name}"
            rows = len(values) // QIT_BLOCK * QIT_BLOCK
            blocks = values[:rows].reshape(-1, QIT_BLOCK, len(names))
            spread = blocks.std(axis=1)
            if with_mean:
                summary = np.concatenate([blocks.mean(axis=1), spread], axis=1)
                columns = [f"mean_{n}" for n in names] + [f"std_{n}" for n in names]
            else:
                summary, columns = spread, [f"std_{n}" for n in names]
            yield Table(
                "qit_ti_milling",
                f"{cycle}_{group}",
                CONTINUOUS,
                "end mill",
                columns,
                summary,
                f"{seconds(QIT_BLOCK / QIT_RATE)} "
                f"(statistics of {QIT_BLOCK:,} readings)",
                source,
            )
            first = max(0, (len(values) - QIT_WAVEFORM_POINTS) // 2)
            yield Table(
                "qit_ti_milling",
                f"{cycle}_{group}_full_rate",
                WAVEFORM,
                "end mill",
                names,
                np.array(values[first : first + QIT_WAVEFORM_POINTS]),
                seconds(1 / QIT_RATE),
                source,
            )


# dataset -> (record, reader)
READERS = {
    "sanji_spindle": ("zenodo:21608174", sanji_spindle),
    "emco_turning": ("zenodo:25184961", emco_turning),
    "reamed_bores": ("zenodo:23216364", reamed_bores),
    "skf_grinder": ("doi:10.5878/331q-3p13", skf_grinder),
    "qit_ti_milling": ("doi:10.6084/m9.figshare.27323346", qit_ti_milling),
}
TITLES = {
    "sanji_spindle": "Milling spindle over 24 tool lives (SANJI VMC 650)",
    "emco_turning": "CNC turning, new, worn and damaged edge (EMCO Maxxturn 45)",
    "reamed_bores": "Reaming of 1,980 bores with one tool (C45 steel)",
    "skf_grinder": "Bearing ring grinder in seven conditions (SKF SGB55)",
    "qit_ti_milling": "End mill in titanium over its life (QIT)",
}
