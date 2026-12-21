"""Cyber-physical readers, group e (collection real_add_v5_cps; see real_cps_sources.py)."""

import io
import re
import struct
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
from real_data_tables import (
    Stretch,
    _grid_means,
    _snapshot_figures,
    _spread,
    _spread_over,
    pieces,
    spread_pieces,
)

# ceitec_bearing: vibration records of 10 s at 51.2 kHz, one per operating minute.
CEITEC_SNAPSHOTS = 5  # per test, of its vibration records, spread over the life
CEITEC_PIECES = 2  # per such record, as recorded
CEITEC_AE_PIECES = 2  # per test, of the acoustic-emission log at 1 s
CEITEC_AE_MINUTE = 60  # seconds per row of the slow acoustic-emission view

# uia_bearing: records of 24 s (Test 1) or 60 s (Test 3) at 51.2 kHz.
UIA_SNAPSHOTS = 24  # records kept as recorded, spread over the life, per test
UIA_PIECES = 4  # per such record
UIA_WINDOW = 512  # vibration values per row of the envelope view (10 ms)
UIA_ENVELOPES = 48  # records in the envelope view, spread over the life, per test
UIA_ENVELOPE_PIECES = 2  # per such record

# unsw_gear_wear: 20 records of 11 s at 100 kHz.
UNSW_PIECES = 6  # per record, as recorded
UNSW_EVERY = 10  # values averaged per row of the slower view (10 kHz)
UNSW_SLOW_PIECES = 6  # per record, of the slower view
# Accelerometer sensitivities from the publisher's read-me, volts per m/s2.
UNSW_SENSITIVITY = {"vib1": 0.010, "vib2": 0.001}

# ferrara_bearing: records of 5 s at 25.6 kHz through each bearing's life.
FERRARA_SNAPSHOTS = 16  # per bearing, as recorded, spread over the life
FERRARA_PIECES = 4  # per such record
# The publisher's read-me: the first 453 records of test E4 are an hour apart, the rest 5 minutes.
FERRARA_HOURLY = {"E4": 453}
FERRARA_IDLE = 0.05  # g RMS; a record below it was taken with the rig at rest

# ferrara_planetary_gearbox: one record of 5 minutes at 20 kHz per operating hour.
GEARBOX_EVERY = (
    4  # hours between the records fetched (1, 5, ..., 1005; documents the fetch)
)
GEARBOX_SNAPSHOTS = 32  # records as recorded, spread over the life
GEARBOX_PIECES = 4  # per such record (0.1 s each)
GEARBOX_WINDOW = 200  # values per row of the envelope view (10 ms)
GEARBOX_ENVELOPES = 32  # records in the envelope view, spread over the life
GEARBOX_ENVELOPE_PIECES = 3  # per such record
# The publisher's operating conditions: code -> (input speed Hz, torque Nm).
GEARBOX_CONDITIONS = {
    1: (15, 18),
    2: (12.5, 22),
    3: (15, 22),
    4: (17.5, 18),
    5: (12.5, 24),
}

# journal_bearing_pump: 15 recordings of 3 to 6 minutes, 16 channels at 25.6 kHz.
JOURNAL_PIECES = 8  # per recording, as recorded (80 ms each), spread over it
JOURNAL_BLOCK = 2560  # values per row of the slow view (0.1 s)
JOURNAL_IDLE = 60  # rpm; a fast piece at a lower mean speed is the pump at rest
# Channel names by the unit the logger stored with each channel.
JOURNAL_UNITS = {
    "g": ("vibration", "rms"),
    "Pa": ("sound pressure", "rms"),
    "C": ("temperature", "mean"),
    "bar": ("oil pressure", "mean"),
    "mm": ("shaft displacement", "mean"),
    "A": ("motor current", "rms"),
    "RPM": ("speed", "mean"),
}

# TDMS data types (National Instruments) and their numpy types.
_TDMS_TYPES = {
    1: "i1",
    2: "<i2",
    3: "<i4",
    4: "<i8",
    5: "u1",
    6: "<u2",
    7: "<u4",
    8: "<u8",
    9: "<f4",
    10: "<f8",
    0x19: "<f4",
    0x1A: "<f8",
    0x21: "u1",
}


def _tdms_string(buffer, position):
    (length,) = struct.unpack_from("<I", buffer, position)
    end = position + 4 + length
    return buffer[position + 4 : end].decode("utf-8", "replace"), end


def _tdms_value(buffer, position, kind):
    """(value, position after it) of a TDMS property value."""
    if kind == 0x20:
        return _tdms_string(buffer, position)
    if kind == 0x44:  # time stamp: skipped
        return None, position + 16
    numbers = np.dtype(_TDMS_TYPES[kind])
    return np.frombuffer(buffer, numbers, 1, position)[0].item(), (
        position + numbers.itemsize
    )


def _tdms_index(stream):
    """Where the values of each channel of a TDMS file lie, and the properties.

    `stream` is a seekable binary file. Returns ({path: [(offset, dtype,
    count), ...]}, {path: {property: value}}). The format is NI's published
    "TDMS file format internal structure"; only little-endian files that
    are not interleaved are read. The values are not read here.
    """
    stream.seek(0, 2)
    size = stream.tell()
    chunks, properties, index, order = {}, {}, {}, []
    position = 0
    while position + 28 <= size:
        stream.seek(position)
        tag, toc, _, following, raw = struct.unpack("<4sIIQQ", stream.read(28))
        if tag != b"TDSm" or toc & 0xE0:
            raise ValueError("not a plain little-endian TDMS segment")
        start = position + 28
        end = size if following == 0xFFFFFFFFFFFFFFFF else min(size, start + following)
        if toc & 4:  # a new list of objects
            order = []
        if toc & 2:  # metadata
            buffer = stream.read(raw)
            (count,) = struct.unpack_from("<I", buffer, 0)
            at = 4
            for _ in range(count):
                path, at = _tdms_string(buffer, at)
                (length,) = struct.unpack_from("<I", buffer, at)
                at += 4
                if length not in (0, 0xFFFFFFFF):
                    kind, _, values = struct.unpack_from("<IIQ", buffer, at)
                    index[path] = (kind, values)
                    at += length - 4
                if length != 0xFFFFFFFF and path not in order:
                    order.append(path)
                (listed,) = struct.unpack_from("<I", buffer, at)
                at += 4
                for _ in range(listed):
                    name, at = _tdms_string(buffer, at)
                    (kind,) = struct.unpack_from("<I", buffer, at)
                    value, at = _tdms_value(buffer, at + 4, kind)
                    properties.setdefault(path, {})[name] = value
        if toc & 8:  # raw data, in chunks of every channel in turn
            at = start + raw
            chunk = sum(
                np.dtype(_TDMS_TYPES[index[c][0]]).itemsize * index[c][1] for c in order
            )
            while chunk and at + chunk <= end:
                for path in order:
                    kind, values = index[path]
                    numbers = np.dtype(_TDMS_TYPES[kind])
                    chunks.setdefault(path, []).append((at, numbers, values))
                    at += numbers.itemsize * values
        position = end
    return chunks, properties


def _tdms_values(stream, chunks, first=0, last=None):
    """Values `first` to `last` of a channel, from its chunks in `_tdms_index`."""
    total = sum(count for _, _, count in chunks)
    last = total if last is None else min(last, total)
    parts, seen = [], 0
    for offset, numbers, count in chunks:
        low, high = max(first, seen), min(last, seen + count)
        if low < high:
            stream.seek(offset + (low - seen) * numbers.itemsize)
            parts.append(
                np.frombuffer(stream.read((high - low) * numbers.itemsize), numbers)
            )
        seen += count
    return np.concatenate(parts) if parts else np.empty(0)


def _ceitec_record(buffer):
    """(acceleration, process means) of one CEITEC vibration record."""
    stream = io.BytesIO(buffer)
    chunks, _ = _tdms_index(stream)
    channels = {
        re.sub(r"[^A-Za-z]+", " ", re.findall(r"'([^']*)'", path)[-1]).strip(): (
            _tdms_values(stream, parts)
        )
        for path, parts in chunks.items()
    }
    acceleration = channels.pop("Acceleration m s").astype(np.float64)
    means = [
        float(channels[name][0]) if name in channels else np.nan
        for name in ("Speed min", "Torque Nm", "ISO mm s", "Load N", "Temperature C")
    ]
    return acceleration, means


def _ceitec_invalid_ae(flags):
    """Operating minutes (record numbers) whose acoustic emission the publisher marks invalid or missing."""
    minutes = set()
    text = str(flags).replace("–", "-")
    for match in re.finditer(
        r"(?:invalid AE records|no AE data for records) ([\d\-, and]+)", text
    ):
        for part in re.findall(r"\d+-\d+|\d+", match.group(1)):
            first, _, last = part.partition("-")
            minutes.update(range(int(first), int(last or first) + 1))
    return minutes


def ceitec_bearing(public):
    """Deep-groove ball bearings (type 608) of four makers run to failure on a five-station rig (CEITEC, Brno University of Technology, 2026).

    Record doi:10.48700/r9msd-3cg43 (version 1.2.0): 45 tests at 6,000 rpm
    and 1.55 kN until a vibration, torque or speed limit stopped them (1.5 to
    241 operating hours). Each operating minute has a record of 10 s of
    vertical acceleration at 51.2 kHz (TDMS, read here with a small reader
    of NI's published format) with the means of speed, motor torque, ISO
    vibration velocity, radial load and outer-ring temperature over those
    10 s; and an acoustic-emission log has one row per second (RMS, ASL,
    peak of the signal, peak of the absolute value, log count rate).
    Four short tests were downloaded whole, one per maker
    (260313-ManA-Pos2, 260401-ManB-Pos1, 260615-ManC-Pos3,
    260818-ManD-Pos3; 4.1 GB); from the other 41 the acoustic-emission log
    and eight vibration records spread over the life were read out of the
    archives with HTTP range requests (folder `members`; 2.1 GB unpacked).
    Views per test: the whole life with one row per operating minute
    (acceleration RMS, peak and kurtosis with the five process means; whole
    tests only), `CEITEC_SNAPSHOTS` records as recorded (`CEITEC_PIECES`
    pieces each), the acoustic emission at 1 s (`CEITEC_AE_PIECES` pieces
    spread over the life) and the whole acoustic-emission life by
    `CEITEC_AE_MINUTE` s (means). Speed and load are held by the rig and are
    covariates only. Left out: the standard deviations of the process
    values, the AE hit lists (events, not a series) and acoustic-emission
    minutes the publisher flags as invalid or missing (cut, not filled).
    """
    folder = public / "ceitec_bearing"
    summary = pd.read_csv(folder / "test_summary.csv", encoding="utf-8")
    trend_names = [
        "acceleration rms",
        "acceleration peak",
        "acceleration kurtosis",
        "speed",
        "motor torque",
        "iso vibration velocity",
        "radial load",
        "bearing temperature",
    ]
    held = frozenset(("speed", "radial load"))
    ae_names = [
        "ae rms",
        "ae asl",
        "ae signal peak",
        "ae absolute peak",
        "ae count rate log",
    ]
    for test, flags in zip(summary["Test ID"], summary["Flags"]):
        archive_file = folder / f"{test}.zip"
        members = folder / "members" / test
        archive = zipfile.ZipFile(archive_file) if archive_file.is_file() else None
        if archive is not None:
            names = sorted(archive.namelist())

            def content(name, archive=archive):
                return archive.read(name)

        elif members.is_dir():
            names = sorted(
                path.relative_to(folder / "members").as_posix()
                for path in members.rglob("*")
                if path.is_file()
            )

            def content(name):
                return (folder / "members" / name).read_bytes()

        else:
            continue
        records = [n for n in names if n.endswith(".tdms")]
        chosen = set(_spread(records, CEITEC_SNAPSHOTS))
        rows = []
        for name in records:
            if archive is None and name not in chosen:
                continue
            acceleration, means = _ceitec_record(content(name))
            if archive is not None:
                rows.append(np.r_[_snapshot_figures(acceleration[:, None]), means])
            if name in chosen:
                yield from spread_pieces(
                    "ceitec_bearing",
                    f"{test}/{name.rsplit('/', 1)[1]}",
                    ["acceleration"],
                    acceleration[:, None],
                    CEITEC_PIECES,
                )
            del acceleration
        if rows:
            yield Stretch(
                "ceitec_bearing",
                f"{test}/by_minute",
                trend_names,
                np.asarray(rows),
                covariate_only=held,
            )
        for name in names:
            if not name.endswith("-ae-parameters.txt"):
                continue
            frame = pd.read_csv(io.BytesIO(content(name)), sep="\t")
            clock = frame["TimeTest[sec]"].to_numpy(dtype=np.float64)
            values = frame.iloc[:, :5].to_numpy(dtype=np.float64)
            invalid = _ceitec_invalid_ae(flags)
            if invalid:
                keep = ~np.isin((clock // 60).astype(np.int64) + 1, list(invalid))
                clock, values = clock[keep], values[keep]
            # The rows are 1 s apart (the clock jitters a little); a longer step is a gap.
            edges = [
                0,
                *(np.flatnonzero(np.diff(clock) > 1.5) + 1).tolist(),
                len(clock),
            ]
            for start, stop in _spread_over(edges, CEITEC_AE_PIECES):
                yield Stretch(
                    "ceitec_bearing",
                    f"{test}/ae@{start}",
                    ae_names,
                    values[start:stop],
                )
            grid, edges = _grid_means(clock, values, CEITEC_AE_MINUTE)
            for start, stop in _spread_over(edges, len(grid)):
                yield Stretch(
                    "ceitec_bearing",
                    f"{test}/ae_by_minute@{start}",
                    ae_names,
                    grid[start:stop],
                )
            del frame
        if archive is not None:
            archive.close()


def _uia_cadence_change(files):
    """Index of the first record of the final run that came at least twice as often as usual."""
    clock = np.asarray(
        [
            datetime.strptime(
                re.sub(r"\D+", "-", file.stem.strip("y")), "%y-%m-%d-%H-%M-%S"
            ).timestamp()
            for file in files
        ]
    )
    steps = np.diff(clock)
    longer = np.flatnonzero(steps >= 0.5 * np.median(steps))
    return int(longer[-1]) + 1 if len(longer) else 0


def uia_bearing(public):
    """Deep-groove ball bearings (SKF 6008-2RS1) run to failure under 9 kN radial and 4 to 5 kN axial load, Tests 1 and 3 (University of Agder, 2016 and 2018).

    DataverseNO doi:10.18710/BG1QNG (Test 1, version 2.1), all 192 NetCDF
    files: the last 7 of 35 days until the bearing failed (outer race,
    rolling elements and inner race damaged), recorded at 250 rpm (the
    shaft ran at 1,000 rpm in between). DataverseNO doi:10.18710/NZJOIS
    (Test 3, version 1.1): every third of the 1,420 NetCDF files of the
    6 GB zip (fetched with HTTP range requests, folder `test3`), 101 days
    to failure (a probable outer-race fault) at a speed that varies
    randomly between about 10 and 90 rpm around 50 rpm. A record holds 24 s
    (Test 1) or 60 s (Test 3) of vibration at 51.2 kHz (times the file's
    unit scale, m/s2) and the shaft position from an encoder (1,024 or
    800 Hz). In Test 1 the rig stood still during the two pauses in the
    record times (the revolution counter goes on evenly); Test 3 was
    recorded five times as often in its last 7 days, which is a stretch of
    its own in the view over the life. Three views per test: the whole
    life with one row per record (vibration RMS, peak and kurtosis, and the
    mean shaft speed as a covariate only); `UIA_SNAPSHOTS` records as
    recorded (`UIA_PIECES` pieces each); and `UIA_ENVELOPES` records as an
    envelope with one row per `UIA_WINDOW` values (10 ms: vibration RMS and
    peak in the window, shaft speed from the encoder as a covariate only,
    `UIA_ENVELOPE_PIECES` pieces each), where the ball-pass rhythm of the
    damage shows. The shaft position itself (a ramp) is not a channel.
    """
    import h5py

    root = public / "uia_bearing"
    tests = {
        "test1": sorted(root.glob("*.nc")),
        "test3": sorted(root.glob("test3/*.nc")),
    }
    speed_only = frozenset(("shaft speed",))
    for test, files in tests.items():
        if not files:
            continue
        snapshots = set(_spread(files, UIA_SNAPSHOTS))
        envelopes = set(_spread(files, UIA_ENVELOPES))
        rows = []
        for file in files:
            with h5py.File(file, "r") as content:
                vibration = content["vib"][:].astype(np.float64) * float(
                    content["vib"].attrs["unitscale"][0]
                )
                position = content["tach"][:].astype(np.float64) * float(
                    np.ravel(content["tach"].attrs.get("unitscale", 1.0))[0]
                )
                vibration_rate = float(content["vib"].attrs["Fs"][0])
                position_rate = float(content["tach"].attrs["Fs"][0])
            # Shaft speed (rpm) in each window, from the encoder.
            windows = len(vibration) // UIA_WINDOW
            ends = np.arange(windows + 1) * UIA_WINDOW / vibration_rate
            turns = np.interp(ends, np.arange(len(position)) / position_rate, position)
            speed = np.diff(turns) * 60 * vibration_rate / UIA_WINDOW
            rows.append(np.r_[_snapshot_figures(vibration[:, None]), speed.mean()])
            if file in snapshots:
                yield from spread_pieces(
                    "uia_bearing",
                    f"{test}/{file.stem}",
                    ["acceleration"],
                    vibration[:, None],
                    UIA_PIECES,
                )
            if file in envelopes:
                blocks = vibration[: windows * UIA_WINDOW].reshape(windows, UIA_WINDOW)
                centred = blocks - blocks.mean(axis=1, keepdims=True)
                yield from spread_pieces(
                    "uia_bearing",
                    f"{test}/{file.stem}/envelope",
                    ["acceleration rms", "acceleration peak", "shaft speed"],
                    np.column_stack(
                        [
                            np.sqrt((centred**2).mean(axis=1)),
                            np.abs(centred).max(axis=1),
                            speed,
                        ]
                    ),
                    UIA_ENVELOPE_PIECES,
                    covariate_only=speed_only,
                )
            del vibration, position
        rows = np.asarray(rows)
        # Test 3 was recorded five times as often in its last 7 days: a stretch of its own.
        edge = _uia_cadence_change(files) if test == "test3" else len(rows)
        for name, part in (("by_record", rows[:edge]), ("by_record_end", rows[edge:])):
            if len(part):
                yield Stretch(
                    "uia_bearing",
                    f"{test}/{name}",
                    [
                        "acceleration rms",
                        "acceleration peak",
                        "acceleration kurtosis",
                        "shaft speed",
                    ],
                    part,
                    covariate_only=speed_only,
                )


def unsw_gear_wear(public):
    """A spur gear pair (19:52) worn until it failed, dry and lubricated (University of New South Wales, 2021).

    Mendeley p2yryg9k6z (version 2), all 20 MATLAB files: 10 records of
    the dry test (10 Hz input, 5 Nm, 2.5 h in all) and 10 of the lubricated
    test (16 Hz, 20 Nm, 67 h), from new to worn. Each record is 11 s at
    100 kHz from two accelerometers on the gearbox (B&K 4396 and 4394;
    volts divided by the sensitivities of the read-me, so m/s2). Two views
    per record: `UNSW_PIECES` pieces as recorded (20 ms, a few tooth
    meshes) and `UNSW_SLOW_PIECES` pieces of the means of `UNSW_EVERY`
    values (10 kHz, 0.2 s: two to three turns of the input shaft, where
    wear shows as a once-per-turn pattern). Only 10 records per test were
    shared, too few for a view over the life. The tachometer and encoder
    pulse trains are phase references, not measurements, and are left out.
    """
    from scipy.io import loadmat

    channels = ["acceleration 1", "acceleration 2"]
    for file in sorted((public / "unsw_gear_wear").glob("*.mat")):
        content = loadmat(file, variable_names=list(UNSW_SENSITIVITY))
        values = np.column_stack(
            [
                content[name].ravel().astype(np.float64) / sensitivity
                for name, sensitivity in UNSW_SENSITIVITY.items()
            ]
        )
        del content
        yield from spread_pieces(
            "unsw_gear_wear", file.stem, channels, values, UNSW_PIECES
        )
        rows = len(values) // UNSW_EVERY * UNSW_EVERY
        slow = values[:rows].reshape(-1, UNSW_EVERY, values.shape[1]).mean(axis=1)
        yield from spread_pieces(
            "unsw_gear_wear", f"{file.stem}/10kHz", channels, slow, UNSW_SLOW_PIECES
        )
        del values, slow


def ferrara_bearing(public):
    """Self-aligning double-row ball bearings (1205 ETN9) run to failure under radial load at 40 Hz (University of Ferrara, 2024).

    Mendeley zz8hpyx939 (Part 2, version 2), the whole record: tests E4,
    E5 and E6 at 3, 4.7 and 5 kN (509 to 1,721 records each). The 7z
    archives were unpacked once (folder `converted`). A record is 5 s of
    one accelerometer at 25.6 kHz (in g), every 5 minutes; the first
    `FERRARA_HOURLY` records of E4 are an hour apart (publisher's read-me)
    and form a stretch of their own. Records taken with the rig at rest
    (RMS under `FERRARA_IDLE`, the first three of E5) are left out. Two views per test: the whole life
    with one row per record (RMS, peak and kurtosis), and
    `FERRARA_SNAPSHOTS` records spread over the life as recorded
    (`FERRARA_PIECES` pieces each). Part 1 (tests E1 to E3, 9.2 GB in solid
    7z archives that cannot be read in part) was not fetched.
    """
    from scipy.io import loadmat

    figures = ["acceleration rms", "acceleration peak", "acceleration kurtosis"]
    root = public / "ferrara_bearing" / "converted"
    for bearing in sorted(path for path in root.iterdir() if path.is_dir()):
        files = sorted(bearing.glob("*.mat"))
        chosen = set(_spread(files, FERRARA_SNAPSHOTS))
        rows = []
        for file in files:
            signal = np.asarray(
                loadmat(file, variable_names=["y"])["y"], dtype=np.float64
            ).reshape(-1, 1)
            figures_now = _snapshot_figures(signal)
            if figures_now[0] < FERRARA_IDLE:
                continue
            rows.append(figures_now)
            if file in chosen:
                yield from spread_pieces(
                    "ferrara_bearing",
                    f"{bearing.name}/{file.stem}",
                    ["acceleration"],
                    signal,
                    FERRARA_PIECES,
                )
        rows = np.asarray(rows)
        hourly = FERRARA_HOURLY.get(bearing.name, 0)
        for name, part in (("hourly", rows[:hourly]), ("by_record", rows[hourly:])):
            if len(part):
                yield Stretch(
                    "ferrara_bearing", f"{bearing.name}/{name}", figures, part
                )


def journal_bearing_pump(public):
    """Journal bearings of a vertical motor-pump test bed for reactor-coolant-pump monitoring, normal and with four bearing clearances, at fixed and changing speed (W. Jung, 2026).

    Mendeley x2hrn4vfrt (version 1): all 15 TDMS recordings (normal and the
    clearance levels 0p05, 0p10, 0p15 and 0p20 of the file names, set at
    journal bearing B; each at speed "7", speed "10" and the changing
    profile "0_10", where the speed steps between about 1,000 and 1,800
    rpm), 3 to 6 minutes each. The
    members of the 6.8 GB zip were fetched with HTTP range requests and
    stored unpacked (folder `converted`); the files are read in parts with
    a small reader of NI's published TDMS format. 16 channels at 25.6 kHz,
    named here by the unit the logger stored with them: two accelerometers
    (g), two microphones (Pa), two temperatures, two oil pressures (bar),
    four shaft displacement probes (mm), three motor phase currents (A)
    and the speed (rpm, a covariate only: it follows the test's speed
    setting). Two views per recording: `JOURNAL_PIECES` pieces as recorded
    (80 ms) of the fast channels (vibration, sound, displacement, currents,
    speed; a piece with the pump at rest, under `JOURNAL_IDLE` rpm, is
    skipped), and the whole recording by `JOURNAL_BLOCK` values (0.1 s): RMS
    of vibration, sound and currents, means of the rest.
    """
    fast_kinds = (
        "vibration",
        "sound pressure",
        "shaft displacement",
        "motor current",
        "speed",
    )
    only = frozenset(("speed",))
    for file in sorted((public / "journal_bearing_pump" / "converted").glob("*.tdms")):
        with file.open("rb") as stream:
            chunks, properties = _tdms_index(stream)
            names, kinds, counts = [], [], {}
            for path in chunks:
                unit = re.sub(r"[^A-Za-z]", "", str(properties[path]["unit_string"]))
                kind, reduce = JOURNAL_UNITS[unit]
                counts[kind] = counts.get(kind, 0) + 1
                names.append(f"{kind} {counts[kind]}" if kind != "speed" else kind)
                kinds.append((kind, reduce))
            paths = list(chunks)
            total = min(sum(c for _, _, c in chunks[p]) for p in paths)
            fast = [i for i, (kind, _) in enumerate(kinds) if kind in fast_kinds]
            for start, stop in _spread(pieces(total), JOURNAL_PIECES):
                values = np.column_stack(
                    [_tdms_values(stream, chunks[paths[i]], start, stop) for i in fast]
                )
                if values[:, fast.index(names.index("speed"))].mean() < JOURNAL_IDLE:
                    continue
                yield Stretch(
                    "journal_bearing_pump",
                    f"{file.stem}@{start}",
                    [names[i] for i in fast],
                    values,
                    covariate_only=only,
                )
            blocks = total // JOURNAL_BLOCK
            slow = np.empty((blocks, len(paths)))
            for i, path in enumerate(paths):
                values = _tdms_values(stream, chunks[path], 0, blocks * JOURNAL_BLOCK)
                values = values.reshape(blocks, JOURNAL_BLOCK)
                if kinds[i][1] == "rms":
                    centred = values - values.mean(axis=1, keepdims=True)
                    slow[:, i] = np.sqrt((centred**2).mean(axis=1))
                else:
                    slow[:, i] = values.mean(axis=1)
                del values
            yield from spread_pieces(
                "journal_bearing_pump",
                f"{file.stem}/by_0.1s",
                names,
                slow,
                len(slow),
                covariate_only=only,
            )


def ferrara_planetary_gearbox(public):
    """A three-stage planetary gearbox run until its third-stage sun gear failed after 1,006 hours, at changing speed and torque (University of Ferrara, 2025).

    Mendeley 3n94byb6fk, w76ff4r2jh and 4kbmt4ht46 (parts 1 to 3,
    version 1): one record per operating hour, 5 minutes of one
    accelerometer on the housing at 20 kHz (in g), with the code of the
    operating condition (five pairs of input speed and torque, one hour
    each, in turn). The three 8.9 GB RAR archives are not solid: every
    `GEARBOX_EVERY`th hour over the whole life (252 records, 6.7 GB) was
    fetched with HTTP range requests and unpacked (folder `converted`).
    Three views: the whole life with one row per record (RMS, peak and
    kurtosis, with the speed and torque of the condition as covariates
    only); `GEARBOX_SNAPSHOTS` records as recorded (`GEARBOX_PIECES` pieces
    of 0.1 s each); and `GEARBOX_ENVELOPES` records as an envelope with
    one row per `GEARBOX_WINDOW` values (10 ms: RMS and peak in the window,
    `GEARBOX_ENVELOPE_PIECES` pieces each).
    """
    from scipy.io import loadmat

    files = sorted(
        (public / "ferrara_planetary_gearbox" / "converted").rglob("Acc_*.mat"),
        key=lambda path: int(path.stem.split("_")[1]),
    )
    snapshots = set(_spread(files, GEARBOX_SNAPSHOTS))
    envelopes = set(_spread(files, GEARBOX_ENVELOPES))
    held = frozenset(("input speed", "torque"))
    rows = []
    for file in files:
        content = loadmat(file, variable_names=["y", "OP"])
        signal = np.asarray(content["y"], dtype=np.float64).reshape(-1, 1)
        speed, torque = GEARBOX_CONDITIONS[int(np.asarray(content["OP"]).ravel()[0])]
        del content
        rows.append(np.r_[_snapshot_figures(signal), speed, torque])
        if file in snapshots:
            yield from spread_pieces(
                "ferrara_planetary_gearbox",
                file.stem,
                ["acceleration"],
                signal,
                GEARBOX_PIECES,
            )
        if file in envelopes:
            windows = len(signal) // GEARBOX_WINDOW
            blocks = signal[: windows * GEARBOX_WINDOW, 0].reshape(windows, -1)
            centred = blocks - blocks.mean(axis=1, keepdims=True)
            yield from spread_pieces(
                "ferrara_planetary_gearbox",
                f"{file.stem}/envelope",
                ["acceleration rms", "acceleration peak"],
                np.column_stack(
                    [np.sqrt((centred**2).mean(axis=1)), np.abs(centred).max(axis=1)]
                ),
                GEARBOX_ENVELOPE_PIECES,
            )
            del blocks, centred
        del signal
    if rows:
        yield Stretch(
            "ferrara_planetary_gearbox",
            "by_record",
            [
                "acceleration rms",
                "acceleration peak",
                "acceleration kurtosis",
                "input speed",
                "torque",
            ],
            np.asarray(rows),
            covariate_only=held,
        )


READERS = {
    "ceitec_bearing": ceitec_bearing,
    "ferrara_planetary_gearbox": ferrara_planetary_gearbox,
    "journal_bearing_pump": journal_bearing_pump,
    "ferrara_bearing": ferrara_bearing,
    "uia_bearing": uia_bearing,
    "unsw_gear_wear": unsw_gear_wear,
}
