"""Readers for the NASA Prognostics Data Repository downloads.

Every dataset was published in its own layout (MATLAB structures, HDF5,
text files inside nested archives). Each reader here turns one download into
the same thing: a stream of `Table`s, a table being measurements of one
physical unit in time order, one row per moment and one column per sensor.

A table is one of three kinds:

* continuous: the sensors were logged without interruption (a milling run, a
  flight, a battery on the test stand). Logs with uneven intervals are put on
  an even time grid (`regrid`), and split where the log has a gap.
* trend: the rig recorded short bursts (one second of vibration every ten
  minutes, 400 points of a capacitor's charging curve every two minutes) or
  one row per operating cycle. A row summarises one burst or cycle, so the
  table follows the unit over its life.
* waveform: one such burst by itself, at its full sampling rate.

What is left out, and why, is said in each reader and in the catalog
`convert_nasa.py` writes.
"""

import io
import re
import shutil
import subprocess  # nosec B404 - runs the system's tar on the user's own download
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

CONTINUOUS, TREND, WAVEFORM = "continuous", "trend", "waveform"


@dataclass
class Table:
    dataset: str
    name: str  # unique within the dataset
    kind: str  # continuous, trend or waveform
    unit: str  # the physical unit under test: a battery, an engine, a bearing
    columns: list
    values: np.ndarray  # [rows, columns]
    step: str  # what lies between two rows
    source: str  # the raw file the rows come from


# ------------------------------------------------------------------ helpers


def regrid(time, values, period, max_gap=None):
    """Put unevenly logged rows on an even time grid; yields [rows, columns].

    Rows within one grid step are averaged, steps without a row are filled by
    linear interpolation between their neighbours. Where the log pauses for
    more than `max_gap` (default five steps) nothing is invented: the series
    is cut there and each stretch is yielded by itself. Rows that go back in
    time or hold a missing value are dropped first.
    """
    time = np.asarray(time, dtype=float).ravel()
    values = np.asarray(values, dtype=float).reshape(len(time), -1)
    keep = np.isfinite(time) & np.isfinite(values).all(axis=1)
    time, values = time[keep], values[keep]
    if len(time) < 2:
        return
    keep = np.concatenate([[True], time[1:] > np.maximum.accumulate(time)[:-1]])
    time, values = time[keep], values[keep]
    max_gap = 5 * period if max_gap is None else max_gap
    breaks = np.flatnonzero(np.diff(time) > max_gap) + 1
    for rows in np.split(np.arange(len(time)), breaks):
        if len(rows) < 2:
            continue
        t, v = time[rows], values[rows]
        bins = np.floor((t - t[0]) / period).astype(np.int64)
        occupied, position = np.unique(bins, return_inverse=True)
        count = np.bincount(position)
        means = np.stack(
            [np.bincount(position, v[:, c]) / count for c in range(v.shape[1])], axis=1
        )
        steps = int(bins[-1]) + 1
        if len(occupied) < steps:
            # Steps that have rows keep their average; the others get a value
            # on the line between their neighbours.
            grid = np.arange(steps)
            means = np.stack(
                [np.interp(grid, occupied, means[:, c]) for c in range(v.shape[1])],
                axis=1,
            )
        yield means


def median_step(time):
    """The usual interval of a log, from its increasing time stamps."""
    steps = np.diff(np.asarray(time, dtype=float))
    steps = steps[np.isfinite(steps) & (steps > 0)]
    return float(np.median(steps)) if len(steps) else None


def seconds(period):
    return f"{period:g} s"


def evenly(items, count):
    """At most `count` of `items`, spread evenly from the first to the last."""
    items = list(items)
    if len(items) <= count:
        return items
    picks = np.unique(np.linspace(0, len(items) - 1, count).round().astype(int))
    return [items[i] for i in picks]


def burst_statistics(burst):
    """Root mean square and kurtosis of each column of one burst [rows, columns]."""
    burst = np.asarray(burst, dtype=float)
    centred = burst - burst.mean(axis=0)
    variance = (centred**2).mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        kurtosis = np.where(
            variance > 0, (centred**4).mean(axis=0) / variance**2, np.nan
        )
    return np.sqrt((burst**2).mean(axis=0)), kurtosis


def load_mat(raw):
    """A MATLAB file (version 5) from its bytes, structures as objects."""
    from scipy.io import loadmat

    return loadmat(io.BytesIO(raw), struct_as_record=False, squeeze_me=True)


def mat_members(archive):
    """The MATLAB files of a zip, without the macOS resource forks."""
    return sorted(
        info.filename
        for info in archive.infolist()
        if info.filename.lower().endswith(".mat")
        and info.file_size > 0
        and not PurePosixPath(info.filename).name.startswith("._")
    )


def folder(root, number):
    """The download folder that starts with this number of NASA's list."""
    matches = [p for p in Path(root).iterdir() if p.name.startswith(f"{number}. ")]
    if len(matches) != 1:
        raise FileNotFoundError(f"No single folder '{number}. ...' in {root}")
    return matches[0]


def items(value):
    """The elements of a MATLAB struct array, also when it holds a single one."""
    return list(np.atleast_1d(value))


# ---------------------------------------------------------------- 2 composites


def composites(root, options):
    """CFRP coupons under fatigue load: strain gauges, and Lamb-wave responses.

    continuous: the strain gauge recordings stored as MATLAB files. The
    sampling rate is not documented. waveform: the response of one
    piezoelectric sensor to the burst sent by one actuator (2,000 points at
    1.2 MHz) with that burst as a companion column; a seeded sample of them,
    since every coupon has tens of thousands. Left out: X-ray images, and the
    strain recordings kept in an undocumented binary format (layups 2 and 3).
    """
    rng = np.random.default_rng(options["seed"])
    for path in sorted(folder(root, 2).glob("Layup*.zip")):
        with zipfile.ZipFile(path) as archive:
            members = mat_members(archive)
            coupons = sorted({m.split("/")[0] for m in members if "/" in m})
            for coupon in coupons:
                strain = [
                    m
                    for m in members
                    if m.startswith(coupon + "/") and "strain" in m.lower()
                ]
                for member in strain:
                    data = load_mat(archive.read(member))
                    names = sorted(
                        k
                        for k, v in data.items()
                        if not k.startswith("__")
                        and isinstance(v, np.ndarray)
                        and v.ndim == 1
                        and v.dtype.kind == "f"
                    )
                    lengths = {len(data[k]) for k in names}
                    if not names or len(lengths) != 1:
                        continue
                    yield Table(
                        "composites",
                        PurePosixPath(member).stem,
                        CONTINUOUS,
                        coupon,
                        names,
                        np.stack([data[k] for k in names], axis=1),
                        "1 sample (rate not documented)",
                        f"{path.name}/{member}",
                    )
                waves = [
                    m
                    for m in members
                    if m.startswith(coupon + "/") and "pzt" in m.lower()
                ]
                for member in evenly(waves, options["composites_files_per_coupon"]):
                    paths = items(load_mat(archive.read(member))["coupon"].path_data)
                    count = min(len(paths), options["composites_paths_per_file"])
                    for index in sorted(rng.choice(len(paths), count, replace=False)):
                        record = paths[index]
                        sensor = np.asarray(record.signal_sensor, dtype=float)
                        actuator = np.asarray(record.signal_actuator, dtype=float)
                        if sensor.ndim != 1 or sensor.shape != actuator.shape:
                            continue
                        yield Table(
                            "composites",
                            f"{PurePosixPath(member).stem}_path{index:03d}",
                            WAVEFORM,
                            coupon,
                            ["signal_sensor", "signal_actuator"],
                            np.stack([sensor, actuator], axis=1),
                            seconds(1 / float(record.sampling_rate)),
                            f"{path.name}/{member}",
                        )


# ------------------------------------------------------------------- 3 milling

MILLING_SENSORS = (
    "smcAC",
    "smcDC",
    "vib_table",
    "vib_spindle",
    "AE_table",
    "AE_spindle",
)


def milling(root, options):
    """167 cuts of a milling machine: spindle current, vibration and acoustic
    emission, 9,000 points at 250 Hz per cut. Every cut is a table."""
    path = folder(root, 3) / "mill.zip"
    with zipfile.ZipFile(path) as archive:
        runs = items(load_mat(archive.read("mill.mat"))["mill"])
    for index, run in enumerate(runs):
        columns = [
            np.asarray(getattr(run, name), dtype=float).ravel()
            for name in MILLING_SENSORS
        ]
        if len({len(c) for c in columns}) != 1:
            continue
        yield Table(
            "milling",
            f"cut{index + 1:03d}_case{int(run.case):02d}_run{int(run.run):02d}",
            CONTINUOUS,
            f"case {int(run.case)}",
            list(MILLING_SENSORS),
            np.stack(columns, axis=1),
            seconds(1 / 250),
            f"{path.name}/mill.mat",
        )


# ------------------------------------------------------------- 4 bearings (IMS)


def system_tar():
    """A tar that reads 7z and RAR: bsdtar, which Windows ships as tar.exe."""
    windows = Path("C:/Windows/System32/tar.exe")
    found = str(windows) if windows.is_file() else shutil.which("bsdtar")
    if not found:
        raise RuntimeError(
            "The IMS bearing data is a 7z archive of RAR archives. Reading it "
            "needs bsdtar (tar.exe on Windows; the libarchive-tools package on "
            "Ubuntu)."
        )
    return found


def extract(archive, target, tar):
    target.mkdir(parents=True, exist_ok=True)
    # Fixed executable; the paths are the user's own download and work folder.
    subprocess.run(  # nosec B603
        [tar, "-xf", str(archive), "-C", str(target)], check=True
    )


IMS_STAMP = re.compile(r"^\d{4}(\.\d{2}){5}$")


def bearings_ims(root, options):
    """Three run-to-failure tests of four bearings on one shaft (IMS, Cincinnati).

    Every ten minutes the rig recorded one second of vibration at 20 kHz, on
    8 channels in the first test and 4 in the others. trend: the root mean
    square and kurtosis of every channel per recording, over the whole test.
    waveform: a few whole recordings, spread evenly over each test.
    """
    import pandas as pd

    path = folder(root, 4) / "IMS.7z"
    work = Path(options["work"]) / "ims"
    tar = system_tar()
    if not any(work.glob("*.rar")):
        extract(path, work, tar)
    for archive in sorted(work.glob("*.rar")):
        test = archive.stem
        target = work / test
        if not target.is_dir():
            partial = work / (test + ".partial")
            shutil.rmtree(partial, ignore_errors=True)
            extract(archive, partial, tar)
            partial.rename(target)
        files = sorted(
            p for p in target.rglob("*") if p.is_file() and IMS_STAMP.match(p.name)
        )
        if not files:
            continue
        stamps = pd.to_datetime([p.name for p in files], format="%Y.%m.%d.%H.%M.%S")
        time = (stamps - stamps[0]).total_seconds().to_numpy()
        whole = set(evenly(range(len(files)), options["ims_waveforms_per_test"]))
        rows, channels = [], None
        for index, file in enumerate(files):
            burst = pd.read_csv(
                file, sep="\t", header=None, dtype=np.float32
            ).to_numpy()
            if channels is None:
                count = burst.shape[1]
                channels = (
                    [f"bearing{b}_{axis}" for b in range(1, 5) for axis in "xy"]
                    if count == 8
                    else [f"bearing{b}" for b in range(1, count + 1)]
                )
            if burst.shape[1] != len(channels):
                rows.append(np.full(2 * len(channels), np.nan))
                continue
            rows.append(np.concatenate(burst_statistics(burst)))
            if index in whole:
                yield Table(
                    "bearings_ims",
                    f"{test}_{file.name}",
                    WAVEFORM,
                    test,
                    channels,
                    burst,
                    seconds(1 / 20000),
                    f"{path.name}/{archive.name}/{file.name}",
                )
        names = [f"rms_{c}" for c in channels] + [f"kurtosis_{c}" for c in channels]
        for part, values in enumerate(regrid(time, np.stack(rows), 600.0, 3600.0)):
            yield Table(
                "bearings_ims",
                f"{test}_trend_{part + 1:02d}",
                TREND,
                test,
                names,
                values,
                "10 min (one recording)",
                f"{path.name}/{archive.name}",
            )


# ------------------------------------------------------------- 5 battery aging


def battery_aging(root, options):
    """Li-ion cells cycled to end of life on a test stand (B0005 to B0056).

    continuous: a cell's charge and discharge cycles one after the other, on
    a 10-second grid. The stand did not log the rests between cycles, so the
    table steps from the end of one cycle to the start of the next. Columns:
    the cell's voltage, current and temperature, and the current and voltage
    at the charger (while charging) or the load (while discharging). Left
    out: impedance sweeps, which are not time series. A cell that is in two
    downloads is taken from the one with more data.
    """
    period = options["battery_aging_seconds"]
    best = {}
    for path in sorted(folder(root, 5).glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            for member in mat_members(archive):
                cell = PurePosixPath(member).stem
                data = load_mat(archive.read(member))
                if cell not in data:
                    continue
                parts = []
                for cycle in items(data[cell].cycle):
                    if cycle.type not in ("charge", "discharge"):
                        continue
                    record = cycle.data
                    outer = "charge" if cycle.type == "charge" else "load"
                    try:
                        columns = [
                            record.Voltage_measured,
                            record.Current_measured,
                            record.Temperature_measured,
                            getattr(record, f"Current_{outer}"),
                            getattr(record, f"Voltage_{outer}"),
                        ]
                        time = np.atleast_1d(record.Time)
                    except AttributeError:
                        continue
                    columns = [np.atleast_1d(c) for c in columns]
                    if len(time) < 3 or any(len(c) != len(time) for c in columns):
                        continue
                    parts += list(
                        regrid(time, np.stack(columns, axis=1), period, 30 * period)
                    )
                if not parts:
                    continue
                values = np.concatenate(parts)
                if cell not in best or len(values) > len(best[cell].values):
                    best[cell] = Table(
                        "battery_aging",
                        cell,
                        CONTINUOUS,
                        cell,
                        [
                            "voltage_measured",
                            "current_measured",
                            "temperature_measured",
                            "current_charger_or_load",
                            "voltage_charger_or_load",
                        ],
                        values,
                        f"{seconds(period)} (rests between cycles not logged)",
                        f"{path.name}/{member}",
                    )
    yield from (best[cell] for cell in sorted(best))


# ------------------------------------------------- 6 turbofan engines (C-MAPSS)


def turbofan(root, options):
    """Simulated turbofan engines run to failure (C-MAPSS, FD001 to FD004).

    trend: one table per engine, one row per flight: three operating settings
    and 21 sensors. Both the training engines (run to failure) and the test
    engines (cut off earlier) are used; the remaining-life labels are not.
    """
    path = folder(root, 6) / "CMAPSSData.zip"
    columns = [f"setting_{i}" for i in (1, 2, 3)] + [
        f"sensor_{i:02d}" for i in range(1, 22)
    ]
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not re.fullmatch(r"(train|test)_FD00\d\.txt", member):
                continue
            data = np.loadtxt(io.BytesIO(archive.read(member)))
            for engine in np.unique(data[:, 0]).astype(int):
                rows = data[data[:, 0] == engine]
                rows = rows[np.argsort(rows[:, 1])]
                stem = member[:-4]
                yield Table(
                    "turbofan",
                    f"{stem}_engine{engine:03d}",
                    TREND,
                    f"{stem} engine {engine}",
                    columns,
                    rows[:, 2:26],
                    "1 flight",
                    f"{path.name}/{member}",
                )


# ----------------------------------------------- 8 and 13: IGBT and MOSFET aging


def measurement_tables(dataset, measurement, name, unit, source, options):
    """Tables from the aging rig's `measurement` structure (IGBT and MOSFET).

    continuous: the slow log of supply, voltages, current and temperatures.
    waveform: a few of the oscilloscope captures of one switching period,
    averaged down to at most `transient_points` points.
    """
    steady = [
        r
        for r in items(getattr(measurement, "steadyState", []))
        if hasattr(r, "timeDomain") and hasattr(r, "timeEpoch")
    ]
    if len(steady) > 2:
        # The fields of a record in the middle: the first can be incomplete.
        sample = steady[len(steady) // 2].timeDomain
        fields = [
            f
            for f in getattr(sample, "_fieldnames", [])
            if isinstance(getattr(sample, f), (int, float))
        ]
        values, time = [], []
        for record in steady:
            try:
                row = [float(getattr(record.timeDomain, f)) for f in fields]
                stamp = float(record.timeEpoch)
            except (AttributeError, TypeError, ValueError):
                continue
            if stamp > 0:
                values.append(row)
                time.append(stamp)
        time = np.array(time)
        # Some files count the time in days, the others in seconds.
        time = time * 86400 if len(time) and np.median(time) < 1e7 else time
        period = median_step(time) if fields and len(time) > 2 else None
        if period:
            values = np.array(values)
            # A sensor that was not connected (no numbers at all) is dropped.
            connected = np.isfinite(values).mean(axis=0) > 0.5
            fields = [f for f, keep in zip(fields, connected) if keep]
            parts = regrid(time, values[:, connected], period, 10 * period)
            for part, rows in enumerate(parts):
                yield Table(
                    dataset,
                    f"{name}_steady_{part + 1:02d}",
                    CONTINUOUS,
                    unit,
                    fields,
                    rows,
                    seconds(round(period, 3)),
                    source,
                )
    captures = [
        (index, r)
        for index, r in enumerate(items(getattr(measurement, "transient", [])))
        if hasattr(r, "timeDomain")
    ]
    for index, record in evenly(captures, options["transients_per_file"]):
        domain = record.timeDomain
        fields = [
            f
            for f in domain._fieldnames
            if isinstance(getattr(domain, f), np.ndarray)
            and getattr(domain, f).ndim == 1
            and getattr(domain, f).dtype.kind == "f"
        ]
        if not fields or len({len(getattr(domain, f)) for f in fields}) != 1:
            continue
        values = np.stack([getattr(domain, f) for f in fields], axis=1)
        factor = max(1, len(values) // options["transient_points"])
        if factor > 1:
            rows = len(values) // factor * factor
            values = values[:rows].reshape(-1, factor, len(fields)).mean(axis=1)
        yield Table(
            dataset,
            f"{name}_transient_{index:05d}",
            WAVEFORM,
            unit,
            fields,
            values,
            seconds(float(domain.dt) * factor),
            source,
        )


def igbt_aging(root, options):
    """IGBTs aged by thermal overstress.

    continuous: gate and collector voltage and current and the temperatures
    during aging, from the direct-current test (20 Hz) and the slow log of the
    switching tests. waveform: oscilloscope captures of single switching
    periods. Left out: the source-meter characterisation sweeps (current
    against voltage, not time series).
    """
    path = next(folder(root, 8).glob("*.zip"))
    with zipfile.ZipFile(path) as archive:
        for member in mat_members(archive):
            data = load_mat(archive.read(member))
            stem = re.sub(r"\s+", "_", PurePosixPath(member).stem.strip())
            source = f"{path.name}/{member}"
            if "measurement" in data:
                unit = re.match(r"[A-Za-z]+\d*", stem).group(0)
                yield from measurement_tables(
                    "igbt_aging", data["measurement"], stem, unit, source, options
                )
                continue
            if "TIME" not in data:
                continue
            names = sorted(
                k
                for k, v in data.items()
                if k.isupper()
                and k != "TIME"
                and isinstance(v, np.ndarray)
                and v.shape == data["TIME"].shape
            )
            period = median_step(data["TIME"])
            values = np.stack([data[k] for k in names], axis=1)
            for part, rows in enumerate(regrid(data["TIME"], values, period)):
                yield Table(
                    "igbt_aging",
                    f"dc_gate_{stem}_{part + 1:02d}",
                    CONTINUOUS,
                    "dc_gate_device",
                    [k.lower() for k in names],
                    rows,
                    seconds(round(period, 4)),
                    source,
                )


def _mosfet_file(job):
    path, member, options = job
    with zipfile.ZipFile(path) as archive:
        data = load_mat(archive.read(member))
    if "measurement" not in data:
        return []
    stem = PurePosixPath(member).stem
    unit = stem.split("_run_")[0]
    source = f"{Path(path).name}/{member}"
    return list(
        measurement_tables(
            "mosfet_aging", data["measurement"], stem, unit, source, options
        )
    )


def mosfet_aging(root, options):
    """Power MOSFETs aged by thermal overstress, 42 devices in 105 runs.

    continuous: supply and drain-source voltage, drain current and the package
    and flange temperatures, logged about every 0.4 s. waveform: oscilloscope
    captures of single switching periods (1,000 points, 1 microsecond apart).
    Left out: the temperature controller's set points.
    """
    from concurrent.futures import ProcessPoolExecutor

    path = next(folder(root, 13).glob("*.zip"))
    with zipfile.ZipFile(path) as archive:
        members = [
            m
            for m in mat_members(archive)
            if re.fullmatch(r"Test_\d+_run_\d+\.mat", PurePosixPath(m).name)
        ]
    jobs = [(str(path), member, options) for member in members]
    workers = max(1, int(options["workers"]))
    if workers == 1:
        for job in jobs:
            yield from _mosfet_file(job)
        return
    with ProcessPoolExecutor(workers) as pool:
        for tables in pool.map(_mosfet_file, jobs):
            yield from tables


# ------------------------------------------------------- 10 bearings (FEMTO)


def _clock(frame, fraction):
    """Seconds since the first row, from hour, minute, second and a fraction."""
    time = frame[0] * 3600.0 + frame[1] * 60.0 + frame[2] + frame[3] * fraction
    time = time.to_numpy(dtype=float)
    # A test that runs past midnight starts counting hours again.
    return time + 86400.0 * np.cumsum(np.concatenate([[0], np.diff(time) < -43200]))


def femto_bearing(root, options):
    """17 bearings run to failure on the PRONOSTIA rig (FEMTO-ST).

    Every 10 seconds the rig recorded 0.1 s of horizontal and vertical
    vibration at 25.6 kHz, and for most bearings the temperature at 10 Hz.
    trend: per recording the root mean square and kurtosis of both directions
    and the temperature at that moment. waveform: a few whole recordings per
    bearing. The truncated copies of the test bearings ("Test_set") repeat the
    start of the full ones and are left out.
    """
    import pandas as pd

    path = next(folder(root, 10).glob("*.zip"))

    def read(archive, member):
        raw = archive.read(member)
        separator = ";" if b";" in raw[:200] else ","
        return pd.read_csv(io.BytesIO(raw), sep=separator, header=None)

    with zipfile.ZipFile(path) as outer:
        for inner_name in ("Training_set.zip", "Validation_Set.zip"):
            with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                names = [n for n in inner.namelist() if n.endswith(".csv")]
                for bearing in sorted({PurePosixPath(n).parent.name for n in names}):
                    mine = sorted(n for n in names if f"/{bearing}/" in n)
                    bursts = [
                        n for n in mine if PurePosixPath(n).name.startswith("acc")
                    ]
                    heat = [n for n in mine if PurePosixPath(n).name.startswith("temp")]
                    whole = set(evenly(bursts, options["femto_waveforms_per_bearing"]))
                    source = f"{path.name}/{inner_name}"
                    time, rows = [], []
                    for member in bursts:
                        frame = read(inner, member)
                        burst = frame[[4, 5]].to_numpy(dtype=float)
                        time.append(
                            frame.iloc[0, 0] * 3600.0
                            + frame.iloc[0, 1] * 60.0
                            + frame.iloc[0, 2]
                        )
                        rows.append(np.concatenate(burst_statistics(burst)))
                        if member in whole:
                            yield Table(
                                "femto_bearing",
                                f"{bearing}_{PurePosixPath(member).stem}",
                                WAVEFORM,
                                bearing,
                                ["acceleration_horizontal", "acceleration_vertical"],
                                burst,
                                seconds(1 / 25600),
                                f"{source}/{member}",
                            )
                    if len(rows) < 2:
                        continue
                    time = np.array(time)
                    time = time + 86400.0 * np.cumsum(
                        np.concatenate([[0], np.diff(time) < -43200])
                    )
                    values = np.stack(rows)
                    columns = [
                        "rms_horizontal",
                        "rms_vertical",
                        "kurtosis_horizontal",
                        "kurtosis_vertical",
                    ]
                    if heat:
                        frames = pd.concat([read(inner, m) for m in heat])
                        clock = _clock(frames, 0.1)
                        order = np.argsort(clock, kind="stable")
                        # The two clocks start at the same hour of the same day.
                        temperature = np.interp(
                            time, clock[order], frames[4].to_numpy(dtype=float)[order]
                        )
                        values = np.column_stack([values, temperature])
                        columns = columns + ["temperature"]
                    parts = regrid(time - time[0], values, 10.0, 60.0)
                    for part, part_rows in enumerate(parts):
                        yield Table(
                            "femto_bearing",
                            f"{bearing}_trend_{part + 1:02d}",
                            TREND,
                            bearing,
                            columns,
                            part_rows,
                            "10 s (one recording)",
                            f"{source}/{bearing}",
                        )


# ---------------------------------------------- 11 randomized battery usage


def battery_random_walk(root, options):
    """28 Li-ion cells under randomised charge and discharge currents.

    continuous: a cell's voltage, current and temperature over the whole
    experiment (months), on a 10-second grid. The stand logged every second
    during load changes and every minute during rests and charging; the grid
    averages the former and interpolates the latter. The table is cut where
    the log has a gap of more than ten minutes.
    """
    period = options["battery_random_walk_seconds"]
    for path in sorted(folder(root, 11).glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            for member in mat_members(archive):
                cell = PurePosixPath(member).stem
                steps = items(load_mat(archive.read(member))["data"].step)
                time, columns = [], [[], [], []]
                for step in steps:
                    stamp = np.atleast_1d(step.time).astype(float)
                    fields = [
                        np.atleast_1d(getattr(step, name)).astype(float)
                        for name in ("voltage", "current", "temperature")
                    ]
                    if any(len(f) != len(stamp) for f in fields):
                        continue
                    time.append(stamp)
                    for column, field in zip(columns, fields):
                        column.append(field)
                del steps
                values = np.stack([np.concatenate(c) for c in columns], axis=1)
                parts = regrid(np.concatenate(time), values, period, 600.0)
                for part, rows in enumerate(parts):
                    yield Table(
                        "battery_random_walk",
                        f"{cell}_{part + 1:03d}",
                        CONTINUOUS,
                        cell,
                        ["voltage", "current", "temperature"],
                        rows,
                        seconds(period),
                        f"{path.name}/{member}",
                    )


# ------------------------------------------------ 12 capacitor electrical stress


def capacitor_stress(root, options):
    """Electrolytic capacitors aged by charging and discharging (10, 12, 14 V).

    About every two minutes the rig captured 400 points of the charging
    curve: the load voltage VL and the capacitor voltage VO. trend: the mean,
    lowest and highest value of both per capture, over the whole experiment.
    waveform: a few whole captures per capacitor. Left out: the impedance
    spectroscopy sweeps, which are not time series.
    """
    import h5py

    for path in sorted(folder(root, 12).glob("ES*.mat")):
        with h5py.File(path, "r") as file:
            transient = file[path.stem]["Transient_Data"]
            stamps = transient["Serial_Date"][()].ravel() * 86400.0
            for capacitor in sorted(k for k in transient if k != "Serial_Date"):
                load = transient[capacitor]["VL"][()]
                output = transient[capacitor]["VO"][()]
                if load.shape != output.shape or load.ndim != 2:
                    continue
                # One capture per row, whichever way MATLAB stored the matrix.
                if load.shape[0] < load.shape[1]:
                    load, output = load.T, output.T
                captures = min(len(load), len(stamps))
                load, output = load[:captures], output[:captures]
                source = f"{path.name}/Transient_Data/{capacitor}"
                # A capture fills only part of its 400 places, and VL was not
                # recorded during parts of the experiment.
                both = np.isfinite(load) & np.isfinite(output)
                usable = np.flatnonzero(both.sum(axis=1) >= options["shortest_table"])
                for index in evenly(usable, options["capacitor_waveforms"]):
                    yield Table(
                        "capacitor_stress",
                        f"{capacitor}_capture_{index:05d}",
                        WAVEFORM,
                        capacitor,
                        ["VL", "VO"],
                        np.stack([load[index], output[index]], axis=1)[both[index]],
                        "1 sample (rate not documented)",
                        source,
                    )

                def statistics(block):
                    with np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        return [
                            np.nanmean(block, axis=1),
                            np.nanmin(block, axis=1),
                            np.nanmax(block, axis=1),
                        ]

                values = np.stack(statistics(load) + statistics(output), axis=1)
                del load, output
                names = ["VL_mean", "VL_min", "VL_max", "VO_mean", "VO_min", "VO_max"]
                period = median_step(stamps[:captures])
                with_load = np.isfinite(values[:, 0])
                # Where VL is missing, the trend holds the capacitor voltage only.
                for label, rows_used, columns in (
                    ("trend", with_load, slice(0, 6)),
                    ("trend_VO_only", ~with_load, slice(3, 6)),
                ):
                    parts = regrid(
                        stamps[:captures][rows_used],
                        values[rows_used, columns],
                        period,
                        10 * period,
                    )
                    for part, rows in enumerate(parts):
                        yield Table(
                            "capacitor_stress",
                            f"{capacitor}_{label}_{part + 1:02d}",
                            TREND,
                            capacitor,
                            names[columns],
                            rows,
                            f"{seconds(round(period))} (one capture)",
                            source,
                        )


# ---------------------------------------------------------- 15 HIRF battery


def battery_hirf(root, options):
    """Flights of an electric model aircraft (Edge 540T) with four battery packs.

    continuous: per flight the motor speed and the voltage, current and
    temperature of the packs and speed controllers, recorded at 200 Hz and
    averaged here to `hirf_points_per_second`. Left out: the on-board health
    monitor's own estimates and predictions (`BHM`), which are model output.
    """
    period = 1.0 / options["hirf_points_per_second"]
    for path in sorted(folder(root, 15).glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            for member in mat_members(archive):
                data = load_mat(archive.read(member))["data"]
                time = np.atleast_1d(data.t).astype(float)
                names = [
                    f
                    for f in data._fieldnames
                    if f != "t"
                    and isinstance(getattr(data, f), np.ndarray)
                    and getattr(data, f).shape == time.shape
                ]
                if not names:
                    continue
                values = np.stack([getattr(data, f) for f in names], axis=1)
                flight = PurePosixPath(member).stem
                for part, rows in enumerate(regrid(time, values, period, 1.0)):
                    yield Table(
                        "battery_hirf",
                        f"{flight}_{part + 1:02d}",
                        CONTINUOUS,
                        flight,
                        names,
                        rows,
                        seconds(period),
                        f"{path.name}/{member}",
                    )


# --------------------------------------------- 16 small satellite power


def satellite_power(root, options):
    """Two battery packs (two cells in series) under a small satellite's load profile.

    continuous: the pack's voltage and current, logged every second for 26.5
    hours (PK31) and 2.2 hours (PK35) in steps of 61 points with 3-second
    pauses between them, which the 1-second grid fills in. The long logs are
    cut into tables of `satellite_hours_per_table` hours, so that they give
    windows like the other datasets' tables do. Left out: the temperature
    channel (zero throughout, or -0.001 for PK35: no sensor was connected)
    and the stand's capacity and energy counters, which are the current
    summed up.
    """
    period = 1.0
    length = int(round(options["satellite_hours_per_table"] * 3600 / period))
    path = next(folder(root, 16).glob("*.zip"))
    with zipfile.ZipFile(path) as archive:
        for member in mat_members(archive):
            pack = PurePosixPath(member).stem
            time, columns = [], [[], []]
            for step in items(load_mat(archive.read(member))["data"].step):
                stamp = np.atleast_1d(step.time).astype(float)
                fields = [
                    np.atleast_1d(getattr(step, name)).astype(float)
                    for name in ("voltage", "current")
                ]
                if any(len(f) != len(stamp) for f in fields):
                    continue
                time.append(stamp)
                for column, field in zip(columns, fields):
                    column.append(field)
            values = np.stack([np.concatenate(c) for c in columns], axis=1)
            number = 0
            for rows in regrid(np.concatenate(time), values, period, 10 * period):
                for start in range(0, len(rows), length):
                    number += 1
                    yield Table(
                        "satellite_power",
                        f"{pack}_{number:02d}",
                        CONTINUOUS,
                        pack,
                        ["voltage", "current"],
                        rows[start : start + length],
                        seconds(period),
                        f"{path.name}/{member}",
                    )


# ---------------------------------------- 17 turbofan engines in flight (N-CMAPSS)

# Files of the download that cannot be read, and why.
NCMAPSS_UNREADABLE = {
    "N-CMAPSS_DS08d-010.h5": "32 bytes shorter in the download than its own "
    "header says, and its index of contents is damaged (checked 2026-11-30)",
}


def turbofan_flights(root, options):
    """Simulated turbofan engines run to failure on real flight profiles (N-CMAPSS).

    continuous: whole flights recorded at 1 Hz, `ncmapss_flights_per_engine`
    per engine spread evenly over its life (its first to its last flight):
    the four flight conditions (altitude, Mach number, throttle angle, fan
    inlet temperature) and the 14 measured sensors. The development and the
    test engines of nine of the ten files are used: DS08d cannot be read
    (`NCMAPSS_UNREADABLE`). Left out as well: the 14 virtual sensors
    and the 10 health parameters, which are internal states of the simulation
    that no engine measures, and the remaining-life labels. There are no
    per-flight summaries (trend): an engine flies at most about 100 flights,
    too few rows for a case. Each file is unpacked by itself (2 to 4 GB) to
    the work folder, read and deleted again.
    """
    import h5py

    path = folder(root, 17) / "data_set.zip"
    work = Path(options["work"]) / "ncmapss"
    count = options["ncmapss_flights_per_engine"]
    with zipfile.ZipFile(path) as archive:
        members = sorted(
            m
            for m in archive.namelist()
            if m.endswith(".h5") and PurePosixPath(m).name not in NCMAPSS_UNREADABLE
        )
        for member in members:
            name = PurePosixPath(member).stem.removeprefix("N-CMAPSS_")
            unpacked = work / PurePosixPath(member).name
            if not unpacked.is_file():
                work.mkdir(parents=True, exist_ok=True)
                partial = unpacked.with_suffix(".partial")
                with archive.open(member) as source, open(partial, "wb") as target:
                    shutil.copyfileobj(source, target, 16 << 20)
                partial.replace(unpacked)
            try:
                with h5py.File(unpacked, "r") as file:
                    columns = [
                        value.decode()
                        for value in (*file["W_var"][:], *file["X_s_var"][:])
                    ]
                    for split in ("dev", "test"):
                        yield from _engine_flights(
                            file, split, name, columns, count, f"{path.name}/{member}"
                        )
            finally:
                unpacked.unlink(missing_ok=True)


def _engine_flights(file, split, name, columns, count, source):
    """The chosen flights of every engine in one part (dev or test) of a file."""
    labels = file[f"A_{split}"][:, :2].astype(np.int64)  # engine, flight
    edges = np.flatnonzero((np.diff(labels, axis=0) != 0).any(axis=1)) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(labels)]])
    flights = {}
    for start, end in zip(starts, ends):
        engine, flight = labels[start]
        flights.setdefault(int(engine), []).append((int(flight), start, end))
    for engine, flown in sorted(flights.items()):
        for flight, start, end in evenly(sorted(flown), count):
            values = np.hstack(
                [file[f"W_{split}"][start:end], file[f"X_s_{split}"][start:end]]
            )
            yield Table(
                "turbofan_flights",
                f"{name}_{split}_engine{engine:02d}_flight{flight:03d}",
                CONTINUOUS,
                f"{name} {split} engine {engine}",
                columns,
                values,
                "1 s",
                source,
            )


# ------------------------------------- 18 fatigue cracks in aluminium lap joints


def lap_joint_cracks(root, options):
    """Lamb waves through riveted aluminium lap joints growing a fatigue crack.

    Eight specimens (T1 to T8, the PHM Society's 2019 data challenge) were
    loaded on a fatigue machine; at several moments of their life (a number
    of load cycles) a piezo actuator sent a burst through the joint and a
    piezo sensor across the first rivet row received it. waveform: one such
    measurement, 4,000 points at 20 MHz, of the excitation and the received
    signal, both in volts. Every measurement was made twice in a row; the
    repetitions agree closely (correlation 0.97), so only the first is used.
    Left out: the applied load profiles (the machine's programme, not a
    measurement) and the crack lengths of the specimens' descriptions (one
    value per measurement, a handful per specimen).
    """
    path = folder(root, 18) / "PHMDC2019_Data.zip"
    with zipfile.ZipFile(path) as archive:
        members = sorted(
            m
            for m in archive.namelist()
            if re.fullmatch(r"PHMDC2019_Data/\w+/T\d+/\d+/signal_1\.csv", m)
        )
        for member in members:
            parts = PurePosixPath(member).parts
            specimen, cycles = parts[2], int(parts[3])
            # Some files end their lines with a carriage return only.
            raw = archive.read(member).replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            # "NA" (38 time stamps in the middle of most captures) becomes NaN.
            frame = np.genfromtxt(io.BytesIO(raw), delimiter=",", skip_header=1)
            # T6's time column is rounded to 0.1 microseconds, so the step is
            # taken over the whole capture, from its first and last time stamp.
            stamped = np.flatnonzero(np.isfinite(frame[:, 0]))
            first, last = stamped[0], stamped[-1]
            period = (frame[last, 0] - frame[first, 0]) / (last - first)
            yield Table(
                "lap_joint_cracks",
                f"{specimen}_cycle{cycles:06d}",
                WAVEFORM,
                specimen,
                ["excitation", "received"],
                frame[:, 1:3],
                seconds(float(f"{period:.3g}")),
                f"{path.name}/{member}",
            )


# The datasets in the order of NASA's list; the number is the download folder's.
READERS = {
    "composites": (2, composites),
    "milling": (3, milling),
    "bearings_ims": (4, bearings_ims),
    "battery_aging": (5, battery_aging),
    "turbofan": (6, turbofan),
    "igbt_aging": (8, igbt_aging),
    "femto_bearing": (10, femto_bearing),
    "battery_random_walk": (11, battery_random_walk),
    "capacitor_stress": (12, capacitor_stress),
    "mosfet_aging": (13, mosfet_aging),
    "battery_hirf": (15, battery_hirf),
    "satellite_power": (16, satellite_power),
    "turbofan_flights": (17, turbofan_flights),
    "lap_joint_cracks": (18, lap_joint_cracks),
}
TITLES = {
    "composites": "CFRP Composites",
    "milling": "Milling",
    "bearings_ims": "Bearings (IMS)",
    "battery_aging": "Battery aging",
    "turbofan": "Turbofan engines (C-MAPSS)",
    "igbt_aging": "IGBT accelerated aging",
    "femto_bearing": "Bearings (FEMTO)",
    "battery_random_walk": "Randomized battery usage",
    "capacitor_stress": "Capacitor electrical stress",
    "mosfet_aging": "MOSFET thermal overstress",
    "battery_hirf": "HIRF battery (flights)",
    "satellite_power": "Small satellite power",
    "turbofan_flights": "Turbofan engines in flight (N-CMAPSS)",
    "lap_joint_cracks": "Lap joint fatigue cracks",
}
