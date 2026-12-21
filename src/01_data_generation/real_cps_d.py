"""Cyber-physical readers, group d (collection real_add_v5_cps; see real_cps_sources.py)."""

import re
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
from real_data_tables import (
    Stretch,
    _numeric,
    _runs,
    _spread,
    _spread_over,
    spread_pieces,
)

# mstw_endmill: pieces as recorded (1 kHz) per recording, and the values per
# row of the slow view of a whole recording (0.5 s).
MSTW_PIECES = 3
MSTW_SLOW_VALUES = 500
# mstw_endmill: the clock step (s), and the least lag-1 autocorrelation of a
# load-cell axis that carries a signal (below it: white noise of the DAQ).
MSTW_STEP = 0.001
MSTW_MIN_LAG1 = 0.5
# inconel_drilling: holes per drill kept as recorded (spread over its life).
INCONEL_HOLES = 120
# ti_thin_wall_milling: pieces per run of the forces and accelerations
# (10 kHz), and of the laser displacement (4 kHz).
TI_FORCE_PIECES = 15
TI_DISPLACEMENT_PIECES = 10
# chatter_turning: pieces per cut as recorded (160 kHz), and the values per
# row of the slow view of a whole cut (10 ms).
CHATTER_PIECES = 5
CHATTER_SLOW_VALUES = 1600


def _window_rms(values, size):
    """Root mean square about the mean, per window of `size` rows (the last, partial one dropped)."""
    rows = len(values) // size * size
    blocks = values[:rows].reshape(-1, size, values.shape[1])
    centred = blocks - blocks.mean(axis=1, keepdims=True)
    return np.sqrt((centred**2).mean(axis=1))


def _window_mean(values, size):
    rows = len(values) // size * size
    return values[:rows].reshape(-1, size, values.shape[1]).mean(axis=1)


def mstw_endmill(public):
    """Twenty-five end mills worn from new to about 300 µm flank wear, multi-sensor (MSTW EndMill; Sayyad, Kumar and Bongale, 2026).

    End milling at 25 combinations of spindle speed, feed and depth of
    cut, one tool each, 24 to 39 passes (recordings of 5 to 10 minutes) per
    tool until the end of its life; a DAQ logged at 1 kHz the spindle and
    table vibration, a three-axis load cell and the
    spindle motor current (all as sensor volts, as published). The 13 GB
    archive was not downloaded whole: 6 recordings per tool, spread from the
    first pass to the last, were read out of it by HTTP range requests into
    `Sensor_Data_DAQ_chosen.zip` (members unchanged). Two views per
    recording: `MSTW_PIECES` pieces as recorded, and the whole pass with one
    row per `MSTW_SLOW_VALUES` values (root mean square about the mean of the
    vibrations and the current, mean of the forces).

    Left out: a load-cell axis whose lag-1 autocorrelation over the
    recording is below `MSTW_MIN_LAG1` (white noise at the DAQ floor: the x
    and y axes in most recordings); lines that do not have seven fields and
    the rows around jumps of the clock (three of the publisher's files have
    pieces of other passages spliced in; the stretch is cut there); two
    recordings published twice under two tools (same bytes); the tool-wear
    table (one value per pass).
    """
    names = {
        "Vib_Spindle": "spindle vibration",
        "Vib_Table": "table vibration",
        "X_Load_Cell": "force x",
        "Y_Load_Cell": "force y",
        "Z_Load_Cell": "force z",
        "Current": "spindle current",
    }
    columns = ["Time", *names]
    figures = ["rms", "rms", "mean", "mean", "mean", "rms"]
    archive_file = public / "mstw_endmill" / "Sensor_Data_DAQ_chosen.zip"
    with zipfile.ZipFile(archive_file) as archive:
        infos = [i for i in archive.infolist() if i.filename.endswith(".csv")]
        copies = Counter((i.CRC, i.file_size) for i in infos)

        def order(info):
            case, recording = re.search(
                r"/(\d+)_[^/]+/Recording (\d+)", info.filename
            ).groups()
            return int(case), int(recording)

        for info in sorted(infos, key=order):
            if copies[(info.CRC, info.file_size)] > 1:
                continue
            case, recording = order(info)
            label = f"tool_{case:02d}/pass_{recording:02d}"
            with archive.open(info) as stream:
                frame = pd.read_csv(
                    stream,
                    header=None,
                    names=columns,
                    on_bad_lines="skip",
                    dtype=str,
                )
            values = _numeric(frame).dropna().to_numpy(dtype=np.float64)
            del frame
            steps = np.abs(np.diff(values[:, 0]) - MSTW_STEP) > MSTW_STEP / 10
            values = values[:, 1:]
            centred = values - values.mean(axis=0)
            with np.errstate(all="ignore"):
                lag1 = (centred[1:] * centred[:-1]).mean(axis=0) / centred.var(axis=0)
            keep = [
                i
                for i, column in enumerate(names)
                if "Load_Cell" not in column or lag1[i] >= MSTW_MIN_LAG1
            ]
            channels = [list(names.values())[i] for i in keep]
            slow = [f"{channels[k]}, {figures[i]}" for k, i in enumerate(keep)]
            for start, stop in _runs(np.r_[False, steps]):
                part = values[start:stop][:, keep]
                if len(part) < MSTW_SLOW_VALUES * 112:
                    continue
                name = label if start == 0 else f"{label}/from_{start}"
                yield from spread_pieces(
                    "mstw_endmill", name, channels, part, MSTW_PIECES
                )
                rms = _window_rms(part, MSTW_SLOW_VALUES)
                mean = _window_mean(part, MSTW_SLOW_VALUES)
                use_rms = np.asarray([figures[i] == "rms" for i in keep])
                yield Stretch(
                    "mstw_endmill",
                    f"{name}/slow",
                    slow,
                    np.where(use_rms, rms, mean),
                )
            del values, centred


def inconel_drilling(public):
    """Seven drills used on Inconel 718 plates until they broke: spindle and feed motor currents per hole (UPV/EHU and BCAM, 2026).

    Solid carbide drills of 8.5 mm in a five-axis machining centre, at three
    cutting speeds and two plate thicknesses; 195 to 726 holes per drill.
    The Sinumerik control traced the spindle motor current and the feed
    drive current (A) at 250 Hz; the publisher cut each hole's trace to the
    drilling (from 0.25 mm above the plate, 4 to 7.5 s) and subtracted the
    current before the drill engaged. Two views: `INCONEL_HOLES` holes per
    drill, spread over its life, as recorded; and the whole life of each
    drill with one row per hole (mean, standard deviation and largest
    magnitude of each current over the hole; a hole without a trace is an
    empty row). The flank-wear table is not read (one value per 15 holes).
    """
    columns = ["Feed driver (A)", "Spindle motor (A)"]
    channels = ["feed drive current", "spindle motor current"]
    figures = [
        f"{channel}, {figure}"
        for figure in ("mean", "std", "peak")
        for channel in channels
    ]
    with zipfile.ZipFile(public / "inconel_drilling" / "dataset.zip") as archive:
        holes = {}
        for name in archive.namelist():
            match = re.search(r"Tool_(\d+)/Hole_(\d+)\.csv$", name)
            if match:
                holes.setdefault(int(match.group(1)), {})[int(match.group(2))] = name
        for tool, files in sorted(holes.items()):
            numbers = sorted(files)
            chosen = set(_spread(numbers, INCONEL_HOLES))
            rows = []
            for number in numbers:
                frame = pd.read_csv(archive.open(files[number]), sep=";")
                values = _numeric(frame.reindex(columns=columns)).to_numpy(
                    dtype=np.float64
                )
                if len(values) < 112:
                    rows.append(np.full(len(figures), np.nan))
                    continue
                rows.append(
                    np.r_[
                        np.nanmean(values, axis=0),
                        np.nanstd(values, axis=0),
                        np.nanmax(np.abs(values), axis=0),
                    ]
                )
                if number in chosen:
                    yield Stretch(
                        "inconel_drilling",
                        f"tool_{tool}/hole_{number:03d}",
                        channels,
                        values,
                    )
            yield Stretch(
                "inconel_drilling", f"tool_{tool}/by_hole", figures, np.asarray(rows)
            )


def ti_thin_wall_milling(public):
    """Peripheral end milling of thin Ti6Al4V walls, forces, moments, accelerations and wall displacement (Amrita Vishwa Vidyapeetham, 2026).

    Fourteen runs of a design of experiments (spindle speed, feed, axial
    depth of cut), one pass of 20 to 32 s each along a cantilevered plate
    with a 10 mm four-flute carbide end mill. Downloaded: the publisher's
    "Preprocessed Sensor Data" (forces Fx, Fy, Fz in N and moments Mx, My,
    Mz in N m from a dynamometer, accelerations of the workpiece Ax, Ay, Az
    in g, all at 10 kHz on one clock; and the distance of a laser
    triangulation sensor to the wall in mm at 4 kHz, during the milling
    pass and during an air pass at the same positions). Only the cutting
    window of `Cutting_Regions.csv` is read. Two kinds of stretches per run:
    `TI_FORCE_PIECES` pieces of the nine 10 kHz channels, and
    `TI_DISPLACEMENT_PIECES` pieces of the displacement (milling pass; the
    air pass as a covariate only), cut where the laser has no reading. Not
    downloaded: the "Processed" data (the same signals cut into segments)
    and the surface roughness.
    """
    folder = public / "ti_thin_wall_milling"
    archive_file = folder / "Preprocessed Sensor Data.zip"
    root = "Preprocessed Sensor Data"
    forces = ["Fx", "Fy", "Fz", "Mx", "My", "Mz", "Ax", "Ay", "Az"]
    force_names = [
        "force x",
        "force y",
        "force z",
        "moment x",
        "moment y",
        "moment z",
        "workpiece acceleration x",
        "workpiece acceleration y",
        "workpiece acceleration z",
    ]
    displacement_names = ["wall distance, milling pass", "wall distance, air pass"]
    with zipfile.ZipFile(archive_file) as archive:
        regions = pd.read_csv(archive.open(f"{root}/Cutting_Regions.csv"))
        for _, region in regions.iterrows():
            run = str(region["FileName"])
            start, end = float(region["Start_Time_s"]), float(region["End_Time_s"])
            force = pd.read_csv(archive.open(f"{root}/Force_Moment/{run}_F_M.csv"))
            acceleration = pd.read_csv(archive.open(f"{root}/Acceleration/{run}_A.csv"))
            rows = min(len(force), len(acceleration))
            frame = pd.concat([force.iloc[:rows], acceleration.iloc[:rows, 1:]], axis=1)
            inside = frame["Time"].between(start, end).to_numpy()
            values = _numeric(frame.loc[inside, forces]).to_numpy(dtype=np.float64)
            del force, acceleration, frame
            yield from spread_pieces(
                "ti_thin_wall_milling",
                f"{run}/forces",
                force_names,
                values,
                TI_FORCE_PIECES,
            )
            laser = pd.read_csv(archive.open(f"{root}/Displacement/{run}_LS.csv"))
            laser = laser[laser["Time"].between(start, end)]
            values = _numeric(laser[["Milling", "Reference"]]).to_numpy(
                dtype=np.float64
            )
            edges = [0]
            spans = _runs(~np.isfinite(values).all(axis=1))
            parts = np.concatenate([values[a:b] for a, b in spans])
            for a, b in spans:
                edges.append(edges[-1] + b - a)
            for first, last in _spread_over(edges, TI_DISPLACEMENT_PIECES):
                yield Stretch(
                    "ti_thin_wall_milling",
                    f"{run}/displacement@{first}",
                    displacement_names,
                    parts[first:last],
                    covariate_only=frozenset(("wall distance, air pass",)),
                )


def chatter_turning(public):
    """Boring bar on an engine lathe cutting aluminium, from stable cutting into chatter (Michigan State University and TU Chemnitz, 2019).

    Cutting tests at four stickout lengths of the boring bar (2 to 4.5 in)
    and several spindle speeds and depths of cut, 10 to 40 s each,
    recorded at 160 kHz: two single-axis accelerometers on the boring bar
    (x and y), a microphone, and a three-axis accelerometer on the tool
    post. Downloaded: the raw recordings (folders `timeSeries_*`, read out
    of the 7 GB archive by HTTP range requests). Two views per cut:
    `CHATTER_PIECES` pieces as recorded (13 ms each), and the whole cut with
    one row per `CHATTER_SLOW_VALUES` values (root mean square about the
    mean of each channel), where the onset of chatter shows. Left out: the
    laser tachometer (a pulse once a turn), the bar's x accelerometer in
    the cut where it came off (`xAccDetached`), and the publisher's tagged
    one-channel excerpts and chatter labels.
    """
    from scipy.io import loadmat

    channels = [
        "boring bar acceleration x",
        "boring bar acceleration y",
        "sound",
        "tool post acceleration x",
        "tool post acceleration y",
        "tool post acceleration z",
    ]
    columns = [0, 1, 2, 4, 5, 6]  # of `d`; column 3 is the tachometer
    slow = [f"{channel}, rms" for channel in channels]
    folder = public / "chatter_turning"
    for file in sorted(folder.glob("timeSeries_*/*.mat")):
        content = loadmat(file, variable_names=["d"])
        if "d" not in content or content["d"].shape[1] != 7:
            continue  # one file of the publisher's is empty
        values = np.asarray(content.pop("d")[:, columns], dtype=np.float64)
        keep = list(range(len(channels)))
        if "xAccDetached" in file.stem:
            keep = keep[1:]
        values = values[:, keep]
        names = [channels[i] for i in keep]
        label = f"{file.parent.name.removeprefix('timeSeries_')}/{file.stem}"
        yield from spread_pieces(
            "chatter_turning", label, names, values, CHATTER_PIECES
        )
        yield Stretch(
            "chatter_turning",
            f"{label}/slow",
            [slow[i] for i in keep],
            _window_rms(values, CHATTER_SLOW_VALUES),
        )
        del content, values


READERS = {
    "mstw_endmill": mstw_endmill,
    "inconel_drilling": inconel_drilling,
    "ti_thin_wall_milling": ti_thin_wall_milling,
    "chatter_turning": chatter_turning,
}
