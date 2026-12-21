"""Cyber-physical readers, group c: composite-material and joint fatigue (collection real_add_v5_cps; see real_cps_sources.py)."""

import re
import zipfile

import numpy as np
import pandas as pd
from real_data_tables import (
    MAX_ROWS,
    Stretch,
    _runs,
    _spread,
    pieces,
    spread_pieces,
)

# bondline_cls_fbg: three cracked-lap-shear joints, about 1,008,000 load cycles at 8 Hz each.
BONDLINE_FBG_PIECES = 60  # per joint, of the FBG strains at 80 Hz, spread over the test
BONDLINE_FBG_SECONDS = 60  # per row of the slow FBG view (the whole recording)
BONDLINE_CYCLE_PIECES = 25  # per joint, of the peaks of every cycle, spread
BONDLINE_CYCLES = 480  # load cycles per row of the slow view of the peaks
BONDLINE_SNAPSHOTS = 30  # per joint, of the 10 s snapshots at 150 Hz
BONDLINE_CYCLING = 50.0  # strain swing (microstrain) of a minute of cycling
BONDLINE_GAUGE = 0.78  # the strain factor C_s of the FBGs, from the publisher's readme
BONDLINE_FORCE = 1.5  # kN per volt of the force channel
BONDLINE_TRAVEL = 0.5  # mm per volt of the displacement channel

# eglass_crossply_fatigue: 21 dogbones run to failure, force and displacement at about 100 Hz.
EGLASS_PIECES = 12  # per test, as recorded, spread over its life
EGLASS_CYCLE_PIECES = 6  # per test, of the peaks of every cycle, spread over its life
EGLASS_BROKEN = 0.5  # share of the median force peak below which the specimen is broken

# coupon_fatigue_energy: 13 coupons (four lay-ups) run to failure, one peak and valley per cycle.
ENERGY_CYCLE_PIECES = 10  # per coupon, of the cycle peaks, spread over its life
ENERGY_SNAPSHOT_PIECES = 3  # per coupon, of the 100 Hz cycles recorded every 100 cycles

# cfrp_tube_multiaxial_thk: about 150 tubes, a cycle recorded now and then, and the last seconds.
TUBE_STOP_ROWS = 112  # fewest rows of a tube's final log to keep it
TUBE_PIECES = 1  # per tube, of its recorded cycles, spread over the life
TUBE_FATIGUE_STEP = 4  # the machine's step of the cyclic loading (1-3: ramp and hold)

# morpho_fan_blade_panel: one 3D-woven composite fan-blade panel, impact, then 4-point bending fatigue to failure.
MORPHO_PIECES = (
    2  # per load subblock, of the FBG strains and of the machine log (2 Hz), spread
)
MORPHO_SECONDS = 60  # per row of the slow views over the whole life
MORPHO_WAVE_FREQUENCIES = ("50kHz", "150kHz")  # bursts kept whole as waveforms
MORPHO_WAVE_STATES = 4  # states of the panel per frequency, spread over the life
MORPHO_CYCLING = (
    5.0,
    50.0,
)  # least swing in a minute of cycling: strain (FBG), load (N)


def _catman_start(archive, name):
    """The header line (column names) and the first data line of an HBM Catman text export."""
    with archive.open(name) as stream:
        lines = [next(stream, b"").decode("latin-1") for _ in range(80)]
    header = next(
        i for i, line in enumerate(lines) if line.startswith(("Zeit", "Cycle"))
    )
    # The first empty line after the names; a line of tabs only is a header line.
    blank = next(i for i in range(header, len(lines)) if not lines[i].strip("\r\n"))
    return lines[header].rstrip("\r\n").split("\t"), blank + 1


def _catman_columns(archive, name, wanted):
    """The columns of a Catman export whose names `wanted` picks, as floats."""
    names, start = _catman_start(archive, name)
    chosen = [i for i, column in enumerate(names) if wanted(column)]
    with archive.open(name) as stream:
        frame = pd.read_csv(
            stream,
            sep="\t",
            skiprows=start,
            header=None,
            usecols=chosen,
            decimal=",",
            encoding="latin-1",
            dtype=np.float64,
            on_bad_lines="skip",
        )
    return [names[i] for i in chosen], frame.to_numpy(dtype=np.float64)


def _rig_channel(column):
    return ("_Kraft" in column or "_Weg" in column) and "hler" not in column


def bondline_cls_fbg(public):
    """Bonded composite cracked-lap-shear joints in tension-tension fatigue with three FBG strain sensors in the bondline (TU Braunschweig, 2021).

    Three specimens with a multifunctional disbond arrest feature (Zenodo
    16794593 at ultimate load, 16780390 and 16793215 at limit load), each
    1,008,000 load cycles at 8 Hz (R = 0.1) while the disbond grew. Read are
    `fbg_data.zip` (the Miopas interrogator's continuous log of three Bragg
    wavelengths at 80 Hz) and `test_rig_and_smart_inlay_data.zip` (HBM
    Catman exports: the minimum and maximum of force and displacement of
    every load cycle, and a 10 s snapshot of both at 150 Hz every minute);
    the camera archives were not fetched. A wavelength becomes strain in
    microstrain, (λ - λ0) / λ / `BONDLINE_GAUGE`, with λ0 the mean of the
    first minute (before the load); the log is cut to the minutes from the
    first to the last in which a sensor's strain swings by more than
    `BONDLINE_CYCLING` (the interrogator ran on for hours after the test).
    Force and displacement are converted from
    volts (`BONDLINE_FORCE`, `BONDLINE_TRAVEL`); the force follows the test
    machine's set load and is a covariate only. Per joint, five views:
    `BONDLINE_FBG_PIECES` pieces of the strains as recorded, spread over the
    test; the whole recording with one row per `BONDLINE_FBG_SECONDS` s (the
    strain swing of each sensor as its standard deviation, and its mean);
    `BONDLINE_CYCLE_PIECES` pieces of the cycle peaks (one row per cycle);
    the whole test with one row per `BONDLINE_CYCLES` cycles (means of the
    peaks); and `BONDLINE_SNAPSHOTS` snapshots, spread over the test. The
    channels of a smart inlay and a strap gauge that were not connected, and
    the controller's counters, are left out.
    """
    folder = public / "bondline_cls_fbg"
    for record in sorted(p for p in folder.iterdir() if p.is_dir()):
        fbg_file, rig_file = (
            record / "fbg_data.zip",
            record / "test_rig_and_smart_inlay_data.zip",
        )
        if not (fbg_file.is_file() and rig_file.is_file()):
            continue
        with zipfile.ZipFile(fbg_file) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".txt"))
            specimen = name.rsplit("/", 1)[-1].removesuffix(".txt")
            parts = []
            with archive.open(name) as stream:
                for part in pd.read_csv(
                    stream,
                    sep="\t",
                    skiprows=3,
                    header=None,
                    usecols=[0, 1, 2],
                    decimal=",",
                    dtype=np.float64,
                    chunksize=2_000_000,
                    on_bad_lines="skip",
                ):
                    parts.append(part.to_numpy(dtype=np.float32))
        wave = np.concatenate(parts)
        del parts
        wave[~(wave > 1000.0)] = np.nan  # a lost reading is written as 0
        first = np.nanmean(wave[: 80 * 60].astype(np.float64), axis=0)
        strain = ((wave - first) / wave / BONDLINE_GAUGE * 1e6).astype(np.float64)
        del wave
        sensors = ["FBG 1 strain", "FBG 2 strain", "FBG 3 strain"]
        rows = 80 * BONDLINE_FBG_SECONDS
        count = len(strain) // rows
        blocks = strain[: count * rows].reshape(count, rows, 3)
        with np.errstate(all="ignore"):
            slow = np.column_stack(
                [np.nanstd(blocks, axis=1), np.nanmean(blocks, axis=1)]
            )
        del blocks
        # The interrogator ran on for hours after the last cycle: keep the
        # minutes from the first to the last in which the joint was cycled.
        cycled = np.flatnonzero(np.nanmax(slow[:, :3], axis=1) > BONDLINE_CYCLING)
        first_minute, last_minute = cycled[0], cycled[-1] + 1
        slow = slow[first_minute:last_minute]
        strain = strain[first_minute * rows : last_minute * rows]
        lost = np.isnan(strain).any(axis=1)
        whole = [
            (start + a, start + b)
            for start, stop in _runs(lost)
            for a, b in pieces(stop - start)
        ]
        for start, stop in _spread(whole, BONDLINE_FBG_PIECES):
            yield Stretch(
                "bondline_cls_fbg",
                f"{specimen}/fbg@{start}",
                sensors,
                strain[start:stop],
            )
        del strain
        yield Stretch(
            "bondline_cls_fbg",
            f"{specimen}/fbg_by_minute",
            [f"{s} swing" for s in sensors] + [f"{s} mean" for s in sensors],
            slow,
        )
        with zipfile.ZipFile(rig_file) as archive:
            names = sorted(n for n in archive.namelist() if n.endswith(".txt"))
            peaks = next(n for n in names if n.endswith("_peaks.txt"))
            columns, values = _catman_columns(archive, peaks, _rig_channel)
            # Columns: force min, force max, displacement min, displacement max.
            scale = np.asarray(
                [BONDLINE_FORCE if "Kraft" in c else BONDLINE_TRAVEL for c in columns]
            )
            values = values * scale
            values[np.abs(values) > 1e5] = np.nan  # the counters' "no value"
            channels = [
                ("force" if "Kraft" in c else "displacement")
                + (", valley" if c.endswith("_Min") else ", peak")
                for c in columns
            ]
            options = {"covariate_only": frozenset(("force, valley", "force, peak"))}
            yield from spread_pieces(
                "bondline_cls_fbg",
                f"{specimen}/cycles",
                channels,
                values,
                BONDLINE_CYCLE_PIECES,
                **options,
            )
            count = len(values) // BONDLINE_CYCLES
            with np.errstate(all="ignore"):
                slow = np.nanmean(
                    values[: count * BONDLINE_CYCLES].reshape(
                        count, BONDLINE_CYCLES, -1
                    ),
                    axis=1,
                )
            yield Stretch(
                "bondline_cls_fbg",
                f"{specimen}/by_{BONDLINE_CYCLES}_cycles",
                channels,
                slow,
                **options,
            )
            snapshots = sorted(
                (n for n in names if "_complete" in n),
                key=lambda n: int(n.rsplit("_complete", 1)[1].removesuffix(".txt")),
            )
            for name in _spread(snapshots, BONDLINE_SNAPSHOTS):
                columns, values = _catman_columns(archive, name, _rig_channel)
                scale = np.asarray(
                    [
                        BONDLINE_FORCE if "Kraft" in c else BONDLINE_TRAVEL
                        for c in columns
                    ]
                )
                cycles = name.rsplit("_complete", 1)[1].removesuffix(".txt")
                yield Stretch(
                    "bondline_cls_fbg",
                    f"{specimen}/snapshot_{cycles}",
                    ["force" if "Kraft" in c else "displacement" for c in columns],
                    values * scale,
                    covariate_only=frozenset(("force",)),
                )


def _mts_parts(stream, columns, rows=2_000_000):
    """The table of an MTS 793 text export with decimal commas (five header lines), a part at a time."""
    yield from pd.read_csv(
        stream,
        sep="\t",
        skiprows=5,
        header=None,
        usecols=columns,
        decimal=",",
        encoding="latin-1",
        chunksize=rows,
        on_bad_lines="skip",
    )


def _cycle_peaks(values, cycle):
    """The cycle numbers (in the order logged) and, per cycle, the valley and peak of each column of `values`.

    Columns of the result: valley and peak of the first column, then of the second, and so on.
    """
    starts = np.r_[0, np.flatnonzero(np.diff(cycle)) + 1]
    low = np.minimum.reduceat(values, starts, axis=0)
    high = np.maximum.reduceat(values, starts, axis=0)
    return cycle[starts], np.stack([low, high], axis=2).reshape(len(starts), -1)


def eglass_crossply_fatigue(public):
    """Cross-ply 0/90 E-glass/epoxy dogbones in tension-tension fatigue until they broke (TU Delft, master thesis of L. Krieg, 2025).

    4TU.ResearchData doi:10.4121/8b067ae3-3c68-4fa5-bb2e-2a339927dd3a, the
    whole archive (read in place); only the 21 raw fatigue logs of the MTS
    test machine are read (force and displacement at about 100 Hz, from the
    first load to fracture; maximum stress 310 to 660 MPa, R = 0.1 for tests
    1-13 and 0.3 for 14-21). The rows after the last load cycle (the broken
    specimen) are cut away. The tests are load-controlled: force is a
    covariate only, displacement the outcome. Two views per test:
    `EGLASS_PIECES` pieces as recorded, spread over its life, and the peak
    and valley of force and displacement of every load cycle (from the
    machine's half-cycle counter), `EGLASS_CYCLE_PIECES` pieces spread over
    the life plus the whole life in one piece of at most `MAX_ROWS` rows
    (means over blocks of cycles). The processed per-cycle workbooks, the
    monotonic tensile tests (four short ramps) and the DMA sweeps are not
    read.
    """
    folder = public / "eglass_crossply_fatigue"
    archive_file = next(folder.glob("*.zip"))
    with zipfile.ZipFile(archive_file) as archive:
        names = sorted(
            (
                n
                for n in archive.namelist()
                if "/RAW Cycle Data/" in n and n.endswith(".dat")
            ),
            key=lambda n: int(re.search(r"_S(\d+)_", n).group(1)),
        )
        for name in names:
            test = name.rsplit("/", 1)[-1].removeprefix("MTS_").removesuffix(".dat")
            parts = []
            with archive.open(name) as stream:
                for part in _mts_parts(stream, [0, 1, 2]):
                    parts.append(part.to_numpy(dtype=np.float32))
            log = np.concatenate(parts)
            del parts
            log = log[np.isfinite(log).all(axis=1)]
            cycle = (log[:, 2] // 2).astype(np.int64)  # the counter counts half cycles
            numbers, peaks = _cycle_peaks(log[:, :2], cycle)
            # The machine ran on after the fracture (no force, the actuator
            # drifting): the test ends at the last reading above
            # `EGLASS_BROKEN` of the median force peak, and so do the cycles.
            loaded = log[:, 0] > EGLASS_BROKEN * np.median(peaks[:, 1])
            end = np.flatnonzero(loaded)[-1] + 1
            log, cycle = log[:end], cycle[:end]
            numbers, peaks = _cycle_peaks(log[:, :2], cycle)
            # The first load ramp is no cycle, and the last one was cut short.
            peaks = peaks[numbers > 0][:-1]
            options = {"covariate_only": frozenset(("force",))}
            yield from spread_pieces(
                "eglass_crossply_fatigue",
                f"{test}/recorded",
                ["force", "displacement"],
                log[:, :2].astype(np.float64),
                EGLASS_PIECES,
                **options,
            )
            del log
            peaks = peaks.astype(np.float64)
            channels = [
                "force, valley",
                "force, peak",
                "displacement, valley",
                "displacement, peak",
            ]
            options = {"covariate_only": frozenset(("force, valley", "force, peak"))}
            yield from spread_pieces(
                "eglass_crossply_fatigue",
                f"{test}/cycles",
                channels,
                peaks,
                EGLASS_CYCLE_PIECES,
                **options,
            )
            yield from _whole_life(
                "eglass_crossply_fatigue", f"{test}/cycles", channels, peaks, **options
            )


def _mts_blocks(file):
    """The blocks of an MTS 793 text export with decimal commas: (column names, [rows x columns per block]).

    The test was sometimes restarted, and the export then holds a block per
    start, each after its own header lines.
    """
    frame = pd.read_csv(
        file,
        sep="	",
        skiprows=[0, 1, 2, 4],
        header=0,
        dtype=str,
        encoding="latin-1",
        on_bad_lines="skip",
    )
    frame = frame.loc[:, [c for c in frame.columns if not str(c).startswith("Unnamed")]]
    values = frame.apply(
        lambda column: pd.to_numeric(
            column.str.replace(",", ".", regex=False), errors="coerce"
        )
    ).to_numpy(dtype=np.float64)
    header = np.isnan(values).any(axis=1)  # the header lines of a later block
    return list(frame.columns), [values[start:stop] for start, stop in _runs(header)]


def _whole_life(source, name, channels, values, **options):
    """The whole of `values` in one stretch of at most MAX_ROWS rows (means over blocks of rows)."""
    block = -(-len(values) // MAX_ROWS)
    if block <= 1:
        return
    count = len(values) // block
    yield Stretch(
        source,
        f"{name}_by_{block}",
        channels,
        values[: count * block].reshape(count, block, -1).mean(axis=1),
        **options,
    )


def coupon_fatigue_energy(public):
    """Carbon-epoxy coupons of four lay-ups in tension-tension fatigue until failure, for energy dissipation (TU Delft, master thesis of S. Stikkelorum, 2019).

    4TU.ResearchData doi:10.4121/uuid:2b9a6683-fc9f-46c7-91d1-b03a30571402.
    Of the 4.7 GB archive only the test machine's files of the 13 coupons
    were fetched (single members, by range requests): the peak and valley of
    every load cycle ("peakvalley.dat") and one cycle at 100 Hz every 100
    cycles ("cyclic.dat"), displacement and force (MTS, R = 0.1, maximum
    load 16 to 64 kN; lay-ups [0]24, [(0/90)6]s, [(45/-45)6]s and
    [(0/90/45/-45)3]s). The tests are load-controlled: force is a covariate
    only. A peak and the valley after it become one row; two views of those
    rows, `ENERGY_CYCLE_PIECES` pieces spread over the life and the whole
    life in one piece of at most `MAX_ROWS` rows (means over blocks of
    cycles); and `ENERGY_SNAPSHOT_PIECES` pieces of the recorded cycles,
    joined in the order recorded. Left out: the acoustic emission (hit
    databases with features per hit, not time series; the waveform
    databases are empty), the DIC images and the processed workbooks.
    """
    source = "coupon_fatigue_energy"
    for coupon in sorted(
        p for p in (public / source / "Testdata").iterdir() if p.is_dir()
    ):
        bench = next(
            (
                p
                for p in coupon.iterdir()
                if p.name.lower().replace(" ", "") == "testbench"
            ),
            None,
        )
        if bench is None or not (bench / "peakvalley.dat").is_file():
            continue
        columns, blocks = _mts_blocks(bench / "peakvalley.dat")
        force = next(i for i, c in enumerate(columns) if "Force" in c)
        travel = next(i for i, c in enumerate(columns) if "Displacement" in c)
        pairs = []
        for block in blocks:
            # A peak (force above the middle of the load range) and the
            # valley logged after it make a cycle; the counter's half cycles
            # do not always fall on the peaks.
            load = block[:, force]
            middle = (np.percentile(load, 5) + np.percentile(load, 95)) / 2
            high = load > middle
            first = np.flatnonzero(high[:-1] & ~high[1:])
            pairs.append(
                np.column_stack(
                    [
                        block[first, travel],
                        block[first + 1, travel],
                        block[first, force],
                        block[first + 1, force],
                    ]
                )
            )
        if not pairs:
            continue
        pairs = np.concatenate(pairs)
        channels = [
            "displacement, peak",
            "displacement, valley",
            "force, peak",
            "force, valley",
        ]
        options = {"covariate_only": frozenset(("force, peak", "force, valley"))}
        yield from spread_pieces(
            source,
            f"{coupon.name}/cycles",
            channels,
            pairs,
            ENERGY_CYCLE_PIECES,
            **options,
        )
        yield from _whole_life(
            source, f"{coupon.name}/cycles", channels, pairs, **options
        )
        if (bench / "cyclic.dat").is_file():
            columns, blocks = _mts_blocks(bench / "cyclic.dat")
            force = next(i for i, c in enumerate(columns) if "Force" in c)
            travel = next(i for i, c in enumerate(columns) if "Displacement" in c)
            yield from spread_pieces(
                source,
                f"{coupon.name}/recorded_cycles",
                ["displacement", "force"],
                np.concatenate(blocks)[:, [travel, force]],
                ENERGY_SNAPSHOT_PIECES,
                covariate_only=frozenset(("force",)),
            )


def cfrp_tube_multiaxial_thk(public):
    """Filament-wound CFRP tubes in axial, torsional and proportional axial-torsional fatigue until failure (TH Köln and TU Clausthal, 2022).

    Mendeley Data jpk2t755vg ("Part 1: proportional multiaxial loads"),
    the whole record: per tube a "steps.tracking" log and a "Stop" log of
    the test machine (axial position, force, rotation, torque), 12 test
    series of lay-ups [±89]s, [±70]s and [90|±70]s at stress ratios -1, 0.1
    and 0.5. The workbooks were converted once to parquet (folder
    `converted`). Of the tracking log only the fatigue step
    (`TUBE_FATIGUE_STEP`) is read: single load cycles recorded from time to
    time over the life (about 40 rows each, at 1 to 11 ms), joined in the
    order recorded, `TUBE_PIECES` pieces spread over it; the static ramp and
    hold before it are left out. The "Stop" log is the last seconds before
    the machine stopped (mostly the failure), as recorded; one shorter than
    `TUBE_STOP_ROWS` rows is left out. The tests are load-controlled: force
    and torque are covariates only, the axial position and rotation they
    cause are the outcomes (only the loaded one in the pure tension and
    pure torsion series). The time, step and cycle counters are not read.
    """
    source = "cfrp_tube_multiaxial_thk"
    columns = {
        "Axial position (mm)": "axial position",
        "Force (kN)": "axial force",
        "Rotation (deg)": "rotation",
        "Torque (Nm)": "torque",
    }
    for series in sorted((public / source / "converted").iterdir()):
        # A series ending in X90 is pure torsion, one ending in X0 pure
        # tension: the axis without load only shows the machine's noise.
        outcomes = (
            ("rotation",)
            if series.name.endswith("X90")
            else ("axial position",)
            if series.name.endswith("X0")
            else None
        )
        options = {
            "covariate_only": frozenset(("axial force", "torque")),
            "outcomes": outcomes,
        }
        for file in sorted(series.glob("*.steps.tracking.parquet")):
            tube = file.name.removesuffix(".steps.tracking.parquet")
            log = pd.read_parquet(file)
            fatigue = log[log["Step"] >= TUBE_FATIGUE_STEP]
            yield from spread_pieces(
                source,
                f"{series.name}/{tube}/cycles",
                list(columns.values()),
                fatigue[list(columns)].to_numpy(dtype=np.float64),
                TUBE_PIECES,
                **options,
            )
            stop = series / f"{tube}.Stop.parquet"
            if stop.is_file():
                last = pd.read_parquet(stop)[list(columns)].dropna()
                if len(last) >= TUBE_STOP_ROWS:
                    yield Stretch(
                        source,
                        f"{series.name}/{tube}/stop",
                        list(columns.values()),
                        last.to_numpy(dtype=np.float64),
                        **options,
                    )


def _morpho_order(name):
    """Life order of a MORPHO measurement: baselines first, then the load subblocks (load, cycles)."""
    match = re.fullmatch(r"(\d+)kN_(\d+)", name)
    if match:
        return (1, int(match.group(1)), int(match.group(2)))
    return (0, 0, 0)


def _minute_swings(values, rows):
    """The standard deviation of each column over consecutive blocks of `rows` rows."""
    count = len(values) // rows
    return values[: count * rows].reshape(count, rows, -1).std(axis=1)


def _cycled_pieces(source, name, channels, values, rows, least, most, **options):
    """Pieces of the minutes in which a channel swings by more than `least`, spread; and those minutes' swings.

    The logs ran on through the pauses between the load subblocks; a
    minute without cycling ends a stretch.
    """
    swings = _minute_swings(values, rows)
    cycled = swings.max(axis=1) > least
    idle = np.repeat(~cycled, rows)
    whole = [
        (start + a, start + b)
        for start, stop in _runs(idle)
        for a, b in pieces(stop - start)
    ]
    for start, stop in _spread(whole, most):
        yield Stretch(
            source, f"{name}@{start}", channels, values[start:stop], **options
        )
    return swings[cycled]


def morpho_fan_blade_panel(public):
    """A curved 3D-woven carbon composite panel of a LEAP fan blade, impacted and then fatigued in 4-point bending until it failed (H2020 MORPHO: ENSAM, TU Delft and others, 2025).

    Zenodo record 14627730, the single HDF5 file (read in parts). After a
    55 J impact the panel was cycled (load-hold-unload, displacement
    controlled) in subblocks of 100 or 200 cycles at 4 to 24 kN until it
    failed; 21 subblocks. Read are: the 16 FBG strain sensors on two optical
    fibres (2 Hz, zeroed before every subblock) and the test machine's load
    and displacement (2 Hz), each `MORPHO_PIECES` pieces per subblock,
    spread over it, and the whole life with one row per `MORPHO_SECONDS` s
    (the swing, standard deviation, of each channel). Only minutes of
    cycling are kept (a swing above `MORPHO_CYCLING`): the FBG log of some
    subblocks ran on for hours after the last cycle. And the guided waves:
    5-cycle bursts from ceramic PZT 1 recorded by the other 28 transducers
    (3 ceramic, 25 screen-printed; 1 MHz, 5,001 values), a whole recording
    at each of `MORPHO_WAVE_STATES` states spread over the life for each of
    `MORPHO_WAVE_FREQUENCIES`, and per burst frequency the whole life with
    one row per recording (the root mean square of each transducer; the
    healthy and impacted baselines in the clamped state, then every
    subblock, ten repeats each). The machine's displacement and the burst
    sent are covariates only. The FBG and machine clocks are not
    synchronised, so they are separate stretches. Left out: the other three
    actuators and the unclamped baselines (the same kind of recording), the
    impact recording (one event), the impedance sweeps (spectra, not time
    series) and the photographs. Transducer 4 broke in the impact; its
    replacement 30 is recorded in its place.
    """
    import h5py

    source = "morpho_fan_blade_panel"
    file = public / source / "MORPHO_FOD7.h5"
    with h5py.File(file, "r") as data:
        blocks = sorted(data["2_FBG"], key=_morpho_order)
        sensors = [f"FBG {n}" for n in range(1, 17)]
        rows = 2 * MORPHO_SECONDS  # 2 Hz
        fbg_slow, mts_slow = [], []
        for block in blocks:
            group = data["2_FBG"][block]
            strain = np.column_stack(
                [
                    np.asarray(group[f"FBG_{n}"]["FBG_data"], dtype=np.float64).ravel()
                    for n in range(1, 17)
                ]
            )
            swings = yield from _cycled_pieces(
                source,
                f"{block}/fbg",
                sensors,
                strain,
                rows,
                MORPHO_CYCLING[0],
                MORPHO_PIECES,
            )
            fbg_slow.append(swings)
            group = data["4_MTS"][block]
            machine = np.column_stack(
                [
                    np.asarray(group["load"], dtype=np.float64).ravel(),
                    np.asarray(group["displacement"], dtype=np.float64).ravel(),
                ]
            )
            swings = yield from _cycled_pieces(
                source,
                f"{block}/machine",
                ["load", "displacement"],
                machine,
                rows,
                MORPHO_CYCLING[1],
                MORPHO_PIECES,
                covariate_only=frozenset(("displacement",)),
            )
            mts_slow.append(swings)
        yield Stretch(
            source,
            "fbg_by_minute",
            [f"{s} swing" for s in sensors],
            np.concatenate(fbg_slow),
        )
        yield Stretch(
            source,
            "machine_by_minute",
            ["load swing", "displacement swing"],
            np.concatenate(mts_slow),
            covariate_only=frozenset(("displacement swing",)),
        )
        active = data["5_Active"]
        states = ["Healthy_Clamped", "AfterImpact_Clamped"] + sorted(
            (s for s in active if re.fullmatch(r"\d+kN_\d+", s)), key=_morpho_order
        )
        receivers = [f"PZT {n}" for n in range(2, 30)]
        for frequency in sorted(
            active[states[0]], key=lambda f: int(f.removesuffix("kHz"))
        ):
            chosen = (
                set(_spread(states, MORPHO_WAVE_STATES))
                if frequency in MORPHO_WAVE_FREQUENCIES
                else set()
            )
            trend = []
            for state in states:
                group = active[state][frequency]["Actionneur1"]
                for repeat in range(1, 11):
                    name = f"measured_data_rep_{repeat}.mat"
                    if name not in group:
                        continue
                    wave = np.asarray(
                        group[name], dtype=np.float64
                    )  # time, burst, 28 receivers
                    received = wave[2:].T
                    centred = received - received.mean(axis=0)
                    trend.append(np.sqrt((centred**2).mean(axis=0)))
                    if state in chosen and repeat == 1:
                        yield Stretch(
                            source,
                            f"{state}/{frequency}/wave",
                            ["burst", *receivers],
                            wave[1:].T,
                            covariate_only=frozenset(("burst",)),
                        )
            yield Stretch(
                source,
                f"{frequency}/by_recording",
                [f"{r} rms" for r in receivers],
                np.asarray(trend),
            )


READERS = {
    "bondline_cls_fbg": bondline_cls_fbg,
    "eglass_crossply_fatigue": eglass_crossply_fatigue,
    "coupon_fatigue_energy": coupon_fatigue_energy,
    "cfrp_tube_multiaxial_thk": cfrp_tube_multiaxial_thk,
    "morpho_fan_blade_panel": morpho_fan_blade_panel,
}
