"""Cyber-physical readers, group a (collection real_add_v5_cps; see real_cps_sources.py)."""

import hashlib
import io
import re

import numpy as np
import pandas as pd
from real_data_tables import (
    MAX_ROWS,
    MIN_ROWS,
    Stretch,
    _held_grid,
    _numeric,
    _spread,
    _spread_over,
    pieces,
)

# metsupercap_*: the cyclers log every 10 ms (more often around a step).
METSUPERCAP_FAST_SECONDS = 0.01  # per row of the fast view (as recorded)
METSUPERCAP_HOLD = 1.0  # longest silence held on the fast grid; longer is a pause
METSUPERCAP_FAST_PIECES = 3  # per test, among the pieces in which the current steps
METSUPERCAP_SLOW_ROWS = 2000  # the whole test on a grid of about this many rows
METSUPERCAP_SLOW_LEAST = 4.0  # a test under this many fast pieces: no slow view
# metsupercap_temperature: CMI logs (two multimeters, about two readings a second each).
CMI_SECONDS = 1.0  # per row of the CMI view as recorded
CMI_HOLD = 5.0  # longest silence held on that grid
CMI_PIECES = 4  # per CMI log, spread over it
# RISE: 1,000 hours of float ageing, logged on a change of 0.1 V or every 2 minutes.
RISE_SECONDS = 60  # per row of the minute view
RISE_HOLD = 600  # longest silence held on that grid; longer is a pause
RISE_PIECES = 6  # per cell, spread over the 1,000 hours
RISE_SLOW_SECONDS = 1800  # per row of the whole-life view
RISE_SLOW_HOLD = 6 * 3600  # longest silence held on that grid
RISE_SLOW_PIECES = 2  # per cell, on the slow grid


def _metsupercap_log(file):
    """(seconds, [voltage V, current A]) of a MetSuperCap cycler export, or None."""
    with file.open(encoding="utf-8-sig", errors="replace") as stream:
        header = stream.readline().rstrip("\r\n").split("\t")
    names = [re.sub(r"\s+", "", h).lower() for h in header]
    clock = next((i for i, n in enumerate(names) if n.startswith("time")), None)
    volts = next(
        (
            i
            for i, n in enumerate(names)
            if re.fullmatch(r"(ut|ecell|ewe|voltage)_?/?v", n)
        ),
        None,
    )
    amps = next(
        (
            i
            for i, n in enumerate(names)
            if re.fullmatch(r"(<i>|i|current)_?/?(ma|a)", n)
        ),
        None,
    )
    if None in (clock, volts, amps):
        return None
    frame = _numeric(
        pd.read_csv(
            file,
            sep="\t",
            encoding="utf-8-sig",
            usecols=[clock, volts, amps],
            dtype=str,
        )
    )
    frame = frame.dropna(subset=[frame.columns[0]])
    seconds = frame.iloc[:, 0].to_numpy(dtype=np.float64)
    values = np.column_stack(
        [
            frame.iloc[:, 1].to_numpy(dtype=np.float64),
            frame.iloc[:, 2].to_numpy(dtype=np.float64)
            / (1000.0 if names[amps].endswith("ma") else 1.0),
        ]
    )
    order = np.argsort(seconds, kind="stable")
    return seconds[order] - seconds[order[0]], values[order]


def _metsupercap_test(source, label, seconds, values, imposed="current"):
    """The stretches of one test: pieces in which the current steps, as recorded, and the whole test slowly.

    `imposed` is the channel the instrument sets (a covariate only). The
    fast view is on a grid of `METSUPERCAP_FAST_SECONDS` s, or of the log's
    median interval where it is slower.
    """
    channels = ["voltage", "current"]
    options = {"covariate_only": frozenset((imposed,))}
    # A slower log (voltammetry) keeps its own pace: never repeat a reading.
    pace = max(METSUPERCAP_FAST_SECONDS, float(np.median(np.diff(seconds))))
    fast, edges = _held_grid(seconds, values, pace, max(METSUPERCAP_HOLD, 3 * pace))
    whole = [
        (start + a, start + b)
        for start, stop in zip(edges[:-1], edges[1:])
        for a, b in pieces(stop - start)
    ]
    current = fast[:, 1]
    scale = np.nanmax(np.abs(current)) if np.isfinite(current).any() else 0.0
    stepping = [
        (a, b) for a, b in whole if scale > 0 and np.ptp(current[a:b]) > 0.1 * scale
    ]
    for start, stop in _spread(stepping, METSUPERCAP_FAST_PIECES):
        yield Stretch(
            source, f"{label}/fast@{start}", channels, fast[start:stop], **options
        )
    duration = seconds[-1]
    if duration > METSUPERCAP_SLOW_LEAST * MAX_ROWS * pace:
        step = duration / METSUPERCAP_SLOW_ROWS
        slow, slow_edges = _held_grid(
            seconds, values, step, max(METSUPERCAP_HOLD, 3 * step)
        )
        for start, stop in zip(slow_edges[:-1], slow_edges[1:]):
            if stop - start >= MIN_ROWS:
                yield Stretch(
                    source,
                    f"{label}/slow@{start}",
                    channels,
                    slow[start:stop],
                    **options,
                )


# The DC tests read (CMI and RISE records are read by their own functions).
METSUPERCAP_TESTS = re.compile(r"_(ESRCDM|ESRCSDM|CAPCCCVDM|CAPCCCV|CAPCV)_")


def _metsupercap_records(folder, source):
    for record in sorted(p for p in folder.iterdir() if p.is_dir()):
        partner = record.name.split("_")[1].upper() if "_" in record.name else ""
        if partner == "CMI":
            yield from _cmi_log(record, source)
            continue
        if partner == "RISE":
            yield from _rise_float_log(record, source)
            continue
        for file in sorted(record.glob("*.txt")):
            if file.stem.endswith("_aux") or not METSUPERCAP_TESTS.search(file.name):
                continue
            log = _metsupercap_log(file)
            if log is None or len(log[0]) < MIN_ROWS:
                continue
            test = METSUPERCAP_TESTS.search(file.name).group(1)
            number = file.stem.rsplit("_", 1)[-1]
            yield from _metsupercap_test(
                source,
                f"{record.name.split('_', 1)[1]}/{test}_{number}",
                *log,
                # A voltammetry sweep sets the voltage; the current answers.
                imposed="voltage" if test == "CAPCV" else "current",
            )


def _cmi_log(record, source):
    """The stretches of a CMI record: one log of the cell voltage and the shunt voltage, read once."""
    seen = set()
    for file in sorted(record.glob("*.txt")):
        if "DC_Methods" in file.name or "Temperature" in file.name:
            continue
        content = file.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest in seen:
            continue  # the record repeats the same log under each test's name
        seen.add(digest)
        frame = _numeric(
            pd.read_csv(io.BytesIO(content), sep="\t", skiprows=2, header=None)
        )
        if frame.shape[1] < 4:
            continue
        cell = frame.iloc[:, :2].dropna().to_numpy(dtype=np.float64)
        shunt = frame.iloc[:, 2:4].dropna().to_numpy(dtype=np.float64)
        seconds = np.r_[cell[:, 0], shunt[:, 0]]
        values = np.full((len(seconds), 2), np.nan)
        values[: len(cell), 0] = cell[:, 1]
        values[len(cell) :, 1] = shunt[:, 1]
        order = np.argsort(seconds, kind="stable")
        seconds, values = seconds[order] - seconds[order[0]], values[order]
        channels = ["voltage", "shunt voltage"]
        options = {"covariate_only": frozenset(("shunt voltage",))}
        label = f"{record.name.split('_', 1)[1]}/{file.stem.rsplit('_', 1)[-1]}"
        grid, edges = _held_grid(seconds, values, CMI_SECONDS, CMI_HOLD)
        for start, stop in _spread_over(edges, CMI_PIECES):
            yield Stretch(
                source,
                f"{label}/seconds@{start}",
                channels,
                grid[start:stop],
                **options,
            )
        step = max(CMI_SECONDS, seconds[-1] / METSUPERCAP_SLOW_ROWS)
        slow, slow_edges = _held_grid(seconds, values, step, max(CMI_HOLD, 3 * step))
        for start, stop in zip(slow_edges[:-1], slow_edges[1:]):
            if stop - start >= MIN_ROWS:
                yield Stretch(
                    source,
                    f"{label}/slow@{start}",
                    channels,
                    slow[start:stop],
                    **options,
                )


def _rise_float_log(record, source):
    """The stretches of a RISE record: its cycling (CD) and float (FLOAT) logs merged into the whole 1,000 hours."""
    parts = []
    for file in sorted(record.glob("*_GCPL_*.txt")):
        if file.stem.endswith("_aux"):
            continue
        aux = file.with_name(f"{file.stem}_aux.txt")
        offset = 0.0
        if aux.is_file():
            found = re.search(
                r"original_time_offset_s\s*=\s*([-+0-9.eE]+)",
                aux.read_text(encoding="utf-8", errors="replace"),
            )
            offset = float(found.group(1)) if found else 0.0
        log = _metsupercap_log(file)
        if log is not None:
            parts.append((log[0] + offset, log[1]))
    if not parts:
        return
    seconds = np.concatenate([p[0] for p in parts])
    values = np.concatenate([p[1] for p in parts])
    order = np.argsort(seconds, kind="stable")
    seconds, values = seconds[order] - seconds[order[0]], values[order]
    channels = ["voltage", "current"]
    options = {"covariate_only": frozenset(("current",))}
    label = record.name.split("_", 1)[1]
    grid, edges = _held_grid(seconds, values, RISE_SECONDS, RISE_HOLD)
    for start, stop in _spread_over(edges, RISE_PIECES):
        yield Stretch(
            source, f"{label}/minutes@{start}", channels, grid[start:stop], **options
        )
    slow, slow_edges = _held_grid(seconds, values, RISE_SLOW_SECONDS, RISE_SLOW_HOLD)
    for start, stop in _spread_over(slow_edges, RISE_SLOW_PIECES):
        yield Stretch(
            source, f"{label}/half_hours@{start}", channels, slow[start:stop], **options
        )


def metsupercap_ageing(public):
    """Supercapacitors cycled at +65 °C with check-ups along the way: the state-of-health database (EURAMET 23IND04 MetSuperCap, INRIM, 2026).

    Zenodo community "Metrology for static and dynamic characterization of
    supercapacitors": the 52 check-up records of four Brand1 cells (Biologic
    BCS-810/815 cyclers, welded fixture, 65 ± 1 °C): a 1 F EDLC after 0.2k
    to 43.4k cycles (14 check-ups), a 10 F EDLC after 0k to 8.8k (14), a
    25 F EDLC after 0k to 18.2k (9) and a 400 F hybrid after 0.1k to 8.2k
    (15). A check-up holds three DC tests, each a log of voltage and current
    (mA, turned into A) every 10 ms: ESRCDM (a constant-current charge and
    discharge, seconds to a minute), ESRCSDM (a charge, then 90 minutes of
    open-circuit self-discharge) and CAPCCCVDM (a charge, a 30-minute hold,
    a discharge). Each test is put on a grid of `METSUPERCAP_FAST_SECONDS`
    s (means; a silence of at most `METSUPERCAP_HOLD` s holds the reading
    before, a longer one ends a stretch) and gives two views: at most
    `METSUPERCAP_FAST_PIECES` pieces as recorded, spread over those in
    which the current steps (the long rests, flat at this rate, are left
    out), and, for a test longer than `METSUPERCAP_SLOW_LEAST` such pieces,
    the whole test on a grid of about `METSUPERCAP_SLOW_ROWS` rows, in
    which the charge, the slow relaxation and the discharge show. The
    impedance spectra (EIS) are not time series and are not read. The
    current is set by the test and is a covariate only.
    """
    yield from _metsupercap_records(public / "metsupercap_ageing", "metsupercap_ageing")


def metsupercap_temperature(public):
    """Supercapacitors of four makers characterised from -40 to +70 °C, and 1,000 hours of float ageing (EURAMET 23IND04 MetSuperCap: INRIM, University of Twente, CMI, RISE, 2026).

    Zenodo community "Metrology for static and dynamic characterization of
    supercapacitors", 40 records chosen to spread over labs, makers, sizes
    and temperatures: INRIM's 400 F EDLC (Brand1) at -40 and +65 °C and its
    90 F hybrid module (Brand2) at seven temperatures from -25 to +70 °C;
    the University of Twente's 60 F (Brand1) and 10 F (Brand7) EDLCs at 40,
    55 and 65 °C; CMI's 100 F (Brand1), 220 F (Brand5), 150 F and 10 F
    (Brand7) EDLCs at -40 to +23 °C; and RISE's 55 F hybrid and 60 F
    symmetric cells (17 records), each floated at 25, 45 or 60 °C for
    1,000 hours with a few charge-discharge cycles every 12 hours.
    The INRIM and Twente tests (voltage and current every 10 ms or 1 ms,
    or every 0.15 to 1.5 s in the voltammetry sweeps) are read like those
    of `metsupercap_ageing`; in a sweep the voltage is set and the current
    is the outcome. A CMI record is one log of the cell voltage and the
    shunt voltage (two multimeters, about two readings a second; the record
    repeats it under each test's name and it is read once): on a grid of
    `CMI_SECONDS` s, `CMI_PIECES` pieces spread over it, and the whole log
    on a grid of about `METSUPERCAP_SLOW_ROWS` rows; the chamber's
    temperature log is flat and not read. A RISE cell's cycling and float
    logs (written on a change of 0.1 V or every two minutes) are put back
    together on their shared clock: on a grid of `RISE_SECONDS` s (a
    silence of at most `RISE_HOLD` s holds the reading before),
    `RISE_PIECES` pieces spread over the 1,000 hours, and the whole of it
    by `RISE_SLOW_SECONDS` s. Left out: the impedance spectra (not time
    series), the 1.2-1.6 GB "Training" cycling logs and the 6.2 GB 3000 F
    record (too large for the share of this source). The current (or the
    shunt voltage) is set by the test and is a covariate only.
    """
    yield from _metsupercap_records(
        public / "metsupercap_temperature", "metsupercap_temperature"
    )


# hybrid_supercap_fastcharge: the cycler logs once a second.
HSC_SECONDS = 1  # per row of the view as recorded
HSC_HOLD = 10  # longest silence held on that grid; longer is a pause
HSC_PIECES = 60  # per cell, spread over its life
HSC_SLOW_SECONDS = 300  # per row of the whole-life view (a cycle is about 36 rows)
HSC_SLOW_HOLD = 1800  # longest silence held on that grid


def _matlab_datetimes(file):
    """The numbers behind the MATLAB `datetime` arrays of a MAT 5 file, in seconds, in the order MATLAB stored them.

    A datetime is an object whose data scipy does not decode: it is kept in
    the file's hidden `__function_workspace__`, itself a MAT 5 stream, as
    milliseconds since 1970. That stream is read here with scipy's own
    reader (no pickle, no code from the file).
    """
    import io

    from scipy.io import loadmat
    from scipy.io.matlab._mio5 import MatFile5Reader

    raw = loadmat(file, variable_names=["__function_workspace__"])
    workspace = raw.pop("__function_workspace__").tobytes()
    header = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + bytes(8) + bytes((0, 1)) + b"IM"
    reader = MatFile5Reader(io.BytesIO(header + workspace[8:]), squeeze_me=False)
    reader.initialize_read()
    reader.mat_stream.seek(128)
    head, _ = reader.read_var_header()
    content = reader.read_var_array(head, process=True)
    cells = content["MCOS"].ravel()[0]["_ObjectMetadata"][0].ravel()
    return [
        c.ravel() / 1000.0
        for c in cells
        if isinstance(c, np.ndarray) and c.dtype.kind == "f" and c.size > MAX_ROWS
    ]


def hybrid_supercap_fastcharge(public):
    """Eight hybrid supercapacitors (4.2 V, 4,000 F) cycled to 70 % of their capacity under eight fast-charging strategies (University of Florence, 2025).

    figshare 29153561 (version 2), the file Dataset_HSC.mat: an Arbin
    cycler's log of each cell, once a second, from the first cycle to the
    end of life after 100 to 300 cycles (225 to 765 hours; 1C discharges,
    30-minute rests, a different fast charge per cell, 20 °C): voltage,
    current and the cell's temperature (a thermocouple). The time stamps
    are MATLAB datetimes, read from the file's workspace. Two views per
    cell: `HSC_PIECES` pieces as recorded, spread over its life (a silence
    of at most `HSC_HOLD` s holds the reading before; the impedance tests
    between sets of cycles are pauses), and the whole life on a grid of
    `HSC_SLOW_SECONDS` s (means), in which the capacity fade shows. Left
    out: the charge and discharge capacity counters and the internal
    resistance (computed by the cycler), the cycle index, the per-cycle
    summary and the impedance spectra (not time series). The current is set
    by the charging strategy and is a covariate only.
    """
    from scipy.io import loadmat

    file = public / "hybrid_supercap_fastcharge" / "Dataset_HSC.mat"
    clocks = _matlab_datetimes(file)
    cells = loadmat(file, variable_names=["HSC"])["HSC"][0, 0]["complete"][0, 0]
    channels = ["voltage", "current", "temperature"]
    options = {"covariate_only": frozenset(("current",))}
    for name in cells.dtype.names:
        cell = cells[name][0, 0]
        values = np.column_stack(
            [cell[c].ravel().astype(np.float64) for c in ("Voltage", "Current", "Temp")]
        )
        # The datetimes are stored cell after cell; a cell's has its length.
        clock = next((c for c in clocks if len(c) == len(values)), None)
        if clock is None:
            continue
        seconds = clock - clock[0]
        grid, edges = _held_grid(seconds, values, HSC_SECONDS, HSC_HOLD)
        for start, stop in _spread_over(edges, HSC_PIECES):
            yield Stretch(
                "hybrid_supercap_fastcharge",
                f"{name}/seconds@{start}",
                channels,
                grid[start:stop],
                **options,
            )
        slow, slow_edges = _held_grid(seconds, values, HSC_SLOW_SECONDS, HSC_SLOW_HOLD)
        for start, stop in zip(slow_edges[:-1], slow_edges[1:]):
            yield Stretch(
                "hybrid_supercap_fastcharge",
                f"{name}/five_minutes@{start}",
                channels,
                slow[start:stop],
                **options,
            )
        del values, grid, slow


# converter_faults_60kva: 39 records of 10 s at 10 kHz.
CONVERTER_CYCLE = 200  # samples in one 50 Hz cycle
CONVERTER_SAG = (
    0.8  # a cycle whose lowest phase RMS is below this share of the median is faulted
)
CONVERTER_LEAD = (
    1000  # samples kept before the first faulted cycle (the switching before it)
)
CONVERTER_STEADY_PIECES = 2  # pieces of steady operation per record, spread over it
CONVERTER_ROWS = {  # MATLAB row (1-based) of `results`: channel
    183: "grid-side voltage 1",
    184: "grid-side voltage 2",
    185: "grid-side voltage 3",
    179: "grid-side current 1",
    180: "grid-side current 2",
    181: "grid-side current 3",
    62: "converter voltage 1",
    63: "converter voltage 2",
    64: "converter voltage 3",
    54: "converter current 1",
    55: "converter current 2",
    56: "converter current 3",
    58: "DC-link voltage",
}


def converter_faults_60kva(public):
    """Line-to-line and three-phase faults at a 60 kVA grid-following IGBT converter behind a Dy11 transformer (VSB-Technical University of Ostrava, 2025).

    Zenodo record 24424837, both archives (39 MATLAB files read from the
    zips): 24 line-to-line faults, 13 three-phase faults and 2 records
    without a fault, applied by a fault emulator at the grid-side bus while
    the converter (594 V DC link, LC filter) feeds a grid emulator. Each
    record is 10 s at 10 kHz; read are the phase voltages and currents at
    the grid-side measurement box and at the converter terminals, and the
    DC-link voltage (the phases are numbered as recorded: the README says
    the order is c, b, a). The fault (about eight cycles) is found from the
    phase voltages (a cycle whose lowest RMS falls below `CONVERTER_SAG` of
    the median): two pieces from `CONVERTER_LEAD` samples before it (the
    switching before the fault, the fault, the recovery), and
    `CONVERTER_STEADY_PIECES` pieces of steady operation spread over the
    record. Left out: the per-unit copies, dq-frame, filtered RMS and power
    values (computed by the controller), the synchroniser, exciter and
    grid emulator's internal signals.
    """
    import io
    import zipfile

    from scipy.io import loadmat

    rows = [r - 1 for r in CONVERTER_ROWS]
    channels = list(CONVERTER_ROWS.values())
    for archive_file in sorted(
        (public / "converter_faults_60kva").rglob("Fault_emulator_*.zip")
    ):
        with zipfile.ZipFile(archive_file) as archive:
            for member in sorted(n for n in archive.namelist() if n.endswith(".mat")):
                content = loadmat(
                    io.BytesIO(archive.read(member)), variable_names=["results"]
                )
                values = np.ascontiguousarray(content.pop("results")[rows].T)
                label = f"{archive_file.stem.removeprefix('Fault_emulator_')}/{member.rsplit('/', 1)[-1].removesuffix('.mat')}"
                cycles = len(values) // CONVERTER_CYCLE
                voltage = values[: cycles * CONVERTER_CYCLE, :3].reshape(
                    cycles, CONVERTER_CYCLE, 3
                )
                rms = np.sqrt((voltage**2).mean(axis=1)).min(axis=1)
                faulted = np.flatnonzero(rms < CONVERTER_SAG * np.median(rms))
                whole = pieces(len(values))
                chosen = []
                if len(faulted):
                    start = max(0, faulted[0] * CONVERTER_CYCLE - CONVERTER_LEAD)
                    chosen = [
                        (a, min(a + MAX_ROWS, len(values)))
                        for a in (start, start + MAX_ROWS)
                        if a + MIN_ROWS <= len(values)
                    ]
                    # Steady pieces stay clear of the fault and its recovery.
                    clear = [
                        (a, b)
                        for a, b in whole
                        if b <= start or a >= start + 3 * MAX_ROWS
                    ]
                else:
                    clear = whole
                chosen += _spread(clear, CONVERTER_STEADY_PIECES)
                for a, b in chosen:
                    yield Stretch(
                        "converter_faults_60kva",
                        f"{label}@{a}",
                        channels,
                        values[a:b],
                    )
                del content, values


READERS = {
    "metsupercap_ageing": metsupercap_ageing,
    "metsupercap_temperature": metsupercap_temperature,
    "hybrid_supercap_fastcharge": hybrid_supercap_fastcharge,
    "converter_faults_60kva": converter_faults_60kva,
}
