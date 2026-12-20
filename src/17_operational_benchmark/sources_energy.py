"""Readers of the operational sensor benchmark: energy systems.

Batteries in electric vehicles, home storage and second-life storage, an e-bike pack,
and the heating, ventilation and electricity meters of an office building. Every reader
is `reader(root, options)` and yields stage 14's `Table`s; `root` is the raw folder,
each dataset's download lies untouched in `root/<dataset>/`. Readers take their own
settings from `options` when given there, else from `SETTINGS` below.
"""

# ruff: noqa: E402

import csv
import io
import sys
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "14_nasa_benchmark"))
from nasa_sources import CONTINUOUS, Table, evenly, regrid, seconds

# The readers' own settings; a key of the same name in the stage's `conversion` options
# wins.
SETTINGS = {}


def setting(options, key):
    return options.get(key, SETTINGS[key])


def csv_columns(raw, wanted=None):
    """{column: list of strings} of a CSV file's bytes (all columns, or the `wanted`
    ones)."""
    reader = csv.reader(
        io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", errors="replace")
    )
    header = [name.strip() for name in next(reader)]
    keep = [i for i, name in enumerate(header) if wanted is None or name in wanted]
    columns = {header[i]: [] for i in keep}
    for line in reader:
        if len(line) != len(header):
            continue
        for i in keep:
            columns[header[i]].append(line[i])
    return columns


def numbers(strings):
    """Floats of strings; what does not parse becomes NaN."""
    out = np.full(len(strings), np.nan)
    for i, text in enumerate(strings):
        try:
            out[i] = float(text)
        except ValueError:
            pass
    return out


def epoch_seconds(strings):
    """Seconds of ISO-like time stamps ("2026-11-07 11:35:48", "...T...Z")."""
    stamps = np.array(
        [s.strip().rstrip("Z").replace("T", " ") for s in strings],
        dtype="datetime64[ms]",
    )
    return (stamps - np.datetime64("1970-01-01T00:00:00")).astype(
        "timedelta64[ms]"
    ).astype(float) / 1000


# ------------------------------------------------------------------ e-bike pack

EBIKE_CELLS = [f"cell{i:02d}" for i in range(1, 14)]
EBIKE_CLEAN = ["pack_V", "current_A", *EBIKE_CELLS, "t_amb_C", "t_edge_C", "t_center_C"]
EBIKE_RAW = [
    "pack_V",
    "current_A",
    *EBIKE_CELLS,
    "t_pack_C",
    "t_amb_C",
    "jk_t1_C",
    "jk_t2_C",
    "jk_mos_C",
]


def ebike_pack(root, options):
    """An e-bike battery pack (52 cells, 13 in series of 4 in parallel, 48 V) on real
    roads in New Cairo, logged once a second from its battery management system by
    Bluetooth, with an extra ambient temperature probe.

    continuous: one phase of the log per table: a charge, a rest, or a ride (about 20 to
    30 minutes), as the authors marked them, cut where the log pauses. Columns: pack
    voltage, current (positive when discharging), the 13 cell-group voltages, and the
    ambient, pack-edge and pack-centre temperatures. One further table is the raw log of
    a ride made before a faulty cell group (group 8) was replaced, with the BMS's own
    pack, MOSFET and two probe temperatures. The BMS does not read all values at the
    same moment: on about 8% of the lines (44% during rides) the cell voltages do not
    add up to the pack voltage; those lines are kept as logged. Left out: the corrected
    copy of the current (the current times 0.94), the charge counted since the start of
    a file (the current summed up), the BMS's own state-of-charge estimate and remaining
    capacity, the balancer current (the BMS switching its balancer on and off), and the
    few seconds of a motor check.
    """
    path = Path(root) / "ebike_pack" / "ebike-pack-dataset.zip"
    with zipfile.ZipFile(path) as archive:
        members = sorted(m for m in archive.namelist() if m.endswith(".csv"))
        for member in members:
            raw = archive.read(member)
            source = f"{path.name}/{member}"
            if "/raw/" in member:
                data = csv_columns(raw, {"utc_time", *EBIKE_RAW})
                time = epoch_seconds(data["utc_time"])
                values = np.stack([numbers(data[c]) for c in EBIKE_RAW], axis=1)
                for part, rows in enumerate(regrid(time, values, 1.0, 10.0)):
                    yield Table(
                        "ebike_pack",
                        f"before_repair_ride_{part + 1:02d}",
                        CONTINUOUS,
                        "13S4P pack, before repair",
                        list(EBIKE_RAW),
                        rows,
                        seconds(1.0),
                        source,
                    )
                continue
            data = csv_columns(raw, {"time", "phase", *EBIKE_CLEAN})
            time = epoch_seconds(data["time"])
            values = np.stack([numbers(data[c]) for c in EBIKE_CLEAN], axis=1)
            phase = np.array(data["phase"])
            edges = np.flatnonzero(
                np.concatenate([[True], phase[1:] != phase[:-1], [True]])
            )
            stem = PurePosixPath(member).stem
            for number, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
                if phase[start] == "motor_check":
                    continue
                for part, rows in enumerate(
                    regrid(time[start:end], values[start:end], 1.0, 10.0)
                ):
                    yield Table(
                        "ebike_pack",
                        f"{stem}_{number + 1:02d}_{phase[start]}_{part + 1}",
                        CONTINUOUS,
                        "13S4P pack",
                        list(EBIKE_CLEAN),
                        rows,
                        seconds(1.0),
                        source,
                    )


# ------------------------------------------------------------- LBNL Building 59

SETTINGS["building59_tables_per_unit"] = 40
SETTINGS["building59_tables_per_zone"] = 12
SETTINGS["building59_zones"] = 12
SETTINGS["building59_complete_share"] = 0.8

B59_FOLDER = "Bldg59_clean data/"
# Every unit: (name, period in s, rows per table, [(file, column), ...]); a column
# pattern with {} is filled in per roof-top unit or per zone.
B59_RTU = [
    ("rtu_sa_t.csv", "rtu_{}_sa_temp"),
    ("rtu_ra_t.csv", "rtu_{}_ra_temp"),
    ("rtu_ma_t.csv", "rtu_{}_ma_temp"),
    ("rtu_oa_t.csv", "rtu_{}_oa_temp"),
    ("rtu_sa_fr.csv", "rtu_{}_fltrd_sa_flow_tn"),
    ("rtu_oa_damper.csv", "rtu_{}_oadmpr_pct"),
    ("rtu_fan_spd.csv", "rtu_{}_sf_vfd_spd_fbk_tn"),
    ("rtu_fan_spd.csv", "rtu_{}_rf_vfd_spd_fbk_tn"),
    ("rtu_plenum_p.csv", "rtu_{}_fltrd_gnd_lvl_plenum_press_tn"),
    ("rtu_plenum_p.csv", "rtu_{}_fltrd_lvl2_plenum_press_tn"),
]
B59_ZONE = [
    ("zone_temp_exterior.csv", "zone_{}_temp"),
    ("uft_fan_spd.csv", "zone_{}_fan_spd"),
    ("uft_hw_valve.csv", "zone_{}_hw_valve"),
    ("zone_co2.csv", "zone_{}_co2"),
]
B59_HEAT_PUMP = [
    ("ashp_cw.csv", "aru_001_cws_temp"),
    ("ashp_cw.csv", "aru_001_cwr_temp"),
    ("ashp_cw.csv", "aru_001_cws_fr_gpm"),
    ("ashp_hw.csv", "aru_001_hws_temp"),
    ("ashp_hw.csv", "aru_001_hwr_temp"),
    ("ashp_hw.csv", "aru_001_hws_fr_gpm"),
]
B59_WEATHER = [
    ("site_weather.csv", c)
    for c in (
        "air_temp_set_1",
        "air_temp_set_2",
        "relative_humidity_set_1",
        "solar_radiation_set_1",
    )
]


def measured_only(values):
    """The values with the gap fillers' work set to NaN; None if that cannot be told
    apart.

    The published "clean" files had their gaps filled (linear interpolation, nearest
    neighbours, matrix factorisation). A sensor's own readings carry a fixed number of
    decimals (67.9, 0.031, 410); filled values rarely do. The number of decimals is the
    smallest (0 to 4) at which the share of round values stops growing; values that are
    not round at it, and stretches where such values are frequent, are dropped.
    """
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return None
    sample = finite[:: max(1, len(finite) // 200_000)]

    def round_at(v, d):
        scaled = v * 10.0**d
        return np.abs(scaled - np.round(scaled)) < 1e-3

    shares = [round_at(sample, d).mean() for d in range(5)]
    decimals = next(d for d in range(5) if shares[d] >= shares[4] - 0.02)
    if shares[decimals] < 0.75:
        return None
    with np.errstate(invalid="ignore"):
        filled = ~round_at(values, decimals) & np.isfinite(values)
    # A stretch where a fifth of the values are filled is a filled stretch (some filled
    # values are round).
    window = 15
    near = (
        np.convolve(filled.astype(float), np.ones(window) / window, mode="same") > 0.2
    )
    out = values.copy()
    out[filled | near] = np.nan
    return out


def fill_short_gaps(values, longest):
    """Runs of at most `longest` missing values between two readings, on the line
    between them (as `regrid` does for a log that skips a few steps); longer runs stay
    missing.
    """
    missing = ~np.isfinite(values)
    if not missing.any() or missing.all():
        return values
    edges = np.flatnonzero(np.diff(np.concatenate([[0], missing.astype(np.int8), [0]])))
    out = values.copy()
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start <= longest and start > 0 and end < len(values):
            share = np.arange(1, end - start + 1) / (end - start + 1)
            out[start:end] = values[start - 1] + share * (
                values[end] - values[start - 1]
            )
    return out


def b59_file(archive, name, period):
    """{column: values} of one file on its even grid of `period` seconds, gap fillers'
    values removed.
    """
    import pandas as pd

    with archive.open(B59_FOLDER + name) as file:
        frame = pd.read_csv(file)
    time = pd.to_datetime(frame.iloc[:, 0], format="mixed")
    frame = frame.iloc[:, 1:].set_index(time.to_numpy())
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()
    grid = pd.date_range(
        frame.index[0].ceil(f"{period}s"), frame.index[-1], freq=f"{period}s"
    )
    frame = frame.reindex(grid)  # missing time stamps become missing rows
    columns = {}
    for column in frame.columns:
        if column.startswith("Unnamed"):
            continue
        values = measured_only(
            pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
        )
        if values is not None:
            columns[column] = pd.Series(values.astype(np.float32), index=grid)
    return columns


def b59_tables(unit, columns, period, rows_per_table, count, complete_share, source):
    """Tables of `rows_per_table` rows from one unit's columns, `count` of them spread
    evenly over the stretches that are complete for at least `complete_share` of their
    rows.
    """
    import pandas as pd

    names = list(columns)
    frame = pd.DataFrame(columns).sort_index()
    grid = pd.date_range(frame.index[0], frame.index[-1], freq=f"{period}s")
    values = np.array(frame.reindex(grid).to_numpy(np.float32))
    for c in range(values.shape[1]):
        values[:, c] = fill_short_gaps(values[:, c], 4)
    complete = np.isfinite(values).all(axis=1)
    starts = range(0, len(values) - rows_per_table + 1, rows_per_table)
    usable = [
        s for s in starts if complete[s : s + rows_per_table].mean() >= complete_share
    ]
    for start in evenly(usable, count):
        day = grid[start].strftime("%Y-%m-%d")
        yield Table(
            "lbnl_building59",
            f"{unit}_{day}",
            CONTINUOUS,
            unit,
            names,
            values[start : start + rows_per_table],
            seconds(period),
            source,
        )


def lbnl_building59(root, options):
    """LBNL Building 59, an office building in Berkeley, California: three years (2018
    to 2020) of its building automation system, weather station and temperature loggers,
    as published in the "clean" version.

    continuous: one week of one physical unit per table (four weeks for the weather
    station's 15-minute data), spread evenly over the record:
    `building59_tables_per_unit` weeks for each of the four roof-top air handling units
    (1 min: supply, return, mixed and outdoor air temperature, supply air flow, outdoor
    air damper, supply and return fan speed, plenum pressure on two floors), for the
    air-source heat pump (5 min: chilled and hot water supply and return temperatures
    and flows), for the 16 interior temperature loggers together (10 min) and for the
    weather station (air temperature from two sensors, relative humidity, solar
    radiation); `building59_tables_per_zone` weeks for each of `building59_zones` of the
    51 exterior zones, chosen evenly by number so that the zones do not crowd out the
    other units (1 min: zone temperature, underfloor fan speed, heating water valve, and
    CO2 where measured, from August 2019). Only weeks with at least
    `building59_complete_share` of complete rows are used. The published files had their
    gaps filled by the authors (interpolation, nearest neighbours, matrix
    factorisation); filled values are told apart by their decimals (see `measured_only`)
    and removed; as with `regrid`, up to four missing steps in a row are put on the line
    between their neighbours, and longer gaps cut the table. Left out: set points
    (supply air temperature, economiser, static pressure, zone heating and cooling), the
    weather station's dew point (computed from temperature and humidity), the
    electricity meters and the heat pump's heat meter (their filled values cannot be
    told apart from readings), the roof-top units' outdoor air flow (measured only from
    April 2020 by the description; filled values cannot be told apart), the separate
    heating water temperature log (`hp_hws_temp.csv`, cut off at Excel's row limit in
    May 2020), and the occupant and Wi-Fi counts (people, not physical sensors).
    """
    path = Path(root) / "lbnl_building59" / "Building_59.zip"
    per_unit = setting(options, "building59_tables_per_unit")
    per_zone = setting(options, "building59_tables_per_zone")
    share = setting(options, "building59_complete_share")
    with zipfile.ZipFile(path) as archive:
        cache = {}

        def column(name, column_name, period):
            if name not in cache:
                cache.clear()
                cache[name] = b59_file(archive, name, period)
            return cache[name].get(column_name)

        def unit_tables(unit, pairs, period, rows):
            loaded = {}
            for name in sorted({p[0] for p in pairs}):
                for file_name, column_name in pairs:
                    if file_name == name:
                        values = column(name, column_name, period)
                        if values is not None:
                            loaded[column_name] = values
            ordered = {c: loaded[c] for _, c in pairs if c in loaded}
            if ordered:
                files = ",".join(sorted({p[0] for p in pairs}))
                count = per_zone if unit.startswith("zone") else per_unit
                yield from b59_tables(
                    unit, ordered, period, rows, count, share, f"{path.name}/{files}"
                )

        week = 7 * 24 * 3600
        for rtu in ("001", "002", "003", "004"):
            pairs = [(f, c.format(rtu)) for f, c in B59_RTU]
            yield from unit_tables(f"rtu_{rtu}", pairs, 60, week // 60)
        yield from unit_tables("heat_pump_aru_001", B59_HEAT_PUMP, 300, week // 300)
        yield from unit_tables("weather_station", B59_WEATHER, 900, 4 * week // 900)
        loggers = [
            ("zone_temp_interior.csv", f"cerc_templogger_{i}") for i in range(1, 17)
        ]
        yield from unit_tables(
            "interior_temperature_loggers", loggers, 600, week // 600
        )
        # Zones: load the four zone files once, then cut every zone's tables.
        zone_columns = {}
        for name, _ in B59_ZONE:
            cache.clear()
            zone_columns.update(b59_file(archive, name, 60))
        cache.clear()
        zones = sorted({c.split("_")[1] for c in zone_columns if c.endswith("_temp")})
        zones = evenly(zones, setting(options, "building59_zones"))
        for zone in zones:
            ordered = {
                c.format(zone): zone_columns[c.format(zone)]
                for _, c in B59_ZONE
                if c.format(zone) in zone_columns
            }
            files = ",".join(f for f, c in B59_ZONE if c.format(zone) in zone_columns)
            yield from b59_tables(
                f"zone_{zone}",
                ordered,
                60,
                week // 60,
                per_zone,
                share,
                f"{path.name}/{files}",
            )


# ------------------------------------------------------ RISE second-life storage

SETTINGS["rise_days_per_string"] = 40
SETTINGS["rise_complete_share"] = 0.8

RISE_ZIP = "Data-driven State-of-Health prediction for reused batteries in new applications.zip"
# (location, rack, string or shelf) -> string number. The three strings are first logged
# under location 1; from September 2023 strings 2 and 3 appear under locations 3 and 4
# instead, taken here as the same strings (the export does not say). Other keys
# (location 0, a meter of the site; location 123; string 0) are left out.
RISE_STRINGS = {(1, 1, 1): 1, (1, 1, 2): 2, (1, 1, 3): 3, (3, 1, 2): 2, (4, 1, 3): 3}
RISE_SIGNALS = {
    "dc-line-to-neutral-volts": "dc_voltage",
    "dc-current": "dc_current",
    "dc-active-power": "dc_power",
    "ac-line-to-neutral-volts": "ac_voltage",
    "ac-current": "ac_current",
    "ac-active-power": "ac_power",
}
RISE_MODULES = 8


def rise_long(archive, member, days=None, metrics=None, strings=None):
    """One export as long rows: minute, string, module, cell, quantity, value, uuid.

    Values the export marks as filler are dropped, and so are lines cut short (some
    exports end in the middle of a line). `days` and `metrics` keep only those days
    ("2023-06-12") and metrics; `strings` maps (location, rack, string or shelf) to a
    string number (default `RISE_STRINGS`); a file without those keys (the single
    module's current and voltage) is string 1.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow import csv as pacsv

    strings = RISE_STRINGS if strings is None else strings
    with archive.open(member) as file:
        header = file.readline().decode().strip().split(",")
    parts = []
    with archive.open(member) as file:
        reader = pacsv.open_csv(
            file,
            read_options=pacsv.ReadOptions(block_size=64 << 20),
            parse_options=pacsv.ParseOptions(invalid_row_handler=lambda row: "skip"),
            convert_options=pacsv.ConvertOptions(
                column_types={name: pa.string() for name in header}
            ),
        )
        for batch in reader:
            table = pa.Table.from_batches([batch])
            if days is not None:
                day = pc.utf8_slice_codeunits(table["hour"], 0, 10)
                table = table.filter(pc.is_in(day, value_set=pa.array(sorted(days))))
            if metrics is not None and "metric" in header:
                table = table.filter(
                    pc.is_in(table["metric"], value_set=pa.array(sorted(metrics)))
                )
            if table.num_rows:
                parts.append(table.to_pandas())
    columns = ["minute", "string", "module", "cell", "quantity", "value", "uuid"]
    if not parts:
        return pd.DataFrame(columns=columns)
    frame = pd.concat(parts, ignore_index=True)
    # A line cut short has lost its last field.
    frame = frame[frame[header[-1]].fillna("").str.len() > 0]
    if "rack" in frame:
        position = "string" if "string" in frame else "shelf"
        keys = np.stack(
            [
                pd.to_numeric(frame[k], errors="coerce").fillna(-1).to_numpy(int)
                for k in ("location", "rack", position)
            ],
            axis=1,
        )
        string = pd.Series(
            [strings.get(tuple(k), 0) for k in keys.tolist()], index=frame.index
        )
    else:
        string = pd.Series(1, index=frame.index)
    stamps = pd.to_datetime(frame["hour"].str.slice(0, 16), format="%Y-%m-%d %H:%M")
    minute = (stamps - pd.Timestamp("1970-01-01")) // pd.Timedelta(minutes=1)
    out = []
    pairs = (
        [("metric", "value", "is_filler")]
        if "metric" in frame
        else [
            (None, name, f"{name}_is_filler")
            for name in ("voltage", "temperature", "current")
            if name in frame
        ]
    )
    for metric, value, filler in pairs:
        keep = (string > 0) & (frame[filler] != "t")
        part = pd.DataFrame(
            {
                "minute": minute[keep],
                "string": string[keep],
                "module": pd.to_numeric(frame["module"][keep], errors="coerce")
                if "module" in frame
                else 0,
                "cell": pd.to_numeric(frame["cell"][keep], errors="coerce")
                if "cell" in frame
                else 0,
                "quantity": frame[metric][keep] if metric else value,
                "value": pd.to_numeric(frame[value][keep], errors="coerce"),
                "uuid": frame["module_uuid"][keep] if "module_uuid" in frame else "",
            }
        )
        out.append(part.dropna(subset=["value"]))
    return pd.concat(out, ignore_index=True)[columns]


def rise_grid(rows, column, day):
    """{name: values over the day's 1,440 minutes} of long rows, one name per value of
    `column`.
    """
    start = int(np.datetime64(day, "m").astype(np.int64))
    grid = {}
    for name, group in rows.groupby(column):
        values = np.full(1440, np.nan)
        offset = group["minute"].to_numpy() - start
        inside = (offset >= 0) & (offset < 1440)
        values[offset[inside]] = group["value"].to_numpy()[inside]
        grid[name] = values
    return grid


def rise_second_life(root, options):
    """A battery energy storage system at RISE (Sweden) built from reused electric-car
    modules (VW Passat, 12 cells in series per module): three strings of eight modules
    each, logged once a minute from April 2023 to November 2024 in eleven collection
    windows, plus one module tested by itself (folder BESS).

    continuous: one day of one string per table, `rise_days_per_string` days per string
    spread evenly over the days whose string signals are at least `rise_complete_share`
    complete: the string's DC voltage, current and power, the AC voltage, current and
    power of its chargers, and the temperature (and, from September 2023, the voltage)
    of each of its eight modules. With each of those days goes a second table of the
    same string: the 12 cell voltages, temperature and voltage of one of its modules,
    taking the eight module places in turn. The single module tested by itself gives one
    table per day: its current and voltage, module voltage and temperature and the 12
    cell voltages. Values the export marks as filler are removed; up to four missing
    minutes in a row are put on the line between their neighbours, longer gaps cut the
    table. Left out: energy counters (the power summed up), relay states, metrics that
    are zero throughout (reactive power, frequency, phase angle and others), the site
    meter at location 0, and the copy of the single module's log in folder 10. Some
    exports stop early (folder 10's cell file at 13 April 2024, folder 11's cell file at
    18 June and its string file in September 2024, where it ends in the middle of a
    line): only what they hold is used. Modules were exchanged during the record, so a
    module place holds different modules over time; the module tables name the module.
    """
    import pandas as pd

    path = Path(root) / "rise_second_life" / RISE_ZIP
    per_string = setting(options, "rise_days_per_string")
    share = setting(options, "rise_complete_share")
    with zipfile.ZipFile(path) as archive:
        names = [
            n for n in archive.namelist() if "__MACOSX" not in n and n.endswith(".csv")
        ]
        main = sorted(n for n in names if not n.startswith("BESS/"))

        def members(kind):
            return [n for n in main if PurePosixPath(n).name == kind]

        # String signals and module temperatures and voltages over the whole record.
        signals = pd.concat(
            [
                rise_long(archive, m, metrics=set(RISE_SIGNALS))
                for m in members("db-export-string.csv")
            ]
        )
        signals = signals.drop_duplicates(["minute", "string", "quantity"])
        modules = pd.concat(
            [rise_long(archive, m) for m in members("db-export-module.csv")]
        )
        modules = modules.drop_duplicates(["minute", "string", "module", "quantity"])
        chosen = {}
        for string, rows in signals.groupby("string"):
            per_minute = rows.groupby("minute")["quantity"].nunique()
            complete = per_minute[per_minute == len(RISE_SIGNALS)].index.to_numpy()
            day = complete.astype("datetime64[m]").astype("datetime64[D]")
            days, counts = np.unique(day, return_counts=True)
            usable = [str(d) for d, c in zip(days, counts) if c >= share * 1440]
            chosen[string] = evenly(usable, per_string)
        # The cell voltages of one module per chosen day: module places 1 to 8 in turn.
        wanted = {
            (s, d): 1 + i % RISE_MODULES
            for s, ds in chosen.items()
            for i, d in enumerate(ds)
        }
        all_days = {d for _, d in wanted}
        cells = pd.concat(
            [
                rise_long(archive, m, days=all_days)
                for m in members("db-export-cell.csv")
            ]
        )
        cells = cells.drop_duplicates(["minute", "string", "module", "cell"])
        for (string, day), place in sorted(wanted.items()):
            start, end = (
                int(np.datetime64(day, "m").astype(np.int64)) + k for k in (0, 1440)
            )
            source = f"{path.name}/{day}"
            rows = signals[
                (signals["string"] == string)
                & (signals["minute"] >= start)
                & (signals["minute"] < end)
            ]
            grid = rise_grid(rows, "quantity", day)
            columns = {RISE_SIGNALS[k]: grid[k] for k in RISE_SIGNALS if k in grid}
            mod = modules[
                (modules["string"] == string)
                & (modules["minute"] >= start)
                & (modules["minute"] < end)
            ]
            for (number, quantity), group in mod.groupby(["module", "quantity"]):
                values = rise_grid(group, "quantity", day)[quantity]
                if np.isfinite(values).mean() >= share:
                    columns[f"module{int(number)}_{quantity}"] = values
            yield rise_table(
                f"string{string}_{day}", f"string {string}", columns, source
            )
            cell = cells[
                (cells["string"] == string)
                & (cells["module"] == place)
                & (cells["minute"] >= start)
                & (cells["minute"] < end)
            ]
            if cell.empty:
                continue
            columns = {
                f"cell{int(c):02d}": v
                for c, v in sorted(rise_grid(cell, "cell", day).items())
            }
            for quantity in ("temperature", "voltage"):
                group = mod[(mod["module"] == place) & (mod["quantity"] == quantity)]
                if not group.empty:
                    columns[f"module_{quantity}"] = rise_grid(group, "quantity", day)[
                        quantity
                    ]
            uuids = sorted({u for u in cell["uuid"] if isinstance(u, str) and u})
            label = f"_{uuids[0]}" if len(uuids) == 1 else ""
            yield rise_table(
                f"string{string}_{day}_module{place}{label}",
                f"string {string}",
                columns,
                source,
            )
        del signals, modules, cells
        # The module tested by itself.
        prefixes = {
            "db-export-energy.csv": "pack_",
            "db-export-module.csv": "module_",
            "db-export-cell.csv": "cell",
        }
        long = []
        for member in sorted(n for n in names if n.startswith("BESS/")):
            prefix = prefixes.get(PurePosixPath(member).name)
            if prefix is None:
                continue
            rows = rise_long(archive, member, strings={(5, 0, 1): 1})
            if prefix == "cell":
                rows["quantity"] = [f"cell{int(c):02d}" for c in rows["cell"]]
            else:
                rows["quantity"] = prefix + rows["quantity"]
            long.append(rows)
        if long:
            rows = pd.concat(long).drop_duplicates(["minute", "quantity"])
            days = np.unique(
                rows["minute"]
                .to_numpy()
                .astype("datetime64[m]")
                .astype("datetime64[D]")
            )
            for day in (str(d) for d in days):
                grid = rise_grid(rows, "quantity", day)
                yield rise_table(
                    f"single_module_{day}",
                    "single module (BESS)",
                    dict(sorted(grid.items())),
                    f"{path.name}/BESS",
                )


def rise_table(name, unit, columns, source):
    names = list(columns)
    values = np.stack(
        [fill_short_gaps(np.asarray(columns[c], dtype=float), 4) for c in names], axis=1
    )
    return Table(
        "rise_second_life", name, CONTINUOUS, unit, names, values, seconds(60.0), source
    )


# ---------------------------------------------------- RWTH home storage systems

SETTINGS["rwth_systems"] = ["05", "12", "13", "18"]
SETTINGS["rwth_days_per_system"] = 40
SETTINGS["rwth_complete_share"] = 0.8
RWTH_COLUMNS = ["V_in_V", "I_in_A", "P_in_W", "T_Bat_in_C", "T_Room_in_C"]


def rwth_days(archive, member):
    """{day text ("12-Aug-2016"): seconds logged and not interpolated} of one monthly
    file."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow import csv as pacsv

    with archive.open(member) as file:
        table = pacsv.read_csv(
            file,
            parse_options=pacsv.ParseOptions(invalid_row_handler=lambda row: "skip"),
            convert_options=pacsv.ConvertOptions(
                include_columns=["Time", "Interpolated"],
                column_types={"Time": pa.string(), "Interpolated": pa.float64()},
            ),
        )
    measured = table.filter(pc.equal(table["Interpolated"], 0))
    counts = pc.value_counts(pc.utf8_slice_codeunits(measured["Time"], 0, 11))
    return {c["values"]: c["counts"] for c in counts.to_pylist()}


def rwth_day(archive, member, day):
    """(seconds, values [rows, columns]) of one day of a monthly file, interpolated rows
    removed.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow import csv as pacsv

    with archive.open(member) as file:
        table = pacsv.read_csv(
            file,
            parse_options=pacsv.ParseOptions(invalid_row_handler=lambda row: "skip"),
            convert_options=pacsv.ConvertOptions(
                column_types={
                    "Time": pa.string(),
                    **{c: pa.float64() for c in [*RWTH_COLUMNS, "Interpolated"]},
                },
            ),
        )
    table = table.filter(pc.equal(pc.utf8_slice_codeunits(table["Time"], 0, 11), day))
    table = table.filter(pc.equal(table["Interpolated"], 0))
    stamps = pd.to_datetime(table["Time"].to_pandas(), format="%d-%b-%Y %H:%M:%S")
    time = ((stamps - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(
        float
    )
    return time, np.stack(
        [table[c].to_numpy(zero_copy_only=False) for c in RWTH_COLUMNS], axis=1
    )


def rwth_home_storage(root, options):
    """Home storage battery systems in German households (RWTH Aachen field
    measurements, 2015 to 2022): the battery's DC voltage, current and power, the
    temperature at the battery housing and of the room, logged once a second. Of the
    record's 21 systems, `rwth_systems` were downloaded: four makers and three
    chemistries: 05 (maker A, LMO/NMC, 2.2 kWh, 40 cells in series), 12 (maker C, NMC,
    11.5 kWh), 13 (maker D, NMC, 9.8 kWh) and 18 (maker E, LFP, 8.1 kWh).

    continuous: one day of one system per table, `rwth_days_per_system` days per system
    spread evenly over the days with at least `rwth_complete_share` of their seconds
    measured. Rows the authors marked as interpolated are removed; up to five seconds
    missing in a row are put on the line between their neighbours (`regrid`), longer
    gaps cut the table. Left out: the flag column `Interpolated` and the systems not
    downloaded (about 18 GB).
    """
    from datetime import datetime

    folder = Path(root) / "rwth_home_storage"
    per_system = setting(options, "rwth_days_per_system")
    share = setting(options, "rwth_complete_share")
    for system in setting(options, "rwth_systems"):
        path = folder / f"Data_ID_{system}.zip"
        with zipfile.ZipFile(path) as archive:
            members = sorted(m for m in archive.namelist() if m.endswith(".csv"))
            usable = []
            for member in members:
                for day, count in rwth_days(archive, member).items():
                    if count >= share * 86400:
                        usable.append((datetime.strptime(day, "%d-%b-%Y"), day, member))
            for date, day, member in evenly(sorted(usable), per_system):
                time, values = rwth_day(archive, member, day)
                for part, rows in enumerate(regrid(time, values, 1.0)):
                    yield Table(
                        "rwth_home_storage",
                        f"system{system}_{date:%Y-%m-%d}_{part + 1}",
                        CONTINUOUS,
                        f"system {system}",
                        list(RWTH_COLUMNS),
                        rows,
                        seconds(1.0),
                        f"{path.name}/{member}",
                    )


READERS = {
    "ebike_pack": ("zenodo:24138446", ebike_pack),
    "rise_second_life": ("zenodo:17287096", rise_second_life),
    "rwth_home_storage": ("zenodo:12091223", rwth_home_storage),
    "lbnl_building59": ("doi:10.7941/D1N33Q", lbnl_building59),
}
TITLES = {
    "ebike_pack": "E-bike battery pack, 13S4P, on real roads",
    "rise_second_life": "Second-life battery storage from reused EV modules (RISE)",
    "rwth_home_storage": "Home storage battery systems in the field (RWTH Aachen)",
    "lbnl_building59": "Office building HVAC and weather, LBNL Building 59",
}
