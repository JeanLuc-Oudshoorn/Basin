"""Real recorded series as tables of the generators' shape."""

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/01_data_generation"))

import real_data_tables as real


def stretch(rows=5000, channels=5, **options):
    rng = np.random.default_rng(1)
    values = rng.normal(size=(rows, channels)).cumsum(axis=0)
    names = [f"sensor {i}" for i in range(channels)]
    return real.Stretch("plant", "run", names, values, **options)


class PiecesTests(unittest.TestCase):
    def test_pieces_cover_a_stretch_once_and_fit_the_generator(self):
        for rows in (112, 2056, 2057, 5000, 26064):
            cut = real.pieces(rows)
            self.assertEqual(cut[0][0], 0)
            self.assertEqual(cut[-1][1], rows)
            for (_, stop), (start, _) in zip(cut, cut[1:]):
                self.assertEqual(stop, start)
            self.assertLessEqual(max(b - a for a, b in cut), real.MAX_ROWS)
        self.assertEqual(real.pieces(real.MIN_ROWS - 1), [])


class DealTests(unittest.TestCase):
    def test_every_channel_is_in_one_table_at_most(self):
        item = stretch(channels=23)
        tables = real.deal(item, item.values[:2000], np.random.default_rng(0))
        used = [c for outcome, covariates in tables for c in (outcome, *covariates)]
        self.assertEqual(sorted(used), list(range(23)))
        self.assertLessEqual(max(len(c) for _, c in tables), real.MAX_COVARIATES)

    def test_a_lower_limit_on_covariates_holds_and_still_uses_every_channel(self):
        item = stretch(channels=23, covariate_only=frozenset({"sensor 0", "sensor 1"}))
        for seed in range(20):
            tables = real.deal(item, item.values[:2000], np.random.default_rng(seed), 5)
            self.assertLessEqual(max(len(c) for _, c in tables), 5)
            used = [c for outcome, covariates in tables for c in (outcome, *covariates)]
            self.assertEqual(len(used), len(set(used)))
        named = stretch(channels=9, outcomes=("sensor 8",))
        self.assertEqual(
            real.deal(named, named.values[:2000], np.random.default_rng(0), 5)[0][0], 8
        )
        self.assertEqual(
            len(
                real.deal(named, named.values[:2000], np.random.default_rng(0), 5)[0][1]
            ),
            5,
        )

    def test_a_named_outcome_is_the_outcome_and_the_rest_describe_it(self):
        item = stretch(outcomes=("sensor 4",))
        tables = real.deal(item, item.values[:2000], np.random.default_rng(0))
        self.assertEqual(tables, [(4, [0, 1, 2, 3])])

    def test_settings_are_covariates_only(self):
        item = stretch(covariate_only=frozenset({"sensor 0", "sensor 1"}))
        for seed in range(20):
            tables = real.deal(item, item.values[:2000], np.random.default_rng(seed))
            self.assertFalse({0, 1} & {outcome for outcome, _ in tables})
            self.assertEqual(
                sorted(c for outcome, cov in tables for c in (outcome, *cov)),
                list(range(5)),
            )

    def test_flat_and_mostly_missing_channels_are_left_out(self):
        item = stretch()
        values = item.values[:2000].copy()
        values[:, 0] = 7.0  # flat
        values[:, 1] = np.nan  # never recorded
        values[:1500, 2] = np.nan  # too sparse for an outcome, fine as a covariate
        outcomes, used = set(), set()
        for seed in range(20):
            for outcome, cov in real.deal(item, values, np.random.default_rng(seed)):
                outcomes.add(outcome)
                used.update((outcome, *cov))
        self.assertEqual(outcomes, {3, 4})
        self.assertEqual(used, {2, 3, 4})


class JoinedWindowsTests(unittest.TestCase):
    def windows(self, series, starts, length):
        return [{c: v[s : s + length] for c, v in series.items()} for s in starts]

    def test_overlapping_windows_give_the_stretch_they_were_cut_from(self):
        rng = np.random.default_rng(2)
        series = {"a": rng.normal(size=3000), "b": np.zeros(3000)}
        series["b"][2000:] = 1.0  # flat where `a` is not: `a` decides the shift
        series["a"][100:140] = np.nan
        windows = self.windows(series, (0, 300, 600, 1500), 1000)
        (joined,) = real.joined_windows(windows)
        self.assertEqual(len(joined["a"]), 2500)
        for channel in series:
            np.testing.assert_array_equal(joined[channel], series[channel][:2500])

    def test_windows_that_do_not_touch_stay_apart(self):
        rng = np.random.default_rng(3)
        series = {"a": rng.normal(size=5000)}
        windows = self.windows(series, (0, 500, 3000), 1000)
        first, second = real.joined_windows(windows)
        np.testing.assert_array_equal(first["a"], series["a"][:1500])
        np.testing.assert_array_equal(second["a"], series["a"][3000:4000])

    def test_an_ind_eval_source_is_read_once_from_its_longest_files(self):
        rng = np.random.default_rng(4)
        series = {"flow": rng.normal(size=4000), "valve": rng.normal(size=4000)}

        def write(path, starts, context, horizon):
            rows = []
            for window, start in enumerate(starts):
                for channel, values in series.items():
                    rows.append(
                        {
                            "instance_id": "well-1",
                            "channel": channel,
                            "window": window,
                            "role": "covariate" if channel == "valve" else "target",
                            "context": values[start : start + context].tolist(),
                            "target": values[
                                start + context : start + context + horizon
                            ].tolist(),
                            "prediction_length": horizon,
                        }
                    )
            pq.write_table(pa.Table.from_pylist(rows), path)

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "rig"
            folder.mkdir()
            write(folder / "rig_short.parquet", (0, 100, 200), 1000, 100)
            write(folder / "rig_long.parquet", (0, 100, 200), 1000, 400)
            write(folder / "rig-hourly_long.parquet", (0,), 1000, 400)
            (found,) = real.ind_eval(Path(temporary), "rig", "rig")
        self.assertEqual(found.values.shape, (1600, 2))
        self.assertEqual(found.covariate_only, frozenset({"valve"}))
        np.testing.assert_array_equal(
            found.values[:, found.channels.index("flow")], series["flow"][:1600]
        )


class BuildTests(unittest.TestCase):
    def test_tables_have_the_shape_of_generated_ones(self):
        readers = {
            "plant": lambda: [stretch(rows=5000, channels=9)],
            "meter": lambda: [stretch(rows=300, channels=1)],
        }
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(real, "ROOT", Path(temporary)),
        ):
            summary = real.build("trial", readers=readers, progress=lambda m: None)
            directory = real.collection_directory("trial")
            listed = pd.read_parquet(directory / "tables.parquet")
            self.assertEqual(real.load_collection("trial"), summary)
            self.assertEqual(summary["tables"], len(listed))
            self.assertEqual(set(listed.source), {"plant", "meter"})
            # Three pieces of nine channels each, every value in one table.
            plant = listed[listed.source == "plant"]
            self.assertEqual(sorted(set(plant.first_row)), [0, 1667, 3333])
            self.assertEqual(
                sum(1 + len(json.loads(c)) for c in plant.covariates), 3 * 9
            )
            for row in listed.itertuples():
                frame = pd.read_parquet(
                    directory / "tables" / row.table / "data.parquet"
                )
                names = list(frame.columns)
                self.assertEqual(names[:2], ["time_index", "outcome"])
                self.assertEqual(
                    names[2:], [f"covariate_{i:02d}" for i in range(1, len(names) - 1)]
                )
                self.assertEqual(list(frame.time_index), list(range(row.rows)))
                self.assertEqual(str(frame.time_index.dtype), "int64")
                self.assertTrue((frame.dtypes.iloc[1:] == "float64").all())
                self.assertLessEqual(len(frame), real.MAX_ROWS)
            self.assertEqual(summary["max_covariates"], real.MAX_COVARIATES)
            fewer = real.build(
                "fewer", readers=readers, progress=lambda m: None, max_covariates=2
            )
            self.assertEqual(fewer["max_covariates"], 2)
            self.assertLessEqual(max(int(k) for k in fewer["covariates_per_table"]), 2)
            with self.assertRaises(ValueError):
                real.build(
                    "too_many", readers=readers, max_covariates=real.MAX_COVARIATES + 1
                )
            # A collection is made once.
            with self.assertRaises(FileExistsError):
                real.build("trial", readers=readers, progress=lambda m: None)
            with self.assertRaisesRegex(FileNotFoundError, "real_data_tables.py"):
                real.load_collection("other")


class LargeFileTests(unittest.TestCase):
    """Files that are read a part at a time."""

    def test_rows_with_the_same_key_come_together_across_parts(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "runs.csv"
            keys = [1] * 5 + [2] * 7 + [1] * 2
            pd.DataFrame({"run": keys, "value": range(len(keys))}).to_csv(
                file, index=False
            )
            found = list(real._consecutive(file, ["run"], 3))
        self.assertEqual([key for key, _ in found], [(1,), (2,), (1,)])
        self.assertEqual([len(rows) for _, rows in found], [5, 7, 2])
        self.assertEqual(
            [value for _, rows in found for value in rows.value], list(range(14))
        )

    def test_a_clocked_file_is_cut_at_pauses_and_gives_a_limited_number_of_pieces(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "log.csv"
            clock = pd.date_range("2024-01-01", periods=9000, freq="s").to_series()
            clock.iloc[4000:] += pd.Timedelta(hours=1)  # the logger paused
            pd.DataFrame({"when": clock.to_numpy(), "value": np.arange(9000.0)}).to_csv(
                file, index=False
            )
            found = list(real._clocked_pieces(file, "when", 5, 6000, 100))
            few = list(real._clocked_pieces(file, "when", 5, 6000, 1))
        for first, when, frame in found:
            self.assertLessEqual(len(frame), real.MAX_ROWS)
            self.assertEqual(frame.value.iloc[0], first)
            # No piece spans the pause.
            self.assertEqual(when.diff().dt.total_seconds().max(), 1)
        # Every row is in one piece: nothing is lost at the pause or between parts.
        self.assertEqual(sum(len(frame) for _, _, frame in found), 9000)
        self.assertEqual(len(few), 2)  # one per part of the file

    def test_a_turbine_file_that_starts_over_gives_every_moment_once(self):
        clock = pd.date_range("2024-01-01", periods=300, freq="10min")
        power = np.arange(300.0)
        whole = pd.DataFrame(
            {"# Date and time": clock, "Power (kW)": power, "Energy (kWh)": 1.0}
        )
        empty = whole.assign(**{"Power (kW)": np.nan})
        # The export starts over twice; the readings are in one copy of a moment.
        again = pd.concat(
            [whole[:100], empty[:200], whole[100:200], empty, whole[200:]]
        )
        with tempfile.TemporaryDirectory() as folder:
            found = {}
            for name, frame in (("whole", whole), ("again", again)):
                file = Path(folder) / f"{name}.csv"
                file.write_text("# a note\n" + frame.to_csv(index=False))
                with patch.object(real, "TURBINE_CHUNK_ROWS", 64):
                    found[name] = real._turbine_file(file)
        for channels, values in found.values():
            self.assertEqual(channels, ["Power (kW)"])
            np.testing.assert_array_equal(values[:, 0], power)

    def test_a_pickle_that_asks_for_anything_but_a_table_is_refused(self):
        import io
        import pickle  # nosec B403 - the test pickles its own objects

        plain = [{"cycle": 3, "values": [3.1, 3.2]}]
        loaded = real._FrameUnpickler(io.BytesIO(pickle.dumps(plain))).load()
        self.assertEqual(loaded, plain)
        for harmful in (print, Path("somewhere"), [{"timeseries_data": eval}]):
            with self.assertRaisesRegex(pickle.UnpicklingError, "Refused"):
                real._FrameUnpickler(io.BytesIO(pickle.dumps(harmful))).load()


class SpacecraftAndBuildingTests(unittest.TestCase):
    """The sources added on 2026-12-07, on small files of the same layout."""

    def test_spacecraft_channels_give_readings_once_and_no_states(self):
        rng = np.random.default_rng(0)

        def channel(telemetry, columns):
            commands = rng.integers(0, 2, (len(telemetry), columns - 1))
            return np.column_stack([telemetry, commands]).astype(np.float64)

        reading = np.sin(np.arange(300) / 9)
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "smap_msl_telemetry"
            (data / "train").mkdir(parents=True)
            (data / "test").mkdir()
            np.save(data / "train" / "A-1.npy", channel(reading, 25))
            np.save(data / "train" / "A-2.npy", channel(np.arange(300) % 2, 25))
            np.save(data / "test" / "A-3.npy", channel(reading, 25))  # A-1 again
            np.save(data / "test" / "M-1.npy", channel(reading[::-1] * 2, 55))
            found = list(real.spacecraft_telemetry(Path(folder)))
        self.assertEqual(
            [stretch.name for stretch in found], ["smap-A-1-train@0", "msl-M-1-test@0"]
        )
        for stretch, columns in zip(found, (25, 55)):
            self.assertEqual(stretch.outcomes, ("telemetry",))
            self.assertEqual(stretch.values.shape, (300, columns))
            self.assertEqual(len(stretch.channels), columns)

    def test_a_building_is_its_meters_and_the_weather_of_its_site(self):
        clock = pd.date_range("2016-01-01", periods=9000, freq="h")
        hours = np.arange(9000.0)
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "building_data_genome_2"
            data.mkdir()
            pd.DataFrame(
                {"timestamp": clock, "Fox_office_A": hours, "Fox_lodging_B": -hours}
            ).to_csv(data / "electricity_cleaned.csv", index=False)
            pd.DataFrame({"timestamp": clock, "Fox_office_A": hours * 2}).to_csv(
                data / "steam_cleaned.csv", index=False
            )
            weather = pd.DataFrame({"timestamp": clock, "site_id": "Fox"})
            for name in ("airTemperature", "dewTemperature", "windSpeed", "other"):
                weather[name] = hours
            weather.drop(index=range(0, 9000, 500)).to_csv(  # hours without weather
                data / "weather.csv", index=False
            )
            found = list(real.building_meters(Path(folder)))
        self.assertEqual(len(found), 2 * real.BUILDING_PIECES)
        office = [s for s in found if s.name.startswith("Fox_office_A@")]
        self.assertEqual(
            office[0].channels, ["electricity", "steam", *real.BUILDING_WEATHER]
        )
        self.assertEqual(office[0].covariate_only, frozenset(real.BUILDING_WEATHER))
        # The pieces are half the recording apart.
        starts = sorted(int(s.name.split("@")[1]) for s in office)
        self.assertGreater(starts[1] - starts[0], real.MAX_ROWS)
        for stretch in office:
            electricity, steam, air = (
                stretch.values[:, 0],
                stretch.values[:, 1],
                stretch.values[:, 2],
            )
            np.testing.assert_array_equal(steam, electricity * 2)
            # The weather is that of the same hours; a missing hour stays empty.
            np.testing.assert_array_equal(np.isnan(air), electricity % 500 == 0)
            present = np.isfinite(air)
            np.testing.assert_array_equal(air[present], electricity[present])

    def test_satellite_readings_of_a_moment_are_side_by_side_and_cut_at_pauses(self):
        clock = pd.date_range("2022-01-01", periods=600, freq="s", tz="UTC").to_series()
        clock.iloc[300:] += pd.Timedelta(minutes=20)  # between two passes
        slow = pd.date_range("2022-02-01", periods=200, freq="5s", tz="UTC")
        rows = [
            pd.DataFrame(
                {"channel": name, "timestamp": when, "value": value, "sampling": step}
            )
            for name, when, value, step in (
                ("X", clock.to_numpy(), np.arange(600.0), 1),
                ("Y", clock.to_numpy()[:450], -np.arange(450.0), 1),
                ("X", slow, np.arange(200.0) * 3, 5),
            )
        ]
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "opssat_ad").mkdir()
            file = Path(folder) / "opssat_ad" / "segments.csv"
            pd.concat(rows).assign(label="x", segment=1).to_csv(file, index=False)
            found = list(real.ops_sat(Path(folder)))
        self.assertEqual(
            [(s.name, s.channels, len(s.values)) for s in found],
            [
                ("every-1s@0", ["X", "Y"], 300),
                ("every-1s@300", ["X", "Y"], 300),
                ("every-5s@0", ["X"], 200),
            ],
        )
        second = found[1].values
        np.testing.assert_array_equal(second[:, 0], np.arange(300.0, 600.0))
        np.testing.assert_array_equal(second[:150, 1], -np.arange(300.0, 450.0))
        self.assertTrue(np.isnan(second[150:, 1]).all())

    def test_mars_express_reads_power_lines_with_sunlight_and_pointing(self):
        rows = 500
        clock = 1_219_363_260_000 + np.arange(rows) * real.MEX_STEP_MS
        clock[300:] += 3_600_000  # an hour without rows
        table = pd.DataFrame(
            {
                "ut_ms": clock,
                "panels [J/m2]@influx": np.arange(rows) * 2.0,
                "panels-sum1 [J/m2]@influx_sum": "?",
                "EARTH []@ftl": np.arange(rows) % 2,
                "AAAAF01A3 [min]@dmop": 1440,
                "distance_sun_mars [au]@lt": 1.5,
                "NPWD2372": np.arange(rows) * 1.0,
                "NPWD2401": ["?" if i % 50 == 0 else i * 3.0 for i in range(rows)],
            }
        )
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "mars_express_power").mkdir()
            table.to_csv(Path(folder) / "mars_express_power" / "data5.csv", index=False)
            found = list(real.mars_express(Path(folder)))
        self.assertEqual(
            [(s.name, len(s.values)) for s in found], [("mex@0", 300), ("mex@300", 200)]
        )
        for stretch in found:
            self.assertEqual(
                stretch.channels, ["panels", "EARTH", "NPWD2372", "NPWD2401"]
            )
            self.assertEqual(stretch.covariate_only, frozenset({"panels", "EARTH"}))
        second = found[1].values
        np.testing.assert_array_equal(second[:, 2], np.arange(300.0, 500.0))
        np.testing.assert_array_equal(second[:, 0], second[:, 2] * 2)
        np.testing.assert_array_equal(np.isnan(second[:, 3]), second[:, 2] % 50 == 0)

    def test_each_run_of_the_milling_robot_is_a_stretch_of_its_own(self):
        time = np.arange(300) / 1000
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "robotic_milling_vibration"
            data.mkdir()
            milling = pd.DataFrame(
                {
                    "Time (sec)": time,
                    "X No Feedback": np.arange(300.0),
                    "Z No Feedback": -np.arange(300.0),
                    "X Feedback": np.arange(300.0) / 2,
                    "Z Feedback": np.arange(300.0) / 4,
                }
            )
            # The publisher's files end in rows without values.
            milling = pd.concat([milling, milling.iloc[:50] * np.nan])
            milling.to_csv(data / "Figure 11a Milling Position 1.csv", index=False)
            (data / "Figure 7a Offset Mass 480 RPM.csv").write_text(
                "Time (sec),No Feedback,Time (sec),Feedback\n"
                + "\n".join(f"{t},{i},{t},{i * 2}" for i, t in enumerate(time)),
                encoding="utf-8",
            )
            milling.to_csv(data / "Figure 13a CMM Position 1.csv", index=False)
            milling.to_csv(data / "Figure 4 FRF Data.csv", index=False)
            found = list(real.robot_milling(Path(folder)))
        self.assertEqual(
            [(s.name, s.channels, s.values.shape) for s in found],
            [
                ("figure-11a-position-1-no-feedback@0", ["X", "Z"], (300, 2)),
                ("figure-11a-position-1-feedback@0", ["X", "Z"], (300, 2)),
                ("figure-7a-no-feedback@0", ["vibration"], (300, 1)),
                ("figure-7a-feedback@0", ["vibration"], (300, 1)),
            ],
        )
        np.testing.assert_array_equal(found[1].values[:, 1], np.arange(300.0) / 4)
        np.testing.assert_array_equal(found[3].values[:, 0], np.arange(300.0) * 2)

    def test_a_power_transistor_is_read_as_recorded_and_cycle_by_cycle(self):
        from scipy.io import savemat

        cycles = 400
        thermal_time = np.arange(cycles * 16) * 0.5
        electric_time = np.arange(cycles * 400) * 0.02
        number = electric_time // 8
        on = electric_time % 8 < 6
        current = np.where(on, 35.0, 0.0)
        voltage = np.where(on, 2.2 + number * 1e-3, 0.0)
        voltage[5::4000] = 9.0  # an isolated spike in every tenth cycle
        junction = 150 + (thermal_time % 8) * 5 + (thermal_time // 8) * 0.01
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "upc_igbt_power_cycling"
            data.mkdir()
            savemat(
                data / "DUT1.mat",
                {
                    "DUT1": {
                        "Electric": {
                            "Vce": voltage,
                            "Ic": current,
                            "E_time": electric_time,
                            "Pce": voltage * current,
                        },
                        "Thermal": {
                            "Tj": junction,
                            "Tc": junction - 40,
                            "Tamb": np.full(len(thermal_time), 20.0),
                            "T_time": thermal_time,
                            "Rth_jc": np.full(len(thermal_time), 0.8),
                        },
                    }
                },
            )
            with (
                patch.object(real, "IGBT_THERMAL_PIECES", 2),
                patch.object(real, "IGBT_ELECTRIC_PIECES", 3),
            ):
                found = list(real.igbt_power_cycling(Path(folder)))
        kinds = [s.name.split("@")[0] for s in found]
        self.assertEqual(
            kinds,
            ["DUT1/thermal"] * 2 + ["DUT1/electric"] * 3 + ["DUT1/cycles"],
        )
        self.assertEqual(found[0].covariate_only, frozenset({"ambient temperature"}))
        per_cycle = found[-1]
        self.assertEqual(per_cycle.values.shape, (cycles - 2, 7))
        column = per_cycle.channels.index
        # Row 0 is the second cycle: the first and the last are left out.
        np.testing.assert_allclose(
            per_cycle.values[:, column("voltage while conducting")],
            2.2 + np.arange(1, cycles - 1) * 1e-3,
        )
        np.testing.assert_allclose(
            per_cycle.values[:, column("highest junction temperature")],
            150 + 7.5 * 5 + np.arange(1, cycles - 1) * 0.01,
        )
        np.testing.assert_allclose(
            per_cycle.values[:, column("current while conducting")], 35.0
        )

    def test_a_bearing_is_its_temperatures_with_load_and_speed_beside_them(self):
        rows = 400
        clock = pd.date_range(
            "2021-10-19 08:00:00", periods=rows, freq="12s"
        ).to_series()
        clock.iloc[250:] += pd.Timedelta(minutes=30)  # the rig stood still
        stamps = clock.dt.strftime("%d-%b-%Y %H:%M:%S").to_numpy()
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "paderborn_bearing_run_to_failure"
            data.mkdir()
            pd.DataFrame(
                {
                    "Time": stamps,
                    "Mean Abs. Temp. T1 / \u00b0C": np.arange(rows) * 0.1 + 20,
                    "Mean Abs. Temp. T2 / \u00b0C": np.arange(rows) * 0.2 + 20,
                    "Mean Room Temp. / \u00b0C": 21.0,
                }
            ).to_csv(data / "B01_meanTemperatures.csv", index=False, encoding="utf-8")
            pd.DataFrame(
                {
                    "Time": stamps,
                    "setDynLoad / N": 0.0,
                    "peak_dynLoad / N": np.arange(rows) * 1.0,
                    "setStatLoad / N": 2500.0,
                    "meanAbs_statLoad / N": np.arange(rows) * 2.0,
                    "setSpeed / rpm": 750.0,
                    "meanAbs_speed / rpm": np.arange(rows) * 3.0,
                }
            ).to_csv(data / "B01_operatingConditions.csv", index=False)
            # A bearing whose two files do not belong together is left out.
            pd.DataFrame({"Time": stamps[:200], "a": 1.0, "b": 2.0, "c": 3.0}).to_csv(
                data / "B02_meanTemperatures.csv", index=False
            )
            pd.read_csv(data / "B01_operatingConditions.csv").to_csv(
                data / "B02_operatingConditions.csv", index=False
            )
            found = list(real.paderborn_bearing(Path(folder)))
        self.assertEqual(
            [(s.name, s.values.shape) for s in found],
            [("B01@0", (250, 9)), ("B01@250", (150, 9))],
        )
        self.assertEqual(
            found[0].channels[:2], ["bearing temperature 1", "bearing temperature 2"]
        )
        self.assertEqual(found[0].covariate_only, frozenset(found[0].channels[2:]))
        np.testing.assert_allclose(
            found[1].values[:, 1], np.arange(250, 400) * 0.2 + 20
        )
        np.testing.assert_array_equal(found[1].values[:, 8], np.arange(250, 400) * 3.0)

    def test_the_milling_machine_is_cut_where_its_clock_jumps(self):
        rows = 500
        clock = pd.date_range("2024-03-12 08:00:00", periods=rows, freq="s").to_series()
        clock.iloc[300:] += pd.Timedelta(hours=2)  # the machine was off
        clock.iloc[450:] += pd.Timedelta(
            seconds=30
        )  # a short stop; the 50 rows after it are too few to keep
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "thws_cnc_changeovers"
            data.mkdir()
            pd.DataFrame(
                {
                    "time": clock.dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
                    "Door_open": 0,
                    "X-axis_feed": np.arange(rows) * 1.0,
                    "X-axis_position_MCS": np.arange(rows) * 2.0,
                    "X-axis_position_WCS": np.arange(rows) * 3.0,
                    "X-axis_position_error": np.arange(rows) * 4.0,
                    "Spindle_position_error": np.arange(rows) * 5.0,
                    "Spindle_speed": np.arange(rows) * 6.0,
                    "Spindle_smoothed_torque": np.arange(rows) * 7.0,
                    "Z_Axis_Motor_temperature": np.arange(rows) * 8.0,
                    "Cycle_time_program": np.arange(rows) * 9.0,
                    "Tool_ID": "T1",
                    "Label_01": 1,
                }
            ).to_csv(data / "data_v1_0_1.csv")
            found = list(real.cnc_changeovers(Path(folder)))
        self.assertEqual(
            [(s.name, len(s.values)) for s in found],
            [("rows@0", 300), ("rows@300", 150)],
        )
        self.assertEqual(
            found[0].channels,
            [
                "X-axis_feed",
                "X-axis_position_error",
                "Spindle_speed",
                "Spindle_smoothed_torque",
                "Z_Axis_Motor_temperature",
                "X-axis_position_MCS",
            ],
        )
        self.assertEqual(found[0].covariate_only, frozenset({"X-axis_position_MCS"}))
        np.testing.assert_array_equal(found[1].values[:, 2], np.arange(300, 450) * 6.0)

    def test_a_worn_tool_is_read_run_by_run_and_over_its_life(self):
        import h5py

        def run_file(folder, run, minutes, wear):
            name = f"M2T4R{run}C{minutes}VB{wear}.h5"
            with h5py.File(folder / name, "w") as content:
                drives = content.create_group("signals_machine")
                rows = np.arange(400, dtype=np.float32)[None]
                drives["time_machine"] = rows * 0.002
                drives["torque_spindle"] = rows * 0 + run + np.sin(rows)
                drives["force_axis_x"] = rows * 2.0
                drives["position_control_deviation_axis_x"] = np.sin(rows) * run
                drives["tool_position_y"] = rows * 0.25
                forces = content.create_group("signals_sensor")
                fast = np.arange(2000, dtype=np.float32)[None]
                forces["time_sensor"] = fast * 0.00004
                forces["force_sensor_x"] = fast * 1.0
                forces["force_sensor_y"] = fast * 0 + 10.0 * run

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(real, "HANNOVER_RUNS", 2),
            patch.object(real, "HANNOVER_FORCE_RUNS", 1),
        ):
            data = Path(folder) / "hannover_milling_tool_wear"
            data.mkdir()
            for run, minutes, wear in ((1, 11, 3), (2, 15, 3), (4, 23, 5), (5, 27, 6)):
                run_file(data, run, minutes, wear)
            (data / "filelist.csv").write_text("filename", encoding="utf-8")
            (data / "M2T4R3 copy.h5").write_text("not a run", encoding="utf-8")
            found = list(real.hannover_milling(Path(folder)))
        self.assertEqual(
            [(s.name, s.values.shape) for s in found],
            [
                ("M2T4/R1/drives", (400, 4)),
                ("M2T4/R1/forces@0", (1200, 2)),
                ("M2T4/R5/drives", (400, 4)),
                ("M2T4/runs", (5, 9)),
            ],
        )
        self.assertEqual(
            found[0].channels,
            [
                "force axis x",
                "position control deviation axis x",
                "tool position y",
                "torque spindle",
            ],
        )
        self.assertEqual(found[0].covariate_only, frozenset({"tool position y"}))
        np.testing.assert_array_equal(found[0].values[:, 2], np.arange(400) * 0.25)
        # The cutting forces are read from the part in which the tool cuts.
        np.testing.assert_array_equal(found[1].values[:, 0], np.arange(400, 1600))
        life = found[3]
        self.assertEqual(
            life.channels,
            [
                "flank wear",
                "force axis x mean",
                "position control deviation axis x spread",
                "torque spindle mean",
                "force sensor x mean",
                "force sensor x spread",
                "force sensor y mean",
                "force sensor y spread",
                "tool contact time",
            ],
        )
        self.assertEqual(life.covariate_only, frozenset({"tool contact time"}))
        column = dict(zip(life.channels, life.values.T))
        np.testing.assert_array_equal(column["flank wear"][[0, 1, 3, 4]], [3, 3, 5, 6])
        np.testing.assert_array_equal(
            column["tool contact time"][[0, 1, 3, 4]], [11, 15, 23, 27]
        )
        self.assertTrue(np.isnan(life.values[2]).all())  # run 3 has no file
        # Rows 100 to 299 of the drives, rows 500 to 1,499 of the forces.
        np.testing.assert_allclose(column["force axis x mean"][0], 399.0)
        np.testing.assert_allclose(column["force sensor x mean"][4], 999.5)
        np.testing.assert_allclose(column["force sensor y mean"][[0, 4]], [10, 50])
        np.testing.assert_allclose(column["force sensor y spread"][0], 0.0)
        spread = column["position control deviation axis x spread"]
        np.testing.assert_allclose(spread[4], 5 * spread[0], rtol=1e-5)

    def test_the_channels_of_a_mission_are_put_on_even_grids(self):
        import io
        import pickle  # nosec B403 - the test pickles its own tables
        import zipfile

        fast = pd.date_range("2000-01-01", periods=60_000, freq="10s").to_series()
        fast.iloc[30_000:] += pd.Timedelta(seconds=4)  # the readings do not come evenly
        slow = pd.date_range("2000-01-01", periods=2_000, freq="5min")
        channels = {
            "channel_1": (fast.to_numpy(), np.arange(60_000.0)),
            "channel_2": (fast.to_numpy(), np.arange(60_000) // 7 % 2),  # a state
            "channel_3": (slow, np.arange(2_000.0)),
            "channel_4": (slow, np.array(["on", "off"] * 1_000)),  # words
        }
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "esa_anomaly_dataset").mkdir()
            archive = Path(folder) / "esa_anomaly_dataset" / "ESA-Mission1.zip"
            with zipfile.ZipFile(archive, "w") as outer:
                for name, (when, values) in channels.items():
                    if values.dtype.kind == "f":
                        values = values.astype(np.float32)
                    frame = pd.DataFrame(
                        {name: values}, index=pd.DatetimeIndex(when, name="datetime")
                    )
                    packed, pickled = io.BytesIO(), io.BytesIO()
                    frame.to_pickle(pickled)
                    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as inner:
                        inner.writestr(name, pickled.getvalue())
                    outer.writestr(
                        f"ESA-Mission1/channels/{name}.zip", packed.getvalue()
                    )
                outer.writestr("ESA-Mission1/labels.csv", "not read")
            # The publisher's files are of an older pandas, whose names the
            # reader lets through; this pandas writes other names, so the
            # test's own tables are read with the plain loader.
            with patch.object(real, "_FrameUnpickler", pickle.Unpickler):
                found = list(real.esa_missions(Path(folder)))
        fine = [s for s in found if s.name.startswith("mission1-every-30s@")]
        coarse = [s for s in found if s.name.startswith("mission1-every-600s@")]
        # Seven days: ten pieces of half minutes, one of ten minutes, and too
        # few rows of three hours.
        self.assertEqual((len(fine), len(coarse), len(found)), (10, 1, 11))
        for stretch in found:
            self.assertEqual(stretch.covariate_only, frozenset({"channel_2"}))
        # A channel is on a grid if it is read at least that often.
        self.assertEqual(fine[0].channels, ["channel_1", "channel_2"])
        self.assertEqual(coarse[0].channels, ["channel_1", "channel_2", "channel_3"])
        # Half a minute holds three readings: their mean, and the state's last.
        first = fine[0].values
        np.testing.assert_array_equal(first[:5, 0], [2.0, 5.0, 8.0, 11.0, 14.0])
        np.testing.assert_array_equal(
            first[:5, 1], np.array([3, 6, 9, 12, 15]) // 7 % 2
        )
        # Ten minutes hold two readings of the slow channel.
        np.testing.assert_array_equal(coarse[0].values[:3, 2], [1.5, 3.5, 5.5])
        # After the clock slipped by four seconds, still three readings a row.
        self.assertFalse(any(np.isnan(s.values).any() for s in found))
        self.assertTrue(
            (np.diff(np.concatenate([s.values[:, 0] for s in fine])) > 0).all()
        )


class AddedOnDecember13Tests(unittest.TestCase):
    """Readers of the collection real_add_v2, on small files of the publishers' formats."""

    def test_a_log_written_on_change_holds_its_reading_until_a_long_silence(self):
        clock = np.array([0, 1, 2, 10, 11, 100, 101, 102], dtype=float)
        values = np.arange(8, dtype=float).reshape(-1, 1)
        grid, edges = real._held_grid(clock, values, 1, 20)
        # Seconds 3 to 9 hold the reading of second 2; 89 silent seconds end the stretch.
        self.assertEqual(edges, [0, 12, 15])
        np.testing.assert_array_equal(
            grid[:12, 0], [0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 4]
        )
        np.testing.assert_array_equal(grid[12:, 0], [5, 6, 7])

    def test_screw_driving_joins_the_steps_of_a_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "screw_driving"
            folder.mkdir()
            runs = []
            for n in range(3):
                steps = [
                    {
                        "graph": {
                            "torque values": [0.1 * k for k in range(150)],
                            "angle values": list(range(150)),
                            "gradient values": [0] * 150,
                        }
                    },
                    {
                        "graph": {
                            "torque values": [1.0] * 50,
                            "angle values": list(range(150, 200)),
                        }
                    },
                ]
                runs.append(
                    (f"json/001/Ch_{n}.json", json.dumps({"tightening steps": steps}))
                )
            with zipfile.ZipFile(folder / "s01_trial.zip", "w") as archive:
                for name, text in runs:
                    archive.writestr(name, text)
                archive.writestr("labels.csv", "run_id\n")
            found = list(real.screw_driving(Path(temporary)))
        self.assertEqual(len(found), 3)
        self.assertEqual(found[0].channels, ["torque", "angle"])
        self.assertEqual(found[0].values.shape, (200, 2))
        np.testing.assert_array_equal(found[0].values[:, 1], np.arange(200))

    def test_a_supercapacitor_curve_is_one_grid_of_about_the_set_length(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "supercap_discharge"
            folder.mkdir()
            clock = np.round(np.arange(0, 100, 0.01), 2)
            curve = "\n".join(f"{t},{3 - 0.02 * t},0" for t in clock)
            text = f"Signal Name,Original\nholding_voltage,3.0\ncapacitance,25\n\n\ntime,value,derivative\n{curve}\n"
            with zipfile.ZipFile(folder / "set.zip", "w") as archive:
                archive.writestr("set/25F/Maker/C_A2_DUT1.csv", text)
                archive.writestr("set/README.md", "not a curve")
            with patch.object(real, "SUPERCAP_ROWS", 500):
                (found,) = list(real.supercap_discharge(Path(temporary)))
        self.assertEqual(found.channels, ["voltage"])
        self.assertTrue(490 <= len(found.values) <= 501)
        self.assertAlmostEqual(found.values[0, 0], 3.0 - 0.02 * 0.095, places=6)

    def test_the_milling_currents_are_kept_on_their_own_clock(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "rzeszow_milling" / "cycles"
            folder.mkdir(parents=True)
            rows = 60_000
            frame = {
                name: np.sin(np.arange(rows) / 50.0)
                for name in (
                    "Accelerometer - Spindle +Y",
                    "Accelerometer - Spindle -Z",
                    "Accelerometer - Spindle -X",
                    "Accelerometer - X Driving axle +Z",
                    "Accelerometer - X Driving axle -X",
                    "Accelerometer - Y Driving axle +Z",
                    "Accelerometer - Y Driving axle +Y",
                    "Accelerometer - Y Driving axle -X",
                )
            }
            clock = np.full(rows, np.nan)
            clock[:30_000] = (
                np.arange(30_000) * 2.0
            )  # the currents end before the vibration
            frame["Timestamps - Current"] = clock
            for k, name in enumerate(
                (
                    "Current - Spindle L1",
                    "Current - Driving axle X L1",
                    "Current - Driving axle Y L1",
                    "Current - Driving axle Z L1",
                )
            ):
                values = np.full(rows, np.nan)
                values[:30_000] = np.repeat(np.arange(300) + k, 100)
                frame[name] = values
            pd.DataFrame(frame).astype(np.float32).to_parquet(
                folder / "P001_F01_C1.parquet"
            )
            found = list(real.rzeszow_milling(Path(temporary)))
        vibration = [
            s
            for s in found
            if s.name.endswith("/vibration@0") or "/vibration@" in s.name
        ]
        (currents,) = [s for s in found if s.name.endswith("/current")]
        self.assertEqual(len(vibration), real.RZESZOW_VIBRATION_PIECES)
        self.assertEqual(currents.values.shape, (300, 4))
        np.testing.assert_array_equal(currents.values[:, 0], np.arange(300))

    def test_cfrp_tubes_pair_peaks_with_valleys_and_keep_the_load_as_a_covariate(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "cfrp_tube_fatigue"
            folder.mkdir()
            cycles = 1000
            rows = []
            for k in range(cycles):
                rows.append(
                    f"{0.5 + 0.001 * k}\t{2 * k}\t5.0\t{0.1 * k}"
                )  # peak: displacement creeps up
                rows.append(f"{-0.1}\t{2 * k + 1}\t-0.5\t{0.1 * k + 0.05}")  # valley
            text = (
                "MTS793|MPT|PLK\n\nData Acquisition\t\tMultiaxial Fatigue\n"
                "Axial Displacement\tAxial Count\tAxial Force\tTime\nmm\tsegments\tkN\tSec\n"
                + "\n".join(rows)
                + "\n"
            )
            (folder / "R05_1_45_1pp.dat").write_text(text, encoding="latin-1")
            snapshot = (
                "MTS793|MPT|PLK\n\nCyclic Acquisition\t\tMultiaxial fatigue\n"
                "Axial Displacement\tAxial Force\tAxial Count\tTime\nmm\tkN\tsegments\tSec\n"
                + "\n".join(
                    f"{np.sin(k / 5):.4f}\t{5 * np.sin(k / 5):.4f}\t2998\t{k / 100}"
                    for k in range(300)
                )
                + "\n"
            )
            (folder / "R05_1_45_1.dat").write_text(snapshot, encoding="latin-1")
            (folder / "R05_1_45_3.dat").write_text(
                "MTS793|MPT|PLK\n", encoding="latin-1"
            )  # an empty export
            with (
                patch.object(real, "CFRP_TUBE_PIECES", 1),
                patch.object(real, "CFRP_TUBE_CYCLES", 10),
            ):
                found = {s.name: s for s in real.cfrp_tube_fatigue(Path(temporary))}
        self.assertEqual(
            sorted(found),
            ["R05_1_45_1", "R05_1_45_1pp/by_cycles", "R05_1_45_1pp/cycles@0"],
        )
        cycles_view = found["R05_1_45_1pp/cycles@0"]
        self.assertEqual(
            cycles_view.channels[:2],
            ["axial displacement, peak", "axial displacement, valley"],
        )
        self.assertIn("axial force, peak", cycles_view.covariate_only)
        np.testing.assert_allclose(cycles_view.values[:3, 0], [0.5, 0.501, 0.502])
        self.assertEqual(found["R05_1_45_1pp/by_cycles"].values.shape, (100, 4))
        self.assertEqual(found["R05_1_45_1"].covariate_only, frozenset({"axial force"}))

    def test_steel_beams_keep_the_places_whose_strain_changed_most(self):
        import h5py

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "steel_fatigue_dfos"
            folder.mkdir()
            with h5py.File(folder / "SpecimenB1_dfos_fatigue.h5", "w") as data:
                for hold in range(5):
                    strain = np.zeros((29, 40))
                    strain[:, 10] = 100.0 * hold  # grows the most
                    strain[:, 11] = 99.0 * hold  # its neighbour: left out
                    strain[:, 30] = 50.0 * hold
                    strain[:, 2] = np.nan
                    data[f"measurement_cycle_{hold:05d}/strain_upper_load"] = strain
                    data[f"measurement_cycle_{hold:05d}/strain_lower_load"] = strain[
                        :19
                    ]
            with patch.object(real, "DFOS_POINTS", 2):
                (found,) = list(real.steel_fatigue_dfos(Path(temporary)))
        self.assertEqual(found.name, "SpecimenB1")
        self.assertEqual(found.channels, ["strain at place 10", "strain at place 30"])
        self.assertEqual(found.values.shape, (145, 2))


if __name__ == "__main__":
    unittest.main()
