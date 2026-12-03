"""Real recorded series as tables of the generators' shape."""

import json
import sys
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
