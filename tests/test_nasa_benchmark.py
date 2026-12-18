"""Stage 14: the standard table format, the cases and the scores (no raw data needed)."""

import importlib.util
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "14_nasa_benchmark"))

import classical_models
import nasa_cases
import nasa_scoring
import nasa_tables
from nasa_sources import (
    CONTINUOUS,
    WAVEFORM,
    Table,
    burst_statistics,
    evenly,
    lap_joint_cracks,
    regrid,
    satellite_power,
    turbofan_flights,
)


def table(rows=5000, columns=8, name="t", unit="u", kind=CONTINUOUS, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(rows, columns)).cumsum(axis=0).astype(np.float32)
    names = [f"s{i}" for i in range(columns)]
    return Table("demo", name, kind, unit, names, values, "1 s", "demo.mat")


def load_npz(path):
    """The arrays of an .npz file, with the file closed again (Windows)."""
    with np.load(path) as saved:
        return dict(saved)


class Sources(unittest.TestCase):
    def test_regrid_averages_fills_and_cuts(self):
        # Two rows per second for 10 s, a pause of a minute, then one row per 2 s.
        time = np.concatenate([np.arange(0, 10, 0.5), 70 + np.arange(0, 20, 2.0)])
        parts = list(regrid(time, time[:, None], 1.0, max_gap=5.0))
        self.assertEqual([len(p) for p in parts], [10, 19])
        np.testing.assert_allclose(parts[0][:, 0], np.arange(10) + 0.25)
        # Steps without a row are interpolated, so the series stays a line.
        self.assertTrue(np.all(np.diff(parts[1][:, 0]) > 0))
        self.assertTrue(np.isfinite(parts[1]).all())

    def test_regrid_drops_rows_that_go_back_in_time_or_are_missing(self):
        time = np.array([0.0, 1, 2, 1.5, 3, 4, 5])
        values = np.array([0.0, 1, 2, 99, 3, np.nan, 5])
        (part,) = regrid(time, values, 1.0)
        np.testing.assert_allclose(part[:, 0], [0, 1, 2, 3, 4, 5])

    def test_burst_statistics(self):
        rms, kurtosis = burst_statistics(np.array([[3.0, 1], [-3, 1], [3, 1], [-3, 1]]))
        np.testing.assert_allclose(rms, [3, 1])
        self.assertAlmostEqual(kurtosis[0], 1.0)
        self.assertTrue(np.isnan(kurtosis[1]))

    def test_evenly_keeps_first_and_last(self):
        self.assertEqual(evenly(range(10), 3), [0, 4, 9])
        self.assertEqual(evenly(range(2), 5), [0, 1])

    @unittest.skipUnless(importlib.util.find_spec("h5py"), "needs h5py")
    def test_satellite_power_joins_steps_and_cuts_the_log_into_tables(self):
        from scipy.io import savemat

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "raw"
            download = root / "16. Small Satellite Power Simulation"
            download.mkdir(parents=True)
            # 50 steps of 61 one-second points, 3 s apart: 3,198 s in all.
            steps = np.empty(
                50,
                dtype=[(n, "O") for n in ("time", "voltage", "current", "temperature")],
            )
            for number in range(50):
                time = number * 64.0 + np.arange(61.0)
                steps[number] = (
                    time,
                    8 + time / 1e4,
                    np.full(61, number % 2),
                    np.zeros(61),
                )
            mat = Path(folder) / "PK31.mat"
            savemat(mat, {"data": {"name": "PK31", "step": steps}})
            with zipfile.ZipFile(download / "16.zip", "w") as archive:
                archive.write(
                    mat, "16. Small Satellite Power Simulation Data Set/PK31.mat"
                )
            tables = list(satellite_power(root, {"satellite_hours_per_table": 0.5}))
        self.assertEqual([t.name for t in tables], ["PK31_01", "PK31_02"])
        self.assertEqual([len(t.values) for t in tables], [1800, 3197 - 1800])
        self.assertEqual(tables[0].columns, ["voltage", "current"])
        self.assertEqual(tables[0].step, "1 s")
        # The pause between two steps is filled in on the line between them.
        np.testing.assert_allclose(
            tables[0].values[:200, 0], 8 + np.arange(200) / 1e4, atol=1e-9
        )

    def test_lap_joint_cracks_reads_first_repetitions_of_every_quirk(self):
        rows = 4000
        received = np.sin(np.arange(rows) / 7)

        def capture(stamps, ending):
            lines = ["time,ch1,ch2"] + [
                f"{t},{0.04 * (k % 3)},{received[k]:.6f}" for k, t in enumerate(stamps)
            ]
            return ending.join(lines).encode()

        exact = [f"{k * 5e-8:.2E}" for k in range(rows)]
        missing = [("NA" if 1500 <= k < 1538 else s) for k, s in enumerate(exact)]
        rounded = [f"{round(k * 5e-8, 7):.2E}" for k in range(rows)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "raw"
            download = root / "18. Fatigue Crack Growth in Aluminum Lap Joint"
            download.mkdir(parents=True)
            base = "PHMDC2019_Data/training"
            with zipfile.ZipFile(download / "PHMDC2019_Data.zip", "w") as archive:
                archive.writestr(
                    f"{base}/T3/14000/signal_1.csv", capture(missing, "\r")
                )
                archive.writestr(f"{base}/T3/14000/signal_2.csv", capture(exact, "\n"))
                archive.writestr(
                    f"{base}/T6/55000/signal_1.csv", capture(rounded, "\r\n")
                )
                archive.writestr(f"{base}/T6/Description_T6.xlsx", b"")
            tables = list(lap_joint_cracks(root, {}))
        self.assertEqual([t.name for t in tables], ["T3_cycle014000", "T6_cycle055000"])
        for found in tables:
            self.assertEqual(found.kind, WAVEFORM)
            self.assertEqual(found.step, "5e-08 s")
            self.assertEqual(found.values.shape, (rows, 2))
            np.testing.assert_allclose(found.values[:, 1], received, atol=1e-6)
        self.assertEqual([t.unit for t in tables], ["T3", "T6"])

    def test_turbofan_flights_reads_measured_sensors_of_chosen_flights(self):
        import h5py

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "raw"
            download = root / "17. Turbofan Engine Degradation Simulation Data Set 2"
            download.mkdir(parents=True)
            # Engine 3 flies 5 flights of 10 + flight rows, engine 7 flies 2;
            # every value holds its row number, so rows can be traced.
            labels = [(3, f) for f in range(1, 6) for _ in range(10 + f)]
            labels += [(7, f) for f in (1, 2) for _ in range(4)]
            labels = np.array([(e, f, 1, 0) for e, f in labels], dtype=float)
            row = np.arange(len(labels), dtype=float)[:, None]
            h5 = Path(folder) / "N-CMAPSS_DS99.h5"
            with h5py.File(h5, "w") as file:
                file["A_var"] = np.array([b"unit", b"cycle", b"Fc", b"hs"])
                file["W_var"] = np.array([b"alt", b"Mach"])
                file["X_s_var"] = np.array([b"T24", b"Nf", b"Wf"])
                for split in ("dev", "test"):
                    file[f"A_{split}"] = labels
                    file[f"W_{split}"] = np.hstack([row, -row])
                    file[f"X_s_{split}"] = np.hstack([row, 2 * row, 3 * row])
                    file[f"X_v_{split}"] = row  # a virtual sensor: left out
            with zipfile.ZipFile(download / "data_set.zip", "w") as archive:
                archive.write(h5, "data_set/N-CMAPSS_DS99.h5")
            work = Path(folder) / "work"
            options = {"work": str(work), "ncmapss_flights_per_engine": 3}
            tables = list(turbofan_flights(root, options))
            # Nothing is left behind of the unpacked file.
            self.assertEqual(list(work.rglob("*.h5")), [])
        names = [t.name for t in tables]
        self.assertEqual(
            names[:5],
            [
                "DS99_dev_engine03_flight001",
                "DS99_dev_engine03_flight003",
                "DS99_dev_engine03_flight005",
                "DS99_dev_engine07_flight001",
                "DS99_dev_engine07_flight002",
            ],
        )
        self.assertEqual(len(tables), 10)
        third = tables[1]
        self.assertEqual(third.columns, ["alt", "Mach", "T24", "Nf", "Wf"])
        # Flight 3 of engine 3 is rows 23 to 35.
        np.testing.assert_array_equal(third.values[:, 0], np.arange(23, 36))
        np.testing.assert_array_equal(third.values[:, 4], 3 * np.arange(23, 36))
        self.assertEqual((third.kind, third.step), (CONTINUOUS, "1 s"))


class Tables(unittest.TestCase):
    def test_clean_drops_repeated_columns_and_cuts_at_missing_rows(self):
        raw = table(rows=600, columns=3)
        raw.values = np.column_stack([raw.values, raw.values[:, 0]])
        raw.columns = [*raw.columns, "copy_of_s0"]
        raw.values[300, 1] = np.nan
        raw.values[590:, 2] = np.inf
        parts = list(nasa_tables.clean(raw, 176))
        self.assertEqual([p.name for p in parts], ["t_a", "t_b"])
        self.assertEqual([len(p.values) for p in parts], [300, 289])
        self.assertEqual(parts[0].columns, ["s0", "s1", "s2"])
        self.assertTrue(all(np.isfinite(p.values).all() for p in parts))

    def test_tables_survive_the_file(self):
        first, second = table(300, 2, "a"), table(200, 5, "b", seed=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.parquet"
            with pq.ParquetWriter(path, nasa_tables.SCHEMA) as writer:
                for item in (first, second):
                    writer.write_table(nasa_tables.as_row(item))
            read = list(nasa_tables.read_tables(path))
        self.assertEqual([t.name for t in read], ["a", "b"])
        for before, after in zip((first, second), read):
            np.testing.assert_array_equal(before.values, after.values)
            self.assertEqual(before.columns, after.columns)

    def test_settings_reject_unknown_names_and_long_contexts(self):
        self.assertEqual(nasa_tables.settings({})["horizon"], 112)
        with self.assertRaises(ValueError):
            nasa_tables.settings({"nasa_benchmark": {"horizons": 5}})
        with self.assertRaises(ValueError):
            nasa_tables.settings({"nasa_benchmark": {"context_lengths": [4096]}})
        with self.assertRaises(ValueError):
            nasa_tables.settings({"nasa_benchmark": {"covariates": {"count": 6}}})


class Cases(unittest.TestCase):
    options = nasa_tables.settings({})

    def test_windows_do_not_overlap_and_use_every_length(self):
        for rows in (176, 240, 1000, 9000, 20000, 500000):
            rng = np.random.default_rng(rows)
            windows = nasa_cases.plan_windows(rows, self.options, rng)
            self.assertTrue(windows)
            end = 0
            for start, length in sorted(windows):
                self.assertGreaterEqual(start, end)
                end = start + length + 112
            self.assertLessEqual(end, rows)
            self.assertLessEqual(len(windows), self.options["max_windows_per_table"])
        lengths = {n for _, n in nasa_cases.plan_windows(20000, self.options, rng)}
        self.assertEqual(lengths, {128, 256, 512, 1024, 2048})
        # A short table falls back to the short context; a shorter one gives nothing.
        self.assertEqual(nasa_cases.plan_windows(176, self.options, rng)[0][1], 64)
        self.assertEqual(nasa_cases.plan_windows(175, self.options, rng), [])

    def test_adding_a_dataset_keeps_the_prepared_cases(self):
        import dataclasses
        import json

        def quiet(*_):
            pass

        def config(datasets, **extra):
            return {"demo": {"datasets": datasets, **extra}}

        with tempfile.TemporaryDirectory() as folder:
            benchmark = dataclasses.replace(
                nasa_tables.NASA,
                section="demo",
                defaults={
                    **nasa_tables.DEFAULTS,
                    "processed": folder,
                    "datasets": ["one", "two"],
                },
                readers={"one": (None, None), "two": (None, None)},
            )
            options = nasa_tables.settings({}, benchmark)
            for seed, dataset in enumerate(("one", "two")):
                path = nasa_tables.tables_path(options, dataset)
                path.parent.mkdir(parents=True, exist_ok=True)
                with pq.ParquetWriter(path, nasa_tables.SCHEMA) as writer:
                    for number in range(3):
                        item = table(3000, 4, f"t{number}", seed=10 * seed + number)
                        item.dataset = dataset
                        writer.write_table(nasa_tables.as_row(item))
            catalog = {"datasets": {"one": {}, "two": {}}}
            (Path(folder) / nasa_tables.CATALOG).write_text(json.dumps(catalog))
            cases_file = Path(folder) / nasa_cases.CASES

            nasa_cases.prepare(config(["one"]), quiet, benchmark)
            before = pq.read_table(cases_file)
            record = nasa_cases.add_datasets(config(["one", "two"]), quiet, benchmark)
            after = pq.read_table(cases_file)
            cases, loaded = nasa_cases.load_cases(Path(folder))
            # A run accepts them also where the configuration lists the added
            # dataset first, but not with a dataset missing or other settings.
            for datasets, extra, fits in (
                (["two", "one"], {}, True),
                (["one"], {}, False),
                (["one", "two"], {"horizon": 64}, False),
            ):
                options = nasa_tables.settings(config(datasets, **extra), benchmark)
                self.assertEqual(nasa_cases.made_with(loaded, options), fits)
            # With other case settings than the datasets there is no adding.
            with self.assertRaises(ValueError):
                nasa_cases.add_datasets(
                    config(["one", "two"], horizon=64), quiet, benchmark
                )
            full = nasa_cases.prepare(config(["one", "two"]), quiet, benchmark)
            again = pq.read_table(cases_file)
        # The prepared rows are kept as they were; the new ones follow.
        self.assertTrue(after.slice(0, before.num_rows).equals(before))
        self.assertEqual(set(cases["dataset"][before.num_rows :]), {"two"})
        self.assertEqual(cases["case"].tolist(), list(range(len(cases))))
        self.assertEqual(loaded["settings"]["datasets"], ["one", "two"])
        self.assertEqual(record["added"]["datasets"], ["two"])
        # Drawing everything at once gives the same cases.
        self.assertEqual(full["cases"], after.num_rows)
        self.assertTrue(again.equals(after))

    def test_a_run_of_some_models_reuses_the_others(self):
        import dataclasses
        import json
        from argparse import Namespace

        import nasa_benchmark

        def quiet(*_):
            pass

        def args(**given):
            return Namespace(
                **{
                    "models": None,
                    "limit": None,
                    "resume": None,
                    "extend": None,
                    "reuse": None,
                    **given,
                }
            )

        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder) / "results"
            benchmark = dataclasses.replace(
                nasa_tables.NASA,
                section="demo",
                defaults={
                    **nasa_tables.DEFAULTS,
                    "processed": folder,
                    "results": str(results),
                    "datasets": ["one"],
                    "models": ["naive", "holtwinters"],
                    "max_cases_per_dataset": 12,
                },
                readers={"one": (None, None)},
            )
            path = nasa_tables.tables_path(nasa_tables.settings({}, benchmark), "one")
            path.parent.mkdir(parents=True, exist_ok=True)
            with pq.ParquetWriter(path, nasa_tables.SCHEMA) as writer:
                for number in range(3):
                    item = table(3000, 3, f"t{number}", seed=number)
                    item.dataset = "one"
                    writer.write_table(nasa_tables.as_row(item))
            (Path(folder) / nasa_tables.CATALOG).write_text(
                json.dumps({"datasets": {"one": {}}})
            )
            nasa_cases.prepare({}, quiet, benchmark)

            first = nasa_benchmark.run({}, args(), quiet, benchmark)
            # No scored run to take from: a trial does not count.
            with self.assertRaises(ValueError):
                nasa_benchmark.run(
                    {}, args(models=["naive"], reuse="trials"), quiet, benchmark
                )
            again = nasa_benchmark.run(
                {}, args(models=["naive"], reuse="latest"), quiet, benchmark
            )

            self.assertNotEqual(first, again)
            record = json.loads((again / "run.json").read_text())
            self.assertEqual(
                record["reused"], {"run": first.name, "models": ["holtwinters"]}
            )
            self.assertEqual(record["models"]["holtwinters"]["reused_from"], first.name)
            self.assertNotIn("reused_from", record["models"]["naive"])
            # The copied forecasts are those of the first run; the scores match.
            copied, made = (
                load_npz(r / "forecasts/holtwinters.npz") for r in (again, first)
            )
            self.assertTrue(np.array_equal(copied["quantiles"], made["quantiles"]))
            self.assertTrue(np.array_equal(copied["seconds"], made["seconds"]))
            scores = [
                json.loads((r / "results.json").read_text())["overall"]
                for r in (first, again)
            ]
            self.assertEqual(scores[0], scores[1])
            self.assertIn("copied from run", (again / "leaderboard.md").read_text())
            # The first run is left as it was.
            self.assertNotIn("reused", json.loads((first / "run.json").read_text()))

    def test_case_holds_past_covariates_only(self):
        source = table(rows=5000, columns=9)
        source.values[:, 8] = 3.0  # a sensor that sits still
        cases, _ = nasa_cases.table_cases(source, self.options)
        self.assertTrue(cases)
        for case in cases:
            length, origin = case["context_length"], case["origin"]
            self.assertEqual(len(case["values"]), length + 112)
            self.assertLessEqual(len(case["covariates"]), 5)
            self.assertNotIn(case["target"], case["covariates"])
            self.assertNotIn("s8", [case["target"], *case["covariates"]])
            column = source.columns.index(case["target"])
            np.testing.assert_array_equal(
                case["values"], source.values[origin - length : origin + 112, column]
            )
            past = case["covariate_values"].reshape(len(case["covariates"]), length)
            for name, values in zip(case["covariates"], past):
                np.testing.assert_array_equal(
                    values,
                    source.values[origin - length : origin, source.columns.index(name)],
                )
        again, _ = nasa_cases.table_cases(source, self.options)
        self.assertEqual(
            [(c["target"], c["covariates"]) for c in cases],
            [(c["target"], c["covariates"]) for c in again],
        )

    def test_a_table_that_sits_still_gives_no_case(self):
        still = table(rows=400, columns=2)
        still.values[:] = 1.0
        cases, without = nasa_cases.table_cases(still, self.options)
        self.assertEqual((cases, without), ([], 1))

    def test_thinning_shares_cases_between_units(self):
        cases = [{"unit": "big", "kind": "continuous", "n": i} for i in range(500)]
        cases += [{"unit": "small", "kind": "trend", "n": i} for i in range(3)]
        kept = nasa_cases.thin(cases, 40)
        self.assertEqual(len(kept), 40)
        self.assertEqual(sum(c["unit"] == "small" for c in kept), 3)
        self.assertIs(nasa_cases.thin(cases, 1000), cases)


class Scores(unittest.TestCase):
    def frame(self):
        rng = np.random.default_rng(3)
        rows = []
        for number in range(40):
            length = 128 if number % 2 else 256
            rows.append(
                {
                    "case": number,
                    "dataset": "one" if number < 20 else "two",
                    "kind": "continuous",
                    "context_length": length,
                    "values": rng.normal(size=length + 112).cumsum().astype(np.float32),
                }
            )
        return pd.DataFrame(rows)

    def test_point_forecast_crps_equals_mase(self):
        values = np.arange(240, dtype=float)  # steps of 1, so the scale is 1
        point = np.tile(values[128:] + 2.0, (9, 1))
        score = nasa_scoring.score_case(values, 128, point)
        self.assertAlmostEqual(score["mase"], 2.0)
        self.assertAlmostEqual(score["crps"], 2.0)
        self.assertEqual(score["coverage_80"], 0.0)

    def test_honest_bands_beat_a_point_and_cover(self):
        rng = np.random.default_rng(0)
        values = rng.normal(size=128 + 112)
        levels = classical_models.NORMAL * np.ones(112)
        banded = nasa_scoring.score_case(values, 128, levels)
        point = nasa_scoring.score_case(values, 128, np.zeros((9, 112)))
        self.assertLess(banded["crps"], point["crps"])
        self.assertAlmostEqual(banded["mase"], point["mase"])
        self.assertTrue(0.6 < banded["coverage_80"] < 0.95)

    def test_naive_scores_one_against_itself_and_perfect_wins(self):
        cases = self.frame()
        naive, perfect = [], []
        for values, length in zip(cases["values"], cases["context_length"]):
            naive.append(classical_models.naive(values[:length], 112))
            perfect.append(np.tile(values[length:], (9, 1)))
        seconds = np.full(len(cases), 0.01)
        scored = {
            "naive": nasa_scoring.score_model(cases, np.array(naive), seconds),
            "basin": nasa_scoring.score_model(cases, np.array(perfect), seconds / 2),
        }
        results = nasa_scoring.summarise(cases, scored)
        self.assertEqual(results["cases"], 40)
        self.assertAlmostEqual(results["overall"]["naive"]["nmase"], 1.0)
        self.assertAlmostEqual(results["overall"]["naive"]["ncrps"], 1.0)
        self.assertEqual(results["overall"]["basin"]["datasets_best_nmase"], 2)
        self.assertEqual(results["overall"]["basin"]["better_than_naive"], 1.0)
        self.assertEqual(set(results["by_dataset"]), {"one", "two"})
        self.assertEqual(set(results["by_context_length"]), {"128", "256"})
        self.assertAlmostEqual(results["latency"]["basin"]["median_ms"], 5.0)
        text = nasa_scoring.leaderboard(results, {"one": "Dataset one"})
        self.assertIn("Dataset one", text)
        self.assertIn("Naive (last value)", text)

    def test_classical_forecasts_have_ordered_quantiles(self):
        rng = np.random.default_rng(1)
        history = np.sin(np.arange(256) / 5) + 0.1 * rng.normal(size=256)
        for forecast in (
            classical_models.naive,
            classical_models.holt_winters,
            classical_models.StatsforecastForecaster("autotheta"),
            classical_models.StatsforecastForecaster("autoarima"),
        ):
            quantiles = forecast(history, 112)
            self.assertEqual(quantiles.shape, (9, 112))
            self.assertTrue(np.all(np.diff(quantiles, axis=0) >= 0))

    def test_autotheta_follows_a_cycle_and_falls_back_to_naive(self):
        rng = np.random.default_rng(2)
        steps = np.arange(512 + 112)
        series = (
            5 + 2 * np.sin(2 * np.pi * steps / 24) + 0.1 * rng.normal(size=steps.size)
        )
        history, future = series[:512], series[512:]
        forecast = classical_models.StatsforecastForecaster("autotheta")
        median = forecast(history, 112)[4]
        error = np.abs(median - future).mean()
        naive_error = np.abs(classical_models.naive(history, 112)[4] - future).mean()
        self.assertLess(error, 0.25 * naive_error)
        self.assertEqual(forecast.fallbacks, 0)
        # A fit that fails gives the naive forecast, and is counted.
        broken = history.copy()
        broken[100] = np.nan
        quantiles = forecast(broken, 112)
        self.assertEqual(forecast.fallbacks, 1)
        self.assertEqual(quantiles.shape, (9, 112))


if __name__ == "__main__":
    unittest.main()
