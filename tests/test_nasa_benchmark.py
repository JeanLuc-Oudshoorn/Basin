"""Stage 14: the standard table format, the cases and the scores (no raw data needed)."""

import sys
import tempfile
import unittest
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
from nasa_sources import CONTINUOUS, Table, burst_statistics, evenly, regrid


def table(rows=5000, columns=8, name="t", unit="u", kind=CONTINUOUS, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(rows, columns)).cumsum(axis=0).astype(np.float32)
    names = [f"s{i}" for i in range(columns)]
    return Table("demo", name, kind, unit, names, values, "1 s", "demo.mat")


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
            classical_models.AutoThetaForecaster(),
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
        forecast = classical_models.AutoThetaForecaster()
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
