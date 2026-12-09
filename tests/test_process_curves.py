"""Tables of processes that move in one direction for a long time."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/01_data_generation"))

import process_curves as curves


def tables(count=300):
    return [curves.curve_table(np.random.default_rng([11, n])) for n in range(count)]


class ProcessCurveTests(unittest.TestCase):
    def test_tables_have_the_form_and_length_of_generated_ones(self):
        lengths, covariates = [], []
        for frame, description in tables():
            names = [f"covariate_{n:02d}" for n in range(1, len(frame.columns) - 1)]
            self.assertEqual(list(frame.columns), ["time_index", "outcome", *names])
            self.assertEqual(list(frame.time_index), list(range(len(frame))))
            self.assertTrue(np.isfinite(frame.to_numpy(dtype=float)).all())
            # A level line is a basic shape: a process moves.
            self.assertGreater(np.ptp(frame.outcome.to_numpy()), 0)
            self.assertEqual(description["rows"], len(frame))
            self.assertEqual(description["covariates"], len(names))
            lengths.append(len(frame))
            covariates.append(len(names))
        self.assertGreaterEqual(min(lengths), curves.MIN_ROWS)
        self.assertEqual(max(lengths), curves.MAX_ROWS)
        self.assertEqual(set(covariates), set(range(curves.MOST_COVARIATES + 1)))

    def test_a_seed_gives_the_same_table_again(self):
        first, _ = curves.curve_table(np.random.default_rng([5, 1]))
        again, _ = curves.curve_table(np.random.default_rng([5, 1]))
        other, _ = curves.curve_table(np.random.default_rng([5, 2]))
        self.assertTrue(first.equals(again))
        self.assertFalse(first.equals(other))

    def test_a_stretch_starts_where_it_is_told_and_moves_one_way(self):
        for kind in curves.STRETCHES:
            for seed in range(50):
                values = curves.stretch(
                    kind, 300, 4.0, 2.0, np.random.default_rng(seed)
                )
                self.assertEqual(len(values), 300)
                self.assertAlmostEqual(float(values[0]), 4.0)
                moves = np.diff(values)
                self.assertTrue((moves >= -1e-12).all() or (moves <= 1e-12).all(), kind)
                # At most the size of the process away from its start.
                self.assertLessEqual(float(np.abs(values - 4.0).max()), 2.0 + 1e-9)
        hold = curves.stretch("hold", 10, 4.0, 2.0, np.random.default_rng(0))
        self.assertTrue((hold == 4.0).all())
        line = curves.stretch("line", 10, 4.0, 2.0, np.random.default_rng(0))
        self.assertTrue(np.allclose(np.diff(line), np.diff(line)[0]))

    def test_an_approach_slows_down(self):
        for seed in range(50):
            values = curves.stretch(
                "approach", 400, 0.0, 1.0, np.random.default_rng(seed)
            )
            moves = np.abs(np.diff(values))
            self.assertTrue((np.diff(moves) <= 1e-12).all())

    def test_a_chain_without_jumps_has_no_break(self):
        with patch.object(curves, "JUMP_SHARE", 0.0):
            for seed in range(100):
                rng = np.random.default_rng(seed)
                values, cuts, kinds = curves.chain(1000, 10.0, 5.0, rng)
                self.assertEqual(len(kinds), len(cuts) - 1)
                self.assertEqual((cuts[0], cuts[-1]), (0, 1000))
                self.assertGreaterEqual(np.diff(cuts).min(), curves.SHORTEST_STRETCH)
                for cut in cuts[1:-1]:
                    # The first value of a stretch is the last of the one before.
                    self.assertAlmostEqual(values[cut], values[cut - 1])

    def test_one_stretch_is_never_a_level_line(self):
        with patch.object(curves, "ONE_STRETCH_SHARE", 1.0):
            for seed in range(100):
                values, cuts, kinds = curves.chain(
                    500, 1.0, 1.0, np.random.default_rng(seed)
                )
                self.assertEqual(len(kinds), 1)
                self.assertNotEqual(kinds[0], "hold")
                self.assertGreater(np.ptp(values), 0)

    def test_operating_points_are_a_few_levels_that_change_at_the_cuts(self):
        settled = 0
        for seed in range(200):
            rng = np.random.default_rng(seed)
            values, cuts, asked = curves.operating_points(1500, 20.0, 3.0, rng)
            self.assertLessEqual(len(np.unique(asked)), 5)
            changes = np.flatnonzero(np.diff(asked) != 0) + 1
            # Every cut is a change of level, and there is no other change.
            self.assertEqual(list(changes), list(cuts[1:-1]))
            if np.array_equal(values, asked):
                continue
            settled += 1
            # A settling process lies between the level it left and the one asked.
            self.assertLessEqual(values.max(), asked.max() + 1e-9)
            self.assertGreaterEqual(values.min(), asked.min() - 1e-9)
            self.assertLess(abs(values[cuts[1] - 1] - asked[cuts[1] - 1]), 3.0)
        self.assertGreater(settled, 50)
        self.assertLess(settled, 150)

    def test_noise_is_small_against_the_process(self):
        level = np.zeros(2000)
        for seed in range(200):
            read = curves.measured(level, 10.0, np.random.default_rng(seed))
            # Far below the size of the process: the curve stays readable.
            self.assertLess(float(np.abs(read).max()), 0.1 * 10.0 * 6)
            self.assertLess(float(np.std(read)), 0.06 * 10.0)

    def test_a_cycle_table_repeats_one_programme(self):
        forms, covariates = set(), set()
        for number in range(300):
            frame, description = curves.cycle_table(np.random.default_rng([7, number]))
            names = [f"covariate_{n:02d}" for n in range(1, len(frame.columns) - 1)]
            self.assertEqual(list(frame.columns), ["time_index", "outcome", *names])
            self.assertEqual(list(frame.time_index), list(range(len(frame))))
            self.assertTrue(np.isfinite(frame.to_numpy(dtype=float)).all())
            self.assertEqual(description["process"], "cycle")
            self.assertEqual(description["covariates"], len(names))
            self.assertGreaterEqual(description["period"], 8)
            self.assertLessEqual(description["period"], 1000)
            forms.add(description["form"])
            covariates.add(len(names))
        self.assertEqual(forms, set(curves.CYCLE_FORMS))
        self.assertEqual(covariates, set(range(curves.MOST_COVARIATES + 1)))
        again, _ = curves.cycle_table(np.random.default_rng([7, 1]))
        first, _ = curves.cycle_table(np.random.default_rng([7, 1]))
        self.assertTrue(first.equals(again))

    def test_a_long_cycle_table_is_full_length_with_periods_beyond_1000_rows(self):
        periods, noisy = [], 0
        for number in range(200):
            frame, description = curves.long_cycle_table(
                np.random.default_rng([5, number])
            )
            self.assertEqual(len(frame), curves.MAX_ROWS)
            self.assertEqual(description["process"], "long_cycle")
            self.assertTrue(np.isfinite(frame.to_numpy(dtype=float)).all())
            self.assertLessEqual(description["period"], curves.LONGEST_LONG_CYCLE)
            periods.append(description["period"])
            noisy += "noise" in description
        self.assertGreater(sum(p > 1000 for p in periods), 40)
        self.assertGreater(sum(p <= 1000 for p in periods), 40)
        self.assertTrue(20 < noisy < 100)
        again, _ = curves.long_cycle_table(np.random.default_rng([5, 3]))
        first, _ = curves.long_cycle_table(np.random.default_rng([5, 3]))
        self.assertTrue(first.equals(again))

    def test_a_fast_cycle_table_keeps_turning_every_few_rows(self):
        periods, whole, second, noisy = [], 0, 0, 0
        for number in range(300):
            frame, description = curves.fast_cycle_table(
                np.random.default_rng([6, number])
            )
            self.assertTrue(curves.MIN_ROWS <= len(frame) <= curves.MAX_ROWS)
            self.assertEqual(description["process"], "fast_cycle")
            self.assertTrue(np.isfinite(frame.to_numpy(dtype=float)).all())
            period = description["period"]
            self.assertTrue(curves.FASTEST_CYCLE <= period <= curves.SLOWEST_FAST_CYCLE)
            periods.append(period)
            whole += period == round(period)
            second += "second_period" in description
            noisy += "noise" in description
        self.assertGreater(sum(p < 4 for p in periods), 60)
        self.assertGreater(sum(p > 6 for p in periods), 60)
        self.assertTrue(40 < whole < 120)
        self.assertTrue(80 < second < 160)
        self.assertTrue(50 < noisy < 130)
        first, _ = curves.fast_cycle_table(np.random.default_rng([6, 3]))
        again, _ = curves.fast_cycle_table(np.random.default_rng([6, 3]))
        self.assertTrue(first.equals(again))

    def test_a_plain_fast_cycle_has_its_period_in_its_spectrum(self):
        checked = 0
        for number in range(400):
            frame, description = curves.fast_cycle_table(
                np.random.default_rng([8, number])
            )
            plain = not {"second_period", "swell", "change", "noise"} & set(description)
            if not plain or len(frame) < 1000:
                continue
            values = frame["outcome"].to_numpy(dtype=float)
            spectrum = np.abs(np.fft.rfft(values - values.mean()))
            strongest = len(values) / int(np.argmax(spectrum))
            self.assertAlmostEqual(
                strongest, description["period"], delta=0.05 * strongest
            )
            checked += 1
        self.assertGreater(checked, 10)

    def test_a_generation_run_gets_its_process_tables(self):
        counts = {"curve": 3, "shift": 2, "long_cycle": 2}
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
        ):
            paths = curves.write_run_tables(first, counts, 7, "abc")
            self.assertEqual(
                [path.name for path in paths],
                [
                    "table_abc_process_curve_000000",
                    "table_abc_process_curve_000001",
                    "table_abc_process_curve_000002",
                    "table_abc_process_shift_000000",
                    "table_abc_process_shift_000001",
                    "table_abc_process_long_cycle_000000",
                    "table_abc_process_long_cycle_000001",
                ],
            )
            frames = {
                path.name: pd.read_parquet(path / "data.parquet") for path in paths
            }
            for frame in frames.values():
                self.assertEqual(list(frame.columns[:2]), ["time_index", "outcome"])
                self.assertGreaterEqual(len(frame), 112)
            # The same seed gives the same tables whatever the other counts are.
            others = curves.write_run_tables(
                second, {"shift": 1, "long_cycle": 1}, 7, "abc"
            )
            for path in others:
                self.assertTrue(
                    frames[path.name].equals(pd.read_parquet(path / "data.parquet"))
                )
            different = curves.write_run_tables(second, {"curve": 1}, 8, "other")
            self.assertFalse(
                frames["table_abc_process_curve_000000"].equals(
                    pd.read_parquet(different[0] / "data.parquet")
                )
            )
        with self.assertRaises(ValueError):
            curves.write_run_tables(".", {"dip": 1}, 7, "abc")

    def test_a_cycle_without_noise_comes_back_after_its_period(self):
        with patch.object(curves, "measured", lambda values, size, rng: values):
            checked = 0
            for number in range(200):
                rng = np.random.default_rng([8, number])
                frame, description = curves.cycle_table(rng)
                period = description["period"]
                if period != int(period) or len(frame) < 3 * period:
                    continue
                if "change" in description:  # the cycle rides on a line
                    continue
                period, values = int(period), frame.outcome.to_numpy()
                scale = max(float(np.ptp(values)), 1e-12)
                gap = np.abs(values[period:] - values[:-period]).max() / scale
                self.assertLess(gap, 1e-6, description)
                checked += 1
            self.assertGreater(checked, 30)

    def test_level_shifts_are_new_levels_that_change_at_the_cuts(self):
        moved = 0
        for seed in range(200):
            rng = np.random.default_rng(seed)
            values, cuts, asked = curves.level_shifts(1500, 20.0, 3.0, rng)
            self.assertEqual((cuts[0], cuts[-1]), (0, 1500))
            self.assertGreaterEqual(len(cuts), 3)  # one shift at least
            self.assertLessEqual(len(cuts) - 1, curves.MOST_LEVELS)
            self.assertGreaterEqual(np.diff(cuts).min(), curves.SHORTEST_STRETCH)
            changes = np.flatnonzero(np.diff(asked) != 0) + 1
            self.assertEqual(list(changes), list(cuts[1:-1]))
            levels = asked[cuts[:-1]]
            # No level comes back, and a shift is 3% to 100% of the size.
            self.assertEqual(len(np.unique(levels)), len(levels))
            shifts = np.abs(np.diff(levels))
            self.assertGreaterEqual(shifts.min(), 3.0 * 10**-1.5 - 1e-9)
            self.assertLessEqual(shifts.max(), 3.0 + 1e-9)
            moved += not np.array_equal(values, asked)
        # Some settle or overshoot, most move at once.
        self.assertGreater(moved, 40)
        self.assertLess(moved, 120)

    def test_a_long_level_is_reached_and_kept(self):
        with patch.object(curves, "LONG_LEVELS_SHARE", 1.0):
            for seed in range(200):
                rng = np.random.default_rng(seed)
                values, cuts, asked = curves.level_shifts(2056, 0.0, 5.0, rng)
                self.assertGreaterEqual(np.diff(cuts).min(), curves.LONG_LEVEL)
                # Whatever happens at a shift is over long before the next one.
                for cut in cuts[1:]:
                    tail = values[cut - 32 : cut] - asked[cut - 1]
                    self.assertLess(float(np.abs(tail).max()), 0.05 * 5.0)

    def test_a_shift_table_has_the_form_of_generated_ones(self):
        counts = []
        for number in range(200):
            frame, description = curves.shift_table(np.random.default_rng([9, number]))
            names = [f"covariate_{n:02d}" for n in range(1, len(frame.columns) - 1)]
            self.assertEqual(list(frame.columns), ["time_index", "outcome", *names])
            self.assertEqual(list(frame.time_index), list(range(len(frame))))
            self.assertTrue(np.isfinite(frame.to_numpy(dtype=float)).all())
            self.assertEqual(description["process"], "level_shifts")
            self.assertEqual(description["rows"], len(frame))
            self.assertGreaterEqual(description["shifts"], 1)
            counts.append(len(names))
        self.assertEqual(set(counts), set(range(curves.MOST_COVARIATES + 1)))
        first, _ = curves.shift_table(np.random.default_rng([9, 1]))
        again, _ = curves.shift_table(np.random.default_rng([9, 1]))
        self.assertTrue(first.equals(again))


if __name__ == "__main__":
    unittest.main()
