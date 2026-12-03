"""Tables of the simplest shapes: a level line, a sloped line, a single step."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/01_data_generation"))

import basic_shapes as shapes


def tables(kind, count=200):
    return [
        shapes.shape_table(kind, np.random.default_rng([7, n])) for n in range(count)
    ]


class BasicShapeTests(unittest.TestCase):
    def test_tables_have_the_form_and_length_of_generated_ones(self):
        for kind in shapes.SHAPES:
            lengths = []
            for frame, description in tables(kind):
                self.assertEqual(list(frame.columns), ["time_index", "outcome"])
                self.assertEqual(list(frame.time_index), list(range(len(frame))))
                self.assertTrue(np.isfinite(frame.outcome).all())
                self.assertEqual(description["shape"], kind)
                lengths.append(len(frame))
            self.assertGreaterEqual(min(lengths), shapes.MIN_ROWS)
            self.assertEqual(max(lengths), shapes.MAX_ROWS)
            self.assertGreater(lengths.count(shapes.MAX_ROWS), 60)

    def test_a_flat_table_is_one_value(self):
        for frame, description in tables("flat"):
            self.assertEqual(set(frame.outcome), {description["level"]})

    def test_a_slope_is_a_straight_line_that_goes_somewhere(self):
        ups = 0
        for frame, description in tables("slope"):
            steps = np.diff(frame.outcome.to_numpy())
            np.testing.assert_allclose(steps, steps[0], rtol=1e-6, atol=1e-12)
            self.assertNotEqual(steps[0], 0)
            self.assertAlmostEqual(
                frame.outcome.iloc[-1] - frame.outcome.iloc[0], description["change"]
            )
            ups += steps[0] > 0
        self.assertTrue(60 < ups < 140)

    def test_a_step_jumps_once_and_never_returns(self):
        ups = 0
        for frame, description in tables("step"):
            values = frame.outcome.to_numpy()
            jumps = np.flatnonzero(np.diff(values))
            self.assertEqual(list(jumps), [description["step_row"] - 1])
            at, rows = description["step_row"], len(values)
            self.assertEqual(set(values[:at]), {description["level"]})
            self.assertEqual(len(set(values[at:])), 1)
            # Both levels are seen for at least a tenth of the table.
            self.assertGreaterEqual(min(at, rows - at), round(0.1 * rows))
            ups += description["change"] > 0
        self.assertTrue(60 < ups < 140)

    def test_a_cycle_repeats_exactly_at_least_twice(self):
        long_cycles, forms, nestings, curved = 0, set(), set(), 0
        for frame, description in tables(shapes.CYCLE, 400):
            values = frame.outcome.to_numpy()
            period, rows = description["period"], len(values)
            self.assertGreaterEqual(period, shapes.SHORTEST_CYCLE)
            self.assertLessEqual(period, min(shapes.LONGEST_CYCLE, rows // 2))
            if "change" in description:  # Take the line it rides on away.
                share = np.arange(rows) / (rows - 1)
                values = values - description["change"] * share ** description.get(
                    "curve", 1.0
                )
                curved += "curve" in description
            if "nesting" in description:
                # A whole number of short cycles makes one long one.
                nestings.add(description["nesting"])
                self.assertGreaterEqual(
                    description["inner_period"], shapes.SHORTEST_CYCLE
                )
                self.assertAlmostEqual(
                    description["inner_period"] * description["inner_cycles"], period
                )
            self.assertGreater(np.ptp(values), 0)
            if period.is_integer():
                step = int(period)
                np.testing.assert_allclose(
                    values[step:], values[:-step], rtol=0, atol=1e-9 * np.ptp(values)
                )
            long_cycles += period > 500
            forms.add(description["form"])
        self.assertEqual(forms, set(shapes.CYCLE_FORMS))
        self.assertEqual(nestings, set(shapes.NESTINGS))
        self.assertGreater(long_cycles, 40)
        self.assertGreater(curved, 10)

    def test_every_cycle_form_spans_zero_to_one(self):
        position = np.linspace(0, 1, 5000, endpoint=False)
        for form in shapes.CYCLE_FORMS:
            for seed in range(20):
                values = shapes.cycle_form(form, np.random.default_rng([3, seed]))(
                    position
                )
                self.assertAlmostEqual(values.min(), 0.0, places=2)
                self.assertAlmostEqual(values.max(), 1.0, places=2)
        # A spike is narrow: most of the cycle lies near its floor.
        spike = shapes.cycle_form("spike", np.random.default_rng(1))(position)
        self.assertGreater((spike < 0.1).mean(), 0.5)
        # Rest, then activity: a flat stretch at the floor from the start.
        rest = shapes.cycle_form("rest_activity", np.random.default_rng(1))(position)
        self.assertTrue((rest[:900] == 0).all())

    def test_a_run_writes_the_asked_number_of_each_shape(self):
        counts = {"flat": 3, "slope": 4, "step": 6, "cycle": 5}
        with tempfile.TemporaryDirectory() as temporary:
            paths = shapes.write_run_tables(temporary, counts, 7, "abc123")
            self.assertEqual(len(paths), 18)
            self.assertEqual(len({p.name for p in paths}), 18)
            ups = []
            for path in paths:
                self.assertTrue(path.name.startswith("table_abc123_basic_"))
                frame = pd.read_parquet(path / "data.parquet")
                self.assertEqual(list(frame.columns), ["time_index", "outcome"])
                if "_step_" in path.name:
                    jump = frame.outcome.diff().dropna()
                    ups.append(float(jump[jump != 0].iloc[0]) > 0)
            # Steps go up and down in turn.
            self.assertEqual(ups, [False, True] * 3)
            # The same seed writes the same tables, whatever else is asked for.
            with tempfile.TemporaryDirectory() as other:
                again = shapes.write_run_tables(other, {"step": 2}, 7, "abc123")
                first = pd.read_parquet(again[0] / "data.parquet")
                same = next(p for p in paths if p.name == again[0].name)
                pd.testing.assert_frame_equal(
                    first, pd.read_parquet(same / "data.parquet")
                )
            with self.assertRaisesRegex(ValueError, "Unknown shapes"):
                shapes.write_run_tables(temporary, {"wave": 1}, 7, "abc123")

    def test_the_training_generator_makes_basic_shapes_itself(self):
        import generate_operational_data as settings

        counts = settings.basic_table_counts()
        self.assertEqual(set(counts), set(shapes.ALL_SHAPES))
        self.assertTrue(all(count >= 0 for count in counts.values()))
        # Level lines, single steps and ramps come from the causal model's
        # setpoint pattern instead of a fixed number of extra tables.
        self.assertGreater(settings.PLANT_WEIGHTS["setpoint_schedule"], 0)
        # Cycles that repeat exactly come from its operating programs.
        self.assertGreater(settings.PLANT_WEIGHTS["program_cycle"], 0)

    def test_unknown_shapes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown shape"):
            shapes.shape_values("wave", 200, np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
