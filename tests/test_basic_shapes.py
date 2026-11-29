"""Tables of the simplest shapes: a level line, a sloped line, a single step."""

import sys
import unittest
from pathlib import Path

import numpy as np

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

    def test_unknown_shapes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown shape"):
            shapes.shape_values("wave", 200, np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
