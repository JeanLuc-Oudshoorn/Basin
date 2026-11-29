"""Tests for the tools that fit the annealing generator (stage 13)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "13_dataset_similarity"))
sys.path.insert(0, str(ROOT / "src" / "01_data_generation"))

import annealing_filter
import annealing_tuning


class RangeUpdateTests(unittest.TestCase):
    def test_an_elite_spread_like_the_draws_leaves_a_range_alone(self):
        rng = np.random.default_rng(0)
        current = [2.0, 8.0]
        for _ in range(30):
            elite = rng.uniform(current[0], current[1], 2000)
            current = annealing_tuning.moved("u", [2.0, 8.0], current, elite)
        self.assertAlmostEqual(current[0], 2.0, delta=0.4)
        self.assertAlmostEqual(current[1], 8.0, delta=0.4)

    def test_a_range_follows_a_narrower_elite(self):
        rng = np.random.default_rng(1)
        current = [2.0, 8.0]
        for _ in range(8):
            current = annealing_tuning.moved(
                "u", [2.0, 8.0], current, rng.uniform(6.0, 7.0, 500)
            )
        self.assertGreater(current[0], 5.5)
        self.assertLess(current[1], 7.5)

    def test_a_ratio_range_is_moved_on_the_scale_of_ratios(self):
        rng = np.random.default_rng(2)
        elite = np.exp(rng.uniform(np.log(0.1), np.log(1.0), 2000))
        low, high = annealing_tuning.moved("lu", [0.01, 1.0], [0.01, 1.0], elite)
        # Halfway from 0.01 to 0.1 on the scale of ratios is about 0.03.
        self.assertAlmostEqual(low, 0.0316, delta=0.006)
        self.assertAlmostEqual(high, 0.97, delta=0.05)

    def test_chances_and_choices_move_halfway_to_the_elite(self):
        chance = annealing_tuning.moved("p", 0.5, 0.5, [True] * 90 + [False] * 10)
        self.assertAlmostEqual(chance, 0.7)
        weights = annealing_tuning.moved(
            "w", {"a": 1, "b": 1}, {"a": 1.0, "b": 1.0}, ["a"] * 80 + ["b"] * 20
        )
        self.assertAlmostEqual(weights["a"], 0.65)
        self.assertAlmostEqual(weights["b"], 0.35)

    def test_a_range_stays_within_limits_of_its_default(self):
        low, high = annealing_tuning.limited("lu", [0.5, 4.0], 1e-9, 1e9)
        self.assertAlmostEqual(low, 0.5 / 30)
        self.assertLessEqual(high, 4.0 * 30 * 1.15 + 1e-9)
        low, high = annealing_tuning.limited("n", [1, 5], -3.2, 40.0)
        self.assertEqual((low, high), (1, 9))
        low, high = annealing_tuning.limited("u", [0.2, 0.6], 0.5, 0.5)
        self.assertGreater(high, low)  # Never empty.

    def test_targets_can_be_narrowed_to_recordings(self):
        index = pd.DataFrame(
            {
                "dataset": ["ucr", "ucr", "solar"],
                "key": ["x|ucr|1_MARS|v", "x|ucr|2_AirTemperature|v", "x|solar|a|v"],
            }
        )
        rows = annealing_tuning.target_rows(index, ["ucr:MARS", "solar"])
        self.assertEqual(rows.tolist(), [True, False, True])


class AcceptanceTests(unittest.TestCase):
    def test_the_cap_keeps_the_wanted_share(self):
        product = np.exp(np.random.default_rng(0).normal(0, 2, 5000))
        kept, cap = annealing_filter.capped(product, 0.1)
        self.assertAlmostEqual(float(kept.mean()), 0.1, places=3)
        np.testing.assert_allclose(kept, np.minimum(1.0, product / cap))
        self.assertTrue((kept[product >= cap] == 1.0).all())

    def test_weights_are_counted_as_equal_candidates(self):
        self.assertAlmostEqual(annealing_filter.counting(np.ones(50)), 50.0)
        self.assertAlmostEqual(annealing_filter.counting([1.0, 0.0, 0.0, 0.0]), 1.0)
        self.assertAlmostEqual(annealing_filter.counting([2.0, 2.0, 0.0]), 2.0)


if __name__ == "__main__":
    unittest.main()
