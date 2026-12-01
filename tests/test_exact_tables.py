"""The training generator's exact tables and its longer cycles."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/01_data_generation"))

from generate_operational_data import (
    NOISE_PROFILE_WEIGHTS,
    PRIOR_RANGES,
    SEASON_CYCLES,
    generator_settings,
)
from scm_generator import OperationalSCMGenerator


def draw(count, **settings):
    options = dict(generator_settings(), **settings)
    with tempfile.TemporaryDirectory() as temporary:
        generator = OperationalSCMGenerator(temporary, **options)
        tables = []
        for number in range(count):
            generator.rng = np.random.default_rng([23, number])
            tables.append(generator._sample_accepted_model(number % 10 < 7))
    return tables


class ExactTableTests(unittest.TestCase):
    def test_an_exact_table_has_no_source_of_noise(self):
        for model, frame in draw(40, noise_profile_weights={"exact": 1.0}):
            self.assertEqual(model["noise_profile"]["name"], "exact")
            self.assertEqual(model["noise_profile"]["white_noise_scale"], 0.0)
            # No unit or pattern on top, and nothing from the recording layer.
            self.assertNotIn("plant", model)
            self.assertNotIn("observation", model)
            self.assertNotIn("wander", model["outcome"])
            self.assertTrue(np.isfinite(frame.to_numpy(dtype=float)).all())
            for node in model["nodes"] + [model["outcome"]]:
                if node.get("kind") == "event":
                    self.assertEqual(node["probability"], 0.0)
                if node.get("kind") == "process" or node is model["outcome"]:
                    self.assertLess(node["noise"]["scale"], 1e-5)
                for season in node.get("seasons", []):
                    self.assertNotIn("cycle_jitter", season)
                    self.assertEqual(season["frequency_depth"], 0.0)
                    self.assertEqual(season["modulation"], 0.0)
                    self.assertNotIn("end", season.get("fourier", {}))

    def test_a_share_of_the_training_tables_is_exact(self):
        self.assertGreater(NOISE_PROFILE_WEIGHTS["exact"], 0)
        self.assertAlmostEqual(sum(NOISE_PROFILE_WEIGHTS.values()), 1.0)
        names = [m["noise_profile"]["name"] for m, _ in draw(120)]
        self.assertIn("exact", names)
        self.assertLess(names.count("exact"), 30)

    def test_settings_without_the_exact_profile_draw_as_before(self):
        # "exact" is the last profile and has no weight unless it is given one.
        weights = {"clean": 0.45, "low": 0.28, "moderate": 0.19, "noisy": 0.08}
        names = [
            m["noise_profile"]["name"]
            for m, _ in draw(60, noise_profile_weights=weights)
        ]
        self.assertNotIn("exact", names)


class LongCycleTests(unittest.TestCase):
    def test_a_cycle_may_be_half_a_table_long_and_up_to_1000_rows(self):
        self.assertEqual(PRIOR_RANGES["seasonal_period"][1], 1000.0)
        self.assertEqual(SEASON_CYCLES, 2.0)
        longest = 0.0
        for model, _ in draw(300, seasonal_table_probability=1.0):
            for season in model["outcome"].get("seasons", []):
                self.assertLessEqual(season["period"], max(6, model["rows"] / 2) + 1e-9)
                self.assertLessEqual(season["period"], 1000.0)
                longest = max(longest, season["period"])
        # Beyond what three repetitions in 2,056 rows allowed (685).
        self.assertGreater(longest, 700)

    def test_the_number_of_repetitions_is_checked(self):
        for wrong in (0.5, 11):
            with self.assertRaisesRegex(ValueError, "season_cycles"):
                draw(1, season_cycles=wrong)


if __name__ == "__main__":
    unittest.main()
