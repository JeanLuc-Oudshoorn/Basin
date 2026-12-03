import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src" / "01_data_generation")
)
from annealing_generator import (
    BROAD,
    EQUATIONS,
    AnnealingSCMGenerator,
    bent,
    check_model,
    simulate,
)
from annealing_systems import SYSTEM_WEIGHTS, SYSTEMS, TARGETS, Knobs


def node(name, equation, parents=(), **params):
    return {
        "name": name,
        "equation": equation,
        "parents": list(parents),
        "params": params,
    }


def small_model(**changes):
    model = {
        "rows": 300,
        "seed": 5,
        "nodes": [
            node("clock", "clock", period=24.0, offset=0.25),
            node("shape", "arc", ["clock"], day_fraction=0.5, power=1.0, skew=0.0),
            node("hiss", "noise", scale=0.05, memory=0.5),
            node("reading", "sum", ["shape", "hiss"], weights=[1.0, 1.0], offset=2.0),
        ],
        "outcome": "reading",
        "visible": ["shape"],
        "recording": {},
    }
    model.update(changes)
    return model


class ModelTests(unittest.TestCase):
    def test_a_model_replays_to_the_same_table(self):
        first, second = simulate(small_model()), simulate(small_model())
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(list(first.columns), ["time_index", "outcome", "covariate_00"])
        self.assertEqual(len(first), 300)
        other = simulate(small_model(seed=6))
        self.assertFalse(np.array_equal(first["outcome"], other["outcome"]))

    def test_a_child_cannot_come_before_its_parent(self):
        model = small_model()
        model["nodes"] = model["nodes"][::-1]
        with self.assertRaises(ValueError):
            check_model(model)
        with self.assertRaises(ValueError):
            check_model(small_model(outcome="missing"))
        twice = small_model()
        twice["nodes"].append(node("hiss", "noise", scale=1.0))
        with self.assertRaises(ValueError):
            check_model(twice)
        unknown = small_model()
        unknown["nodes"][0]["equation"] = "magic"
        with self.assertRaises(ValueError):
            check_model(unknown)

    def test_changing_a_node_leaves_what_does_not_depend_on_it(self):
        base = simulate(small_model())
        louder = small_model()
        louder["nodes"][2]["params"]["scale"] = 0.5
        changed = simulate(louder)
        # The covariate is the arc: it has no path from the noise.
        np.testing.assert_array_equal(base["covariate_00"], changed["covariate_00"])
        self.assertFalse(np.array_equal(base["outcome"], changed["outcome"]))

    def test_stored_resolution_and_a_bent_scale(self):
        coarse = small_model(
            recording={"reading": [{"kind": "quantize", "levels": 8.0, "phase": 0.2}]}
        )
        values = simulate(coarse)["outcome"].to_numpy()
        self.assertLess(len(np.unique(values)), 16)
        gaps = np.diff(np.unique(values))
        self.assertLess(np.ptp(gaps), 1e-9)
        curved = bent(values, 0.5)
        self.assertEqual(len(np.unique(curved)), len(np.unique(values)))
        self.assertGreater(np.ptp(np.diff(np.unique(curved))), 1e-3)
        # The curve never turns back: the order of the readings is kept.
        np.testing.assert_array_equal(
            np.argsort(values, kind="stable"), np.argsort(curved, kind="stable")
        )


class EquationTests(unittest.TestCase):
    def test_a_relay_keeps_its_level_in_the_band_and_reports_its_state(self):
        rng = np.random.default_rng(0)
        result = EQUATIONS["relay"](
            {"fill": 0.1, "drain": 0.04, "leak": False, "band_jitter": 0.0},
            [np.ones(2000)],
            rng,
            2000,
        )
        level, status = result[""], result["status"]
        self.assertGreater(level[200:].min(), -0.1)
        self.assertLess(level[200:].max(), 1.15)
        self.assertEqual(set(np.unique(status)), {0.0, 1.0})
        self.assertGreater(np.abs(np.diff(status)).sum(), 20)

    def test_daylight_is_zero_at_night(self):
        clock = np.arange(480) / 24.0
        arc = EQUATIONS["arc"](
            {"day_fraction": 0.4, "power": 1.0, "skew": 0.0}, [clock], None, 480
        )
        self.assertAlmostEqual((arc == 0).mean(), 0.6, delta=0.05)
        self.assertGreaterEqual(arc.min(), 0.0)

    def test_counts_are_whole_numbers(self):
        rng = np.random.default_rng(1)
        counts = EQUATIONS["counts"]({"clumping": 2.0}, [np.full(500, 3.0)], rng, 500)
        np.testing.assert_array_equal(counts, np.round(counts))
        self.assertAlmostEqual(counts.mean(), 3.0, delta=0.5)

    def test_a_rarely_logged_channel_does_not_look_ahead(self):
        rng = np.random.default_rng(2)
        signal = rng.normal(size=400).cumsum()
        later = signal.copy()
        later[300:] += 10
        for join in ("hold", "line"):
            params = {"every": 20, "join": join}
            first = EQUATIONS["sample"](params, [signal], None, 400)
            second = EQUATIONS["sample"](params, [later], None, 400)
            np.testing.assert_array_equal(first[:300], second[:300])


class SystemTests(unittest.TestCase):
    def test_every_system_draws_a_valid_model_that_replays(self):
        generator = AnnealingSCMGenerator("unused", seed=3, realism_filter=False)
        for system in SYSTEMS:
            for _ in range(5):
                model, frame = generator._sample_accepted_model(system=system)
                json.dumps(model, allow_nan=False)
                check_model(model)
                self.assertEqual(model["system"], system)
                self.assertTrue(np.isfinite(frame.to_numpy()).all(), system)
                self.assertEqual(frame.shape[1], 2 + len(model["visible"]))
                pd.testing.assert_frame_equal(frame, simulate(model))

    def test_systems_have_targets_and_shares(self):
        self.assertEqual(set(SYSTEM_WEIGHTS), set(SYSTEMS) | {BROAD})
        self.assertTrue(set(TARGETS) <= set(SYSTEMS))

    def test_a_setting_replaces_the_default_of_a_knob(self):
        seen = {}
        rng = np.random.default_rng(0)
        knobs = Knobs(
            rng, "solar_fine", settings={"solar_fine": {"plants": [3, 3]}}, seen=seen
        )
        model = SYSTEMS["solar_fine"](knobs)
        panels = [n for n in model["nodes"] if n["name"].startswith("plant_")]
        self.assertEqual(len(panels), 3)
        self.assertEqual(seen["plants"], ("n", [1, 4]))
        with_default = Knobs(np.random.default_rng(0), "solar_fine", settings={})
        self.assertGreaterEqual(with_default.n("plants", 1, 4), 1)

    def test_the_generator_writes_tables_like_the_main_one(self):
        with tempfile.TemporaryDirectory() as folder:
            generator = AnnealingSCMGenerator(
                folder,
                seed=1,
                save_scm=True,
                realism_filter=False,
                system_weights={BROAD: 0.0},
            )
            paths = generator.generate(6)
            self.assertEqual(len(paths), 6)
            for path in paths:
                frame = pd.read_parquet(path / "data.parquet")
                self.assertEqual(list(frame.columns[:2]), ["time_index", "outcome"])
                self.assertTrue(
                    all(c.startswith("covariate_") for c in frame.columns[2:])
                )
                model = json.loads((path / "scm.json").read_text(encoding="utf-8"))
                pd.testing.assert_frame_equal(frame, simulate(model))

    def test_only_known_systems_can_be_weighted(self):
        with self.assertRaises(ValueError):
            AnnealingSCMGenerator("unused", system_weights={"no_such_system": 1.0})
        nothing = dict.fromkeys(SYSTEM_WEIGHTS, 0.0)
        only = AnnealingSCMGenerator(
            "unused",
            seed=2,
            realism_filter=False,
            system_weights=nothing | {"metering": 1.0},
        )
        self.assertEqual(only._sample_accepted_model()[0]["system"], "metering")

    def test_a_share_of_the_tables_comes_complete_from_the_main_generator(self):
        nothing = dict.fromkeys(SYSTEM_WEIGHTS, 0.0)
        broad = AnnealingSCMGenerator(
            "unused",
            seed=4,
            realism_filter=False,
            system_weights=nothing | {BROAD: 1.0},
        )
        for _ in range(4):
            model, frame = broad._sample_accepted_model()
            self.assertEqual(model["system"], BROAD)
            self.assertFalse(frame.isna().any().any())
            self.assertGreaterEqual(len(frame), 640)

    def test_the_fitted_acceptance_test_can_be_switched_off(self):
        from unittest.mock import patch

        with patch.dict("os.environ", {"BASIN_ANNEALING_ACCEPTANCE": "off"}):
            self.assertIsNone(AnnealingSCMGenerator("unused", seed=1).filter)

    def test_the_acceptance_test_can_run_its_first_stage_alone(self):
        from unittest.mock import patch

        quick = AnnealingSCMGenerator("unused", seed=1, acceptance="descriptors")
        self.assertIsNone(quick.filter.second)
        model, frame = quick._sample_accepted_model()  # Needs no other model.
        self.assertGreaterEqual(len(frame), 640)
        with patch.dict("os.environ", {"BASIN_ANNEALING_ACCEPTANCE": "descriptors"}):
            self.assertIsNone(AnnealingSCMGenerator("unused", seed=1).filter.second)
            # What the caller asks for goes before the environment.
            asked = AnnealingSCMGenerator("unused", seed=1, acceptance="full")
            self.assertIsNotNone(asked.filter.second)
        with self.assertRaises(ValueError):
            AnnealingSCMGenerator("unused", seed=1, acceptance="strict")

    def test_a_fitted_stage_weighs_by_one_classifier_per_round(self):
        from annealing_generator import RealismFilter

        class Fixed:
            def __init__(self, chance):
                self.chance = chance

            def predict(self, features, num_threads=None):
                return np.full(len(features), self.chance)

        rounds = [[Fixed(0.5), Fixed(0.8)], [Fixed(0.5)]]
        rng = np.random.default_rng(0)
        seen = {
            round(float(RealismFilter._odds(rounds, np.zeros((1, 3)), rng)[0]), 6)
            for _ in range(40)
        }
        self.assertEqual(seen, {1.0, 4.0})  # Odds of 0.5 or 0.8, times the odds of 0.5.

    def test_the_main_generator_share_has_knobs(self):
        from annealing_generator import broad_knobs

        knobs = broad_knobs()
        self.assertEqual(knobs["has_plant"][0], "p")
        self.assertEqual(knobs["plant"][0], "w")
        only = {family: 0.0 for family in knobs["plant"][1]} | {"daily_load": 1.0}
        nothing = dict.fromkeys(SYSTEM_WEIGHTS, 0.0)
        # A table of the "exact" noise profile never has a unit: leave it out,
        # so that every table here must have one.
        profiles = {"clean": 1.0, "low": 1.0, "moderate": 1.0, "noisy": 1.0}
        broad = AnnealingSCMGenerator(
            "unused",
            seed=9,
            realism_filter=False,
            system_weights=nothing | {BROAD: 1.0},
            settings={
                BROAD: {
                    "plant": only,
                    "has_plant": 1.0,
                    "trend_free": 1.0,
                    "noise_profile": profiles,
                }
            },
        )
        for _ in range(3):
            draws = []
            model, _ = broad._sample_accepted_model(draws=draws)
            self.assertEqual(model["plant"]["family"], "daily_load")
            self.assertIn(("plant", "daily_load"), draws)
            self.assertIn(("trend_free", True), draws)

    def test_the_second_stage_keeps_tables_by_their_embedding(self):
        class EveryOther:
            """Lets every table through the first stage and every other one through the second."""

            cap, second, seen = 1.0, {"cap": 1.0}, 0

            def weights(self, features, rng):
                return np.ones(len(features))

            def embedding(self, values):
                self.seen += 1
                return np.full((1, 4), float(self.seen % 2))

            def second_weights(self, vectors, rng):
                return vectors[:, 0]

        generator = AnnealingSCMGenerator("unused", seed=8, realism_filter=False)
        generator.filter = EveryOther()
        draws = 0
        for _ in range(5):
            generator._sample_accepted_model(system="metering")
            draws += generator.attempts
        self.assertEqual(generator.filter.seen % 2, 1)  # The kept table was an odd one.
        self.assertGreaterEqual(draws, 9)

    def test_the_acceptance_test_keeps_tables_by_their_weight(self):
        class KeepSmooth:
            """Keeps a table when its outcome is smooth from point to point."""

            cap, second = 1.0, None

            def weights(self, features, rng):
                from series_features import FEATURES

                return (features[:, FEATURES.index("diff_acf_1")] > 0.3).astype(float)

        generator = AnnealingSCMGenerator("unused", seed=5, realism_filter=False)
        generator.filter = KeepSmooth()
        draws = 0
        for _ in range(6):
            _, frame = generator._sample_accepted_model()
            change = np.diff(frame["outcome"].to_numpy()[-512:])
            self.assertGreater(np.corrcoef(change[:-1], change[1:])[0, 1], 0.3)
            draws += generator.attempts
        self.assertGreater(draws, 6)  # Some draws were not kept.


if __name__ == "__main__":
    unittest.main()
