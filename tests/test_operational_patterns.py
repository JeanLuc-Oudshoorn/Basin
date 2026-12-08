import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src" / "01_data_generation")
)
from measurement_layer import _apply_artifacts, sample_observation
from operational_patterns import (
    PATTERNS,
    RESOURCE_SWING,
    WALK_LAWS,
    empirical_available,
    sample_pattern,
    simulate_pattern,
    walk_steps,
)
from plant_mechanisms import PLANT_FAMILIES, sample_plant, simulate_plant
from seasonal_meter import BANK as SEASONAL_METER_BANK

LENGTH = 2000
# empirical_profile and seasonal_meter each need a bank, which is built from
# the real tables and kept out of git; elsewhere they are left out of these tests.
NEEDS_A_BANK = {
    "empirical_profile": empirical_available(),
    "seasonal_meter": SEASONAL_METER_BANK.is_file(),
}
AVAILABLE = [f for f in PATTERNS if NEEDS_A_BANK.get(f, True)]


def drawn(family, seed, **changes):
    spec = sample_pattern(np.random.default_rng(seed), LENGTH, family)
    spec.update(family=family, **changes)
    return spec


def signal(spec, seed=3, drive=None):
    drive = np.ones(LENGTH) if drive is None else drive
    return simulate_pattern(spec, drive, np.random.default_rng(seed))[0]


class PatternTests(unittest.TestCase):
    def test_every_pattern_is_a_unit_family_and_replays(self):
        for family in AVAILABLE:
            self.assertIn(family, PLANT_FAMILIES)
            for seed in range(8):
                spec = drawn(family, seed)
                json.dumps(spec, allow_nan=False)
                values = signal(spec)
                self.assertEqual(values.shape, (LENGTH,))
                self.assertTrue(np.isfinite(values).all(), family)
                np.testing.assert_array_equal(values, signal(spec))

    def test_unknown_pattern_is_refused(self):
        with self.assertRaises(ValueError):
            sample_pattern(np.random.default_rng(0), LENGTH, "no_such_pattern")

    def test_daylight_rests_at_exactly_zero_and_is_never_negative(self):
        for seed in range(10):
            spec = drawn("daylight", seed)
            values = signal(spec)
            self.assertGreaterEqual(values.min(), 0.0)
            night = 1 - spec["day_fraction"]
            self.assertGreaterEqual((values == 0).mean(), night - 0.05)

    def test_counts_are_whole_and_not_negative(self):
        for seed in range(10):
            values = signal(drawn("counts", seed))
            np.testing.assert_array_equal(values, np.round(values))
            self.assertGreaterEqual(values.min(), 0.0)

    def test_random_walk_changes_are_unrelated_and_centred(self):
        rng = np.random.default_rng(0)
        for law in WALK_LAWS:
            steps = walk_steps(law, 0.5, rng, 200_000)
            self.assertLess(abs(steps.mean()), 0.03 * steps.std() + 0.01, law)
            related = np.corrcoef(steps[:-1], steps[1:])[0, 1]
            self.assertLess(abs(related), 0.02, law)

    def test_random_walk_ignores_the_demand(self):
        spec = sample_plant(np.random.default_rng(1), LENGTH, {"random_walk": 1.0}, 5)
        self.assertEqual(spec["load_coupling"], 0.0)
        clock = np.arange(-100, LENGTH)
        calm = simulate_plant(spec, np.zeros(len(clock)), clock)["pv"]
        rng = np.random.default_rng(2)
        busy = simulate_plant(spec, rng.normal(size=len(clock)) * 5, clock)["pv"]
        np.testing.assert_array_equal(calm, busy)

    def test_counts_and_daylight_keep_their_direction(self):
        for family in ("counts", "daylight"):
            for seed in range(20):
                spec = sample_plant(
                    np.random.default_rng(seed), LENGTH, {family: 1.0}, 5
                )
                self.assertGreater(spec["output_gain"], 0)

    def test_counter_staircase_only_moves_one_way(self):
        spec = drawn("staircase", 0, counter=True, noise=0.0, ramp=0.0)
        self.assertGreaterEqual(np.diff(signal(spec)).min(), 0.0)

    def test_coarse_held_value_takes_few_levels(self):
        spec = drawn("held_value", 0, levels=5, moves=0.0, drift=0.0, spikes=0.0)
        spec.update(tail=0.0, busy=0.0)
        self.assertLessEqual(len(np.unique(signal(spec))), 12)

    def test_plateau_duty_cycle_rests_at_zero_between_runs(self):
        spec = drawn("duty_cycle", 0, form="plateau", idle_noise=0.0, rise=0)
        values = signal(spec)
        self.assertGreater((values == 0).mean(), 0.05)
        self.assertGreater((values > 0.5).mean(), 0.05)

    def test_daily_load_repeats_with_its_period(self):
        spec = drawn("daily_load", 0, period=48.0, noise=1e-6, day_spread=1e-6)
        spec.update(rest_days=0, level_wander=0.0)
        values = signal(spec)
        related = np.corrcoef(values[:-48], values[48:])[0, 1]
        self.assertGreater(related, 0.99)

    def test_busy_stretches_make_large_changes_follow_large_changes(self):
        def clustering(busy):
            spec = drawn("held_value", 0, busy=busy, busy_tau=60.0)
            spec.update(memory=0.0, tail=0.0, moves=0.0, drift=0.0, spikes=0.0)
            spec.update(levels=0, load_gain=0.0)
            size = np.abs(np.diff(signal(spec)))
            return np.corrcoef(size[:-1], size[1:])[0, 1]

        # Successive changes of plain noise share a point, which alone relates
        # their sizes a little; busy stretches add clearly to that.
        self.assertGreater(clustering(1.2), clustering(0.0) + 0.15)

    def test_resource_use_stays_within_its_swing_in_busy_stretches(self):
        # The busiest, noisiest draw, without bursts or level changes: each
        # reading lies within e^RESOURCE_SWING of the usual level (here 1).
        # Unbounded, such draws once reached 1e42 and broke the float32 corpus.
        for seed in range(40):
            spec = drawn("resource_use", seed, busy=1.3, busy_tau=300.0, noise=0.7)
            spec.update(noise_memory=0.0, bursts=0.0, profile=None, shifts=0.0)
            spec.update(idle_below=0.0, limit=0.0)
            values = signal(spec, seed=seed)
            self.assertLessEqual(values.max(), np.exp(RESOURCE_SWING) * (1 + 1e-12))
            self.assertGreater(values.min(), 0.0)


class CompanionTests(unittest.TestCase):
    def test_patterns_offer_what_drives_them_and_a_second_sensor(self):
        clock = np.arange(-100, LENGTH)
        demand = np.sin(clock / 50)
        for family in AVAILABLE:
            spec = sample_plant(np.random.default_rng(4), LENGTH, {family: 1.0}, 5)
            channels = simulate_plant(spec, demand, clock)
            if family == "random_walk":
                # Nothing tells about a random walk, so nothing is offered.
                self.assertNotIn("companion", channels)
                self.assertEqual(spec["exports"], [])
                continue
            driver = channels["status" if family == "duty_cycle" else "driver"]
            self.assertEqual(driver.shape, channels["pv"].shape)
            self.assertTrue(np.isfinite(channels["companion"]).all(), family)
        states = simulate_plant(
            sample_plant(np.random.default_rng(4), LENGTH, {"duty_cycle": 1.0}, 5),
            demand,
            clock,
        )["status"]
        self.assertEqual(set(np.unique(states)), {0.0, 1.0})

    def test_second_sensor_follows_the_driver_and_not_the_future(self):
        clock = np.arange(-100, LENGTH)
        rng = np.random.default_rng(6)
        demand = np.sin(clock / 50) + 0.2 * rng.normal(size=len(clock))
        spec = sample_plant(np.random.default_rng(2), LENGTH, {"daily_load": 1.0}, 5)
        spec["companion"].update(noise=0.01, lag=2, tau=0.0)
        channels = simulate_plant(spec, demand, clock)
        related = np.corrcoef(channels["driver"][:-2], channels["companion"][2:])[0, 1]
        self.assertGreater(abs(related), 0.95)
        changed = demand.copy()
        changed[1200:] += 3
        again = simulate_plant(spec, changed, clock)
        np.testing.assert_array_equal(
            again["companion"][:1200], channels["companion"][:1200]
        )


class RecordingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.clean = np.cumsum(rng.normal(size=1500)) + rng.normal(size=1500)

    def test_damping_smooths_without_moving_the_start(self):
        spec = {"kind": "damping", "tau": 5.0}
        damped = _apply_artifacts(self.clean, [spec], np.random.default_rng(1))
        self.assertAlmostEqual(damped[0], self.clean[0])
        self.assertLess(np.diff(damped).std(), 0.5 * np.diff(self.clean).std())
        related = np.corrcoef(damped, self.clean)[0, 1]
        self.assertGreater(related, 0.9)

    def test_resolution_and_damping_are_drawn_by_their_own_settings(self):
        columns = [{"name": "outcome", "discrete": False}]
        settings = {
            "next_index": 3,
            "redundant_sensor_probability": 0.0,
            "measurement_probability": 0.0,
            "artifact_weights": {"noise": 1.0},
            "missingness_probability": 0.0,
            "missingness_weights": {"mcar": 1.0},
        }
        rng = np.random.default_rng(0)
        self.assertEqual(sample_observation(rng, columns, settings)["artifacts"], {})
        settings.update(resolution_probability=1.0, damping_probability=1.0)
        drawn_kinds = [
            artifact["kind"]
            for artifact in sample_observation(rng, columns, settings)["artifacts"][
                "outcome"
            ]
        ]
        self.assertEqual(sorted(drawn_kinds), ["damping", "quantize"])

    def test_stored_resolution_limits_the_distinct_values(self):
        spec = {"kind": "quantize", "levels": 20.0, "phase": 0.3}
        stored = _apply_artifacts(self.clean, [spec], np.random.default_rng(1))
        self.assertLess(len(np.unique(stored)), 40)

    def test_instrument_noise_makes_a_coarse_reading_flicker(self):
        quiet = 5.0 + 0.01 * np.random.default_rng(2).normal(size=LENGTH)
        spec = {"kind": "quantize", "levels": 3.0, "phase": 0.5, "dither": 0.8}
        stored = _apply_artifacts(quiet, [spec], np.random.default_rng(1))
        levels = np.unique(stored)
        self.assertGreaterEqual(len(levels), 2)
        self.assertLessEqual(len(levels), 8)
        # It moves often, and back and forth between neighbouring levels.
        self.assertGreater((np.diff(stored) != 0).mean(), 0.2)

    def test_block_means_lie_on_a_finer_step_and_stay_causal(self):
        spec = {
            "kind": "quantize",
            "levels": 50.0,
            "phase": 0.0,
            "decimal": True,
            "average": 10,
            "fine_noise": 1.0,
        }
        stored = _apply_artifacts(self.clean, [spec], np.random.default_rng(1))
        plain = _apply_artifacts(
            self.clean, [{**spec, "average": 0}], np.random.default_rng(1)
        )
        # Means of ten rounded readings: many more values than the grid holds,
        # all on a step ten times finer.
        self.assertGreater(len(np.unique(stored)), 3 * len(np.unique(plain)))
        step = np.diff(np.unique(plain)).min()
        finer = stored / (step / 10)
        self.assertLess(np.abs(finer - np.round(finer)).max(), 1e-6)
        # Each row averages the interval that ends at it: a later change
        # leaves earlier rows as they were (at a fixed instrument step; the
        # step itself is sized on the whole column, as for any stored grid).
        from measurement_layer import _block_mean

        later = self.clean.copy()
        later[LENGTH // 2 :] += 5.0
        before, after = (
            _block_mean(series, spec, 0.05, 0.0, np.random.default_rng(1))
            for series in (self.clean, later)
        )
        np.testing.assert_array_equal(after[: LENGTH // 2], before[: LENGTH // 2])

    def test_coarse_resolution_and_instrument_noise_are_settings(self):
        columns = [{"name": "outcome", "discrete": False}]
        base = {
            "next_index": 1,
            "redundant_sensor_probability": 0.0,
            "measurement_probability": 0.0,
            "resolution_probability": 1.0,
            "artifact_weights": {"noise": 1.0},
            "missingness_probability": 0.0,
            "missingness_weights": {"mcar": 1.0},
        }
        for seed in range(20):
            plain = sample_observation(np.random.default_rng(seed), columns, base)
            (stored,) = plain["artifacts"]["outcome"]
            self.assertNotIn("dither", stored)
            self.assertGreaterEqual(stored["levels"], 6)
        settings = {
            **base,
            "coarse_resolution_probability": 1.0,
            "resolution_dither_probability": 1.0,
        }
        for seed in range(20):
            drawn_spec = sample_observation(
                np.random.default_rng(seed), columns, settings
            )
            (stored,) = drawn_spec["artifacts"]["outcome"]
            self.assertLessEqual(stored["levels"], 40)
            self.assertGreater(stored["dither"], 0)


class InterpolatedRecordingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        time = np.arange(LENGTH)
        self.clean = 3 * np.sin(time / 200) + np.cumsum(rng.normal(0, 0.05, LENGTH))

    def test_kept_readings_are_joined_by_straight_lines(self):
        for mode, extra in (
            ("irregular", {"gap": 60.0, "spread": 0.8}),
            ("exception", {"fraction": 0.02, "noise_margin": 3.0, "heartbeat": 400.0}),
        ):
            spec = {"kind": "interpolated", "mode": mode, **extra}
            stored = _apply_artifacts(self.clean, [spec], np.random.default_rng(1))
            bends = np.flatnonzero(np.abs(np.diff(stored, 2)) > 1e-9)
            # Few corners, and the ends are the readings themselves.
            self.assertLess(len(bends), LENGTH / 10, mode)
            self.assertEqual(stored[0], self.clean[0])
            self.assertEqual(stored[-1], self.clean[-1])

    def test_interpolated_recording_is_a_setting_of_its_own(self):
        columns = [{"name": "outcome", "discrete": False}]
        settings = {
            "next_index": 1,
            "redundant_sensor_probability": 0.0,
            "measurement_probability": 0.0,
            "artifact_weights": {"noise": 1.0},
            "missingness_probability": 0.0,
            "missingness_weights": {"mcar": 1.0},
        }
        for seed in range(10):
            drawn_spec = sample_observation(
                np.random.default_rng(seed), columns, settings
            )
            self.assertNotIn("outcome", drawn_spec["artifacts"])
        settings["interpolated_recording_probability"] = 1.0
        for seed in range(10):
            drawn_spec = sample_observation(
                np.random.default_rng(seed), columns, settings
            )
            kinds = [a["kind"] for a in drawn_spec["artifacts"]["outcome"]]
            self.assertEqual(kinds, ["interpolated"])


class SetpointAndProgramTests(unittest.TestCase):
    def test_a_quiet_setpoint_is_a_line_a_single_step_or_a_ramp(self):
        seen = set()
        for seed in range(60):
            spec = drawn("setpoint_schedule", seed, noise=0.0)
            values = signal(spec)
            moves = np.flatnonzero(np.diff(values) != 0)
            seen.add(spec["form"])
            if spec["form"] == "flat":
                self.assertEqual(len(moves), 0)
            elif spec["form"] == "step":
                # One jump, and it never goes back.
                self.assertEqual(len(moves), 1)
            elif spec["form"] == "slope" and spec["ramp"] == "whole":
                bend = np.diff(values, 2)
                self.assertLess(np.abs(bend).max(), 1e-9)
        self.assertEqual(seen, {"flat", "step", "slope", "changes"})

    def test_an_exact_quiet_program_repeats_to_the_last_digit(self):
        found = 0
        for seed in range(40):
            spec = drawn("program_cycle", seed, noise=0.0)
            if not spec["exact"] or spec["period"] != round(spec["period"]):
                continue
            period = int(spec["period"])
            if period > LENGTH // 3:
                continue
            values = signal(spec, drive=1 + 0.5 * np.sin(np.arange(LENGTH) / 50))
            np.testing.assert_array_equal(values[period:], values[:-period])
            found += 1
        self.assertGreater(found, 3)

    def test_a_program_does_not_look_ahead(self):
        for seed in range(10):
            spec = drawn("program_cycle", seed)
            drive = np.ones(LENGTH)
            later = drive.copy()
            later[1200:] = 2.5
            np.testing.assert_array_equal(
                signal(spec, drive=drive)[:1200], signal(spec, drive=later)[:1200]
            )

    def test_a_resting_program_is_recorded_upright(self):
        seen = 0
        for seed in range(60):
            spec = sample_plant(
                np.random.default_rng(seed), LENGTH, {"program_cycle": 1.0}, 1
            )
            if spec["rest"] >= 0:
                self.assertGreater(spec["output_gain"], 0)
                seen += 1
        self.assertGreater(seen, 10)

    def test_a_program_rests_at_its_floor(self):
        for seed in range(40):
            spec = drawn("program_cycle", seed, level_jitter=0.0)
            if spec["rest"] < 0:
                continue
            values = signal(spec)
            floor = spec["levels"][spec["rest"]]
            self.assertTrue(all(level >= floor for level in spec["levels"]))
            # Stopped at once (a ramp or a coast-down only approaches it), and
            # then read without noise: exactly at the floor.
            stopped = spec["transitions"][spec["rest"]] == "step"
            if stopped and (spec["noise"] == 0 or spec["rest_quiet"]):
                self.assertGreater((values == floor).mean(), 0.0)


@unittest.skipUnless(empirical_available(), "no empirical bank on this machine")
class EmpiricalProfileTests(unittest.TestCase):
    def test_a_surrogate_takes_the_records_value_distribution(self):
        from operational_patterns import empirical_bank

        bank = empirical_bank()
        for seed in range(20):
            spec = drawn("empirical_profile", seed, rank_map=True, load_gain=0.0)
            spec["spread_gain"] = 1.0
            values = signal(spec)
            marginal = bank["marginal"][spec["entry"]]
            self.assertTrue(np.isfinite(values).all())
            self.assertGreaterEqual(values.min(), marginal[0] - 1e-6)
            self.assertLessEqual(values.max(), marginal[-1] + 1e-6)

    def test_two_draws_of_one_record_are_different_series(self):
        first = signal(drawn("empirical_profile", 1), seed=3)
        second = signal(drawn("empirical_profile", 1), seed=4)
        self.assertGreater(np.abs(first - second).mean(), 0.05)


if __name__ == "__main__":
    unittest.main()
