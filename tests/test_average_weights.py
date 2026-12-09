"""Weights between those of two training runs (src/10_annealing/average_weights.py)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for stage in ("05_model_training", "10_annealing"):
    sys.path.insert(0, str(ROOT / "src" / stage))

import average_weights
import start_weights

MODEL = {"width": 8, "layers": 2}


def weights(value, counter=1):
    return {
        "body.weight": torch.full((3, 2), value, dtype=torch.bfloat16),
        "head.bias": torch.full((4,), 2 * value, dtype=torch.float32),
        "steps": torch.tensor(counter, dtype=torch.int64),
    }


def run(directory, value, *, counter=1, stop_reason="step_limit", model=MODEL):
    """A training folder with the two files the averaging reads."""
    directory.mkdir(parents=True)
    best = weights(value, counter)
    torch.save(
        {
            "format": "rwkv_timed_checkpoint_v1",
            "identity": {"model": dict(model)},
            # The last weights of a run are not the selected ones.
            "state_dict": weights(value + 100, counter),
            "best_state_dict": best,
            "optimizer_state_dict": {"filler": torch.zeros(5)},
            "epoch": 1,
            "step": 40 + counter,
            "best_step": 30 + counter,
            "stop_reason": stop_reason,
        },
        directory / "latest_checkpoint.pt",
    )
    torch.save(
        {"signature": f"run {counter}", "config": {"x": counter}, "state_dict": best},
        directory / "model.pt",
    )
    return directory


class AverageWeightsTests(unittest.TestCase):
    def test_floating_tensors_are_mixed_and_counters_are_the_second_runs(self):
        mixed = average_weights.average(weights(1.0, 5), weights(3.0, 9), 0.25)
        self.assertTrue(torch.equal(mixed["body.weight"], weights(1.5)["body.weight"]))
        self.assertTrue(torch.equal(mixed["head.bias"], weights(1.5)["head.bias"]))
        self.assertEqual(mixed["body.weight"].dtype, torch.bfloat16)
        self.assertEqual(int(mixed["steps"]), 9)
        ends = [average_weights.average(weights(1.0), weights(3.0), s) for s in (0, 1)]
        self.assertTrue(torch.equal(ends[0]["head.bias"], weights(1.0)["head.bias"]))
        self.assertTrue(torch.equal(ends[1]["head.bias"], weights(3.0)["head.bias"]))

    def test_the_two_runs_must_hold_the_same_tensors(self):
        first, second = weights(1.0), weights(3.0)
        for share in (-0.1, 1.1):
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                average_weights.average(first, second, share)
        with self.assertRaisesRegex(ValueError, "different tensors"):
            average_weights.average(first, dict(second, extra=torch.zeros(1)), 0.5)
        other = dict(second, **{"head.bias": torch.zeros(5)})
        with self.assertRaisesRegex(ValueError, "head.bias differs"):
            average_weights.average(first, other, 0.5)
        other = dict(second, **{"head.bias": torch.zeros(4, dtype=torch.bfloat16)})
        with self.assertRaisesRegex(ValueError, "head.bias differs"):
            average_weights.average(first, other, 0.5)

    def test_the_output_serves_forecasting_and_starts_another_run(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            first = run(folder / "a/training", 1.0, counter=1)
            second = run(folder / "b/training", 3.0, counter=2)
            output = folder / "between/training"
            record = average_weights.write(first, second, 0.5, output)
            expected = weights(2.0, 2)

            model = torch.load(output / "model.pt", weights_only=True)
            # The second run's model file, with the weights between the two.
            self.assertEqual(model["signature"], "run 2")
            self.assertEqual(set(model), {"signature", "config", "state_dict"})
            for name, tensor in expected.items():
                self.assertTrue(torch.equal(model["state_dict"][name], tensor), name)

            start = {
                "checkpoint": str(output / "latest_checkpoint.pt"),
                "weights": "best",
            }
            loaded, description = start_weights.load_start_weights(
                start, MODEL, folder / "next/training"
            )
            for name, tensor in expected.items():
                self.assertTrue(torch.equal(loaded[name], tensor), name)
            self.assertEqual(description["weights_sha256"], record["weights_sha256"])
            self.assertEqual(description["checkpoint_stop_reason"], "averaged_weights")
            self.assertEqual(description["step"], 32)

            saved = json.loads((output / "averaged_weights.json").read_text("utf-8"))
            self.assertEqual(saved, record)
            self.assertEqual(saved["share_of_second"], 0.5)
            self.assertEqual((saved["first_step"], saved["second_step"]), (31, 32))
            self.assertNotEqual(
                saved["first_weights_sha256"], saved["second_weights_sha256"]
            )
            # Nothing is written over.
            with self.assertRaises(FileExistsError):
                average_weights.write(first, second, 0.5, output)
            # The stages after training take the newer file: the model.
            self.assertGreaterEqual(
                (output / "model.pt").stat().st_mtime_ns,
                (output / "latest_checkpoint.pt").stat().st_mtime_ns,
            )
            # These runs have no configuration of their own, so none is written.
            self.assertFalse((output.parent / "config.json").exists())

    def test_an_experiment_gets_a_configuration_for_the_stages_after_it(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as folder:
            folder = Path(folder)
            first = run(folder / "a/training", 1.0, counter=1)
            second = run(folder / "b/training", 3.0, counter=2)
            inside = (folder / "b").relative_to(ROOT).as_posix()
            config = {
                "seed": 7,
                "paths": {
                    "processed": "data/04_annealing/some_set/processed",
                    "training": f"{inside}/training",
                    "holdout_test": f"{inside}/holdout_test",
                },
                "annealing": {"experiment": "b"},
            }
            (folder / "b/config.json").write_text(json.dumps(config), "utf-8")
            output = folder / "between/training"
            record = average_weights.write(first, second, 0.25, output)
            written = json.loads((folder / "between/config.json").read_text("utf-8"))
            moved = (folder / "between").relative_to(ROOT).as_posix()
            self.assertEqual(
                written["paths"],
                {
                    # The data stay where they are; the results move.
                    "processed": "data/04_annealing/some_set/processed",
                    "training": f"{moved}/training",
                    "holdout_test": f"{moved}/holdout_test",
                },
            )
            self.assertEqual(written["averaged_weights"], record)
            self.assertEqual(written["seed"], 7)
            # Another folder name than `training`: no configuration.
            other = folder / "elsewhere/weights"
            average_weights.write(first, second, 0.25, other)
            self.assertFalse((folder / "elsewhere/config.json").exists())

    def test_runs_that_cannot_be_averaged_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            first = run(folder / "a/training", 1.0)
            going = run(folder / "going/training", 3.0, stop_reason=None)
            other = run(folder / "other/training", 3.0, model={"width": 16})
            with self.assertRaisesRegex(ValueError, "still going"):
                average_weights.write(first, going, 0.5, folder / "out")
            with self.assertRaisesRegex(ValueError, "different models"):
                average_weights.write(first, other, 0.5, folder / "out")
            with self.assertRaisesRegex(ValueError, "must not be one of"):
                average_weights.write(first, other, 0.5, first)
            with self.assertRaises(FileNotFoundError):
                average_weights.write(first, folder / "missing", 0.5, folder / "out")
            self.assertFalse((folder / "out").exists())


if __name__ == "__main__":
    unittest.main()
