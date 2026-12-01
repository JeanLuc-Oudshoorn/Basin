"""training.start_from: a new run at the weights of an earlier run's checkpoint."""

import inspect
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for stage in ("03_transforming_input_data", "04_patch_indexing", "05_model_training"):
    sys.path.insert(0, str(ROOT / "src" / stage))

import start_weights
import train
from index_patches import ForecastConfig


def checkpoint(path, *, stop_reason="epoch_limit", width=768):
    model = dict(json.loads((ROOT / "configs/config.json").read_text("utf-8"))["model"])
    model.update(width=width, quantiles=tuple(model["quantiles"]))
    model = asdict(ForecastConfig(**model))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "rwkv_timed_checkpoint_v1",
            "identity": {"model": model},
            "state_dict": {"weight": torch.full((2, 3), 2.0, dtype=torch.bfloat16)},
            "best_state_dict": {"weight": torch.ones(2, 3, dtype=torch.bfloat16)},
            "step": 30,
            "best_step": 20,
            "epoch": 3,
            "stop_reason": stop_reason,
        },
        path,
    )
    return model


class StartOptionTests(unittest.TestCase):
    def test_no_setting_means_a_fresh_model(self):
        self.assertIsNone(start_weights.start_options({}))
        self.assertIsNone(start_weights.start_options({"start_from": None}))
        base = json.loads((ROOT / "configs/config.json").read_text("utf-8"))
        self.assertIsNone(start_weights.start_options(base["training"]))

    def test_defaults_are_the_best_weights_of_a_finished_run(self):
        self.assertEqual(
            start_weights.start_options({"start_from": {"checkpoint": "a/b.pt"}}),
            {"checkpoint": "a/b.pt", "weights": "best", "allow_unfinished": False},
        )

    def test_wrong_settings_are_refused(self):
        for wrong in (
            "results/model/training/latest_checkpoint.pt",
            {},
            {"checkpoint": "a.pt", "weights": "average"},
            {"checkpoint": "a.pt", "allow_unfinished": "yes"},
            {"checkpoint": "a.pt", "optimizer": True},
        ):
            with self.subTest(wrong), self.assertRaises(ValueError):
                start_weights.start_options({"start_from": wrong})


class LoadTests(unittest.TestCase):
    def load(self, root, settings, folder="new_run", **start):
        chosen = start_weights.start_options(
            {"start_from": {"checkpoint": "old_run/latest_checkpoint.pt", **start}}
        )
        return start_weights.load_start_weights(
            chosen, settings, root / folder, root=root
        )

    def test_weights_of_another_runs_checkpoint_are_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = checkpoint(root / "old_run/latest_checkpoint.pt")
            weights, description = self.load(root, settings)
            self.assertTrue(torch.equal(weights["weight"].float(), torch.ones(2, 3)))
            self.assertEqual(description["step"], 20)
            weights, description = self.load(root, settings, weights="last")
            self.assertEqual(float(weights["weight"][0, 0]), 2.0)
            self.assertEqual(description["step"], 30)

    def test_what_cannot_be_continued_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "old_run/latest_checkpoint.pt"
            settings = checkpoint(path)
            # Its own folder: the new run would overwrite what it starts from.
            with self.assertRaisesRegex(ValueError, "own training folder"):
                self.load(root, settings, folder="old_run")
            with self.assertRaisesRegex(ValueError, r"another model.*'width'"):
                self.load(root, dict(settings, width=384))
            checkpoint(path, stop_reason=None)
            with self.assertRaisesRegex(ValueError, "training.start_from.allow_unf"):
                self.load(root, settings)
            self.load(root, settings, allow_unfinished=True)
            path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "start checkpoint"):
                self.load(root, settings)


class TrainTests(unittest.TestCase):
    def test_train_loads_the_weights_before_it_builds_the_optimizer(self):
        # The optimizer copies the weights into its own float32 masters, and
        # the weight average starts from them: both must see the loaded ones.
        source = inspect.getsource(train.train)
        loaded = source.index("model.load_state_dict(weights)")
        self.assertLess(source.index("model = RWKVForecaster(settings)"), loaded)
        self.assertLess(loaded, source.index("optimizer = make_optimizer(model, t)"))
        # Only a run without a checkpoint of its own takes the start weights.
        self.assertIn("if start is not None and previous is None:", source)


if __name__ == "__main__":
    unittest.main()
