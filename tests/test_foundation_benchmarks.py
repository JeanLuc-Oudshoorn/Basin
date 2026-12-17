"""Benchmark selection, dataset sampling and covariate-safe provider adapters."""

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/03_transforming_input_data"))
sys.path.insert(0, str(ROOT / "src/05_model_training"))
sys.path.insert(0, str(ROOT / "src/06_holdout_test"))
from benchmarks import FoundationBenchmarks, benchmark_names, sample_holdout
from holdout import baseline_forecasts, summarize
from transform import load_config


class FoundationBenchmarkTests(unittest.TestCase):
    def test_defaults_and_invalid_model_lists(self):
        config = load_config()
        # Test the fallback default, independent of the user's active model list.
        config["holdout"].pop("benchmark_models", None)
        self.assertEqual(benchmark_names(config), ["prophet", "naive", "chronos"])
        config["holdout"]["benchmark_models"] = ["timestral", "timeh2o", "chronos3"]
        self.assertEqual(benchmark_names(config), ["timestral", "timeh2o", "chronos3"])
        # TimesFM 3.0 was taken out of the comparison (see the stage README).
        for value in (["rwkv"], ["timesfm"], ["chronos", "chronos"], "chronos", [1]):
            with self.subTest(value=value):
                config["holdout"]["benchmark_models"] = value
                with self.assertRaises(ValueError):
                    benchmark_names(config)

    def test_whole_table_sampling_rounding_order_seed_and_full_coverage(self):
        records = [{"source": str(i)} for i in range(101)]
        config = load_config()
        config["holdout"]["sample_percent"] = 10
        selected, audit = sample_holdout(records, config)
        again, _ = sample_holdout(list(reversed(records)), config)
        self.assertEqual(selected, again)
        self.assertEqual(len(selected), 11)
        self.assertEqual(audit["available_holdout_tables"], 101)
        config["holdout"]["sample_seed"] += 1
        self.assertNotEqual(sample_holdout(records, config)[0], selected)
        config["holdout"]["sample_percent"] = 0.001
        self.assertEqual(len(sample_holdout(records, config)[0]), 1)
        config["holdout"]["sample_percent"] = 100
        self.assertEqual(
            {r["source"] for r in sample_holdout(records, config)[0]},
            {r["source"] for r in records},
        )
        for invalid in (0, -1, 101, True, float("nan")):
            config["holdout"]["sample_percent"] = invalid
            with self.assertRaises(ValueError):
                sample_holdout(records, config)

    def test_naive_only_does_not_fit_prophet_and_dynamic_metrics(self):
        import pandas as pd

        config = load_config()
        config["holdout"]["benchmark_models"] = ["naive"]
        np.testing.assert_array_equal(
            baseline_forecasts([1, 4, np.nan], 3, config)["naive"], [4, 4, 4]
        )
        frame = pd.DataFrame(
            {
                "actual": [1, 2],
                "rwkv": [1, 1],
                "chronos": [2, 2],
                "context_scale": [1, 1],
                "normalized_pinball": [0.1, 0.2],
            }
        )
        metrics = summarize(frame)
        self.assertEqual(set(metrics), {"observations", "rwkv", "chronos"})

    def test_providers_receive_only_independent_historical_targets_and_covariates(self):
        suite = object.__new__(FoundationBenchmarks)
        suite.context_limit = 2048
        chronos = Mock()
        timestral = Mock()
        contexts = [
            {
                "context": torch.arange(2 * n).float().reshape(1, 2, n),
                "past_covariates": torch.arange(n).float().reshape(1, 1, n),
            }
            for n in (32, 64)
        ]
        original = copy.deepcopy(contexts)
        points = [torch.ones(2, 16), torch.full((2, 16), 2.0)]
        chronos.predict_quantiles.return_value = ([], points)
        timestral.forecast.return_value = SimpleNamespace(median=torch.stack(points))
        timeh2o = Mock()
        timeh2o.config.context_length = 16384
        timeh2o.forecast_many.return_value = [
            SimpleNamespace(point=p.numpy()) for p in points
        ]
        # Chronos-3 is asked in the same way as Chronos-2.
        chronos3 = Mock()
        chronos3.predict_quantiles.return_value = ([], [p + 1 for p in points])
        suite.models = {
            "chronos": chronos,
            "chronos3": chronos3,
            "timestral": timestral,
            "timeh2o": timeh2o,
        }
        suite.options = {"chronos": {"batch_size": 32}, "chronos3": {"batch_size": 8}}
        result = suite.predict(contexts, 16)
        asked = chronos3.predict_quantiles.call_args
        self.assertEqual(
            asked.kwargs,
            {
                "prediction_length": 16,
                "quantile_levels": [0.5],
                "batch_size": 8,
                "context_length": 2048,
                "cross_learning": False,
            },
        )
        self.assertTrue(
            all(set(item) == {"target", "past_covariates"} for item in asked.args[0])
        )
        np.testing.assert_array_equal(result[1]["chronos3"], points[1].numpy() + 1)
        kwargs = chronos.predict_quantiles.call_args.kwargs
        self.assertFalse(kwargs["cross_learning"])
        self.assertEqual(kwargs["context_length"], 2048)
        supplied = chronos.predict_quantiles.call_args.args[0]
        self.assertEqual([item["target"].shape[-1] for item in supplied], [32, 64])
        self.assertTrue(
            all(set(item) == {"target", "past_covariates"} for item in supplied)
        )
        for context, saved in zip(contexts, original):
            for key in context:
                torch.testing.assert_close(context[key], saved[key])
        self.assertEqual(
            set(result[0]), {"chronos", "chronos3", "timestral", "timeh2o"}
        )
        # Timestral gets both tables in one call; the shorter history is
        # padded on the left with missing values, covariates included.
        call = timestral.forecast.call_args
        self.assertEqual(timestral.forecast.call_count, 1)
        self.assertEqual(tuple(call.args[0].shape), (2, 2, 64))
        self.assertTrue(torch.isnan(call.args[0][0, :, :32]).all())
        torch.testing.assert_close(call.args[0][0, :, 32:], contexts[0]["context"][0])
        torch.testing.assert_close(call.args[0][1], contexts[1]["context"][0])
        covariates = call.kwargs["past_covariates"]
        self.assertEqual(tuple(covariates.shape), (2, 1, 64))
        self.assertTrue(torch.isnan(covariates[0, :, :32]).all())
        np.testing.assert_array_equal(result[1]["timestral"], points[1].numpy())
        # TimeH2O-v1 ignores past covariates, so it is sent the targets only.
        call = timeh2o.forecast_many.call_args
        self.assertEqual([tuple(c.shape) for c in call.args[0]], [(2, 32), (2, 64)])
        self.assertEqual(call.args[1], 16)
        self.assertEqual(call.kwargs, {"context_length": 2048})
        np.testing.assert_array_equal(result[1]["timeh2o"], points[1].numpy())
        self.assertEqual(result[0]["chronos"].shape, (2, 16))
        chronos.predict_quantiles.return_value = ([], [torch.zeros(3, 16)] * 2)
        with self.assertRaisesRegex(ValueError, "Invalid chronos"):
            suite.predict(contexts, 16)


if __name__ == "__main__":
    unittest.main()
