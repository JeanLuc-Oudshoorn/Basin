"""Basin's forecasts are bounded by the history they were made from."""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "05_model_training"))

from guardrails import guard  # noqa: E402


def quantiles(*values):
    """One target, one step per value, three levels around it."""
    q = torch.tensor(values, dtype=torch.float32)
    return torch.stack([q - 1, q, q + 1], dim=-1)[None]


class GuardTests(unittest.TestCase):
    def test_quantiles_stay_within_one_range_of_the_history(self):
        history = torch.tensor([[-2.0, 0.0, 2.0]])  # range 4: bounds -6 and 6
        bounded = guard(quantiles(0.0, 100.0, -100.0), history)
        self.assertEqual(bounded.max().item(), 6.0)
        self.assertEqual(bounded.min().item(), -6.0)
        torch.testing.assert_close(bounded[0, 0], torch.tensor([-1.0, 0.0, 1.0]))

    def test_a_history_without_negative_values_gives_no_negative_forecast(self):
        bounded = guard(quantiles(0.5, -0.5), torch.tensor([[1.0, 2.0, 3.0]]))
        self.assertGreaterEqual(bounded.min().item(), 0.0)
        bounded = guard(quantiles(-0.5, 0.5), torch.tensor([[-1.0, -2.0, -3.0]]))
        self.assertLessEqual(bounded.max().item(), 0.0)

    def test_a_constant_history_gives_a_constant_forecast(self):
        bounded = guard(quantiles(5.0, 7.0), torch.tensor([[5.0, 5.0, 5.0]]))
        torch.testing.assert_close(bounded, torch.full_like(bounded, 5.0))

    def test_a_history_that_ends_still_is_forecast_to_stay(self):
        history = torch.cat([torch.arange(10.0), torch.full((32,), 4.0)])[None]
        bounded = guard(quantiles(6.0, 2.0), history)
        torch.testing.assert_close(bounded, torch.full_like(bounded, 4.0))
        moved = history.clone()
        moved[0, -5] = 4.5  # not still for the last 32 values
        self.assertFalse(torch.equal(guard(quantiles(6.0, 2.0), moved), bounded))
        free = guard(quantiles(6.0, 2.0), history, hold=None)
        self.assertGreater(free.max().item(), 4.0)

    def test_missing_values_are_ignored_and_order_is_kept(self):
        history = torch.tensor([[float("nan"), 1.0, 3.0], [float("nan")] * 3])
        q = torch.cat([quantiles(10.0, 2.0), quantiles(10.0, 2.0)])
        bounded = guard(q, history)
        self.assertEqual(bounded[0].max().item(), 5.0)
        torch.testing.assert_close(bounded[1], q[1])  # nothing known: unchanged
        self.assertTrue((bounded.diff(dim=-1) >= 0).all())


if __name__ == "__main__":
    unittest.main()
