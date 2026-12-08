"""Bounds on a forecast from the history it was made from.

Basin predicts in a compressed space (asinh of causally standardised values)
and decodes with sinh: an output a little too large there becomes a value
hundreds or thousands of standard deviations away (`multi_horizon.ASINH_LIMIT`
allows 2.4e8). Most such runaways are in the outer quantiles: on the
development set the worst 1% of round-1 Basin's forecasts held 93% of its
total CRPS. Three rules keep every quantile within what the history makes
plausible:

- Reach: no quantile lies more than `REACH` times the history's range (its
  maximum minus its minimum) below the minimum or above the maximum. A
  constant history gives a constant forecast.
- Sign: a history without negative values gives no negative forecast, and
  one without positive values none above zero.
- Hold: when the last `HOLD` values of the history are all the same, every
  quantile is that value. A sensor that has sat still for that long is
  forecast to stay; on such a stretch the naive forecast is exact, and the
  small moves Basin forecasts there cost a great deal of scaled error.

All three are monotonic, so the order of the quantiles is kept. They were
chosen on the development set (src/14_nasa_benchmark/development_cases.py,
8,125 cases), never on the NASA benchmark. On round-1 Basin's forecasts:

| Rules | nMASE | nCRPS | MASE > 10x naive's |
|---|---|---|---|
| none | 0.725 | 1.332 | 74 |
| reach and sign | 0.724 | 0.565 | 72 |
| reach, sign and hold | 0.721 | 0.563 | 49 |

Any reach from 0.75 to 2 scored within 0.001 of a reach of 1. Hold fires on
1.2% of the cases; before it, Basin beat the naive forecast on 17% of those.
"""

import torch

REACH = 1.0
HOLD = 32


def guard(quantiles, history, reach=REACH, hold=HOLD):
    """Quantiles [targets, steps, levels] bounded by history [targets, length].

    Missing history values are NaN; a target without any known value is left
    as it is. `hold=None` turns the hold rule off.
    """
    history = history.float()
    finite = torch.isfinite(history)
    largest = torch.finfo(torch.float32).max
    low = torch.where(finite, history, largest).amin(dim=-1)
    high = torch.where(finite, history, -largest).amax(dim=-1)
    known = finite.any(dim=-1)
    spread = high - low
    lower = low - reach * spread
    upper = high + reach * spread
    lower = torch.where(low >= 0, lower.clamp_min(0), lower)
    upper = torch.where(high <= 0, upper.clamp_max(0), upper)
    if hold and history.shape[-1] >= hold:
        tail = history[..., -hold:]
        still = torch.isfinite(tail).all(dim=-1) & (tail == tail[..., -1:]).all(dim=-1)
        lower = torch.where(still, tail[..., -1], lower)
        upper = torch.where(still, tail[..., -1], upper)
    lower = torch.where(known, lower, torch.full_like(lower, -float("inf")))
    upper = torch.where(known, upper, torch.full_like(upper, float("inf")))
    bounded = quantiles.float().clamp(lower[:, None, None], upper[:, None, None])
    return bounded.to(quantiles.dtype)
