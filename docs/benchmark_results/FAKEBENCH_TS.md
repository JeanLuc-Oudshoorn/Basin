# Benchmark results: FakeBench-TS

[FakeBench-TS](https://github.com/JeanLuc-Oudshoorn/fakebench-ts) asks a
model to forecast series that cannot be forecast. Every series is a random
walk whose steps have mean zero, so the best forecast of every future value
is the last observed value. Anything else a model forecasts (a trend, a
cycle, a return to an earlier level) is invented, and costs accuracy.

| | |
|---|---|
| Basin weights | best weights after epoch 3 (step 4,526,436), 221.5 million parameters |
| Series | 50,000 random walks (dataset `v4`, FakeBench-TS 0.5.0): 25,000 with symmetric steps, 25,000 with skewed steps |
| Forecast | 112 points from 32, 128, 512 or 2,048 points of history (a quarter of the series each) |
| Run | `results/model/fakebench/20261130T182126Z_epoch3_step4526436` (all models in one run) |

## Accuracy

Both metrics are divided by the score of the naive forecast (the last
observed value) on the same series. For RMSE, 1.000 is the best a forecast
can expect, and 1.08 means 8% more error than necessary. Departure is how far
the forecast moves away from the last observed value on average, in typical
steps of the series: 0 means nothing was invented.

| Model | RMSE vs naive (95% interval) | MASE vs naive | RMSE vs naive, symmetric steps | RMSE vs naive, skewed steps | Departure |
|---|---|---|---|---|---|
| Naive (last value) | 1.000 | 1.000 | 1.000 | 1.000 | 0.00 |
| Timestral (209M) | **1.047** (1.037 to 1.058) | **1.031** | **1.009** | 1.107 | 1.77 |
| Chronos-2 (119M) | 1.058 (1.048 to 1.067) | 1.058 | 1.029 | **1.103** | 2.43 |
| **Basin** | 1.079 (1.065 to 1.091) | 1.064 | 1.029 | 1.155 | 2.72 |
| TimeH2O-v1 (109M) | 1.115 (1.096 to 1.133) | 1.073 | 1.018 | 1.259 | 2.48 |
| Holt-Winters (classical) | 1.145 (1.110 to 1.185) | 1.078 | 1.138 | 1.156 | **1.69** |
| AutoTheta (classical) | 1.209 (1.178 to 1.234) | 1.187 | 1.153 | 1.297 | 4.32 |
| AutoARIMA (classical) | 1.295 (1.248 to 1.340) | 1.193 | 1.234 | 1.390 | 3.32 |

- All four pretrained models stay within 5% to 12% of the best possible
  score. Basin is third, as on the 10,000 series of v3.
- **The order is now clearer.** With five times as many series the intervals
  are narrower (Basin's from 0.037 wide to 0.026). Timestral is clearly
  ahead of Basin, and Basin clearly ahead of TimeH2O-v1: their intervals do
  not overlap. Chronos-2's interval still touches Basin's (1.065 to 1.067),
  and Timestral's and Chronos-2's overlap, so those two orders are likely
  but not certain.
- **The classical models add 15% to 30%**, and the reason is the same for
  all three: they continue the recent trend of the history, which a random
  walk does not have. AutoTheta continues two thirds of it, AutoARIMA 44%,
  Holt-Winters 23%; the pretrained models 5% to 12%.
- **Holt-Winters is a special case.** It is the best model of all with
  2,048 points of history (1.003) and close to the best with 512 (1.014):
  with a long history its damped trend settles on almost no trend at all. With 32 points it scores 1.287,
  which is where nearly all its error comes from.
- Skewed steps are harder for every model than symmetric steps.
- Short histories cause most of the error. With 2,048 points of history the
  four pretrained models score between 1.013 and 1.046; with 32 points
  between 1.062 and 1.214.

## Uncertainty bands

The band between a model's 10% and 90% quantiles should hold 80% of the
outcomes. The quantile loss is divided by that of the true quantiles, which
only someone who knows how the series was made can give: 1.000 is a floor.

| Model | Quantile loss vs true quantiles (95% interval) | 80% band holds | Band width vs true | Outcomes below the 10% / 50% / 90% quantile |
|---|---|---|---|---|
| Timestral | **1.058** (1.056 to 1.061) | **80.1%** | 1.06 | 10% / 50% / 90% |
| **Basin** | 1.086 (1.083 to 1.090) | 75.4% | 0.97 | 12% / 50% / 88% |
| Chronos-2 | 1.089 (1.086 to 1.092) | 71.3% | 0.94 | 15% / 50% / 86% |
| Holt-Winters | 1.101 (1.094 to 1.108) | 77.4% | 1.01 | 11% / 50% / 89% |
| TimeH2O-v1 | 1.105 (1.101 to 1.109) | 74.7% | 0.99 | 13% / 50% / 87% |
| AutoTheta | 1.195 (1.189 to 1.201) | 74.4% | 1.01 | 13% / 50% / 87% |
| AutoARIMA | 1.242 (1.234 to 1.251) | 70.9% | 1.00 | 15% / 50% / 86% |

Basin is second, narrowly ahead of Chronos-2. Its bands, like those of
Chronos-2 and TimeH2O, are somewhat too narrow. The classical models' bands
have about the right width, but they are centred on a trend that is not
there, so they hold too few outcomes.

## Meaningless covariates

36,458 of the series come with covariates that say nothing about the
target. Each was forecast twice by the same model, with and without them.
The right response is no change at all. Every model is given the history of
the covariates only, never their values over the forecast horizon.

| Model | Forecast moved by (typical steps) | Departure without | Departure with | RMSE with vs without (95% interval) |
|---|---|---|---|---|
| **Basin** | **0.74** | 2.72 | 2.72 | 0.999 (0.997 to 1.000) |
| Timestral | 0.79 | 1.77 | 1.82 | 1.004 (1.002 to 1.005) |
| Chronos-2 | 1.59 | 2.43 | 2.01 | 0.985 (0.981 to 0.989) |

Basin and Timestral are disturbed the least by covariates without
information, and about equally little. Chronos-2 moves its forecast about
twice as far. TimeH2O-v1 is not in this table: it does not use the history
of a covariate, only values known into the future, which no model is given
here. The classical models use no covariates.

## Speed

The four pretrained models ran on the same GPU (RTX 5070); the classical
models, which fit themselves to every series, on the processor of the same
machine. One forecast is one series without covariates, one request at a
time (median of 200 requests, timed before the batched run). The last column
is the rate when the whole benchmark is forecast: the pretrained models in
batches of 16, the classical models in batches of 256 spread over 10
processes.

| Model | One forecast (median) | 95% within | History 32 | History 128 | History 512 | History 2,048 | Forecasts per second, batched |
|---|---|---|---|---|---|---|---|
| **Basin** | **5.8 ms** | **8.3 ms** | 5.8 ms | 5.7 ms | 5.4 ms | 8.0 ms | **587** |
| Chronos-2 | 17.6 ms | 22.2 ms | 18.2 ms | 17.3 ms | 17.2 ms | 17.3 ms | 523 |
| Timestral | 46.1 ms | 50.6 ms | 44.7 ms | 45.9 ms | 46.4 ms | 46.3 ms | 194 |
| TimeH2O-v1 | 167.3 ms | 180.9 ms | 163.2 ms | 165.3 ms | 167.8 ms | 176.4 ms | 43 |
| Holt-Winters (processor) | 13.1 ms | 40.5 ms | 6.6 ms | 8.2 ms | 14.7 ms | 39.2 ms | 38 |
| AutoTheta (processor) | 17.4 ms | 392.8 ms | 4.8 ms | 7.7 ms | 29.2 ms | 265.6 ms | 65 |
| AutoARIMA (processor) | 83.8 ms | 567.0 ms | 61.8 ms | 61.3 ms | 84.1 ms | 185.1 ms | 37 |

Basin is the fastest, both one forecast at a time and in batches: three
times as fast as Chronos-2 for a single forecast, eight times as fast as
Timestral. The classical models are quick on short histories and slow on
long ones, because they fit a model to every history.
