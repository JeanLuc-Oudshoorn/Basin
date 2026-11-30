# Benchmark results: NASA prognostics data

Plain forecasting on real measurements from the
[NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/):
batteries, bearings, a milling machine, turbofan engines, power transistors,
capacitors and composite coupons, most of them run until they fail. None of
this data had a part in training Basin or in designing its synthetic data,
which makes it the test on real data since stages 11 and 12 became reference
data. How the benchmark is built is described in
[src/14_nasa_benchmark/README.md](../../src/14_nasa_benchmark/README.md).

| | |
|---|---|
| Basin weights | best weights after epoch 3 (step 4,526,436), 221.5 million parameters |
| Data | 11 datasets, converted to 7,621 tables of one format |
| Cases | 4,223: 400 per dataset, 223 for the IGBT dataset, which has no more |
| Forecast | 112 points from 128, 256, 512, 1,024 or 2,048 points of history (64 for tables too short for more); windows of one table never overlap |
| Covariates | up to five other sensors of the same table, drawn at random, history only; given to Basin, Timestral and Chronos-2 (the other models cannot use covariates without their future values) |
| Timing | one case per call on an RTX 5070; the first call of every input shape is not counted |
| Run | `results/model/nasa_benchmark/20261129T142713Z_epoch3_step4526436` |

## The scores

- **nMASE** judges the median forecast. Per case, the mean absolute error is
  divided by the typical step of the history (MASE). Per dataset, the mean
  MASE of a model is divided by that of the naive forecast (the last observed
  value carried forward) on the same cases.
- **nCRPS** judges the quantiles 10% to 90%. It is the quantile (pinball)
  loss averaged over the nine levels, which approximates the continuous
  ranked probability score: the measure GIFT-Eval and fev-bench rank
  probabilistic forecasts by. It is scaled and divided by naive's score in
  the same way as the nMASE. Bands that are too wide cost as much as bands
  that are too narrow.
- Below 1 is better than the naive forecast. The **overall** score is the
  geometric mean over the eleven datasets, so every dataset counts the same.

## Overall

| Model | nMASE | nCRPS | Datasets won (nMASE) | Cases better than naive | Truth within 10%-90% | Median time of one forecast |
|---|---|---|---|---|---|---|
| Timestral | **0.746** | **0.497** | 6 of 11 | 82% | 81% | 50.1 ms |
| TimeH2O-v1 | 0.776 | 0.517 | 1 of 11 | 80% | 82% | 177 ms |
| **Basin** | 0.790 | 0.685 | 4 of 11 | 77% | 81% | **6.0 ms** |
| Chronos-2 | 0.827 | 0.548 | 0 of 11 | 76% | 76% | 19.0 ms |
| Holt-Winters | 0.996 | 0.781 | 0 of 11 | 61% | 84% | 20.4 ms |
| Naive (last value) | 1.000 | 1.000 | 0 of 11 | - | 89% | 0.01 ms |
| AutoTheta | 1.083 | 0.787 | 0 of 11 | 55% | 82% | 15.3 ms |

"Truth within 10%-90%" is 80% when the quantiles are honest; lower means
bands that are too narrow.

- **Median forecast.** Basin is third, 6% behind Timestral and 2% behind
  TimeH2O-v1, and 4% ahead of Chronos-2. It has the lowest error on four
  datasets.
- **Quantiles.** Basin is last of the four pretrained models. On most cases
  its quantiles are as good as the others'; a small share of cases with far
  too wide bands costs it the place (see
  [Basin's quantiles](#basins-quantiles)).
- **Speed.** Basin is the fastest model by a factor of three.
- **Classical models.** Holt-Winters is level with the naive forecast on the
  median and better on the quantiles. AutoTheta is 8% worse than naive on
  the median and as good as Holt-Winters on the quantiles. It always
  carries on the straight-line trend of the history, so after a step to a
  new level it keeps climbing where the last value is right: on the MOSFET,
  IGBT and capacitor data it is 29% to 93% worse than naive.

## nMASE per dataset

The best score of each dataset is in bold.

| Dataset | Cases | Timestral | TimeH2O-v1 | Basin | Chronos-2 | Holt-Winters | Naive | AutoTheta |
|---|---|---|---|---|---|---|---|---|
| CFRP composites | 400 | **0.470** | 0.545 | 0.626 | 0.683 | 1.982 | 1.000 | 1.048 |
| Milling | 400 | **0.421** | 0.443 | 0.456 | 0.469 | 0.825 | 1.000 | 0.844 |
| Bearings (IMS) | 400 | **0.683** | 0.688 | 0.698 | 0.688 | 0.830 | 1.000 | 0.830 |
| Battery aging | 400 | **0.891** | 0.911 | 0.963 | 0.947 | 1.001 | 1.000 | 1.018 |
| Turbofan engines (C-MAPSS) | 400 | 0.822 | 0.839 | **0.794** | 0.816 | 0.856 | 1.000 | 0.882 |
| IGBT accelerated aging | 223 | 0.716 | 0.842 | **0.648** | 0.875 | 1.100 | 1.000 | 1.595 |
| Bearings (FEMTO) | 400 | 0.764 | 0.772 | **0.760** | 0.765 | 0.881 | 1.000 | 0.855 |
| Randomized battery usage | 400 | **0.962** | 0.964 | 0.965 | 0.980 | 0.982 | 1.000 | 1.000 |
| Capacitor electrical stress | 400 | 0.942 | 0.953 | **0.922** | 0.958 | 1.000 | 1.000 | 1.287 |
| MOSFET thermal overstress | 400 | **0.935** | 0.977 | 1.215 | 1.217 | 1.019 | 1.000 | 1.928 |
| HIRF battery (flights) | 400 | 0.867 | **0.836** | 0.927 | 0.954 | 0.854 | 1.000 | 1.072 |
| **Overall (geometric mean)** | 4,223 | **0.746** | 0.776 | 0.790 | 0.827 | 0.996 | 1.000 | 1.083 |

- Basin is best on the turbofan engines, the IGBT transistors, the FEMTO
  bearings and the capacitors. On the IGBT data its lead is large (0.648
  against 0.716 for Timestral).
- Basin is furthest behind on the composites (0.626 against 0.470) and on the
  MOSFET data, where it and Chronos-2 are 22% worse than the naive forecast.
- On the randomized battery usage no model gains more than 4% on the naive
  forecast: the load is drawn at random, so there is little to forecast.

## nCRPS per dataset

| Dataset | Cases | Timestral | TimeH2O-v1 | Basin | Chronos-2 | Holt-Winters | Naive | AutoTheta |
|---|---|---|---|---|---|---|---|---|
| CFRP composites | 400 | **0.415** | 0.457 | 0.550 | 0.586 | 1.941 | 1.000 | 1.137 |
| Milling | 400 | **0.304** | 0.311 | 0.324 | 0.324 | 0.641 | 1.000 | 0.709 |
| Bearings (IMS) | 400 | **0.283** | 0.286 | 0.311 | 0.286 | 0.433 | 1.000 | 0.401 |
| Battery aging | 400 | **0.832** | 0.845 | 0.993 | 0.873 | 1.035 | 1.000 | 0.987 |
| Turbofan engines (C-MAPSS) | 400 | 0.310 | 0.317 | 1.338 | **0.309** | 0.325 | 1.000 | 0.343 |
| IGBT accelerated aging | 223 | **0.503** | 0.642 | 0.655 | 0.668 | 1.140 | 1.000 | 1.285 |
| Bearings (FEMTO) | 400 | 0.397 | 0.399 | 0.505 | **0.396** | 0.539 | 1.000 | 0.534 |
| Randomized battery usage | 400 | **0.953** | 0.956 | 0.958 | 0.968 | 0.997 | 1.000 | 0.999 |
| Capacitor electrical stress | 400 | 0.878 | 0.886 | **0.826** | 0.878 | 0.951 | 1.000 | 1.201 |
| MOSFET thermal overstress | 400 | **0.526** | 0.557 | 0.846 | 0.677 | 0.923 | 1.000 | 1.053 |
| HIRF battery (flights) | 400 | 0.565 | **0.541** | 0.964 | 0.603 | 0.673 | 1.000 | 0.751 |
| **Overall (geometric mean)** | 4,223 | **0.497** | 0.517 | 0.685 | 0.548 | 0.781 | 1.000 | 0.787 |

Basin is best on the capacitors, level with the best on the randomized
battery usage, and 7% to 10% behind on milling and the IMS bearings. On the turbofan
engines, the HIRF flights and the MOSFET data it is far behind, for the
reason below.

## Basin's quantiles

A forecast without any spread scores a CRPS equal to its MASE, and good
quantiles score below that. A CRPS of more than three times the MASE
therefore means the bands are so wide that they do far more harm than giving
no bands at all.

| | Basin | Timestral | TimeH2O-v1 | Chronos-2 |
|---|---|---|---|---|
| Cases with a CRPS above three times the MASE | 213 (5.0%) | 67 (1.6%) | 109 (2.6%) | 62 (1.5%) |
| Overall nCRPS, all 4,223 cases | 0.685 | 0.497 | 0.517 | 0.548 |
| Overall nCRPS without Basin's 213 cases | 0.541 | 0.512 | 0.529 | 0.556 |

- On the other 95% of the cases Basin's quantiles are second to Timestral's
  and close to them.
- Few cases carry the loss. On the turbofan engines 8 of the 400 cases hold
  78% of Basin's quantile loss; without them its nCRPS there is 0.301, not
  1.338.
- The 213 cases are mostly MOSFET (57), randomized battery usage (47),
  battery aging (38), composites (24) and IGBT (21). They are most frequent
  with 256 to 1,024 points of history (9% to 12% of the cases) and rare with
  64 (1%).
- These are cases with a good median forecast (median MASE 0.60, against
  0.93 on the other cases), and Basin's 10%-90% band holds 93% of the true
  values there: the median is right and the bands around it are far too
  wide. Over all cases the band holds 81%, so the fault is in single
  forecasts, not in the bands in general. FakeBench-TS and IND-Eval showed
  the same.

## Easy and difficult cases

MASE of single cases, all datasets together: the case a tenth of the way up
from a model's best (easy), the middle one, and the one a tenth from its
worst (difficult).

| Model | Easy (10th percentile) | Median | Difficult (90th percentile) |
|---|---|---|---|
| Timestral | 0.44 | **0.86** | **13.60** |
| TimeH2O-v1 | **0.40** | 0.87 | 14.73 |
| **Basin** | 0.54 | 0.91 | 15.58 |
| Chronos-2 | 0.49 | 0.92 | 18.11 |
| Holt-Winters | 0.58 | 1.05 | 24.18 |
| Naive (last value) | 0.64 | 1.38 | 24.71 |
| AutoTheta | 0.67 | 1.30 | 30.13 |

Basin is behind Timestral and TimeH2O-v1 mostly on the easy cases (0.54
against 0.44 and 0.40), where it is last of the four. On the difficult cases
it is ahead of Chronos-2.

![MASE of every model from its easiest to its most difficult case](nasa_error_distribution.png)

![MASE of every model against the naive forecast, from the cases naive finds easy to those it finds difficult](nasa_error_by_difficulty.png)

![Easy, typical and difficult case of every model, per dataset](nasa_error_by_dataset.png)

## By kind of table

A table is a continuous log, a trend (one row per recording or operating
cycle, such as one flight of an engine), or a waveform (one short recording
at full rate). nMASE over all cases of the kind:

| Kind | Cases | Timestral | TimeH2O-v1 | Basin | Chronos-2 | Holt-Winters | Naive | AutoTheta |
|---|---|---|---|---|---|---|---|---|
| Continuous | 2,040 | **0.927** | 0.935 | 0.951 | 0.958 | 0.978 | 1.000 | 1.009 |
| Waveform | 1,512 | **0.866** | 0.901 | 0.887 | 0.963 | 1.314 | 1.000 | 1.372 |
| Trend | 671 | 0.816 | 0.834 | **0.805** | 0.818 | 0.869 | 1.000 | 0.873 |

Basin is best on trends, second on waveforms and third on continuous logs.

## By length of the history

nMASE over all cases with that many points of history:

| History | Cases | Timestral | TimeH2O-v1 | Basin | Chronos-2 | Holt-Winters | Naive | AutoTheta |
|---|---|---|---|---|---|---|---|---|
| 64 | 299 | 0.983 | 1.004 | 1.003 | **0.971** | 0.991 | 1.000 | 1.182 |
| 128 | 1,125 | **0.962** | 0.972 | 0.968 | 0.983 | 1.006 | 1.000 | 1.022 |
| 256 | 862 | **0.851** | 0.862 | 0.919 | 0.951 | 1.029 | 1.000 | 1.063 |
| 512 | 731 | **0.907** | 0.916 | 0.924 | 0.921 | 1.048 | 1.000 | 1.044 |
| 1,024 | 687 | **0.770** | 0.777 | 0.842 | 0.849 | 1.053 | 1.000 | 1.035 |
| 2,048 | 519 | **0.554** | 0.584 | 0.676 | 0.811 | 0.947 | 1.000 | 1.299 |

With up to 128 points of history the four pretrained models are level and
hardly better than the naive forecast. Longer histories help all of them;
they help Timestral and TimeH2O-v1 more than Basin, and Basin more than
Chronos-2. At 2,048 points Basin is 22% behind Timestral.

The lengths do not hold the same mix of datasets (the 64-point cases are
turbofan engines and capacitor trends), so this table compares models within a row
better than rows with each other.

## Time of one forecast

Milliseconds for one case in one call, from the numbers in memory to the
forecast in memory. For Holt-Winters and AutoTheta that includes fitting.

| Model | Median | 5th percentile | 95th percentile | At 128 points | At 512 | At 2,048 |
|---|---|---|---|---|---|---|
| Naive (last value) | 0.01 | 0.01 | 0.03 | 0.01 | 0.01 | 0.02 |
| **Basin** | **6.0** | 5.4 | 13.7 | 5.8 | 6.9 | 13.4 |
| AutoTheta (CPU) | 15.3 | 5.0 | 317 | 7.4 | 27.7 | 229 |
| Chronos-2 | 19.0 | 18.1 | 21.1 | 19.1 | 18.8 | 18.8 |
| Holt-Winters (CPU) | 20.4 | 7.1 | 138 | 8.7 | 16.2 | 41.3 |
| Timestral | 50.1 | 47.4 | 60.0 | 48.8 | 50.0 | 57.6 |
| TimeH2O-v1 | 177 | 170 | 195 | 176 | 176 | 184 |

Basin's time grows with the history, from 6 ms to 13 ms at 2,048 points,
and stays below that of every other pretrained model. Throughput in batches
was not measured.

![Spread of the time of one forecast, and the median by length of the history](nasa_latency_distribution.png)

## Limits

- **One run, no intervals.** The scores have no confidence intervals yet.
  Differences of a few percent between neighbours (Basin and TimeH2O-v1
  overall, most models on the bearings) should not be read as an order.
- **Means follow the difficult cases.** A dataset's mean MASE is pulled by
  its hardest cases, such as a battery that switches from rest to load inside
  the forecast. The percentile table above shows the rest.
- **Unequal inputs.** TimeH2O-v1 saw the target alone, because it takes
  covariates only with their future values, which no model was given.
- **Turbofan data is simulated**, and its tables are short: most of its cases
  have 64 or 128 points of history.
- **Waveforms outnumber trends** in the two bearing datasets, because a whole
  run-to-failure test is one trend table.
- **AutoTheta replaced Prophet** as the third classical model on 2026-11-30.
  Prophet needs a calendar and tuned seasons, which these tables do not
  have, and it failed badly on some cases (overall nMASE 1.220, nCRPS
  0.817). AutoTheta (statsforecast 2.1.1) was run later on the same cases
  and machine, on the CPU in WSL like Holt-Winters; it is given the cycle
  length found in the history and decides itself whether to use it.
