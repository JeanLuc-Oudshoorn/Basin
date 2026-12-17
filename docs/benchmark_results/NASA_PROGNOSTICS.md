# Benchmark results: NASA prognostics data

Plain forecasting on real measurements from the
[NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/):
batteries, bearings, a milling machine, turbofan engines on the test stand
and in flight, power transistors, capacitors and composite coupons, most of
them run until they fail. None of this data had a part in training Basin or
in designing its synthetic data, which makes it the test on real data since
stages 11 and 12 became reference data. How the benchmark is built is
described in [src/14_nasa_benchmark/README.md](../../src/14_nasa_benchmark/README.md).

> **Since 2026-12-07 the benchmark has fourteen datasets and 4,985 cases.**
> Two were added: Small satellite power (NASA number 16; two battery packs
> under a satellite's load profile, voltage and current at 1 Hz, 126 cases)
> and Lap joint fatigue cracks (number 18; Lamb waves through riveted
> aluminium joints growing a fatigue crack, 20 MHz, 236 cases). The 4,623
> cases of the twelve datasets below are unchanged. The results on this page
> are those of the weights after epoch 3 (training round 1) on the twelve
> datasets, kept for reference; the weights after training round 2 on all
> fourteen are in [NASA_PROGNOSTICS_ROUND2.md](NASA_PROGNOSTICS_ROUND2.md). Capacitor Electrical Stress-2 (number 14) was looked at
> and left out: its download holds only 11 readings per capacitor. The
> repository page offers none of these three for download (it asks for an
> e-mail), but NASA's open data portal (data.nasa.gov) has them; the links
> are in the [stage README](../../src/14_nasa_benchmark/README.md).

| | |
|---|---|
| Basin weights | best weights after epoch 3 (step 4,526,436), 221.5 million parameters |
| Data | 12 datasets, converted to 8,017 tables of one format |
| Cases | 4,623: 400 per dataset, 223 for the IGBT dataset, which has no more |
| Forecast | 112 points from 128, 256, 512, 1,024 or 2,048 points of history (64 for tables too short for more); windows of one table never overlap |
| Covariates | up to five other sensors of the same table, drawn at random, history only; given to Basin, Timestral and Chronos-2 (the other models cannot use covariates without their future values) |
| Timing | one case per call on an RTX 5070; the first call of every input shape is not counted |
| Run | `results/model/nasa_benchmark/20261129T142713Z_epoch3_step4526436_extended`: the forecasts of the first eleven datasets from run `20261129T142713Z_epoch3_step4526436`, and those of the twelfth (turbofan engines in flight), added on 2026-11-30 with the same weights on the same machine |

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
  geometric mean over the twelve datasets, so every dataset counts the same.

## Overall

| Model | nMASE | nCRPS | Datasets won (nMASE) | Cases better than naive | Truth within 10%-90% | Median time of one forecast |
|---|---|---|---|---|---|---|
| Timestral | **0.744** | **0.510** | 7 of 12 | 80% | 80% | 49.9 ms |
| TimeH2O-v1 | 0.777 | 0.532 | 1 of 12 | 78% | 81% | 176 ms |
| **Basin** | 0.791 | 0.691 | 4 of 12 | 75% | 81% | **6.0 ms** |
| Chronos-2 | 0.826 | 0.563 | 0 of 12 | 75% | 76% | 18.9 ms |
| AutoARIMA | 0.943 | 0.728 | 0 of 12 | 65% | 82% | 163 ms |
| Holt-Winters | 0.974 | 0.779 | 0 of 12 | 61% | 83% | 18.4 ms |
| Naive (last value) | 1.000 | 1.000 | 0 of 12 | - | 86% | 0.01 ms |
| AutoTheta | 1.068 | 0.796 | 0 of 12 | 55% | 79% | 15.3 ms |

"Truth within 10%-90%" is 80% when the quantiles are honest; lower means
bands that are too narrow.

- **Median forecast.** Basin is third, 6% behind Timestral and 2% behind
  TimeH2O-v1, and 4% ahead of Chronos-2. It has the lowest error on four
  datasets. Adding the turbofan flights changed none of these places.
- **Quantiles.** Basin is last of the four pretrained models. On most cases
  its quantiles are close to the others'; a small share of cases with far
  too wide bands costs it the place (see
  [Basin's quantiles](#basins-quantiles)).
- **Speed.** Basin is the fastest model by a factor of three.
- **Classical models.** AutoARIMA is the best classical model: 6% better
  than naive on the median, with quantiles between Basin's and
  Holt-Winters'. Holt-Winters is 3% better than naive on the median and
  better on the quantiles. AutoTheta is 7% worse than naive on the median.
  It always carries on the straight-line trend of the history, so after a
  step to a new level it keeps climbing where the last value is right: on
  the MOSFET, IGBT and capacitor data it is 29% to 93% worse than naive.

## nMASE per dataset

The best score of each dataset is in bold.

| Dataset | Cases | Timestral | TimeH2O-v1 | Basin | Chronos-2 | AutoARIMA | Holt-Winters | Naive | AutoTheta |
|---|---|---|---|---|---|---|---|---|---|
| CFRP composites | 400 | **0.470** | 0.545 | 0.626 | 0.683 | 0.998 | 1.982 | 1.000 | 1.048 |
| Milling | 400 | **0.421** | 0.443 | 0.456 | 0.469 | 0.787 | 0.825 | 1.000 | 0.844 |
| Bearings (IMS) | 400 | **0.683** | 0.688 | 0.698 | 0.688 | 0.741 | 0.830 | 1.000 | 0.830 |
| Battery aging | 400 | **0.891** | 0.911 | 0.963 | 0.947 | 1.136 | 1.001 | 1.000 | 1.018 |
| Turbofan engines (C-MAPSS) | 400 | 0.822 | 0.839 | **0.794** | 0.816 | 0.848 | 0.856 | 1.000 | 0.882 |
| IGBT accelerated aging | 223 | 0.716 | 0.842 | **0.648** | 0.875 | 1.051 | 1.100 | 1.000 | 1.595 |
| Bearings (FEMTO) | 400 | 0.764 | 0.772 | **0.760** | 0.765 | 0.815 | 0.881 | 1.000 | 0.855 |
| Randomized battery usage | 400 | **0.962** | 0.964 | 0.965 | 0.980 | 1.001 | 0.982 | 1.000 | 1.000 |
| Capacitor electrical stress | 400 | 0.942 | 0.953 | **0.922** | 0.958 | 1.068 | 1.000 | 1.000 | 1.287 |
| MOSFET thermal overstress | 400 | **0.935** | 0.977 | 1.215 | 1.217 | 1.115 | 1.019 | 1.000 | 1.928 |
| HIRF battery (flights) | 400 | 0.867 | **0.836** | 0.927 | 0.954 | 1.019 | 0.854 | 1.000 | 1.072 |
| Turbofan engines in flight (N-CMAPSS) | 400 | **0.727** | 0.782 | 0.794 | 0.807 | 0.843 | 0.759 | 1.000 | 0.923 |
| **Overall (geometric mean)** | 4,623 | **0.744** | 0.777 | 0.791 | 0.826 | 0.943 | 0.974 | 1.000 | 1.068 |

- Basin is best on the turbofan engines of C-MAPSS, the IGBT transistors,
  the FEMTO bearings and the capacitors. On the IGBT data its lead is large
  (0.648 against 0.716 for Timestral).
- Basin is furthest behind on the composites (0.626 against 0.470) and on the
  MOSFET data, where it and Chronos-2 are 22% worse than the naive forecast.
- On the randomized battery usage no model gains more than 4% on the naive
  forecast: the load is drawn at random, so there is little to forecast.
- **Turbofan engines in flight** (N-CMAPSS, whole flights at one point per
  second): Timestral is best (0.727), and Holt-Winters is second (0.759),
  ahead of three of the four pretrained models; Basin is fourth (0.794),
  ahead of Chronos-2. Most sensors here follow the smooth climb, cruise and
  descent of the flight, which suits a model that extends the recent level
  and slope. Basin does well on altitude and the inlet pressure, and no
  better than naive on the throttle angle, a fan inlet temperature (T24)
  and the fan speed; with about 20 cases per sensor, those differences
  between sensors are rough.

## nCRPS per dataset

| Dataset | Cases | Timestral | TimeH2O-v1 | Basin | Chronos-2 | AutoARIMA | Holt-Winters | Naive | AutoTheta |
|---|---|---|---|---|---|---|---|---|---|
| CFRP composites | 400 | **0.415** | 0.457 | 0.550 | 0.586 | 0.923 | 1.941 | 1.000 | 1.137 |
| Milling | 400 | **0.304** | 0.311 | 0.324 | 0.324 | 0.548 | 0.641 | 1.000 | 0.709 |
| Bearings (IMS) | 400 | **0.283** | 0.286 | 0.311 | 0.286 | 0.309 | 0.433 | 1.000 | 0.401 |
| Battery aging | 400 | **0.832** | 0.845 | 0.993 | 0.873 | 1.187 | 1.035 | 1.000 | 0.987 |
| Turbofan engines (C-MAPSS) | 400 | 0.310 | 0.317 | 1.338 | **0.309** | 0.323 | 0.325 | 1.000 | 0.343 |
| IGBT accelerated aging | 223 | **0.503** | 0.642 | 0.655 | 0.668 | 1.108 | 1.140 | 1.000 | 1.285 |
| Bearings (FEMTO) | 400 | 0.397 | 0.399 | 0.505 | **0.396** | 0.422 | 0.539 | 1.000 | 0.534 |
| Randomized battery usage | 400 | **0.953** | 0.956 | 0.958 | 0.968 | 1.081 | 0.997 | 1.000 | 0.999 |
| Capacitor electrical stress | 400 | 0.878 | 0.886 | **0.826** | 0.878 | 1.076 | 0.951 | 1.000 | 1.201 |
| MOSFET thermal overstress | 400 | **0.526** | 0.557 | 0.846 | 0.677 | 0.935 | 0.923 | 1.000 | 1.053 |
| HIRF battery (flights) | 400 | 0.565 | **0.541** | 0.964 | 0.603 | 0.790 | 0.673 | 1.000 | 0.751 |
| Turbofan engines in flight (N-CMAPSS) | 400 | **0.683** | 0.730 | 0.753 | 0.757 | 0.916 | 0.761 | 1.000 | 0.911 |
| **Overall (geometric mean)** | 4,623 | **0.510** | 0.532 | 0.691 | 0.563 | 0.728 | 0.779 | 1.000 | 0.796 |

Basin is best on the capacitors, level with the best on the randomized
battery usage, and 7% to 10% behind on milling and the IMS bearings. On the
turbofan engines of C-MAPSS, the HIRF flights and the MOSFET data it is far
behind, for the reason below. On the turbofan flights it is third, and its
bands there are too narrow rather than too wide: they hold 71% of the
outcomes (Timestral's 77%).

## Basin's quantiles

A forecast without any spread scores a CRPS equal to its MASE, and good
quantiles score below that. A CRPS of more than three times the MASE
therefore means the bands are so wide that they do far more harm than giving
no bands at all.

| | Basin | Timestral | TimeH2O-v1 | Chronos-2 |
|---|---|---|---|---|
| Cases with a CRPS above three times the MASE | 217 (4.7%) | 73 (1.6%) | 120 (2.6%) | 69 (1.5%) |
| Overall nCRPS, all 4,623 cases | 0.691 | 0.510 | 0.532 | 0.563 |
| Overall nCRPS without Basin's 217 cases | 0.557 | 0.524 | 0.544 | 0.571 |

- On the other 95% of the cases Basin's quantiles are third, close behind
  TimeH2O-v1 and ahead of Chronos-2.
- Few cases carry the loss. On the turbofan engines of C-MAPSS 8 of the 400
  cases hold 78% of Basin's quantile loss; without them its nCRPS there is
  0.301, not 1.338.
- The 217 cases are mostly MOSFET (57), randomized battery usage (47),
  battery aging (38), composites (24), IGBT (21) and HIRF (13); the turbofan
  flights have 4. They are most frequent with 256 to 1,024 points of
  history (5% to 8% of the cases) and rare with 64 (1%).
- These are cases with a good median forecast (median MASE 0.60, against
  1.00 on the other cases), and Basin's 10%-90% band holds 93% of the true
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
| Timestral | 0.46 | **0.91** | **19.77** |
| TimeH2O-v1 | **0.43** | 0.92 | 22.20 |
| **Basin** | 0.56 | 0.98 | 25.03 |
| Chronos-2 | 0.51 | 0.98 | 25.51 |
| AutoARIMA | 0.63 | 1.15 | 31.36 |
| Holt-Winters | 0.61 | 1.17 | 30.47 |
| Naive (last value) | 0.65 | 1.56 | 31.84 |
| AutoTheta | 0.68 | 1.54 | 36.82 |

Basin is behind Timestral and TimeH2O-v1 mostly on the easy cases (0.56
against 0.46 and 0.43), where it is last of the four. On the difficult cases
it is level with Chronos-2.

The turbofan flights raised the medians and the difficult end of this table
(on the first eleven datasets alone Timestral's 90th percentile is 13.60).
A flight changes very little from one second to the next, so a history's
typical step is tiny and the error over 112 seconds is large against it:
the naive forecast's median MASE on the flights is 18. Within a dataset the
models compare as before; across datasets these single-case MASE values are
not on one scale.

![MASE of every model from its easiest to its most difficult case](nasa_error_distribution.png)

![MASE of every model against the naive forecast, from the cases naive finds easy to those it finds difficult](nasa_error_by_difficulty.png)

![Easy, typical and difficult case of every model, per dataset](nasa_error_by_dataset.png)

## By kind of table

A table is a continuous log, a trend (one row per recording or operating
cycle, such as one flight of an engine), or a waveform (one short recording
at full rate). The turbofan flights are continuous logs. nMASE over all
cases of the kind:

| Kind | Cases | Timestral | TimeH2O-v1 | Basin | Chronos-2 | AutoARIMA | Holt-Winters | Naive | AutoTheta |
|---|---|---|---|---|---|---|---|---|---|
| Continuous | 2,440 | **0.909** | 0.921 | 0.936 | 0.944 | 1.009 | 0.957 | 1.000 | 1.001 |
| Waveform | 1,512 | **0.866** | 0.901 | 0.887 | 0.963 | 1.095 | 1.314 | 1.000 | 1.372 |
| Trend | 671 | 0.816 | 0.834 | **0.805** | 0.818 | 0.877 | 0.869 | 1.000 | 0.873 |

Basin is best on trends, second on waveforms and third on continuous logs.

## By length of the history

nMASE over all cases with that many points of history:

| History | Cases | Timestral | TimeH2O-v1 | Basin | Chronos-2 | AutoARIMA | Holt-Winters | Naive | AutoTheta |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 299 | 0.983 | 1.004 | 1.003 | **0.971** | 1.039 | 0.991 | 1.000 | 1.182 |
| 128 | 1,210 | **0.955** | 0.968 | 0.964 | 0.978 | 1.000 | 0.995 | 1.000 | 1.019 |
| 256 | 954 | **0.813** | 0.832 | 0.883 | 0.919 | 0.951 | 0.971 | 1.000 | 1.037 |
| 512 | 814 | **0.886** | 0.907 | 0.909 | 0.913 | 1.178 | 1.027 | 1.000 | 1.025 |
| 1,024 | 775 | **0.789** | 0.795 | 0.849 | 0.856 | 0.968 | 1.007 | 1.000 | 1.013 |
| 2,048 | 571 | **0.592** | 0.605 | 0.700 | 0.789 | 0.972 | 0.894 | 1.000 | 1.216 |

With up to 128 points of history the four pretrained models are level and
hardly better than the naive forecast. Longer histories help all of them;
they help Timestral and TimeH2O-v1 more than Basin, and Basin more than
Chronos-2. At 2,048 points Basin is 18% behind Timestral.

The lengths do not hold the same mix of datasets (the 64-point cases are
turbofan engines of C-MAPSS and capacitor trends), so this table compares
models within a row better than rows with each other.

## Time of one forecast

Milliseconds for one case in one call, from the numbers in memory to the
forecast in memory. For the classical models that includes fitting.

| Model | Median | 5th percentile | 95th percentile | At 128 points | At 512 | At 2,048 |
|---|---|---|---|---|---|---|
| Naive (last value) | 0.01 | 0.01 | 0.03 | 0.01 | 0.01 | 0.02 |
| **Basin** | **6.0** | 5.4 | 13.7 | 5.8 | 6.9 | 13.5 |
| AutoTheta (CPU) | 15.3 | 4.9 | 291 | 7.1 | 26.2 | 228 |
| Holt-Winters (CPU) | 18.4 | 7.1 | 136 | 8.7 | 15.8 | 41.0 |
| Chronos-2 | 18.9 | 17.9 | 21.1 | 19.0 | 18.8 | 18.7 |
| Timestral | 49.9 | 46.7 | 59.8 | 48.6 | 49.9 | 57.4 |
| AutoARIMA (CPU) | 163 | 40.0 | 917 | 86.2 | 223 | 529 |
| TimeH2O-v1 | 176 | 164 | 193 | 176 | 175 | 183 |

Basin's time grows with the history, from 6 ms to 13.5 ms at 2,048 points,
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
- **Both turbofan datasets are simulated.** The tables of C-MAPSS are short:
  most of its cases have 64 or 128 points of history. N-CMAPSS simulates
  the engines on recorded flight profiles; one of its ten files (DS08d)
  cannot be read in NASA's download and is left out.
- **Waveforms outnumber trends** in the two bearing datasets, because a whole
  run-to-failure test is one trend table.
- **AutoTheta replaced Prophet** as the third classical model on 2026-11-30.
  Prophet needs a calendar and tuned seasons, which these tables do not
  have, and it failed badly on some cases (overall nMASE 1.220, nCRPS
  0.817 on the first eleven datasets). AutoTheta (statsforecast 2.1.1) was
  run later on the same cases and machine, on the CPU in WSL like
  Holt-Winters; it is given the cycle length found in the history and
  decides itself whether to use it.
- **AutoARIMA was added** on the same day, the same way, as a classical
  model of another family than exponential smoothing. It has no season:
  its seasonal search takes seconds to minutes per history.
- **The turbofan flights were added** on 2026-11-30 as the twelfth dataset.
  Their 400 cases were appended to the 4,223 of the first eleven, which
  stayed as they were, and only those 400 were forecast; every model's
  forecasts of the other cases are those of the first run.
