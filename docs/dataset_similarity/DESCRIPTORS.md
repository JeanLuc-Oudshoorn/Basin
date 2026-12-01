# The descriptors: which ones, and why

A descriptor is one number that says something about the shape of a series:
how strongly a point depends on the one before it, how much of the movement
is a daily cycle, how often the reading stands still. Stage 13 describes
every series by 56 of them (`src/13_dataset_similarity/series_features.py`).

They are used in three places:

- the similarity report and the realism score, where a classifier (LightGBM)
  tries to tell generated series from real ones by these numbers;
- the acceptance test of the generator that imitates real data, whose first
  stage looks at nothing else;
- the tuning of that generator's ranges.

## Were descriptors added?

Yes, once. The first similarity report (2026-11-28) used 36. Twenty were
added the same day, before the work on the main generator began (commit
`a254e96`), so that the score would be harder to satisfy. Every score in the
generator change log and in the annealing generator log is measured with all
56.

Nothing was added while the imitating generator was built. One attempt to
give its acceptance test a wider view (a coarse spectrum, autocorrelation
and histogram of each series, 94 more numbers) made the tables easier to
tell, not harder, and was discarded (trial 4 of the annealing generator
log).

One descriptor was corrected twice after it was added: `quantum_fit`, which
says whether the values lie on a regular grid. It first measured the grid
from the smallest change between neighbouring points and later counted the
grid of 32-bit numbers itself as a grid. Both corrections are in the
generator change log.

## How a series is described

- The latest 512 points of the series are taken. Missing points are filled by
  a straight line between their neighbours; the share that was missing is one
  of the descriptors.
- The window is brought to mean 0 and spread 1. Level and scale therefore
  play no part: a pump at 3 bar and one at 300 bar with the same behaviour
  get the same numbers.
- Nine descriptors are computed on the values as recorded and not on the
  standardised ones: those about repeated values, distinct values and
  resting at a limit, where exact equality matters.
- A window with fewer than half of its points, or one that never moves, has
  no shape and is left out.

## What a descriptor had to satisfy

1. **It does not depend on level, scale or length.** Otherwise the
   classifier separates series by their units.
2. **It has a meaning.** When the classifier leans on a descriptor, that has
   to say what is wrong with the generated series. This is the reason to
   have descriptors beside the embeddings at all: an embedding says that two
   groups differ, not in what.
3. **It comes from a feature set in common use, or it describes sensor
   behaviour those sets lack.** Two published sets are the base:
   - `tsfeatures` (Hyndman and others), whose six main features are the ones
     the GIFT-Eval benchmark reports for each of its datasets, and which
     Kang, Hyndman and Smith-Miles (2017) used for the same purpose as here:
     to see what a collection of series does not cover.
   - `catch22` (Lubba and others, 2019): the 22 features that remained when
     several thousand candidates were reduced to those that separate classes
     of series best with the least overlap.
4. **It is cheap.** A table is described every time the generator draws one.
   All 56 take 2.4 milliseconds per series (26 before sample entropy was
   computed in a cheaper way on 2026-11-29, with the same results).

## The 56 descriptors

"First" means part of the first 36; "added" one of the twenty.

### Memory: how a point depends on earlier points

| Descriptor | Meaning | Origin | |
|---|---|---|---|
| `acf_1` | Correlation with the previous point | tsfeatures | first |
| `acf_4`, `acf_16`, `acf_64` | Correlation 4, 16 and 64 points back. 16 points is one patch of Basin | own choice of lags | first |
| `diff_acf_1` | Correlation between successive changes: negative for noise, positive for a smooth series | tsfeatures | first |
| `long_memory` | How fluctuations grow with the length of the stretch (0.5 white noise, 1.5 random walk) | Detrended fluctuation analysis; the Hurst exponent of tsfeatures and GIFT-Eval | first |
| `decorrelation_time` | How long the series remembers: the lag at which the correlation has fallen to 1/e | catch22 | added |
| `acf_first_minimum` | Lag of the first dip of the correlation: half a cycle where there is one | catch22 | added |
| `partial_acf` | How much the points 2 to 5 back add to what the previous point already says | tsfeatures | added |
| `diff2_acf_1` | Correlation between successive changes of the changes | tsfeatures | added |

### Spectrum: how the movement divides over slow and fast

| Descriptor | Meaning | Origin | |
|---|---|---|---|
| `spectral_entropy` | 0 for one pure cycle, 1 for white noise | tsfeatures, GIFT-Eval | first |
| `spectral_slope` | How fast power falls with frequency (0 white noise, 2 random walk) | common in signal analysis | first |
| `power_slow`, `power_mid`, `power_fast`, `power_jitter` | Share of the variance in movements slower than 128 points, of 16 to 128, of 4 to 16, and faster than 4. The limits follow Basin: a patch is 16 points, a forecast 112 | own | first |
| `spectral_centroid` | Mean frequency of the spectrum | catch22 | added |
| `peak_share` | Share of the variance in the single strongest cycle | own | added |

### Trend

| Descriptor | Meaning | Origin | |
|---|---|---|---|
| `linear_trend` | Share of the variance a straight line explains | tsfeatures (linearity) | first |
| `trend_strength` | Slow component against the remainder | tsfeatures, GIFT-Eval | first |
| `curvature` | Share a bend explains beyond a straight line | tsfeatures | added |

### Seasonality: the repeating cycle, where there is one

| Descriptor | Meaning | Origin | |
|---|---|---|---|
| `seasonal_strength` | Repeating cycle against the remainder | tsfeatures, GIFT-Eval | first |
| `season_acf` | Correlation with the point one cycle back | tsfeatures | first |
| `season_harmonics` | Share of the cycle's shape that is not a plain sine wave | own | first |
| `season_amplitude_change` | How much the size of the cycle varies from cycle to cycle | own | first |
| `season_rest_share` | Share of the average cycle spent at its floor (the night of a solar plant, the idle part of a duty cycle) | own | added |

The length of the cycle is computed too, but it is reported only: a series
without a cycle has none.

### Changes over time

| Descriptor | Meaning | Origin | |
|---|---|---|---|
| `stability` | Variation of the level between 16 stretches of the window | tsfeatures, GIFT-Eval | first |
| `lumpiness` | Variation of the spread between those stretches | tsfeatures, GIFT-Eval | first |
| `level_shift` | Largest shift of the level between neighbouring stretches | tsfeatures | first |
| `variance_shift` | Largest change of the spread between neighbouring stretches | tsfeatures | first |
| `volatility_clustering` | Whether large changes follow large changes | tsfeatures (ARCH effect) | first |
| `longest_above_mean` | Longest stretch above the mean | catch22 | added |

### Distribution: where the values and the changes lie

| Descriptor | Meaning | Origin | |
|---|---|---|---|
| `skewness`, `kurtosis` | Asymmetry and tail weight of the values | standard | first |
| `bimodality` | Tendency to sit at two levels (on and off) | Sarle's coefficient | first |
| `diff_skewness`, `diff_kurtosis` | The same for the changes: asymmetry between rises and falls, rare large moves | own | first |
| `jump_share` | Share of all movement in the largest 1% of the changes | own | first |
| `histogram_mode` | Where the series sits most often, in spreads from its mean | catch22 | added |
| `crest` | Largest distance from the mean, in spreads | crest factor of vibration monitoring | added |
| `rise_share` | Share of the changes that are rises (low: fast rise, slow fall) | own | added |
| `floor_rest_share`, `ceiling_rest_share` | Share of points within 2% of the range from the lowest and from the highest value: resting at a limit | own | added |

### Sensor behaviour: what the recording does to the series

| Descriptor | Meaning | Origin | |
|---|---|---|---|
| `flat_share` | Share of points equal to the previous point | own | first |
| `distinct_share` | Distinct values per point (low: coarse readings) | own | first |
| `mode_share` | Share of points at the most common value | own | first |
| `at_extreme_share` | Share of points at the lowest or highest value | own | first |
| `missing_share` | Share of missing points | own | first |
| `longest_flat_run` | Longest run of unchanged points | tsfeatures (flat spots) | added |
| `quantum_fit` | Whether the values lie on a regular grid, as readings of a sensor with a fixed resolution do | own | added |

### Noise and complexity

| Descriptor | Meaning | Origin | |
|---|---|---|---|
| `noise_share` | Spread of the point-to-point noise against the spread of the series | own | first |
| `permutation_entropy` | Disorder of the up and down patterns of three points | Bandt and Pompe (2002) | first |
| `sample_entropy` | Low when the series repeats itself, high when it is unpredictable | Richman and Moorman (2000) | added |
| `crossing_rate` | How often the series crosses its median | tsfeatures | added |
| `forecast_error` | Error of forecasting a point by the mean of the three before it | catch22 | added |
| `turning_rate` | Share of points that are a local peak or dip | classical turning-point count | added |

## Why these twenty were added

The first 36 were chosen for a report that people read: few numbers, each
easy to explain. A score that a generator is tuned against needs the
opposite: a classifier that misses as little as possible. Otherwise the
generator is tuned until 36 numbers agree while the series still look
different. Three gaps were filled:

- **Parts of catch22, tsfeatures and the entropy literature that the first
  set left out** (12 descriptors): how long the memory lasts and where the correlation first
  dips, the partial correlations, the changes of the changes, the centre of
  the spectrum, a bend in the trend, the longest stretch above the mean,
  where the series sits most often, how often it crosses its median, how
  well three points forecast the next, the longest flat run, sample entropy.
- **Behaviour of machines and sensors that neither set describes** (6):
  resting at a floor or a ceiling, a cycle that spends part of its time at
  rest, fast rises with slow falls, readings on a fixed grid, one dominant
  cycle.
- **Two plain measures of roughness and peaks** (2): the turning rate and
  the crest.

Left out on purpose: anything that needs the sampling interval or the unit
(the windows carry neither), and anything about several series at once (see
the limits below).

## Did they make a difference?

**The measure became stricter.** The same sample scored with the first 36
and with all 56 (AUC of the classifier on the descriptors; higher means
told apart more easily):

| Generated tables | First 36 | All 56 |
|---|---|---|
| Main generator as Basin was trained on | 0.9557 | 0.9660 |
| Imitating generator, both stages of the test | 0.6320 | 0.6528 |
| Imitating generator, descriptors stage only | 0.6617 | 0.6886 |

**The classifier uses them.** Of the ten descriptors it leaned on most to
recognise the main generator's tables, two are added ones, and the first of
them by far: `quantum_fit` (16% of the classifier's total gain), then
`volatility_clustering` (7%), `distinct_share` (5%), `bimodality` (4%),
`diff_skewness` (4%), `diff2_acf_1` (4%, added). The message was that
generated values were too finely resolved and too evenly noisy; the main
generator has since gained stored resolution and calm and busy stretches.
Against the imitating generator's tables four of the top ten are added ones
(`diff2_acf_1`, `turning_rate`, `quantum_fit`, `rise_share`), and none
stands out any more: each carries 3% to 5%.

**No family is indispensable, and none is idle.** For the main generator's
tables, the AUC with one family left out, and with that family alone:

| Family | Descriptors | Without it | It alone |
|---|---|---|---|
| (all 56) | 56 | 0.9660 | |
| Sensor behaviour | 7 | 0.9490 | 0.8199 |
| Distribution | 11 | 0.9590 | 0.8439 |
| Memory | 10 | 0.9619 | 0.8402 |
| Noise and complexity | 6 | 0.9643 | 0.8612 |
| Changes over time | 6 | 0.9644 | 0.8118 |
| Seasonality | 5 | 0.9648 | 0.6690 |
| Spectrum | 8 | 0.9655 | 0.7783 |
| Trend | 3 | 0.9655 | 0.6431 |

The families overlap: what one says, others say in part too. Sensor
behaviour is the one the others replace least, which is the family the
published sets do not have.

## What the descriptors do not see

- **One series at a time.** Nothing here describes how a target and its
  covariates hang together.
- **512 points.** Anything slower than the window, and anything in the
  history before it, is invisible.
- **No units, no clock.** Two series with the same shape at different
  sampling intervals get the same numbers.
- **They are my choice.** That is why every score is also computed on the
  Chronos-2 embeddings, which come from a model that had no part in the
  choice. With the descriptors stage of the acceptance test alone, the
  descriptor AUC falls to 0.69 while the embedding AUC stays at 0.78: the
  embeddings still see differences that the 56 numbers do not.

## Sources

- R. Hyndman, E. Wang, N. Laptev (2015). Large-scale unusual time series
  detection. ICDM Workshops. And the `tsfeatures` package.
- Y. Kang, R. Hyndman, K. Smith-Miles (2017). Visualising forecasting
  algorithm performance using time series instance spaces. International
  Journal of Forecasting.
- C. Lubba and others (2019). catch22: CAnonical Time-series
  CHaracteristics. Data Mining and Knowledge Discovery.
- T. Aksu and others (2024). GIFT-Eval: a benchmark for general time series
  forecasting model evaluation.
- C. Bandt, B. Pompe (2002). Permutation entropy. Physical Review Letters.
- J. Richman, J. Moorman (2000). Physiological time-series analysis using
  approximate entropy and sample entropy. American Journal of Physiology.
- C.-K. Peng and others (1994). Mosaic organization of DNA nucleotides.
  Physical Review E (detrended fluctuation analysis).
